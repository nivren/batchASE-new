"""
Single-process, single-GPU Worker for batched structure optimization.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
import torch
from ase.io import read

from ..neighbors import AtomsToGraphs
from ..utils import data_list_collater, ensure_directory, format_device_label
from ..potentials import create_backend
from .batching import build_batch_plan
from .metrics import merge_stage_metrics
from ..relaxation import (
    OptimizableBatch,
    OptimizableUnitCellBatch,
    OptimizableFrechetCellBatch,
    get_optimizer_cls,
)

logger = logging.getLogger("batchase.engine.worker")


class Worker:
    """
    Executes batched relaxation across assigned files on a dedicated GPU device.
    """

    def __init__(
        self,
        files: List[str] | str | Path,
        device: str,
        batch_size: int = 4,
        max_steps: int = 100,
        fmax: float = 0.01,
        fmax1: Optional[float] = None,
        fmax2: Optional[float] = None,
        filter1: Optional[str] = None,
        filter2: Optional[str] = None,
        optimizer1: str = "BFGSFusedLS",
        optimizer2: str = "BFGSFusedLS",
        skip_second_stage: bool = False,
        scalar_pressure: float = 0.0006,
        molecule_single: Optional[int] = None,
        output_path: str = "./",
        model: str = "mace",
        use_fasteq: bool = False,
        cueq: bool = False,
        bfgs_cpu_thread: int = 1,
        worker_id: int = 0,
        compile_mode: Optional[str] = None,
        batch_mode: str = "bsize",
        structure_order: str = "rand",
        structure_order_seed: int = 42,
        num_structures: int = 0,
        **kwargs,
    ) -> None:
        if isinstance(files, (str, Path)):
            manifest_file = Path(files)
            if manifest_file.is_file():
                with open(manifest_file, "r", encoding="utf-8") as f:
                    self.files = [line.strip() for line in f if line.strip()]
            else:
                self.files = [str(files)]
        else:
            self.files = list(files)

        self.fixed_one_batch = bool(kwargs.get("fixed_one_batch", False))
        self.batch_queue = kwargs.pop("batch_queue", None)
        self.batch_plan_path = kwargs.pop("batch_plan_path", None)
        self.run_id = kwargs.pop("run_id", None) or uuid.uuid4().hex
        self.batch_mode = batch_mode
        self.structure_order = structure_order
        self.structure_order_seed = int(structure_order_seed)
        self.num_structures = num_structures

        self.device = device
        self.worker_id = int(kwargs.get("worker_id", worker_id))
        self.batch_size = batch_size
        self.max_batch_atoms = max(0, int(kwargs.get("max_batch_atoms", 0) or 0))
        self.max_steps = max_steps
        self.fmax = fmax
        self.fmax1 = fmax1 if fmax1 is not None else fmax
        self.fmax2 = fmax2 if fmax2 is not None else fmax
        self.filter1 = filter1
        self.filter2 = filter2
        self.optimizer1 = optimizer1
        self.optimizer2 = optimizer2
        self.skip_second_stage = skip_second_stage
        self.scalar_pressure = scalar_pressure
        mol_single_raw = molecule_single if molecule_single is not None else kwargs.get("molecule_single", None)
        if mol_single_raw is None:
            self.molecule_single = None
        else:
            try:
                parsed_molecule_single = int(mol_single_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("molecule_single must be a positive integer or None") from exc
            if parsed_molecule_single <= 0:
                raise ValueError("molecule_single must be a positive integer or None")
            self.molecule_single = parsed_molecule_single
        self.output_path = os.path.abspath(output_path)
        self.model = model
        self.use_fasteq = use_fasteq
        self.cueq = cueq
        self.bfgs_cpu_thread = bfgs_cpu_thread
        self.compile_mode = compile_mode or kwargs.get("compile_mode", None)
        self.f_upper_limit = float(kwargs.get("f_upper_limit", 100.0))
        self.stage2_include_unconverged = bool(kwargs.get("stage2_include_unconverged", False))
        self.use_profiler = kwargs.get("use_profiler", False)
        self.profiler_log_dir = kwargs.get("profiler_log_dir", None)
        self.profiler_schedule_config = kwargs.get("profiler_schedule_config", None)
        if self.use_profiler and self.profiler_log_dir is None:
            self.profiler_log_dir = os.path.join(self.output_path, "log")
            ensure_directory(self.profiler_log_dir)

        if str(device).startswith("cuda"):
            dev_idx = int(str(device).split(":")[-1]) if ":" in str(device) else 0
            torch.cuda.set_device(dev_idx)

    @property
    def worker_tag(self) -> str:
        return f"[W{self.worker_id:02d}@{format_device_label(self.device)}]"

    def _get_density(self, atoms) -> float:
        """Compute crystal density in g/cm^3."""
        try:
            vol = atoms.get_volume()
            if not np.isfinite(vol) or vol <= 1e-6:
                return 0.0
            mass = sum(atoms.get_masses())
            return (mass / vol) * 1.66053906660
        except Exception:
            return 0.0

    def _clear_stage_memory(self) -> None:
        """Release unreachable stage objects and unused CUDA cache blocks once."""
        gc.collect()
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()

    def _run_stage(
        self,
        files: List[str],
        stage_name: str,
        filter_type: Optional[str],
        optimizer_name: str,
        scalar_pressure: float,
        backend,
        a2g: AtomsToGraphs,
        fmax: Optional[float] = None,
    ) -> tuple[List[str], Dict[str, Any]]:
        """Run one complete batch, compacting finished slots without replenishment."""
        stage_fmax = fmax if fmax is not None else self.fmax
        logger.info(
            f"{self.worker_tag} Starting {stage_name} on {len(files)} files with {optimizer_name} (filter={filter_type}, fmax={stage_fmax}, batch_size={self.batch_size}, max_batch_atoms={self.max_batch_atoms or 'disabled'})."
        )
        cif_dir = ensure_directory(os.path.join(self.output_path, f"cif_result_{stage_name}"))
        json_dir = ensure_directory(os.path.join(self.output_path, f"json_result_{stage_name}"))

        empty_metrics: Dict[str, Any] = {
            "structures": 0,
            "steps": 0,
            "batch_iterations": 0,
            "elapsed_s": 0.0,
            "mace_s": 0.0,
            "opt_s": 0.0,
            "graph_s": 0.0,
            "io_s": 0.0,
            "peak_vram_gb": 0.0,
            "max_structure_steps": 0,
            "max_structure_file": "",
            "max_structure_status": "",
            "max_structure_failed_reason": "",
            "max_structure_fmax": None,
            "max_batch_atoms": self.max_batch_atoms,
            "max_observed_batch_atoms": 0,
        }
        if not files:
            return [], empty_metrics

        # The entire group is loaded, regardless of the configured BATCH_SIZE.
        cur_batch_path = list(files)
        optimized_atoms = [read(path) for path in files]
        current_batch_atoms = sum(len(atoms) for atoms in optimized_atoms)
        if self.max_batch_atoms and current_batch_atoms > self.max_batch_atoms:
            raise ValueError(
                f"Loaded batch exceeds atom budget: {current_batch_atoms} > {self.max_batch_atoms}"
            )
        max_observed_batch_atoms = current_batch_atoms

        gbatch = data_list_collater([a2g.convert(a) for a in optimized_atoms]).to(self.device)
        if filter_type == "UnitCellFilter":
            obatch = OptimizableUnitCellBatch(
                batch=gbatch,
                backend=backend,
                scalar_pressure=scalar_pressure,
                dtype=torch.float64,
            )
            orig_cells = obatch.orig_cells.clone()
        elif filter_type == "FrechetCellFilter":
            obatch = OptimizableFrechetCellBatch(
                batch=gbatch,
                backend=backend,
                scalar_pressure=scalar_pressure,
                dtype=torch.float64,
            )
            orig_cells = obatch.orig_cells.clone()
        else:
            obatch = OptimizableBatch(
                batch=gbatch,
                backend=backend,
                dtype=torch.float64,
            )
            orig_cells = None

        opt_cls = get_optimizer_cls(optimizer_name)
        optimizer_key = optimizer_name.lower()
        opt_kwargs = {
            "maxstep": 0.2,
            "early_stop": True,
            "f_upper_limit": self.f_upper_limit,
        }
        if optimizer_key in ("bfgs", "quasinewton"):
            opt_kwargs["alpha"] = 70.0
            opt_kwargs["bfgs_cpu_thread"] = self.bfgs_cpu_thread
        elif optimizer_key in ("bfgsfusedls", "bfgslinesearch"):
            opt_kwargs.update(
                alpha=10.0,
                device=self.device,
                use_profiler=self.use_profiler,
                profiler_log_dir=self.profiler_log_dir,
                profiler_schedule_config=self.profiler_schedule_config,
            )

        batch_optimizer = opt_cls(obatch, **opt_kwargs)

        cur_batch_steps = [0] * len(cur_batch_path)
        cur_batch_times = [time.perf_counter()] * len(cur_batch_path)
        all_indices = []
        converged_atoms_count = 0
        stage_start = time.perf_counter()
        last_heartbeat = stage_start
        total_steps_in_stage = 0
        total_burst_time = 0.0
        stage_mace_start = backend.mace_time
        stage_graph_start = backend.graph_time
        output_cif_paths = []
        stage_success_cifs = []
        max_structure_steps = 0
        max_structure_file = ""
        max_structure_status = ""
        max_structure_failed_reason = ""
        max_structure_fmax = None

        while converged_atoms_count < len(files):
            # Compact completed slots, retaining optimizer state for survivors.
            if len(all_indices) > 0:
                restart_indices = [i for i in range(len(optimized_atoms)) if i not in all_indices]
                old_batch_indices = obatch.batch_indices

                optimized_atoms_new = [optimized_atoms[i] for i in restart_indices]
                cur_batch_path_new = [cur_batch_path[i] for i in restart_indices]
                cur_batch_steps_new = [cur_batch_steps[i] for i in restart_indices]
                cur_batch_times_new = [cur_batch_times[i] for i in restart_indices]

                if not optimized_atoms_new:
                    break

                # Preserve reference unit cells for surviving structures
                if filter_type in ("UnitCellFilter", "FrechetCellFilter"):
                    orig_cells_new = torch.zeros(
                        [len(optimized_atoms_new), 3, 3],
                        device=self.device,
                        dtype=torch.float64,
                    )
                    for new_i, old_i in enumerate(restart_indices):
                        orig_cells_new[new_i] = orig_cells[old_i]

                optimized_atoms = optimized_atoms_new
                cur_batch_path = cur_batch_path_new
                cur_batch_steps = cur_batch_steps_new
                cur_batch_times = cur_batch_times_new

                graphs_list = [a2g.convert(a) for a in optimized_atoms]
                gbatch = data_list_collater(graphs_list).to(self.device)

                if filter_type == "UnitCellFilter":
                    obatch = OptimizableUnitCellBatch(
                        batch=gbatch,
                        backend=backend,
                        scalar_pressure=scalar_pressure,
                        dtype=torch.float64,
                    )
                    for new_i in range(len(restart_indices)):
                        obatch.orig_cells[new_i] = orig_cells_new[new_i]
                    orig_cells = obatch.orig_cells.clone()
                elif filter_type == "FrechetCellFilter":
                    obatch = OptimizableFrechetCellBatch(
                        batch=gbatch,
                        backend=backend,
                        scalar_pressure=scalar_pressure,
                        dtype=torch.float64,
                    )
                    for new_i in range(len(restart_indices)):
                        obatch.orig_cells[new_i] = orig_cells_new[new_i]
                    orig_cells = obatch.orig_cells.clone()
                else:
                    obatch = OptimizableBatch(
                        batch=gbatch,
                        backend=backend,
                        dtype=torch.float64,
                    )

                batch_optimizer.optimizable = obatch

            # Compute remaining steps
            current_max_steps = max(cur_batch_steps) if cur_batch_steps else 0
            remaining_steps = max(self.max_steps - current_max_steps, 1)

            # Continuous optimization: runs until at least one structure converges
            t_burst_start = time.perf_counter()
            if len(all_indices) > 0 and hasattr(batch_optimizer, "restart_from_earlystop"):
                converge_indices = batch_optimizer.run(
                    stage_fmax,
                    remaining_steps,
                    is_restart_earlystop=True,
                    restart_indices=restart_indices,
                    old_batch_indices=old_batch_indices,
                    f_upper_limit=self.f_upper_limit,
                )
            else:
                converge_indices = batch_optimizer.run(
                    stage_fmax,
                    remaining_steps,
                    f_upper_limit=self.f_upper_limit,
                )
            t_burst_end = time.perf_counter()
            burst_duration = t_burst_end - t_burst_start
            total_burst_time += burst_duration

            if converge_indices is None:
                converge_indices = []

            burst_steps = batch_optimizer.nsteps
            total_steps_in_stage += burst_steps

            # Update step count and detect completed/over-step slots.
            # BFGSFusedLS uses batched piecewise line search where only structures with
            # ls_completed=True actually advance positions; use per-structure accepted
            # step deltas (nsteps_list) when provided, else fall back to scalar nsteps.
            _real_steps = getattr(batch_optimizer, "nsteps_list", None)
            if _real_steps is not None and len(_real_steps) == len(cur_batch_steps):
                cur_batch_steps = [
                    s + int(n) for s, n in zip(cur_batch_steps, _real_steps)
                ]
            else:
                if _real_steps is not None:
                    logger.warning(
                        "nsteps_list length (%d) != batch size (%d); falling back to scalar nsteps.",
                        len(_real_steps),
                        len(cur_batch_steps),
                    )
                cur_batch_steps = [s + burst_steps for s in cur_batch_steps]
            failed_indices = getattr(obatch, "failed_indices_list", [])
            failed_reasons = getattr(obatch, "failed_reasons", {})
            over_maxstep_indices = [
                i for i, s in enumerate(cur_batch_steps) if s >= self.max_steps
            ]
            all_indices = list(set(converge_indices + failed_indices + over_maxstep_indices))

            # Retrieve latest atoms and energies
            optimized_atoms = obatch.get_atoms_list()
            def _to_flat_list(val):
                if hasattr(val, "detach"):
                    val = val.detach().cpu()
                if hasattr(val, "view"):
                    return val.view(-1).tolist()
                elif isinstance(val, np.ndarray):
                    return val.flatten().tolist()
                elif hasattr(val, "tolist"):
                    return val.tolist()
                return list(val)

            def _to_metric_list(val, default=None):
                if val is None:
                    return [default] * len(cur_batch_path)
                if hasattr(val, "detach"):
                    val = val.detach().cpu()
                if hasattr(val, "reshape"):
                    values = val.reshape(-1).tolist()
                elif hasattr(val, "tolist"):
                    values = val.tolist()
                else:
                    values = list(val)
                result = []
                for value in values[:len(cur_batch_path)]:
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        result.append(default)
                        continue
                    result.append(number if np.isfinite(number) else default)
                result.extend([default] * (len(cur_batch_path) - len(result)))
                return result

            raw_energies = obatch.get_potential_energies()
            energies_list = _to_flat_list(raw_energies)

            if hasattr(obatch, "get_internal_energies"):
                internal_energies_list = _to_flat_list(obatch.get_internal_energies())
            else:
                internal_energies_list = energies_list

            if hasattr(obatch, "get_pv_terms"):
                pv_terms_list = _to_flat_list(obatch.get_pv_terms())
            else:
                pv_terms_list = [0.0] * len(energies_list)

            if hasattr(obatch, "get_enthalpies"):
                enthalpies_list = _to_flat_list(obatch.get_enthalpies())
            else:
                enthalpies_list = energies_list

            try:
                final_forces = obatch.get_forces(no_numpy=True)
            except Exception:
                final_forces = None

            try:
                max_forces_tensor = obatch.get_max_forces(final_forces)
                max_forces_list = _to_metric_list(max_forces_tensor, default=0.0)
            except Exception:
                max_forces_list = [0.0] * len(cur_batch_path)

            try:
                max_atom_forces = obatch.get_max_atom_forces(final_forces)
                max_atom_forces_list = _to_metric_list(max_atom_forces)
            except Exception:
                max_atom_forces_list = [None] * len(cur_batch_path)

            try:
                max_stresses = obatch.get_max_stresses()
                max_stresses_list = _to_metric_list(max_stresses)
            except Exception:
                max_stresses_list = [None] * len(cur_batch_path)

            cur_elapsed = max(time.perf_counter() - stage_start, 1e-6)
            cur_mace_time = max(0.0, backend.mace_time - stage_mace_start)
            cur_graph_time = max(0.0, backend.graph_time - stage_graph_start)
            cur_opt_time = max(0.0, total_burst_time - (cur_mace_time + cur_graph_time))
            cur_io_time = max(0.0, cur_elapsed - total_burst_time)

            mace_ratio = cur_mace_time / cur_elapsed
            opt_ratio = cur_opt_time / cur_elapsed
            other_ratio = max(0.0, 1.0 - mace_ratio - opt_ratio)

            # Save results for finished structures
            end_time = time.perf_counter()
            for idx in all_indices:
                runtime = max(end_time - cur_batch_times[idx], 1e-6)
                steps = cur_batch_steps[idx]
                rate = steps / runtime
                is_conv = idx in converge_indices
                if is_conv:
                    status = "converged"
                    failed_reason = None
                else:
                    status = "failed"
                    if idx in failed_indices:
                        failed_reason = failed_reasons.get(idx, "unknown_failure")
                    else:
                        failed_reason = "max_steps"

                conv_str = "YES" if is_conv else "NO"
                fmax_val = max_forces_list[idx] if idx < len(max_forces_list) else 0.0
                fmax_atom_val = max_atom_forces_list[idx] if idx < len(max_atom_forces_list) else None
                fmax_stress_val = max_stresses_list[idx] if idx < len(max_stresses_list) else None
                fmax_stress_gpa_val = (
                    fmax_stress_val * 160.21766208
                    if fmax_stress_val is not None
                    else None
                )

                mace_s = runtime * mace_ratio
                opt_s = runtime * opt_ratio
                other_s = runtime * other_ratio
                mace_pct = mace_ratio * 100.0
                opt_pct = opt_ratio * 100.0
                other_pct = other_ratio * 100.0

                natoms = len(optimized_atoms[idx])
                stem = Path(cur_batch_path[idx]).stem
                if steps > max_structure_steps:
                    max_structure_steps = steps
                    max_structure_file = stem
                    max_structure_status = status
                    max_structure_failed_reason = failed_reason or ""
                    max_structure_fmax = fmax_val
                num_mol = None
                energy_per_mol = None
                normalization_status = "unnormalized"

                if self.molecule_single is not None and self.molecule_single > 0:
                    if natoms % self.molecule_single == 0:
                        num_mol = natoms // self.molecule_single
                        normalization_status = "normalized"
                    else:
                        normalization_status = "invalid_atom_count"
                        logger.warning(
                            f"{self.worker_tag} [{stem}] natoms ({natoms}) is not divisible by molecule_single "
                            f"({self.molecule_single}). Cannot compute per-molecule energy."
                        )

                e_raw = energies_list[idx] if idx < len(energies_list) else 0.0
                if isinstance(e_raw, (list, tuple)):
                    e_raw = e_raw[0]
                e_val = float(e_raw)

                e_int_raw = internal_energies_list[idx] if idx < len(internal_energies_list) else e_val
                if isinstance(e_int_raw, (list, tuple)):
                    e_int_raw = e_int_raw[0]
                e_int_val = float(e_int_raw)

                pv_raw = pv_terms_list[idx] if idx < len(pv_terms_list) else 0.0
                if isinstance(pv_raw, (list, tuple)):
                    pv_raw = pv_raw[0]
                pv_val = float(pv_raw)

                h_raw = enthalpies_list[idx] if idx < len(enthalpies_list) else e_val
                if isinstance(h_raw, (list, tuple)):
                    h_raw = h_raw[0]
                h_val = float(h_raw)

                if num_mol is not None and num_mol > 0:
                    energy_kj_mol = (e_int_val / num_mol) * 96.485
                    enthalpy_kj_mol = (h_val / num_mol) * 96.485
                    energy_per_mol = (e_val / num_mol) * 96.485
                else:
                    energy_kj_mol = None
                    enthalpy_kj_mol = None
                    energy_per_mol = None

                energy_out = (e_val / num_mol * 96.485) if (num_mol is not None and num_mol > 0) else e_val * 96.485

                density = self._get_density(optimized_atoms[idx])

                out_cif = os.path.join(cif_dir, f"{stem}.cif")
                out_json = os.path.join(json_dir, f"{stem}.json")

                cif_written = False
                try:
                    if is_conv or (status != "failed") or (failed_reason not in ("nan_force", "invalid_cell")):
                        optimized_atoms[idx].write(out_cif)
                        output_cif_paths.append(out_cif)
                        cif_written = True
                except Exception as e:
                    logger.warning(f"Could not write CIF for {stem}: {e}")

                # Stage 2 qualification: only converged structures (or optionally max_steps) proceed
                can_proceed = is_conv or (self.stage2_include_unconverged and failed_reason == "max_steps")
                if can_proceed and cif_written:
                    stage_success_cifs.append(out_cif)

                result_data = {
                    "file": stem,
                    "status": status,
                    "converged": is_conv,
                    "failed_reason": failed_reason,
                    "fmax": fmax_val,
                    "fmax_atom": fmax_atom_val,
                    "fmax_stress": fmax_stress_val,
                    "fmax_stress_gpa": fmax_stress_gpa_val,
                    "steps": steps,
                    "runtime": runtime,
                    "natoms": natoms,
                    "molecule_single": self.molecule_single,
                    "num_molecules": num_mol,
                    "normalization_status": normalization_status,
                    "energy_raw_ev": e_val,
                    "internal_energy_raw_ev": e_int_val,
                    "enthalpy_raw_ev": h_val,
                    "pv_raw_ev": pv_val,
                    "energy_kj_mol": energy_kj_mol,
                    "enthalpy_kj_mol": enthalpy_kj_mol,
                    "energy_per_mol": energy_per_mol,
                    "energy": energy_out,
                    "density": density,
                    "mace_time": mace_s,
                    "opt_time": opt_s,
                    "other_time": other_s,
                }
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(result_data, f, indent=2)

                fail_msg = f" fail_reason={failed_reason}" if not is_conv else ""
                atom_text = f"{fmax_atom_val:.4f}" if fmax_atom_val is not None else "n/a"
                stress_text = (
                    f"{fmax_stress_gpa_val:.3f}GPa"
                    if fmax_stress_gpa_val is not None
                    else "n/a"
                )
                logger.info(
                    f"{self.worker_tag} [{stage_name}] DONE {stem}: "
                    f"status={status} conv={conv_str}{fail_msg} steps={steps} ({rate:.1f} st/s) "
                    f"fmax={fmax_val:.4f} (atom={atom_text}, stress={stress_text}) t={runtime:.1f}s "
                    f"[mace:{mace_s:.1f}s({mace_pct:.1f}%) opt:{opt_s:.1f}s({opt_pct:.1f}%) other:{other_s:.1f}s({other_pct:.1f}%)]"
                )

            converged_atoms_count += len(all_indices)

            now = time.perf_counter()
            if (converged_atoms_count > 0 and converged_atoms_count % 20 == 0) or (now - last_heartbeat >= 30.0):
                surviving_count = len(cur_batch_path) - len(all_indices)
                active_slots = surviving_count if converged_atoms_count < len(files) else 0
                vram_gb = (
                    torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                    if str(self.device).startswith("cuda")
                    else 0.0
                )
                logger.info(
                    f"{self.worker_tag} [{stage_name}] progress: {converged_atoms_count}/{len(files)} done | "
                    f"active_slots: {active_slots}/{self.batch_size} | "
                    f"peak_vram: {vram_gb:.2f} GB"
                )
                last_heartbeat = now

        stage_total_time = max(time.perf_counter() - stage_start, 1e-6)
        final_mace_time = max(0.0, backend.mace_time - stage_mace_start)
        final_graph_time = max(0.0, backend.graph_time - stage_graph_start)
        final_opt_time = max(0.0, total_burst_time - (final_mace_time + final_graph_time))
        final_io_time = max(0.0, stage_total_time - total_burst_time)
        vram_gb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
            if str(self.device).startswith("cuda")
            else 0.0
        )
        logger.info(
            f"{self.worker_tag} [{stage_name}] completed: {len(files)} structures in {stage_total_time:.2f}s "
            f"({len(stage_success_cifs)} qualified for next stage, peak_vram: {vram_gb:.2f} GB)"
        )
        profiler_breakdown = None
        get_profiler_breakdown = getattr(batch_optimizer, "get_profiler_breakdown", None)
        if self.use_profiler and callable(get_profiler_breakdown):
            profiler_breakdown = get_profiler_breakdown()
            measured_optimizer_s = float(
                profiler_breakdown.get("measured_total_s", 0.0)
            )
            optimizer_wall_s = float(final_opt_time)
            unprofiled_optimizer_s = max(
                optimizer_wall_s - measured_optimizer_s, 0.0
            )
            profiler_coverage_pct = (
                100.0 * measured_optimizer_s / optimizer_wall_s
                if optimizer_wall_s > 0.0
                else 0.0
            )
            unprofiled_optimizer_pct = (
                100.0 * unprofiled_optimizer_s / optimizer_wall_s
                if optimizer_wall_s > 0.0
                else 0.0
            )
            profiler_breakdown.update(
                {
                    "optimizer_wall_s": optimizer_wall_s,
                    "unprofiled_optimizer_s": unprofiled_optimizer_s,
                    "unprofiled_optimizer_ms": unprofiled_optimizer_s * 1000.0,
                    "unprofiled_optimizer_pct": unprofiled_optimizer_pct,
                    "profiler_coverage_pct": profiler_coverage_pct,
                }
            )
            percentages = ", ".join(
                f"{name[:-4]}={value:.1f}%"
                for name, value in profiler_breakdown.items()
                if name.endswith("_pct")
                and name not in {"unprofiled_optimizer_pct", "profiler_coverage_pct"}
            )
            logger.info(
                f"{self.worker_tag} [{stage_name}] profiler breakdown: "
                f"{percentages or 'no measured sections'}; "
                f"measured={measured_optimizer_s:.2f}s "
                f"unprofiled={unprofiled_optimizer_s:.2f}s "
                f"coverage={profiler_coverage_pct:.1f}%"
            )
        stage_metrics = {
            "structures": len(files),
            "converged": len(stage_success_cifs),
            "output_cifs": len(output_cif_paths),
            "steps": total_steps_in_stage,
            "batch_iterations": total_steps_in_stage,
            "elapsed_s": stage_total_time,
            "mace_s": final_mace_time,
            "opt_s": final_opt_time,
            "graph_s": final_graph_time,
            "io_s": final_io_time,
            "max_batch_atoms": self.max_batch_atoms,
            "max_observed_batch_atoms": max_observed_batch_atoms,
            "peak_vram_gb": vram_gb,
            "max_structure_steps": max_structure_steps,
            "max_structure_file": max_structure_file,
            "max_structure_status": max_structure_status,
            "max_structure_failed_reason": max_structure_failed_reason,
            "max_structure_fmax": max_structure_fmax,
        }
        if profiler_breakdown is not None:
            stage_metrics["profiler_breakdown"] = profiler_breakdown
        return stage_success_cifs, stage_metrics

    def _iter_batches(self, plan):
        if self.batch_queue is not None:
            while True:
                batch_id = self.batch_queue.get()
                if batch_id is None:
                    return
                yield plan["batches"][batch_id]
        elif self.fixed_one_batch and self.batch_plan_path:
            yield plan["batches"][self.worker_id]
        else:
            yield from plan["batches"]

    def _run_complete_batch(self, batch, backend, a2g):
        """Finish both stages of one batch before claiming any other work."""
        batch_start = time.perf_counter()
        logger.info(
            f"{self.worker_tag} Starting batch {batch['batch_id']}: "
            f"{batch['nfiles']} structures, {batch['natoms']} atoms."
        )
        stages = {}
        original_batch_size = self.batch_size
        try:
            self.batch_size = batch["nfiles"]
            try:
                success_cifs, press_metrics = self._run_stage(
                    files=batch["files"], stage_name="press", filter_type=self.filter1,
                    optimizer_name=self.optimizer1, scalar_pressure=self.scalar_pressure,
                    backend=backend, a2g=a2g, fmax=self.fmax1,
                )
                stages["press"] = press_metrics
            finally:
                self._clear_stage_memory()
            if not self.skip_second_stage and success_cifs:
                self.batch_size = len(success_cifs)
                try:
                    _, final_metrics = self._run_stage(
                        files=success_cifs, stage_name="final", filter_type=self.filter2,
                        optimizer_name=self.optimizer2, scalar_pressure=0.0,
                        backend=backend, a2g=a2g, fmax=self.fmax2,
                    )
                    stages["final"] = final_metrics
                finally:
                    self._clear_stage_memory()
        finally:
            self.batch_size = original_batch_size
        return {
            **batch,
            "run_id": self.run_id,
            "worker_id": self.worker_id,
            "device": str(self.device),
            "status": "completed",
            "stages": stages,
            "total_elapsed_s": time.perf_counter() - batch_start,
            "peak_vram_gb": max((stage.get("peak_vram_gb", 0.0) for stage in stages.values()), default=0.0),
        }

    def _write_worker_metrics(self, stages, records, elapsed, status):
        iterations = sum(metrics.get("batch_iterations", 0) for metrics in stages.values())
        worker_metrics = {
            "run_id": self.run_id,
            "worker_id": self.worker_id,
            "device": str(self.device),
            "status": status,
            "stages": stages,
            "batch_ids": [record["batch_id"] for record in records],
            "num_batches": len(records),
            "batches": records,
            "total_elapsed_s": elapsed,
            "total_steps": iterations,
            "total_batch_iterations": iterations,
            "peak_vram_gb": max((stage.get("peak_vram_gb", 0.0) for stage in stages.values()), default=0.0),
        }
        for key in ("mace_s", "opt_s", "graph_s", "io_s"):
            worker_metrics[key] = sum(metrics.get(key, 0.0) for metrics in stages.values())
        path = Path(ensure_directory(Path(self.output_path) / "metrics")) / f"worker_{self.worker_id}.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(worker_metrics, handle, indent=2)

    def run(self) -> None:
        """Keep a backend alive while processing complete queued batches."""
        if self.batch_plan_path:
            with open(self.batch_plan_path, encoding="utf-8") as handle:
                plan = json.load(handle)
            if plan["run_id"] != self.run_id:
                raise ValueError("Worker received a batch plan from a different run")
        elif self.fixed_one_batch:
            # Direct external Worker use still executes exactly one batch.
            from .batching import count_structure_atoms, describe_batch
            counts = {path: count_structure_atoms(path) for path in self.files}
            plan = {"max_batch_atoms": self.max_batch_atoms,
                    "batches": [describe_batch(self.files, counts, self.worker_id, self.max_batch_atoms)]}
        else:
            plan = build_batch_plan(
                self.files, self.batch_mode, self.batch_size, self.max_batch_atoms,
                self.structure_order, self.structure_order_seed,
                num_structures=self.num_structures,
            )
        self.max_batch_atoms = plan["max_batch_atoms"]
        batches = iter(self._iter_batches(plan))
        first_batch = next(batches, None)
        if first_batch is None:
            self._write_worker_metrics({}, [], 0.0, "completed")
            return

        a2g = AtomsToGraphs(r_edges=False, r_pbc=True, dtype=torch.float64)
        backend = create_backend(
            self.model, device=self.device, enable_cueq=self.cueq,
            use_fasteq=self.use_fasteq, compile_mode=self.compile_mode,
        )
        worker_start = time.perf_counter()
        stages = {}
        records = []
        status = "failed"
        metrics_dir = Path(ensure_directory(Path(self.output_path) / "metrics"))
        batch = first_batch
        try:
            while batch is not None:
                if str(self.device).startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats(self.device)
                record = self._run_complete_batch(batch, backend, a2g)
                with (metrics_dir / f"batch_{batch['batch_id']}.json").open("w", encoding="utf-8") as handle:
                    json.dump(record, handle, indent=2)
                records.append(record)
                for name, metrics in record["stages"].items():
                    merge_stage_metrics(stages.setdefault(name, {}), metrics)
                # next() may block; no batch graphs or optimizer states remain.
                batch = next(batches, None)
            status = "completed"
        finally:
            elapsed = time.perf_counter() - worker_start
            self._write_worker_metrics(stages, records, elapsed, status)
        logger.info(f"{self.worker_tag} Completed {len(records)} batches in {elapsed:.2f}s.")
