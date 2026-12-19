"""
MACE batch inference potential adapter for batchASE.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Sequence
import numpy as np
import torch

from ..kernels import get_pbc_graph_kernel
from ..utils import format_device_label
from .base import BatchPotential

logger = logging.getLogger("batchase.potentials.mace")


def _atomic_one_hot(atomic_numbers, z_table, device, dtype):
    from mace.tools import atomic_numbers_to_indices, to_one_hot

    indices = atomic_numbers_to_indices(
        atomic_numbers.to("cpu"), z_table=z_table
    )
    one_hot = to_one_hot(
        torch.tensor(indices, dtype=torch.long).unsqueeze(-1),
        num_classes=len(z_table),
    ).to(device)
    return one_hot.to(dtype)


def _build_z_onehot_lut(z_table, device, dtype):
    """Prebuild a dense [max_Z + 1, num_classes] one-hot lookup table on target device."""
    zs = getattr(z_table, "zs", z_table)
    if not isinstance(zs, (list, tuple)) or len(zs) == 0:
        return None
    try:
        z_ints = [int(z) for z in zs]
    except (TypeError, ValueError):
        return None
    if min(z_ints) < 0 or max(z_ints) > 256:
        return None
    lut = torch.zeros((max(z_ints) + 1, len(z_ints)), device=device, dtype=dtype)
    for idx, z in enumerate(z_ints):
        lut[z, idx] = 1.0
    return lut


def _swap_edge_rows(edge_index):
    """Swap edge rows so edge_index[0]=sender, edge_index[1]=receiver."""
    return edge_index.flip(0)


class _GraphView:
    __slots__ = ("pos", "cell", "natoms", "atomic_numbers", "batch", "ptr")

    def __init__(self, pos, cell, natoms, atomic_numbers, batch, ptr):
        self.pos = pos
        self.cell = cell.view(-1, 3, 3)
        self.natoms = natoms
        self.atomic_numbers = atomic_numbers
        self.batch = batch
        self.ptr = ptr

    def __getitem__(self, key):
        return getattr(self, key)


class MACEBatchBackend:
    """MACE batched potential adapter implementing BatchPotential."""

    def __init__(
        self,
        model: Optional[str] = None,
        loader: str = "off",
        device: str = "cuda",
        default_dtype: str = "float64",
        enable_cueq: bool = False,
        use_fasteq: bool = False,
        neighbor: str = "auto",
        use_compile: bool = False,
        compile_mode: Optional[str] = None,
        calculator=None,
        **mace_kwargs,
    ):
        self.kind = "mace"
        self.loader_hint = loader
        self.neighbor = neighbor
        self.default_dtype = default_dtype
        self.dtype = torch.float64 if default_dtype == "float64" else torch.float32
        self.device = torch.device(device)
        effective_compile_mode = compile_mode if compile_mode is not None else ("default" if use_compile else None)
        self.compile_mode = effective_compile_mode
        self.use_compile = effective_compile_mode is not None

        # Process-level FastEq switch in cuequivariance_torch
        try:
            import cuequivariance_torch as cuet
            if hasattr(cuet, "set_fasteq_enabled"):
                cuet.set_fasteq_enabled(use_fasteq)
                self.cuet_fasteq_active = (
                    cuet.fasteq_enabled() if hasattr(cuet, "fasteq_enabled") else bool(use_fasteq)
                )
            else:
                logger.warning(
                    "cuequivariance_torch does not provide set_fasteq_enabled(); "
                    "skipping process-level FastEq toggle (use_fasteq=%s).",
                    use_fasteq,
                )
                self.cuet_fasteq_active = False
        except ImportError:
            self.cuet_fasteq_active = False

        if calculator is None:
            loader_fn, model_value = self._resolve_mace_loader(loader, model)
            # Device passed to the mace loaders must be "cuda" without index for conv_fusion=(device=="cuda")
            _mace_dev = str(device).split(":")[0] if str(device).startswith("cuda") else str(device)
            try:
                calculator = loader_fn(
                    model=model_value,
                    device=_mace_dev,
                    default_dtype=default_dtype,
                    enable_cueq=enable_cueq,
                    compile_mode=effective_compile_mode,
                    **mace_kwargs,
                )
            except Exception as e:
                if effective_compile_mode is not None:
                    logger.warning(
                        "Failed to initialize MACE with compile_mode=%s: %s. Falling back to uncompiled model.",
                        effective_compile_mode,
                        e,
                    )
                    self.use_compile = False
                    self.compile_mode = None
                    calculator = loader_fn(
                        model=model_value,
                        device=_mace_dev,
                        default_dtype=default_dtype,
                        enable_cueq=enable_cueq,
                        compile_mode=None,
                        **mace_kwargs,
                    )
                else:
                    raise
        self.calculator = calculator
        self.model = calculator.models[0]
        self.z_table = calculator.z_table
        self._z_onehot_lut = _build_z_onehot_lut(
            self.z_table, self.device, self.dtype
        )

        r_max = getattr(self.model, "r_max", None)
        if r_max is None:
            raise RuntimeError("Model does not contain 'r_max' buffer.")
        self.r_max = float(r_max)
        self.mace_time: float = 0.0
        self.graph_time: float = 0.0
        self.forward_calls: int = 0

        logger.info(
            "MACEBatchBackend initialized: device=%s dtype=%s r_max=%.2f neighbor=%s enable_cueq=%s use_fasteq=%s compile_mode=%s",
            format_device_label(self.device),
            self.dtype,
            self.r_max,
            self.neighbor,
            enable_cueq,
            use_fasteq,
            self.compile_mode,
        )

    @staticmethod
    def _resolve_mace_loader(loader: str, model: Optional[str]):
        """Map (loader hint, model spec) to (mace loader function, model value).

        - "off": MACE-OFF23 family (organic elements only). model None keeps the
          legacy batchASE default "small".
        - "mp": MACE-MP family (89 elements incl. Li). model None uses the mace_mp
          default (mace-mpa-0-medium, bundled with mace>=0.3.16 / cached).

        Function-level imports keep ``unittest.mock.patch("mace.calculators.mace_off", ...)``
        style patching effective in tests.
        """
        if loader == "mp":
            from mace.calculators import mace_mp

            return mace_mp, model
        if loader == "off":
            from mace.calculators import mace_off

            return mace_off, ("small" if model is None else str(model))
        raise ValueError(f"Unknown MACE loader hint: '{loader}' (expected 'off' or 'mp')")

    def _run_neighbor_kernel(self, pos, cell, natoms, atomic_numbers, batch, ptr):
        gbatch = _GraphView(
            pos=pos,
            cell=cell,
            natoms=natoms,
            atomic_numbers=atomic_numbers,
            batch=batch,
            ptr=ptr,
        )
        kernel_fn = get_pbc_graph_kernel(self.neighbor)
        edge_index, unit_shifts, num_neighbors = kernel_fn(
            gbatch, radius=self.r_max, pbc=[True, True, True], dtype=self.dtype
        )
        return edge_index, unit_shifts, num_neighbors

    def _build_inputs(self, pos, cell, natoms, atomic_numbers, batch, ptr):
        pos = pos.to(device=self.device, dtype=self.dtype).clone()
        cell = cell.to(device=self.device, dtype=self.dtype).view(-1, 3).clone()
        natoms = natoms.to(self.device)
        atomic_numbers = atomic_numbers.to(self.device)
        batch = batch.to(self.device)
        ptr = ptr.to(self.device)

        edge_index, unit_shifts, _ = self._run_neighbor_kernel(
            pos, cell, natoms, atomic_numbers, batch, ptr
        )
        edge_index = _swap_edge_rows(edge_index)
        sender = edge_index[0]
        if unit_shifts.dtype != self.dtype:
            unit_shifts = unit_shifts.to(self.dtype)
        cell_b = cell.view(-1, 3, 3)
        edge_cells = torch.index_select(cell_b, 0, torch.index_select(batch, 0, sender))
        shifts = (unit_shifts.unsqueeze(-1) * edge_cells).sum(dim=1)

        if (
            self._z_onehot_lut is not None
            and atomic_numbers.device == self._z_onehot_lut.device
            and atomic_numbers.dtype in (torch.int64, torch.int32)
        ):
            idx_z = (
                atomic_numbers
                if atomic_numbers.dtype == torch.int64
                else atomic_numbers.long()
            )
            node_attrs = torch.index_select(self._z_onehot_lut, 0, idx_z)
        else:
            node_attrs = _atomic_one_hot(
                atomic_numbers, self.z_table, self.device, self.dtype
            )
        return {
            "positions": pos,
            "cell": cell,
            "batch": batch,
            "ptr": ptr,
            "edge_index": edge_index,
            "unit_shifts": unit_shifts,
            "shifts": shifts,
            "node_attrs": node_attrs,
        }

    def build_inputs(self, gbatch) -> dict:
        return self._build_inputs(
            pos=gbatch["pos"],
            cell=gbatch["cell"],
            natoms=gbatch["natoms"],
            atomic_numbers=gbatch["atomic_numbers"],
            batch=gbatch["batch"],
            ptr=gbatch["ptr"],
        )

    def build_inputs_from_atoms(self, atoms_list: Sequence) -> dict:
        natoms = torch.tensor([len(a) for a in atoms_list], dtype=torch.long)
        positions = torch.from_numpy(
            np.concatenate([np.asarray(a.get_positions()) for a in atoms_list])
        )
        cell = torch.from_numpy(
            np.stack([np.asarray(a.get_cell(complete=True)) for a in atoms_list])
        )
        atomic_numbers = torch.from_numpy(
            np.concatenate([np.asarray(a.get_atomic_numbers()) for a in atoms_list])
        )
        batch = torch.repeat_interleave(
            torch.arange(len(atoms_list), dtype=torch.long), natoms
        )
        ptr = torch.cat(
            [torch.tensor([0], dtype=torch.long), natoms.cumsum(0)]
        )
        return self._build_inputs(
            pos=positions,
            cell=cell,
            natoms=natoms,
            atomic_numbers=atomic_numbers,
            batch=batch,
            ptr=ptr,
        )

    def _forward(self, inputs: dict, compute_stress: bool) -> dict:
        out = self.model(
            inputs,
            compute_stress=compute_stress,
            training=False,
        )
        results = {
            "energy": out["energy"].unsqueeze(-1).detach().to(torch.float64),
            "forces": out["forces"].detach().to(torch.float64),
        }
        if compute_stress:
            results["stress"] = out["stress"].detach().to(torch.float64)
        return results

    def predict(self, gbatch, compute_stress: bool = False) -> dict:
        t0 = time.perf_counter()
        inputs = self.build_inputs(gbatch)
        t1 = time.perf_counter()
        results = self._forward(inputs, compute_stress)
        t2 = time.perf_counter()
        self.graph_time += (t1 - t0)
        self.mace_time += (t2 - t1)
        self.forward_calls += 1
        return results

    def predict_from_atoms(self, atoms_list: Sequence, compute_stress: bool = False) -> dict:
        t0 = time.perf_counter()
        inputs = self.build_inputs_from_atoms(atoms_list)
        t1 = time.perf_counter()
        results = self._forward(inputs, compute_stress)
        t2 = time.perf_counter()
        self.graph_time += (t1 - t0)
        self.mace_time += (t2 - t1)
        self.forward_calls += 1
        return results
