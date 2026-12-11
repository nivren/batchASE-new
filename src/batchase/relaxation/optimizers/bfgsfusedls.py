from __future__ import annotations

from contextlib import contextmanager, nullcontext
from datetime import datetime
import logging
import math
import os
from time import perf_counter
import torch
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
    schedule,
    tensorboard_trace_handler,
)

from ..optimizable import OptimizableBatch

logger = logging.getLogger(__name__)


def _debug_enabled() -> bool:
    return logger.isEnabledFor(logging.DEBUG) or logging.getLogger().isEnabledFor(logging.DEBUG)


def _ieee_div(a: float, b: float) -> float:
    """IEEE-754 scalar division matching NumPy/PyTorch (no ZeroDivisionError)."""
    if b != 0.0:
        return a / b
    if a > 0.0:
        return math.inf
    if a < 0.0:
        return -math.inf
    return math.nan


def _ieee_sqrt(x: float) -> float:
    """IEEE-754 scalar sqrt matching NumPy/PyTorch (negative inputs yield nan)."""
    if x >= 0.0:
        return math.sqrt(x)
    return math.nan


class BFGSFusedLS:
    """
    Port of BFGSLineSearch from bfgslinesearch.py, adapted to PyTorch
    and batched operations, mirroring lbfgs_torch.py structure.
    """

    _PROFILER_SECTIONS = (
        "hessian_update",
        "direction_calc",
        "host_device_transfer",
        "linesearch_state",
        "position_filter_update",
    )

    def __init__(
        self,
        optimizable_batch: OptimizableBatch,
        maxstep: float = 0.2,
        c1: float = 0.23,
        c2: float = 0.46,
        alpha: float = 10.0,
        stpmax: float = 50.0,
        device=None,
        early_stop: bool = False,
        use_profiler: bool = False,
        profiler_log_dir: str = "./log",
        profiler_schedule_config: dict = None,
        dtype: torch.dtype = torch.float64,
        f_upper_limit: float = 100.0,
    ):
        self.optimizable = optimizable_batch
        self.maxstep = maxstep
        self.c1 = c1
        self.c2 = c2
        self.alpha = alpha
        self.stpmax = stpmax
        self.nsteps = 0
        self.device = device if device is not None else optimizable_batch.device
        self.force_calls = 0
        self.early_stop = early_stop
        self.f_upper_limit = f_upper_limit
        self.use_profiler = use_profiler
        self.profiler_log_dir = profiler_log_dir
        self.profiler_schedule_config = profiler_schedule_config or {
            "wait": 0,
            "warmup": 0,
            "active": 1,
            "repeat": 1,
        }
        self.dtype = dtype
        self._profiler_cuda = bool(
            self.use_profiler
            and torch.device(self.device).type == "cuda"
            and torch.cuda.is_available()
        )
        self.reset_profiler_timings()

        self.converge_indices_list = None
        self.failed_indices_list = None

        self._eye_cache: dict[int, torch.Tensor] = {}
        self._layout_key = None
        self._refresh_layout()

        # The information from the previous round is useful for the current round's calculations.
        # These variables need to be updated according to new input when early stop is triggered.
        self.Hs = None
        self._H_buf = None
        self._H_initialized = None
        self.r0 = None
        self.g0 = None
        self._p_buf = None
        self.p_list = [None] * self._batch_size
        self.no_update_list = [False] * self._batch_size
        self.ls_completed = [True] * self._batch_size
        self.alpha_k_list = [0.0] * self._batch_size
        # True accepted optimization steps per structure (only incremented when a structure
        # finishes line search and actually updates its positions; excludes idle iterations).
        self.steps_taken = [0] * self._batch_size
        self.nsteps_list = [0] * self._batch_size
        self.ls_batch = LineSearchBatch(
            self.optimizable.batch_indices,
            device=self.device,
            dtype=self.dtype,
            batch_size=self._batch_size,
            idx_t=self._idx_t,
            gather_idx=self._gather_idx,
            scatter_idx=self._scatter_idx,
            dim=self._dim if self._is_homogeneous else None,
        )
        # Need to be recalculated when early stop is triggered
        self.forces = None
        self.energies = None

    def _refresh_layout(self) -> None:
        batch_indices = self.optimizable.batch_indices
        if self._layout_key is batch_indices:
            return
        self._layout_key = batch_indices
        self._batch_indices_dev = batch_indices.to(self.device)
        self._idx_t = self._batch_indices_dev.repeat_interleave(3)
        if hasattr(self.optimizable, "elem_per_group"):
            elem_per_group = self.optimizable.elem_per_group
        else:
            elem_per_group = torch.bincount(self._batch_indices_dev)
        self._elem_per_group_list = [int(x) for x in elem_per_group.detach().cpu().tolist()]
        self._batch_size = int(self.optimizable.batch_size)
        self._dims = [3 * n for n in self._elem_per_group_list]
        self._is_homogeneous = bool(
            self._batch_size > 0
            and len(self._dims) == self._batch_size
            and len(set(self._dims)) == 1
        )
        if self._is_homogeneous:
            self._dim = self._dims[0]
            self._gather_idx = torch.argsort(self._idx_t, stable=True)
            self._scatter_idx = torch.argsort(self._gather_idx)
            self._min_size_vec = torch.sqrt(
                torch.tensor(self._elem_per_group_list, device=self.device, dtype=self.dtype) * 1e-10
            )
            self._coord_indices = None
            self._row_indices = None
        else:
            self._dim = None
            self._gather_idx = None
            self._scatter_idx = None
            self._min_size_vec = None
            self._coord_indices = [
                torch.nonzero(self._idx_t == i, as_tuple=False).reshape(-1)
                for i in range(self._batch_size)
            ]
            self._row_indices = [
                torch.nonzero(self._batch_indices_dev == i, as_tuple=False).reshape(-1)
                for i in range(self._batch_size)
            ]
            self._min_size_list = [math.sqrt(n * 1e-10) for n in self._elem_per_group_list]

    def _get_eye(self, dim: int) -> torch.Tensor:
        eye = self._eye_cache.get(dim)
        if eye is None or eye.device != torch.device(self.device) or eye.dtype != self.dtype:
            eye = torch.eye(dim, device=self.device, dtype=self.dtype)
            self._eye_cache[dim] = eye
        return eye

    def reset_profiler_timings(self) -> None:
        """Reset optional timing accumulators without changing optimizer state."""
        self.profiler_timings = {f"{name}_s": 0.0 for name in self._PROFILER_SECTIONS}
        self.profiler_calls = {name: 0 for name in self._PROFILER_SECTIONS}

    def get_profiler_breakdown(self) -> dict:
        """Return JSON-serializable timing totals for the measured optimizer sections."""
        total_s = sum(self.profiler_timings.values())
        breakdown = {
            "enabled": bool(self.use_profiler),
            "measured_total_s": total_s,
            "measured_total_ms": total_s * 1000.0,
            "calls": dict(self.profiler_calls),
        }
        for name in self._PROFILER_SECTIONS:
            seconds = self.profiler_timings[f"{name}_s"]
            breakdown[f"{name}_s"] = seconds
            breakdown[f"{name}_ms"] = seconds * 1000.0
            breakdown[f"{name}_pct"] = 100.0 * seconds / total_s if total_s > 0.0 else 0.0
        return breakdown

    @contextmanager
    def _time_section(self, name: str):
        """Measure one opt-in section and expose it to torch.profiler."""
        if not self.use_profiler:
            yield
            return

        if self._profiler_cuda:
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        try:
            with record_function(f"bfgs::{name}"):
                try:
                    yield
                finally:
                    if self._profiler_cuda:
                        torch.cuda.synchronize(self.device)
        finally:
            elapsed = perf_counter() - start
            self.profiler_timings[f"{name}_s"] += elapsed
            self.profiler_calls[name] += 1

    def restart_from_earlystop(self, restart_indices, old_batch_indices):
        old_idx_t = old_batch_indices.to(self.device).repeat_interleave(3)
        old_is_hom = self._is_homogeneous
        old_gather = self._gather_idx
        old_dim = self._dim
        old_bs = self._batch_size

        self._refresh_layout()
        new_bs = self._batch_size
        r0_new = torch.zeros_like(self.optimizable.get_positions().reshape(-1), device=self.device)
        g0_new = torch.zeros_like(r0_new, device=self.device)

        Hs_new = []
        p_list_new = []
        no_update_list_new = []
        ls_completed_new = []
        steps_taken_new = []
        alpha_k_new = []

        if old_is_hom and self._is_homogeneous and old_dim == self._dim and self.r0 is not None:
            r0_old_b = self.r0[old_gather].view(old_bs, old_dim)
            g0_old_b = self.g0[old_gather].view(old_bs, old_dim)
            r0_new_b = torch.zeros((new_bs, self._dim), device=self.device, dtype=r0_new.dtype)
            g0_new_b = torch.zeros((new_bs, self._dim), device=self.device, dtype=g0_new.dtype)
            if restart_indices:
                idx_tensor = torch.tensor(restart_indices, device=self.device, dtype=torch.long)
                n_keep = len(restart_indices)
                r0_new_b[:n_keep] = r0_old_b[idx_tensor]
                g0_new_b[:n_keep] = g0_old_b[idx_tensor]
            r0_new = r0_new_b.reshape(-1)[self._scatter_idx]
            g0_new = g0_new_b.reshape(-1)[self._scatter_idx]
            for idx in restart_indices:
                Hs_new.append(self.Hs[idx] if self.Hs is not None else None)
                p_list_new.append(self.p_list[idx])
                no_update_list_new.append(self.no_update_list[idx])
                ls_completed_new.append(self.ls_completed[idx])
                steps_taken_new.append(self.steps_taken[idx])
                alpha_k_new.append(self.alpha_k_list[idx] if idx < len(self.alpha_k_list) else 0.0)
        else:
            for i, idx in enumerate(restart_indices):
                mask_old = (idx == old_idx_t)
                mask = (i == self._idx_t)
                Hs_new.append(self.Hs[idx] if self.Hs is not None else None)
                p_list_new.append(self.p_list[idx])
                no_update_list_new.append(self.no_update_list[idx])
                ls_completed_new.append(self.ls_completed[idx])
                steps_taken_new.append(self.steps_taken[idx])
                alpha_k_new.append(self.alpha_k_list[idx] if idx < len(self.alpha_k_list) else 0.0)
                if self.r0 is not None:
                    r0_new[mask] = self.r0[mask_old]
                    g0_new[mask] = self.g0[mask_old]

        for _ in range(len(Hs_new), new_bs):
            Hs_new.append(None)
            p_list_new.append(None)
            no_update_list_new.append(False)
            ls_completed_new.append(True)
            steps_taken_new.append(0)
            alpha_k_new.append(0.0)

        if self._is_homogeneous and new_bs > 0:
            D = self._dim
            eye_D = self._get_eye(D)
            H_buf = torch.empty((new_bs, D, D), device=self.device, dtype=self.dtype)
            H_init = [False] * new_bs
            p_buf = torch.zeros((new_bs, D), device=self.device, dtype=self.dtype)
            for i in range(new_bs):
                if Hs_new[i] is not None and Hs_new[i].shape == (D, D):
                    H_buf[i] = Hs_new[i]
                    H_init[i] = True
                else:
                    H_buf[i] = eye_D
                    H_init[i] = False
                if p_list_new[i] is not None and p_list_new[i].numel() == D:
                    p_buf[i] = p_list_new[i].to(self.device)
            self._H_buf = H_buf
            self._H_initialized = H_init
            self.Hs = [self._H_buf[i] if H_init[i] else None for i in range(new_bs)]
            self._p_buf = p_buf
            self.p_list = [
                self._p_buf[i] if p_list_new[i] is not None else None
                for i in range(new_bs)
            ]
        else:
            self._H_buf = None
            self._H_initialized = None
            self.Hs = Hs_new
            self._p_buf = None
            self.p_list = [
                p.to(self.device) if p is not None else None for p in p_list_new
            ]

        self.r0 = r0_new
        self.g0 = g0_new
        self.no_update_list = no_update_list_new
        self.ls_completed = ls_completed_new
        self.steps_taken = steps_taken_new
        self.alpha_k_list = alpha_k_new
        self.forces = None
        self.energies = None
        self.ls_batch.restart_from_earlystop(
            restart_indices=restart_indices,
            batch_indices_new=self.optimizable.batch_indices,
            batch_size=self._batch_size,
            idx_t=self._idx_t,
            gather_idx=self._gather_idx,
            scatter_idx=self._scatter_idx,
            dim=self._dim if self._is_homogeneous else None,
        )

    def _eval_fg(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single set_positions + single _predict pass returning (f_scaled, g_flat, raw_forces)."""
        self.optimizable.set_positions(x.reshape(-1, 3).to(self.device))
        self.force_calls += 1
        if hasattr(self.optimizable, "get_energies_and_forces"):
            raw_energies, raw_forces = self.optimizable.get_energies_and_forces()
        else:
            raw_energies = self.optimizable.get_potential_energies()
            raw_forces = self.optimizable.get_forces()
        raw_energies = raw_energies.to(self.device)
        raw_forces = raw_forces.to(self.device)
        f_scaled = raw_energies / self.alpha
        g_flat = -raw_forces.reshape(-1) / self.alpha
        return f_scaled, g_flat, raw_forces

    def step(self):
        self._refresh_layout()
        optimizable = self.optimizable
        B = self._batch_size
        idx_t = self._idx_t

        if self.forces is None and self.energies is None and hasattr(optimizable, "get_energies_and_forces"):
            raw_e, raw_f = optimizable.get_energies_and_forces()
            self.forces = raw_f.to(self.device)
            self.energies = (raw_e / self.alpha).to(self.device)
        else:
            if self.forces is None:
                self.forces = optimizable.get_forces().to(self.device)
        r = optimizable.get_positions().reshape(-1).to(self.device)
        g = -self.forces.reshape(-1) / self.alpha
        p0_list = self.p_list

        with self._time_section("hessian_update"):
            self.update(r, g, self.r0, self.g0, p0_list)

        if self.energies is None:
            self.energies = self.func(r)

        with self._time_section("direction_calc"):
            if self._is_homogeneous:
                D = self._dim
                g_b = g[self._gather_idx].view(B, D)
                p_cand = -torch.bmm(self._H_buf, g_b.unsqueeze(-1)).squeeze(-1)  # (B, D)
                p_size = torch.linalg.vector_norm(p_cand, dim=1)
                needs_scale = p_size <= self._min_size_vec
                safe_p_size = torch.where(needs_scale, p_size, torch.ones_like(p_size))
                scale = torch.where(
                    needs_scale,
                    self._min_size_vec / safe_p_size,
                    torch.ones_like(p_size),
                )
                p_cand = p_cand * scale.unsqueeze(-1)
                if self._p_buf is None or self._p_buf.shape != (B, D):
                    self._p_buf = p_cand
                elif all(self.ls_completed):
                    self._p_buf = p_cand
                else:
                    comp_mask = torch.tensor(
                        self.ls_completed, device=self.device, dtype=torch.bool
                    ).unsqueeze(-1)
                    self._p_buf = torch.where(comp_mask, p_cand, self._p_buf)
                self.p_list = [self._p_buf[i] for i in range(B)]
            else:
                for i in range(B):
                    if self.ls_completed[i]:
                        p = -torch.matmul(self.Hs[i], g[self._coord_indices[i]])
                        p_size = torch.linalg.vector_norm(p)
                        min_size = self._min_size_list[i]
                        if p_size <= min_size:
                            p = p * (min_size / p_size)
                        self.p_list[i] = p

        continue_search = [not elem for elem in self.ls_completed]
        p_input = self._p_buf if self._is_homogeneous else self.p_list
        (
            self.alpha_k_list,
            self.e_list,
            self.e0_list,
            self.no_update_list,
            self.ls_completed,
        ) = self.ls_batch._linesearch_batch(
            self.func,
            self.fprime,
            r,
            p_input,
            g,
            self.energies,
            None,
            maxstep=self.maxstep,
            c1=self.c1,
            c2=self.c2,
            stpmax=self.stpmax,
            continue_search=continue_search,
            profiler_section=self._time_section if self.use_profiler else None,
            eval_fg=self._eval_fg,
        )

        # Single compact H2D transfer for scalar step sizes (keeps bfgs::host_device_transfer metric active)
        with self._time_section("host_device_transfer"):
            alpha_vals = [
                0.0 if (not self.ls_completed[i] or self.alpha_k_list[i] is None)
                else float(self.alpha_k_list[i])
                for i in range(B)
            ]
            alpha_eff_gpu = torch.tensor(alpha_vals, device=self.device, dtype=self.dtype)
            comp_mask_gpu = torch.tensor(self.ls_completed, device=self.device, dtype=torch.bool)

        with self._time_section("position_filter_update"):
            if len(self.steps_taken) < B:
                self.steps_taken += [0] * (B - len(self.steps_taken))

            for i in range(B):
                if not self.ls_completed[i]:
                    continue
                if self.alpha_k_list[i] is None:
                    raise RuntimeError("LineSearch failed!")
                self.steps_taken[i] += 1

            if self._is_homogeneous:
                dr_b = alpha_eff_gpu.unsqueeze(-1) * self._p_buf
                dr_tensor = dr_b.reshape(-1)[self._scatter_idx]
            else:
                dr_tensor = torch.zeros_like(r)
                for i in range(B):
                    if not self.ls_completed[i]:
                        continue
                    dr_tensor[self._coord_indices[i]] = alpha_eff_gpu[i] * self.p_list[i]

        # Reuse forces/energies computed at the final line-search evaluation (avoids redundant
        # get_forces()/get_potential_energies() + compare_batches() syncs).
        last_eval = getattr(self.ls_batch, "_last_eval", None)
        if last_eval is not None:
            energies_cache, forces_cache = last_eval
        else:
            forces_cache = optimizable.get_forces()
            energies_cache = optimizable.get_potential_energies() / self.alpha

        # Vectorized masked update of self.forces and self.energies (zero nonzero/index_put syncs)
        row_comp_mask = comp_mask_gpu[self._batch_indices_dev].unsqueeze(-1)
        self.forces = torch.where(row_comp_mask, forces_cache, self.forces)
        self.energies = torch.where(comp_mask_gpu, energies_cache.reshape(-1), self.energies)

        with self._time_section("position_filter_update"):
            optimizable.set_positions((r + dr_tensor).reshape(-1, 3))

        self.r0 = r
        self.g0 = g

    def update(self, r, g, r0, g0, p0_list):
        B = self._batch_size

        if self.Hs is None:
            if self._is_homogeneous:
                D = self._dim
                self._H_buf = self._get_eye(D).unsqueeze(0).repeat(B, 1, 1).clone()
                self._H_initialized = [True] * B
                self.Hs = [self._H_buf[i] for i in range(B)]
            else:
                self.Hs = [
                    self._get_eye(self._dims[i]).clone()
                    for i in range(B)
                ]
            return

        if self._is_homogeneous and self._H_buf is not None:
            D = self._dim
            eye_D = self._get_eye(D)
            eligible = [False] * B
            for i in range(B):
                if not self._H_initialized[i]:
                    self._H_buf[i] = eye_D
                    self._H_initialized[i] = True
                    self.Hs[i] = self._H_buf[i]
                    continue
                if not self.ls_completed[i]:
                    continue
                if self.no_update_list[i] is True:
                    continue
                ak = self.alpha_k_list[i]
                if ak is None or float(ak) <= 0.0:
                    continue
                eligible[i] = True

            if not any(eligible):
                return

            g_b = g[self._gather_idx].view(B, D)
            g0_b = g0[self._gather_idx].view(B, D)
            r_b = r[self._gather_idx].view(B, D)
            r0_b = r0[self._gather_idx].view(B, D)

            p0_b = self._p_buf
            elig_gpu = torch.tensor(eligible, device=self.device, dtype=torch.bool)
            gp = (g_b * p0_b).sum(dim=1).abs()
            g0p = (g0_b * p0_b).sum(dim=1).abs()
            upd_mask = elig_gpu & ((gp - g0p) < 0.0)

            dr_b = (r_b - r0_b).unsqueeze(-1)  # (B, D, 1)
            dg_b = (g_b - g0_b).unsqueeze(-1)  # (B, D, 1)

            # O(B * D^2) algebraically exact rank-2 BFGS inverse-Hessian update:
            # (I - rho s y^T) H (I - rho y s^T) + rho s s^T
            # = H - rho (s (H y)^T + (H y) s^T) + rho (1 + rho y^T H y) s s^T
            dg_dr = torch.bmm(dg_b.transpose(1, 2), dr_b)  # (B, 1, 1)
            safe_dg_dr = torch.where(dg_dr != 0.0, dg_dr, torch.ones_like(dg_dr))
            rhok = torch.where(dg_dr == 0.0, torch.full_like(dg_dr, 1000.0), 1.0 / safe_dg_dr)
            rhok = torch.where(torch.isinf(rhok), torch.full_like(rhok, 1000.0), rhok)

            Hy = torch.bmm(self._H_buf, dg_b)  # (B, D, 1)
            yHy = torch.bmm(dg_b.transpose(1, 2), Hy)  # (B, 1, 1)
            dr_Hy = torch.bmm(dr_b, Hy.transpose(1, 2))  # (B, D, D)
            coeff = rhok * (1.0 + rhok * yHy)  # (B, 1, 1)
            H_cand = (
                self._H_buf
                - rhok * (dr_Hy + dr_Hy.transpose(1, 2))
                + coeff * torch.bmm(dr_b, dr_b.transpose(1, 2))
            )
            self._H_buf = torch.where(upd_mask.view(B, 1, 1), H_cand, self._H_buf)
            self.Hs = [self._H_buf[i] for i in range(B)]
            return

        # Heterogeneous fallback (uses precomputed _coord_indices, zero nonzero syncs)
        dr = r - r0
        dg = g - g0

        update_idx = []
        for i in range(B):
            if self.Hs[i] is None:
                self.Hs[i] = self._get_eye(self._dims[i]).clone()
                continue
            if not self.ls_completed[i]:
                continue
            if self.no_update_list[i] is True:
                continue
            ak = self.alpha_k_list[i]
            if ak is None or float(ak) <= 0.0:
                continue

            c_idx = self._coord_indices[i]
            cur_g = g[c_idx]
            cur_p0 = p0_list[i]
            cur_g0 = g0[c_idx]
            if not (abs(torch.dot(cur_g, cur_p0)) - abs(torch.dot(cur_g0, cur_p0)) < 0):
                continue
            update_idx.append(i)

        if not update_idx:
            return

        dim_groups: dict[int, list[int]] = {}
        for i in update_idx:
            dim_groups.setdefault(self._dims[i], []).append(i)

        BMM_DIM_THRESHOLD = 600
        for dim, indices in dim_groups.items():
            if len(indices) > 1 and dim < BMM_DIM_THRESHOLD:
                self._update_bmm(indices, dr, dg, dim)
            else:
                self._update_serial(indices, dr, dg)

    def _update_bmm(self, update_idx, dr, dg, dim):
        """Batched O(M * D^2) rank-2 BFGS inverse-Hessian update for same-dimension structures."""
        batch_H = torch.stack([self.Hs[i] for i in update_idx])  # (M, D, D)
        batch_dr = torch.stack([dr[self._coord_indices[i]].unsqueeze(-1) for i in update_idx])
        batch_dg = torch.stack([dg[self._coord_indices[i]].unsqueeze(-1) for i in update_idx])

        dg_dr = torch.bmm(batch_dg.transpose(1, 2), batch_dr)
        safe_dg_dr = torch.where(dg_dr != 0.0, dg_dr, torch.ones_like(dg_dr))
        rhok = torch.where(dg_dr == 0.0, torch.full_like(dg_dr, 1000.0), 1.0 / safe_dg_dr)
        rhok = torch.where(torch.isinf(rhok), torch.full_like(rhok, 1000.0), rhok)

        Hy = torch.bmm(batch_H, batch_dg)
        yHy = torch.bmm(batch_dg.transpose(1, 2), Hy)
        dr_Hy = torch.bmm(batch_dr, Hy.transpose(1, 2))
        coeff = rhok * (1.0 + rhok * yHy)
        H_new = (
            batch_H
            - rhok * (dr_Hy + dr_Hy.transpose(1, 2))
            + coeff * torch.bmm(batch_dr, batch_dr.transpose(1, 2))
        )

        for j, i in enumerate(update_idx):
            self.Hs[i] = H_new[j]

    def _update_serial(self, update_idx, dr, dg):
        """Serial O(D^2) rank-2 BFGS inverse-Hessian update."""
        for i in update_idx:
            c_idx = self._coord_indices[i]
            cur_dg = dg[c_idx]
            cur_dr = dr[c_idx]

            dg_dr = torch.dot(cur_dg, cur_dr)
            rhok = 1.0 / dg_dr
            if torch.isinf(rhok):
                rhok = torch.tensor(1000.0, device=self.device, dtype=self.dtype)

            Hy = torch.matmul(self.Hs[i], cur_dg)
            yHy = torch.dot(cur_dg, Hy)
            dr_Hy = cur_dr[:, None] * Hy[None, :]
            coeff = rhok * (1.0 + rhok * yHy)
            self.Hs[i] = (
                self.Hs[i]
                - rhok * (dr_Hy + dr_Hy.t())
                + coeff * (cur_dr[:, None] * cur_dr[None, :])
            )

    def func(self, x):
        self.optimizable.set_positions(x.reshape(-1, 3).to(self.device))
        return self.optimizable.get_potential_energies() / self.alpha

    def fprime(self, x):
        self.optimizable.set_positions(x.reshape(-1, 3).to(self.device))
        self.force_calls += 1
        forces = self.optimizable.get_forces().reshape(-1)
        return -forces / self.alpha

    def run(
        self,
        fmax=0.01,
        maxstep=None,
        steps=None,
        is_restart_earlystop=False,
        restart_indices=None,
        old_batch_indices=None,
        f_upper_limit=None,
    ):
        debug = _debug_enabled()
        if debug:
            logging.debug("Enter bfgsfusedlinesearch's main program.")
        if steps is not None and maxstep is None:
            maxstep = steps
        if maxstep is None:
            maxstep = 100
        self.fmax = fmax
        self.max_iter = maxstep
        if f_upper_limit is not None:
            self.f_upper_limit = f_upper_limit

        if is_restart_earlystop:
            self.restart_from_earlystop(restart_indices, old_batch_indices)

        _steps_before = list(self.steps_taken)

        iteration = 0
        max_forces = self.optimizable.get_max_forces(apply_constraint=True)
        if debug:
            logging.debug("Step   Fmax(eV/A)")

        # Run with profiler if enabled
        if self.use_profiler:
            activities = [ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(ProfilerActivity.CUDA)

            pid = os.getpid()
            with torch.profiler.profile(
                activities=activities,
                schedule=torch.profiler.schedule(
                    wait=self.profiler_schedule_config["wait"],
                    warmup=self.profiler_schedule_config["warmup"],
                    active=self.profiler_schedule_config["active"],
                    repeat=self.profiler_schedule_config["repeat"],
                ),
                on_trace_ready=tensorboard_trace_handler(
                    self.profiler_log_dir, worker_name=f"BFGSLS_{pid}"
                ),
                with_stack=True,
                profile_memory=True,
            ) as prof:
                while iteration < self.max_iter and not self.optimizable.converged(
                    forces=None,
                    fmax=self.fmax,
                    max_forces=max_forces,
                    f_upper_limit=self.f_upper_limit,
                ):
                    if self.early_stop and iteration > 0:
                        self.converge_indices_list = self.optimizable.converge_indices_list
                        self.failed_indices_list = getattr(
                            self.optimizable, "failed_indices_list", []
                        )
                        if len(self.converge_indices_list) > 0 or len(self.failed_indices_list) > 0:
                            if debug:
                                logging.debug(
                                    f"Early stopping at iteration {iteration} "
                                    f"(converged={len(self.converge_indices_list)}, failed={len(self.failed_indices_list)})"
                                )
                            break

                    if debug:
                        logging.debug(
                            f"{iteration} " + " ".join(f"{x:18.15g}" for x in max_forces.tolist())
                        )

                    self.step()
                    max_forces = self.optimizable.get_max_forces(
                        apply_constraint=True, forces=self.forces
                    )
                    iteration += 1
                    prof.step()
        else:
            while iteration < self.max_iter and not self.optimizable.converged(
                forces=None,
                fmax=self.fmax,
                max_forces=max_forces,
                f_upper_limit=self.f_upper_limit,
            ):
                if self.early_stop and iteration > 0:
                    self.converge_indices_list = self.optimizable.converge_indices_list
                    self.failed_indices_list = getattr(self.optimizable, "failed_indices_list", [])
                    if len(self.converge_indices_list) > 0 or len(self.failed_indices_list) > 0:
                        if debug:
                            logging.debug(
                                f"Early stopping at iteration {iteration} "
                                f"(converged={len(self.converge_indices_list)}, failed={len(self.failed_indices_list)})"
                            )
                        break

                if debug:
                    logging.debug(
                        f"{iteration} " + " ".join(f"{x:18.15g}" for x in max_forces.tolist())
                    )

                self.step()
                max_forces = self.optimizable.get_max_forces(
                    apply_constraint=True, forces=self.forces
                )
                iteration += 1

        if debug:
            logging.debug(
                f"{iteration} " + " ".join(f"{x:18.15g}" for x in max_forces.tolist())
            )

        # set predicted values to batch
        for name, value in self.optimizable.results.items():
            setattr(self.optimizable.batch, name, value)

        self.nsteps = iteration
        if len(_steps_before) < len(self.steps_taken):
            _steps_before.extend([0] * (len(self.steps_taken) - len(_steps_before)))
        self.nsteps_list = [
            cur - prev for cur, prev in zip(self.steps_taken, _steps_before)
        ]

        if self.early_stop:
            self.converge_indices_list = self.optimizable.converge_indices_list
            self.failed_indices_list = getattr(self.optimizable, "failed_indices_list", [])
            return self.converge_indices_list
        return self.optimizable.converged(
            forces=None,
            fmax=self.fmax,
            max_forces=max_forces,
            f_upper_limit=self.f_upper_limit,
        )


pymin = min
pymax = max


class LineSearch:
    """Pure Python float scalar More-Thuente line search (eliminates per-scalar tensor overhead)."""

    def __init__(self, xtol=1e-14, device="cpu", dtype=torch.float64):
        self.xtol = float(xtol)
        self.task = "START"
        self.device = device
        self.dtype = dtype
        self.isave = [0, 0]
        self.dsave = [0.0] * 13
        self.fc = 0
        self.gc = 0
        self.case = 0
        self.old_stp = 0.0
        self.bracket = False
        self._max_p_norm = 0.0
        self.pk = None

    def initialize(
        self,
        xk,
        pk,
        gfk,
        old_fval,
        old_old_fval,
        maxstep=0.2,
        c1=0.23,
        c2=0.46,
        xtrapl=1.1,
        xtrapu=4.0,
        stpmax=50.0,
        stpmin=1e-8,
        *,
        derphi0: float | None = None,
        max_p_norm: float | None = None,
        dim: int | None = None,
    ):
        self.stpmin = float(stpmin)
        self.stpmax = float(stpmax)
        self.xtrapl = float(xtrapl)
        self.xtrapu = float(xtrapu)
        self.maxstep = float(maxstep)
        self.old_stp = 0.0

        phi0 = float(old_fval.item()) if isinstance(old_fval, torch.Tensor) else float(old_fval)
        if derphi0 is None:
            self.pk = pk.to(self.device)
            gfk_t = gfk.to(self.device)
            derphi0_f = float(torch.dot(gfk_t, self.pk).item())
        else:
            derphi0_f = float(derphi0)

        if max_p_norm is None:
            p_t = self.pk if self.pk is not None else pk
            self._max_p_norm = float(
                p_t.reshape(-1, 3).pow(2).sum(dim=1).sqrt().max().item()
            )
        else:
            self._max_p_norm = float(max_p_norm)

        self.dim = int(dim) if dim is not None else int(len(pk))
        self.gms = math.sqrt(self.dim) * self.maxstep

        alpha1 = 1.0
        self.no_update = False
        self.gradient = True
        self.steps = []
        return alpha1, phi0, derphi0_f

    def prologue(self, fval, gval, pk_tensor, alpha1, *, derphi0: float | None = None):
        phi0 = float(fval.item()) if isinstance(fval, torch.Tensor) else float(fval)
        if derphi0 is None:
            derphi0_f = float(torch.dot(gval, pk_tensor).item())
        else:
            derphi0_f = float(derphi0)
        self.old_stp = float(alpha1)
        return phi0, derphi0_f

    def epilogue(self):
        pass

    def _line_search(
        self,
        func,
        myfprime,
        xk,
        pk,
        gfk,
        old_fval,
        old_old_fval,
        maxstep=0.2,
        c1=0.23,
        c2=0.46,
        xtrapl=1.1,
        xtrapu=4.0,
        stpmax=50.0,
        stpmin=1e-8,
        args=(),
    ):
        self.stpmin = float(stpmin)
        self.stpmax = float(stpmax)
        self.xtrapl = float(xtrapl)
        self.xtrapu = float(xtrapu)
        self.maxstep = float(maxstep)
        self.old_stp = 0.0

        xk_t = xk.to(self.device) if isinstance(xk, torch.Tensor) else torch.tensor(xk, dtype=self.dtype, device=self.device)
        pk_tensor = pk.to(self.device) if isinstance(pk, torch.Tensor) else torch.tensor(pk, dtype=self.dtype, device=self.device)
        gfk_tensor = gfk.to(self.device) if isinstance(gfk, torch.Tensor) else torch.tensor(gfk, dtype=self.dtype, device=self.device)
        self.pk = pk_tensor
        self._max_p_norm = float(pk_tensor.reshape(-1, 3).pow(2).sum(dim=1).sqrt().max().item())

        phi0 = float(old_fval.item()) if isinstance(old_fval, torch.Tensor) else float(old_fval)
        derphi0 = float(torch.dot(gfk_tensor, pk_tensor).item())
        self.dim = len(pk_tensor)
        self.gms = math.sqrt(self.dim) * self.maxstep
        alpha1 = 1.0
        self.no_update = False

        if isinstance(myfprime, tuple):
            fprime = myfprime[0]
            gradient = False
        else:
            fprime = myfprime
            gradient = True

        fval = phi0
        self.steps = []

        while True:
            stp = self.step(
                alpha1, phi0, derphi0, c1, c2, self.xtol, self.isave, self.dsave
            )

            if self.task[:2] == "FG":
                alpha1 = stp
                x_new = xk_t + stp * pk_tensor
                fval_t = func(x_new).to(self.device)
                fval = float(fval_t.item()) if isinstance(fval_t, torch.Tensor) else float(fval_t)
                self.fc += 1

                gval = fprime(x_new).to(self.device)
                if gradient:
                    self.gc += 1
                else:
                    self.fc += len(xk_t) + 1

                phi0 = fval
                derphi0 = float(torch.dot(gval, pk_tensor).item())
                self.old_stp = alpha1

                if self.no_update:
                    break
            else:
                break

        if self.task[:5] == "ERROR" or self.task[1:4] == "WARN":
            stp = None

        old_f_out = float(old_fval.item()) if isinstance(old_fval, torch.Tensor) else float(old_fval)
        return stp, fval, old_f_out, self.no_update

    def step(self, stp, f, g, c1, c2, xtol, isave, dsave):
        stp = float(stp)
        f = float(f)
        g = float(g)

        if self.task[:5] == "START":
            if stp < self.stpmin:
                self.task = "ERROR: STP .LT. minstep"
            if stp > self.stpmax:
                self.task = "ERROR: STP .GT. maxstep"
            if g >= 0.0:
                self.task = "ERROR: INITIAL G >= 0"
            if c1 < 0.0:
                self.task = "ERROR: c1 .LT. 0"
            if c2 < 0.0:
                self.task = "ERROR: c2 .LT. 0"
            if xtol < 0.0:
                self.task = "ERROR: XTOL .LT. 0"
            if self.stpmin < 0.0:
                self.task = "ERROR: minstep .LT. 0"
            if self.stpmax < self.stpmin:
                self.task = "ERROR: maxstep .LT. minstep"
            if self.task[:5] == "ERROR":
                return stp

            self.bracket = False
            stage = 1
            finit = f
            ginit = g
            gtest = c1 * ginit
            width = self.stpmax - self.stpmin
            width1 = width / 0.5

            stx = 0.0
            fx = finit
            gx = ginit
            sty = 0.0
            fy = finit
            gy = ginit
            stmin = 0.0
            stmax = stp + self.xtrapu * stp
            self.task = "FG"
            self.save(
                (
                    stage,
                    ginit,
                    gtest,
                    gx,
                    gy,
                    finit,
                    fx,
                    fy,
                    stx,
                    sty,
                    stmin,
                    stmax,
                    width,
                    width1,
                )
            )
            return self.determine_step(stp)

        self.bracket = self.isave[0] == 1
        stage = self.isave[1]
        (
            ginit,
            gtest,
            gx,
            gy,
            finit,
            fx,
            fy,
            stx,
            sty,
            stmin,
            stmax,
            width,
            width1,
        ) = self.dsave

        ftest = finit + stp * gtest
        if stage == 1 and f < ftest and g >= 0.0:
            stage = 2

        if self.bracket and (stp <= stmin or stp >= stmax):
            self.task = "WARNING: ROUNDING ERRORS PREVENT PROGRESS"
        if self.bracket and stmax - stmin <= self.xtol * stmax:
            self.task = "WARNING: XTOL TEST SATISFIED"
        if stp == self.stpmax and f <= ftest and g <= gtest:
            self.task = "WARNING: STP = maxstep"
        if stp == self.stpmin and (f > ftest or g >= gtest):
            self.task = "WARNING: STP = minstep"

        if (f < ftest or math.isclose(f, ftest, rel_tol=1e-6, abs_tol=1e-5)) and (
            abs(g) < c2 * (-ginit)
            or math.isclose(abs(g), c2 * (-ginit), rel_tol=1e-6, abs_tol=1e-5)
        ):
            self.task = "CONVERGENCE"

        if self.task[:4] == "WARN" or self.task[:4] == "CONV":
            self.save(
                (
                    stage,
                    ginit,
                    gtest,
                    gx,
                    gy,
                    finit,
                    fx,
                    fy,
                    stx,
                    sty,
                    stmin,
                    stmax,
                    width,
                    width1,
                )
            )
            return stp

        if stp == stx or not (math.isfinite(f) and math.isfinite(g) and math.isfinite(stp)):
            self.task = "WARNING: ROUNDING ERRORS PREVENT PROGRESS"
            self.save(
                (
                    stage,
                    ginit,
                    gtest,
                    gx,
                    gy,
                    finit,
                    fx,
                    fy,
                    stx,
                    sty,
                    stmin,
                    stmax,
                    width,
                    width1,
                )
            )
            return stx

        stx, sty, stp, gx, fx, gy, fy = self.update(
            stx, fx, gx, sty, fy, gy, stp, f, g, stmin, stmax
        )

        if self.bracket:
            if abs(sty - stx) >= 0.66 * width1:
                stp = stx + 0.5 * (sty - stx)
            width1 = width
            width = abs(sty - stx)

        if self.bracket:
            stmin = stx if stx < sty else sty
            stmax = sty if stx < sty else stx
        else:
            stmin = stp + self.xtrapl * (stp - stx)
            stmax = stp + self.xtrapu * (stp - stx)

        if stp < self.stpmin:
            stp = self.stpmin
        if stp > self.stpmax:
            stp = self.stpmax

        if stx == stp and stp == self.stpmax and stmin > self.stpmax:
            self.no_update = True

        if (self.bracket and stp < stmin or stp >= stmax) or (
            self.bracket and stmax - stmin < self.xtol * stmax
        ):
            stp = stx

        self.task = "FG"
        self.save(
            (
                stage,
                ginit,
                gtest,
                gx,
                gy,
                finit,
                fx,
                fy,
                stx,
                sty,
                stmin,
                stmax,
                width,
                width1,
            )
        )
        return stp

    def update(self, stx, fx, gx, sty, fy, gy, stp, fp, gp, stpmin, stpmax):
        sign = gp * _ieee_div(gx, abs(gx))

        if fp > fx:  # case1
            self.case = 1
            theta = 3.0 * _ieee_div(fx - fp, stp - stx) + gx + gp
            s = max(abs(theta), abs(gx), abs(gp))
            gamma = s * _ieee_sqrt(
                _ieee_div(theta, s) ** 2.0 - _ieee_div(gx, s) * _ieee_div(gp, s)
            )
            if stp < stx:
                gamma = -gamma
            p = (gamma - gx) + theta
            q = ((gamma - gx) + gamma) + gp
            r = _ieee_div(p, q)
            stpc = stx + r * (stp - stx)
            stpq = stx + (
                _ieee_div(gx, _ieee_div(fx - fp, stp - stx) + gx) / 2.0
            ) * (stp - stx)
            if abs(stpc - stx) < abs(stpq - stx):
                stpf = stpc
            else:
                stpf = stpc + (stpq - stpc) / 2.0
            self.bracket = True

        elif sign < 0.0:  # case2
            self.case = 2
            theta = 3.0 * _ieee_div(fx - fp, stp - stx) + gx + gp
            s = max(abs(theta), abs(gx), abs(gp))
            gamma = s * _ieee_sqrt(
                _ieee_div(theta, s) ** 2.0 - _ieee_div(gx, s) * _ieee_div(gp, s)
            )
            if stp > stx:
                gamma = -gamma
            p = (gamma - gp) + theta
            q = ((gamma - gp) + gamma) + gx
            r = _ieee_div(p, q)
            stpc = stp + r * (stx - stp)
            stpq = stp + _ieee_div(gp, gp - gx) * (stx - stp)
            if abs(stpc - stp) > abs(stpq - stp):
                stpf = stpc
            else:
                stpf = stpq
            self.bracket = True

        elif abs(gp) < abs(gx):  # case3
            self.case = 3
            theta = 3.0 * _ieee_div(fx - fp, stp - stx) + gx + gp
            s = max(abs(theta), abs(gx), abs(gp))
            disc = _ieee_div(theta, s) ** 2.0 - _ieee_div(gx, s) * _ieee_div(gp, s)
            gamma = s * _ieee_sqrt(disc if disc > 0.0 else 0.0)
            if stp > stx:
                gamma = -gamma
            p = (gamma - gp) + theta
            q = (gamma + (gx - gp)) + gamma
            r = _ieee_div(p, q)
            if r < 0.0 and gamma != 0.0:
                stpc = stp + r * (stx - stp)
            elif stp > stx:
                stpc = stpmax
            else:
                stpc = stpmin
            stpq = stp + _ieee_div(gp, gp - gx) * (stx - stp)

            if self.bracket:
                if abs(stpc - stp) < abs(stpq - stp):
                    stpf = stpc
                else:
                    stpf = stpq
                bound = stp + 0.66 * (sty - stp)
                if stp > stx:
                    stpf = bound if bound < stpf else stpf
                else:
                    stpf = bound if bound > stpf else stpf
            else:
                if abs(stpc - stp) > abs(stpq - stp):
                    stpf = stpc
                else:
                    stpf = stpq
                if stpf > stpmax:
                    stpf = stpmax
                if stpf < stpmin:
                    stpf = stpmin

        else:  # case4
            self.case = 4
            if self.bracket:
                theta = 3.0 * _ieee_div(fp - fy, sty - stp) + gy + gp
                s = max(abs(theta), abs(gy), abs(gp))
                gamma = s * _ieee_sqrt(
                    _ieee_div(theta, s) ** 2.0 - _ieee_div(gy, s) * _ieee_div(gp, s)
                )
                if stp > sty:
                    gamma = -gamma
                p = (gamma - gp) + theta
                q = ((gamma - gp) + gamma) + gy
                r = _ieee_div(p, q)
                stpf = stp + r * (sty - stp)
            elif stp > stx:
                stpf = stpmax
            else:
                stpf = stpmin

        if fp > fx:
            sty = stp
            fy = fp
            gy = gp
        else:
            if sign < 0.0:
                sty = stx
                fy = fx
                gy = gx
            stx = stp
            fx = fp
            gx = gp

        if not math.isfinite(stpf):
            stpf = 0.5 * (stx + sty) if self.bracket else stx

        stp = self.determine_step(stpf)
        return stx, sty, stp, gx, fx, gy, fy

    def determine_step(self, stp):
        dr = float(stp) - self.old_stp
        maxsteplength = abs(dr) * self._max_p_norm
        if maxsteplength >= self.maxstep and maxsteplength > 0.0:
            dr *= self.maxstep / maxsteplength
        return self.old_stp + dr

    def save(self, data):
        self.isave[0] = 1 if self.bracket else 0
        self.isave[1] = data[0]
        self.dsave = data[1:]


class LineSearchBatch:
    """
    GPU-resident vector ops + pure-Python scalar More-Thuente line search.
    Transfers only [B] scalars across PCIe (256-512 bytes/iter) instead of full
    position/force/direction arrays.
    """

    def __init__(
        self,
        batch_indices,
        device="cpu",
        dtype=torch.float64,
        *,
        batch_size: int | None = None,
        idx_t: torch.Tensor | None = None,
        gather_idx: torch.Tensor | None = None,
        scatter_idx: torch.Tensor | None = None,
        dim: int | None = None,
    ):
        self.device = device
        self.dtype = dtype
        self._configure_layout(
            batch_indices,
            batch_size=batch_size,
            idx_t=idx_t,
            gather_idx=gather_idx,
            scatter_idx=scatter_idx,
            dim=dim,
        )
        self.linesearch_list = [LineSearch(device="cpu", dtype=self.dtype) for _ in range(self.batch_size)]
        self.steps = [1.0] * self.batch_size
        self.phi0_values = [None] * self.batch_size
        self.derphi0_values = [None] * self.batch_size
        self._last_eval = None

    def _configure_layout(
        self,
        batch_indices,
        *,
        batch_size: int | None = None,
        idx_t: torch.Tensor | None = None,
        gather_idx: torch.Tensor | None = None,
        scatter_idx: torch.Tensor | None = None,
        dim: int | None = None,
    ) -> None:
        self.batch_indices = batch_indices.to(self.device)
        self.batch_indices_flatten = (
            idx_t.to(self.device)
            if idx_t is not None
            else self.batch_indices.repeat_interleave(3)
        )
        self.batch_size = (
            int(batch_size)
            if batch_size is not None
            else int(torch.unique(self.batch_indices).numel())
        )
        self._gather_idx = gather_idx
        self._scatter_idx = scatter_idx
        self._dim = dim
        if self._gather_idx is None:
            self._coord_indices = [
                torch.nonzero(self.batch_indices_flatten == i, as_tuple=False).reshape(-1)
                for i in range(self.batch_size)
            ]
        else:
            self._coord_indices = None

    def restart_from_earlystop(
        self,
        restart_indices,
        batch_indices_new,
        *,
        batch_size: int | None = None,
        idx_t: torch.Tensor | None = None,
        gather_idx: torch.Tensor | None = None,
        scatter_idx: torch.Tensor | None = None,
        dim: int | None = None,
    ):
        self._configure_layout(
            batch_indices_new,
            batch_size=batch_size,
            idx_t=idx_t,
            gather_idx=gather_idx,
            scatter_idx=scatter_idx,
            dim=dim,
        )

        linesearch_list_new = []
        steps_new = []
        phi0_values_new = []
        derphi0_values_new = []

        for idx in restart_indices:
            linesearch_list_new.append(self.linesearch_list[idx])
            steps_new.append(self.steps[idx])
            phi0_values_new.append(self.phi0_values[idx])
            derphi0_values_new.append(self.derphi0_values[idx])

        for _ in range(len(restart_indices), self.batch_size):
            linesearch_list_new.append(LineSearch(device="cpu", dtype=self.dtype))
            steps_new.append(1.0)
            phi0_values_new.append(None)
            derphi0_values_new.append(None)

        self.linesearch_list = linesearch_list_new
        self.steps = steps_new
        self.phi0_values = phi0_values_new
        self.derphi0_values = derphi0_values_new
        self._last_eval = None

    def _linesearch_batch(
        self,
        func,
        myfprime,
        xk,
        pk,
        gfk,
        old_fval,
        old_old_fval,
        maxstep=0.2,
        c1=0.23,
        c2=0.46,
        xtrapl=1.1,
        xtrapu=4.0,
        stpmax=50.0,
        stpmin=1e-8,
        continue_search=None,
        max_iter=15,
        profiler_section=None,
        eval_fg=None,
    ):
        B = self.batch_size
        debug = _debug_enabled()

        if continue_search is None:
            continue_search = [False] * B
            self.linesearch_list = [LineSearch(device="cpu", dtype=self.dtype) for _ in range(B)]
        else:
            assert len(continue_search) == B
            for i in range(B):
                if not continue_search[i]:
                    self.linesearch_list[i] = LineSearch(device="cpu", dtype=self.dtype)

        work_device = xk.device if isinstance(xk, torch.Tensor) else torch.device(self.device)
        idx_t = (
            self.batch_indices_flatten
            if self.batch_indices_flatten.device == work_device
            else self.batch_indices_flatten.to(work_device)
        )

        use_hom = (
            self._gather_idx is not None
            and self._dim is not None
            and isinstance(pk, torch.Tensor)
            and pk.dim() == 2
            and pk.shape == (B, self._dim)
        )
        if use_hom:
            D = self._dim
            gather_idx = (
                self._gather_idx
                if self._gather_idx.device == work_device
                else self._gather_idx.to(work_device)
            )
            scatter_idx = (
                self._scatter_idx
                if self._scatter_idx.device == work_device
                else self._scatter_idx.to(work_device)
            )
            p_b = pk if pk.device == work_device else pk.to(work_device)
            xk_b = xk[gather_idx].view(B, D)
            gfk_b = gfk[gather_idx].view(B, D)
        else:
            coord_indices = (
                self._coord_indices
                if self._coord_indices is not None
                else [torch.nonzero(idx_t == i, as_tuple=False).reshape(-1) for i in range(B)]
            )
            pk_flat = torch.empty_like(xk)
            if isinstance(pk, torch.Tensor) and pk.dim() == 2:
                for i in range(B):
                    pk_flat[coord_indices[i]] = pk[i].to(work_device)
            else:
                for i in range(B):
                    pk_flat[coord_indices[i]] = pk[i].to(work_device)

        # Compute initial scalar quantities (old_fval, derphi0, max_p_norm) in ONE GPU->CPU transfer
        needs_init = not all(continue_search)
        transfer_ctx_factory = (
            (lambda: profiler_section("host_device_transfer"))
            if profiler_section is not None
            else nullcontext
        )
        ls_ctx_factory = (
            (lambda: profiler_section("linesearch_state"))
            if profiler_section is not None
            else nullcontext
        )

        with transfer_ctx_factory():
            if isinstance(old_fval, torch.Tensor):
                old_fval_t = old_fval.reshape(-1)
            else:
                old_fval_t = torch.tensor(old_fval, device=work_device, dtype=self.dtype).reshape(-1)

            if needs_init:
                if use_hom:
                    derphi0_init_t = (gfk_b * p_b).sum(dim=1)
                    max_p_norm_t = p_b.view(B, -1, 3).pow(2).sum(dim=-1).sqrt().amax(dim=1)
                else:
                    derphi0_init_t = torch.zeros(B, device=work_device, dtype=self.dtype)
                    derphi0_init_t.scatter_add_(0, idx_t, gfk * pk_flat)
                    max_p_norm_t = torch.tensor(
                        [
                            float(
                                pk_flat[coord_indices[i]]
                                .reshape(-1, 3)
                                .pow(2)
                                .sum(dim=1)
                                .sqrt()
                                .max()
                                .item()
                            )
                            for i in range(B)
                        ],
                        device=work_device,
                        dtype=self.dtype,
                    )
                init_scalars = torch.stack(
                    [old_fval_t.to(self.dtype), derphi0_init_t.to(self.dtype), max_p_norm_t.to(self.dtype)],
                    dim=0,
                ).detach().cpu().tolist()
                old_fval_cpu, derphi0_init_cpu, max_p_norm_cpu = init_scalars
            else:
                old_fval_cpu = old_fval_t.detach().cpu().tolist()
                derphi0_init_cpu = None
                max_p_norm_cpu = None

        completed = [False] * B
        iter_count = 0
        self._last_eval = None

        with ls_ctx_factory():
            if needs_init:
                for i in range(B):
                    if continue_search[i]:
                        continue
                    ls = self.linesearch_list[i]
                    dim_i = D if use_hom else int(coord_indices[i].numel())
                    alpha1, phi0, derphi0 = ls.initialize(
                        None,
                        None,
                        None,
                        old_fval_cpu[i],
                        old_old_fval,
                        maxstep,
                        c1,
                        c2,
                        xtrapl,
                        xtrapu,
                        stpmax,
                        stpmin,
                        derphi0=derphi0_init_cpu[i],
                        max_p_norm=max_p_norm_cpu[i],
                        dim=dim_i,
                    )
                    self.steps[i] = alpha1
                    self.phi0_values[i] = phi0
                    self.derphi0_values[i] = derphi0

        while True:
            # 1. Advance scalar More-Thuente line search state on CPU
            with ls_ctx_factory():
                for i in range(B):
                    if completed[i]:
                        continue
                    ls = self.linesearch_list[i]
                    if ls.fc > max_iter:
                        completed[i] = True
                        if debug:
                            logging.debug(f"LineSearchBatch[{i}] reached max_iter: {max_iter}")
                        continue
                    stp = ls.step(
                        self.steps[i],
                        self.phi0_values[i],
                        self.derphi0_values[i],
                        c1,
                        c2,
                        ls.xtol,
                        ls.isave,
                        ls.dsave,
                    )
                    if ls.task[:2] == "FG":
                        self.steps[i] = stp
                    else:
                        completed[i] = True

            # 2. Construct trial coordinates on GPU (single 256-byte H2D for steps)
            with transfer_ctx_factory():
                steps_gpu = torch.tensor(self.steps, device=work_device, dtype=self.dtype)

            with ls_ctx_factory():
                if use_hom:
                    x_new_batch = (xk_b + steps_gpu.unsqueeze(-1) * p_b).reshape(-1)[scatter_idx]
                else:
                    x_new_batch = xk + steps_gpu[idx_t] * pk_flat

            # Evaluate energy & gradient (fused single _predict pass when available)
            if eval_fg is not None:
                f_batch, g_batch, raw_forces = eval_fg(x_new_batch)
                self._last_eval = (f_batch, raw_forces)
            else:
                f_batch = func(x_new_batch)
                g_batch = myfprime(x_new_batch)

            # Compute batched directional derivative on GPU and transfer ONLY 2*B scalars (512 bytes)
            with ls_ctx_factory():
                if use_hom:
                    derphi_gpu = (g_batch[gather_idx].view(B, D) * p_b).sum(dim=1)
                else:
                    derphi_gpu = torch.zeros(B, device=work_device, dtype=self.dtype)
                    derphi_gpu.scatter_add_(0, idx_t, g_batch * pk_flat)

            with transfer_ctx_factory():
                fg_scalars = torch.stack(
                    [f_batch.reshape(-1).to(self.dtype), derphi_gpu.to(self.dtype)],
                    dim=0,
                ).detach().cpu().tolist()
                f_cpu, derphi_cpu = fg_scalars

            # 3. Update scalar line search state on CPU
            with ls_ctx_factory():
                for i in range(B):
                    ls = self.linesearch_list[i]
                    if ls.task[:2] == "FG":
                        ls.fc += 1
                        phi0, derphi0 = ls.prologue(
                            f_cpu[i], None, None, self.steps[i], derphi0=derphi_cpu[i]
                        )
                        self.phi0_values[i] = phi0
                        self.derphi0_values[i] = derphi0
                        if ls.no_update:
                            completed[i] = True
                    else:
                        completed[i] = True

            iter_count += 1
            if debug:
                logging.debug(f"LineSearchBatch iter: {iter_count}: alpha: {self.steps}")
            if any(completed):
                break

        alpha_results = []
        e_result = []
        e0_result = []
        no_update_result = []

        with ls_ctx_factory():
            for i in range(B):
                ls = self.linesearch_list[i]
                if ls.task[:5] == "ERROR" or ls.task[1:4] == "WARN":
                    stp = 1.0
                else:
                    stp = float(self.steps[i])
                alpha_results.append(stp)
                e_result.append(self.phi0_values[i])
                e0_result.append(old_fval_cpu[i])
                no_update_result.append(ls.no_update)

        if debug:
            logging.debug(
                f"LineSearchBatch finished in {iter_count} iterations. "
                f"LineSearch Status: {completed}"
            )

        return alpha_results, e_result, e0_result, no_update_result, completed
