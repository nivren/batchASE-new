"""
Hygon DCU / AMD ROCm HIP implementation wrapper for outer-product PBC radius graph.
"""

from __future__ import annotations

import logging
from typing import List, Optional
import torch

from ...neighbors.pbc import compute_rep_per_image, sanitize_pbc_flags

logger = logging.getLogger("batchase.kernels.hip")

_HIP_EXT = None
_HIP_EXT_CHECKED = False


def is_hip_available() -> bool:
    """Check if ROCm / HIP environment is available."""
    if not torch.cuda.is_available():
        return False
    return getattr(torch.version, "hip", None) is not None


def get_hip_extension():
    """Return compiled native ``pbc_graph_outer_hip`` extension if installed."""
    global _HIP_EXT, _HIP_EXT_CHECKED
    if _HIP_EXT_CHECKED:
        return _HIP_EXT
    _HIP_EXT_CHECKED = True
    try:
        import pbc_graph_outer_hip as ext

        _HIP_EXT = ext
        logger.debug("Loaded precompiled pbc_graph_outer_hip extension.")
    except ImportError:
        _HIP_EXT = None
        logger.warning(
            "Native pbc_graph_outer_hip extension is not installed; "
            "falling back to chunked vectorized PyTorch PBC graph on HIP/DCU."
        )
    return _HIP_EXT


def _radius_graph_pbc_torch_vectorized(
    data,
    radius: float,
    pbc: List[bool],
    dtype: torch.dtype = torch.float64,
    shift_chunk_size: int = 27,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Chunked vectorized PyTorch PBC radius graph fallback for GPU/DCU tensors.

    Avoids per-shift Python GPU->CPU syncs (unlike ``pbc_cpu.py``) while
    bounding temporary memory by processing periodic shifts in fixed chunks.
    """
    device = data.pos.device
    batch_size = int(len(data.natoms))

    atom_pos = data.pos.to(dtype)
    cell = data.cell.to(dtype)
    num_atoms_per_image = data.natoms.to(torch.long)
    num_atoms_per_image_sqr = num_atoms_per_image * num_atoms_per_image

    index_offset = torch.cumsum(num_atoms_per_image, dim=0) - num_atoms_per_image
    index_offset_expand = torch.repeat_interleave(index_offset, num_atoms_per_image_sqr)
    num_atoms_per_image_expand = torch.repeat_interleave(
        num_atoms_per_image, num_atoms_per_image_sqr
    )

    num_atom_pairs = int(num_atoms_per_image_sqr.sum().item())
    index_sqr_offset = (
        torch.cumsum(num_atoms_per_image_sqr, dim=0) - num_atoms_per_image_sqr
    )
    index_sqr_offset = torch.repeat_interleave(index_sqr_offset, num_atoms_per_image_sqr)
    atom_count_sqr = torch.arange(num_atom_pairs, device=device) - index_sqr_offset

    index1 = (
        torch.div(atom_count_sqr, num_atoms_per_image_expand, rounding_mode="floor")
        + index_offset_expand
    )
    index2 = (atom_count_sqr % num_atoms_per_image_expand) + index_offset_expand

    pos1 = torch.index_select(atom_pos, 0, index1)
    pos2 = torch.index_select(atom_pos, 0, index2)
    base_diff = pos1 - pos2  # [P, 3]
    same_atom = index1 == index2

    rep = compute_rep_per_image(cell, radius, pbc, dtype)
    max_rep = rep.max(dim=0).values.detach().cpu().tolist()

    u0 = torch.arange(-max_rep[0], max_rep[0] + 1, device=device, dtype=dtype) if pbc[0] else torch.zeros(1, device=device, dtype=dtype)
    u1 = torch.arange(-max_rep[1], max_rep[1] + 1, device=device, dtype=dtype) if pbc[1] else torch.zeros(1, device=device, dtype=dtype)
    u2 = torch.arange(-max_rep[2], max_rep[2] + 1, device=device, dtype=dtype) if pbc[2] else torch.zeros(1, device=device, dtype=dtype)
    unit_cell_all = torch.cartesian_prod(u0, u1, u2)  # [M, 3]
    total_shifts = int(unit_cell_all.shape[0])

    # Precompute cartesian shifts [B, M, 3] once
    shifts_b = torch.matmul(unit_cell_all.unsqueeze(0), cell)  # [B, M, 3]

    eps = 1e-12 if dtype == torch.float64 else 1e-8
    radius_sq = float(radius) * float(radius)

    all_src = []
    all_dst = []
    all_uc = []

    for start in range(0, total_shifts, shift_chunk_size):
        end = min(start + shift_chunk_size, total_shifts)
        chunk_uc = unit_cell_all[start:end]  # [C, 3]
        chunk_c = end - start

        # [B, C, 3] -> [P, C, 3]
        chunk_shifts = shifts_b[:, start:end, :]
        offsets = torch.repeat_interleave(chunk_shifts, num_atoms_per_image_sqr, dim=0)

        diff = base_diff.unsqueeze(1) - offsets  # [P, C, 3]
        dist_sq = (diff * diff).sum(dim=-1)  # [P, C]

        mask = (dist_sq <= radius_sq) & (dist_sq > eps)
        is_zero_chunk = (chunk_uc == 0).all(dim=-1)  # [C]
        if is_zero_chunk.any().item():
            mask = mask & ~(same_atom.unsqueeze(1) & is_zero_chunk.unsqueeze(0))

        pair_idx, shift_idx = torch.nonzero(mask, as_tuple=True)
        if pair_idx.numel() > 0:
            all_src.append(index2.index_select(0, pair_idx))
            all_dst.append(index1.index_select(0, pair_idx))
            all_uc.append(chunk_uc.index_select(0, shift_idx))

    if all_src:
        edge_src = torch.cat(all_src, dim=0)
        edge_dst = torch.cat(all_dst, dim=0)
        edge_index = torch.stack([edge_src, edge_dst], dim=0)
        unit_cell = torch.cat(all_uc, dim=0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        unit_cell = torch.zeros((0, 3), dtype=dtype, device=device)

    batch_idx = torch.repeat_interleave(
        torch.arange(batch_size, device=device), num_atoms_per_image
    )
    dst_batch = (
        batch_idx[edge_index[1]]
        if edge_index.shape[1] > 0
        else torch.zeros(0, dtype=torch.long, device=device)
    )
    num_neighbors_image = torch.bincount(dst_batch, minlength=batch_size)
    return edge_index, unit_cell, num_neighbors_image


def radius_graph_pbc_hip(
    data,
    radius: float,
    pbc: Optional[List[bool]] = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    HIP-accelerated PBC radius graph construction (Hygon DCU / ROCm).

    Uses the precompiled native ``pbc_graph_outer_hip`` extension when
    installed, and falls back to a chunked vectorized PyTorch implementation.
    """
    if not is_hip_available():
        raise NotImplementedError("HIP / ROCm environment is not active or available.")

    pbc = sanitize_pbc_flags(data, pbc)
    ext = get_hip_extension()
    if ext is not None:
        device = data.pos.device
        pos = data.pos.to(device=device, dtype=dtype).contiguous()
        cell = data.cell.to(device=device, dtype=dtype).contiguous()
        natoms = data.natoms.to(device=device, dtype=torch.long).contiguous()
        ptr = getattr(data, "ptr", None)
        if (
            ptr is not None
            and isinstance(ptr, torch.Tensor)
            and ptr.dim() == 1
            and ptr.shape[0] == natoms.shape[0] + 1
            and ptr.device == device
            and ptr.dtype == torch.long
        ):
            img_offset = ptr.contiguous()
        else:
            img_offset = torch.cat([
                torch.zeros(1, dtype=torch.long, device=device),
                torch.cumsum(natoms, dim=0),
            ])

        if hasattr(ext, "radius_graph_pbc_outer_hip_with_pbc"):
            return ext.radius_graph_pbc_outer_hip_with_pbc(
                pos,
                natoms,
                img_offset,
                cell,
                bool(pbc[0]),
                bool(pbc[1]),
                bool(pbc[2]),
                float(radius),
            )
        if hasattr(ext, "radius_graph_pbc_outer_hip"):
            rep = compute_rep_per_image(cell, radius, pbc, dtype)
            return ext.radius_graph_pbc_outer_hip(
                pos,
                natoms,
                img_offset,
                cell,
                rep,
                float(radius),
            )

    return _radius_graph_pbc_torch_vectorized(data, radius=radius, pbc=pbc, dtype=dtype)
