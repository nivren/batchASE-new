"""
Cross-platform GPU batched symmetric eigensolver dispatch (CUDA cuSOLVER / HIP rocSOLVER).

Provides a single backend-agnostic entry point for optimizers (`_BFGSGpu`) and
`LinalgBackend` so CUDA and Hygon DCU / ROCm paths share identical call sites and
error-recovery contracts.
"""

from __future__ import annotations

from typing import Tuple
import torch

from .cusolver_batched import cusolver_syevj_batched, is_cusolver_batched_available
from .rocsolver_batched import is_rocsolver_batched_available, rocsolver_eigh_batched


def get_gpu_eigh_backend() -> str:
    """Return active accelerated GPU batched eigh backend: 'rocsolver', 'cusolver', or 'torch'."""
    if getattr(torch.version, "hip", None) is not None:
        if is_rocsolver_batched_available():
            return "rocsolver"
        return "torch"
    if is_cusolver_batched_available():
        return "cusolver"
    return "torch"


def is_gpu_eigh_batched_available() -> bool:
    """Return True when either native cuSOLVER or native rocSOLVER batched eigh is available."""
    return get_gpu_eigh_backend() != "torch"


def gpu_eigh_batched(A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute batched symmetric eigendecomposition for A [B, N, N] on GPU.

    Dispatches to:
      - Hygon DCU / ROCm: ``rocsolver_eigh_batched`` (``syevdj_strided_batched`` on DTK 26.x+)
      - NVIDIA CUDA: ``cusolver_syevj_batched``
      - Fallback / CPU: ``torch.linalg.eigh``
    """
    if not A.is_cuda:
        return torch.linalg.eigh(A)

    backend = get_gpu_eigh_backend()
    if backend == "rocsolver":
        return rocsolver_eigh_batched(A)
    if backend == "cusolver":
        return cusolver_syevj_batched(A)
    return torch.linalg.eigh(A)


def gpu_eigh_single(H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute single-matrix symmetric eigendecomposition for H [N, N] on GPU.

    On ROCm/DCU, dispatching through ``rocsolver_eigh_batched`` (``syevdj``) avoids
    ``hipsolverDnDsyevd``'s N <= 200 CPU fallback and beats ``torch.linalg.eigh`` even at B=1.
    On NVIDIA CUDA / CPU, delegates directly to ``torch.linalg.eigh``.
    """
    if H.is_cuda and get_gpu_eigh_backend() == "rocsolver" and H.dim() == 2:
        w, v = rocsolver_eigh_batched(H.unsqueeze(0))
        return w.squeeze(0), v.squeeze(0)
    return torch.linalg.eigh(H)
