"""
Native rocSOLVER strided-batched symmetric eigensolver via ctypes (Hygon DCU / ROCm).

Bypasses PyTorch ROCm's sequential single-matrix eigh loop (`for i in 0..B-1`) by
dispatching directly to DTK/ROCm `librocsolver.so` strided-batched kernels:

- Primary path (DTK 26.x+): ``rocsolver_{d,s}syevdj_strided_batched`` (pure-GPU
  Householder tridiagonalization + GPU divide-and-conquer Jacobi ``stedcj``).
  Verified on BW1000 (gfx936, DTK 26.10) with zero H2D/D2H transfers, machine-level
  reconstruction error (~1e-15 in FP64), and 6x-32x speedups over both PyTorch
  ``torch.linalg.eigh`` and legacy ``syevd``/``syevj`` across N in [48, 552].
- Legacy DTK fallback (if ``syevdj`` symbol is absent): hybrid dispatch using
  ``rocsolver_{d,s}syevj_strided_batched`` for N <= threshold (avoiding ``syevd``'s
  N <= 200 silent CPU ``LAPACKE_dstedc`` fallback) and
  ``rocsolver_{d,s}syevd_strided_batched`` for N > threshold.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import Dict, Optional, Tuple
import torch

logger = logging.getLogger("batchase.relaxation.rocsolver_batched")

# rocBLAS / rocSOLVER C enum constants (verified against DTK 26.10 headers)
ROCBLAS_STATUS_SUCCESS = 0
ROCBLAS_FILL_UPPER = 121
ROCBLAS_FILL_LOWER = 122
ROCBLAS_EVECT_ORIGINAL = 211
ROCBLAS_EVECT_NONE = 213
ROCBLAS_ESORT_NONE = 251
ROCBLAS_ESORT_ASCENDING = 252

# Hybrid crossover threshold when falling back to legacy syevj / syevd
DEFAULT_SYEVD_THRESHOLD = 200

_ROCBLAS_LIB: Optional[ctypes.CDLL] = None
_ROCSOLVER_LIB: Optional[ctypes.CDLL] = None
_HAS_SYEVDJ = False
_HAS_SYEVJ = False
_HAS_SYEVD = False
_IS_AVAILABLE = False


def _is_hip_build() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _load_shared_lib(candidates: list[str]) -> Optional[ctypes.CDLL]:
    search_dirs: list[str] = []
    rocm_path = os.environ.get("ROCM_PATH")
    if rocm_path:
        search_dirs.append(os.path.join(rocm_path, "lib"))
    search_dirs.extend(["/opt/dtk/lib", "/opt/rocm/lib"])

    # Try default dynamic linker search first, then explicit DTK/ROCm lib dirs
    paths_to_try = list(candidates)
    for d in search_dirs:
        if os.path.isdir(d):
            for name in candidates:
                paths_to_try.append(os.path.join(d, name))

    for path in paths_to_try:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def _bind_symbols() -> None:
    global _ROCBLAS_LIB, _ROCSOLVER_LIB
    global _HAS_SYEVDJ, _HAS_SYEVJ, _HAS_SYEVD, _IS_AVAILABLE

    if not _is_hip_build():
        return

    try:
        _ROCBLAS_LIB = _load_shared_lib(["librocblas.so", "librocblas.so.4", "librocblas.so.0"])
        _ROCSOLVER_LIB = _load_shared_lib(["librocsolver.so", "librocsolver.so.0"])
        if _ROCBLAS_LIB is None or _ROCSOLVER_LIB is None:
            return

        _ROCBLAS_LIB.rocblas_create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        _ROCBLAS_LIB.rocblas_create_handle.restype = ctypes.c_int

        _ROCBLAS_LIB.rocblas_destroy_handle.argtypes = [ctypes.c_void_p]
        _ROCBLAS_LIB.rocblas_destroy_handle.restype = ctypes.c_int

        _ROCBLAS_LIB.rocblas_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _ROCBLAS_LIB.rocblas_set_stream.restype = ctypes.c_int

        # 1. Preferred pure-GPU hybrid D&C-Jacobi: rocsolver_{d,s}syevdj_strided_batched
        if hasattr(_ROCSOLVER_LIB, "rocsolver_dsyevdj_strided_batched") and hasattr(
            _ROCSOLVER_LIB, "rocsolver_ssyevdj_strided_batched"
        ):
            syevdj_argtypes = [
                ctypes.c_void_p,  # handle
                ctypes.c_int,     # evect
                ctypes.c_int,     # uplo
                ctypes.c_int,     # n
                ctypes.c_void_p,  # A
                ctypes.c_int,     # lda
                ctypes.c_int64,   # strideA
                ctypes.c_void_p,  # D (eigenvalues)
                ctypes.c_int64,   # strideD
                ctypes.c_void_p,  # info
                ctypes.c_int,     # batch_count
            ]
            _ROCSOLVER_LIB.rocsolver_dsyevdj_strided_batched.argtypes = syevdj_argtypes
            _ROCSOLVER_LIB.rocsolver_dsyevdj_strided_batched.restype = ctypes.c_int
            _ROCSOLVER_LIB.rocsolver_ssyevdj_strided_batched.argtypes = syevdj_argtypes
            _ROCSOLVER_LIB.rocsolver_ssyevdj_strided_batched.restype = ctypes.c_int
            _HAS_SYEVDJ = True

        # 2. Jacobi strided-batched: rocsolver_{d,s}syevj_strided_batched
        if hasattr(_ROCSOLVER_LIB, "rocsolver_dsyevj_strided_batched") and hasattr(
            _ROCSOLVER_LIB, "rocsolver_ssyevj_strided_batched"
        ):
            _ROCSOLVER_LIB.rocsolver_dsyevj_strided_batched.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
                ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int,
            ]
            _ROCSOLVER_LIB.rocsolver_dsyevj_strided_batched.restype = ctypes.c_int

            _ROCSOLVER_LIB.rocsolver_ssyevj_strided_batched.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
                ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int,
            ]
            _ROCSOLVER_LIB.rocsolver_ssyevj_strided_batched.restype = ctypes.c_int
            _HAS_SYEVJ = True

        # 3. Divide & Conquer strided-batched: rocsolver_{d,s}syevd_strided_batched
        if hasattr(_ROCSOLVER_LIB, "rocsolver_dsyevd_strided_batched") and hasattr(
            _ROCSOLVER_LIB, "rocsolver_ssyevd_strided_batched"
        ):
            syevd_argtypes = [
                ctypes.c_void_p,  # handle
                ctypes.c_int,     # evect
                ctypes.c_int,     # uplo
                ctypes.c_int,     # n
                ctypes.c_void_p,  # A
                ctypes.c_int,     # lda
                ctypes.c_int64,   # strideA
                ctypes.c_void_p,  # D
                ctypes.c_int64,   # strideD
                ctypes.c_void_p,  # E
                ctypes.c_int64,   # strideE
                ctypes.c_void_p,  # info
                ctypes.c_int,     # batch_count
            ]
            _ROCSOLVER_LIB.rocsolver_dsyevd_strided_batched.argtypes = syevd_argtypes
            _ROCSOLVER_LIB.rocsolver_dsyevd_strided_batched.restype = ctypes.c_int
            _ROCSOLVER_LIB.rocsolver_ssyevd_strided_batched.argtypes = syevd_argtypes
            _ROCSOLVER_LIB.rocsolver_ssyevd_strided_batched.restype = ctypes.c_int
            _HAS_SYEVD = True

        _IS_AVAILABLE = _HAS_SYEVDJ or (_HAS_SYEVJ and _HAS_SYEVD)
    except Exception as exc:
        logger.debug("Failed to initialize rocSOLVER ctypes wrapper: %s", exc)
        _IS_AVAILABLE = False


_bind_symbols()


def is_rocsolver_batched_available() -> bool:
    """Return whether native rocSOLVER strided-batched eigh is available on this host."""
    return _IS_AVAILABLE and _is_hip_build() and torch.cuda.is_available()


def get_rocsolver_capabilities() -> Dict[str, bool]:
    """Return detected rocSOLVER strided-batched solver symbols."""
    return {
        "available": is_rocsolver_batched_available(),
        "syevdj": _HAS_SYEVDJ,
        "syevj": _HAS_SYEVJ,
        "syevd": _HAS_SYEVD,
    }


class _RocDeviceContext:
    """Thread-local per-device rocBLAS/rocSOLVER handle and reusable scratch buffers."""

    def __init__(self, device: torch.device):
        self.device = device
        self.handle = ctypes.c_void_p()
        self._scratch: Dict[Tuple[str, torch.dtype, int], torch.Tensor] = {}

        with torch.cuda.device(device):
            status = _ROCBLAS_LIB.rocblas_create_handle(ctypes.byref(self.handle))
            if status != ROCBLAS_STATUS_SUCCESS:
                raise RuntimeError(f"rocblas_create_handle failed with status {status}")

    def get_scratch(self, key: str, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        numel = 1
        for dim in shape:
            numel *= dim
        cache_key = (key, dtype, numel)
        buf = self._scratch.get(cache_key)
        if buf is None or buf.numel() < numel:
            buf = torch.empty(shape, dtype=dtype, device=self.device)
            self._scratch[cache_key] = buf
            return buf
        return buf.view(shape)

    def __del__(self):
        try:
            if _ROCBLAS_LIB is not None and self.handle and self.handle.value:
                _ROCBLAS_LIB.rocblas_destroy_handle(self.handle)
        except Exception:
            pass


_THREAD_LOCAL = threading.local()


def _get_device_context(device: torch.device) -> _RocDeviceContext:
    contexts: Optional[Dict[int, _RocDeviceContext]] = getattr(_THREAD_LOCAL, "contexts", None)
    if contexts is None:
        contexts = {}
        _THREAD_LOCAL.contexts = contexts
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ctx = contexts.get(dev_idx)
    if ctx is None:
        ctx = _RocDeviceContext(torch.device("cuda", dev_idx))
        contexts[dev_idx] = ctx
    return ctx


def _select_solver_method(n: int, method: str, syevd_threshold: int) -> str:
    req = method.lower()
    if req == "auto":
        env_override = os.environ.get("BATCHASE_ROCSOLVER_METHOD", "").strip().lower()
        if env_override in ("syevdj", "syevj", "syevd"):
            req = env_override

    if req == "auto":
        if _HAS_SYEVDJ:
            return "syevdj"
        if n <= syevd_threshold and _HAS_SYEVJ:
            return "syevj"
        if _HAS_SYEVD:
            return "syevd"
        if _HAS_SYEVJ:
            return "syevj"
        raise RuntimeError("No supported rocSOLVER strided-batched eigensolver symbol found")

    if req == "syevdj" and _HAS_SYEVDJ:
        return "syevdj"
    if req == "syevj" and _HAS_SYEVJ:
        return "syevj"
    if req == "syevd" and _HAS_SYEVD:
        return "syevd"
    raise ValueError(
        f"Requested rocSOLVER method '{method}' is not available "
        f"(syevdj={_HAS_SYEVDJ}, syevj={_HAS_SYEVJ}, syevd={_HAS_SYEVD})"
    )


def _recover_failed_slices(
    A: torch.Tensor,
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
    info: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    finite_values = torch.isfinite(eigenvalues).all(dim=-1)
    finite_vectors = torch.isfinite(eigenvectors).all(dim=-1).all(dim=-1)
    nonfinite_mask = ~(finite_values & finite_vectors)
    failed_mask = info.ne(0) | nonfinite_mask

    if not failed_mask.any().item():
        return eigenvalues, eigenvectors

    failed_indices = torch.nonzero(failed_mask, as_tuple=False).flatten()
    failed_indices_list = failed_indices.detach().cpu().tolist()
    info_codes = info.index_select(0, failed_indices).detach().cpu().tolist()
    nonfinite_indices = (
        torch.nonzero(nonfinite_mask, as_tuple=False).flatten().detach().cpu().tolist()
    )
    logger.warning(
        "rocsolver_eigh_batched: recovering failed slices; "
        "batch_size=%d indices=%s info=%s nonfinite_indices=%s",
        A.shape[0],
        failed_indices_list,
        info_codes,
        nonfinite_indices,
    )

    failed_matrices = A.index_select(0, failed_indices)
    try:
        fallback_values, fallback_vectors = torch.linalg.eigh(failed_matrices)
        fallback_is_finite = (
            torch.isfinite(fallback_values).all()
            and torch.isfinite(fallback_vectors).all()
        )
        if not fallback_is_finite:
            raise RuntimeError("torch.linalg.eigh returned non-finite values")
    except Exception as exc:
        message = (
            "rocsolver_eigh_batched fallback failed for "
            f"indices={failed_indices_list}, info={info_codes}: {exc}"
        )
        logger.error(message)
        raise RuntimeError(message) from exc

    eigenvalues.index_copy_(0, failed_indices, fallback_values)
    eigenvectors.index_copy_(0, failed_indices, fallback_vectors)
    return eigenvalues, eigenvectors


def rocsolver_eigh_batched(
    A: torch.Tensor,
    method: str = "auto",
    tolerance: Optional[float] = None,
    max_sweeps: int = 100,
    syevd_threshold: int = DEFAULT_SYEVD_THRESHOLD,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute batched eigenvalue decomposition of symmetric 3D tensor A [B, N, N] on ROCm/DCU.

    Args:
        A: [B, N, N] symmetric tensor on HIP GPU (float64 or float32).
        method: "auto" (prefers syevdj; falls back to syevj/syevd hybrid on older DTK),
            or explicit "syevdj", "syevj", "syevd".
        tolerance: Convergence tolerance when using Jacobi ("syevj").
        max_sweeps: Maximum Jacobi sweeps when using "syevj".
        syevd_threshold: N threshold for legacy syevj vs syevd hybrid fallback.

    Returns:
        eigenvalues: [B, N] sorted in ascending order.
        eigenvectors: [B, N, N] where column k (vecs[:, :, k]) is eigenvector k.
    """
    if not is_rocsolver_batched_available() or not A.is_cuda:
        return torch.linalg.eigh(A)

    if A.dim() != 3 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"Input tensor A must have shape [B, N, N], got {A.shape}")

    B, N = int(A.shape[0]), int(A.shape[1])
    if B == 0 or N == 0:
        return torch.empty((B, N), dtype=A.dtype, device=A.device), torch.empty_like(A)

    dtype = A.dtype
    if dtype not in (torch.float64, torch.float32):
        raise TypeError(f"rocsolver_eigh_batched only supports float32 and float64, got {dtype}")

    solver = _select_solver_method(N, method, syevd_threshold)
    ctx = _get_device_context(A.device)

    with torch.cuda.device(A.device):
        stream = torch.cuda.current_stream(A.device).cuda_stream
        status = _ROCBLAS_LIB.rocblas_set_stream(ctx.handle, ctypes.c_void_p(stream))
        if status != ROCBLAS_STATUS_SUCCESS:
            raise RuntimeError(f"rocblas_set_stream failed with status {status}")

        # Row-major symmetric A (lower triangle L) == column-major upper triangle U.
        A_work = A.contiguous().clone()
        W = torch.empty((B, N), dtype=dtype, device=A.device)
        info = ctx.get_scratch("info", (B,), torch.int32)
        info.zero_()

        stride_a = N * N
        stride_w = N

        if solver == "syevdj":
            fn = (
                _ROCSOLVER_LIB.rocsolver_dsyevdj_strided_batched
                if dtype == torch.float64
                else _ROCSOLVER_LIB.rocsolver_ssyevdj_strided_batched
            )
            status = fn(
                ctx.handle,
                ROCBLAS_EVECT_ORIGINAL,
                ROCBLAS_FILL_UPPER,
                N,
                ctypes.c_void_p(A_work.data_ptr()),
                N,
                stride_a,
                ctypes.c_void_p(W.data_ptr()),
                stride_w,
                ctypes.c_void_p(info.data_ptr()),
                B,
            )
        elif solver == "syevj":
            effective_tol = (
                (1e-12 if dtype == torch.float64 else 1e-7)
                if tolerance is None
                else float(tolerance)
            )
            residual = ctx.get_scratch("residual", (B,), dtype)
            n_sweeps = ctx.get_scratch("n_sweeps", (B,), torch.int32)
            fn = (
                _ROCSOLVER_LIB.rocsolver_dsyevj_strided_batched
                if dtype == torch.float64
                else _ROCSOLVER_LIB.rocsolver_ssyevj_strided_batched
            )
            tol_arg = ctypes.c_double(effective_tol) if dtype == torch.float64 else ctypes.c_float(effective_tol)
            status = fn(
                ctx.handle,
                ROCBLAS_ESORT_ASCENDING,
                ROCBLAS_EVECT_ORIGINAL,
                ROCBLAS_FILL_UPPER,
                N,
                ctypes.c_void_p(A_work.data_ptr()),
                N,
                stride_a,
                tol_arg,
                ctypes.c_void_p(residual.data_ptr()),
                max_sweeps,
                ctypes.c_void_p(n_sweeps.data_ptr()),
                ctypes.c_void_p(W.data_ptr()),
                stride_w,
                ctypes.c_void_p(info.data_ptr()),
                B,
            )
        else:  # syevd
            E = ctx.get_scratch("E", (B, N), dtype)
            fn = (
                _ROCSOLVER_LIB.rocsolver_dsyevd_strided_batched
                if dtype == torch.float64
                else _ROCSOLVER_LIB.rocsolver_ssyevd_strided_batched
            )
            status = fn(
                ctx.handle,
                ROCBLAS_EVECT_ORIGINAL,
                ROCBLAS_FILL_UPPER,
                N,
                ctypes.c_void_p(A_work.data_ptr()),
                N,
                stride_a,
                ctypes.c_void_p(W.data_ptr()),
                stride_w,
                ctypes.c_void_p(E.data_ptr()),
                stride_w,
                ctypes.c_void_p(info.data_ptr()),
                B,
            )

        if status != ROCBLAS_STATUS_SUCCESS:
            raise RuntimeError(f"rocsolver_{solver}_strided_batched failed with status {status}")

    # Column-major eigenvectors written into A_work correspond to V^T in row-major view.
    V = A_work.transpose(-1, -2)
    return _recover_failed_slices(A, W, V, info)
