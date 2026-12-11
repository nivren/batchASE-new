"""Tests for rocSOLVER strided-batched eigh (syevdj/syevj/syevd), unified gpu_eigh dispatch, and error recovery."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from batchase.relaxation import cusolver_batched, gpu_eigh, rocsolver_batched
from batchase.relaxation.linalg import LinalgBackend
from batchase.relaxation.rocsolver_batched import (
    _recover_failed_slices,
    get_rocsolver_capabilities,
    is_rocsolver_batched_available,
    rocsolver_eigh_batched,
)


def make_symmetric_batch(
    batch_size: int = 4,
    dimension: int = 64,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
    seed: int = 42,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    source = torch.randn(batch_size, dimension, dimension, generator=gen, dtype=dtype)
    sym = 0.5 * (source + source.transpose(-1, -2))
    return sym.to(device=device)


class TestGpuEighDispatch(unittest.TestCase):
    def test_hip_build_prefers_rocsolver_and_excludes_cusolver(self):
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.version, "hip", "7.2.26365", create=True
        ), patch.object(rocsolver_batched, "_IS_AVAILABLE", True), patch.object(
            cusolver_batched, "_IS_AVAILABLE", True
        ):
            self.assertFalse(cusolver_batched.is_cusolver_batched_available())
            self.assertTrue(rocsolver_batched.is_rocsolver_batched_available())
            self.assertEqual(gpu_eigh.get_gpu_eigh_backend(), "rocsolver")
            self.assertTrue(gpu_eigh.is_gpu_eigh_batched_available())

    def test_cuda_build_prefers_cusolver(self):
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.version, "hip", None, create=True
        ), patch.object(cusolver_batched, "_IS_AVAILABLE", True):
            self.assertTrue(cusolver_batched.is_cusolver_batched_available())
            self.assertFalse(rocsolver_batched.is_rocsolver_batched_available())
            self.assertEqual(gpu_eigh.get_gpu_eigh_backend(), "cusolver")


class TestRocSolverInfoRecovery(unittest.TestCase):
    def test_success_path_does_not_call_fallback(self):
        matrices = make_symmetric_batch(batch_size=3, dimension=8, device="cpu")
        eigenvalues, eigenvectors = torch.linalg.eigh(matrices)
        info = torch.zeros(3, dtype=torch.int32)

        with patch(
            "batchase.relaxation.rocsolver_batched.torch.linalg.eigh",
            side_effect=AssertionError("fallback should not run"),
        ) as fallback:
            vals, vecs = _recover_failed_slices(
                matrices, eigenvalues.clone(), eigenvectors.clone(), info
            )

        fallback.assert_not_called()
        torch.testing.assert_close(vals, eigenvalues)
        torch.testing.assert_close(vecs, eigenvectors)

    def test_info_code_recovers_only_failed_slice(self):
        matrices = make_symmetric_batch(batch_size=3, dimension=8, device="cpu")
        dim = matrices.shape[-1]
        eigenvalues = torch.zeros(3, dim, dtype=torch.float64)
        eigenvectors = torch.eye(dim, dtype=torch.float64).repeat(3, 1, 1)
        info = torch.tensor([0, dim + 1, 0], dtype=torch.int32)
        orig_eigh = torch.linalg.eigh

        with self.assertLogs(
            "batchase.relaxation.rocsolver_batched", level="WARNING"
        ) as logs, patch(
            "batchase.relaxation.rocsolver_batched.torch.linalg.eigh",
            wraps=orig_eigh,
        ) as fallback:
            vals, vecs = _recover_failed_slices(
                matrices, eigenvalues.clone(), eigenvectors.clone(), info
            )

        fallback.assert_called_once()
        torch.testing.assert_close(fallback.call_args.args[0], matrices[1:2])
        exp_w, exp_v = orig_eigh(matrices[1:2])
        torch.testing.assert_close(vals[1:2], exp_w)
        torch.testing.assert_close(vecs[1:2], exp_v)
        torch.testing.assert_close(vals[[0, 2]], eigenvalues[[0, 2]])
        torch.testing.assert_close(vecs[[0, 2]], eigenvectors[[0, 2]])
        self.assertIn("indices=[1]", "\n".join(logs.output))
        self.assertIn(f"info=[{dim + 1}]", "\n".join(logs.output))

    def test_nonfinite_output_recovers_even_with_zero_info(self):
        matrices = make_symmetric_batch(batch_size=3, dimension=8, device="cpu")
        dim = matrices.shape[-1]
        eigenvalues = torch.zeros(3, dim, dtype=torch.float64)
        eigenvalues[2, 0] = float("nan")
        eigenvectors = torch.eye(dim, dtype=torch.float64).repeat(3, 1, 1)
        info = torch.zeros(3, dtype=torch.int32)

        with self.assertLogs("batchase.relaxation.rocsolver_batched", level="WARNING") as logs:
            vals, vecs = _recover_failed_slices(matrices, eigenvalues, eigenvectors, info)

        self.assertTrue(torch.isfinite(vals).all().item())
        self.assertTrue(torch.isfinite(vecs).all().item())
        self.assertIn("nonfinite_indices=[2]", "\n".join(logs.output))

    def test_fallback_failure_raises_with_slice_context(self):
        matrices = make_symmetric_batch(batch_size=3, dimension=8, device="cpu")
        dim = matrices.shape[-1]
        eigenvalues = torch.zeros(3, dim, dtype=torch.float64)
        eigenvectors = torch.eye(dim, dtype=torch.float64).repeat(3, 1, 1)
        info = torch.tensor([0, dim + 1, 0], dtype=torch.int32)

        with self.assertLogs(
            "batchase.relaxation.rocsolver_batched", level="ERROR"
        ), patch(
            "batchase.relaxation.rocsolver_batched.torch.linalg.eigh",
            side_effect=RuntimeError("forced fallback failure"),
        ), self.assertRaisesRegex(
            RuntimeError, rf"indices=\[1\], info=\[{dim + 1}\]"
        ):
            _recover_failed_slices(matrices, eigenvalues, eigenvectors, info)


@unittest.skipUnless(
    is_rocsolver_batched_available(),
    "native rocSOLVER strided-batched path unavailable",
)
class TestNativeRocSolverOnDCU(unittest.TestCase):
    def _assert_three_layer_accuracy(
        self,
        H: torch.Tensor,
        w: torch.Tensor,
        V: torch.Tensor,
        w_tol: float,
        recon_tol: float,
        ortho_tol: float,
    ) -> None:
        self.assertEqual(w.device, H.device)
        self.assertEqual(V.device, H.device)
        self.assertEqual(w.dtype, H.dtype)
        self.assertEqual(V.dtype, H.dtype)
        self.assertTrue(torch.isfinite(w).all().item())
        self.assertTrue(torch.isfinite(V).all().item())

        # Ascending eigenvalue order
        if H.shape[-1] > 1:
            self.assertTrue((w[:, 1:] >= w[:, :-1] - w_tol).all().item())

        # Eigenvalue residual vs CPU LAPACK reference
        w_ref, _ = torch.linalg.eigh(H.detach().cpu())
        w_err = (w.detach().cpu() - w_ref).abs().max().item()
        self.assertLess(w_err, w_tol)

        # Normalized eigenvector reconstruction error
        residual = H @ V - V * w.unsqueeze(-2)
        rel_recon = (
            torch.linalg.matrix_norm(residual)
            / torch.clamp(torch.linalg.matrix_norm(H), min=1e-30)
        ).max().item()
        self.assertLess(rel_recon, recon_tol)

        # Orthonormality error ||V^T V - I||_inf
        eye = torch.eye(H.shape[-1], dtype=H.dtype, device=H.device).unsqueeze(0)
        ortho_err = (V.transpose(-1, -2) @ V - eye).abs().max().item()
        self.assertLess(ortho_err, ortho_tol)

    def test_capabilities_include_syevdj_on_dtk2610(self):
        caps = get_rocsolver_capabilities()
        self.assertTrue(caps["available"])
        self.assertTrue(caps["syevdj"])
        self.assertEqual(gpu_eigh.get_gpu_eigh_backend(), "rocsolver")

    def test_auto_syevdj_multi_size_fp64_and_fp32(self):
        cases = [
            (torch.float64, 1, 1, 1e-12, 1e-13, 1e-13),
            (torch.float64, 4, 16, 1e-12, 1e-13, 1e-13),
            (torch.float64, 8, 147, 1e-11, 1e-13, 1e-13),
            (torch.float64, 4, 200, 1e-11, 1e-13, 1e-13),
            (torch.float64, 4, 201, 1e-11, 1e-13, 1e-13),
            (torch.float64, 8, 285, 1e-11, 1e-13, 1e-13),
            (torch.float32, 4, 64, 1e-4, 1e-5, 1e-5),
            (torch.float32, 4, 285, 5e-4, 2e-5, 2e-5),
        ]
        for dtype, B, N, w_tol, recon_tol, ortho_tol in cases:
            with self.subTest(dtype=dtype, B=B, N=N):
                H = make_symmetric_batch(B, N, dtype=dtype, device="cuda:0", seed=100 + B + N)
                w, V = gpu_eigh.gpu_eigh_batched(H)
                self._assert_three_layer_accuracy(H, w, V, w_tol, recon_tol, ortho_tol)

    def test_explicit_legacy_syevj_and_syevd_methods(self):
        H_small = make_symmetric_batch(4, 64, dtype=torch.float64, device="cuda:0", seed=77)
        w_j, V_j = rocsolver_eigh_batched(H_small, method="syevj")
        self._assert_three_layer_accuracy(H_small, w_j, V_j, 1e-10, 1e-11, 1e-11)

        H_large = make_symmetric_batch(2, 204, dtype=torch.float64, device="cuda:0", seed=88)
        w_d, V_d = rocsolver_eigh_batched(H_large, method="syevd")
        self._assert_three_layer_accuracy(H_large, w_d, V_d, 1e-11, 1e-13, 1e-13)

    def test_non_default_stream_and_single_matrix_and_empty_batch(self):
        stream = torch.cuda.Stream(device=0)
        with torch.cuda.stream(stream):
            H = make_symmetric_batch(4, 147, dtype=torch.float64, device="cuda:0", seed=55)
            w, V = gpu_eigh.gpu_eigh_batched(H)
            w1, V1 = gpu_eigh.gpu_eigh_single(H[0])
            backend = LinalgBackend(device="cuda")
            wb, Vb = backend.robust_eigh(H)
        stream.synchronize()

        self._assert_three_layer_accuracy(H, w, V, 1e-11, 1e-13, 1e-13)
        self._assert_three_layer_accuracy(H[:1], w1.unsqueeze(0), V1.unsqueeze(0), 1e-11, 1e-13, 1e-13)
        self._assert_three_layer_accuracy(H, wb, Vb, 1e-11, 1e-13, 1e-13)

        H_empty = torch.empty((0, 16, 16), dtype=torch.float64, device="cuda:0")
        w0, V0 = gpu_eigh.gpu_eigh_batched(H_empty)
        self.assertEqual(w0.shape, (0, 16))
        self.assertEqual(V0.shape, (0, 16, 16))

    def test_native_nonfinite_input_raises_clear_error(self):
        H = make_symmetric_batch(2, 16, dtype=torch.float64, device="cuda:0", seed=13)
        H[1, 0, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, r"fallback failed.*indices=\[1\]"):
            gpu_eigh.gpu_eigh_batched(H)


if __name__ == "__main__":
    unittest.main()
