"""Tests for ROCm/HIP kernel dispatch, native pbc_graph_outer_hip parity, and compat guards."""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from ase.io import read
from torch_geometric.data import Data

from batchase.kernels import detect_optimal_backend, get_pbc_graph_kernel
from batchase.kernels.cpu import radius_graph_pbc_cpu
from batchase.kernels.cuda import pbc_graph_cuda
from batchase.kernels.hip import pbc_graph_hip
from batchase.kernels.triton import is_triton_available
from batchase.neighbors import AtomsToGraphs
from batchase.potentials import MACEBatchBackend, validate_model_id
from batchase.utils import data_list_collater

HERE = Path(os.path.dirname(os.path.abspath(__file__)))


def _make_sample_pbc_batch(device: torch.device, dtype: torch.dtype = torch.float64) -> Data:
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.2, 0.2, 0.2],
            [1.8, 0.2, 0.2],
        ],
        dtype=dtype,
        device=device,
    )
    cell = torch.tensor(
        [
            [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        ],
        dtype=dtype,
        device=device,
    )
    natoms = torch.tensor([3, 2], dtype=torch.long, device=device)
    pbc = torch.tensor([[True, True, True], [True, True, True]], dtype=torch.bool, device=device)
    return Data(pos=pos, cell=cell, natoms=natoms, pbc=pbc)


def _edge_set(edge_index: torch.Tensor, unit_cell: torch.Tensor) -> set[tuple]:
    src = edge_index[0].detach().cpu().tolist()
    dst = edge_index[1].detach().cpu().tolist()
    shifts = unit_cell.detach().cpu().round().to(torch.long).tolist()
    return {(s, d, tuple(sh)) for s, d, sh in zip(src, dst, shifts)}


class TestKernelDispatch(unittest.TestCase):
    def test_cuda_excluded_on_hip_build(self):
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.version, "hip", "6.2.0-dtk2610", create=True
        ), patch.object(pbc_graph_cuda, "_CUDA_EXT", None):
            self.assertFalse(pbc_graph_cuda.is_cuda_available())
            with self.assertRaises(ImportError):
                pbc_graph_cuda.get_cuda_extension()
            self.assertTrue(pbc_graph_hip.is_hip_available())
            self.assertEqual(detect_optimal_backend(), "hip")
            self.assertIs(get_pbc_graph_kernel("auto"), pbc_graph_hip.radius_graph_pbc_hip)

    def test_triton_placeholder_not_selected_by_auto(self):
        self.assertFalse(is_triton_available())
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(detect_optimal_backend(), "cpu")

    def test_hip_vectorized_fallback_matches_cpu_reference(self):
        data_cpu = _make_sample_pbc_batch(torch.device("cpu"))
        ref_ei, ref_uc, ref_n = radius_graph_pbc_cpu(data_cpu, radius=3.0, dtype=torch.float64)

        with patch.object(pbc_graph_hip, "is_hip_available", return_value=True), patch.object(
            pbc_graph_hip, "get_hip_extension", return_value=None
        ):
            hip_ei, hip_uc, hip_n = pbc_graph_hip.radius_graph_pbc_hip(
                data_cpu, radius=3.0, dtype=torch.float64
            )

        self.assertEqual(_edge_set(hip_ei, hip_uc), _edge_set(ref_ei, ref_uc))
        self.assertEqual(hip_n.tolist(), ref_n.tolist())

    def test_hip_native_outer_kernel_parity_on_dcu(self):
        if not pbc_graph_hip.is_hip_available():
            self.skipTest("ROCm/HIP device not available on this host")

        ext = pbc_graph_hip.get_hip_extension()
        self.assertIsNotNone(ext, "Expected precompiled pbc_graph_outer_hip extension on DCU")

        for dtype in (torch.float64, torch.float32):
            with self.subTest(dtype=dtype):
                data_cpu = _make_sample_pbc_batch(torch.device("cpu"), dtype=dtype)
                ref_ei, ref_uc, ref_n = radius_graph_pbc_cpu(data_cpu, radius=3.0, dtype=dtype)

                data_gpu = _make_sample_pbc_batch(torch.device("cuda:0"), dtype=dtype)
                hip_ei, hip_uc, hip_n = pbc_graph_hip.radius_graph_pbc_hip(
                    data_gpu, radius=3.0, dtype=dtype
                )
                self.assertTrue(hip_ei.is_cuda)
                self.assertTrue(hip_uc.is_cuda)
                self.assertTrue(hip_n.is_cuda)
                self.assertEqual(hip_uc.dtype, dtype)
                self.assertEqual(hip_ei.shape[1], ref_ei.shape[1])
                self.assertEqual(_edge_set(hip_ei, hip_uc), _edge_set(ref_ei, ref_uc))
                self.assertEqual(hip_n.detach().cpu().tolist(), ref_n.tolist())

    def test_hip_native_outer_kernel_real_crystals_and_edge_cases(self):
        if not pbc_graph_hip.is_hip_available():
            self.skipTest("ROCm/HIP device not available on this host")

        cif_a = HERE / "fixtures/input.cif"
        cif_b = HERE / "fixtures/input.1.cif"
        atoms_list = [read(str(cif_a)), read(str(cif_b))]
        a2g = AtomsToGraphs(r_edges=False, r_pbc=True, dtype=torch.float64)
        batch_cpu = data_list_collater([a2g.convert(a) for a in atoms_list])
        batch_gpu = data_list_collater([a2g.convert(a) for a in atoms_list]).to("cuda:0")

        # 1. Real 92-atom crystals at MACE-OFF23 cutoff (4.5 A)
        ref_ei, ref_uc, ref_n = radius_graph_pbc_cpu(batch_cpu, radius=4.5, dtype=torch.float64)
        hip_ei, hip_uc, hip_n = pbc_graph_hip.radius_graph_pbc_hip(
            batch_gpu, radius=4.5, dtype=torch.float64
        )
        self.assertEqual(hip_ei.shape[1], ref_ei.shape[1])
        self.assertEqual(_edge_set(hip_ei, hip_uc), _edge_set(ref_ei, ref_uc))
        self.assertEqual(hip_n.detach().cpu().tolist(), ref_n.tolist())

        # 2. Zero-edge cutoff
        z_ei, z_uc, z_n = pbc_graph_hip.radius_graph_pbc_hip(
            batch_gpu, radius=0.1, dtype=torch.float64
        )
        self.assertEqual(z_ei.shape, (2, 0))
        self.assertEqual(z_uc.shape, (0, 3))
        self.assertEqual(z_n.detach().cpu().tolist(), [0, 0])

        # 3. Partial PBC flags [True, False, True]
        data_cpu = _make_sample_pbc_batch(torch.device("cpu"))
        data_cpu.pbc = torch.tensor([[True, False, True], [True, False, True]], dtype=torch.bool)
        data_gpu = _make_sample_pbc_batch(torch.device("cuda:0"))
        data_gpu.pbc = data_cpu.pbc.to("cuda:0")
        p_ref_ei, p_ref_uc, p_ref_n = radius_graph_pbc_cpu(
            data_cpu, radius=3.5, pbc=[True, False, True], dtype=torch.float64
        )
        p_hip_ei, p_hip_uc, p_hip_n = pbc_graph_hip.radius_graph_pbc_hip(
            data_gpu, radius=3.5, dtype=torch.float64
        )
        self.assertEqual(_edge_set(p_hip_ei, p_hip_uc), _edge_set(p_ref_ei, p_ref_uc))
        self.assertEqual(p_hip_n.detach().cpu().tolist(), p_ref_n.tolist())

        # 4. Dense tiny unit cell (stress-tests overflow capacity reallocation)
        dense_cpu = Data(
            pos=torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]], dtype=torch.float64),
            cell=torch.tensor([[[1.6, 0.0, 0.0], [0.0, 1.6, 0.0], [0.0, 0.0, 1.6]]], dtype=torch.float64),
            natoms=torch.tensor([2], dtype=torch.long),
            pbc=torch.tensor([[True, True, True]], dtype=torch.bool),
        )
        dense_gpu = dense_cpu.clone().to("cuda:0")
        d_ref_ei, d_ref_uc, d_ref_n = radius_graph_pbc_cpu(dense_cpu, radius=4.5, dtype=torch.float64)
        d_hip_ei, d_hip_uc, d_hip_n = pbc_graph_hip.radius_graph_pbc_hip(
            dense_gpu, radius=4.5, dtype=torch.float64
        )
        self.assertEqual(d_hip_ei.shape[1], d_ref_ei.shape[1])
        self.assertEqual(_edge_set(d_hip_ei, d_hip_uc), _edge_set(d_ref_ei, d_ref_uc))
        self.assertEqual(d_hip_n.detach().cpu().tolist(), d_ref_n.tolist())
        self.assertTrue(d_hip_ei.is_contiguous())
        self.assertTrue(d_hip_uc.is_contiguous())

    def test_hip_native_unwrapped_triclinic_ragged_and_legacy_overload(self):
        if not pbc_graph_hip.is_hip_available():
            self.skipTest("ROCm/HIP device not available on this host")

        ext = pbc_graph_hip.get_hip_extension()
        self.assertIsNotNone(ext)

        # Strongly skewed triclinic cells with ragged atom counts (16, 46, 92)
        # and unwrapped coordinates shifted by multiple cell vectors (verifies Tile AABB exactness).
        gen = torch.Generator(device="cpu").manual_seed(2026)
        cells = torch.tensor(
            [
                [[7.2, 0.0, 0.0], [2.4, 6.8, 0.0], [-1.9, 2.1, 7.5]],
                [[9.0, 0.5, 0.0], [-3.1, 8.2, 0.4], [1.5, -2.7, 8.8]],
                [[11.5, 0.0, 0.0], [3.8, 10.4, 0.0], [-2.5, 3.3, 11.2]],
            ],
            dtype=torch.float64,
        )
        natoms_list = [16, 46, 92]
        pos_parts = []
        for idx, n_i in enumerate(natoms_list):
            frac = torch.rand((n_i, 3), generator=gen, dtype=torch.float64)
            # Deliberately unwrap half of atoms by [-2, +2] cell vectors
            unwrap_shift = torch.randint(-2, 3, (n_i, 3), generator=gen, dtype=torch.float64)
            pos_parts.append((frac + unwrap_shift) @ cells[idx])
        pos_all = torch.cat(pos_parts, dim=0)
        natoms = torch.tensor(natoms_list, dtype=torch.long)
        ptr = torch.cat([torch.zeros(1, dtype=torch.long), natoms.cumsum(0)])
        pbc = torch.tensor([[True, True, True]] * len(natoms_list), dtype=torch.bool)

        for dtype in (torch.float64, torch.float32):
            with self.subTest(dtype=dtype):
                batch_cpu = Data(
                    pos=pos_all.to(dtype),
                    cell=cells.to(dtype),
                    natoms=natoms,
                    ptr=ptr,
                    pbc=pbc,
                )
                batch_gpu = batch_cpu.clone().to("cuda:0")
                ref_ei, ref_uc, ref_n = radius_graph_pbc_cpu(batch_cpu, radius=4.5, dtype=dtype)
                hip_ei, hip_uc, hip_n = pbc_graph_hip.radius_graph_pbc_hip(
                    batch_gpu, radius=4.5, dtype=dtype
                )
                self.assertTrue(hip_ei.is_contiguous())
                self.assertTrue(hip_uc.is_contiguous())
                self.assertEqual(hip_uc.dtype, dtype)
                self.assertEqual(hip_ei.shape[1], ref_ei.shape[1])
                self.assertEqual(_edge_set(hip_ei, hip_uc), _edge_set(ref_ei, ref_uc))
                self.assertEqual(hip_n.detach().cpu().tolist(), ref_n.tolist())

                # Verify backwards-compatible radius_graph_pbc_outer_hip(..., rep, radius) overload too
                from batchase.neighbors.pbc import compute_rep_per_image

                rep = compute_rep_per_image(batch_gpu.cell, 4.5, [True, True, True], dtype)
                leg_ei, leg_uc, leg_n = ext.radius_graph_pbc_outer_hip(
                    batch_gpu.pos, batch_gpu.natoms, batch_gpu.ptr, batch_gpu.cell, rep, 4.5
                )
                self.assertTrue(leg_ei.is_contiguous())
                self.assertTrue(leg_uc.is_contiguous())
                self.assertEqual(_edge_set(leg_ei, leg_uc), _edge_set(ref_ei, ref_uc))
                self.assertEqual(leg_n.detach().cpu().tolist(), ref_n.tolist())


class TestCompatGuards(unittest.TestCase):
    def test_mace_backend_handles_cuet_without_fasteq_toggle(self):
        fake_cuet = types.ModuleType("cuequivariance_torch")

        class _MockModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.r_max = torch.tensor(4.5)

        class _MockCalc:
            def __init__(self):
                self.models = [_MockModel()]
                self.z_table = [1, 6, 8]

        with patch.dict(sys.modules, {"cuequivariance_torch": fake_cuet}):
            backend = MACEBatchBackend(
                calculator=_MockCalc(),
                device="cpu",
                use_fasteq=True,
            )
            self.assertFalse(backend.cuet_fasteq_active)

    def test_validate_model_id_supports_mace_0_3_15_without_mace_off_urls(self):
        fake_fm = types.ModuleType("mace.calculators.foundations_models")
        fake_fm.mace_mp_urls = {"medium-mpa-0": "https://example.invalid/mpa0.model"}
        with patch.dict(sys.modules, {"mace.calculators.foundations_models": fake_fm}):
            self.assertIsNone(validate_model_id("mace_off:small"))
            self.assertIsNone(validate_model_id("mace_off:medium"))
            self.assertIsNone(validate_model_id("mace_mp:medium-mpa-0"))
            with self.assertRaises(FileNotFoundError):
                validate_model_id("mace_off:definitely-not-a-model.model")


if __name__ == "__main__":
    unittest.main()
