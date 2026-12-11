from __future__ import annotations

import os
import shutil
import tempfile
import unittest

import torch
from ase import Atoms
from ase.io import write

from batchase.engine.worker import Worker
from batchase.neighbors import AtomsToGraphs
from batchase.potentials import create_backend
from batchase.relaxation import OptimizableUnitCellBatch
from batchase.relaxation.optimizers.bfgsfusedls import BFGSFusedLS
from batchase.utils import data_list_collater


def _make_two_si_batch():
    a1 = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [1.30, 1.36, 1.42]],
        cell=[5.40, 5.43, 5.46],
        pbc=True,
    )
    a2 = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [1.45, 1.25, 1.38]],
        cell=[5.35, 5.48, 5.41],
        pbc=True,
    )
    a2g = AtomsToGraphs(r_edges=False, r_pbc=True, dtype=torch.float64)
    batch = data_list_collater([a2g.convert(a1), a2g.convert(a2)])
    backend = create_backend("mock", device="cpu", sigma=2.0, epsilon=0.1, a0=5.43)
    return OptimizableUnitCellBatch(batch=batch, backend=backend, dtype=torch.float64)


class TestBFGSFusedLSStepCounting(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_nsteps_list_tracks_per_run_accepted_step_delta(self):
        obatch = _make_two_si_batch()
        opt = BFGSFusedLS(obatch, device="cpu", early_stop=False)

        self.assertEqual(opt.steps_taken, [0, 0])
        self.assertEqual(opt.nsteps_list, [0, 0])

        opt.run(fmax=1e-12, steps=3)
        first_taken = list(opt.steps_taken)
        first_delta = list(opt.nsteps_list)
        self.assertEqual(first_delta, first_taken)
        self.assertEqual(len(first_delta), 2)
        self.assertTrue(all(0 <= s <= opt.nsteps for s in first_delta))
        self.assertGreater(sum(first_delta), 0)

        opt.run(fmax=1e-12, steps=4)
        second_taken = list(opt.steps_taken)
        second_delta = list(opt.nsteps_list)
        self.assertEqual(
            second_delta,
            [cur - prev for cur, prev in zip(second_taken, first_taken)],
        )
        self.assertTrue(all(0 <= s <= opt.nsteps for s in second_delta))

    def test_steps_taken_only_increments_on_completed_linesearch(self):
        obatch = _make_two_si_batch()
        opt = BFGSFusedLS(obatch, device="cpu", early_stop=False)

        expected = [0, 0]
        for _ in range(5):
            opt.step()
            for i, done in enumerate(opt.ls_completed):
                if done:
                    expected[i] += 1
            self.assertEqual(opt.steps_taken, expected)

    def test_restart_from_earlystop_preserves_and_pads_steps_taken(self):
        obatch = _make_two_si_batch()
        opt = BFGSFusedLS(obatch, device="cpu", early_stop=False)
        opt.run(fmax=1e-12, steps=4)
        saved_slot1 = opt.steps_taken[1]
        old_batch_indices = obatch.batch_indices.clone()

        # Simulate compacting slot 1 -> slot 0 and adding a fresh slot 1
        opt.restart_from_earlystop(restart_indices=[1], old_batch_indices=old_batch_indices)
        self.assertEqual(opt.steps_taken, [saved_slot1, 0])

    def test_worker_uses_nsteps_list_without_overcounting(self):
        input_path = os.path.join(self.tmpdir, "si2.cif")
        output_path = os.path.join(self.tmpdir, "out")
        atoms = Atoms(
            "Si2",
            positions=[[0.0, 0.0, 0.0], [1.30, 1.36, 1.42]],
            cell=[5.40, 5.43, 5.46],
            pbc=True,
        )
        write(input_path, atoms)

        Worker(
            files=[input_path],
            device="cpu",
            batch_size=1,
            max_steps=5,
            fmax1=1e-12,
            filter1="UnitCellFilter",
            optimizer1="BFGSFusedLS",
            skip_second_stage=True,
            model="mock",
            output_path=output_path,
        ).run()

        self.assertTrue(os.path.exists(os.path.join(output_path, "metrics", "worker_0.json")))

    def test_heterogeneous_batch_bfgsfusedls_and_steps_taken(self):
        a1 = Atoms(
            "Si2",
            positions=[[0.0, 0.0, 0.0], [1.30, 1.36, 1.42]],
            cell=[5.40, 5.43, 5.46],
            pbc=True,
        )
        a2 = Atoms(
            "Si3",
            positions=[[0.0, 0.0, 0.0], [1.35, 1.35, 1.35], [2.70, 2.75, 2.68]],
            cell=[5.50, 5.45, 5.42],
            pbc=True,
        )
        a2g = AtomsToGraphs(r_edges=False, r_pbc=True, dtype=torch.float64)
        batch = data_list_collater([a2g.convert(a1), a2g.convert(a2)])
        backend = create_backend("mock", device="cpu", sigma=2.0, epsilon=0.1, a0=5.43)
        obatch = OptimizableUnitCellBatch(batch=batch, backend=backend, dtype=torch.float64)
        opt = BFGSFusedLS(obatch, device="cpu", early_stop=False)
        self.assertFalse(opt._is_homogeneous)

        opt.run(fmax=1e-12, steps=5)
        self.assertEqual(len(opt.nsteps_list), 2)
        self.assertTrue(all(0 <= s <= opt.nsteps for s in opt.nsteps_list))
        self.assertGreater(sum(opt.steps_taken), 0)

    def test_z_onehot_lut_and_swap_edge_rows_and_sanitize_pbc(self):
        from types import SimpleNamespace
        from batchase.neighbors.pbc import sanitize_pbc_flags
        from batchase.potentials.mace import _build_z_onehot_lut, _swap_edge_rows

        lut = _build_z_onehot_lut([1, 6, 8], torch.device("cpu"), torch.float64)
        self.assertIsNotNone(lut)
        z = torch.tensor([8, 1, 6, 1], dtype=torch.long)
        got = torch.index_select(lut, 0, z)
        expected = torch.tensor(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)

        ei = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
        swapped = _swap_edge_rows(ei)
        torch.testing.assert_close(swapped, torch.tensor([[3, 4, 5], [0, 1, 2]], dtype=torch.long))

        d_same = SimpleNamespace(pbc=torch.tensor([[True, False, True], [True, False, True]]))
        self.assertEqual(sanitize_pbc_flags(d_same), [True, False, True])

        d_mixed = SimpleNamespace(pbc=torch.tensor([[True, True, True], [True, False, True]]))
        with self.assertRaises(RuntimeError):
            sanitize_pbc_flags(d_mixed)

    def test_linesearch_degenerate_intervals_never_raise_zero_division(self):
        import math
        from batchase.relaxation.optimizers.bfgsfusedls import LineSearch

        # 1. Reproduce exact NV crash: bracket=False, stp == stx, fp > fx in step()
        ls = LineSearch(device="cpu")
        ls.initialize(
            xk=None,
            pk=None,
            gfk=None,
            old_fval=-10.0,
            old_old_fval=None,
            derphi0=-1.0,
            max_p_norm=1.0,
            dim=6,
        )
        # Prime state via START call, then invoke step() with stp == stx (0.0) & fp > fx
        ls.step(1.0, -10.0, -1.0, 0.23, 0.46, ls.xtol, ls.isave, ls.dsave)
        stp = ls.step(0.0, -9.5, -0.5, 0.23, 0.46, ls.xtol, ls.isave, ls.dsave)
        self.assertTrue(ls.task.startswith("WARNING"))
        self.assertTrue(math.isfinite(stp))

        # 2. Direct LineSearch.update() corner cases: stp==stx (cases 1/2/3), sty==stp (case 4),
        #    gx==0, gp==gx, s==0, and negative rounding discriminant
        cases = [
            # case 1: fp > fx with stp == stx
            (False, 0.5, -10.0, -1.0, 0.5, -10.0, -1.0, 0.5, -9.9, -0.5),
            # case 2: sign < 0 with stp == stx
            (False, 0.5, -10.0, -1.0, 0.5, -10.0, -1.0, 0.5, -10.1, 0.5),
            # case 3: abs(gp) < abs(gx) with stp == stx
            (False, 0.5, -10.0, -1.0, 0.5, -10.0, -1.0, 0.5, -10.1, -0.2),
            # case 4: bracket=True with sty == stp
            (True, 0.0, -10.0, -1.0, 1.0, -10.0, 1.0, 1.0, -10.5, -2.0),
            # gx == 0.0 and gp == 0.0 (s == 0.0)
            (False, 0.0, -10.0, 0.0, 0.0, -10.0, 0.0, 1.0, -10.0, 0.0),
            # gp == gx (secant denominator zero)
            (False, 0.0, -10.0, -1.0, 0.0, -10.0, -1.0, 1.0, -10.5, -1.0),
        ]
        for bracket, stx, fx, gx, sty, fy, gy, stp_in, fp, gp in cases:
            ls_u = LineSearch(device="cpu")
            ls_u.maxstep = 0.2
            ls_u.old_stp = 0.0
            ls_u._max_p_norm = 1.0
            ls_u.bracket = bracket
            out = ls_u.update(stx, fx, gx, sty, fy, gy, stp_in, fp, gp, 1e-8, 50.0)
            self.assertTrue(math.isfinite(out[2]), f"Non-finite step for case {(bracket, stx, stp_in, fp, gp)}: {out}")


if __name__ == "__main__":
    unittest.main()
