from __future__ import annotations

import unittest

from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.wall_audit.service import WallAuditService


class TestWallAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KilnCheckpointStore(":memory:")
        self.store.publish_profile(
            CalibrationProfile(
                profile_id="cal-r1",
                rev_seq=1,
                gravity_base=1.82,
                thixotropy_base=1.45,
                pressure_base=16.0,
                channel_spans=(0.12, 0.35, 4.0),
            )
        )
        self.audit = WallAuditService(self.store)
        self.win = CutoffWindow(1765300000, 1765303600)
        self.readings = [
            StationReading(
                reading_key=f"W-{i:03d}",
                bench_id=f"B{(i % 4) + 1}",
                mold_slot=f"C{(i % 6) + 1}",
                epoch_sec=1765300100 + i * 50,
                specific_gravity=1.79 + (i % 5) * 0.015,
                thixotropy_idx=1.38 + (i % 4) * 0.04,
                injection_bar=14.8 + (i % 5) * 1.5,
                absorption_rate=1.70 + (i % 5) * 0.12,
                batch_lot=f"lot-{i % 3}",
            )
            for i in range(12)
        ]

    def tearDown(self) -> None:
        self.store.shutdown()

    def test_five_mode_invariance_holds_within_tolerance(self) -> None:
        res = self.audit.check_five_mode_invariance(self.readings, self.win)
        self.assertTrue(res.invariant)
        self.assertEqual(len(res.modes), 5)
        self.assertLessEqual(res.max_coeff_delta, 1e-12)
        self.assertLessEqual(res.max_offset_delta, 1e-12)
        self.assertLessEqual(res.max_mean_delta, 1e-12)
        self.assertLessEqual(res.max_var_delta, 1e-12)

    def test_reconcile_improves_mse_and_reports_safety(self) -> None:
        rec = self.audit.reconcile(self.readings, self.win)
        self.assertTrue(rec.invariant)
        self.assertTrue(rec.yield_safety_ok)
        self.assertEqual(rec.valid_rows, 12)
        self.assertLessEqual(rec.after_mse, rec.before_mse)

    def test_fault_replay_verifies_offset_lock_and_rollback(self) -> None:
        rep = self.audit.replay_fault_scenarios(self.readings, self.win)
        self.assertTrue(rep.five_mode_invariant)
        self.assertLess(rep.huge_offset_var_gap, 1e-12)
        self.assertTrue(rep.extreme_exp_safe)
        self.assertTrue(rep.optimistic_lock_guarded)
        self.assertTrue(rep.rollback_verified)
        self.assertTrue(rep.ok)

    def test_benchmark_outputs_throughput_and_peak_memory(self) -> None:
        stats = self.audit.benchmark(items=320, batches=8)
        self.assertEqual(stats.items, 320)
        self.assertEqual(stats.batches, 8)
        self.assertGreater(stats.items_per_sec, 0.0)
        self.assertGreater(stats.peak_mem_kb, 0.0)

    def test_benchmark_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.audit.benchmark(items=0, batches=4)
        with self.assertRaises(ValueError):
            self.audit.benchmark(items=100, batches=-1)

    def test_invariance_with_future_and_empty_slot_contamination(self) -> None:
        noisy = list(self.readings) + [
            StationReading("W-FUT", "B9", "C9", 1765309999, 2.5, 0.5, 25.0, 5.0, False, "lot-fut"),
            StationReading("W-EMP", "B0", "EMPTY", 1765300500, 99.0, -99.0, 0.0, 0.0, True, "lot-emp"),
        ]
        res = self.audit.check_five_mode_invariance(noisy, self.win)
        self.assertTrue(res.invariant)
        self.assertLessEqual(res.max_coeff_delta, 1e-12)


if __name__ == "__main__":
    unittest.main()
