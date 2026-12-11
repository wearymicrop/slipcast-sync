from __future__ import annotations

import unittest

from slipcast_sync.crack_gate.service import CrackGateArbiter
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.slurry_intake.service import SlurryIntakeGateway
from slipcast_sync.viscosity_norm.service import ViscosityNormEngine


class TestCrackGate(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KilnCheckpointStore(":memory:")
        self.cal = CalibrationProfile(
            profile_id="cal-r1",
            rev_seq=1,
            gravity_base=1.82,
            thixotropy_base=1.45,
            pressure_base=16.0,
            channel_spans=(0.12, 0.35, 4.0),
            crack_residual_cap=0.30,
            thick_wall_bar_min=21.0,
        )
        self.store.publish_profile(self.cal)
        self.intake = SlurryIntakeGateway(self.store)
        self.norm = ViscosityNormEngine(self.store)
        self.gate = CrackGateArbiter(self.store)
        self.win = CutoffWindow(1000, 3000)

    def tearDown(self) -> None:
        self.store.shutdown()

    def _nominal_readings(self) -> list[StationReading]:
        return [
            StationReading(f"N-{i}", "B1", f"C{i}", 1200 + i, 1.82, 1.45, 16.0, 1.88, batch_lot=f"lot-ok-{i % 2}")
            for i in range(4)
        ]

    def test_nominal_lots_pass_with_full_gain(self) -> None:
        env = self.intake.filter_and_mask(self._nominal_readings(), self.win)
        sc = self.norm.scale_envelope(env)
        summary = self.gate.adjudicate(sc.frames, self.cal.seed_coeffs, self.cal.seed_offset)
        self.assertEqual(summary.isolated_lots, ())
        self.assertTrue(summary.yield_safety_ok)
        self.assertTrue(all(g == 1.0 for g in summary.lot_gains.values()))

    def test_pressure_drop_cavity_leak_is_isolated_and_persisted(self) -> None:
        rows = self._nominal_readings() + [
            StationReading("CRACK-1", "B2", "C9", 1300, 1.82, 1.45, 6.5, 2.25, batch_lot="lot-leak")
        ]
        env = self.intake.filter_and_mask(rows, self.win)
        sc = self.norm.scale_envelope(env)
        summary = self.gate.adjudicate(
            sc.frames, self.cal.seed_coeffs, self.cal.seed_offset, record_events=True
        )
        self.assertIn("lot-leak", summary.isolated_lots)
        self.assertEqual(summary.lot_gains["lot-leak"], 0.0)
        logged = self.store.fetch_isolated_molds()
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0].fault_tag, "CAVITY_PRESSURE_DROP")

    def test_moderate_absorption_drift_is_attenuated(self) -> None:
        rows = self._nominal_readings() + [
            StationReading("DRIFT-1", "B2", "C8", 1310, 1.82, 1.45, 16.0, 2.30, batch_lot="lot-drift")
        ]
        env = self.intake.filter_and_mask(rows, self.win)
        sc = self.norm.scale_envelope(env)
        summary = self.gate.adjudicate(sc.frames, self.cal.seed_coeffs, self.cal.seed_offset)
        self.assertIn("lot-drift", summary.attenuated_lots)
        self.assertGreater(summary.lot_gains["lot-drift"], 0.0)
        self.assertLess(summary.lot_gains["lot-drift"], 1.0)

    def test_thick_wall_high_pressure_cycle_is_preserved(self) -> None:
        rows = self._nominal_readings() + [
            StationReading("THICK-1", "B3", "C7", 1320, 1.84, 1.42, 23.0, 2.85, batch_lot="lot-thick")
        ]
        env = self.intake.filter_and_mask(rows, self.win)
        sc = self.norm.scale_envelope(env)
        summary = self.gate.adjudicate(sc.frames, self.cal.seed_coeffs, self.cal.seed_offset)
        self.assertIn("lot-thick", summary.preserved_thick_wall_lots)
        self.assertEqual(summary.lot_gains["lot-thick"], 1.0)
        self.assertNotIn("lot-thick", summary.isolated_lots)

    def test_yield_safety_flag_trips_when_majority_isolated(self) -> None:
        rows = [
            StationReading("BAD-1", "B1", "C1", 1200, 1.82, 1.45, 5.0, 3.0, batch_lot="lot-b1"),
            StationReading("BAD-2", "B2", "C2", 1201, 1.82, 1.45, 5.5, 3.1, batch_lot="lot-b2"),
            StationReading("OK-1", "B3", "C3", 1202, 1.82, 1.45, 16.0, 1.86, batch_lot="lot-ok"),
        ]
        env = self.intake.filter_and_mask(rows, self.win)
        sc = self.norm.scale_envelope(env)
        summary = self.gate.adjudicate(sc.frames, self.cal.seed_coeffs, self.cal.seed_offset)
        self.assertFalse(summary.yield_safety_ok)
        self.assertEqual(len(summary.isolated_lots), 2)

    def test_empty_frames_returns_safe_empty_summary(self) -> None:
        summary = self.gate.adjudicate((), self.cal.seed_coeffs, self.cal.seed_offset)
        self.assertTrue(summary.yield_safety_ok)
        self.assertEqual(summary.dispositions, ())


if __name__ == "__main__":
    unittest.main()
