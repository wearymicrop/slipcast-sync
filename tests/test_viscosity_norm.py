from __future__ import annotations

import math
import unittest

from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.slurry_intake.service import SlurryIntakeGateway
from slipcast_sync.viscosity_norm.service import ViscosityNormEngine


class TestViscosityNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KilnCheckpointStore(":memory:")
        self.cal = CalibrationProfile(
            profile_id="cal-r1",
            rev_seq=1,
            gravity_base=1.82,
            thixotropy_base=1.45,
            pressure_base=16.0,
            channel_spans=(0.10, 0.25, 4.0),
        )
        self.store.publish_profile(self.cal)
        self.intake = SlurryIntakeGateway(self.store)
        self.norm = ViscosityNormEngine(self.store)
        self.win = CutoffWindow(1000, 3000)

    def tearDown(self) -> None:
        self.store.shutdown()

    def test_calibrated_scaling_values(self) -> None:
        rd = StationReading("V-1", "B1", "C1", 1500, 1.92, 1.20, 20.0, 2.15)
        env = self.intake.filter_and_mask([rd], self.win)
        res = self.norm.scale_envelope(env)
        z = res.frames[0].z_vector
        self.assertAlmostEqual(z[0], 1.0, places=12)
        self.assertAlmostEqual(z[1], -1.0, places=12)
        self.assertAlmostEqual(z[2], 1.0, places=12)

    def test_zero_span_channels_protected_from_div_zero(self) -> None:
        rd = StationReading("V-z", "B1", "C2", 1500, 1.90, 1.50, 18.0, 2.0)
        env = self.intake.filter_and_mask([rd], self.win)
        res = self.norm.scale_envelope(env, custom_spans=(0.0, 1e-16, 4.0))
        self.assertEqual(res.zero_span_axes, (0, 1))
        self.assertEqual(res.frames[0].z_vector[0], 0.0)
        self.assertEqual(res.frames[0].z_vector[1], 0.0)
        self.assertAlmostEqual(res.frames[0].z_vector[2], 0.5, places=12)

    def test_extreme_exponent_values_remain_finite(self) -> None:
        rd = StationReading("V-ext", "B1", "C3", 1500, 1e120, 1e-120, 16.0, 1.85)
        env = self.intake.filter_and_mask([rd], self.win)
        res = self.norm.scale_envelope(env, custom_spans=(1e118, 1e-118, 4.0))
        self.assertEqual(res.extreme_axis_hits, 1)
        self.assertTrue(all(math.isfinite(x) for x in res.frames[0].z_vector))
        self.assertAlmostEqual(res.frames[0].z_vector[0], 100.0, places=9)

    def test_empty_mold_frames_remain_zeroed(self) -> None:
        rd = StationReading("V-pad", "B1", "EMPTY", 1500, 99.0, 99.0, 0.0, 5.0, slot_empty=True)
        env = self.intake.filter_and_mask([rd], self.win)
        res = self.norm.scale_envelope(env)
        self.assertEqual(res.live_count, 0)
        self.assertEqual(res.masked_count, 1)
        self.assertEqual(res.frames[0].z_vector, (0.0, 0.0, 0.0))

    def test_huge_offset_subtraction_preserves_precision(self) -> None:
        cal_off = CalibrationProfile("cal-off", 2, 1e9, 1e9, 16.0, (1.0, 1.0, 4.0))
        self.store.publish_profile(cal_off, expected_rev=1)
        rd = StationReading("V-off", "B1", "C4", 1500, 1e9 + 2.5, 1e9 - 1.25, 20.0, 2.0)
        env = self.intake.filter_and_mask([rd], self.win, profile_id="cal-off")
        res = self.norm.scale_envelope(env, profile_id="cal-off")
        self.assertAlmostEqual(res.frames[0].z_vector[0], 2.5, places=9)
        self.assertAlmostEqual(res.frames[0].z_vector[1], -1.25, places=9)

    def test_profile_mismatch_raises_value_error(self) -> None:
        self.store.publish_profile(
            CalibrationProfile("cal-r2", 2, 1.85, 1.40, 17.0, (0.1, 0.3, 4.0)),
            expected_rev=1,
        )
        rd = StationReading("V-mis", "B1", "C5", 1500, 1.85, 1.40, 17.0, 1.9)
        env1 = self.intake.filter_and_mask([rd], self.win, profile_id="cal-r1")
        with self.assertRaises(ValueError):
            self.norm.scale_envelope(env1, profile_id="cal-r2")


if __name__ == "__main__":
    unittest.main()
