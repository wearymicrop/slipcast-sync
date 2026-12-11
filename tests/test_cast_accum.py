from __future__ import annotations

import math
import unittest

from slipcast_sync.cast_accum.contracts import ProfileDriftError
from slipcast_sync.cast_accum.service import CastAccumController
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.mold_combine.service import MoldCombineService
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.slurry_intake.service import SlurryIntakeGateway
from slipcast_sync.viscosity_norm.service import ViscosityNormEngine


class TestCastAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KilnCheckpointStore(":memory:")
        self.cal1 = CalibrationProfile(
            profile_id="cal-r1",
            rev_seq=1,
            gravity_base=1.82,
            thixotropy_base=1.45,
            pressure_base=16.0,
            channel_spans=(0.12, 0.35, 4.0),
            step_eta=0.06,
            decay_beta=0.95,
            clip_radius=1.5,
        )
        self.store.publish_profile(self.cal1)
        self.intake = SlurryIntakeGateway(self.store)
        self.norm = ViscosityNormEngine(self.store)
        self.combiner = MoldCombineService()
        self.accum = CastAccumController(self.store, self.combiner)
        self.win = CutoffWindow(1000, 4000)

    def tearDown(self) -> None:
        self.store.shutdown()

    def test_micro_batch_and_full_batch_updates_agree(self) -> None:
        rows = [
            StationReading(
                reading_key=f"G-{i:02d}",
                bench_id="B01",
                mold_slot=f"C{i}",
                epoch_sec=1200 + i * 30,
                specific_gravity=1.80 + i * 0.01,
                thixotropy_idx=1.40 + (i % 3) * 0.04,
                injection_bar=15.0 + i * 0.6,
                absorption_rate=1.78 + i * 0.05,
                batch_lot=f"lot-{i % 2}",
            )
            for i in range(10)
        ]
        buf_full = self.accum.open_buffer("cal-r1")
        env_all = self.intake.filter_and_mask(rows, self.win)
        sc_all = self.norm.scale_envelope(env_all)
        pkt_all = self.combiner.pack_chunk(sc_all.frames, buf_full.anchor_coeffs, buf_full.anchor_offset, "cal-r1")
        out_full = self.accum.settle(self.accum.push_packet(buf_full, pkt_all))

        buf_micro = self.accum.open_buffer("cal-r1")
        for chunk in self.intake.slice_batches(rows, 2):
            env_c = self.intake.filter_and_mask(chunk, self.win)
            sc_c = self.norm.scale_envelope(env_c)
            pkt_c = self.combiner.pack_chunk(sc_c.frames, buf_micro.anchor_coeffs, buf_micro.anchor_offset, "cal-r1")
            buf_micro = self.accum.push_packet(buf_micro, pkt_c)
        out_micro = self.accum.settle(buf_micro)

        self.assertAlmostEqual(out_micro.next_offset, out_full.next_offset, places=12)
        for ax in range(3):
            self.assertAlmostEqual(out_micro.next_coeffs[ax], out_full.next_coeffs[ax], places=12)

    def test_calibration_drift_rejects_stale_buffer_and_realigns(self) -> None:
        cal2 = CalibrationProfile("cal-r2", 2, 1.84, 1.42, 17.0, (0.12, 0.35, 4.0))
        self.store.publish_profile(cal2, expected_rev=1)
        buf1 = self.accum.open_buffer("cal-r1")

        rd = StationReading("D-1", "B1", "C1", 1500, 1.86, 1.40, 18.0, 2.05)
        env2 = self.intake.filter_and_mask([rd], self.win, profile_id="cal-r2")
        sc2 = self.norm.scale_envelope(env2, profile_id="cal-r2")
        pkt2 = self.combiner.pack_chunk(sc2.frames, buf1.anchor_coeffs, buf1.anchor_offset, "cal-r2")

        with self.assertRaises(ProfileDriftError):
            self.accum.push_packet(buf1, pkt2)

        fresh, flushed = self.accum.realign_buffer(buf1, cal2)
        self.assertTrue(flushed)
        self.assertEqual(fresh.profile_id, "cal-r2")
        self.assertEqual(fresh.micro_chunks, 0)
        pushed = self.accum.push_packet(fresh, pkt2)
        self.assertEqual(pushed.row_count(), 1)

    def test_decay_schedule_monotonically_attenuates_eta(self) -> None:
        e0 = CastAccumController.scheduled_eta(0.1, 0.9, 0)
        e1 = CastAccumController.scheduled_eta(0.1, 0.9, 1)
        e2 = CastAccumController.scheduled_eta(0.1, 0.9, 2)
        self.assertAlmostEqual(e0, 0.1, places=12)
        self.assertAlmostEqual(e1, 0.09, places=12)
        self.assertAlmostEqual(e2, 0.081, places=12)

    def test_bound_norm_handles_huge_and_tiny_gradients(self) -> None:
        big, _, eff, did_clip = CastAccumController.bound_norm((6e120, -8e120, 0.0, 0.0), radius=2.0)
        self.assertTrue(did_clip)
        self.assertTrue(all(math.isfinite(x) for x in big))
        self.assertAlmostEqual(eff, 2.0, places=12)
        self.assertAlmostEqual(big[0], 1.2, places=12)
        self.assertAlmostEqual(big[1], -1.6, places=12)

        tiny, raw_n, eff_n, did_clip_t = CastAccumController.bound_norm((3e-120, 4e-120, 0.0, 0.0), radius=1.0)
        self.assertFalse(did_clip_t)
        self.assertAlmostEqual(raw_n / 1e-120, 5.0, places=9)
        self.assertEqual(eff_n, raw_n)
        self.assertEqual(tiny[0], 3e-120)

    def test_empty_buffer_settlement_preserves_anchor(self) -> None:
        buf = self.accum.open_buffer("cal-r1")
        out = self.accum.settle(buf)
        self.assertEqual(out.next_coeffs, buf.anchor_coeffs)
        self.assertEqual(out.next_offset, buf.anchor_offset)
        self.assertEqual(out.next_decay_step, buf.decay_step)

    def test_estimate_rate_accuracy(self) -> None:
        est = CastAccumController.estimate_rate((1.0, -2.0, 0.5), (0.2, 0.1, 0.4), 1.8)
        self.assertAlmostEqual(est, 1.8 + 0.2 - 0.2 + 0.2, places=12)


if __name__ == "__main__":
    unittest.main()
