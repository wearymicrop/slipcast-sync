from __future__ import annotations

import math
import random
import unittest

from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.mold_combine.service import MoldCombineService
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.slurry_intake.service import SlurryIntakeGateway
from slipcast_sync.viscosity_norm.service import ViscosityNormEngine


class TestMoldCombine(unittest.TestCase):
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
        self.intake = SlurryIntakeGateway(self.store)
        self.norm = ViscosityNormEngine(self.store)
        self.combiner = MoldCombineService()
        self.win = CutoffWindow(1000, 5000)
        self.coeffs = (0.22, -0.15, 0.31)
        self.offset = 1.85
        self.readings = [
            StationReading(
                reading_key=f"C-{i:03d}",
                bench_id=f"B{(i % 4) + 1}",
                mold_slot=f"M{(i % 6) + 1}",
                epoch_sec=1200 + i * 25,
                specific_gravity=1.78 + (i % 7) * 0.015,
                thixotropy_idx=1.36 + (i % 5) * 0.04,
                injection_bar=14.5 + (i % 6) * 1.4,
                absorption_rate=1.65 + (i % 7) * 0.11,
                batch_lot=f"lot-{i % 3}",
            )
            for i in range(16)
        ]

    def tearDown(self) -> None:
        self.store.shutdown()

    def _scale(self, subset):
        env = self.intake.filter_and_mask(subset, self.win)
        return self.norm.scale_envelope(env).frames

    def test_single_micro_and_full_batch_reduction_match(self) -> None:
        full = self.combiner.reduce_frames(self._scale(self.readings), self.coeffs, self.offset, "cal-r1")

        single_pkts = [
            self.combiner.pack_chunk(self._scale([r]), self.coeffs, self.offset, "cal-r1")
            for r in self.readings
        ]
        from_single = self.combiner.materialize(self.combiner.combine_packets(single_pkts))

        micro_pkts = [
            self.combiner.pack_chunk(self._scale(c), self.coeffs, self.offset, "cal-r1")
            for c in self.intake.slice_batches(self.readings, 3)
        ]
        from_micro = self.combiner.materialize(self.combiner.combine_packets(micro_pkts))

        for cand in (from_single, from_micro):
            self.assertEqual(cand.valid_rows, full.valid_rows)
            self.assertAlmostEqual(cand.weight_total, full.weight_total, places=12)
            self.assertAlmostEqual(cand.rate_mean, full.rate_mean, places=12)
            self.assertAlmostEqual(cand.rate_variance, full.rate_variance, places=12)
            self.assertAlmostEqual(cand.grad_offset, full.grad_offset, places=12)
            for ax in range(3):
                self.assertAlmostEqual(cand.feat_means[ax], full.feat_means[ax], places=12)
                self.assertAlmostEqual(cand.feat_variances[ax], full.feat_variances[ax], places=12)
                self.assertAlmostEqual(cand.grad_coeffs[ax], full.grad_coeffs[ax], places=12)

    def test_permutation_invariance_across_shuffles(self) -> None:
        ref = self.combiner.reduce_frames(self._scale(self.readings), self.coeffs, self.offset, "cal-r1")
        rng = random.Random(999)
        for _ in range(4):
            perm = list(self.readings)
            rng.shuffle(perm)
            pkts = [
                self.combiner.pack_chunk(self._scale(c), self.coeffs, self.offset, "cal-r1")
                for c in self.intake.slice_batches(perm, 4)
            ]
            rng.shuffle(pkts)
            got = self.combiner.materialize(self.combiner.combine_packets(pkts))
            self.assertAlmostEqual(got.rate_variance, ref.rate_variance, places=12)
            for ax in range(3):
                self.assertAlmostEqual(got.grad_coeffs[ax], ref.grad_coeffs[ax], places=12)

    def test_empty_mold_padding_has_zero_impact(self) -> None:
        base = self.combiner.reduce_frames(self._scale(self.readings), self.coeffs, self.offset, "cal-r1")
        padded = self.intake.append_empty_molds(self.readings, pad_count=7, stamp_sec=1800)
        got = self.combiner.reduce_frames(self._scale(padded), self.coeffs, self.offset, "cal-r1")
        self.assertEqual(got.valid_rows, base.valid_rows)
        self.assertEqual(got.feat_means, base.feat_means)
        self.assertEqual(got.feat_variances, base.feat_variances)
        self.assertEqual(got.grad_coeffs, base.grad_coeffs)

    def test_huge_offset_variance_without_cancellation(self) -> None:
        self.store.publish_profile(
            CalibrationProfile("cal-off", 2, 0.0, 0.0, 0.0, (1.0, 1.0, 1.0)),
            expected_rev=1,
        )
        rows = [
            StationReading(f"O-{k}", "B1", "C1", 1500 + k, 1e9 + float(k + 1), 1e9 + float(k + 1) * 2.0, 16.0, 1.8)
            for k in range(4)
        ]
        env = self.intake.filter_and_mask(rows, self.win, profile_id="cal-off")
        sc = self.norm.scale_envelope(env, profile_id="cal-off")
        agg = self.combiner.reduce_frames(sc.frames, (0.0, 0.0, 0.0), 1.8, "cal-off")
        self.assertAlmostEqual(agg.feat_variances[0], 1.25, places=12)
        self.assertAlmostEqual(agg.feat_variances[1], 5.0, places=12)

    def test_extreme_scale_moment_block_no_overflow(self) -> None:
        self.store.publish_profile(
            CalibrationProfile("cal-hi", 2, 0.0, 0.0, 0.0, (1.0, 1.0, 1.0)),
            expected_rev=1,
        )
        rows = [
            StationReading("H-1", "B1", "C1", 1500, 1e120, 1e-120, 16.0, 1.8),
            StationReading("H-2", "B1", "C2", 1501, 3e120, 3e-120, 16.0, 2.0),
        ]
        env = self.intake.filter_and_mask(rows, self.win, profile_id="cal-hi")
        sc = self.norm.scale_envelope(env, profile_id="cal-hi")
        agg = self.combiner.reduce_frames(sc.frames, (0.0, 0.0, 0.0), 1.9, "cal-hi")
        self.assertTrue(math.isfinite(agg.feat_means[0]))
        self.assertTrue(math.isfinite(agg.feat_variances[0]))
        self.assertAlmostEqual(agg.feat_variances[0] / 1e240, 1.0, places=9)

    def test_lot_gain_zero_excludes_isolated_lot(self) -> None:
        frames = self._scale(self.readings)
        agg = self.combiner.reduce_frames(
            frames, self.coeffs, self.offset, "cal-r1", lot_gains={"lot-0": 0.0, "lot-1": 1.0, "lot-2": 1.0}
        )
        self.assertNotIn("lot-0", agg.batch_lots)
        self.assertEqual(agg.valid_rows, 10)

    def test_blank_input_returns_zero_report(self) -> None:
        agg = self.combiner.reduce_frames((), self.coeffs, self.offset, "cal-r1")
        self.assertEqual(agg.valid_rows, 0)
        self.assertEqual(agg.grad_coeffs, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
