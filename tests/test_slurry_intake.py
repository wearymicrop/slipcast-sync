from __future__ import annotations

import math
import unittest

from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.slurry_intake.service import SlurryIntakeGateway


def _reading(key: str, sec: int, **kw) -> StationReading:
    defaults = dict(
        reading_key=key,
        bench_id="B01",
        mold_slot="C01",
        epoch_sec=sec,
        specific_gravity=1.83,
        thixotropy_idx=1.44,
        injection_bar=16.5,
        absorption_rate=1.92,
        slot_empty=False,
        batch_lot="lot-1",
    )
    defaults.update(kw)
    return StationReading(**defaults)


class TestSlurryIntake(unittest.TestCase):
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
                thick_wall_bar_min=21.0,
            )
        )
        self.intake = SlurryIntakeGateway(self.store)
        self.win = CutoffWindow(cutoff_start=2000, cutoff_end=3000)

    def tearDown(self) -> None:
        self.store.shutdown()

    def test_future_and_expired_epochs_are_trimmed(self) -> None:
        rows = [
            _reading("K-old", 1999),
            _reading("K-open", 2000),
            _reading("K-close", 3000),
            _reading("K-future", 3001),
        ]
        env = self.intake.filter_and_mask(rows, self.win)
        self.assertEqual(env.expired_trimmed, 1)
        self.assertEqual(env.future_trimmed, 1)
        self.assertEqual(env.live_rows, 2)
        self.assertEqual([f.reading_key for f in env.frames], ["K-close", "K-open"])

    def test_empty_molds_and_non_positive_feed_masked_to_zero(self) -> None:
        rows = [
            _reading("K-live", 2100),
            _reading("K-empty-flag", 2101, slot_empty=True, injection_bar=22.0),
            _reading("K-empty-name", 2102, mold_slot="EMPTY"),
            _reading("K-zero-bar", 2103, injection_bar=0.0),
        ]
        env = self.intake.filter_and_mask(rows, self.win)
        self.assertEqual(env.live_rows, 1)
        self.assertEqual(env.empty_slot_rows, 3)
        by_key = {f.reading_key: f for f in env.frames}
        self.assertGreater(by_key["K-live"].slot_weight, 0.0)
        for k in ("K-empty-flag", "K-empty-name", "K-zero-bar"):
            self.assertEqual(by_key[k].slot_weight, 0.0)
            self.assertEqual(by_key[k].injection_bar, 0.0)

    def test_sentinel_and_non_finite_sensors_isolated(self) -> None:
        rows = [
            _reading("K-nan", 2200, specific_gravity=math.nan),
            _reading("K-inf", 2201, injection_bar=math.inf),
            _reading("K-sent", 2202, thixotropy_idx=-999.0),
        ]
        env = self.intake.filter_and_mask(rows, self.win)
        self.assertEqual(env.live_rows, 0)
        self.assertEqual(env.faulty_sensor_rows, 3)
        self.assertTrue(all(f.slot_weight == 0.0 for f in env.frames))

    def test_thick_wall_pressure_cycle_flagging(self) -> None:
        rows = [
            _reading("K-std", 2300, injection_bar=16.0),
            _reading("K-thick", 2301, injection_bar=22.4),
        ]
        env = self.intake.filter_and_mask(rows, self.win)
        by_key = {f.reading_key: f for f in env.frames}
        self.assertFalse(by_key["K-std"].thick_wall_cycle)
        self.assertTrue(by_key["K-thick"].thick_wall_cycle)

    def test_slice_and_append_empty_molds(self) -> None:
        rows = [_reading(f"K-{i}", 2400 + i) for i in range(5)]
        chunks = self.intake.slice_batches(rows, 2)
        self.assertEqual([len(c) for c in chunks], [2, 2, 1])
        padded = self.intake.append_empty_molds(rows, pad_count=4, stamp_sec=2500)
        env = self.intake.filter_and_mask(padded, self.win)
        self.assertEqual(env.live_rows, 5)
        self.assertEqual(env.empty_slot_rows, 4)

    def test_invalid_window_and_chunk_size_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.intake.filter_and_mask([], CutoffWindow(3000, 2000))
        with self.assertRaises(ValueError):
            self.intake.slice_batches([], 0)


if __name__ == "__main__":
    unittest.main()
