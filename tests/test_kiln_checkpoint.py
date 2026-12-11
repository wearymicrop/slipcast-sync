from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, OptimisticLockError
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore


def _cal(pid: str = "cal-r1", rev: int = 1) -> CalibrationProfile:
    return CalibrationProfile(
        profile_id=pid,
        rev_seq=rev,
        gravity_base=1.82,
        thixotropy_base=1.45,
        pressure_base=16.0,
        channel_spans=(0.12, 0.35, 4.0),
    )


class TestKilnCheckpoint(unittest.TestCase):
    def test_wal_persists_profile_and_snapshot_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "kiln.sqlite3"
            store = KilnCheckpointStore(db)
            store.publish_profile(_cal("cal-r1", 1))
            head = store.head_snapshot("cal-r1")
            store.commit_snapshot(
                submit_id="sub-disk-1",
                profile_id="cal-r1",
                expected_prior_id=head.snapshot_id,
                batch_lots=("lot-1",),
                coeffs=(0.24, -0.14, 0.33),
                offset=1.89,
                decay_step=1,
                rows_ingested=8,
                content_hash=store.hash_canonical({"v": 1}),
                response_body={"ok": True},
            )
            store.shutdown()

            reopen = KilnCheckpointStore(db)
            try:
                self.assertEqual(reopen.active_profile().profile_id, "cal-r1")
                latest = reopen.head_snapshot("cal-r1")
                self.assertEqual(latest.rows_ingested, 8)
                self.assertEqual(latest.decay_step, 1)
            finally:
                reopen.shutdown()

    def test_optimistic_lock_rejects_stale_calibration_rev(self) -> None:
        store = KilnCheckpointStore(":memory:")
        try:
            store.publish_profile(_cal("cal-r1", 1))
            with self.assertRaises(OptimisticLockError):
                store.publish_profile(_cal("cal-r2", 2), expected_rev=0)
            p2 = store.publish_profile(_cal("cal-r2", 2), expected_rev=1)
            self.assertEqual(p2.rev_seq, 2)
            self.assertEqual(store.active_profile().profile_id, "cal-r2")
        finally:
            store.shutdown()

    def test_optimistic_lock_rejects_stale_snapshot_head(self) -> None:
        store = KilnCheckpointStore(":memory:")
        try:
            store.publish_profile(_cal())
            seed = store.head_snapshot("cal-r1")
            snap1 = store.commit_snapshot(
                submit_id="sub-1",
                profile_id="cal-r1",
                expected_prior_id=seed.snapshot_id,
                batch_lots=("lot-a",),
                coeffs=(0.23, -0.15, 0.32),
                offset=1.86,
                decay_step=1,
                rows_ingested=4,
                content_hash=store.hash_canonical({"s": 1}),
                response_body={},
            )
            with self.assertRaises(OptimisticLockError):
                store.commit_snapshot(
                    submit_id="sub-2-stale",
                    profile_id="cal-r1",
                    expected_prior_id=seed.snapshot_id,
                    batch_lots=("lot-b",),
                    coeffs=(0.25, -0.15, 0.30),
                    offset=1.87,
                    decay_step=2,
                    rows_ingested=8,
                    content_hash=store.hash_canonical({"s": 2}),
                    response_body={},
                )
            self.assertEqual(store.head_snapshot("cal-r1").snapshot_id, snap1.snapshot_id)
        finally:
            store.shutdown()

    def test_idempotent_commit_and_payload_conflict(self) -> None:
        store = KilnCheckpointStore(":memory:")
        try:
            store.publish_profile(_cal())
            seed = store.head_snapshot("cal-r1")
            digest = store.hash_canonical({"lot": "x"})
            s1 = store.commit_snapshot(
                submit_id="sub-idem",
                profile_id="cal-r1",
                expected_prior_id=seed.snapshot_id,
                batch_lots=("lot-x",),
                coeffs=(0.22, -0.15, 0.31),
                offset=1.85,
                decay_step=1,
                rows_ingested=3,
                content_hash=digest,
                response_body={"rows": 3},
            )
            s2 = store.commit_snapshot(
                submit_id="sub-idem",
                profile_id="cal-r1",
                expected_prior_id=seed.snapshot_id,
                batch_lots=("lot-x",),
                coeffs=(0.22, -0.15, 0.31),
                offset=1.85,
                decay_step=1,
                rows_ingested=3,
                content_hash=digest,
                response_body={"rows": 3},
            )
            self.assertEqual(s1.snapshot_id, s2.snapshot_id)
            with self.assertRaises(OptimisticLockError):
                store.commit_snapshot(
                    submit_id="sub-idem",
                    profile_id="cal-r1",
                    expected_prior_id=s1.snapshot_id,
                    batch_lots=("lot-x",),
                    coeffs=(0.3, -0.1, 0.3),
                    offset=1.9,
                    decay_step=2,
                    rows_ingested=6,
                    content_hash=store.hash_canonical({"lot": "mutated"}),
                    response_body={},
                )
        finally:
            store.shutdown()

    def test_rollback_late_lot_restores_clean_prior_snapshot(self) -> None:
        store = KilnCheckpointStore(":memory:")
        try:
            store.publish_profile(_cal())
            seed = store.head_snapshot("cal-r1")
            s_ok = store.commit_snapshot(
                submit_id="sub-ok",
                profile_id="cal-r1",
                expected_prior_id=seed.snapshot_id,
                batch_lots=("lot-good",),
                coeffs=(0.24, -0.14, 0.32),
                offset=1.87,
                decay_step=1,
                rows_ingested=5,
                content_hash=store.hash_canonical({"ok": 1}),
                response_body={},
            )
            s_bad = store.commit_snapshot(
                submit_id="sub-bad",
                profile_id="cal-r1",
                expected_prior_id=s_ok.snapshot_id,
                batch_lots=("lot-cracked",),
                coeffs=(0.99, 0.99, 0.99),
                offset=5.0,
                decay_step=2,
                rows_ingested=9,
                content_hash=store.hash_canonical({"bad": 2}),
                response_body={},
            )
            store.commit_snapshot(
                submit_id="sub-after",
                profile_id="cal-r1",
                expected_prior_id=s_bad.snapshot_id,
                batch_lots=("lot-after",),
                coeffs=(0.95, 0.92, 0.91),
                offset=4.8,
                decay_step=3,
                rows_ingested=12,
                content_hash=store.hash_canonical({"after": 3}),
                response_body={},
            )
            rb = store.rollback_lot("lot-cracked", reason="delayed_cavity_crack")
            self.assertEqual(len(rb.voided_snapshots), 2)
            self.assertEqual(rb.active_snapshot.snapshot_id, s_ok.snapshot_id)
            self.assertEqual(store.head_snapshot("cal-r1").coeffs, s_ok.coeffs)
            self.assertIsNone(store.find_receipt("sub-bad"))
            self.assertIsNone(store.find_receipt("sub-after"))
        finally:
            store.shutdown()

    def test_isolated_mold_logging_and_journal(self) -> None:
        store = KilnCheckpointStore(":memory:")
        try:
            store.publish_profile(_cal())
            row = store.log_isolated_mold("lot-crack", "C09", "cal-r1", "CAVITY_PRESSURE_DROP", 0.85, "ISOLATE")
            molds = store.fetch_isolated_molds()
            self.assertEqual(len(molds), 1)
            self.assertEqual(molds[0].iso_id, row.iso_id)
            kinds = {e.kind for e in store.fetch_journal()}
            self.assertIn("PROFILE_PUBLISHED", kinds)
            self.assertIn("MOLD_ISOLATED", kinds)
        finally:
            store.shutdown()

    def test_missing_profile_or_lot_raises_lookup(self) -> None:
        store = KilnCheckpointStore(":memory:")
        try:
            with self.assertRaises(LookupError):
                store.active_profile()
            store.publish_profile(_cal())
            with self.assertRaises(LookupError):
                store.rollback_lot("lot-unknown", reason="none")
        finally:
            store.shutdown()


if __name__ == "__main__":
    unittest.main()
