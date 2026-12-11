"""Concurrency, natural-key correction, crash-resume and gap-policy regression tests."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from slipcast_sync.http_api import SlipcastApiRouter
from slipcast_sync.kiln_checkpoint.contracts import OptimisticLockError
from slipcast_sync.pipeline import SlipcastWorkflow
from slipcast_sync.slurry_intake.contracts import CutoffWindow

WIN = CutoffWindow(cutoff_start=1765300000, cutoff_end=1765303600)


def _reading(bench: str, key: str, rate: float = 1.92, **over) -> dict:
    base = {
        "reading_key": key,
        "bench_id": bench,
        "mold_slot": "C01",
        "epoch_sec": 1765300200,
        "specific_gravity": 1.83,
        "thixotropy_idx": 1.44,
        "injection_bar": 16.5,
        "absorption_rate": rate,
        "slot_empty": False,
        "batch_lot": f"lot-{bench}",
    }
    base.update(over)
    return base


class TestConcurrentSubmission(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "kiln.sqlite3"
        self.wf = SlipcastWorkflow(self.db)
        self.router = SlipcastApiRouter(self.wf)

    def tearDown(self) -> None:
        self.wf.shutdown()
        self.tmp.cleanup()

    def _post(self, submit_id: str, rows: list[dict]) -> tuple[int, dict]:
        body = json.dumps({
            "submit_id": submit_id,
            "cutoff_start": WIN.cutoff_start,
            "cutoff_end": WIN.cutoff_end,
            "readings": rows,
        }).encode()
        return self.router.dispatch("POST", "/api/cast/submit", body)

    def test_parallel_benches_with_same_reading_key_all_count(self) -> None:
        errors: list[str] = []

        def worker(bench: str) -> None:
            rows = [_reading(bench, "M-SAME", 2.05)]
            rows += [_reading(bench, f"M-{bench}-{n}") for n in range(1, 5)]
            code, payload = self._post(f"sub-{bench}", rows)
            if code != 200:
                errors.append(f"{bench}: {code} {payload}")

        threads = [threading.Thread(target=worker, args=(f"B{n:02d}",)) for n in range(1, 7)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        head = self.wf.store.head_snapshot()
        self.assertEqual(head.rows_ingested, 30)
        self.assertEqual(head.decay_step, 6)
        same_key = [r for r in self.wf.store.ledger_status() if r["reading_key"] == "M-SAME"]
        self.assertEqual(len(same_key), 6)
        self.assertTrue(all(r["status"] == "ACTIVE" for r in same_key))

    def test_identical_concurrent_retry_is_idempotent(self) -> None:
        rows = [_reading("B01", f"M-{n}", rate=2.0) for n in range(4)]
        codes: list[int] = []
        payloads: list[dict] = []

        def retry() -> None:
            code, payload = self._post("sub-dup", rows)
            codes.append(code)
            payloads.append(payload)

        threads = [threading.Thread(target=retry) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(codes, [200, 200, 200, 200])
        self.assertEqual(self.wf.store.head_snapshot().rows_ingested, 4)
        self.assertEqual(sum(1 for p in payloads if p.get("replayed")), 3)


class TestSameBenchCorrection(unittest.TestCase):
    def setUp(self) -> None:
        self.wf = SlipcastWorkflow(":memory:")
        self.router = SlipcastApiRouter(self.wf)
        for bench in ("B01", "B02"):
            rows = [_reading(bench, "M-SAME", 2.05)]
            rows += [_reading(bench, f"M-{bench}-{n}") for n in range(1, 4)]
            code, _ = self.router.dispatch(
                "POST",
                "/api/cast/submit",
                json.dumps({
                    "submit_id": f"sub-{bench}",
                    "cutoff_start": WIN.cutoff_start,
                    "cutoff_end": WIN.cutoff_end,
                    "readings": rows,
                }).encode(),
            )
            self.assertEqual(code, 200)

    def tearDown(self) -> None:
        self.wf.shutdown()

    def test_correction_replaces_without_double_count_and_rebuilds_chain(self) -> None:
        before = self.wf.store.head_snapshot()
        self.assertEqual(before.rows_ingested, 8)
        corrected = _reading("B01", "M-SAME", rate=2.77)
        code, payload = self.router.dispatch(
            "POST",
            "/api/cast/submit",
            json.dumps({
                "submit_id": "sub-fix",
                "cutoff_start": WIN.cutoff_start,
                "cutoff_end": WIN.cutoff_end,
                "readings": [corrected],
            }).encode(),
        )
        self.assertEqual(code, 200)
        after = self.wf.store.head_snapshot()
        # Replacement, not addition: same total rows, same number of gradient steps.
        self.assertEqual(after.rows_ingested, 8)
        self.assertEqual(after.decay_step, before.decay_step)
        versions = [
            r for r in self.wf.store.ledger_status()
            if r["bench_id"] == "B01" and r["reading_key"] == "M-SAME"
        ]
        self.assertEqual({r["status"] for r in versions}, {"ACTIVE", "SUPERSEDED"})
        self.assertEqual(len(versions), 2)
        # The rebuilt chain replays both historical submits.
        self.assertEqual(len(payload["correction"]["replayed_submissions"]), 2)

        # Re-sending the identical correction is idempotent, not a conflicting submit_id.
        code2, payload2 = self.router.dispatch(
            "POST",
            "/api/cast/submit",
            json.dumps({
                "submit_id": "sub-fix",
                "cutoff_start": WIN.cutoff_start,
                "cutoff_end": WIN.cutoff_end,
                "readings": [corrected],
            }).encode(),
        )
        self.assertEqual(code2, 200)
        self.assertTrue(payload2["replayed"])
        self.assertEqual(self.wf.store.head_snapshot().rows_ingested, 8)

    def test_unrelated_partial_submit_id_reuse_still_conflicts(self) -> None:
        with self.assertRaises(OptimisticLockError):
            self.wf.submit_batch(
                "sub-B01",
                self.wf.intake.load_readings([_reading("B01", "M-1")]),
                WIN,
            )


class TestPowerLossResume(unittest.TestCase):
    def test_wal_state_survives_restart_and_rolls_back_uncommitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "kiln.sqlite3"
            wf = SlipcastWorkflow(db)
            code, _ = SlipcastApiRouter(wf).dispatch(
                "POST",
                "/api/cast/submit",
                json.dumps({
                    "submit_id": "sub-1",
                    "cutoff_start": WIN.cutoff_start,
                    "cutoff_end": WIN.cutoff_end,
                    "readings": [_reading("B01", f"M-{n}") for n in range(4)],
                }).encode(),
            )
            self.assertEqual(code, 200)
            head = wf.store.head_snapshot()
            wf.shutdown()

            reopened = SlipcastWorkflow(db)
            resumed = reopened.store.head_snapshot()
            self.assertEqual(resumed.rows_ingested, head.rows_ingested)
            self.assertEqual(resumed.decay_step, head.decay_step)

            # A failure inside the atomic publish transaction leaves no trace.
            before_rows = resumed.rows_ingested
            with self.assertRaises(RuntimeError):
                with reopened.store._db:
                    reopened.store.insert_rebuilt_snapshot(
                        profile_id=resumed.profile_id,
                        submit_id="sub-lost",
                        batch_lots=("lot-lost",),
                        coeffs=(0.5, 0.5, 0.5),
                        offset=2.0,
                        decay_step=resumed.decay_step + 1,
                        rows_ingested=before_rows + 99,
                        prior_snapshot_id=resumed.snapshot_id,
                    )
                    raise RuntimeError("simulated power loss")
            self.assertIsNone(reopened.store.find_receipt("sub-lost"))
            self.assertEqual(reopened.store.head_snapshot().rows_ingested, before_rows)
            reopened.shutdown()


class TestMissingChannelPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.wf = SlipcastWorkflow(":memory:")
        self.router = SlipcastApiRouter(self.wf)

    def tearDown(self) -> None:
        self.wf.shutdown()

    def _post(self, submit_id: str, rows: list[dict]) -> dict:
        code, payload = self.router.dispatch(
            "POST",
            "/api/cast/submit",
            json.dumps({
                "submit_id": submit_id,
                "cutoff_start": WIN.cutoff_start,
                "cutoff_end": WIN.cutoff_end,
                "readings": rows,
            }).encode(),
        )
        self.assertEqual(code, 200, payload)
        return payload

    def test_cold_gap_held_with_recorded_evidence(self) -> None:
        payload = self._post("sub-cold", [_reading("B07", "M-GAP", specific_gravity=None)])
        decision = payload["gap_decisions"][0]
        self.assertEqual(decision["action"], "HOLD_RETEST")
        self.assertEqual(decision["rule_id"], "GAP-R3-HISTORY")
        self.assertEqual(payload["intake_stats"]["held_for_retest"], 1)
        self.assertEqual(payload["aggregate"]["valid_rows"], 0)
        gaps = self.wf.pending_gaps()
        self.assertEqual(gaps["total"], 1)
        self.assertEqual(gaps["gaps"][0]["reason_code"], "INSUFFICIENT_STABLE_HISTORY")

    def test_stable_history_gap_imputed_and_down_weighted(self) -> None:
        history = [
            _reading("B08", f"M-H-{n}", specific_gravity=1.80 + 0.001 * n,
                     mold_slot="C09", batch_lot="lot-h")
            for n in range(10)
        ]
        self._post("sub-hist", history)
        payload = self._post(
            "sub-warm",
            [_reading("B08", "M-WARM", specific_gravity=None, mold_slot="C09", batch_lot="lot-h")],
        )
        decision = payload["gap_decisions"][0]
        self.assertEqual(decision["action"], "IMPUTE")
        self.assertEqual(decision["rule_id"], "GAP-R4-IMPUTE")
        self.assertGreaterEqual(decision["evidence"]["history_count"], 8)
        self.assertIn("history_cv", decision["evidence"])
        self.assertLess(decision["weight_factor"], 1.0)
        self.assertEqual(payload["aggregate"]["valid_rows"], 1)

    def test_missing_label_always_held(self) -> None:
        payload = self._post("sub-label", [_reading("B09", "M-L", absorption_rate=None)])
        self.assertEqual(payload["gap_decisions"][0]["reason_code"], "LABEL_ABSORPTION_MISSING")

    def test_retest_endpoint_resolves_held_gap(self) -> None:
        self._post("sub-cold2", [_reading("B07", "M-GAP2", specific_gravity=None)])
        retest = _reading("B07", "M-GAP2", specific_gravity=1.84)
        code, payload = self.router.dispatch(
            "POST",
            "/api/cast/retest",
            json.dumps({
                "bench_id": "B07",
                "reading_key": "M-GAP2",
                "cutoff_start": WIN.cutoff_start,
                "cutoff_end": WIN.cutoff_end,
                "reading": retest,
                "submit_id": "sub-retest",
            }).encode(),
        )
        self.assertEqual(code, 200)
        self.assertTrue(payload["gap_resolved"])
        open_gaps = self.wf.pending_gaps()["gaps"]
        self.assertFalse(
            any(g["reading_key"] == "M-GAP2" and g["bench_id"] == "B07" for g in open_gaps)
        )


if __name__ == "__main__":
    unittest.main()
