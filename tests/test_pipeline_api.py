from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from slipcast_sync.cli import run_cli
from slipcast_sync.http_api import SlipcastApiRouter, build_slipcast_server
from slipcast_sync.kiln_checkpoint.contracts import OptimisticLockError
from slipcast_sync.pipeline import SlipcastWorkflow


class TestSlipcastPipelineApi(unittest.TestCase):
    def setUp(self) -> None:
        self.wf = SlipcastWorkflow(wal_path=":memory:")
        self.router = SlipcastApiRouter(self.wf)

    def tearDown(self) -> None:
        self.wf.shutdown()

    def test_workflow_submit_and_idempotent_replay(self) -> None:
        sub_id, win, rows = self.wf.read_fixture_batch()
        first = self.wf.submit_batch(sub_id, rows, win, chunk_size=3)
        self.assertFalse(first["replayed"])
        self.assertEqual(first["intake_stats"]["live"], 8)
        self.assertEqual(first["intake_stats"]["empty_slots"], 1)
        self.assertEqual(first["intake_stats"]["future_trimmed"], 1)

        second = self.wf.submit_batch(sub_id, rows, win, chunk_size=2)
        self.assertTrue(second["replayed"])
        self.assertEqual(second["snapshot_id"], first["snapshot_id"])

    def test_conflicting_submit_id_raises_lock_error(self) -> None:
        sub_id, win, rows = self.wf.read_fixture_batch()
        self.wf.submit_batch(sub_id, rows, win)
        with self.assertRaises(OptimisticLockError):
            self.wf.submit_batch(sub_id, rows[:4], win)

    def test_router_health_routes_and_calibration(self) -> None:
        c1, b1 = self.router.dispatch("GET", "/healthz")
        self.assertEqual(c1, 200)
        self.assertTrue(b1["healthy"])

        c2, b2 = self.router.dispatch("GET", "/routes")
        self.assertEqual(c2, 200)
        uris = {e["uri"] for e in b2["endpoints"]}
        self.assertIn("/api/cast/submit", uris)
        self.assertIn("/api/cast/audit", uris)
        self.assertIn("/api/cast/rollback", uris)

        c3, b3 = self.router.dispatch("GET", "/api/calibration")
        self.assertEqual(c3, 200)
        self.assertEqual(b3["profile_id"], "cal-2026-r1")

    def test_router_submit_audit_rollback_and_isolated(self) -> None:
        sub_id, win, rows = self.wf.read_fixture_batch()
        body = json.dumps(
            {
                "submit_id": sub_id,
                "cutoff_start": win.cutoff_start,
                "cutoff_end": win.cutoff_end,
                "readings": [r.dump() for r in rows],
                "chunk_size": 3,
            }
        ).encode("utf-8")
        c_sub, b_sub = self.router.dispatch("POST", "/api/cast/submit", body)
        self.assertEqual(c_sub, 200)
        self.assertEqual(b_sub["profile_id"], "cal-2026-r1")

        c_aud, b_aud = self.router.dispatch("POST", "/api/cast/audit", body)
        self.assertEqual(c_aud, 200)
        self.assertTrue(b_aud["invariant"])

        rb_body = json.dumps({"batch_lot": "lot-north-1", "reason": "api_check"}).encode("utf-8")
        c_rb, b_rb = self.router.dispatch("POST", "/api/cast/rollback", rb_body)
        self.assertEqual(c_rb, 200)
        self.assertEqual(b_rb["active_snapshot"]["rows_ingested"], 0)

        c_iso, b_iso = self.router.dispatch("GET", "/api/molds/isolated")
        self.assertEqual(c_iso, 200)
        self.assertIn("molds", b_iso)

    def test_router_bad_json_and_404(self) -> None:
        c404, _ = self.router.dispatch("GET", "/api/unknown")
        self.assertEqual(c404, 404)
        c400, _ = self.router.dispatch("POST", "/api/cast/submit", b"not-json")
        self.assertEqual(c400, 400)

    def test_ephemeral_server_health_smoke(self) -> None:
        httpd = build_slipcast_server(self.router, bind_host="127.0.0.1", bind_port=0)
        port = httpd.server_address[1]
        worker = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertTrue(obj["healthy"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            worker.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for argv, expected in (
            (["demo"], "demo"),
            (["bench", "--items", "200", "--batches", "5"], "bench"),
            (["fault-replay"], "fault-replay"),
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                rc = run_cli(argv)
            self.assertEqual(rc, 0)
            doc = json.loads(out.getvalue())
            self.assertEqual(doc["mode"], expected)


if __name__ == "__main__":
    unittest.main()
