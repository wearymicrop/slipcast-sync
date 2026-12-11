from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlsplit

from slipcast_sync.cast_accum.contracts import ProfileDriftError
from slipcast_sync.kiln_checkpoint.contracts import OptimisticLockError
from slipcast_sync.pipeline import SlipcastWorkflow
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading

ENDPOINT_TABLE = (
    ("GET", "/healthz", "on_healthz"),
    ("GET", "/routes", "on_routes"),
    ("GET", "/api/calibration", "on_get_calibration"),
    ("GET", "/api/molds/isolated", "on_get_isolated"),
    ("GET", "/api/cast/gaps", "on_get_gaps"),
    ("GET", "/api/cast/ledger", "on_get_ledger"),
    ("POST", "/api/cast/submit", "on_post_submit"),
    ("POST", "/api/cast/retest", "on_post_retest"),
    ("POST", "/api/cast/audit", "on_post_audit"),
    ("POST", "/api/cast/rollback", "on_post_rollback"),
)


class SlipcastApiRouter:
    """Declarative HTTP router supporting both direct in-process dispatch and ThreadingHTTPServer."""

    def __init__(self, workflow: SlipcastWorkflow) -> None:
        self.workflow = workflow
        self._table = {(verb, uri): attr for verb, uri, attr in ENDPOINT_TABLE}

    def list_endpoints(self) -> list[dict[str, str]]:
        return [{"verb": v, "uri": u} for v, u, _ in ENDPOINT_TABLE]

    def dispatch(
        self,
        method: str,
        path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        uri = urlsplit(path).path.rstrip("/") or "/"
        handler_name = self._table.get((method.upper(), uri))
        if handler_name is None:
            return int(HTTPStatus.NOT_FOUND), {"error": f"unknown endpoint {method.upper()} {uri}", "code": "NO_ROUTE"}

        req_data: dict[str, Any] = {}
        if body_bytes:
            try:
                parsed = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return int(HTTPStatus.BAD_REQUEST), {"error": f"malformed JSON: {exc}", "code": "BAD_JSON"}
            if not isinstance(parsed, dict):
                return int(HTTPStatus.BAD_REQUEST), {"error": "request body must be JSON object", "code": "BAD_SHAPE"}
            req_data = parsed

        fn = getattr(self, handler_name)
        try:
            return fn(req_data)
        except (KeyError, TypeError, ValueError, ProfileDriftError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "code": "INVALID_INPUT"}
        except OptimisticLockError as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "code": "LOCK_CONFLICT"}
        except LookupError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc), "code": "RESOURCE_MISSING"}

    def on_healthz(self, _req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return int(HTTPStatus.OK), self.workflow.status_payload()

    def on_routes(self, _req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return int(HTTPStatus.OK), {"endpoints": self.list_endpoints()}

    def on_get_calibration(self, _req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return int(HTTPStatus.OK), self.workflow.store.active_profile().serialize()

    def on_get_isolated(self, _req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        rows = self.workflow.store.fetch_isolated_molds(limit=50)
        return int(HTTPStatus.OK), {"total": len(rows), "molds": [r.as_payload() for r in rows]}

    def on_get_gaps(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pid = req.get("profile_id")
        return int(HTTPStatus.OK), self.workflow.pending_gaps(
            profile_id=str(pid) if pid is not None else None,
            limit=int(req.get("limit", 100)),
        )

    def on_get_ledger(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pid = req.get("profile_id")
        rows = self.workflow.store.ledger_status(
            profile_id=str(pid) if pid is not None else None
        )
        return int(HTTPStatus.OK), {"total": len(rows), "entries": rows}

    def on_post_submit(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        win = CutoffWindow(cutoff_start=int(req["cutoff_start"]), cutoff_end=int(req["cutoff_end"]))
        readings = self.workflow.intake.load_readings(req["readings"])
        pid = req.get("profile_id")
        res = self.workflow.submit_batch(
            submit_id=str(req["submit_id"]),
            readings=readings,
            window=win,
            chunk_size=int(req.get("chunk_size", 4)),
            profile_id=str(pid) if pid is not None else None,
        )
        return int(HTTPStatus.OK), res

    def on_post_retest(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        win = CutoffWindow(cutoff_start=int(req["cutoff_start"]), cutoff_end=int(req["cutoff_end"]))
        retest = StationReading.parse(req["reading"])
        if retest.bench_id != str(req["bench_id"]) or retest.reading_key != str(req["reading_key"]):
            return int(HTTPStatus.BAD_REQUEST), {
                "error": "retest reading identity must match bench_id/reading_key in path",
                "code": "IDENTITY_MISMATCH",
            }
        pid = req.get("profile_id")
        res = self.workflow.resolve_gap(
            bench_id=str(req["bench_id"]),
            reading_key=str(req["reading_key"]),
            retest_reading=req["reading"],
            window=win,
            chunk_size=int(req.get("chunk_size", 4)),
            profile_id=str(pid) if pid is not None else None,
            submit_id=str(req["submit_id"]) if req.get("submit_id") is not None else None,
        )
        return int(HTTPStatus.OK), res

    def on_post_audit(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        win = CutoffWindow(cutoff_start=int(req["cutoff_start"]), cutoff_end=int(req["cutoff_end"]))
        readings = self.workflow.intake.load_readings(req["readings"])
        pid = req.get("profile_id")
        rec = self.workflow.audit.reconcile(
            readings=readings,
            window=win,
            profile_id=str(pid) if pid is not None else None,
        )
        return int(HTTPStatus.OK), rec.as_dict()

    def on_post_rollback(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        res = self.workflow.rollback_lot(
            batch_lot=str(req["batch_lot"]),
            reason=str(req.get("reason", "manual_rollback")),
        )
        return int(HTTPStatus.OK), res


def build_slipcast_server(
    router: SlipcastApiRouter,
    bind_host: str = "127.0.0.1",
    bind_port: int = 8000,
) -> ThreadingHTTPServer:
    class SlipcastRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def _handle(self, verb: str) -> None:
            size = int(self.headers.get("Content-Length", "0") or "0")
            raw_in = self.rfile.read(size) if size > 0 else b""
            code, obj = router.dispatch(verb, self.path, raw_in)
            encoded = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((bind_host, bind_port), SlipcastRequestHandler)
