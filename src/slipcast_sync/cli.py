from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Sequence

from slipcast_sync.http_api import SlipcastApiRouter, build_slipcast_server
from slipcast_sync.pipeline import SlipcastWorkflow


def _cmd_demo(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    submit_id, window, readings = wf.read_fixture_batch(ns.batch_file)
    submitted = wf.submit_batch(submit_id, readings, window, chunk_size=ns.chunk_size)
    reconciled = wf.audit.reconcile(readings, window)
    payload = {
        "mode": "demo",
        "status": wf.status_payload(),
        "submit": submitted,
        "reconcile": reconciled.as_dict(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_bench(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    stats = wf.audit.benchmark(items=ns.items, batches=ns.batches)
    print(json.dumps({"mode": "bench", "benchmark": stats.as_dict()}, ensure_ascii=False, indent=2))
    return 0


def _cmd_fault_replay(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    _, window, readings = wf.read_fixture_batch(ns.batch_file)
    report = wf.audit.replay_fault_scenarios(readings, window)
    print(json.dumps({"mode": "fault-replay", "replay": report.as_dict()}, ensure_ascii=False, indent=2))
    return 0 if report.ok else 2


def _cmd_serve(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    router = SlipcastApiRouter(wf)
    httpd = build_slipcast_server(router, bind_host=ns.host, bind_port=ns.port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


DISPATCH_MAP: dict[str, Callable[[SlipcastWorkflow, argparse.Namespace], int]] = {
    "demo": _cmd_demo,
    "bench": _cmd_bench,
    "fault-replay": _cmd_fault_replay,
    "serve": _cmd_serve,
}


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slipcast_sync",
        description="Ceramic slip-casting micro-batch gradient accumulation CLI",
    )
    parser.add_argument(
        "--wal",
        default=os.environ.get("SLIPCAST_WAL_DB", ":memory:"),
        help="Path to SQLite WAL checkpoint database",
    )
    subs = parser.add_subparsers(dest="subcmd", required=True)

    p_demo = subs.add_parser("demo", help="Run sample slip-casting gradient submission")
    p_demo.add_argument("--batch-file", default=None)
    p_demo.add_argument("--chunk-size", type=int, default=3)

    p_bench = subs.add_parser("bench", help="Benchmark O(N) throughput and peak RAM")
    p_bench.add_argument("--items", type=int, default=1600)
    p_bench.add_argument("--batches", type=int, default=16)

    p_rep = subs.add_parser("fault-replay", help="Verify 5-mode invariance, offset, and rollback")
    p_rep.add_argument("--batch-file", default=None)

    p_srv = subs.add_parser("serve", help="Run ThreadingHTTPServer API")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    ns = make_arg_parser().parse_args(argv)
    wf = SlipcastWorkflow(wal_path=ns.wal)
    try:
        return DISPATCH_MAP[ns.subcmd](wf, ns)
    finally:
        wf.shutdown()


if __name__ == "__main__":
    sys.exit(run_cli())
