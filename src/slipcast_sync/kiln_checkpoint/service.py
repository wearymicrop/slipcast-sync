from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from slipcast_sync.kiln_checkpoint.contracts import (
    CalibrationProfile,
    CastSnapshot,
    ChannelStat,
    IsolatedMoldRow,
    JournalEntry,
    LedgerUpsertResult,
    OptimisticLockError,
    PendingGap,
    RollbackSummary,
    SubmitReceipt,
)

DDL_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS cast_calibration_vers ("
    "profile_id TEXT PRIMARY KEY, rev_seq INTEGER NOT NULL, active_flag INTEGER NOT NULL, "
    "spec_blob TEXT NOT NULL, modified_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_ckpt_snapshots ("
    "ordinal INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_id TEXT UNIQUE NOT NULL, "
    "profile_id TEXT NOT NULL, submit_id TEXT NOT NULL, lots_blob TEXT NOT NULL, "
    "coeffs_blob TEXT NOT NULL, offset_val REAL NOT NULL, decay_step INTEGER NOT NULL, "
    "rows_ingested INTEGER NOT NULL, state TEXT NOT NULL, prior_snapshot_id TEXT, "
    "recorded_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_receipt_log ("
    "submit_id TEXT PRIMARY KEY, content_hash TEXT NOT NULL, snapshot_id TEXT NOT NULL, "
    "body_blob TEXT NOT NULL, recorded_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_isolated_molds ("
    "iso_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_lot TEXT NOT NULL, mold_slot TEXT NOT NULL, "
    "profile_id TEXT NOT NULL, fault_tag TEXT NOT NULL, severity REAL NOT NULL, "
    "disposition TEXT NOT NULL, created_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_event_journal ("
    "entry_id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, subject TEXT NOT NULL, "
    "profile_id TEXT NOT NULL, meta_blob TEXT NOT NULL, ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_reading_ledger ("
    "ledger_id INTEGER PRIMARY KEY AUTOINCREMENT, profile_id TEXT NOT NULL, "
    "bench_id TEXT NOT NULL, reading_key TEXT NOT NULL, version INTEGER NOT NULL, "
    "submit_id TEXT NOT NULL, status TEXT NOT NULL, reading_blob TEXT NOT NULL, "
    "recorded_at INTEGER NOT NULL, "
    "UNIQUE(profile_id, bench_id, reading_key, version))",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_ledger_natural "
    "ON cast_reading_ledger(profile_id, bench_id, reading_key) WHERE status = 'ACTIVE'",
    "CREATE TABLE IF NOT EXISTS cast_submission_index ("
    "submit_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, seq INTEGER NOT NULL, "
    "content_hash TEXT NOT NULL, canonical_blob TEXT NOT NULL, gap_blob TEXT NOT NULL, "
    "recorded_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_channel_stats ("
    "profile_id TEXT NOT NULL, bench_id TEXT NOT NULL, mold_slot TEXT NOT NULL, "
    "channel TEXT NOT NULL, count INTEGER NOT NULL, mean REAL NOT NULL, m2 REAL NOT NULL, "
    "PRIMARY KEY (profile_id, bench_id, mold_slot, channel))",
    "CREATE TABLE IF NOT EXISTS cast_pending_gaps ("
    "gap_id INTEGER PRIMARY KEY AUTOINCREMENT, profile_id TEXT NOT NULL, "
    "bench_id TEXT NOT NULL, reading_key TEXT NOT NULL, mold_slot TEXT NOT NULL, "
    "missing_blob TEXT NOT NULL, reason_code TEXT NOT NULL, reading_blob TEXT NOT NULL, "
    "created_at INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'OPEN', "
    "UNIQUE(profile_id, bench_id, reading_key))",
)

CHANNEL_FIELDS = ("specific_gravity", "thixotropy_idx", "injection_bar", "absorption_rate")


class KilnCheckpointStore:
    """Persistent SQLite WAL store for slip-casting calibration profiles and snapshots."""

    def __init__(self, target: str | Path = ":memory:") -> None:
        self._target = str(target)
        # A single connection guarded by an RLock: ThreadingHTTPServer dispatches on
        # worker threads, and every read-modify-write sequence must run as one critical
        # section so concurrent benches never interleave their snapshot transitions.
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self._target, check_same_thread=False, timeout=30.0)
        self._db.row_factory = sqlite3.Row
        if self._target != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA busy_timeout=30000")
        for stmt in DDL_STATEMENTS:
            self._db.execute(stmt)
        self._db.commit()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def shutdown(self) -> None:
        with self._lock:
            self._db.close()

    @staticmethod
    def hash_canonical(data: Any) -> str:
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def publish_profile(
        self,
        profile: CalibrationProfile,
        expected_rev: int | None = None,
        make_active: bool = True,
    ) -> CalibrationProfile:
        ts = int(time.time())
        with self._lock, self._db:
            cur = self._db.execute(
                "SELECT rev_seq FROM cast_calibration_vers WHERE active_flag = 1"
            ).fetchone()
            live_rev = int(cur["rev_seq"]) if cur is not None else 0
            if expected_rev is not None and live_rev != expected_rev:
                raise OptimisticLockError(
                    f"calibration lock conflict: expected rev_seq={expected_rev}, found {live_rev}"
                )
            dup = self._db.execute(
                "SELECT rev_seq FROM cast_calibration_vers WHERE profile_id = ?",
                (profile.profile_id,),
            ).fetchone()
            if dup is not None and int(dup["rev_seq"]) >= profile.rev_seq:
                raise OptimisticLockError(
                    f"profile {profile.profile_id} rev_seq {profile.rev_seq} <= stored {dup['rev_seq']}"
                )
            if make_active:
                self._db.execute("UPDATE cast_calibration_vers SET active_flag = 0 WHERE active_flag = 1")
            self._db.execute(
                "INSERT OR REPLACE INTO cast_calibration_vers "
                "(profile_id, rev_seq, active_flag, spec_blob, modified_at) VALUES (?, ?, ?, ?, ?)",
                (profile.profile_id, profile.rev_seq, int(make_active), json.dumps(profile.serialize()), ts),
            )
            self._write_journal("PROFILE_PUBLISHED", profile.profile_id, profile.profile_id, {"rev_seq": profile.rev_seq}, ts)
            has_seed = self._db.execute(
                "SELECT 1 FROM cast_ckpt_snapshots WHERE profile_id = ? AND state = 'ACTIVE' LIMIT 1",
                (profile.profile_id,),
            ).fetchone()
            if has_seed is None:
                seed_id = f"snap-init-{profile.profile_id}-r{profile.rev_seq}"
                self._db.execute(
                    "INSERT INTO cast_ckpt_snapshots "
                    "(snapshot_id, profile_id, submit_id, lots_blob, coeffs_blob, offset_val, "
                    "decay_step, rows_ingested, state, prior_snapshot_id, recorded_at) "
                    "VALUES (?, ?, ?, '[]', ?, ?, 0, 0, 'ACTIVE', NULL, ?)",
                    (seed_id, profile.profile_id, f"init:{profile.profile_id}", json.dumps(list(profile.seed_coeffs)), profile.seed_offset, ts),
                )
        return profile

    def active_profile(self) -> CalibrationProfile:
        row = self._db.execute(
            "SELECT spec_blob FROM cast_calibration_vers WHERE active_flag = 1"
        ).fetchone()
        if row is None:
            raise LookupError("no active slip-casting calibration profile")
        return CalibrationProfile.deserialize(json.loads(row["spec_blob"]))

    def fetch_profile(self, profile_id: str) -> CalibrationProfile:
        row = self._db.execute(
            "SELECT spec_blob FROM cast_calibration_vers WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"calibration profile not found: {profile_id}")
        return CalibrationProfile.deserialize(json.loads(row["spec_blob"]))

    def head_snapshot(self, profile_id: str | None = None) -> CastSnapshot:
        pid = profile_id or self.active_profile().profile_id
        row = self._db.execute(
            "SELECT * FROM cast_ckpt_snapshots WHERE profile_id = ? AND state = 'ACTIVE' ORDER BY ordinal DESC LIMIT 1",
            (pid,),
        ).fetchone()
        if row is None:
            raise LookupError(f"no active snapshot for profile {pid}")
        return self._decode_snapshot(row)

    def find_receipt(self, submit_id: str) -> SubmitReceipt | None:
        row = self._db.execute(
            "SELECT submit_id, content_hash, snapshot_id, body_blob FROM cast_receipt_log WHERE submit_id = ?",
            (submit_id,),
        ).fetchone()
        if row is None:
            return None
        return SubmitReceipt(
            submit_id=str(row["submit_id"]),
            content_hash=str(row["content_hash"]),
            snapshot_id=str(row["snapshot_id"]),
            cached_body=json.loads(row["body_blob"]),
        )

    def commit_snapshot(
        self,
        submit_id: str,
        profile_id: str,
        expected_prior_id: str | None,
        batch_lots: tuple[str, ...],
        coeffs: tuple[float, float, float],
        offset: float,
        decay_step: int,
        rows_ingested: int,
        content_hash: str,
        response_body: dict[str, Any],
    ) -> CastSnapshot:
        ts = int(time.time())
        with self._lock, self._db:
            prior_rec = self._db.execute(
                "SELECT content_hash, snapshot_id FROM cast_receipt_log WHERE submit_id = ?",
                (submit_id,),
            ).fetchone()
            if prior_rec is not None:
                if str(prior_rec["content_hash"]) != content_hash:
                    raise OptimisticLockError(f"submit_id {submit_id} reused with divergent payload")
                snap = self._db.execute(
                    "SELECT * FROM cast_ckpt_snapshots WHERE snapshot_id = ?",
                    (str(prior_rec["snapshot_id"]),),
                ).fetchone()
                if snap is not None:
                    return self._decode_snapshot(snap)

            head = self._db.execute(
                "SELECT snapshot_id FROM cast_ckpt_snapshots WHERE profile_id = ? AND state = 'ACTIVE' ORDER BY ordinal DESC LIMIT 1",
                (profile_id,),
            ).fetchone()
            head_id = str(head["snapshot_id"]) if head is not None else None
            if expected_prior_id is not None and head_id != expected_prior_id:
                raise OptimisticLockError(
                    f"snapshot head moved: expected {expected_prior_id}, actual {head_id}"
                )

            snap_id = f"snap-{profile_id}-{submit_id}-{content_hash[:8]}"
            sorted_lots = sorted(set(batch_lots))
            self._db.execute(
                "INSERT INTO cast_ckpt_snapshots "
                "(snapshot_id, profile_id, submit_id, lots_blob, coeffs_blob, offset_val, "
                "decay_step, rows_ingested, state, prior_snapshot_id, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                (snap_id, profile_id, submit_id, json.dumps(sorted_lots), json.dumps(list(coeffs)), float(offset), int(decay_step), int(rows_ingested), head_id, ts),
            )
            cached = dict(response_body)
            cached["snapshot_id"] = snap_id
            self._db.execute(
                "INSERT INTO cast_receipt_log (submit_id, content_hash, snapshot_id, body_blob, recorded_at) VALUES (?, ?, ?, ?, ?)",
                (submit_id, content_hash, snap_id, json.dumps(cached), ts),
            )
            self._write_journal("SNAPSHOT_COMMITTED", snap_id, profile_id, {"submit_id": submit_id, "lots": sorted_lots}, ts)
            row = self._db.execute("SELECT * FROM cast_ckpt_snapshots WHERE snapshot_id = ?", (snap_id,)).fetchone()
        return self._decode_snapshot(row)

    def rollback_lot(self, batch_lot: str, reason: str, profile_id: str | None = None) -> RollbackSummary:
        pid = profile_id or self.active_profile().profile_id
        ts = int(time.time())
        with self._lock, self._db:
            snaps = self._db.execute(
                "SELECT * FROM cast_ckpt_snapshots WHERE profile_id = ? AND state = 'ACTIVE' ORDER BY ordinal ASC",
                (pid,),
            ).fetchall()
            pivot_ord: int | None = None
            for row in snaps:
                if batch_lot in json.loads(row["lots_blob"]):
                    pivot_ord = int(row["ordinal"])
                    break
            if pivot_ord is None:
                raise LookupError(f"batch_lot {batch_lot} not found in active snapshots")
            voided_ids = [str(r["snapshot_id"]) for r in snaps if int(r["ordinal"]) >= pivot_ord]
            voided_submits = [str(r["submit_id"]) for r in snaps if int(r["ordinal"]) >= pivot_ord]
            self._db.execute(
                "UPDATE cast_ckpt_snapshots SET state = 'ROLLED_BACK' WHERE profile_id = ? AND ordinal >= ? AND state = 'ACTIVE'",
                (pid, pivot_ord),
            )
            for sid in voided_submits:
                self._db.execute("DELETE FROM cast_receipt_log WHERE submit_id = ?", (sid,))
            restored = self._db.execute(
                "SELECT * FROM cast_ckpt_snapshots WHERE profile_id = ? AND state = 'ACTIVE' ORDER BY ordinal DESC LIMIT 1",
                (pid,),
            ).fetchone()
            if restored is None:
                raise OptimisticLockError(f"no remaining active baseline snapshot for {pid}")
            self._write_journal("LOT_ROLLED_BACK", batch_lot, pid, {"voided": voided_ids, "reason": reason}, ts)
        return RollbackSummary(
            batch_lot=batch_lot,
            voided_snapshots=tuple(voided_ids),
            active_snapshot=self._decode_snapshot(restored),
            reason=reason,
        )

    def log_isolated_mold(
        self,
        batch_lot: str,
        mold_slot: str,
        profile_id: str,
        fault_tag: str,
        severity: float,
        disposition: str,
    ) -> IsolatedMoldRow:
        ts = int(time.time())
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO cast_isolated_molds (batch_lot, mold_slot, profile_id, fault_tag, severity, disposition, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch_lot, mold_slot, profile_id, fault_tag, float(severity), disposition, ts),
            )
            iso_id = int(cur.lastrowid)
            self._write_journal("MOLD_ISOLATED", mold_slot, profile_id, {"lot": batch_lot, "fault": fault_tag}, ts)
        return IsolatedMoldRow(iso_id, batch_lot, mold_slot, profile_id, fault_tag, float(severity), disposition, ts)

    def fetch_isolated_molds(self, limit: int = 50) -> list[IsolatedMoldRow]:
        rows = self._db.execute("SELECT * FROM cast_isolated_molds ORDER BY iso_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            IsolatedMoldRow(int(r["iso_id"]), str(r["batch_lot"]), str(r["mold_slot"]), str(r["profile_id"]), str(r["fault_tag"]), float(r["severity"]), str(r["disposition"]), int(r["created_at"]))
            for r in rows
        ]

    def fetch_journal(self, limit: int = 50) -> list[JournalEntry]:
        rows = self._db.execute("SELECT * FROM cast_event_journal ORDER BY entry_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            JournalEntry(int(r["entry_id"]), str(r["kind"]), str(r["subject"]), str(r["profile_id"]), json.loads(r["meta_blob"]), int(r["ts"]))
            for r in rows
        ]

    def write_journal(self, kind: str, subject: str, profile_id: str, meta: dict[str, Any]) -> None:
        with self._lock, self._db:
            self._write_journal(kind, subject, profile_id, meta, int(time.time()))

    def _write_journal(self, kind: str, subject: str, profile_id: str, meta: dict[str, Any], ts: int) -> None:
        self._db.execute(
            "INSERT INTO cast_event_journal (kind, subject, profile_id, meta_blob, ts) VALUES (?, ?, ?, ?, ?)",
            (kind, subject, profile_id, json.dumps(meta), ts),
        )

    # ------------------------------------------------------------------
    # Reading ledger: natural-key (profile, bench, reading_key) versioning
    # ------------------------------------------------------------------
    def upsert_reading(
        self,
        profile_id: str,
        bench_id: str,
        reading_key: str,
        submit_id: str,
        reading_blob: dict[str, Any],
    ) -> LedgerUpsertResult:
        """Register a reading under its natural key.

        - byte-identical retransmission of the ACTIVE version -> DUPLICATE (no state change)
        - same natural key with corrected payload -> prior version SUPERSEDED, new version ACCEPTED
        - different bench (or unseen key) -> independent ACCEPTED row, both counts survive
        """
        ts = int(time.time())
        with self._lock, self._db:
            return self._upsert_reading_tx(
                profile_id, bench_id, reading_key, submit_id, reading_blob, ts
            )

    def _upsert_reading_tx(
        self,
        profile_id: str,
        bench_id: str,
        reading_key: str,
        submit_id: str,
        reading_blob: dict[str, Any],
        ts: int,
    ) -> LedgerUpsertResult:
        """Must be invoked inside an open transaction (no nested commit)."""
        row = self._db.execute(
            "SELECT ledger_id, version, submit_id, reading_blob FROM cast_reading_ledger "
            "WHERE profile_id = ? AND bench_id = ? AND reading_key = ? AND status = 'ACTIVE'",
            (profile_id, bench_id, reading_key),
        ).fetchone()
        if row is not None:
            prior_blob = json.loads(row["reading_blob"])
            prior_version = int(row["version"])
            prior_submit = str(row["submit_id"])
            if prior_blob == reading_blob:
                return LedgerUpsertResult(
                    bench_id=bench_id,
                    reading_key=reading_key,
                    version=prior_version,
                    disposition="DUPLICATE",
                    prior_version=prior_version,
                    prior_submit_id=prior_submit,
                    reading_blob=reading_blob,
                )
            self._db.execute(
                "UPDATE cast_reading_ledger SET status = 'SUPERSEDED' WHERE ledger_id = ?",
                (int(row["ledger_id"]),),
            )
            next_version = prior_version + 1
            disposition = "SUPERSEDED"
        else:
            prior_version = None
            prior_submit = None
            next_version = 1
            disposition = "ACCEPTED"
        self._db.execute(
            "INSERT INTO cast_reading_ledger "
            "(profile_id, bench_id, reading_key, version, submit_id, status, reading_blob, recorded_at) "
            "VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
            (profile_id, bench_id, reading_key, next_version, submit_id, json.dumps(reading_blob, sort_keys=True), ts),
        )
        self._write_journal(
            "READING_LEDGER_UPSERT",
            f"{bench_id}/{reading_key}",
            profile_id,
            {"version": next_version, "disposition": disposition, "submit_id": submit_id},
            ts,
        )
        return LedgerUpsertResult(
            bench_id=bench_id,
            reading_key=reading_key,
            version=next_version,
            disposition=disposition,
            prior_version=prior_version,
            prior_submit_id=prior_submit,
            reading_blob=reading_blob,
        )

    def fetch_active_identity(self, profile_id: str, bench_id: str, reading_key: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT reading_blob FROM cast_reading_ledger "
            "WHERE profile_id = ? AND bench_id = ? AND reading_key = ? AND status = 'ACTIVE'",
            (profile_id, bench_id, reading_key),
        ).fetchone()
        return None if row is None else json.loads(row["reading_blob"])

    def ledger_status(self, profile_id: str | None = None) -> list[dict[str, Any]]:
        if profile_id is None:
            rows = self._db.execute(
                "SELECT profile_id, bench_id, reading_key, version, submit_id, status, recorded_at "
                "FROM cast_reading_ledger ORDER BY ledger_id ASC"
            ).fetchall()
        else:
            rows = self._db.execute(
                "SELECT profile_id, bench_id, reading_key, version, submit_id, status, recorded_at "
                "FROM cast_reading_ledger WHERE profile_id = ? ORDER BY ledger_id ASC",
                (profile_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def submissions_touching_identity(
        self,
        profile_id: str,
        bench_id: str,
        reading_key: str,
    ) -> list[str]:
        rows = self._db.execute(
            "SELECT DISTINCT submit_id FROM cast_reading_ledger "
            "WHERE profile_id = ? AND bench_id = ? AND reading_key = ? ORDER BY ledger_id ASC",
            (profile_id, bench_id, reading_key),
        ).fetchall()
        return [str(r["submit_id"]) for r in rows]

    # ------------------------------------------------------------------
    # Submission index: canonical payload per submit_id for deterministic replay
    # ------------------------------------------------------------------
    def index_submission(
        self,
        submit_id: str,
        profile_id: str,
        content_hash: str,
        canonical_doc: dict[str, Any],
        gap_decisions: list[dict[str, Any]],
        seq: int | None = None,
    ) -> int:
        ts = int(time.time())
        if seq is None:
            seq_row = self._db.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM cast_submission_index WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            seq = int(seq_row["max_seq"]) + 1
        self._db.execute(
            "INSERT OR REPLACE INTO cast_submission_index "
            "(submit_id, profile_id, seq, content_hash, canonical_blob, gap_blob, recorded_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                submit_id,
                profile_id,
                int(seq),
                content_hash,
                json.dumps(canonical_doc, sort_keys=True),
                json.dumps(gap_decisions, sort_keys=True),
                ts,
            ),
        )
        return int(seq)

    def fetch_submission(self, submit_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT submit_id, profile_id, seq, content_hash, canonical_blob, gap_blob "
            "FROM cast_submission_index WHERE submit_id = ?",
            (submit_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "submit_id": str(row["submit_id"]),
            "profile_id": str(row["profile_id"]),
            "seq": int(row["seq"]),
            "content_hash": str(row["content_hash"]),
            "canonical": json.loads(row["canonical_blob"]),
            "gap_decisions": json.loads(row["gap_blob"]),
        }

    def replay_submissions(
        self,
        profile_id: str,
        from_seq_exclusive: int = 0,
    ) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT submit_id, profile_id, seq, content_hash, canonical_blob, gap_blob "
            "FROM cast_submission_index WHERE profile_id = ? AND seq > ? ORDER BY seq ASC",
            (profile_id, int(from_seq_exclusive)),
        ).fetchall()
        return [
            {
                "submit_id": str(r["submit_id"]),
                "profile_id": str(r["profile_id"]),
                "seq": int(r["seq"]),
                "content_hash": str(r["content_hash"]),
                "canonical": json.loads(r["canonical_blob"]),
                "gap_decisions": json.loads(r["gap_blob"]),
            }
            for r in rows
        ]

    def delete_submission_index(self, submit_ids: tuple[str, ...]) -> None:
        if not submit_ids:
            return
        self._db.executemany(
            "DELETE FROM cast_submission_index WHERE submit_id = ?",
            [(sid,) for sid in submit_ids],
        )

    # ------------------------------------------------------------------
    # Per-channel Welford statistics: evidence base for gap adjudication
    # ------------------------------------------------------------------
    def channel_stats(
        self,
        profile_id: str,
        bench_id: str,
        mold_slot: str,
        channel: str,
    ) -> ChannelStat | None:
        row = self._db.execute(
            "SELECT * FROM cast_channel_stats WHERE profile_id = ? AND bench_id = ? AND mold_slot = ? AND channel = ?",
            (profile_id, bench_id, mold_slot, channel),
        ).fetchone()
        if row is None:
            return None
        count = int(row["count"])
        mean = float(row["mean"])
        cv = 0.0 if count <= 1 else float(row["m2"]) / count
        return ChannelStat(profile_id, bench_id, mold_slot, channel, count, mean, float(row["m2"]), cv)

    def channel_stats_scope(
        self,
        profile_id: str,
        bench_id: str,
        mold_slot: str,
        channel: str,
    ) -> list[ChannelStat]:
        """Wildcard-aware lookup: exact cell, bench aggregate ('*'), or profile aggregate ('*','*')."""
        rows = self._db.execute(
            "SELECT * FROM cast_channel_stats WHERE profile_id = ? AND bench_id = ? AND mold_slot = ? AND channel = ?",
            (profile_id, bench_id, mold_slot, channel),
        ).fetchall()
        return [
            ChannelStat(
                profile_id=str(r["profile_id"]),
                bench_id=str(r["bench_id"]),
                mold_slot=str(r["mold_slot"]),
                channel=str(r["channel"]),
                count=int(r["count"]),
                mean=float(r["mean"]),
                m2=float(r["m2"]),
                cv=0.0 if int(r["count"]) <= 1 else float(r["m2"]) / int(r["count"]),
            )
            for r in rows
        ]

    def aggregate_channel_rollups(self, profile_id: str) -> int:
        """Materialize bench-level ('*') and profile-level ('*','*') roll-up stats.

        Welford combination across cells keeps the same online moments used by exact cells.
        Returns the number of roll-up rows touched.
        """
        touched = 0
        source_rows = self._db.execute(
            "SELECT bench_id, mold_slot, channel, count, mean, m2 FROM cast_channel_stats "
            "WHERE profile_id = ? AND bench_id <> '*' ORDER BY bench_id, mold_slot, channel",
            (profile_id,),
        ).fetchall()
        bench_acc: dict[tuple[str, str], tuple[int, float, float]] = {}
        prof_acc: dict[str, tuple[int, float, float]] = {}
        for r in source_rows:
            bench_key = (str(r["bench_id"]), str(r["channel"]))
            bench_acc[bench_key] = self._combine_welford(
                bench_acc.get(bench_key),
                (int(r["count"]), float(r["mean"]), float(r["m2"])),
            )
            prof_acc[str(r["channel"])] = self._combine_welford(
                prof_acc.get(str(r["channel"])),
                (int(r["count"]), float(r["mean"]), float(r["m2"])),
            )
        for (bench, channel), (count, mean, m2) in bench_acc.items():
            self._db.execute(
                "INSERT OR REPLACE INTO cast_channel_stats "
                "(profile_id, bench_id, mold_slot, channel, count, mean, m2) VALUES (?, ?, '*', ?, ?, ?, ?)",
                (profile_id, bench, channel, count, mean, m2),
            )
            touched += 1
        for channel, (count, mean, m2) in prof_acc.items():
            self._db.execute(
                "INSERT OR REPLACE INTO cast_channel_stats "
                "(profile_id, bench_id, mold_slot, channel, count, mean, m2) VALUES (?, '*', '*', ?, ?, ?, ?)",
                (profile_id, channel, count, mean, m2),
            )
            touched += 1
        return touched

    @staticmethod
    def _combine_welford(
        left: tuple[int, float, float] | None,
        right: tuple[int, float, float],
    ) -> tuple[int, float, float]:
        if left is None:
            return right
        n_a, mean_a, m2_a = left
        n_b, mean_b, m2_b = right
        n = n_a + n_b
        delta = math.fsum([mean_b, -mean_a])
        mean = math.fsum([mean_a, delta * n_b / n])
        m2 = math.fsum([m2_a, m2_b, delta * delta * n_a * n_b / n])
        return n, mean, m2

    def observe_channel(
        self,
        profile_id: str,
        bench_id: str,
        mold_slot: str,
        channel: str,
        value: float,
    ) -> ChannelStat:
        if not math.isfinite(value):
            raise ValueError("channel statistics only accept finite observations")
        current = self.channel_stats(profile_id, bench_id, mold_slot, channel)
        if current is None:
            count, mean, m2 = 1, float(value), 0.0
        else:
            count = current.count + 1
            delta = math.fsum([float(value), -current.mean])
            mean = math.fsum([current.mean, delta / count])
            delta2 = math.fsum([float(value), -mean])
            m2 = math.fsum([current.m2, delta * delta2])
        self._db.execute(
            "INSERT OR REPLACE INTO cast_channel_stats "
            "(profile_id, bench_id, mold_slot, channel, count, mean, m2) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (profile_id, bench_id, mold_slot, channel, count, mean, m2),
        )
        cv = 0.0 if count <= 1 else m2 / count
        return ChannelStat(profile_id, bench_id, mold_slot, channel, count, mean, m2, cv)

    # ------------------------------------------------------------------
    # Pending gaps: rows held out of training awaiting a retest
    # ------------------------------------------------------------------
    def register_pending_gap(
        self,
        profile_id: str,
        bench_id: str,
        reading_key: str,
        mold_slot: str,
        missing_channels: tuple[str, ...],
        reason_code: str,
        reading_blob: dict[str, Any],
    ) -> PendingGap:
        ts = int(time.time())
        cur = self._db.execute(
            "INSERT INTO cast_pending_gaps "
            "(profile_id, bench_id, reading_key, mold_slot, missing_blob, reason_code, reading_blob, created_at, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN') "
            "ON CONFLICT(profile_id, bench_id, reading_key) DO UPDATE SET "
            "missing_blob=excluded.missing_blob, reason_code=excluded.reason_code, "
            "reading_blob=excluded.reading_blob, created_at=excluded.created_at, status='OPEN'",
            (
                profile_id,
                bench_id,
                reading_key,
                mold_slot,
                json.dumps(list(missing_channels)),
                reason_code,
                json.dumps(reading_blob, sort_keys=True),
                ts,
            ),
        )
        gap_id = cur.lastrowid or 0
        self._write_journal(
            "GAP_HELD",
            f"{bench_id}/{reading_key}",
            profile_id,
            {"channels": list(missing_channels), "reason": reason_code},
            ts,
        )
        return PendingGap(gap_id, profile_id, bench_id, reading_key, mold_slot, missing_channels, reason_code, reading_blob, ts)

    def fetch_pending_gaps(self, profile_id: str | None = None, limit: int = 100) -> list[PendingGap]:
        if profile_id is None:
            rows = self._db.execute(
                "SELECT * FROM cast_pending_gaps WHERE status = 'OPEN' ORDER BY gap_id ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM cast_pending_gaps WHERE profile_id = ? AND status = 'OPEN' ORDER BY gap_id ASC LIMIT ?",
                (profile_id, int(limit)),
            ).fetchall()
        return [
            PendingGap(
                gap_id=int(r["gap_id"]),
                profile_id=str(r["profile_id"]),
                bench_id=str(r["bench_id"]),
                reading_key=str(r["reading_key"]),
                mold_slot=str(r["mold_slot"]),
                missing_channels=tuple(json.loads(r["missing_blob"])),
                reason_code=str(r["reason_code"]),
                reading_blob=json.loads(r["reading_blob"]),
                created_at=int(r["created_at"]),
            )
            for r in rows
        ]

    def resolve_pending_gap(self, profile_id: str, bench_id: str, reading_key: str) -> bool:
        cur = self._db.execute(
            "UPDATE cast_pending_gaps SET status = 'RESOLVED' "
            "WHERE profile_id = ? AND bench_id = ? AND reading_key = ? AND status = 'OPEN'",
            (profile_id, bench_id, reading_key),
        )
        if cur.rowcount > 0:
            self._write_journal(
                "GAP_RESOLVED",
                f"{bench_id}/{reading_key}",
                profile_id,
                {"resolved": True},
                int(time.time()),
            )
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Deterministic tail rebuild after correction / rollback
    # ------------------------------------------------------------------
    def snapshot_before_submit(self, profile_id: str, pivot_submit_id: str) -> CastSnapshot:
        """Return the active-chain snapshot immediately preceding the pivot submit."""
        pivot = self._db.execute(
            "SELECT ordinal FROM cast_ckpt_snapshots WHERE profile_id = ? AND submit_id = ? "
            "ORDER BY ordinal ASC LIMIT 1",
            (profile_id, pivot_submit_id),
        ).fetchone()
        if pivot is None:
            raise LookupError(f"submit {pivot_submit_id} has no snapshot under {profile_id}")
        row = self._db.execute(
            "SELECT * FROM cast_ckpt_snapshots WHERE profile_id = ? AND ordinal < ? "
            "ORDER BY ordinal DESC LIMIT 1",
            (profile_id, int(pivot["ordinal"])),
        ).fetchone()
        if row is None:
            raise OptimisticLockError(f"no baseline snapshot before {pivot_submit_id}")
        return self._decode_snapshot(row)

    def void_snapshot_tail(self, profile_id: str, pivot_submit_id: str) -> tuple[list[str], list[str], int]:
        """Mark ACTIVE snapshots at/after the pivot's ordinal as SUPERSEDED.

        Returns (voided snapshot ids, voided submit ids, remaining max seq).
        """
        pivot = self._db.execute(
            "SELECT ordinal FROM cast_ckpt_snapshots WHERE profile_id = ? AND submit_id = ? AND state = 'ACTIVE' "
            "ORDER BY ordinal ASC LIMIT 1",
            (profile_id, pivot_submit_id),
        ).fetchone()
        if pivot is None:
            raise LookupError(f"no active snapshot from submit {pivot_submit_id} under {profile_id}")
        pivot_ord = int(pivot["ordinal"])
        tail = self._db.execute(
            "SELECT snapshot_id, submit_id FROM cast_ckpt_snapshots "
            "WHERE profile_id = ? AND state = 'ACTIVE' AND ordinal >= ? ORDER BY ordinal ASC",
            (profile_id, pivot_ord),
        ).fetchall()
        voided_snaps = [str(r["snapshot_id"]) for r in tail]
        voided_submits = [str(r["submit_id"]) for r in tail]
        self._db.execute(
            "UPDATE cast_ckpt_snapshots SET state = 'SUPERSEDED' "
            "WHERE profile_id = ? AND state = 'ACTIVE' AND ordinal >= ?",
            (profile_id, pivot_ord),
        )
        for sid in voided_submits:
            self._db.execute("DELETE FROM cast_receipt_log WHERE submit_id = ?", (sid,))
        kept = self._db.execute(
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM cast_submission_index WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        return voided_snaps, voided_submits, int(kept["max_seq"])

    def insert_rebuilt_snapshot(
        self,
        profile_id: str,
        submit_id: str,
        batch_lots: tuple[str, ...],
        coeffs: tuple[float, float, float],
        offset: float,
        decay_step: int,
        rows_ingested: int,
        prior_snapshot_id: str | None,
    ) -> CastSnapshot:
        """Insert a replay-derived snapshot; snapshot_id is a pure deterministic function of state."""
        ts = int(time.time())
        snap_id = "snap-rb-" + hashlib.sha256(
            json.dumps(
                {
                    "profile_id": profile_id,
                    "submit_id": submit_id,
                    "prior": prior_snapshot_id,
                    "coeffs": list(coeffs),
                    "offset": offset,
                    "decay_step": decay_step,
                    "rows_ingested": rows_ingested,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:24]
        existing = self._db.execute(
            "SELECT * FROM cast_ckpt_snapshots WHERE snapshot_id = ?",
            (snap_id,),
        ).fetchone()
        if existing is not None:
            return self._decode_snapshot(existing)
        self._db.execute(
            "INSERT INTO cast_ckpt_snapshots "
            "(snapshot_id, profile_id, submit_id, lots_blob, coeffs_blob, offset_val, "
            "decay_step, rows_ingested, state, prior_snapshot_id, recorded_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
            (
                snap_id,
                profile_id,
                submit_id,
                json.dumps(sorted(set(batch_lots))),
                json.dumps(list(coeffs)),
                float(offset),
                int(decay_step),
                int(rows_ingested),
                prior_snapshot_id,
                ts,
            ),
        )
        self._write_journal(
            "SNAPSHOT_REBUILT",
            snap_id,
            profile_id,
            {"submit_id": submit_id, "decay_step": decay_step, "rows_ingested": rows_ingested},
            ts,
        )
        row = self._db.execute("SELECT * FROM cast_ckpt_snapshots WHERE snapshot_id = ?", (snap_id,)).fetchone()
        return self._decode_snapshot(row)

    @staticmethod
    def _decode_snapshot(row: sqlite3.Row) -> CastSnapshot:
        c = json.loads(row["coeffs_blob"])
        lots = json.loads(row["lots_blob"])
        return CastSnapshot(
            snapshot_id=str(row["snapshot_id"]),
            ordinal=int(row["ordinal"]),
            profile_id=str(row["profile_id"]),
            submit_id=str(row["submit_id"]),
            batch_lots=tuple(str(x) for x in lots),
            coeffs=(float(c[0]), float(c[1]), float(c[2])),
            offset=float(row["offset_val"]),
            decay_step=int(row["decay_step"]),
            rows_ingested=int(row["rows_ingested"]),
            state=str(row["state"]),
            prior_snapshot_id=row["prior_snapshot_id"],
            recorded_at=int(row["recorded_at"]),
        )
