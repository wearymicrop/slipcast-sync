from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from slipcast_sync.kiln_checkpoint.contracts import (
    CalibrationProfile,
    CastSnapshot,
    IsolatedMoldRow,
    JournalEntry,
    OptimisticLockError,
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
)


class KilnCheckpointStore:
    """Persistent SQLite WAL store for slip-casting calibration profiles and snapshots."""

    def __init__(self, target: str | Path = ":memory:") -> None:
        self._target = str(target)
        self._db = sqlite3.connect(self._target, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        if self._target != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        for stmt in DDL_STATEMENTS:
            self._db.execute(stmt)
        self._db.commit()

    def shutdown(self) -> None:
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
        with self._db:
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
        with self._db:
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
        with self._db:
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
        with self._db:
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

    def _write_journal(self, kind: str, subject: str, profile_id: str, meta: dict[str, Any], ts: int) -> None:
        self._db.execute(
            "INSERT INTO cast_event_journal (kind, subject, profile_id, meta_blob, ts) VALUES (?, ?, ?, ?, ?)",
            (kind, subject, profile_id, json.dumps(meta), ts),
        )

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
