from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from slipcast_sync.cast_accum.service import CastAccumController
from slipcast_sync.crack_gate.service import CrackGateArbiter
from slipcast_sync.kiln_checkpoint.contracts import (
    CalibrationProfile,
    CastSnapshot,
    OptimisticLockError,
)
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.mold_combine.service import MoldCombineService
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.slurry_intake.service import SlurryIntakeGateway
from slipcast_sync.viscosity_norm.service import ViscosityNormEngine
from slipcast_sync.wall_audit.service import WallAuditService


def locate_fixtures_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class SlipcastWorkflow:
    """High-pressure slip-casting end-to-end gradient alignment workflow."""

    def __init__(
        self,
        wal_path: str | Path = ":memory:",
        calibration_file: str | Path | None = None,
    ) -> None:
        self.store = KilnCheckpointStore(target=wal_path)
        self.intake = SlurryIntakeGateway(self.store)
        self.norm = ViscosityNormEngine(self.store)
        self.combiner = MoldCombineService()
        self.accum = CastAccumController(self.store, self.combiner)
        self.gate = CrackGateArbiter(self.store)
        self.audit = WallAuditService(
            store=self.store,
            intake=self.intake,
            norm=self.norm,
            combiner=self.combiner,
            accum=self.accum,
            gate=self.gate,
        )
        self._bootstrap_calibration(calibration_file)

    def _bootstrap_calibration(self, calibration_file: str | Path | None) -> None:
        try:
            self.store.active_profile()
            return
        except LookupError:
            pass
        cfg_path = Path(calibration_file) if calibration_file is not None else locate_fixtures_dir() / "slurry_policy.json"
        if cfg_path.is_file():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            profile = CalibrationProfile.deserialize(data)
        else:
            profile = CalibrationProfile(
                profile_id="cal-2026-r1",
                rev_seq=1,
                gravity_base=1.82,
                thixotropy_base=1.45,
                pressure_base=16.0,
                channel_spans=(0.12, 0.35, 4.0),
            )
        self.store.publish_profile(profile)

    def shutdown(self) -> None:
        self.store.shutdown()

    def read_fixture_batch(
        self,
        batch_file: str | Path | None = None,
    ) -> tuple[str, CutoffWindow, tuple[StationReading, ...]]:
        src = Path(batch_file) if batch_file is not None else locate_fixtures_dir() / "casting_batches.json"
        doc = json.loads(src.read_text(encoding="utf-8"))
        win = CutoffWindow(cutoff_start=int(doc["cutoff_start"]), cutoff_end=int(doc["cutoff_end"]))
        rows = self.intake.load_readings(doc["readings"])
        return str(doc["submit_id"]), win, rows

    # ------------------------------------------------------------------
    # Public submission path
    # ------------------------------------------------------------------
    def submit_batch(
        self,
        submit_id: str,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        chunk_size: int = 4,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        # One process-wide critical section: concurrent benches serialize their
        # read-modify-write transitions, but every bench's rows are still counted
        # because the natural-key ledger (bench_id, reading_key) keeps them distinct.
        with self.store.lock:
            cal = (
                self.store.fetch_profile(profile_id)
                if profile_id is not None
                else self.store.active_profile()
            )
            canonical_doc = self._canonical_doc(cal.profile_id, window, readings)
            digest = self.store.hash_canonical(canonical_doc)

            prior = self.store.find_receipt(submit_id)
            if prior is not None:
                # A correction submit is stored against the merged pivot payload, so
                # idempotency also accepts the same incoming corrected identities.
                indexed = self.store.fetch_submission(submit_id)
                incoming_fingerprint = self.store.hash_canonical(canonical_doc)
                if prior.content_hash not in (digest, incoming_fingerprint) and (
                    indexed is None or not self._is_resend_of_correction(indexed, canonical_doc)
                ):
                    raise OptimisticLockError(
                        f"submit_id {submit_id} already recorded with different content"
                    )
                cached = dict(prior.cached_body)
                cached["replayed"] = True
                return cached

            # Dry-run inspection decides the path; all writes happen in one atomic
            # transaction below so a crash cannot leave an orphaned ledger version.
            ledger_preview = self._preview_ledger(cal.profile_id, readings)
            corrected = [item for item in ledger_preview if item["disposition"] == "SUPERSEDED"]
            if corrected:
                return self._correct_and_rebuild(
                    submit_id=submit_id,
                    readings=readings,
                    window=window,
                    chunk_size=chunk_size,
                    cal=cal,
                    canonical_doc=canonical_doc,
                    digest=digest,
                    ledger_preview=ledger_preview,
                    corrected=corrected,
                )
            return self._ingest_new_submission(
                submit_id=submit_id,
                readings=readings,
                window=window,
                chunk_size=chunk_size,
                cal=cal,
                canonical_doc=canonical_doc,
                digest=digest,
                ledger_preview=ledger_preview,
            )

    def rollback_lot(self, batch_lot: str, reason: str) -> dict[str, Any]:
        with self.store.lock:
            summary = self.store.rollback_lot(batch_lot=batch_lot, reason=reason)
            # Keep the replay index consistent with the surviving snapshot chain.
            self.store.delete_submission_index(tuple(self._submit_ids_of(list(summary.voided_snapshots))))
            return {
                "batch_lot": summary.batch_lot,
                "reason": summary.reason,
                "voided_snapshots": list(summary.voided_snapshots),
                "active_snapshot": summary.active_snapshot.as_payload(),
            }

    def status_payload(self) -> dict[str, Any]:
        cal = self.store.active_profile()
        head = self.store.head_snapshot(cal.profile_id)
        return {
            "healthy": True,
            "component": "slipcast_sync",
            "profile_id": cal.profile_id,
            "rev_seq": cal.rev_seq,
            "snapshot_id": head.snapshot_id,
            "snapshot_ordinal": head.ordinal,
            "decay_step": head.decay_step,
        }

    def pending_gaps(self, profile_id: str | None = None, limit: int = 100) -> dict[str, Any]:
        pid = profile_id or self.store.active_profile().profile_id
        rows = self.store.fetch_pending_gaps(pid, limit=limit)
        return {"total": len(rows), "profile_id": pid, "gaps": [r.as_payload() for r in rows]}

    def resolve_gap(
        self,
        bench_id: str,
        reading_key: str,
        retest_reading: dict[str, Any],
        window: CutoffWindow,
        chunk_size: int = 4,
        profile_id: str | None = None,
        submit_id: str | None = None,
    ) -> dict[str, Any]:
        """Feed the retest sample through the normal submit path and close the held gap."""
        with self.store.lock:
            cal = (
                self.store.fetch_profile(profile_id)
                if profile_id is not None
                else self.store.active_profile()
            )
            rd = StationReading.parse(retest_reading)
            effective_submit = submit_id or f"retest-{bench_id}-{reading_key}-{rd.epoch_sec}"
            result = self.submit_batch(
                submit_id=effective_submit,
                readings=(rd,),
                window=window,
                chunk_size=chunk_size,
                profile_id=cal.profile_id,
            )
            self.store.resolve_pending_gap(cal.profile_id, bench_id, reading_key)
            result["gap_resolved"] = True
            return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _is_resend_of_correction(
        self,
        indexed: dict[str, Any],
        incoming_canonical: dict[str, Any],
    ) -> bool:
        """True only when the incoming payload is a genuine correction resend.

        Every incoming row must match the stored corrected payload, and at least one
        incoming identity must have a SUPERSEDED prior version — otherwise this is
        just an unrelated partial reuse of the submit_id.
        """
        stored = {
            (r["bench_id"], r["reading_key"]): r
            for r in indexed["canonical"]["readings"]
        }
        saw_corrected_identity = False
        for row in incoming_canonical["readings"]:
            key = (row["bench_id"], row["reading_key"])
            if stored.get(key) != row:
                return False
            history = self.store._db.execute(
                "SELECT 1 FROM cast_reading_ledger "
                "WHERE profile_id = ? AND bench_id = ? AND reading_key = ? AND status = 'SUPERSEDED' LIMIT 1",
                (indexed["profile_id"], row["bench_id"], row["reading_key"]),
            ).fetchone()
            if history is not None:
                saw_corrected_identity = True
        return saw_corrected_identity

    def _merge_correction(
        self,
        pivot_canonical: dict[str, Any],
        incoming_canonical: dict[str, Any],
        corrected: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Replace corrected natural keys inside the pivot's full reading set."""
        identities = {(item["bench_id"], item["reading_key"]) for item in corrected}
        incoming = {
            (r["bench_id"], r["reading_key"]): r
            for r in incoming_canonical["readings"]
        }
        merged: list[dict[str, Any]] = []
        for row in pivot_canonical["readings"]:
            key = (row["bench_id"], row["reading_key"])
            merged.append(incoming[key] if key in identities else row)
        # Corrections for identities that were not part of the pivot are appended.
        existing = {(r["bench_id"], r["reading_key"]) for r in merged}
        for key, row in incoming.items():
            if key in identities and key not in existing:
                merged.append(row)
        return {
            "profile_id": pivot_canonical["profile_id"],
            "cutoff_start": pivot_canonical["cutoff_start"],
            "cutoff_end": pivot_canonical["cutoff_end"],
            "readings": sorted(
                merged,
                key=lambda item: (item["reading_key"], item["epoch_sec"]),
            ),
        }

    @staticmethod
    def _canonical_doc(
        profile_id: str,
        window: CutoffWindow,
        readings: Sequence[StationReading],
    ) -> dict[str, Any]:        return {
            "profile_id": profile_id,
            "cutoff_start": window.cutoff_start,
            "cutoff_end": window.cutoff_end,
            "readings": sorted(
                (r.dump() for r in readings),
                key=lambda item: (item["reading_key"], item["epoch_sec"]),
            ),
        }

    def _preview_ledger(
        self,
        profile_id: str,
        readings: Sequence[StationReading],
    ) -> list[dict[str, Any]]:
        """Non-mutating prediction of ledger dispositions for the incoming readings."""
        preview: list[dict[str, Any]] = []
        for rd in readings:
            active = self.store.fetch_active_identity(profile_id, rd.bench_id, rd.reading_key)
            row = self.store._db.execute(
                "SELECT version, submit_id FROM cast_reading_ledger "
                "WHERE profile_id = ? AND bench_id = ? AND reading_key = ? AND status = 'ACTIVE'",
                (profile_id, rd.bench_id, rd.reading_key),
            ).fetchone()
            if active is None:
                disposition, prior_version, prior_submit, version = "ACCEPTED", None, None, 1
            elif active == rd.dump():
                disposition = "DUPLICATE"
                prior_version = int(row["version"]) if row is not None else 1
                prior_submit = str(row["submit_id"]) if row is not None else None
                version = prior_version
            else:
                prior_version = int(row["version"])
                prior_submit = str(row["submit_id"])
                version = prior_version + 1
                disposition = "SUPERSEDED"
            preview.append(
                {
                    "bench_id": rd.bench_id,
                    "reading_key": rd.reading_key,
                    "version": version,
                    "disposition": disposition,
                    "prior_version": prior_version,
                    "prior_submit_id": prior_submit,
                }
            )
        return preview

    def _register_ledger(
        self,
        submit_id: str,
        profile_id: str,
        readings: Sequence[StationReading],
    ) -> list[dict[str, Any]]:
        import time as _time

        ts = int(_time.time())
        summary: list[dict[str, Any]] = []
        for rd in readings:
            res = self.store._upsert_reading_tx(
                profile_id=profile_id,
                bench_id=rd.bench_id,
                reading_key=rd.reading_key,
                submit_id=submit_id,
                reading_blob=rd.dump(),
                ts=ts,
            )
            summary.append(
                {
                    "bench_id": res.bench_id,
                    "reading_key": res.reading_key,
                    "version": res.version,
                    "disposition": res.disposition,
                    "prior_version": res.prior_version,
                    "prior_submit_id": res.prior_submit_id,
                }
            )
        return summary

    def _ingest_new_submission(
        self,
        submit_id: str,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        chunk_size: int,
        cal: CalibrationProfile,
        canonical_doc: dict[str, Any],
        digest: str,
        ledger_preview: list[dict[str, Any]],
    ) -> dict[str, Any]:
        head_before = self.store.head_snapshot(cal.profile_id)
        body, plan = self._plan_commit(
            submit_id=submit_id,
            readings=readings,
            window=window,
            chunk_size=chunk_size,
            cal=cal,
            head_before=head_before,
            canonical_doc=canonical_doc,
            digest=digest,
            ledger_preview=ledger_preview,
            rebuilt=False,
        )
        with self.store._db:
            snap = self._publish_plan(plan, cal)
        body["snapshot_id"] = snap.snapshot_id
        body["snapshot_ordinal"] = snap.ordinal
        return body

    def _correct_and_rebuild(
        self,
        submit_id: str,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        chunk_size: int,
        cal: CalibrationProfile,
        canonical_doc: dict[str, Any],
        digest: str,
        ledger_preview: list[dict[str, Any]],
        corrected: list[dict[str, Any]],
    ) -> dict[str, Any]:
        # Every historical submit that contained a corrected identity must be replayed.
        # The ledger keeps SUPERSEDED versions, so this covers the original submit too.
        affected_submits = {
            sid
            for item in corrected
            for sid in self.store.submissions_touching_identity(
                cal.profile_id, item["bench_id"], item["reading_key"]
            )
        }
        indexed = {sid: self.store.fetch_submission(sid) for sid in affected_submits}
        indexed = {sid: doc for sid, doc in indexed.items() if doc is not None}
        if not indexed:
            earliest_seq = 1
            pivot_submit = submit_id
        else:
            earliest_seq = min(doc["seq"] for doc in indexed.values())
            pivot_submit = min(indexed.items(), key=lambda kv: kv[1]["seq"])[0]

        # Build the corrected pivot payload: the pivot submit's full original reading
        # set, with each corrected identity replaced by its incoming version. A
        # correction never shrinks the batch it belongs to — it swaps one reading.
        pivot_doc = self.store.fetch_submission(pivot_submit)
        if pivot_doc is not None and pivot_submit != submit_id:
            merged_doc = self._merge_correction(pivot_doc["canonical"], canonical_doc, corrected)
            pivot_canonical = merged_doc
            pivot_readings = self.intake.load_readings(merged_doc["readings"])
            pivot_window = CutoffWindow(
                cutoff_start=int(merged_doc["cutoff_start"]),
                cutoff_end=int(merged_doc["cutoff_end"]),
            )
            pivot_digest = self.store.hash_canonical(merged_doc)
        else:
            pivot_canonical = canonical_doc
            pivot_readings = readings
            pivot_window = window
            pivot_digest = digest

        # Replay only the successors of the pivot; the corrected pivot itself
        # occupies the pivot's slot in the sequence.
        replay_queue = self.store.replay_submissions(cal.profile_id, from_seq_exclusive=earliest_seq)
        replay_queue.insert(
            0,
            {
                "submit_id": submit_id,
                "profile_id": cal.profile_id,
                "seq": earliest_seq,
                "content_hash": pivot_digest,
                "canonical": pivot_canonical,
                "gap_decisions": [],
            },
        )

        # The replay anchor is the snapshot immediately before the pivot, NOT the
        # current head (which already contains every reading being replayed).
        anchor = self.store.snapshot_before_submit(cal.profile_id, pivot_submit)

        # Pre-compute every replay outcome outside the transaction (pure CPU work),
        # then publish void + rebuilt state atomically so a crash can never expose
        # a half-rebuilt chain.
        replay_inputs: list[dict[str, Any]] = []
        for item in replay_queue:
            if item["submit_id"] == submit_id:
                replay_inputs.append(
                    {
                        "submit_id": submit_id,
                        "readings": pivot_readings,
                        "window": pivot_window,
                        "canonical": pivot_canonical,
                        "digest": pivot_digest,
                        "preview": ledger_preview,
                    }
                )
            else:
                sub_canonical = item["canonical"]
                sub_window = CutoffWindow(
                    cutoff_start=int(sub_canonical["cutoff_start"]),
                    cutoff_end=int(sub_canonical["cutoff_end"]),
                )
                replay_inputs.append(
                    {
                        "submit_id": item["submit_id"],
                        "readings": self.intake.load_readings(sub_canonical["readings"]),
                        "window": sub_window,
                        "canonical": sub_canonical,
                        "digest": item["content_hash"],
                        "preview": [],
                    }
                )

        plans: list[dict[str, Any]] = []
        head = anchor
        for order, spec in enumerate(replay_inputs):
            body, plan = self._plan_commit(
                submit_id=spec["submit_id"],
                readings=spec["readings"],
                window=spec["window"],
                chunk_size=chunk_size,
                cal=cal,
                head_before=head,
                canonical_doc=spec["canonical"],
                digest=spec["digest"],
                ledger_preview=spec["preview"],
                rebuilt=True,
            )
            plan["replay_seq"] = earliest_seq + order
            # Replay reconstructs history; the ledger already holds the canonical
            # ACTIVE versions, so re-registering would suppress rows as duplicates.
            plan["skip_ledger"] = spec["submit_id"] != submit_id
            plans.append(plan)
            head = plan["snapshot_hint"]

        with self.store._db:
            voided_snaps, voided_submits, _ = self.store.void_snapshot_tail(cal.profile_id, pivot_submit)
            self.store.delete_submission_index(tuple(voided_submits))
            self.store.write_journal(
                "CORRECTION_REBUILD",
                submit_id,
                cal.profile_id,
                {
                    "voided_snapshots": voided_snaps,
                    "corrected_identities": [
                        f"{item['bench_id']}/{item['reading_key']}" for item in corrected
                    ],
                },
            )
            rebuilt_ids: list[str] = []
            for plan in plans:
                snap = self._publish_plan(plan, cal)
                rebuilt_ids.append(snap.snapshot_id)

        head_after = self.store.head_snapshot(cal.profile_id)
        last_body = plans[-1]["body"]
        last_body["snapshot_id"] = head_after.snapshot_id
        last_body["snapshot_ordinal"] = head_after.ordinal
        last_body["correction"] = {
            "superseded_identities": [
                {"bench_id": item["bench_id"], "reading_key": item["reading_key"], "version": item["version"]}
                for item in corrected
            ],
            "voided_snapshots": voided_snaps,
            "rebuilt_snapshots": rebuilt_ids,
            "replayed_submissions": [item["submit_id"] for item in replay_queue],
        }
        return last_body

    def _plan_commit(
        self,
        submit_id: str,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        chunk_size: int,
        cal: CalibrationProfile,
        head_before: CastSnapshot,
        canonical_doc: dict[str, Any],
        digest: str,
        ledger_preview: list[dict[str, Any]],
        rebuilt: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Pure computation: produces the response body and a publishable plan. No writes."""
        env_all = self.intake.filter_and_mask(
            readings, window, profile_id=cal.profile_id, persist_gaps=False
        )
        scaled_all = self.norm.scale_envelope(env_all, profile_id=cal.profile_id)
        gate_sum = self.gate.adjudicate(
            scaled_all.frames,
            coeffs=head_before.coeffs,
            offset=head_before.offset,
            profile=cal,
            record_events=False,
        )

        buf = self.accum.open_buffer(cal.profile_id, anchor=head_before)
        for chunk in self.intake.slice_batches(readings, chunk_size):
            env_c = self.intake.filter_and_mask(chunk, window, profile_id=cal.profile_id)
            sc_c = self.norm.scale_envelope(env_c, profile_id=cal.profile_id)
            pkt = self.combiner.pack_chunk(
                sc_c.frames,
                coeffs=buf.anchor_coeffs,
                offset=buf.anchor_offset,
                profile_id=cal.profile_id,
                lot_gains=gate_sum.lot_gains,
            )
            buf = self.accum.push_packet(buf, pkt)

        outcome = self.accum.settle(buf, profile=cal)
        agg = (
            self.combiner.materialize(buf.merged_packet)
            if buf.merged_packet is not None
            else self.combiner.reduce_frames((), buf.anchor_coeffs, buf.anchor_offset, cal.profile_id)
        )
        total_rows = head_before.rows_ingested + outcome.valid_rows
        gap_payload = [d.as_dict() for d in env_all.gap_decisions]
        body: dict[str, Any] = {
            "submit_id": submit_id,
            "profile_id": cal.profile_id,
            "rev_seq": cal.rev_seq,
            "replayed": False,
            "rebuilt": rebuilt,
            "intake_stats": {
                "live": env_all.live_rows,
                "empty_slots": env_all.empty_slot_rows,
                "future_trimmed": env_all.future_trimmed,
                "expired_trimmed": env_all.expired_trimmed,
                "faulty_sensors": env_all.faulty_sensor_rows,
                "imputed": env_all.imputed_rows,
                "held_for_retest": env_all.held_rows,
                "rejected_gaps": env_all.rejected_gap_rows,
            },
            "gap_decisions": gap_payload,
            "ledger": {
                "accepted": sum(1 for x in ledger_preview if x["disposition"] == "ACCEPTED"),
                "duplicates": sum(1 for x in ledger_preview if x["disposition"] == "DUPLICATE"),
                "superseded": sum(1 for x in ledger_preview if x["disposition"] == "SUPERSEDED"),
                "details": ledger_preview,
            },
            "aggregate": agg.as_dict(),
            "step_outcome": outcome.as_dict(),
            "crack_gate": gate_sum.as_dict(),
            "rows_ingested_total": total_rows,
        }
        plan = {
            "submit_id": submit_id,
            "profile_id": cal.profile_id,
            "readings": readings,
            "gap_decisions": env_all.gap_decisions,
            "gap_payload": gap_payload,
            "canonical_doc": canonical_doc,
            "digest": digest,
            "outcome": outcome,
            "total_rows": total_rows,
            "prior_snapshot_id": head_before.snapshot_id,
            "body": body,
            "snapshot_hint": CastSnapshot(
                snapshot_id="(pending)",
                ordinal=head_before.ordinal + 1,
                profile_id=cal.profile_id,
                submit_id=submit_id,
                batch_lots=outcome.batch_lots,
                coeffs=outcome.next_coeffs,
                offset=outcome.next_offset,
                decay_step=outcome.next_decay_step,
                rows_ingested=total_rows,
                state="ACTIVE",
                prior_snapshot_id=head_before.snapshot_id,
                recorded_at=0,
            ),
        }
        return body, plan

    def _publish_plan(self, plan: dict[str, Any], cal: CalibrationProfile) -> CastSnapshot:
        """Publish a pre-computed plan inside the caller's open transaction."""
        readings = plan["readings"]
        outcome = plan["outcome"]
        profile_id = plan["profile_id"]
        if plan.get("skip_ledger"):
            ledger_summary = []
        else:
            ledger_summary = self._register_ledger(plan["submit_id"], profile_id, readings)
        plan["body"]["ledger"] = {
            "accepted": sum(1 for x in ledger_summary if x["disposition"] == "ACCEPTED"),
            "duplicates": sum(1 for x in ledger_summary if x["disposition"] == "DUPLICATE"),
            "superseded": sum(1 for x in ledger_summary if x["disposition"] == "SUPERSEDED"),
            "details": ledger_summary,
        }
        for decision in plan["gap_decisions"]:
            if decision.action != "HOLD_RETEST":
                continue
            self.store.register_pending_gap(
                profile_id=profile_id,
                bench_id=decision.bench_id,
                reading_key=decision.reading_key,
                mold_slot=decision.mold_slot,
                missing_channels=decision.missing_channels,
                reason_code=decision.reason_code,
                reading_blob=next(
                    rd.dump()
                    for rd in readings
                    if rd.bench_id == decision.bench_id and rd.reading_key == decision.reading_key
                ),
            )
        # Channel statistics describe distinct observed samples only: a replayed
        # submit and an identical resend must not inflate the history counts.
        for rd, item in zip(readings, ledger_summary):
            if rd.missing_channels or item["disposition"] != "ACCEPTED":
                continue
            self.intake.gap_arbiter.observe_reading(rd, profile_id)
        self.store.aggregate_channel_rollups(profile_id)
        self.store.index_submission(
            submit_id=plan["submit_id"],
            profile_id=profile_id,
            content_hash=plan["digest"],
            canonical_doc=plan["canonical_doc"],
            gap_decisions=plan["gap_payload"],
            seq=plan.get("replay_seq"),
        )
        snap = self.store.insert_rebuilt_snapshot(
            profile_id=profile_id,
            submit_id=plan["submit_id"],
            batch_lots=outcome.batch_lots,
            coeffs=outcome.next_coeffs,
            offset=outcome.next_offset,
            decay_step=outcome.next_decay_step,
            rows_ingested=plan["total_rows"],
            prior_snapshot_id=plan["prior_snapshot_id"],
        )
        plan["body"]["snapshot_id"] = snap.snapshot_id
        plan["body"]["snapshot_ordinal"] = snap.ordinal
        import time as _time

        self.store._db.execute(
            "INSERT INTO cast_receipt_log (submit_id, content_hash, snapshot_id, body_blob, recorded_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (plan["submit_id"], plan["digest"], snap.snapshot_id, json.dumps(plan["body"]), int(_time.time())),
        )
        return snap

    def _submit_ids_of(self, snapshot_ids: list[str]) -> list[str]:
        if not snapshot_ids:
            return []
        placeholders = ",".join("?" for _ in snapshot_ids)
        rows = self.store._db.execute(
            f"SELECT DISTINCT submit_id FROM cast_ckpt_snapshots WHERE snapshot_id IN ({placeholders})",
            tuple(snapshot_ids),
        ).fetchall()
        return [str(r["submit_id"]) for r in rows]
