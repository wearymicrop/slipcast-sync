from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from slipcast_sync.cast_accum.service import CastAccumController
from slipcast_sync.crack_gate.service import CrackGateArbiter
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, OptimisticLockError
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

    def submit_batch(
        self,
        submit_id: str,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        chunk_size: int = 4,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        cal = (
            self.store.fetch_profile(profile_id)
            if profile_id is not None
            else self.store.active_profile()
        )
        canonical_doc = {
            "profile_id": cal.profile_id,
            "cutoff_start": window.cutoff_start,
            "cutoff_end": window.cutoff_end,
            "readings": sorted(
                (r.dump() for r in readings),
                key=lambda item: (item["reading_key"], item["epoch_sec"]),
            ),
        }
        digest = self.store.hash_canonical(canonical_doc)
        prior = self.store.find_receipt(submit_id)
        if prior is not None:
            if prior.content_hash != digest:
                raise OptimisticLockError(f"submit_id {submit_id} already recorded with different content")
            cached = dict(prior.cached_body)
            cached["replayed"] = True
            return cached

        head_before = self.store.head_snapshot(cal.profile_id)
        env_all = self.intake.filter_and_mask(readings, window, profile_id=cal.profile_id)
        scaled_all = self.norm.scale_envelope(env_all, profile_id=cal.profile_id)
        gate_sum = self.gate.adjudicate(
            scaled_all.frames,
            coeffs=head_before.coeffs,
            offset=head_before.offset,
            profile=cal,
            record_events=True,
        )

        buf = self.accum.open_buffer(cal.profile_id)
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
        body: dict[str, Any] = {
            "submit_id": submit_id,
            "profile_id": cal.profile_id,
            "rev_seq": cal.rev_seq,
            "replayed": False,
            "intake_stats": {
                "live": env_all.live_rows,
                "empty_slots": env_all.empty_slot_rows,
                "future_trimmed": env_all.future_trimmed,
                "expired_trimmed": env_all.expired_trimmed,
                "faulty_sensors": env_all.faulty_sensor_rows,
            },
            "aggregate": agg.as_dict(),
            "step_outcome": outcome.as_dict(),
            "crack_gate": gate_sum.as_dict(),
            "rows_ingested_total": total_rows,
        }
        snap = self.store.commit_snapshot(
            submit_id=submit_id,
            profile_id=cal.profile_id,
            expected_prior_id=head_before.snapshot_id,
            batch_lots=outcome.batch_lots,
            coeffs=outcome.next_coeffs,
            offset=outcome.next_offset,
            decay_step=outcome.next_decay_step,
            rows_ingested=total_rows,
            content_hash=digest,
            response_body=body,
        )
        body["snapshot_id"] = snap.snapshot_id
        body["snapshot_ordinal"] = snap.ordinal
        return body

    def rollback_lot(self, batch_lot: str, reason: str) -> dict[str, Any]:
        summary = self.store.rollback_lot(batch_lot=batch_lot, reason=reason)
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
