from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a calibration revision or snapshot transition violates lock expectations."""


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    profile_id: str
    rev_seq: int
    gravity_base: float
    thixotropy_base: float
    pressure_base: float
    channel_spans: tuple[float, float, float]
    span_floor: float = 1e-12
    step_eta: float = 0.06
    decay_beta: float = 0.98
    clip_radius: float = 1.8
    crack_residual_cap: float = 0.32
    thick_wall_bar_min: float = 21.0
    seed_coeffs: tuple[float, float, float] = (0.22, -0.15, 0.31)
    seed_offset: float = 1.85

    def serialize(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "rev_seq": self.rev_seq,
            "gravity_base": self.gravity_base,
            "thixotropy_base": self.thixotropy_base,
            "pressure_base": self.pressure_base,
            "channel_spans": list(self.channel_spans),
            "span_floor": self.span_floor,
            "step_eta": self.step_eta,
            "decay_beta": self.decay_beta,
            "clip_radius": self.clip_radius,
            "crack_residual_cap": self.crack_residual_cap,
            "thick_wall_bar_min": self.thick_wall_bar_min,
            "seed_coeffs": list(self.seed_coeffs),
            "seed_offset": self.seed_offset,
        }

    @classmethod
    def deserialize(cls, obj: dict[str, Any]) -> CalibrationProfile:
        sp = [float(x) for x in obj["channel_spans"]]
        sc = [float(x) for x in obj.get("seed_coeffs", (0.22, -0.15, 0.31))]
        if len(sp) != 3 or len(sc) != 3:
            raise ValueError("channel_spans and seed_coeffs require exactly 3 numeric entries")
        return cls(
            profile_id=str(obj["profile_id"]),
            rev_seq=int(obj["rev_seq"]),
            gravity_base=float(obj["gravity_base"]),
            thixotropy_base=float(obj["thixotropy_base"]),
            pressure_base=float(obj["pressure_base"]),
            channel_spans=(sp[0], sp[1], sp[2]),
            span_floor=float(obj.get("span_floor", 1e-12)),
            step_eta=float(obj.get("step_eta", 0.06)),
            decay_beta=float(obj.get("decay_beta", 0.98)),
            clip_radius=float(obj.get("clip_radius", 1.8)),
            crack_residual_cap=float(obj.get("crack_residual_cap", 0.32)),
            thick_wall_bar_min=float(obj.get("thick_wall_bar_min", 21.0)),
            seed_coeffs=(sc[0], sc[1], sc[2]),
            seed_offset=float(obj.get("seed_offset", 1.85)),
        )


@dataclass(frozen=True, slots=True)
class CastSnapshot:
    snapshot_id: str
    ordinal: int
    profile_id: str
    submit_id: str
    batch_lots: tuple[str, ...]
    coeffs: tuple[float, float, float]
    offset: float
    decay_step: int
    rows_ingested: int
    state: str
    prior_snapshot_id: str | None
    recorded_at: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "ordinal": self.ordinal,
            "profile_id": self.profile_id,
            "submit_id": self.submit_id,
            "batch_lots": list(self.batch_lots),
            "coeffs": list(self.coeffs),
            "offset": self.offset,
            "decay_step": self.decay_step,
            "rows_ingested": self.rows_ingested,
            "state": self.state,
            "prior_snapshot_id": self.prior_snapshot_id,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True, slots=True)
class SubmitReceipt:
    submit_id: str
    content_hash: str
    snapshot_id: str
    cached_body: dict[str, Any]


@dataclass(frozen=True, slots=True)
class IsolatedMoldRow:
    iso_id: int
    batch_lot: str
    mold_slot: str
    profile_id: str
    fault_tag: str
    severity: float
    disposition: str
    created_at: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "iso_id": self.iso_id,
            "batch_lot": self.batch_lot,
            "mold_slot": self.mold_slot,
            "profile_id": self.profile_id,
            "fault_tag": self.fault_tag,
            "severity": self.severity,
            "disposition": self.disposition,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class RollbackSummary:
    batch_lot: str
    voided_snapshots: tuple[str, ...]
    active_snapshot: CastSnapshot
    reason: str


@dataclass(frozen=True, slots=True)
class JournalEntry:
    entry_id: int
    kind: str
    subject: str
    profile_id: str
    meta: dict[str, Any]
    ts: int


@dataclass(frozen=True, slots=True)
class LedgerUpsertResult:
    """Outcome of registering one reading under its natural key (bench_id, reading_key)."""

    bench_id: str
    reading_key: str
    version: int
    disposition: str  # ACCEPTED | DUPLICATE | SUPERSEDED
    prior_version: int | None
    prior_submit_id: str | None
    reading_blob: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ChannelStat:
    profile_id: str
    bench_id: str
    mold_slot: str
    channel: str
    count: int
    mean: float
    m2: float
    cv: float

    def as_payload(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "bench_id": self.bench_id,
            "mold_slot": self.mold_slot,
            "channel": self.channel,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "cv": self.cv,
        }


@dataclass(frozen=True, slots=True)
class PendingGap:
    gap_id: int
    profile_id: str
    bench_id: str
    reading_key: str
    mold_slot: str
    missing_channels: tuple[str, ...]
    reason_code: str
    reading_blob: dict[str, Any]
    created_at: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "profile_id": self.profile_id,
            "bench_id": self.bench_id,
            "reading_key": self.reading_key,
            "mold_slot": self.mold_slot,
            "missing_channels": list(self.missing_channels),
            "reason_code": self.reason_code,
            "reading": self.reading_blob,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class TailRebuildSummary:
    pivot_submit_id: str
    voided_snapshots: tuple[str, ...]
    rebuilt_snapshots: tuple[str, ...]
    active_snapshot: CastSnapshot
