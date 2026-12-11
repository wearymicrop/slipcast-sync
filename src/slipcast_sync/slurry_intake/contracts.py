from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# JSON has no NaN/Inf; upstream marks a missing sensor channel with explicit null.
MISSING_TOKEN = None
FEATURE_CHANNELS = ("specific_gravity", "thixotropy_idx", "injection_bar")
ALL_NUMERIC_CHANNELS = ("specific_gravity", "thixotropy_idx", "injection_bar", "absorption_rate")


@dataclass(frozen=True, slots=True)
class CutoffWindow:
    cutoff_start: int
    cutoff_end: int
    inclusive_end: bool = True

    def validate(self) -> None:
        if self.cutoff_end < self.cutoff_start:
            raise ValueError("cutoff_end must be greater than or equal to cutoff_start")


@dataclass(frozen=True, slots=True)
class StationReading:
    reading_key: str
    bench_id: str
    mold_slot: str
    epoch_sec: int
    specific_gravity: float | None
    thixotropy_idx: float | None
    injection_bar: float | None
    absorption_rate: float | None
    slot_empty: bool = False
    batch_lot: str = "lot-main"
    missing_channels: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> StationReading:
        missing = tuple(
            name
            for name in ALL_NUMERIC_CHANNELS
            if raw.get(name, MISSING_TOKEN) is None
        )

        def _num(name: str) -> float | None:
            value = raw.get(name, MISSING_TOKEN)
            return None if value is None else float(value)

        return cls(
            reading_key=str(raw["reading_key"]),
            bench_id=str(raw["bench_id"]),
            mold_slot=str(raw["mold_slot"]),
            epoch_sec=int(raw["epoch_sec"]),
            specific_gravity=_num("specific_gravity"),
            thixotropy_idx=_num("thixotropy_idx"),
            injection_bar=_num("injection_bar"),
            absorption_rate=_num("absorption_rate"),
            slot_empty=bool(raw.get("slot_empty", False)),
            batch_lot=str(raw.get("batch_lot", "lot-main")),
            missing_channels=missing,
        )

    def dump(self) -> dict[str, Any]:
        return {
            "reading_key": self.reading_key,
            "bench_id": self.bench_id,
            "mold_slot": self.mold_slot,
            "epoch_sec": self.epoch_sec,
            "specific_gravity": self.specific_gravity,
            "thixotropy_idx": self.thixotropy_idx,
            "injection_bar": self.injection_bar,
            "absorption_rate": self.absorption_rate,
            "slot_empty": self.slot_empty,
            "batch_lot": self.batch_lot,
            "missing_channels": list(self.missing_channels),
        }

    def numeric_or_raise(self, name: str) -> float:
        value = getattr(self, name)
        if value is None:
            raise ValueError(f"{name} is missing for {self.bench_id}/{self.reading_key}")
        return float(value)


@dataclass(frozen=True, slots=True)
class MaskedStationFrame:
    reading_key: str
    bench_id: str
    mold_slot: str
    batch_lot: str
    profile_id: str
    epoch_sec: int
    specific_gravity: float
    thixotropy_idx: float
    injection_bar: float
    absorption_rate: float
    slot_weight: float
    thick_wall_cycle: bool
    mask_tag: str
    imputed_channels: tuple[str, ...] = ()
    base_slot_weight: float = 0.0


@dataclass(frozen=True, slots=True)
class GapDecision:
    """Auditable verdict for a reading whose sensor channel(s) are missing."""

    reading_key: str
    bench_id: str
    mold_slot: str
    missing_channels: tuple[str, ...]
    action: str  # IMPUTE | HOLD_RETEST | REJECT
    reason_code: str
    rule_id: str
    evidence: dict[str, Any]
    imputed_values: dict[str, float]
    weight_factor: float
    slot_weight_after: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "reading_key": self.reading_key,
            "bench_id": self.bench_id,
            "mold_slot": self.mold_slot,
            "missing_channels": list(self.missing_channels),
            "action": self.action,
            "reason_code": self.reason_code,
            "rule_id": self.rule_id,
            "evidence": dict(self.evidence),
            "imputed_values": dict(self.imputed_values),
            "weight_factor": self.weight_factor,
            "slot_weight_after": self.slot_weight_after,
        }


@dataclass(frozen=True, slots=True)
class IntakeEnvelope:
    profile_id: str
    window: CutoffWindow
    frames: tuple[MaskedStationFrame, ...]
    live_rows: int
    empty_slot_rows: int
    future_trimmed: int
    expired_trimmed: int
    faulty_sensor_rows: int
    active_lots: tuple[str, ...]
    gap_decisions: tuple[GapDecision, ...] = ()
    imputed_rows: int = 0
    held_rows: int = 0
    rejected_gap_rows: int = 0
