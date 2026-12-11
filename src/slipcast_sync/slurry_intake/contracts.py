from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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
    specific_gravity: float
    thixotropy_idx: float
    injection_bar: float
    absorption_rate: float
    slot_empty: bool = False
    batch_lot: str = "lot-main"

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> StationReading:
        return cls(
            reading_key=str(raw["reading_key"]),
            bench_id=str(raw["bench_id"]),
            mold_slot=str(raw["mold_slot"]),
            epoch_sec=int(raw["epoch_sec"]),
            specific_gravity=float(raw["specific_gravity"]),
            thixotropy_idx=float(raw["thixotropy_idx"]),
            injection_bar=float(raw["injection_bar"]),
            absorption_rate=float(raw["absorption_rate"]),
            slot_empty=bool(raw.get("slot_empty", False)),
            batch_lot=str(raw.get("batch_lot", "lot-main")),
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
        }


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
