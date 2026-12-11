from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ScaledStationFrame:
    reading_key: str
    bench_id: str
    mold_slot: str
    batch_lot: str
    profile_id: str
    z_vector: tuple[float, float, float]
    raw_pressure_bar: float
    absorption_rate: float
    slot_weight: float
    thick_wall_cycle: bool
    exponent_guarded: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "reading_key": self.reading_key,
            "bench_id": self.bench_id,
            "mold_slot": self.mold_slot,
            "batch_lot": self.batch_lot,
            "profile_id": self.profile_id,
            "z_vector": list(self.z_vector),
            "raw_pressure_bar": self.raw_pressure_bar,
            "absorption_rate": self.absorption_rate,
            "slot_weight": self.slot_weight,
            "thick_wall_cycle": self.thick_wall_cycle,
            "exponent_guarded": self.exponent_guarded,
        }


@dataclass(frozen=True, slots=True)
class ViscosityNormResult:
    profile_id: str
    frames: tuple[ScaledStationFrame, ...]
    live_count: int
    masked_count: int
    zero_span_axes: tuple[int, ...]
    extreme_axis_hits: int
    applied_spans: tuple[float, float, float]

    def live_frames(self) -> tuple[ScaledStationFrame, ...]:
        return tuple(f for f in self.frames if f.slot_weight > 0.0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "live_count": self.live_count,
            "masked_count": self.masked_count,
            "zero_span_axes": list(self.zero_span_axes),
            "extreme_axis_hits": self.extreme_axis_hits,
            "applied_spans": list(self.applied_spans),
        }
