from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LotDisposition:
    batch_lot: str
    mold_slots: tuple[str, ...]
    frame_count: int
    avg_abs_error: float
    min_pressure_bar: float
    thick_wall_share: float
    gain: float
    disposition: str
    fault_tag: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch_lot": self.batch_lot,
            "mold_slots": list(self.mold_slots),
            "frame_count": self.frame_count,
            "avg_abs_error": self.avg_abs_error,
            "min_pressure_bar": self.min_pressure_bar,
            "thick_wall_share": self.thick_wall_share,
            "gain": self.gain,
            "disposition": self.disposition,
            "fault_tag": self.fault_tag,
        }


@dataclass(frozen=True, slots=True)
class CrackGateSummary:
    profile_id: str
    dispositions: tuple[LotDisposition, ...]
    lot_gains: dict[str, float]
    isolated_lots: tuple[str, ...]
    attenuated_lots: tuple[str, ...]
    preserved_thick_wall_lots: tuple[str, ...]
    yield_safety_ok: bool
    active_lot_ratio: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "dispositions": [d.as_dict() for d in self.dispositions],
            "lot_gains": dict(self.lot_gains),
            "isolated_lots": list(self.isolated_lots),
            "attenuated_lots": list(self.attenuated_lots),
            "preserved_thick_wall_lots": list(self.preserved_thick_wall_lots),
            "yield_safety_ok": self.yield_safety_ok,
            "active_lot_ratio": self.active_lot_ratio,
        }
