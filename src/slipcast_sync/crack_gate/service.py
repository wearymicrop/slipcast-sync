from __future__ import annotations

import math
from typing import Sequence

from slipcast_sync.cast_accum.service import CastAccumController
from slipcast_sync.crack_gate.contracts import CrackGateSummary, LotDisposition
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.viscosity_norm.contracts import ScaledStationFrame

PRESSURE_LEAK_BAR = 9.0
THICK_WALL_ERR_LIMIT = 0.52
MIN_SAFE_YIELD_RATIO = 0.50


class CrackGateArbiter:
    """Detects mold micro-cracks / pressure drops while preserving high-pressure thick-wall cycles."""

    def __init__(self, store: KilnCheckpointStore) -> None:
        self._store = store

    def adjudicate(
        self,
        frames: Sequence[ScaledStationFrame],
        coeffs: tuple[float, float, float],
        offset: float,
        profile: CalibrationProfile | None = None,
        record_events: bool = False,
    ) -> CrackGateSummary:
        cal = profile or self._store.active_profile()
        live = [f for f in frames if f.slot_weight > 0.0]
        if not live:
            return CrackGateSummary(
                profile_id=cal.profile_id,
                dispositions=(),
                lot_gains={},
                isolated_lots=(),
                attenuated_lots=(),
                preserved_thick_wall_lots=(),
                yield_safety_ok=True,
                active_lot_ratio=1.0,
            )

        by_lot: dict[str, list[tuple[ScaledStationFrame, float]]] = {}
        for fr in live:
            if fr.profile_id != cal.profile_id:
                raise ValueError(f"frame {fr.reading_key} profile {fr.profile_id} != {cal.profile_id}")
            pred = CastAccumController.estimate_rate(fr.z_vector, coeffs, offset)
            err = abs(pred - fr.absorption_rate)
            by_lot.setdefault(fr.batch_lot, []).append((fr, err))

        dispositions: list[LotDisposition] = []
        gains: dict[str, float] = {}
        isolated: list[str] = []
        attenuated: list[str] = []
        preserved: list[str] = []

        for lot in sorted(by_lot):
            rows = by_lot[lot]
            molds = tuple(sorted({pair[0].mold_slot for pair in rows}))
            avg_err = math.fsum(pair[1] for pair in rows) / len(rows)
            min_bar = min(pair[0].raw_pressure_bar for pair in rows)
            thick_share = sum(1 for pair in rows if pair[0].thick_wall_cycle) / len(rows)

            disp, gain, tag = self._classify_lot(
                avg_err=avg_err,
                min_bar=min_bar,
                thick_share=thick_share,
                cap=cal.crack_residual_cap,
            )
            gains[lot] = gain
            if disp == "ISOLATE":
                isolated.append(lot)
                if record_events:
                    self._store.log_isolated_mold(lot, ",".join(molds), cal.profile_id, tag, avg_err, disp)
            elif disp == "ATTENUATE":
                attenuated.append(lot)
                if record_events:
                    self._store.log_isolated_mold(lot, ",".join(molds), cal.profile_id, tag, avg_err, disp)
            elif disp == "THICK_WALL_SAFE":
                preserved.append(lot)

            dispositions.append(
                LotDisposition(
                    batch_lot=lot,
                    mold_slots=molds,
                    frame_count=len(rows),
                    avg_abs_error=round(avg_err, 8),
                    min_pressure_bar=round(min_bar, 4),
                    thick_wall_share=round(thick_share, 4),
                    gain=gain,
                    disposition=disp,
                    fault_tag=tag,
                )
            )

        kept = len(by_lot) - len(isolated)
        ratio = kept / len(by_lot)
        return CrackGateSummary(
            profile_id=cal.profile_id,
            dispositions=tuple(dispositions),
            lot_gains=gains,
            isolated_lots=tuple(isolated),
            attenuated_lots=tuple(attenuated),
            preserved_thick_wall_lots=tuple(preserved),
            yield_safety_ok=ratio >= MIN_SAFE_YIELD_RATIO,
            active_lot_ratio=round(ratio, 4),
        )

    @staticmethod
    def _classify_lot(
        avg_err: float,
        min_bar: float,
        thick_share: float,
        cap: float,
    ) -> tuple[str, float, str]:
        if min_bar < PRESSURE_LEAK_BAR and avg_err > cap * 0.75:
            return "ISOLATE", 0.0, "CAVITY_PRESSURE_DROP"
        if avg_err <= cap:
            return "PASS", 1.0, "NOMINAL_CAST"
        if thick_share >= 0.5 and min_bar >= 18.0 and avg_err <= THICK_WALL_ERR_LIMIT:
            return "THICK_WALL_SAFE", 1.0, "HIGH_PRESSURE_THICK_WALL"
        if avg_err >= cap * 2.2:
            return "ISOLATE", 0.0, "MOLD_MICRO_CRACK"
        attenuation = round(max(0.2, min(0.6, cap / avg_err)), 4)
        return "ATTENUATE", attenuation, "ELEVATED_ABSORPTION_DRIFT"
