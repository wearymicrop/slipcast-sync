from __future__ import annotations

import math
from typing import Iterable, Sequence

from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.slurry_intake.contracts import (
    CutoffWindow,
    GapDecision,
    IntakeEnvelope,
    MaskedStationFrame,
    StationReading,
)
from slipcast_sync.slurry_intake.gap_policy import MissingGapArbiter

EMPTY_MOLD_MARKERS = frozenset({"EMPTY", "BLANK", "DUMMY", "NONE", ""})
FAULT_SENTINELS = (-999.0, -9999.0, -1e9, 999999.0)


class SlurryIntakeGateway:
    """Filters future-timestamp leakage and assigns zero-contribution masks to empty molds."""

    def __init__(self, store: KilnCheckpointStore, gap_arbiter: MissingGapArbiter | None = None) -> None:
        self._store = store
        self._gaps = gap_arbiter or MissingGapArbiter(store)

    @property
    def gap_arbiter(self) -> MissingGapArbiter:
        return self._gaps

    def filter_and_mask(
        self,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        profile_id: str | None = None,
        persist_gaps: bool = False,
    ) -> IntakeEnvelope:
        window.validate()
        profile = (
            self._store.fetch_profile(profile_id)
            if profile_id is not None
            else self._store.active_profile()
        )
        frames: list[MaskedStationFrame] = []
        live_rows = 0
        empty_rows = 0
        future_trimmed = 0
        expired_trimmed = 0
        faulty_rows = 0
        imputed_rows = 0
        held_rows = 0
        rejected_rows = 0
        lot_set: set[str] = set()
        gap_decisions: list[GapDecision] = []

        for rd in readings:
            if rd.epoch_sec > window.cutoff_end or (
                not window.inclusive_end and rd.epoch_sec == window.cutoff_end
            ):
                future_trimmed += 1
                continue
            if rd.epoch_sec < window.cutoff_start:
                expired_trimmed += 1
                continue

            status, tag = self._inspect_reading(rd)
            if status == "EMPTY":
                empty_rows += 1
                frames.append(self._zero_frame(rd, profile, tag))
                continue
            if status == "FAULT":
                faulty_rows += 1
                frames.append(self._zero_frame(rd, profile, tag))
                continue

            if rd.missing_channels:
                base_weight = (
                    self._pressure_weight(rd.numeric_or_raise("injection_bar"))
                    if "injection_bar" not in rd.missing_channels
                    else 1.0
                )
                decision = self._gaps.adjudicate(rd, profile.profile_id, base_weight)
                gap_decisions.append(decision)
                if persist_gaps and decision.action == "HOLD_RETEST":
                    self._store.register_pending_gap(
                        profile_id=profile.profile_id,
                        bench_id=rd.bench_id,
                        reading_key=rd.reading_key,
                        mold_slot=rd.mold_slot,
                        missing_channels=decision.missing_channels,
                        reason_code=decision.reason_code,
                        reading_blob=rd.dump(),
                    )
                if decision.action == "HOLD_RETEST":
                    held_rows += 1
                    frames.append(self._zero_frame(rd, profile, decision.reason_code))
                    continue
                if decision.action == "REJECT":
                    rejected_rows += 1
                    frames.append(self._zero_frame(rd, profile, decision.reason_code))
                    continue

                # IMPUTE: historical estimate fills the channel; uncertainty factor
                # down-weights the row so an imputed sample can never count as a full one.
                imputed_rows += 1
                filled = self._apply_imputation(rd, decision.imputed_values)
                pressure_weight = self._pressure_weight(filled.injection_bar)
                thick_wall = filled.injection_bar >= profile.thick_wall_bar_min
                frames.append(
                    MaskedStationFrame(
                        reading_key=rd.reading_key,
                        bench_id=rd.bench_id,
                        mold_slot=rd.mold_slot,
                        batch_lot=rd.batch_lot,
                        profile_id=profile.profile_id,
                        epoch_sec=rd.epoch_sec,
                        specific_gravity=filled.specific_gravity,
                        thixotropy_idx=filled.thixotropy_idx,
                        injection_bar=filled.injection_bar,
                        absorption_rate=filled.absorption_rate,
                        slot_weight=round(pressure_weight * decision.weight_factor, 6),
                        thick_wall_cycle=thick_wall,
                        mask_tag=f"IMPUTED:{','.join(sorted(decision.imputed_values))}",
                        imputed_channels=tuple(sorted(decision.imputed_values)),
                        base_slot_weight=pressure_weight,
                    )
                )
                lot_set.add(rd.batch_lot)
                continue

            live_rows += 1
            lot_set.add(rd.batch_lot)
            pressure_weight = self._pressure_weight(rd.injection_bar)
            thick_wall = rd.injection_bar >= profile.thick_wall_bar_min
            frames.append(
                MaskedStationFrame(
                    reading_key=rd.reading_key,
                    bench_id=rd.bench_id,
                    mold_slot=rd.mold_slot,
                    batch_lot=rd.batch_lot,
                    profile_id=profile.profile_id,
                    epoch_sec=rd.epoch_sec,
                    specific_gravity=rd.specific_gravity,
                    thixotropy_idx=rd.thixotropy_idx,
                    injection_bar=rd.injection_bar,
                    absorption_rate=rd.absorption_rate,
                    slot_weight=pressure_weight,
                    thick_wall_cycle=thick_wall,
                    mask_tag="LIVE",
                )
            )

        ordered = tuple(sorted(frames, key=lambda f: (f.reading_key, f.epoch_sec)))
        return IntakeEnvelope(
            profile_id=profile.profile_id,
            window=window,
            frames=ordered,
            live_rows=live_rows,
            empty_slot_rows=empty_rows,
            future_trimmed=future_trimmed,
            expired_trimmed=expired_trimmed,
            faulty_sensor_rows=faulty_rows,
            active_lots=tuple(sorted(lot_set)),
            gap_decisions=tuple(gap_decisions),
            imputed_rows=imputed_rows,
            held_rows=held_rows,
            rejected_gap_rows=rejected_rows,
        )

    def slice_batches(
        self,
        readings: Sequence[StationReading],
        chunk_size: int,
    ) -> list[tuple[StationReading, ...]]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be >= 1")
        return [tuple(readings[pos : pos + chunk_size]) for pos in range(0, len(readings), chunk_size)]

    def append_empty_molds(
        self,
        readings: Sequence[StationReading],
        pad_count: int,
        stamp_sec: int,
    ) -> tuple[StationReading, ...]:
        if pad_count < 0:
            raise ValueError("pad_count must be non-negative")
        extras = [
            StationReading(
                reading_key=f"__EMPTY_MOLD_{idx:04d}__",
                bench_id="B00",
                mold_slot="EMPTY",
                epoch_sec=stamp_sec,
                specific_gravity=999999.0,
                thixotropy_idx=-999.0,
                injection_bar=-10.0,
                absorption_rate=88.0,
                slot_empty=True,
                batch_lot="lot-empty-pad",
            )
            for idx in range(pad_count)
        ]
        return tuple(readings) + tuple(extras)

    @staticmethod
    def load_readings(items: Iterable[dict]) -> tuple[StationReading, ...]:
        return tuple(StationReading.parse(obj) for obj in items)

    @staticmethod
    def _apply_imputation(
        rd: StationReading,
        imputed_values: dict[str, float],
    ) -> StationReading:
        values = {
            "specific_gravity": rd.specific_gravity,
            "thixotropy_idx": rd.thixotropy_idx,
            "injection_bar": rd.injection_bar,
            "absorption_rate": rd.absorption_rate,
        }
        for channel, value in imputed_values.items():
            values[channel] = float(value)
        return StationReading(
            reading_key=rd.reading_key,
            bench_id=rd.bench_id,
            mold_slot=rd.mold_slot,
            epoch_sec=rd.epoch_sec,
            specific_gravity=values["specific_gravity"],
            thixotropy_idx=values["thixotropy_idx"],
            injection_bar=values["injection_bar"],
            absorption_rate=values["absorption_rate"],
            slot_empty=rd.slot_empty,
            batch_lot=rd.batch_lot,
            missing_channels=rd.missing_channels,
        )

    @staticmethod
    def _inspect_reading(rd: StationReading) -> tuple[str, str]:
        if rd.slot_empty or rd.mold_slot.strip().upper() in EMPTY_MOLD_MARKERS:
            return "EMPTY", "EMPTY_MOLD_SLOT"
        if rd.injection_bar is not None and rd.injection_bar <= 0.0:
            return "EMPTY", "NON_POSITIVE_FEED"
        if rd.specific_gravity is not None and rd.specific_gravity <= 0.0:
            return "EMPTY", "NON_POSITIVE_FEED"
        nums = (
            rd.specific_gravity,
            rd.thixotropy_idx,
            rd.injection_bar,
            rd.absorption_rate,
        )
        for v in nums:
            if v is None:
                # Explicit nulls are handled by the gap arbiter, not the fault path.
                continue
            if not math.isfinite(v):
                return "FAULT", "NON_FINITE_READING"
            if v in FAULT_SENTINELS:
                return "FAULT", "SENTINEL_READING"
        return "LIVE", "LIVE"

    @staticmethod
    def _pressure_weight(injection_bar: float) -> float:
        clamped = min(max(injection_bar / 16.0, 0.4), 2.2)
        return round(clamped, 6)

    @staticmethod
    def _zero_frame(
        rd: StationReading,
        profile: CalibrationProfile,
        tag: str,
    ) -> MaskedStationFrame:
        return MaskedStationFrame(
            reading_key=rd.reading_key,
            bench_id=rd.bench_id,
            mold_slot=rd.mold_slot,
            batch_lot=rd.batch_lot,
            profile_id=profile.profile_id,
            epoch_sec=rd.epoch_sec,
            specific_gravity=0.0,
            thixotropy_idx=0.0,
            injection_bar=0.0,
            absorption_rate=0.0,
            slot_weight=0.0,
            thick_wall_cycle=False,
            mask_tag=tag,
        )
