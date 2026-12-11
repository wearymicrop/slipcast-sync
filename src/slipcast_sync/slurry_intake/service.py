from __future__ import annotations

import math
from typing import Iterable, Sequence

from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.slurry_intake.contracts import (
    CutoffWindow,
    IntakeEnvelope,
    MaskedStationFrame,
    StationReading,
)

EMPTY_MOLD_MARKERS = frozenset({"EMPTY", "BLANK", "DUMMY", "NONE", ""})
FAULT_SENTINELS = (-999.0, -9999.0, -1e9, 999999.0)


class SlurryIntakeGateway:
    """Filters future-timestamp leakage and assigns zero-contribution masks to empty molds."""

    def __init__(self, store: KilnCheckpointStore) -> None:
        self._store = store

    def filter_and_mask(
        self,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        profile_id: str | None = None,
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
        lot_set: set[str] = set()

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
    def _inspect_reading(rd: StationReading) -> tuple[str, str]:
        if rd.slot_empty or rd.mold_slot.strip().upper() in EMPTY_MOLD_MARKERS:
            return "EMPTY", "EMPTY_MOLD_SLOT"
        if rd.injection_bar <= 0.0 or rd.specific_gravity <= 0.0:
            return "EMPTY", "NON_POSITIVE_FEED"
        nums = (rd.specific_gravity, rd.thixotropy_idx, rd.injection_bar, rd.absorption_rate)
        for v in nums:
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
