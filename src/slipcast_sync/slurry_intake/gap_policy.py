"""Deterministic, auditable policy for single-channel sensor gaps.

The arbiter never trains on a guess silently. Every verdict carries a rule id and
the quantitative evidence (history size, coefficient of variation, imputed value,
uncertainty-driven weight factor) so operators can explain why a row was included,
held for retest, or rejected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from slipcast_sync.kiln_checkpoint.service import CHANNEL_FIELDS, KilnCheckpointStore
from slipcast_sync.slurry_intake.contracts import (
    FEATURE_CHANNELS,
    GapDecision,
    StationReading,
)

# Policy knobs. Kept module-level constants so the rule book is reviewable in one place.
MIN_HISTORY_SAMPLES = 8
MAX_HISTORY_CV = 0.25
MAX_MISSING_FEATURES = 1
MIN_IMPUTE_WEIGHT_FACTOR = 0.4
LABEL_CHANNEL = "absorption_rate"


@dataclass(frozen=True, slots=True)
class _ImputeEvidence:
    value: float
    source: str
    count: int
    mean: float
    cv: float
    weight_factor: float


class MissingGapArbiter:
    """Rule-based triage: IMPUTE (with down-weighting), HOLD_RETEST, or REJECT."""

    def __init__(self, store: KilnCheckpointStore) -> None:
        self._store = store

    def adjudicate(
        self,
        reading: StationReading,
        profile_id: str,
        base_slot_weight: float,
    ) -> GapDecision:
        missing = reading.missing_channels
        if not missing:
            raise ValueError(f"reading {reading.reading_key} has no missing channel")

        # R1: the supervised target itself is missing -> cannot contribute a gradient.
        if LABEL_CHANNEL in missing:
            return self._hold(
                reading,
                missing,
                reason="LABEL_ABSORPTION_MISSING",
                rule_id="GAP-R1-LABEL",
                evidence={"label_channel": LABEL_CHANNEL},
            )

        missing_features = [c for c in missing if c in FEATURE_CHANNELS]
        # R2: two or more feature channels gone -> imputation would dominate the vector.
        if len(missing_features) > MAX_MISSING_FEATURES:
            return self._hold(
                reading,
                missing,
                reason="MULTI_FEATURE_GAP",
                rule_id="GAP-R2-MULTI",
                evidence={"missing_feature_count": len(missing_features)},
            )

        channel = missing_features[0]
        imputed = self._impute_evidence(reading, profile_id, channel)
        # R3: insufficient or too volatile history -> wait for the retest instead of bias.
        if imputed is None:
            return self._hold(
                reading,
                missing,
                reason="INSUFFICIENT_STABLE_HISTORY",
                rule_id="GAP-R3-HISTORY",
                evidence={
                    "channel": channel,
                    "min_history_samples": MIN_HISTORY_SAMPLES,
                    "max_history_cv": MAX_HISTORY_CV,
                },
            )

        weight_after = round(base_slot_weight * imputed.weight_factor, 6)
        return GapDecision(
            reading_key=reading.reading_key,
            bench_id=reading.bench_id,
            mold_slot=reading.mold_slot,
            missing_channels=tuple(missing),
            action="IMPUTE",
            reason_code="STABLE_HISTORY_IMPUTED",
            rule_id="GAP-R4-IMPUTE",
            evidence={
                "channel": channel,
                "impute_source": imputed.source,
                "history_count": imputed.count,
                "history_mean": imputed.mean,
                "history_cv": round(imputed.cv, 8),
                "min_history_samples": MIN_HISTORY_SAMPLES,
                "max_history_cv": MAX_HISTORY_CV,
            },
            imputed_values={channel: imputed.value},
            weight_factor=imputed.weight_factor,
            slot_weight_after=weight_after,
        )

    def observe_reading(self, reading: StationReading, profile_id: str) -> None:
        """Feed finite observed channels into the per-cell Welford statistics."""
        for channel in CHANNEL_FIELDS:
            if channel in reading.missing_channels:
                continue
            value = getattr(reading, channel)
            if value is not None and math.isfinite(float(value)):
                self._store.observe_channel(
                    profile_id,
                    reading.bench_id,
                    reading.mold_slot,
                    channel,
                    float(value),
                )

    def _impute_evidence(
        self,
        reading: StationReading,
        profile_id: str,
        channel: str,
    ) -> _ImputeEvidence | None:
        # Only same-bench evidence is admissible: a cold bench must not inherit
        # another bench's hydraulic/mud signature. Lookup order is exact (bench,
        # slot), then the bench-wide roll-up with a larger sample requirement.
        levels = (
            ((reading.bench_id, reading.mold_slot), "slot", MIN_HISTORY_SAMPLES),
            ((reading.bench_id, "*"), "bench", MIN_HISTORY_SAMPLES * 2),
        )
        for (bench, slot), source, min_count in levels:
            stat = self._lookup(profile_id, bench, slot, channel)
            if stat is None or stat.count < min_count:
                continue
            denom = stat.mean * stat.mean
            cv = float("inf") if denom <= 0.0 else math.sqrt(max(0.0, stat.m2 / stat.count)) / abs(stat.mean)
            if cv > MAX_HISTORY_CV:
                continue
            # Uncertainty penalty: noisier or more indirect evidence -> lower trust,
            # floored so a legitimate row still contributes meaningfully.
            source_penalty = 0.0 if source == "slot" else 0.15
            factor = round(max(MIN_IMPUTE_WEIGHT_FACTOR, 1.0 - cv - source_penalty), 6)
            return _ImputeEvidence(
                value=stat.mean,
                source=source,
                count=stat.count,
                mean=stat.mean,
                cv=cv,
                weight_factor=factor,
            )
        return None

    def _lookup(self, profile_id: str, bench: str, slot: str, channel: str):
        rows = self._store.channel_stats_scope(profile_id, bench, slot, channel)
        return rows[0] if rows else None

    @staticmethod
    def _hold(
        reading: StationReading,
        missing: tuple[str, ...],
        reason: str,
        rule_id: str,
        evidence: dict[str, Any],
    ) -> GapDecision:
        return GapDecision(
            reading_key=reading.reading_key,
            bench_id=reading.bench_id,
            mold_slot=reading.mold_slot,
            missing_channels=tuple(missing),
            action="HOLD_RETEST",
            reason_code=reason,
            rule_id=rule_id,
            evidence=evidence,
            imputed_values={},
            weight_factor=0.0,
            slot_weight_after=0.0,
        )
