from __future__ import annotations

import math
from typing import Sequence

from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.slurry_intake.contracts import IntakeEnvelope, MaskedStationFrame
from slipcast_sync.viscosity_norm.contracts import ScaledStationFrame, ViscosityNormResult

EXTREME_BIN_EXP = 120


class ViscosityNormEngine:
    """Calibration-versioned normalization with frexp/ldexp extreme-scale protection."""

    def __init__(self, store: KilnCheckpointStore) -> None:
        self._store = store

    def scale_envelope(
        self,
        envelope: IntakeEnvelope,
        profile_id: str | None = None,
        custom_spans: tuple[float, float, float] | None = None,
    ) -> ViscosityNormResult:
        pid = profile_id or envelope.profile_id
        profile = self._store.fetch_profile(pid)
        if envelope.profile_id != profile.profile_id:
            raise ValueError(
                f"intake profile {envelope.profile_id} mismatches calibration profile {profile.profile_id}"
            )
        return self.scale_frames(envelope.frames, profile, custom_spans=custom_spans)

    def scale_frames(
        self,
        frames: Sequence[MaskedStationFrame],
        profile: CalibrationProfile,
        custom_spans: tuple[float, float, float] | None = None,
    ) -> ViscosityNormResult:
        spans = custom_spans if custom_spans is not None else profile.channel_spans
        bases = (profile.gravity_base, profile.thixotropy_base, profile.pressure_base)
        zero_axes: list[int] = []
        safe_spans: list[float] = []
        for idx, sp in enumerate(spans):
            if not math.isfinite(sp) or abs(sp) <= profile.span_floor:
                zero_axes.append(idx)
                safe_spans.append(0.0)
            else:
                safe_spans.append(abs(float(sp)))

        out: list[ScaledStationFrame] = []
        live_count = 0
        masked_count = 0
        extreme_hits = 0

        for fr in frames:
            if fr.profile_id != profile.profile_id:
                raise ValueError(f"frame {fr.reading_key} belongs to {fr.profile_id}, expected {profile.profile_id}")
            if fr.slot_weight <= 0.0:
                masked_count += 1
                out.append(self._masked_scaled(fr, profile.profile_id))
                continue

            live_count += 1
            raws = (fr.specific_gravity, fr.thixotropy_idx, fr.injection_bar)
            z_vals: list[float] = []
            was_extreme = False
            for idx in range(3):
                sp = safe_spans[idx]
                if sp == 0.0:
                    z_vals.append(0.0)
                    continue
                val, ext = self._safe_ratio(raws[idx], bases[idx], sp)
                if ext:
                    was_extreme = True
                z_vals.append(val)

            if was_extreme:
                extreme_hits += 1
            out.append(
                ScaledStationFrame(
                    reading_key=fr.reading_key,
                    bench_id=fr.bench_id,
                    mold_slot=fr.mold_slot,
                    batch_lot=fr.batch_lot,
                    profile_id=profile.profile_id,
                    z_vector=(z_vals[0], z_vals[1], z_vals[2]),
                    raw_pressure_bar=fr.injection_bar,
                    absorption_rate=fr.absorption_rate,
                    slot_weight=fr.slot_weight,
                    thick_wall_cycle=fr.thick_wall_cycle,
                    exponent_guarded=was_extreme or bool(zero_axes),
                )
            )

        return ViscosityNormResult(
            profile_id=profile.profile_id,
            frames=tuple(out),
            live_count=live_count,
            masked_count=masked_count,
            zero_span_axes=tuple(zero_axes),
            extreme_axis_hits=extreme_hits,
            applied_spans=(safe_spans[0], safe_spans[1], safe_spans[2]),
        )

    @staticmethod
    def _safe_ratio(value: float, base: float, span: float) -> tuple[float, bool]:
        """Computes (value - base) / span via frexp/ldexp exponent alignment."""
        m_val, e_val = math.frexp(value)
        m_sp, e_sp = math.frexp(span)
        extreme = abs(e_val) >= EXTREME_BIN_EXP or abs(e_sp) >= EXTREME_BIN_EXP
        if not extreme:
            diff = math.fsum([value, -base])
            ratio = diff / span
            return (ratio if math.isfinite(ratio) else 0.0), False

        # Align both operands by e_sp to avoid overflow/underflow during extreme scaling.
        shift = e_val - e_sp
        if shift > 900:
            return math.copysign(1e250, value), True
        if shift < -900:
            return 0.0, True
        scaled_val = math.ldexp(m_val, shift)
        scaled_base = math.ldexp(base, -e_sp) if abs(e_sp) < 900 else 0.0
        quot = math.fsum([scaled_val, -scaled_base]) / m_sp
        return (quot if math.isfinite(quot) else 0.0), True

    @staticmethod
    def _masked_scaled(fr: MaskedStationFrame, profile_id: str) -> ScaledStationFrame:
        return ScaledStationFrame(
            reading_key=fr.reading_key,
            bench_id=fr.bench_id,
            mold_slot=fr.mold_slot,
            batch_lot=fr.batch_lot,
            profile_id=profile_id,
            z_vector=(0.0, 0.0, 0.0),
            raw_pressure_bar=0.0,
            absorption_rate=0.0,
            slot_weight=0.0,
            thick_wall_cycle=False,
            exponent_guarded=False,
        )
