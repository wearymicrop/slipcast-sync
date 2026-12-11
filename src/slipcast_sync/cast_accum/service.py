from __future__ import annotations

import math
from typing import Sequence

from slipcast_sync.cast_accum.contracts import (
    CastGradientBuffer,
    CastStepOutcome,
    ProfileDriftError,
)
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, CastSnapshot
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.mold_combine.contracts import MoldReductionPacket
from slipcast_sync.mold_combine.service import MoldCombineService


class CastAccumController:
    """Micro-batch gradient accumulator with exponential decay schedule and calibration guard."""

    def __init__(
        self,
        store: KilnCheckpointStore,
        combiner: MoldCombineService | None = None,
    ) -> None:
        self._store = store
        self._combiner = combiner or MoldCombineService()

    def open_buffer(
        self,
        profile_id: str | None = None,
        anchor: CastSnapshot | None = None,
    ) -> CastGradientBuffer:
        profile = (
            self._store.fetch_profile(profile_id)
            if profile_id is not None
            else self._store.active_profile()
        )
        if anchor is not None:
            if anchor.profile_id != profile.profile_id:
                raise ProfileDriftError(
                    f"anchor profile {anchor.profile_id} != active profile {profile.profile_id}"
                )
            head = anchor
        else:
            head = self._store.head_snapshot(profile.profile_id)
        return CastGradientBuffer(
            profile_id=profile.profile_id,
            rev_seq=profile.rev_seq,
            anchor_coeffs=head.coeffs,
            anchor_offset=head.offset,
            decay_step=head.decay_step,
            micro_chunks=0,
            merged_packet=None,
        )

    def realign_buffer(
        self,
        buf: CastGradientBuffer,
        expected_profile: CalibrationProfile,
    ) -> tuple[CastGradientBuffer, bool]:
        """Flushes stale buffer whenever calibration profile_id or rev_seq changes."""
        if buf.profile_id == expected_profile.profile_id and buf.rev_seq == expected_profile.rev_seq:
            return buf, False
        return self.open_buffer(expected_profile.profile_id), True

    def push_packet(
        self,
        buf: CastGradientBuffer,
        packet: MoldReductionPacket,
    ) -> CastGradientBuffer:
        if packet.profile_id != buf.profile_id:
            raise ProfileDriftError(
                f"packet profile {packet.profile_id} conflicts with buffer profile {buf.profile_id}"
            )
        if packet.is_blank():
            return buf
        combined = (
            packet
            if buf.merged_packet is None
            else self._combiner.merge_pair(buf.merged_packet, packet)
        )
        return CastGradientBuffer(
            profile_id=buf.profile_id,
            rev_seq=buf.rev_seq,
            anchor_coeffs=buf.anchor_coeffs,
            anchor_offset=buf.anchor_offset,
            decay_step=buf.decay_step,
            micro_chunks=buf.micro_chunks + 1,
            merged_packet=combined,
        )

    def push_all(
        self,
        buf: CastGradientBuffer,
        packets: Sequence[MoldReductionPacket],
    ) -> CastGradientBuffer:
        cur = buf
        for pkt in packets:
            cur = self.push_packet(cur, pkt)
        return cur

    def settle(
        self,
        buf: CastGradientBuffer,
        profile: CalibrationProfile | None = None,
    ) -> CastStepOutcome:
        cal = profile or self._store.fetch_profile(buf.profile_id)
        if cal.profile_id != buf.profile_id or cal.rev_seq != buf.rev_seq:
            raise ProfileDriftError(
                f"cannot settle buffer ({buf.profile_id}@r{buf.rev_seq}) against ({cal.profile_id}@r{cal.rev_seq})"
            )
        eta = self.scheduled_eta(cal.step_eta, cal.decay_beta, buf.decay_step)
        if buf.merged_packet is None or buf.merged_packet.is_blank():
            return CastStepOutcome(
                profile_id=buf.profile_id,
                rev_seq=buf.rev_seq,
                prior_coeffs=buf.anchor_coeffs,
                prior_offset=buf.anchor_offset,
                next_coeffs=buf.anchor_coeffs,
                next_offset=buf.anchor_offset,
                effective_eta=eta,
                next_decay_step=buf.decay_step,
                unclipped_norm=0.0,
                clipped_norm=0.0,
                clipped=False,
                valid_rows=0,
                weight_total=0.0,
                weighted_mse=0.0,
                batch_lots=(),
            )

        agg = self._combiner.materialize(buf.merged_packet)
        raw_g = (agg.grad_coeffs[0], agg.grad_coeffs[1], agg.grad_coeffs[2], agg.grad_offset)
        clipped_g, raw_norm, eff_norm, did_clip = self.bound_norm(raw_g, cal.clip_radius)

        next_c = tuple(
            math.fsum([buf.anchor_coeffs[i], -eta * clipped_g[i]])
            for i in range(3)
        )
        next_o = math.fsum([buf.anchor_offset, -eta * clipped_g[3]])

        return CastStepOutcome(
            profile_id=buf.profile_id,
            rev_seq=buf.rev_seq,
            prior_coeffs=buf.anchor_coeffs,
            prior_offset=buf.anchor_offset,
            next_coeffs=(next_c[0], next_c[1], next_c[2]),
            next_offset=next_o,
            effective_eta=eta,
            next_decay_step=buf.decay_step + 1,
            unclipped_norm=raw_norm,
            clipped_norm=eff_norm,
            clipped=did_clip,
            valid_rows=agg.valid_rows,
            weight_total=agg.weight_total,
            weighted_mse=agg.weighted_mse,
            batch_lots=agg.batch_lots,
        )

    @staticmethod
    def scheduled_eta(base_eta: float, decay_beta: float, step: int) -> float:
        if not (0.0 < decay_beta <= 1.0):
            raise ValueError("decay_beta must satisfy 0 < decay_beta <= 1")
        if step < 0:
            raise ValueError("decay step must be non-negative")
        return base_eta * (decay_beta ** step)

    @staticmethod
    def bound_norm(
        vec: tuple[float, ...],
        radius: float,
    ) -> tuple[tuple[float, ...], float, float, bool]:
        """Exponent-safe Euclidean norm clipping using math.hypot on normalized coordinates."""
        if radius <= 0.0:
            raise ValueError("clip_radius must be positive")
        peak = max((abs(v) for v in vec), default=0.0)
        if peak == 0.0 or not math.isfinite(peak):
            return tuple(0.0 for _ in vec), 0.0, 0.0, False

        unit = tuple(v / peak for v in vec)
        unit_len = math.hypot(*unit)
        norm_val = float("inf") if peak > 1e150 else peak * unit_len
        if norm_val <= radius:
            return tuple(vec), norm_val, norm_val, False

        scale = radius / unit_len
        bounded = tuple(u * scale for u in unit)
        return bounded, norm_val, radius, True

    @staticmethod
    def estimate_rate(
        z_vector: tuple[float, float, float],
        coeffs: tuple[float, float, float],
        offset: float,
    ) -> float:
        return math.fsum(
            [offset, coeffs[0] * z_vector[0], coeffs[1] * z_vector[1], coeffs[2] * z_vector[2]]
        )
