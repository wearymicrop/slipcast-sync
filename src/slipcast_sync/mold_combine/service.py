from __future__ import annotations

import math
from typing import Mapping, Sequence

from slipcast_sync.mold_combine.contracts import (
    MoldAggregateReport,
    MoldReductionPacket,
    ScaledMomentBlock,
)
from slipcast_sync.viscosity_norm.contracts import ScaledStationFrame


class MoldCombineService:
    """Deterministic multi-mold reducer via canonical key sort, math.fsum, and exponent scaling."""

    def reduce_frames(
        self,
        frames: Sequence[ScaledStationFrame],
        coeffs: tuple[float, float, float],
        offset: float,
        profile_id: str,
        lot_gains: Mapping[str, float] | None = None,
    ) -> MoldAggregateReport:
        pkt = self.pack_chunk(frames, coeffs, offset, profile_id, lot_gains=lot_gains)
        return self.materialize(pkt)

    def pack_chunk(
        self,
        frames: Sequence[ScaledStationFrame],
        coeffs: tuple[float, float, float],
        offset: float,
        profile_id: str,
        lot_gains: Mapping[str, float] | None = None,
    ) -> MoldReductionPacket:
        active: list[tuple[ScaledStationFrame, float]] = []
        for fr in frames:
            if fr.slot_weight <= 0.0:
                continue
            if fr.profile_id != profile_id:
                raise ValueError(f"frame {fr.reading_key} profile {fr.profile_id} != {profile_id}")
            gain = lot_gains.get(fr.batch_lot, 1.0) if lot_gains is not None else 1.0
            eff_w = fr.slot_weight * gain
            if eff_w > 0.0:
                active.append((fr, eff_w))

        if not active:
            return self._blank_packet(profile_id)

        active.sort(key=lambda pair: (pair[0].reading_key, pair[0].batch_lot, pair[0].mold_slot))
        weights = [pair[1] for pair in active]
        w_total = math.fsum(weights)
        lots = tuple(sorted({pair[0].batch_lot for pair in active}))

        axis_blocks = tuple(
            self._build_axis_block([pair[0].z_vector[ax] for pair in active], weights, w_total)
            for ax in range(3)
        )
        rate_block = self._build_axis_block([pair[0].absorption_rate for pair in active], weights, w_total)

        g0_terms: list[float] = []
        g1_terms: list[float] = []
        g2_terms: list[float] = []
        gb_terms: list[float] = []
        err_mags: list[tuple[float, float]] = []

        for fr, w in active:
            z0, z1, z2 = fr.z_vector
            pred = math.fsum([offset, coeffs[0] * z0, coeffs[1] * z1, coeffs[2] * z2])
            err = math.fsum([pred, -fr.absorption_rate])
            factor = 2.0 * w * err
            g0_terms.append(factor * z0)
            g1_terms.append(factor * z1)
            g2_terms.append(factor * z2)
            gb_terms.append(factor)
            err_mags.append((w, err))

        grad_exp, g_scaled = self._scale_fsum_vectors((g0_terms, g1_terms, g2_terms, gb_terms))
        sq_exp, sq_scaled = self._scale_weighted_squares(err_mags)

        return MoldReductionPacket(
            profile_id=profile_id,
            batch_lots=lots,
            valid_rows=len(active),
            weight_total=w_total,
            axis_blocks=(axis_blocks[0], axis_blocks[1], axis_blocks[2]),
            rate_block=rate_block,
            grad_exp=grad_exp,
            grad_num_scaled=(g_scaled[0], g_scaled[1], g_scaled[2]),
            offset_grad_num=g_scaled[3],
            sq_err_exp=sq_exp,
            sq_err_scaled=sq_scaled,
        )

    def combine_packets(self, packets: Sequence[MoldReductionPacket]) -> MoldReductionPacket:
        live = [p for p in packets if not p.is_blank()]
        if not live:
            if packets:
                return self._blank_packet(packets[0].profile_id)
            raise ValueError("cannot combine empty packet sequence")
        acc = live[0]
        for nxt in live[1:]:
            acc = self.merge_pair(acc, nxt)
        return acc

    def merge_pair(self, lhs: MoldReductionPacket, rhs: MoldReductionPacket) -> MoldReductionPacket:
        if lhs.profile_id != rhs.profile_id:
            raise ValueError(f"cannot combine profiles {lhs.profile_id} and {rhs.profile_id}")
        if lhs.is_blank():
            return rhs
        if rhs.is_blank():
            return lhs

        merged_axes = tuple(
            self._merge_blocks(lhs.axis_blocks[i], rhs.axis_blocks[i]) for i in range(3)
        )
        merged_rate = self._merge_blocks(lhs.rate_block, rhs.rate_block)

        g_exp = max(lhs.grad_exp, rhs.grad_exp)
        g_vec = tuple(
            math.fsum([
                math.ldexp(lhs.grad_num_scaled[i], lhs.grad_exp - g_exp),
                math.ldexp(rhs.grad_num_scaled[i], rhs.grad_exp - g_exp),
            ])
            for i in range(3)
        )
        g_off = math.fsum([
            math.ldexp(lhs.offset_grad_num, lhs.grad_exp - g_exp),
            math.ldexp(rhs.offset_grad_num, rhs.grad_exp - g_exp),
        ])
        sq_exp = max(lhs.sq_err_exp, rhs.sq_err_exp)
        sq_val = math.fsum([
            math.ldexp(lhs.sq_err_scaled, 2 * (lhs.sq_err_exp - sq_exp)),
            math.ldexp(rhs.sq_err_scaled, 2 * (rhs.sq_err_exp - sq_exp)),
        ])

        return MoldReductionPacket(
            profile_id=lhs.profile_id,
            batch_lots=tuple(sorted(set(lhs.batch_lots) | set(rhs.batch_lots))),
            valid_rows=lhs.valid_rows + rhs.valid_rows,
            weight_total=math.fsum([lhs.weight_total, rhs.weight_total]),
            axis_blocks=(merged_axes[0], merged_axes[1], merged_axes[2]),
            rate_block=merged_rate,
            grad_exp=g_exp,
            grad_num_scaled=(g_vec[0], g_vec[1], g_vec[2]),
            offset_grad_num=g_off,
            sq_err_exp=sq_exp,
            sq_err_scaled=sq_val,
        )

    def materialize(self, pkt: MoldReductionPacket) -> MoldAggregateReport:
        if pkt.is_blank():
            return MoldAggregateReport(
                profile_id=pkt.profile_id,
                batch_lots=(),
                valid_rows=0,
                weight_total=0.0,
                feat_means=(0.0, 0.0, 0.0),
                feat_variances=(0.0, 0.0, 0.0),
                rate_mean=0.0,
                rate_variance=0.0,
                grad_coeffs=(0.0, 0.0, 0.0),
                grad_offset=0.0,
                weighted_mse=0.0,
                packet=pkt,
            )

        means: list[float] = []
        variances: list[float] = []
        for blk in pkt.axis_blocks:
            mu, var = self._finalize_block(blk)
            means.append(mu)
            variances.append(var)
        r_mu, r_var = self._finalize_block(pkt.rate_block)

        w = pkt.weight_total
        grad_c = tuple(self._safe_ldexp(pkt.grad_num_scaled[i] / w, pkt.grad_exp) for i in range(3))
        grad_o = self._safe_ldexp(pkt.offset_grad_num / w, pkt.grad_exp)
        mse = max(0.0, self._safe_ldexp(pkt.sq_err_scaled / w, 2 * pkt.sq_err_exp))

        return MoldAggregateReport(
            profile_id=pkt.profile_id,
            batch_lots=pkt.batch_lots,
            valid_rows=pkt.valid_rows,
            weight_total=w,
            feat_means=(means[0], means[1], means[2]),
            feat_variances=(variances[0], variances[1], variances[2]),
            rate_mean=r_mu,
            rate_variance=r_var,
            grad_coeffs=(grad_c[0], grad_c[1], grad_c[2]),
            grad_offset=grad_o,
            weighted_mse=mse,
            packet=pkt,
        )

    @staticmethod
    def _build_axis_block(vals: Sequence[float], weights: Sequence[float], w_total: float) -> ScaledMomentBlock:
        anchor = min(vals)
        diffs = [math.fsum([v, -anchor]) for v in vals]
        max_d = max((abs(d) for d in diffs), default=0.0)
        scale_exp = math.frexp(max_d)[1] if max_d > 0.0 else 0
        m1_s = math.fsum(w * math.ldexp(d, -scale_exp) for w, d in zip(weights, diffs))
        m2_s = math.fsum(w * (math.ldexp(d, -scale_exp) ** 2) for w, d in zip(weights, diffs))
        return ScaledMomentBlock(w_total, anchor, scale_exp, m1_s, m2_s)

    @staticmethod
    def _merge_blocks(a: ScaledMomentBlock, b: ScaledMomentBlock) -> ScaledMomentBlock:
        if a.weight_sum <= 0.0:
            return b
        if b.weight_sum <= 0.0:
            return a
        new_anchor = a.anchor if a.anchor <= b.anchor else b.anchor
        da = math.fsum([a.anchor, -new_anchor])
        db = math.fsum([b.anchor, -new_anchor])
        shift_mag = max(abs(da), abs(db))
        shift_exp = math.frexp(shift_mag)[1] if shift_mag > 0.0 else -1024
        new_exp = max(a.scale_exp, b.scale_exp, shift_exp)

        da_s = math.ldexp(da, -new_exp)
        db_s = math.ldexp(db, -new_exp)
        m1_a = math.ldexp(a.m1_scaled, a.scale_exp - new_exp)
        m1_b = math.ldexp(b.m1_scaled, b.scale_exp - new_exp)
        m2_a = math.ldexp(a.m2_scaled, 2 * (a.scale_exp - new_exp))
        m2_b = math.ldexp(b.m2_scaled, 2 * (b.scale_exp - new_exp))

        m1_new = math.fsum([m1_a, m1_b, a.weight_sum * da_s, b.weight_sum * db_s])
        m2_new = math.fsum([
            m2_a,
            m2_b,
            2.0 * da_s * m1_a,
            2.0 * db_s * m1_b,
            a.weight_sum * da_s * da_s,
            b.weight_sum * db_s * db_s,
        ])
        return ScaledMomentBlock(
            weight_sum=math.fsum([a.weight_sum, b.weight_sum]),
            anchor=new_anchor,
            scale_exp=new_exp,
            m1_scaled=m1_new,
            m2_scaled=m2_new,
        )

    @classmethod
    def _finalize_block(cls, blk: ScaledMomentBlock) -> tuple[float, float]:
        if blk.weight_sum <= 0.0:
            return 0.0, 0.0
        mean_s = blk.m1_scaled / blk.weight_sum
        var_s = max(0.0, (blk.m2_scaled / blk.weight_sum) - (mean_s * mean_s))
        mean = math.fsum([blk.anchor, cls._safe_ldexp(mean_s, blk.scale_exp)])
        var = cls._safe_ldexp(var_s, 2 * blk.scale_exp)
        return mean, var

    @staticmethod
    def _scale_fsum_vectors(vectors: Sequence[Sequence[float]]) -> tuple[int, tuple[float, ...]]:
        peak = max((abs(v) for vec in vectors for v in vec if math.isfinite(v)), default=0.0)
        exp = math.frexp(peak)[1] if peak > 0.0 else 0
        sums = tuple(math.fsum(math.ldexp(v, -exp) for v in vec) for vec in vectors)
        return exp, sums

    @staticmethod
    def _scale_weighted_squares(pairs: Sequence[tuple[float, float]]) -> tuple[int, float]:
        peak = max((abs(err) for _, err in pairs if math.isfinite(err)), default=0.0)
        exp = math.frexp(peak)[1] if peak > 0.0 else 0
        val = math.fsum(w * (math.ldexp(err, -exp) ** 2) for w, err in pairs)
        return exp, val

    @staticmethod
    def _safe_ldexp(mantissa: float, exp: int) -> float:
        if mantissa == 0.0:
            return 0.0
        if exp > 1020:
            return math.copysign(1e300, mantissa)
        if exp < -1020:
            return 0.0
        val = math.ldexp(mantissa, exp)
        return val if math.isfinite(val) else 0.0

    @staticmethod
    def _blank_packet(profile_id: str) -> MoldReductionPacket:
        zero_blk = ScaledMomentBlock(0.0, 0.0, 0, 0.0, 0.0)
        return MoldReductionPacket(
            profile_id=profile_id,
            batch_lots=(),
            valid_rows=0,
            weight_total=0.0,
            axis_blocks=(zero_blk, zero_blk, zero_blk),
            rate_block=zero_blk,
            grad_exp=0,
            grad_num_scaled=(0.0, 0.0, 0.0),
            offset_grad_num=0.0,
            sq_err_exp=0,
            sq_err_scaled=0.0,
        )
