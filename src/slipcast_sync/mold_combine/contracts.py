from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ScaledMomentBlock:
    """Binary-exponent-scaled centered moment accumulator safe across 1e-120..1e120."""

    weight_sum: float
    anchor: float
    scale_exp: int
    m1_scaled: float
    m2_scaled: float


@dataclass(frozen=True, slots=True)
class MoldReductionPacket:
    profile_id: str
    batch_lots: tuple[str, ...]
    valid_rows: int
    weight_total: float
    axis_blocks: tuple[ScaledMomentBlock, ScaledMomentBlock, ScaledMomentBlock]
    rate_block: ScaledMomentBlock
    grad_exp: int
    grad_num_scaled: tuple[float, float, float]
    offset_grad_num: float
    sq_err_exp: int
    sq_err_scaled: float

    def is_blank(self) -> bool:
        return self.valid_rows == 0 or self.weight_total <= 0.0


@dataclass(frozen=True, slots=True)
class MoldAggregateReport:
    profile_id: str
    batch_lots: tuple[str, ...]
    valid_rows: int
    weight_total: float
    feat_means: tuple[float, float, float]
    feat_variances: tuple[float, float, float]
    rate_mean: float
    rate_variance: float
    grad_coeffs: tuple[float, float, float]
    grad_offset: float
    weighted_mse: float
    packet: MoldReductionPacket

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "batch_lots": list(self.batch_lots),
            "valid_rows": self.valid_rows,
            "weight_total": self.weight_total,
            "feat_means": list(self.feat_means),
            "feat_variances": list(self.feat_variances),
            "rate_mean": self.rate_mean,
            "rate_variance": self.rate_variance,
            "grad_coeffs": list(self.grad_coeffs),
            "grad_offset": self.grad_offset,
            "weighted_mse": self.weighted_mse,
        }
