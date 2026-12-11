from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from slipcast_sync.mold_combine.contracts import MoldReductionPacket


class ProfileDriftError(ValueError):
    """Raised when an incoming gradient packet belongs to a different calibration profile."""


@dataclass(frozen=True, slots=True)
class CastGradientBuffer:
    profile_id: str
    rev_seq: int
    anchor_coeffs: tuple[float, float, float]
    anchor_offset: float
    decay_step: int
    micro_chunks: int
    merged_packet: MoldReductionPacket | None

    def row_count(self) -> int:
        return 0 if self.merged_packet is None else self.merged_packet.valid_rows

    def summary(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "rev_seq": self.rev_seq,
            "decay_step": self.decay_step,
            "micro_chunks": self.micro_chunks,
            "row_count": self.row_count(),
        }


@dataclass(frozen=True, slots=True)
class CastStepOutcome:
    profile_id: str
    rev_seq: int
    prior_coeffs: tuple[float, float, float]
    prior_offset: float
    next_coeffs: tuple[float, float, float]
    next_offset: float
    effective_eta: float
    next_decay_step: int
    unclipped_norm: float
    clipped_norm: float
    clipped: bool
    valid_rows: int
    weight_total: float
    weighted_mse: float
    batch_lots: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "rev_seq": self.rev_seq,
            "prior_coeffs": list(self.prior_coeffs),
            "prior_offset": self.prior_offset,
            "next_coeffs": list(self.next_coeffs),
            "next_offset": self.next_offset,
            "effective_eta": self.effective_eta,
            "next_decay_step": self.next_decay_step,
            "unclipped_norm": self.unclipped_norm,
            "clipped_norm": self.clipped_norm,
            "clipped": self.clipped,
            "valid_rows": self.valid_rows,
            "weight_total": self.weight_total,
            "weighted_mse": self.weighted_mse,
            "batch_lots": list(self.batch_lots),
        }
