from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class InvarianceAuditResult:
    profile_id: str
    modes: tuple[str, ...]
    max_coeff_delta: float
    max_offset_delta: float
    max_mean_delta: float
    max_var_delta: float
    invariant: bool
    baseline_coeffs: tuple[float, float, float]
    baseline_offset: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "modes": list(self.modes),
            "max_coeff_delta": self.max_coeff_delta,
            "max_offset_delta": self.max_offset_delta,
            "max_mean_delta": self.max_mean_delta,
            "max_var_delta": self.max_var_delta,
            "invariant": self.invariant,
            "baseline_coeffs": list(self.baseline_coeffs),
            "baseline_offset": self.baseline_offset,
        }


@dataclass(frozen=True, slots=True)
class WallThicknessReconciliation:
    profile_id: str
    valid_rows: int
    before_mse: float
    after_mse: float
    mean_absorption_rate: float
    rate_variance: float
    isolated_lots: tuple[str, ...]
    yield_safety_ok: bool
    invariant: bool
    max_invariance_gap: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "valid_rows": self.valid_rows,
            "before_mse": self.before_mse,
            "after_mse": self.after_mse,
            "mean_absorption_rate": self.mean_absorption_rate,
            "rate_variance": self.rate_variance,
            "isolated_lots": list(self.isolated_lots),
            "yield_safety_ok": self.yield_safety_ok,
            "invariant": self.invariant,
            "max_invariance_gap": self.max_invariance_gap,
        }


@dataclass(frozen=True, slots=True)
class ThroughputStats:
    items: int
    batches: int
    duration_ms: float
    items_per_sec: float
    p95_chunk_ms: float
    peak_mem_kb: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "duration_ms": self.duration_ms,
            "items_per_sec": self.items_per_sec,
            "p95_chunk_ms": self.p95_chunk_ms,
            "peak_mem_kb": self.peak_mem_kb,
        }


@dataclass(frozen=True, slots=True)
class AuditReplayReport:
    five_mode_invariant: bool
    max_mode_gap: float
    huge_offset_var_gap: float
    extreme_exp_safe: bool
    optimistic_lock_guarded: bool
    rollback_verified: bool
    ok: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "five_mode_invariant": self.five_mode_invariant,
            "max_mode_gap": self.max_mode_gap,
            "huge_offset_var_gap": self.huge_offset_var_gap,
            "extreme_exp_safe": self.extreme_exp_safe,
            "optimistic_lock_guarded": self.optimistic_lock_guarded,
            "rollback_verified": self.rollback_verified,
            "ok": self.ok,
        }
