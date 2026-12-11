from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from slipcast_sync.cast_accum.service import CastAccumController
from slipcast_sync.crack_gate.service import CrackGateArbiter
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, OptimisticLockError
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.mold_combine.service import MoldCombineService
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.slurry_intake.service import SlurryIntakeGateway
from slipcast_sync.viscosity_norm.service import ViscosityNormEngine
from slipcast_sync.wall_audit.contracts import (
    AuditReplayReport,
    InvarianceAuditResult,
    ThroughputStats,
    WallThicknessReconciliation,
)


class WallAuditService:
    """Reconciles wall-thickness absorption rates, replays 5-mode invariance, and benchmarks O(N)."""

    def __init__(
        self,
        store: KilnCheckpointStore,
        intake: SlurryIntakeGateway | None = None,
        norm: ViscosityNormEngine | None = None,
        combiner: MoldCombineService | None = None,
        accum: CastAccumController | None = None,
        gate: CrackGateArbiter | None = None,
    ) -> None:
        self._store = store
        self._intake = intake or SlurryIntakeGateway(store)
        self._norm = norm or ViscosityNormEngine(store)
        self._combiner = combiner or MoldCombineService()
        self._accum = accum or CastAccumController(store, self._combiner)
        self._gate = gate or CrackGateArbiter(store)

    def _execute_sliced(
        self,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        chunk_size: int,
        profile_id: str,
        lot_gains: dict[str, float],
    ) -> tuple[tuple[float, float, float], float, tuple[float, float, float], tuple[float, float, float]]:
        cal = self._store.fetch_profile(profile_id)
        buf = self._accum.open_buffer(profile_id)
        for chunk in self._intake.slice_batches(readings, chunk_size):
            env = self._intake.filter_and_mask(chunk, window, profile_id=profile_id)
            scaled = self._norm.scale_envelope(env, profile_id=profile_id)
            pkt = self._combiner.pack_chunk(
                scaled.frames,
                coeffs=buf.anchor_coeffs,
                offset=buf.anchor_offset,
                profile_id=profile_id,
                lot_gains=lot_gains,
            )
            buf = self._accum.push_packet(buf, pkt)
        outcome = self._accum.settle(buf, profile=cal)
        agg = self._combiner.materialize(buf.merged_packet) if buf.merged_packet else None
        means = agg.feat_means if agg else (0.0, 0.0, 0.0)
        variances = agg.feat_variances if agg else (0.0, 0.0, 0.0)
        return outcome.next_coeffs, outcome.next_offset, means, variances

    def check_five_mode_invariance(
        self,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        profile_id: str | None = None,
        tol: float = 1e-12,
    ) -> InvarianceAuditResult:
        pid = profile_id or self._store.active_profile().profile_id
        cal = self._store.fetch_profile(pid)
        head = self._store.head_snapshot(pid)
        full_env = self._intake.filter_and_mask(readings, window, profile_id=pid)
        full_scaled = self._norm.scale_envelope(full_env, profile_id=pid)
        gate_sum = self._gate.adjudicate(
            full_scaled.frames,
            coeffs=head.coeffs,
            offset=head.offset,
            profile=cal,
            record_events=False,
        )
        gains = gate_sum.lot_gains

        shuffler = random.Random(13082026)
        permuted = list(readings)
        shuffler.shuffle(permuted)
        padded = self._intake.append_empty_molds(readings, pad_count=5, stamp_sec=window.cutoff_start)

        runs = {
            "single": self._execute_sliced(readings, window, 1, pid, gains),
            "micro": self._execute_sliced(readings, window, 3, pid, gains),
            "full": self._execute_sliced(readings, window, max(1, len(readings)), pid, gains),
            "shuffled": self._execute_sliced(permuted, window, 2, pid, gains),
            "padded": self._execute_sliced(padded, window, 4, pid, gains),
        }
        ref_c, ref_o, ref_m, ref_v = runs["full"]
        dc = do = dm = dv = 0.0
        for c, o, m, v in runs.values():
            dc = max(dc, *(abs(c[i] - ref_c[i]) for i in range(3)))
            do = max(do, abs(o - ref_o))
            dm = max(dm, *(abs(m[i] - ref_m[i]) for i in range(3)))
            dv = max(dv, *(abs(v[i] - ref_v[i]) for i in range(3)))

        return InvarianceAuditResult(
            profile_id=pid,
            modes=tuple(runs.keys()),
            max_coeff_delta=dc,
            max_offset_delta=do,
            max_mean_delta=dm,
            max_var_delta=dv,
            invariant=max(dc, do, dm, dv) <= tol,
            baseline_coeffs=ref_c,
            baseline_offset=ref_o,
        )

    def reconcile(
        self,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        profile_id: str | None = None,
    ) -> WallThicknessReconciliation:
        pid = profile_id or self._store.active_profile().profile_id
        cal = self._store.fetch_profile(pid)
        head = self._store.head_snapshot(pid)
        env = self._intake.filter_and_mask(readings, window, profile_id=pid)
        scaled = self._norm.scale_envelope(env, profile_id=pid)
        gate_sum = self._gate.adjudicate(scaled.frames, head.coeffs, head.offset, profile=cal, record_events=False)
        before_agg = self._combiner.reduce_frames(
            scaled.frames, head.coeffs, head.offset, pid, lot_gains=gate_sum.lot_gains
        )
        buf = self._accum.push_packet(self._accum.open_buffer(pid), before_agg.packet)
        step = self._accum.settle(buf, profile=cal)
        after_agg = self._combiner.reduce_frames(
            scaled.frames, step.next_coeffs, step.next_offset, pid, lot_gains=gate_sum.lot_gains
        )
        inv = self.check_five_mode_invariance(readings, window, profile_id=pid)
        gap = max(inv.max_coeff_delta, inv.max_offset_delta, inv.max_mean_delta, inv.max_var_delta)
        return WallThicknessReconciliation(
            profile_id=pid,
            valid_rows=before_agg.valid_rows,
            before_mse=before_agg.weighted_mse,
            after_mse=after_agg.weighted_mse,
            mean_absorption_rate=before_agg.rate_mean,
            rate_variance=before_agg.rate_variance,
            isolated_lots=gate_sum.isolated_lots,
            yield_safety_ok=gate_sum.yield_safety_ok,
            invariant=inv.invariant,
            max_invariance_gap=gap,
        )

    def replay_fault_scenarios(
        self,
        readings: Sequence[StationReading],
        window: CutoffWindow,
    ) -> AuditReplayReport:
        inv = self.check_five_mode_invariance(readings, window)
        mode_gap = max(inv.max_coeff_delta, inv.max_offset_delta, inv.max_mean_delta, inv.max_var_delta)

        sandbox = KilnCheckpointStore(":memory:")
        try:
            probe_cal = CalibrationProfile(
                profile_id="cal-probe-1",
                rev_seq=1,
                gravity_base=0.0,
                thixotropy_base=0.0,
                pressure_base=0.0,
                channel_spans=(1.0, 1.0, 1.0),
            )
            sandbox.publish_profile(probe_cal)
            sb_in = SlurryIntakeGateway(sandbox)
            sb_nm = ViscosityNormEngine(sandbox)

            # 1e9 + delta variance invariance check
            off_readings = [
                StationReading(
                    reading_key=f"OFF-{k}",
                    bench_id="B1",
                    mold_slot=f"C{k}",
                    epoch_sec=window.cutoff_start + k,
                    specific_gravity=1e9 + float(k + 1),
                    thixotropy_idx=1e9 + float(k + 1) * 2.0,
                    injection_bar=16.0,
                    absorption_rate=1.8 + 0.05 * k,
                    batch_lot="lot-off",
                )
                for k in range(4)
            ]
            env = sb_in.filter_and_mask(off_readings, window, profile_id="cal-probe-1")
            sc = sb_nm.scale_envelope(env, profile_id="cal-probe-1")
            agg = self._combiner.reduce_frames(sc.frames, (0.0, 0.0, 0.0), 1.8, "cal-probe-1")
            var_gap = abs(agg.feat_variances[0] - 1.25)

            # 1e120 / 1e-120 norm clipping guard
            bounded, _, eff_norm, clipped = CastAccumController.bound_norm(
                (1e120, -2e120, 2e120, 1e-120),
                radius=1.8,
            )
            exp_safe = clipped and all(math.isfinite(x) for x in bounded) and abs(eff_norm - 1.8) < 1e-9

            # Optimistic lock rejection check
            lock_guarded = False
            try:
                sandbox.publish_profile(
                    CalibrationProfile("cal-probe-2", 2, 1.8, 1.4, 16.0, (0.1, 0.3, 4.0)),
                    expected_rev=99,
                )
            except OptimisticLockError:
                lock_guarded = True

            # Rollback dirty-state verification
            head0 = sandbox.head_snapshot("cal-probe-1")
            snap1 = sandbox.commit_snapshot(
                submit_id="sb-1",
                profile_id="cal-probe-1",
                expected_prior_id=head0.snapshot_id,
                batch_lots=("lot-clean",),
                coeffs=(0.25, -0.12, 0.30),
                offset=1.88,
                decay_step=1,
                rows_ingested=4,
                content_hash=sandbox.hash_canonical({"step": 1}),
                response_body={"ok": True},
            )
            sandbox.commit_snapshot(
                submit_id="sb-2",
                profile_id="cal-probe-1",
                expected_prior_id=snap1.snapshot_id,
                batch_lots=("lot-crack-late",),
                coeffs=(0.95, 0.95, 0.95),
                offset=4.5,
                decay_step=2,
                rows_ingested=8,
                content_hash=sandbox.hash_canonical({"step": 2}),
                response_body={"ok": True},
            )
            rb = sandbox.rollback_lot("lot-crack-late", reason="fault-replay", profile_id="cal-probe-1")
            rb_ok = rb.active_snapshot.snapshot_id == snap1.snapshot_id and rb.active_snapshot.coeffs == snap1.coeffs
        finally:
            sandbox.shutdown()

        all_ok = inv.invariant and var_gap < 1e-12 and exp_safe and lock_guarded and rb_ok
        return AuditReplayReport(
            five_mode_invariant=inv.invariant,
            max_mode_gap=mode_gap,
            huge_offset_var_gap=var_gap,
            extreme_exp_safe=exp_safe,
            optimistic_lock_guarded=lock_guarded,
            rollback_verified=rb_ok,
            ok=all_ok,
        )

    def benchmark(self, items: int = 1600, batches: int = 16) -> ThroughputStats:
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive integers")
        pid = self._store.active_profile().profile_id
        window = CutoffWindow(cutoff_start=1765300000, cutoff_end=1765399999)
        stream = [
            StationReading(
                reading_key=f"BM-{idx:06d}",
                bench_id=f"B{(idx % 6) + 1:02d}",
                mold_slot=f"C{(idx % 12) + 1:02d}",
                epoch_sec=1765300000 + idx,
                specific_gravity=1.82 + ((idx % 9) - 4) * 0.012,
                thixotropy_idx=1.45 + ((idx % 7) - 3) * 0.025,
                injection_bar=16.5 + (idx % 5) * 1.1,
                absorption_rate=1.88 + ((idx % 11) - 5) * 0.03,
                slot_empty=(idx % 23 == 0),
                batch_lot=f"lot-{(idx % batches):02d}",
            )
            for idx in range(items)
        ]
        chunk_sz = max(1, (items + batches - 1) // batches)
        chunks = self._intake.slice_batches(stream, chunk_sz)

        tracemalloc.start()
        started = time.perf_counter()
        chunk_times: list[float] = []
        buf = self._accum.open_buffer(pid)
        for chunk in chunks:
            c0 = time.perf_counter()
            env = self._intake.filter_and_mask(chunk, window, profile_id=pid)
            sc = self._norm.scale_envelope(env, profile_id=pid)
            pkt = self._combiner.pack_chunk(sc.frames, buf.anchor_coeffs, buf.anchor_offset, pid)
            buf = self._accum.push_packet(buf, pkt)
            chunk_times.append((time.perf_counter() - c0) * 1000.0)
        _ = self._accum.settle(buf)
        total_ms = (time.perf_counter() - started) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ordered_t = sorted(chunk_times)
        p95_pos = min(len(ordered_t) - 1, int(math.ceil(0.95 * len(ordered_t))) - 1)
        rate = items / (total_ms / 1000.0) if total_ms > 0 else 0.0
        return ThroughputStats(
            items=items,
            batches=len(chunks),
            duration_ms=round(total_ms, 3),
            items_per_sec=round(rate, 1),
            p95_chunk_ms=round(ordered_t[p95_pos], 3),
            peak_mem_kb=round(peak_bytes / 1024.0, 2),
        )
