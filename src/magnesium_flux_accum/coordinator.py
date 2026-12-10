"""Top-level pipeline coordinator propagating epoch state across all 8 domain modules."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

from .alloy_equiv_probe import AlloyEquivProbeService, generate_synthetic_taps
from .crucible_tap_intake import CrucibleTapIntakeService, CrucibleTapRecord
from .dosing_advice_gate import (
    DosingAdvice,
    DosingAdviceGateService,
    DosingAdvicePolicy,
)
from .dross_assay_scaler import AssayScalerStats, DrossAssayScalerService
from .hearth_shard_merge import HearthShardAccumulator, HearthShardMergeService
from .oxide_burst_gate import OxideBurstGateService
from .refining_grad_step import (
    DEFAULT_FLUX_WEIGHTS,
    RefiningFluxState,
    RefiningGradStepService,
)
from .smelt_epoch_db import SmeltEpochDbService, SmeltEpochRule

_MAX_RETRACTABLE_HISTORY = 128


@dataclass
class _EpochRuntime:
    """Mutable per-epoch reduction state rebuilt identically after a restart replay."""

    grad_state: RefiningFluxState
    hearth_accs: dict[str, HearthShardAccumulator] = field(default_factory=dict)
    global_stats: AssayScalerStats | None = None
    latest_watermark_ms: int = 0
    isolated_hearths: tuple[str, ...] = ()
    last_digest: str = ""


class SmeltingCoordinator:
    """Thread-safe orchestrator for magnesium refining tap alignment and epoch lifecycle."""

    def __init__(self, db_path: str = ":memory:", advice_policy: DosingAdvicePolicy | None = None) -> None:
        self._lock = threading.RLock()
        self.db = SmeltEpochDbService(db_path=db_path)
        self.intake = CrucibleTapIntakeService()
        self.scaler = DrossAssayScalerService()
        self.gate = OxideBurstGateService()
        self.merge = HearthShardMergeService()
        self.grad = RefiningGradStepService()
        self.probe = AlloyEquivProbeService()
        self.advice_gate = DosingAdviceGateService()
        self.advice_policy = advice_policy or DosingAdvicePolicy()

        self._runtimes: dict[int, _EpochRuntime] = {}
        self._commit_shards: OrderedDict[str, dict[str, HearthShardAccumulator]] = OrderedDict()
        self._known_taps: dict[int, set[str]] = {}
        self._replay_journal_on_startup()

    # ------------------------------------------------------------------ runtime
    def _runtime_for(self, rule: SmeltEpochRule) -> _EpochRuntime:
        runtime = self._runtimes.get(rule.epoch_version)
        if runtime is None:
            runtime = _EpochRuntime(grad_state=self.grad.initial_state(rule))
            self._runtimes[rule.epoch_version] = runtime
        return runtime

    def _sync_epoch_isolation(self, runtime: _EpochRuntime, rule: SmeltEpochRule) -> bool:
        isolated_state, changed = self.grad.isolate_if_epoch_changed(runtime.grad_state, rule)
        if changed:
            # Drop every cached reduction artifact bound to the stale activation.
            runtime.grad_state = isolated_state
            runtime.hearth_accs = {}
            runtime.global_stats = None
            runtime.isolated_hearths = ()
            runtime.last_digest = ""
        return changed

    def _activate_fresh_runtime(self, rule: SmeltEpochRule) -> _EpochRuntime:
        """Bind a clean runtime to the freshly activated rule (epoch switch / rollback)."""
        runtime = _EpochRuntime(grad_state=self.grad.initial_state(rule))
        self._runtimes[rule.epoch_version] = runtime
        self._commit_shards.clear()
        return runtime

    def _replay_journal_on_startup(self) -> None:
        """Rebuild every per-epoch runtime from the durable journal after a restart."""
        journal = self.db.fetch_journal()
        if not journal:
            return
        for entry in journal:
            if entry["status"] == "RETRACTED":
                continue
            rule = self.db.get_rule(entry["epoch_version"])
            runtime = self._runtime_for(rule)
            self._sync_epoch_isolation(runtime, rule)
            records = self.intake.parse_payload_records(entry["active_records"])
            self._known_taps.setdefault(rule.epoch_version, set()).update(r.tap_id for r in records)
            self._apply_batch(
                runtime=runtime,
                rule=rule,
                commit_key=entry["commit_key"],
                active_records=tuple(records),
                watermark_ms=entry["watermark_ms"],
                exclude_isolated=entry["exclude_isolated"],
                persist_journal=False,
            )

    # --------------------------------------------------------------- processing
    def _apply_batch(
        self,
        runtime: _EpochRuntime,
        rule: SmeltEpochRule,
        commit_key: str,
        active_records: Sequence[CrucibleTapRecord],
        watermark_ms: int,
        exclude_isolated: bool,
        persist_journal: bool,
    ) -> tuple[dict[str, HearthShardAccumulator], Any, Any]:
        """Fold one canonical active record set into the epoch runtime state."""
        self._sync_epoch_isolation(runtime, rule)

        chunk_stats = self.scaler.fit_stats(active_records)
        if runtime.global_stats is None or runtime.global_stats.sample_count == 0:
            runtime.global_stats = chunk_stats
        elif chunk_stats.sample_count > 0:
            runtime.global_stats = self.scaler.merge_stats(runtime.global_stats, chunk_stats)

        verdict = self.gate.evaluate_batch(active_records, rule)
        batch_shards = self.merge.build_hearth_accumulators(
            active_records, verdict, exclude_isolated=exclude_isolated
        )
        runtime.hearth_accs = self.merge.merge_shard_maps(
            [runtime.hearth_accs, batch_shards],
            epoch_version=rule.epoch_version,
        )
        summary = self.merge.summarize(
            runtime.hearth_accs,
            epoch_version=rule.epoch_version,
            scaler_stats=runtime.global_stats,
        )
        step_outcome = self.grad.apply_merged_summary(
            state=runtime.grad_state,
            summary=summary,
            rule=rule,
            effective_decay_scale=verdict.adaptive_decay_hint,
        )
        runtime.grad_state = step_outcome.state
        runtime.latest_watermark_ms = max(runtime.latest_watermark_ms, watermark_ms)
        runtime.isolated_hearths = verdict.isolated_hearths
        runtime.last_digest = summary.merged_digest

        self._commit_shards[commit_key] = batch_shards
        while len(self._commit_shards) > _MAX_RETRACTABLE_HISTORY:
            self._commit_shards.popitem(last=False)

        if persist_journal:
            self.db.append_journal(
                commit_key=commit_key,
                epoch_version=rule.epoch_version,
                watermark_ms=watermark_ms,
                exclude_isolated=exclude_isolated,
                active_records=[rec.to_dict() for rec in active_records],
                scaler_stats=runtime.global_stats.to_dict() if runtime.global_stats else {},
            )
            for hearth_id, acc in sorted(batch_shards.items()):
                self.db.save_hearth_snapshot(
                    epoch_version=rule.epoch_version,
                    hearth_id=hearth_id,
                    sample_count=acc.sample_count,
                    grad_vector=self._hearth_advice_grad(rule, runtime, hearth_id),
                    digest=acc.digest,
                )
        return batch_shards, verdict, step_outcome

    def _hearth_advice_grad(
        self, rule: SmeltEpochRule, runtime: _EpochRuntime, hearth_id: str
    ) -> tuple[float, float, float]:
        """Per-hearth standardized gradient under the current global assay moments."""
        acc = runtime.hearth_accs.get(hearth_id)
        if acc is None or acc.weight_sum <= 0 or runtime.global_stats is None:
            return (0.0, 0.0, 0.0)
        single = self.merge.summarize(
            {hearth_id: acc},
            epoch_version=rule.epoch_version,
            scaler_stats=runtime.global_stats,
        )
        return single.mean_grad

    def submit_tap_batch(
        self,
        commit_key: str,
        records: Sequence[CrucibleTapRecord],
        watermark_ms: int,
        exclude_isolated: bool = False,
    ) -> dict[str, Any]:
        """Ingest, dedupe, reduce, step, and checkpoint one batch idempotently."""
        with self._lock:
            existing = self.db.get_commit(commit_key)
            if existing is not None:
                replayed = dict(existing.response_payload)
                replayed["idempotent_replay"] = True
                return replayed

            active_rule = self.db.get_active_rule()
            runtime = self._runtime_for(active_rule)

            intake_res = self.intake.ingest_batch(records, watermark_ms)
            candidate_ids = [rec.tap_id for rec in intake_res.active_records]
            accepted_ids, duplicate_ids = self.db.register_tap_ids(
                active_rule.epoch_version, candidate_ids, commit_key
            )
            known = self._known_taps.setdefault(active_rule.epoch_version, set())
            known.update(accepted_ids)
            accepted_set = set(accepted_ids)
            canonical_active = tuple(
                rec for rec in intake_res.active_records if rec.tap_id in accepted_set
            )

            if canonical_active:
                batch_shards, verdict, step_outcome = self._apply_batch(
                    runtime=runtime,
                    rule=active_rule,
                    commit_key=commit_key,
                    active_records=canonical_active,
                    watermark_ms=watermark_ms,
                    exclude_isolated=exclude_isolated,
                    persist_journal=True,
                )
                summary = self.merge.summarize(
                    runtime.hearth_accs,
                    epoch_version=active_rule.epoch_version,
                    scaler_stats=runtime.global_stats,
                )
            else:
                batch_shards, verdict, step_outcome = {}, None, None
                summary = self.merge.summarize(
                    runtime.hearth_accs,
                    epoch_version=active_rule.epoch_version,
                    scaler_stats=runtime.global_stats,
                )

            payload: dict[str, Any] = {
                "commit_key": commit_key,
                "idempotent_replay": False,
                "epoch_version": active_rule.epoch_version,
                "watermark_ms": watermark_ms,
                "active_count": len(canonical_active),
                "masked_count": len(intake_res.masked_records),
                "future_quarantined_count": len(intake_res.future_quarantined),
                "duplicate_tap_dropped": len(duplicate_ids),
                "duplicate_tap_ids": list(duplicate_ids),
                "isolated_hearths": list(verdict.isolated_hearths) if verdict else [],
                "burst_detected": verdict.burst_detected if verdict else False,
                "scaler_stats": runtime.global_stats.to_dict() if runtime.global_stats else None,
                "grad_vector": list(summary.mean_grad),
                "flux_weights": list(runtime.grad_state.flux_weights),
                "was_clipped": step_outcome.was_clipped if step_outcome else False,
                "merged_digest": summary.merged_digest,
                "intake_digest": intake_res.intake_digest,
                "dosing_advice": self.evaluate_dosing_advice(
                    now_ms=watermark_ms
                ).to_dict(),
            }
            self.db.commit_batch(
                commit_key=commit_key,
                epoch_version=active_rule.epoch_version,
                watermark_ms=watermark_ms,
                active_count=len(canonical_active),
                digest=summary.merged_digest,
                response_payload=payload,
            )
            return payload

    def retract_committed_batch(
        self,
        commit_key: str,
        reason: str = "late_shard_retract",
    ) -> dict[str, Any]:
        """Idempotently retract a previously committed batch from active hearth accumulators."""
        with self._lock:
            active_rule = self.db.get_active_rule()
            runtime = self._runtime_for(active_rule)
            shards = self._commit_shards.get(commit_key)
            if not shards:
                marked = self.db.record_retraction(commit_key, reason=reason)
                if marked:
                    self.db.mark_journal_retracted(commit_key)
                return {
                    "commit_key": commit_key,
                    "retracted": marked,
                    "retracted_samples": 0,
                    "epoch_version": active_rule.epoch_version,
                    "merged_digest": runtime.last_digest,
                }

            retracted_total = 0
            any_applied = False
            for hearth_id, shard_acc in sorted(shards.items()):
                base_acc = runtime.hearth_accs.get(hearth_id)
                if base_acc is None or base_acc.epoch_version != shard_acc.epoch_version:
                    continue
                receipt = self.merge.retract_shard(
                    shard_id=f"{commit_key}:{hearth_id}",
                    base=base_acc,
                    late_shard=shard_acc,
                )
                if receipt.applied:
                    any_applied = True
                    retracted_total += receipt.retracted_samples
                    runtime.hearth_accs[hearth_id] = receipt.updated_accumulator

            self.db.record_retraction(commit_key, reason=reason)
            self.db.mark_journal_retracted(commit_key)
            summary = self.merge.summarize(
                runtime.hearth_accs,
                epoch_version=active_rule.epoch_version,
                scaler_stats=runtime.global_stats,
            )
            runtime.last_digest = summary.merged_digest
            return {
                "commit_key": commit_key,
                "retracted": any_applied,
                "retracted_samples": retracted_total,
                "epoch_version": active_rule.epoch_version,
                "remaining_samples": summary.total_count,
                "merged_digest": summary.merged_digest,
            }

    def publish_epoch(
        self,
        expected_version: int,
        flux_clip_norm: float,
        oxide_alert_ceiling: float,
        decay_factor: float,
        step_rate: float,
        weight_temp: float = 10.0,
        reason: str = "recipe_update",
    ) -> dict[str, Any]:
        """Publish a new refining rule epoch and isolate stale accumulators."""
        with self._lock:
            rule = self.db.publish_epoch(
                expected_version=expected_version,
                flux_clip_norm=flux_clip_norm,
                oxide_alert_ceiling=oxide_alert_ceiling,
                decay_factor=decay_factor,
                step_rate=step_rate,
                weight_temp=weight_temp,
                reason=reason,
            )
            runtime = self._activate_fresh_runtime(rule)
            self._sync_epoch_isolation(runtime, rule)
            return {
                "rule": rule.to_dict(),
                "accumulator_isolated": True,
                "state": runtime.grad_state.to_dict(),
            }

    def rollback_epoch(
        self,
        target_epoch: int,
        expected_version: int,
        reason: str = "operator_rollback",
    ) -> dict[str, Any]:
        """Rollback to target_epoch with optimistic locking and wipe stale accumulators."""
        with self._lock:
            rule = self.db.rollback_epoch(
                target_epoch=target_epoch,
                expected_version=expected_version,
                reason=reason,
            )
            runtime = self._activate_fresh_runtime(rule)
            self._sync_epoch_isolation(runtime, rule)
            return {
                "rule": rule.to_dict(),
                "accumulator_isolated": True,
                "state": runtime.grad_state.to_dict(),
            }

    # ----------------------------------------------------------------- advice
    def evaluate_dosing_advice(
        self,
        now_ms: int | None = None,
        policy: DosingAdvicePolicy | None = None,
    ) -> DosingAdvice:
        """Decide whether current assay coverage is sufficient to issue dosing advice."""
        with self._lock:
            rule = self.db.get_active_rule()
            runtime = self._runtime_for(rule)
            summary = self.merge.summarize(
                runtime.hearth_accs,
                epoch_version=rule.epoch_version,
                scaler_stats=runtime.global_stats,
            )
            hearth_counts = {
                hearth_id: acc.sample_count
                for hearth_id, acc in runtime.hearth_accs.items()
            }
            return self.advice_gate.evaluate(
                rule=rule,
                hearth_sample_counts=hearth_counts,
                set_level_grad=summary.mean_grad,
                policy=policy or self.advice_policy,
                now_ms=now_ms if now_ms is not None else runtime.latest_watermark_ms,
                # Fixed epoch base keeps the set-level advice independent of how the
                # samples were batched and of the streaming step trajectory.
                base_flux_ratio=DEFAULT_FLUX_WEIGHTS,
            )

    def get_state(self) -> dict[str, Any]:
        """Return active epoch rule, flux controller state, and hearth reduction snapshot."""
        with self._lock:
            rule = self.db.get_active_rule()
            runtime = self._runtime_for(rule)
            summary = self.merge.summarize(
                runtime.hearth_accs,
                epoch_version=rule.epoch_version,
                scaler_stats=runtime.global_stats,
            )
            return {
                "active_rule": rule.to_dict(),
                "latest_watermark_ms": runtime.latest_watermark_ms,
                "grad_state": runtime.grad_state.to_dict(),
                "merged_summary": summary.to_dict(),
                "isolated_hearths": list(runtime.isolated_hearths),
                "hearth_snapshots": {
                    hid: acc.to_dict() for hid, acc in sorted(runtime.hearth_accs.items())
                },
            }

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        """Return epoch history, commits/retractions, and persisted hearth checkpoints."""
        with self._lock:
            trail = self.db.fetch_audit_trail(limit=limit)
            return {
                "active_rule": trail.active_rule.to_dict(),
                "epoch_history": [e.to_dict() for e in trail.epoch_history],
                "commits": [c.to_dict() for c in trail.commits],
                "snapshots": [s.to_dict() for s in trail.snapshots],
            }

    def run_demo(self) -> dict[str, Any]:
        """Run an end-to-end synthetic magnesium refining batch alignment demo."""
        watermark_ms = 1_700_010_000_000
        records = generate_synthetic_taps(count=48, watermark_ms=watermark_ms, seed=9910)
        rule = self.db.get_active_rule()
        parity = self.probe.run_five_mode_parity(records, watermark_ms, rule)
        commit_res = self.submit_tap_batch("demo-batch-001", records, watermark_ms)
        advice = self.evaluate_dosing_advice(now_ms=watermark_ms)
        return {
            "service": "magnesium_flux_accum",
            "active_epoch": rule.epoch_version,
            "watermark_ms": watermark_ms,
            "parity": parity.to_dict(),
            "batch_result": {
                "active_count": commit_res["active_count"],
                "masked_count": commit_res["masked_count"],
                "future_quarantined_count": commit_res["future_quarantined_count"],
                "isolated_hearths": commit_res["isolated_hearths"],
                "grad_vector": commit_res["grad_vector"],
                "flux_weights": commit_res["flux_weights"],
                "checkpoint_digest": commit_res["merged_digest"],
            },
            "dosing_advice": advice.to_dict(),
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Verify five-mode parity, purge isolation, late retraction, and rollback isolation."""
        watermark_ms = 1_700_020_000_000
        base_records = generate_synthetic_taps(
            count=36,
            watermark_ms=watermark_ms,
            seed=9910,
            include_purge_pads=6,
            include_future=3,
        )
        rule_v1 = self.db.get_active_rule()
        parity = self.probe.run_five_mode_parity(base_records, watermark_ms, rule_v1)

        clean_records = [r for r in base_records if not r.is_purge_pad and r.sample_ts_ms <= watermark_ms]
        shard_a = clean_records[:24]
        shard_b = clean_records[24:]

        res_a = self.submit_tap_batch("replay-shard-a", shard_a, watermark_ms)
        digest_after_a = res_a["merged_digest"]
        replay_a = self.submit_tap_batch("replay-shard-a", shard_a, watermark_ms)
        self.submit_tap_batch("replay-shard-b", shard_b, watermark_ms)
        retract_res = self.retract_committed_batch("replay-shard-b", reason="late_slag_fault")
        retraction_exact = retract_res["merged_digest"] == digest_after_a

        self.publish_epoch(
            expected_version=rule_v1.epoch_version,
            flux_clip_norm=1.8,
            oxide_alert_ceiling=35.0,
            decay_factor=0.75,
            step_rate=0.05,
            reason="fault_replay_upgrade",
        )
        rollback_res = self.rollback_epoch(
            target_epoch=rule_v1.epoch_version,
            expected_version=rule_v1.epoch_version + 1,
            reason="fault_replay_rollback",
        )
        rollback_isolated = (
            rollback_res["accumulator_isolated"]
            and rollback_res["state"]["step_index"] == 0
            and rollback_res["state"]["accumulated_samples"] == 0
        )

        all_passed = (
            parity.passed
            and bool(replay_a["idempotent_replay"])
            and retraction_exact
            and rollback_isolated
        )
        return {
            "passed": all_passed,
            "five_mode_parity": parity.to_dict(),
            "idempotent_replay_verified": bool(replay_a["idempotent_replay"]),
            "late_retraction_exact": retraction_exact,
            "rollback_accumulator_isolated": rollback_isolated,
            "digest_after_a": digest_after_a,
            "digest_after_retract": retract_res["merged_digest"],
        }

    def close(self) -> None:
        """Close underlying database resources."""
        self.db.close()
