"""Public facade deciding when partial assay coverage may drive flux dosing advice.

The gate answers the operational tension between waiting for every assay (which delays
slag removal) and emitting advice too early (which makes the ratio volatile). It never
consumes purge pads or out-of-deadline samples: the caller supplies only accepted active
sample counts, so masked/fenced readings cannot alter the decision or the recommendation.
"""

from __future__ import annotations

from typing import Mapping

from magnesium_flux_accum.refining_grad_step import DEFAULT_FLUX_WEIGHTS
from magnesium_flux_accum.refining_grad_step.facade import clip_gradient_vector
from magnesium_flux_accum.smelt_epoch_db import SmeltEpochRule

from .dto import AdviceStatus, DosingAdvice, DosingAdvicePolicy


def _clamp_non_negative(values: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(max(0.0, v) for v in values)  # type: ignore[return-value]


class DosingAdviceGateService:
    """Turns a batch-boundary-independent global gradient into a readiness-gated advice."""

    def evaluate(
        self,
        rule: SmeltEpochRule,
        hearth_sample_counts: Mapping[str, int],
        set_level_grad: tuple[float, float, float],
        policy: DosingAdvicePolicy | None = None,
        now_ms: int | None = None,
        base_flux_ratio: tuple[float, float, float] = DEFAULT_FLUX_WEIGHTS,
    ) -> DosingAdvice:
        """Decide READY / PROVISIONAL / WAITING and attach a transparent rationale.

        The recommendation is a single set-level correction from the fixed epoch base
        ratio against the *global* gradient. It therefore depends only on the accepted
        sample set, never on how that set was split into batches or the streaming step
        history, so split/disordered reporting and whole-batch reporting agree exactly.
        """
        cfg = policy or DosingAdvicePolicy()
        expected = tuple(cfg.expected_hearths)
        covered = tuple(
            sorted(h for h in expected if hearth_sample_counts.get(h, 0) > 0)
        )
        missing = tuple(h for h in expected if h not in covered)
        total_active = sum(int(c) for c in hearth_sample_counts.values() if c > 0)
        coverage_ratio = len(covered) / len(expected) if expected else 1.0
        under_quota = tuple(
            sorted(
                h
                for h in covered
                if hearth_sample_counts[h] < cfg.min_samples_per_hearth
            )
        )
        overdue = (
            cfg.deadline_ms is not None
            and now_ms is not None
            and now_ms >= cfg.deadline_ms
        )

        meets_coverage = coverage_ratio >= cfg.min_coverage_ratio
        meets_quota = not under_quota
        fully_ready = meets_coverage and meets_quota and total_active > 0

        rationale: list[str] = []
        if fully_ready:
            status = AdviceStatus.READY
            confidence = 1.0
            rationale.append(
                f"coverage {coverage_ratio:.2f} >= threshold {cfg.min_coverage_ratio:.2f}"
            )
            rationale.append(
                f"all covered hearths reached >= {cfg.min_samples_per_hearth} accepted samples"
            )
        elif overdue and total_active >= cfg.provisional_min_samples:
            status = AdviceStatus.PROVISIONAL
            confidence = max(0.0, 0.5 * coverage_ratio)
            rationale.append(
                f"sampling deadline {cfg.deadline_ms} reached at decision time {now_ms}; "
                "slag removal cannot wait for the remaining assays"
            )
            if missing:
                rationale.append(f"missing hearths excluded from advice: {', '.join(missing)}")
            if under_quota:
                rationale.append(
                    f"hearths below sample quota {cfg.min_samples_per_hearth}: "
                    f"{', '.join(under_quota)}"
                )
        else:
            status = AdviceStatus.WAITING
            confidence = 0.0
            if total_active < cfg.provisional_min_samples:
                rationale.append(
                    f"only {total_active} accepted sample(s); "
                    f"need >= {cfg.provisional_min_samples} before any advice is reliable"
                )
            else:
                rationale.append(
                    f"coverage {coverage_ratio:.2f} below threshold "
                    f"{cfg.min_coverage_ratio:.2f} and sampling deadline not yet overdue"
                )
                if missing:
                    rationale.append(f"awaiting assays from: {', '.join(missing)}")
                if under_quota:
                    rationale.append(
                        f"awaiting quota {cfg.min_samples_per_hearth} samples on: "
                        f"{', '.join(under_quota)}"
                    )

        if status is AdviceStatus.WAITING:
            recommendation = tuple(base_flux_ratio)  # type: ignore[assignment]
            clipped_grad: tuple[float, float, float] = (0.0, 0.0, 0.0)
            grad_norm = 0.0
            was_clipped = False
        else:
            clipped_grad, grad_norm, was_clipped = clip_gradient_vector(
                set_level_grad, rule.flux_clip_norm
            )
            recommendation = _clamp_non_negative(
                tuple(
                    base_flux_ratio[i] - rule.step_rate * clipped_grad[i]
                    for i in range(3)
                )  # type: ignore[arg-type]
            )

        return DosingAdvice(
            status=status,
            epoch_version=rule.epoch_version,
            flux_ratio_recommendation=recommendation,  # type: ignore[arg-type]
            base_flux_ratio=tuple(base_flux_ratio),  # type: ignore[arg-type]
            confidence=confidence,
            total_active_samples=total_active,
            covered_hearths=covered,
            expected_hearths=expected,
            missing_hearths=missing,
            coverage_ratio=coverage_ratio,
            overdue=overdue,
            rationale=tuple(rationale),
            advice_basis={
                "set_level_mean_grad": list(set_level_grad),
                "clipped_grad": list(clipped_grad),
                "grad_norm": grad_norm,
                "was_clipped": was_clipped,
                "step_rate": rule.step_rate,
                "clip_norm": rule.flux_clip_norm,
                "policy": cfg.to_dict(),
                "decision_clock_ms": now_ms,
            },
        )
