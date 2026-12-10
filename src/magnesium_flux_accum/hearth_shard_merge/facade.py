"""Public facade for 24-digit quantized multi-hearth reduction and reversible retraction.

The reducer accumulates raw weighted channel moments (not batch-standardized features).
Global centering/scaling is applied only at the final reduction step, which makes the
produced refining gradient independent of how the assay samples were split or ordered.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Mapping, Sequence

from magnesium_flux_accum.crucible_tap_intake import CrucibleTapRecord
from magnesium_flux_accum.dross_assay_scaler.dto import AssayScalerStats
from magnesium_flux_accum.oxide_burst_gate.dto import OxideGateVerdict

from .dto import (
    EpochMismatchError,
    HearthShardAccumulator,
    MergedHearthSummary,
    ShardRetractionReceipt,
)

DECIMAL_PRECISION = 38
QUANT_UNIT = Decimal("1e-18")
_ZERO = Decimal("0").quantize(QUANT_UNIT)
_CHANNEL_COUNT = 3


def quantize_decimal(value: float | Decimal) -> Decimal:
    """Project a numeric value onto the deterministic 1e-18 fixed-point lattice."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        dec_val = value if isinstance(value, Decimal) else Decimal(repr(float(value)))
        return dec_val.quantize(QUANT_UNIT)


def _raw_channel_values(record: CrucibleTapRecord) -> tuple[Decimal, Decimal, Decimal]:
    return (
        Decimal(repr(record.flux_ratio_ppm)),
        Decimal(repr(record.oxide_ppm)),
        Decimal(repr(record.bath_temp_c)),
    )


def _accumulator_digest(
    epoch_version: int,
    hearth_id: str,
    sample_count: int,
    weight_sum: Decimal,
    weighted_target_sum: Decimal,
    raw_sums: tuple[Decimal, Decimal, Decimal],
    cross_sums: tuple[Decimal, Decimal, Decimal],
    sq_res_sum: Decimal,
) -> str:
    payload = (
        f"{epoch_version}|{hearth_id}|{sample_count}|{weight_sum}|{weighted_target_sum}|"
        f"{raw_sums[0]}|{raw_sums[1]}|{raw_sums[2]}|"
        f"{cross_sums[0]}|{cross_sums[1]}|{cross_sums[2]}|{sq_res_sum}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _make_accumulator(
    epoch_version: int,
    hearth_id: str,
    sample_count: int,
    weight_sum: Decimal,
    weighted_target_sum: Decimal,
    raw_sums: tuple[Decimal, Decimal, Decimal],
    cross_sums: tuple[Decimal, Decimal, Decimal],
    sq_res_sum: Decimal,
) -> HearthShardAccumulator:
    q_weight = quantize_decimal(weight_sum)
    q_target = quantize_decimal(weighted_target_sum)
    q_raw = tuple(quantize_decimal(v) for v in raw_sums)
    q_cross = tuple(quantize_decimal(v) for v in cross_sums)
    q_sq = quantize_decimal(sq_res_sum)
    digest = _accumulator_digest(
        epoch_version, hearth_id, sample_count, q_weight, q_target, q_raw, q_cross, q_sq
    )
    return HearthShardAccumulator(
        epoch_version=epoch_version,
        hearth_id=hearth_id,
        sample_count=sample_count,
        weight_sum=q_weight,
        weighted_target_sum=q_target,
        weighted_raw_sum=(q_raw[0], q_raw[1], q_raw[2]),
        weighted_cross_sum=(q_cross[0], q_cross[1], q_cross[2]),
        weighted_sq_residual_sum=q_sq,
        digest=digest,
    )


class HearthShardMergeService:
    """Order-invariant 24-digit Decimal shard reducer supporting exact late retraction."""

    def __init__(self) -> None:
        self._retracted_shards: set[tuple[int, str]] = set()

    def empty_accumulator(self, epoch_version: int, hearth_id: str) -> HearthShardAccumulator:
        """Create an empty identity accumulator for a hearth in the given epoch."""
        zeros = (_ZERO, _ZERO, _ZERO)
        return _make_accumulator(epoch_version, hearth_id, 0, _ZERO, _ZERO, zeros, zeros, _ZERO)

    def build_hearth_accumulators(
        self,
        records: Sequence[CrucibleTapRecord],
        verdict: OxideGateVerdict,
        exclude_isolated: bool = False,
    ) -> dict[str, HearthShardAccumulator]:
        """Accumulate quantized raw per-hearth sufficient statistics in one streaming pass.

        Only raw, unstandardized channel moments are stored, so the resulting shard is
        independent of the statistics of any particular batch boundary.
        """
        isolated = set(verdict.isolated_hearths) if exclude_isolated else set()
        grouped: dict[str, list[CrucibleTapRecord]] = defaultdict(list)
        for record in records:
            if record.is_purge_pad:
                continue
            if record.hearth_id in isolated:
                continue
            if verdict.sample_weights.get(record.tap_id, 0.0) <= 0.0:
                continue
            grouped[record.hearth_id].append(record)

        accumulators: dict[str, HearthShardAccumulator] = {}
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for hearth_id in sorted(grouped.keys()):
                w_sum = _ZERO
                wt_sum = _ZERO
                raw_sums = [_ZERO, _ZERO, _ZERO]
                cross_sums = [_ZERO, _ZERO, _ZERO]
                sq_sum = _ZERO
                items = grouped[hearth_id]
                for record in items:
                    w = quantize_decimal(verdict.sample_weights[record.tap_id])
                    t = Decimal(repr(record.target_dross_delta))
                    raw = _raw_channel_values(record)
                    w_sum += w
                    wt_sum += quantize_decimal(w * t)
                    for idx in range(_CHANNEL_COUNT):
                        raw_sums[idx] += quantize_decimal(w * raw[idx])
                        cross_sums[idx] += quantize_decimal(w * raw[idx] * t)
                    sq_sum += quantize_decimal(w * t * t)
                accumulators[hearth_id] = _make_accumulator(
                    verdict.epoch_version,
                    hearth_id,
                    len(items),
                    w_sum,
                    wt_sum,
                    (raw_sums[0], raw_sums[1], raw_sums[2]),
                    (cross_sums[0], cross_sums[1], cross_sums[2]),
                    sq_sum,
                )
        return accumulators

    def merge_accumulators(
        self, left: HearthShardAccumulator, right: HearthShardAccumulator
    ) -> HearthShardAccumulator:
        """Associatively and commutatively combine two accumulators from the same epoch."""
        if left.epoch_version != right.epoch_version:
            raise EpochMismatchError(f"Cannot merge epoch {left.epoch_version} with {right.epoch_version}")
        if left.hearth_id != right.hearth_id:
            raise ValueError(f"Cannot merge mismatched hearths: {left.hearth_id} vs {right.hearth_id}")
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            raw_sums = tuple(
                left.weighted_raw_sum[i] + right.weighted_raw_sum[i] for i in range(_CHANNEL_COUNT)
            )
            cross_sums = tuple(
                left.weighted_cross_sum[i] + right.weighted_cross_sum[i] for i in range(_CHANNEL_COUNT)
            )
            return _make_accumulator(
                left.epoch_version,
                left.hearth_id,
                left.sample_count + right.sample_count,
                left.weight_sum + right.weight_sum,
                left.weighted_target_sum + right.weighted_target_sum,
                (raw_sums[0], raw_sums[1], raw_sums[2]),
                (cross_sums[0], cross_sums[1], cross_sums[2]),
                left.weighted_sq_residual_sum + right.weighted_sq_residual_sum,
            )

    def merge_shard_maps(
        self,
        shard_maps: Sequence[Mapping[str, HearthShardAccumulator]],
        epoch_version: int,
    ) -> dict[str, HearthShardAccumulator]:
        """Merge a sequence of per-hearth accumulator maps into one canonical map."""
        merged: dict[str, HearthShardAccumulator] = {}
        for shard_map in shard_maps:
            for hearth_id in sorted(shard_map.keys()):
                acc = shard_map[hearth_id]
                if acc.epoch_version != epoch_version:
                    raise EpochMismatchError(
                        f"Shard {hearth_id} belongs to epoch {acc.epoch_version}, expected {epoch_version}"
                    )
                merged[hearth_id] = (
                    acc if hearth_id not in merged else self.merge_accumulators(merged[hearth_id], acc)
                )
        return dict(sorted(merged.items()))

    def retract_shard(
        self, shard_id: str, base: HearthShardAccumulator, late_shard: HearthShardAccumulator
    ) -> ShardRetractionReceipt:
        """Idempotently subtract a retracted shard with zero floating-point drift."""
        if base.epoch_version != late_shard.epoch_version:
            raise EpochMismatchError(
                f"Cannot retract epoch {late_shard.epoch_version} shard from epoch {base.epoch_version}"
            )
        if base.hearth_id != late_shard.hearth_id:
            raise ValueError(f"Hearth mismatch on retraction: {base.hearth_id} vs {late_shard.hearth_id}")
        key = (base.epoch_version, shard_id)
        if key in self._retracted_shards:
            return ShardRetractionReceipt(
                shard_id, base.hearth_id, base.epoch_version, False, 0, base.sample_count, base
            )
        if late_shard.sample_count > base.sample_count:
            raise ValueError("Cannot retract more samples than accumulated in base")

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            rem_count = base.sample_count - late_shard.sample_count
            if rem_count == 0:
                updated = self.empty_accumulator(base.epoch_version, base.hearth_id)
            else:
                raw_sums = tuple(
                    base.weighted_raw_sum[i] - late_shard.weighted_raw_sum[i]
                    for i in range(_CHANNEL_COUNT)
                )
                cross_sums = tuple(
                    base.weighted_cross_sum[i] - late_shard.weighted_cross_sum[i]
                    for i in range(_CHANNEL_COUNT)
                )
                updated = _make_accumulator(
                    base.epoch_version,
                    base.hearth_id,
                    rem_count,
                    base.weight_sum - late_shard.weight_sum,
                    base.weighted_target_sum - late_shard.weighted_target_sum,
                    (raw_sums[0], raw_sums[1], raw_sums[2]),
                    (cross_sums[0], cross_sums[1], cross_sums[2]),
                    base.weighted_sq_residual_sum - late_shard.weighted_sq_residual_sum,
                )
        self._retracted_shards.add(key)
        return ShardRetractionReceipt(
            shard_id, base.hearth_id, base.epoch_version, True, late_shard.sample_count,
            updated.sample_count, updated,
        )

    @staticmethod
    def _global_channel_scaling(stats: AssayScalerStats | None) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
        """Return (per-channel weighted global means, stds) on the Decimal lattice."""
        if stats is None or stats.sample_count <= 0:
            zeros = (Decimal("0"), Decimal("0"), Decimal("0"))
            return zeros, zeros
        moments = (stats.flux_moments, stats.oxide_moments, stats.temp_moments)
        means: list[Decimal] = []
        stds: list[Decimal] = []
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for moment in moments:
                mean_d = moment.mean_decimal()
                var_d = moment.variance_decimal()
                std_d = var_d.sqrt() if var_d > Decimal("0") else Decimal("0")
                means.append(quantize_decimal(mean_d))
                stds.append(quantize_decimal(std_d))
        return tuple(means), tuple(stds)

    def summarize(
        self,
        accumulators: Mapping[str, HearthShardAccumulator],
        epoch_version: int,
        scaler_stats: AssayScalerStats | None = None,
    ) -> MergedHearthSummary:
        """Reduce per-hearth raw accumulators into one global epoch summary.

        When ``scaler_stats`` carrying the *global* assay moments is supplied, the
        batch-boundary-independent weighted raw moments are standardized once against
        the global mean/std, so every split topology yields the identical gradient.
        """
        total_count = 0
        total_weight, wt_total, sq_sum = _ZERO, _ZERO, _ZERO
        raw_totals = [_ZERO, _ZERO, _ZERO]
        cross_totals = [_ZERO, _ZERO, _ZERO]
        ordered: dict[str, HearthShardAccumulator] = {}

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for hearth_id in sorted(accumulators.keys()):
                acc = accumulators[hearth_id]
                if acc.epoch_version != epoch_version:
                    raise EpochMismatchError(
                        f"Accumulator {hearth_id} epoch {acc.epoch_version} != {epoch_version}"
                    )
                ordered[hearth_id] = acc
                total_count += acc.sample_count
                total_weight += acc.weight_sum
                wt_total += acc.weighted_target_sum
                sq_sum += acc.weighted_sq_residual_sum
                for idx in range(_CHANNEL_COUNT):
                    raw_totals[idx] += acc.weighted_raw_sum[idx]
                    cross_totals[idx] += acc.weighted_cross_sum[idx]

            if total_count <= 0 or total_weight <= _ZERO:
                mean_grad, weighted_loss = (0.0, 0.0, 0.0), 0.0
            else:
                means, stds = self._global_channel_scaling(scaler_stats)
                grad_components: list[float] = []
                for idx in range(_CHANNEL_COUNT):
                    if stds[idx] <= Decimal("0"):
                        # Zero-variance channel carries no standardized signal.
                        grad_components.append(0.0)
                        continue
                    centered_cross = cross_totals[idx] - means[idx] * wt_total
                    grad_dec = centered_cross / (total_weight * stds[idx])
                    grad_components.append(float(grad_dec))
                mean_grad = (grad_components[0], grad_components[1], grad_components[2])
                weighted_loss = float(sq_sum / total_weight)

        q_raw = tuple(quantize_decimal(v) for v in raw_totals)
        q_cross = tuple(quantize_decimal(v) for v in cross_totals)
        digest = _accumulator_digest(
            epoch_version,
            "*",
            total_count,
            quantize_decimal(total_weight),
            quantize_decimal(wt_total),
            (q_raw[0], q_raw[1], q_raw[2]),
            (q_cross[0], q_cross[1], q_cross[2]),
            quantize_decimal(sq_sum),
        )
        return MergedHearthSummary(
            epoch_version, total_count, quantize_decimal(total_weight),
            mean_grad, weighted_loss, ordered, digest,
        )
