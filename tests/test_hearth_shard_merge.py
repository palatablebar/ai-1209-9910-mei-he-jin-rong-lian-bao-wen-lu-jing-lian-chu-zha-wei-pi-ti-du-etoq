"""Dedicated unit tests for hearth_shard_merge."""

from __future__ import annotations

import unittest

from magnesium_flux_accum.crucible_tap_intake import CrucibleTapRecord
from magnesium_flux_accum.dross_assay_scaler import DrossAssayScalerService
from magnesium_flux_accum.hearth_shard_merge import (
    EpochMismatchError,
    HearthShardMergeService,
)
from magnesium_flux_accum.oxide_burst_gate import OxideGateVerdict


def _tap(
    tap_id: str,
    hearth: str,
    flux: float,
    oxide: float,
    temp: float,
    target: float,
) -> CrucibleTapRecord:
    return CrucibleTapRecord(
        tap_id=tap_id,
        hearth_id=hearth,
        sample_ts_ms=1000,
        flux_ratio_ppm=flux,
        oxide_ppm=oxide,
        bath_temp_c=temp,
        target_dross_delta=target,
        is_purge_pad=False,
    )


def _records() -> list[CrucibleTapRecord]:
    base = 1e8
    return [
        _tap("T1", "H01", base + 10.1, 18.5, 685.2, -0.35),
        _tap("T2", "H01", base + 10.8, 22.1, 686.4, 0.44),
        _tap("T3", "H02", base + 11.4, 15.9, 684.1, -0.18),
        _tap("T4", "H02", base + 10.5, 27.3, 687.8, 0.29),
    ]


def _verdict(epoch: int, weights: dict[str, float], isolated: tuple[str, ...] = ()) -> OxideGateVerdict:
    return OxideGateVerdict(
        epoch_version=epoch,
        oxide_alert_ceiling=45.0,
        burst_detected=bool(isolated),
        max_oxide_ppm=25.0,
        sample_weights=weights,
        hearth_attention_weights={},
        hearth_statuses=(),
        isolated_hearths=isolated,
    )


_WEIGHTS = {"T1": 0.91, "T2": 0.77, "T3": 0.84, "T4": 0.62}


class TestHearthShardMerge(unittest.TestCase):
    """Verify 24-digit Decimal order-invariant merging, epoch guards, and exact retraction."""

    def setUp(self) -> None:
        self.svc = HearthShardMergeService()
        self.scaler = DrossAssayScalerService()
        self.records = _records()
        self.global_stats = self.scaler.fit_stats(self.records)

    def test_single_micro_full_and_reversed_order_produce_exact_digest(self) -> None:
        verdict = _verdict(1, _WEIGHTS)

        full_map = self.svc.build_hearth_accumulators(self.records, verdict)
        full_sum = self.svc.summarize(full_map, epoch_version=1, scaler_stats=self.global_stats)

        single_maps = [
            self.svc.build_hearth_accumulators([rec], verdict) for rec in reversed(self.records)
        ]
        merged_single = self.svc.merge_shard_maps(single_maps, epoch_version=1)
        single_sum = self.svc.summarize(
            merged_single, epoch_version=1, scaler_stats=self.global_stats
        )

        self.assertEqual(full_sum.merged_digest, single_sum.merged_digest)
        self.assertEqual(full_sum.mean_grad, single_sum.mean_grad)
        self.assertEqual(full_sum.weighted_loss, single_sum.weighted_loss)

    def test_split_batches_match_full_batch_under_global_scaling(self) -> None:
        verdict = _verdict(1, _WEIGHTS)
        full_map = self.svc.build_hearth_accumulators(self.records, verdict)
        full_sum = self.svc.summarize(full_map, epoch_version=1, scaler_stats=self.global_stats)

        # Two independently reported shards, each with its own (partial) batch view.
        left_map = self.svc.build_hearth_accumulators(self.records[:2], verdict)
        right_map = self.svc.build_hearth_accumulators(self.records[2:], verdict)
        split_map = self.svc.merge_shard_maps([left_map, right_map], epoch_version=1)
        split_sum = self.svc.summarize(split_map, epoch_version=1, scaler_stats=self.global_stats)

        self.assertEqual(split_sum.merged_digest, full_sum.merged_digest)
        for a, b in zip(split_sum.mean_grad, full_sum.mean_grad):
            self.assertAlmostEqual(a, b, delta=1e-12)
        self.assertAlmostEqual(split_sum.weighted_loss, full_sum.weighted_loss, delta=1e-12)

    def test_late_shard_retraction_is_bit_exact_and_idempotent(self) -> None:
        verdict = _verdict(1, _WEIGHTS)
        acc_a = self.svc.build_hearth_accumulators(self.records[:1], verdict)["H01"]
        acc_b = self.svc.build_hearth_accumulators(self.records[1:2], verdict)["H01"]
        combined = self.svc.merge_accumulators(acc_a, acc_b)

        receipt1 = self.svc.retract_shard("late-shard-01", combined, acc_b)
        self.assertTrue(receipt1.applied)
        self.assertEqual(receipt1.updated_accumulator, acc_a)
        self.assertEqual(receipt1.updated_accumulator.digest, acc_a.digest)

        receipt2 = self.svc.retract_shard("late-shard-01", receipt1.updated_accumulator, acc_b)
        self.assertFalse(receipt2.applied)
        self.assertEqual(receipt2.updated_accumulator, acc_a)

    def test_retracting_all_samples_resets_to_exact_empty_accumulator(self) -> None:
        verdict = _verdict(1, {"T1": 0.8})
        acc = self.svc.build_hearth_accumulators(self.records[:1], verdict)["H01"]
        receipt = self.svc.retract_shard("full-retract", acc, acc)
        self.assertTrue(receipt.applied)
        self.assertEqual(receipt.remaining_samples, 0)
        empty = self.svc.empty_accumulator(1, "H01")
        self.assertEqual(receipt1_updated := receipt.updated_accumulator, empty)
        self.assertEqual(receipt1_updated.digest, empty.digest)

    def test_cross_epoch_merge_and_retract_raise_epoch_mismatch(self) -> None:
        verdict_v1 = _verdict(1, {"T1": 0.9})
        verdict_v2 = _verdict(2, {"T1": 0.9})
        acc_v1 = self.svc.build_hearth_accumulators(self.records[:1], verdict_v1)["H01"]
        acc_v2 = self.svc.build_hearth_accumulators(self.records[:1], verdict_v2)["H01"]

        with self.assertRaises(EpochMismatchError):
            self.svc.merge_accumulators(acc_v1, acc_v2)
        with self.assertRaises(EpochMismatchError):
            self.svc.retract_shard("bad-epoch", acc_v1, acc_v2)

    def test_exclude_isolated_hearths_drops_quarantined_hearth(self) -> None:
        verdict = _verdict(1, {"T1": 0.9, "T3": 0.1}, isolated=("H02",))
        accs = self.svc.build_hearth_accumulators(self.records, verdict, exclude_isolated=True)
        self.assertEqual(list(accs.keys()), ["H01"])

    def test_zero_weight_and_purge_samples_ignored_during_accumulation(self) -> None:
        purge = CrucibleTapRecord(
            "P1", "H01", 1000, 1e12, 9999.0, 0.0, 99.0, is_purge_pad=True
        )
        verdict = _verdict(1, {"T1": 0.8, "P1": 0.0})
        accs = self.svc.build_hearth_accumulators([self.records[0], purge], verdict)
        self.assertEqual(accs["H01"].sample_count, 1)

    def test_empty_summary_returns_zero_gradient_and_loss(self) -> None:
        summary = self.svc.summarize({}, epoch_version=1)
        self.assertEqual(summary.total_count, 0)
        self.assertEqual(summary.mean_grad, (0.0, 0.0, 0.0))
        self.assertEqual(summary.weighted_loss, 0.0)


if __name__ == "__main__":
    unittest.main()
