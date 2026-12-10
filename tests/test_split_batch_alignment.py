"""Integration tests for split/full-batch ratio alignment and cross-batch tap dedupe."""

from __future__ import annotations

import unittest

from magnesium_flux_accum import CrucibleTapRecord, SmeltingCoordinator, generate_synthetic_taps


def _coordinator() -> SmeltingCoordinator:
    return SmeltingCoordinator(":memory:")


def _split(records: list[CrucibleTapRecord], n: int) -> list[list[CrucibleTapRecord]]:
    return [records[i:i + n] for i in range(0, len(records), n)]


class TestSplitVsFullBatchAlignment(unittest.TestCase):
    """Assay split reporting must converge to the exact whole-batch refining ratio."""

    def setUp(self) -> None:
        self.watermark = 1_700_010_000_000
        self.records = generate_synthetic_taps(
            count=40,
            watermark_ms=self.watermark,
            seed=4242,
            high_baseline=1e9,
            include_purge_pads=4,
            include_future=2,
        )
        self.clean = [
            r for r in self.records if not r.is_purge_pad and r.sample_ts_ms <= self.watermark
        ]

    def test_micro_batch_and_disordered_splits_match_full_batch_digest(self) -> None:
        full_coord = _coordinator()
        full_res = full_coord.submit_tap_batch("full", self.records, self.watermark)

        split_coord = _coordinator()
        for idx, chunk in enumerate(_split(self.records, 7)):
            split_coord.submit_tap_batch(f"split-{idx}", chunk, self.watermark)

        shuffled = list(self.records)
        shuffled.reverse()
        shard_coord = _coordinator()
        for idx, chunk in enumerate(_split(shuffled, 3)):
            shard_coord.submit_tap_batch(f"shard-{idx}", chunk, self.watermark)

        split_state = split_coord.get_state()
        shard_state = shard_coord.get_state()
        self.assertEqual(split_state["merged_summary"]["merged_digest"], full_res["merged_digest"])
        self.assertEqual(shard_state["merged_summary"]["merged_digest"], full_res["merged_digest"])
        self.assertEqual(
            split_state["merged_summary"]["total_count"], full_res["active_count"]
        )
        for a, b in zip(split_state["merged_summary"]["mean_grad"], full_res["grad_vector"]):
            self.assertAlmostEqual(a, b, delta=1e-12)

        # The actual dosing ratio recommendation must be topology-independent too.
        full_advice = full_coord.evaluate_dosing_advice(now_ms=self.watermark)
        split_advice = split_coord.evaluate_dosing_advice(now_ms=self.watermark)
        shard_advice = shard_coord.evaluate_dosing_advice(now_ms=self.watermark)
        self.assertEqual(
            split_advice.flux_ratio_recommendation,
            full_advice.flux_ratio_recommendation,
        )
        self.assertEqual(
            shard_advice.flux_ratio_recommendation,
            full_advice.flux_ratio_recommendation,
        )
        self.assertEqual(split_advice.status, full_advice.status)

    def test_high_baseline_flux_ratio_survives_split_standardization(self) -> None:
        full_coord = _coordinator()
        full_res = full_coord.submit_tap_batch("full-hb", self.clean, self.watermark)
        split_coord = _coordinator()
        for idx, chunk in enumerate(_split(self.clean, 5)):
            split_coord.submit_tap_batch(f"hb-{idx}", chunk, self.watermark)
        split_res = split_coord.get_state()
        for a, b in zip(
            split_res["merged_summary"]["mean_grad"], full_res["grad_vector"]
        ):
            self.assertAlmostEqual(a, b, delta=1e-12)

    def test_purge_pads_and_future_readings_never_move_the_advice(self) -> None:
        clean_coord = _coordinator()
        clean_coord.submit_tap_batch("clean", self.clean, self.watermark)
        clean_advice = clean_coord.evaluate_dosing_advice(now_ms=self.watermark)

        noisy_coord = _coordinator()
        noisy = list(self.records)
        noisy_coord.submit_tap_batch("noisy", noisy, self.watermark)
        noisy_advice = noisy_coord.evaluate_dosing_advice(now_ms=self.watermark)

        self.assertEqual(
            noisy_advice.flux_ratio_recommendation,
            clean_advice.flux_ratio_recommendation,
        )
        self.assertEqual(noisy_advice.covered_hearths, clean_advice.covered_hearths)
        self.assertEqual(
            noisy_advice.total_active_samples, clean_advice.total_active_samples
        )

    def test_same_tap_id_reported_again_is_counted_once_even_in_another_commit(self) -> None:
        coord = _coordinator()
        first = coord.submit_tap_batch("c1", self.clean[:10], self.watermark)
        self.assertEqual(first["active_count"], 10)
        # Same physical samples resent under a different commit key (retry / re-report).
        second = coord.submit_tap_batch("c2", self.clean[:10], self.watermark)
        self.assertEqual(second["active_count"], 0)
        self.assertEqual(second["duplicate_tap_dropped"], 10)
        state = coord.get_state()
        self.assertEqual(state["merged_summary"]["total_count"], 10)

        # Partial overlap: only the genuinely new taps enter the reduction.
        third = coord.submit_tap_batch("c3", self.clean[8:16], self.watermark)
        self.assertEqual(third["active_count"], 6)
        self.assertEqual(third["duplicate_tap_dropped"], 2)
        state = coord.get_state()
        self.assertEqual(state["merged_summary"]["total_count"], 16)

    def test_concurrent_duplicate_reports_leave_a_single_consistent_state(self) -> None:
        import threading

        coord = _coordinator()
        barrier = threading.Barrier(4)
        errors: list[Exception] = []

        def worker(worker_id: int) -> None:
            try:
                barrier.wait()
                coord.submit_tap_batch(
                    f"concurrent-{worker_id}", self.clean[:8], self.watermark
                )
            except Exception as exc:  # pragma: no cover - surfaced via assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        state = coord.get_state()
        self.assertEqual(state["merged_summary"]["total_count"], 8)
        audit = coord.get_audit()
        self.assertEqual(len(audit["commits"]), 4)
        coord.close()


if __name__ == "__main__":
    unittest.main()
