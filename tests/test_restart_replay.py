"""Restart journal replay and durable cross-restart tap idempotency tests."""

from __future__ import annotations

import os
import tempfile
import unittest

from magnesium_flux_accum import CrucibleTapRecord, SmeltingCoordinator, generate_synthetic_taps


class TestRestartReplay(unittest.TestCase):
    """A restarted process must resume furnace state and ratio exactly as before stop."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "smelt_replay.db")
        self.watermark = 1_700_030_000_000
        self.records = generate_synthetic_taps(
            count=32,
            watermark_ms=self.watermark,
            seed=2026,
            high_baseline=1e8,
            include_purge_pads=3,
            include_future=2,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_restart_rebuilds_accumulators_gradient_and_digest_identically(self) -> None:
        coord = SmeltingCoordinator(self.db_path)
        coord.submit_tap_batch("j1", self.records[:12], self.watermark)
        coord.submit_tap_batch("j2", self.records[12:24], self.watermark)
        before = coord.get_state()
        advice_before = coord.evaluate_dosing_advice(now_ms=self.watermark).to_dict()
        coord.close()

        resumed = SmeltingCoordinator(self.db_path)
        after = resumed.get_state()
        advice_after = resumed.evaluate_dosing_advice(now_ms=self.watermark).to_dict()

        self.assertEqual(
            after["merged_summary"]["merged_digest"],
            before["merged_summary"]["merged_digest"],
        )
        self.assertEqual(
            after["merged_summary"]["mean_grad"],
            before["merged_summary"]["mean_grad"],
        )
        self.assertEqual(
            after["grad_state"]["flux_weights"],
            before["grad_state"]["flux_weights"],
        )
        self.assertEqual(
            after["grad_state"]["accumulated_samples"],
            before["grad_state"]["accumulated_samples"],
        )
        self.assertEqual(
            advice_after["flux_ratio_recommendation"],
            advice_before["flux_ratio_recommendation"],
        )

        # Continuing after restart yields the same result as an uninterrupted run.
        resumed.submit_tap_batch("j3", self.records[24:], self.watermark)
        resumed_state = resumed.get_state()
        resumed.close()

        reference = SmeltingCoordinator(":memory:")
        reference.submit_tap_batch("j1", self.records[:12], self.watermark)
        reference.submit_tap_batch("j2", self.records[12:24], self.watermark)
        reference.submit_tap_batch("j3", self.records[24:], self.watermark)
        ref_state = reference.get_state()
        reference.close()

        self.assertEqual(
            resumed_state["merged_summary"]["merged_digest"],
            ref_state["merged_summary"]["merged_digest"],
        )
        self.assertEqual(
            resumed_state["merged_summary"]["total_count"],
            ref_state["merged_summary"]["total_count"],
        )

    def test_durable_ledger_blocks_duplicate_reports_after_restart(self) -> None:
        coord = SmeltingCoordinator(self.db_path)
        coord.submit_tap_batch("d1", self.records[:10], self.watermark)
        coord.close()

        resumed = SmeltingCoordinator(self.db_path)
        replay = resumed.submit_tap_batch("d2-retry", self.records[:10], self.watermark)
        self.assertEqual(replay["active_count"], 0)
        self.assertEqual(replay["duplicate_tap_dropped"], 10)
        resumed.close()

    def test_replayed_commit_key_remains_idempotent_after_restart(self) -> None:
        coord = SmeltingCoordinator(self.db_path)
        first = coord.submit_tap_batch("same-key", self.records[:8], self.watermark)
        coord.close()

        resumed = SmeltingCoordinator(self.db_path)
        replay = resumed.submit_tap_batch("same-key", self.records[:8], self.watermark)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["merged_digest"], first["merged_digest"])
        resumed.close()


if __name__ == "__main__":
    unittest.main()
