"""Dedicated unit tests for dosing_advice_gate readiness decisions and rationale."""

from __future__ import annotations

import unittest

from magnesium_flux_accum.dosing_advice_gate import (
    AdviceStatus,
    DosingAdviceGateService,
    DosingAdvicePolicy,
)
from magnesium_flux_accum.smelt_epoch_db import SmeltEpochRule


class TestDosingAdviceGate(unittest.TestCase):
    """Verify READY/PROVISIONAL/WAITING transitions and the explanatory basis."""

    def setUp(self) -> None:
        self.svc = DosingAdviceGateService()
        self.rule = SmeltEpochRule(epoch_version=1, step_rate=0.1, flux_clip_norm=2.0)
        self.policy = DosingAdvicePolicy(
            expected_hearths=("H01", "H02", "H03", "H04"),
            min_samples_per_hearth=2,
            min_coverage_ratio=0.75,
            deadline_ms=10_000,
            provisional_min_samples=1,
        )

    def test_waiting_when_no_assay_has_arrived(self) -> None:
        advice = self.svc.evaluate(
            self.rule, {}, (0.1, 0.1, 0.1), self.policy, now_ms=1_000
        )
        self.assertEqual(advice.status, AdviceStatus.WAITING)
        self.assertEqual(advice.confidence, 0.0)
        self.assertTrue(advice.rationale)
        # Waiting must not move the base flux ratio.
        self.assertEqual(advice.flux_ratio_recommendation, advice.base_flux_ratio)

    def test_waiting_while_incomplete_and_before_deadline(self) -> None:
        advice = self.svc.evaluate(
            self.rule,
            {"H01": 3, "H02": 3},
            (0.2, -0.1, 0.05),
            self.policy,
            now_ms=5_000,
        )
        self.assertEqual(advice.status, AdviceStatus.WAITING)
        self.assertIn("H03", advice.missing_hearths)
        self.assertAlmostEqual(advice.coverage_ratio, 0.5)

    def test_ready_when_coverage_and_quota_are_satisfied(self) -> None:
        counts = {"H01": 2, "H02": 2, "H03": 2, "H04": 2}
        advice = self.svc.evaluate(
            self.rule, counts, (0.3, -0.2, 0.1), self.policy, now_ms=5_000
        )
        self.assertEqual(advice.status, AdviceStatus.READY)
        self.assertEqual(advice.confidence, 1.0)
        self.assertEqual(advice.missing_hearths, ())
        self.assertNotEqual(
            advice.flux_ratio_recommendation, advice.base_flux_ratio
        )
        self.assertIn("set_level_mean_grad", advice.advice_basis)

    def test_provisional_after_deadline_keeps_slag_removal_moving(self) -> None:
        advice = self.svc.evaluate(
            self.rule,
            {"H01": 2, "H02": 2},
            (0.3, -0.2, 0.1),
            self.policy,
            now_ms=11_000,
        )
        self.assertEqual(advice.status, AdviceStatus.PROVISIONAL)
        self.assertTrue(advice.overdue)
        self.assertGreater(advice.confidence, 0.0)
        self.assertLess(advice.confidence, 1.0)
        joined = " ".join(advice.rationale)
        self.assertIn("deadline", joined)
        self.assertIn("H03", joined)

    def test_under_quota_hearth_blocks_ready_before_deadline(self) -> None:
        counts = {"H01": 1, "H02": 2, "H03": 2, "H04": 2}
        advice = self.svc.evaluate(
            self.rule, counts, (0.1, 0.1, 0.1), self.policy, now_ms=4_000
        )
        self.assertEqual(advice.status, AdviceStatus.WAITING)
        self.assertIn("H01", " ".join(advice.rationale))

    def test_recommendations_are_non_negative_under_aggressive_gradients(self) -> None:
        counts = {"H01": 2, "H02": 2, "H03": 2, "H04": 2}
        advice = self.svc.evaluate(
            self.rule, counts, (-50.0, 50.0, -50.0), self.policy, now_ms=4_000
        )
        self.assertEqual(advice.status, AdviceStatus.READY)
        self.assertTrue(all(v >= 0.0 for v in advice.flux_ratio_recommendation))


if __name__ == "__main__":
    unittest.main()
