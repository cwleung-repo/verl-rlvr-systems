"""Unit tests for Exact McNemar, Bootstrap 95% CI, unbiased Pass@k, Error Taxonomy, and MATH-500."""

from __future__ import annotations

import unittest

from verl_rlvr.eval.math_verifier import extract_last_boxed, verify_math_answer
from verl_rlvr.eval.stats import (
    bootstrap_paired_ci,
    compare_paired_arms,
    estimate_pass_at_k,
    exact_mcnemar_test,
    summarize_error_taxonomy,
)


class TestEvalStatsAndMath(unittest.TestCase):
    def test_exact_mcnemar_power_on_n542(self) -> None:
        # Simulate +6.1 pp net gain on n=542 (b=45 wins, c=12 regressions -> net +33/542 = +6.09 pp)
        base = [True] * 200 + [True] * 12 + [False] * 45 + [False] * 285
        cand = [True] * 200 + [False] * 12 + [True] * 45 + [False] * 285
        self.assertEqual(len(base), 542)
        res = compare_paired_arms("M1_SFT", base, "M3_DAPO", cand, n_resamples=2000, seed=42)
        self.assertEqual(res["b_cand_only"], 45)
        self.assertEqual(res["c_base_only"], 12)
        self.assertTrue(res["significant_p01"])
        self.assertLess(res["p_value_exact_two_sided"], 0.0001)
        self.assertGreater(res["ci_low_pp"], 0.0)

    def test_mcnemar_handles_large_discordant_without_overflow(self) -> None:
        base = [False] * 1200 + [True] * 1100
        cand = [True] * 1200 + [False] * 1100
        res = exact_mcnemar_test(base, cand)
        self.assertGreater(res["p_value_exact_two_sided"], 0.0)
        self.assertLess(res["p_value_exact_two_sided"], 0.05)

    def test_pass_at_k_unbiased_exact(self) -> None:
        self.assertAlmostEqual(estimate_pass_at_k(8, 0, 1), 0.0)
        self.assertAlmostEqual(estimate_pass_at_k(8, 8, 1), 1.0)
        self.assertAlmostEqual(estimate_pass_at_k(8, 4, 1), 0.5)
        # 1 - C(4, 2) / C(8, 2) = 1 - 6/28 = 22/28
        self.assertAlmostEqual(estimate_pass_at_k(8, 4, 2), 22.0 / 28.0, places=9)

    def test_error_taxonomy_sums_to_100(self) -> None:
        rows = [
            {"category": "passed"},
            {"category": "passed"},
            {"category": "assertion_or_edge_case_fail"},
            {"category": "syntax_or_import_error"},
        ]
        summary = summarize_error_taxonomy(rows)
        self.assertAlmostEqual(sum(summary["pcts"].values()), 100.0, places=2)
        self.assertEqual(summary["pass_rate"], 0.5)

    def test_math500_boxed_extraction_and_fraction_equivalence(self) -> None:
        self.assertEqual(extract_last_boxed("Work \\boxed{1} wait no \\boxed{\\frac{2}{4}}."), "\\frac{2}{4}")
        self.assertTrue(verify_math_answer("Final: \\boxed{\\dfrac{3}{6}}", "0.5")["passed"])
        self.assertTrue(verify_math_answer("Final: \\boxed{1,250}", "1250")["passed"])
        self.assertFalse(verify_math_answer("No boxed output here", "42")["passed"])
        self.assertFalse(verify_math_answer("Answer \\boxed{41}", "42")["passed"])

    def test_bootstrap_deterministic(self) -> None:
        a = [True, False, False, True, False]
        b = [True, True, False, True, True]
        c1 = bootstrap_paired_ci(a, b, n_resamples=500, seed=7)
        c2 = bootstrap_paired_ci(a, b, n_resamples=500, seed=7)
        self.assertEqual(c1, c2)


if __name__ == "__main__":
    unittest.main()
