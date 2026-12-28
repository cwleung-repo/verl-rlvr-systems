"""Unit tests for AST + 8-gram decontamination, difficulty filtering, and length bucketing."""

from __future__ import annotations

import unittest

from verl_rlvr.data.dataset_schema import build_verl_code_row, build_verl_math_row
from verl_rlvr.data.decontamination import ast_structure_hash, filter_decontaminated
from verl_rlvr.data.difficulty_filter import filter_difficulty_sweet_spot, length_bucket_batches


class TestDecontaminationAndFiltering(unittest.TestCase):
    def test_ast_hash_catches_alpha_renamed_clone(self) -> None:
        code_a = (
            "def two_sum(nums, target):\n"
            "    '''Return indices.'''\n"
            "    seen = {}\n"
            "    for i, x in enumerate(nums):\n"
            "        if target - x in seen:\n"
            "            return [seen[target - x], i]\n"
            "        seen[x] = i\n"
            "    return []\n"
        )
        code_b = (
            "def find_pair(arr, goal):\n"
            "    memo = {}\n"
            "    for idx, val in enumerate(arr):\n"
            "        if goal - val in memo:\n"
            "            return [memo[goal - val], idx]\n"
            "        memo[val] = idx\n"
            "    return []\n"
        )
        self.assertIsNotNone(ast_structure_hash(code_a))
        self.assertEqual(ast_structure_hash(code_a), ast_structure_hash(code_b))

    def test_filter_decontaminated_catches_exact_ast_and_ngram(self) -> None:
        eval_items = [
            {
                "task_id": "HumanEval/1",
                "prompt": "Separate balanced groups of nested parentheses from an input string without spaces.",
                "code": (
                    "def separate(s):\n"
                    "    out, cur, depth = [], [], 0\n"
                    "    for ch in s:\n"
                    "        if ch == '(':\n"
                    "            depth += 1\n"
                    "            cur.append(ch)\n"
                    "        elif ch == ')':\n"
                    "            depth -= 1\n"
                    "            cur.append(ch)\n"
                    "            if depth == 0:\n"
                    "                out.append(''.join(cur))\n"
                    "                cur = []\n"
                    "    return out\n"
                ),
            }
        ]
        train_items = [
            {"task_id": "t_exact", "prompt": eval_items[0]["prompt"], "code": "def foo(): return 1"},
            {
                "task_id": "t_ngram",
                "prompt": "Please separate balanced groups of nested parentheses from an input string quickly.",
                "code": "def bar(): return 2",
            },
            {
                "task_id": "t_ast",
                "prompt": "Completely different wording.",
                "code": eval_items[0]["code"].replace("separate", "split_parens").replace("depth", "lvl"),
            },
            {
                "task_id": "t_clean",
                "prompt": "Compute the greatest common divisor of two integers using Euclid algorithm.",
                "code": "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n",
            },
        ]
        kept, rep = filter_decontaminated(train_items, eval_items)
        self.assertTrue(rep["zero_leakage_gate_passed"])
        self.assertEqual(rep["post_filter_leak_count"], 0)
        self.assertEqual([r["task_id"] for r in kept], ["t_clean"])
        self.assertEqual(rep["n_dropped"], 3)
        self.assertIn("exact_text_hash", rep["reason_counts"])
        self.assertIn("ngram_exact_overlap", rep["reason_counts"])
        self.assertIn("ast_structure_hash", rep["reason_counts"])

    def test_difficulty_sweet_spot_removes_zero_std(self) -> None:
        recs = [
            {"task_id": f"hard_{i}", "n_passed": 0, "n_samples": 8} for i in range(4)
        ] + [
            {"task_id": f"mid_{i}", "n_passed": (i % 6) + 1, "n_samples": 8} for i in range(12)
        ] + [
            {"task_id": f"easy_{i}", "n_passed": 8, "n_samples": 8} for i in range(4)
        ]
        selected, rep = filter_difficulty_sweet_spot(recs, target_size=10, seed=42)
        self.assertEqual(len(selected), 10)
        self.assertEqual(rep["n_too_hard"], 4)
        self.assertEqual(rep["n_too_easy"], 4)
        self.assertEqual(rep["n_eligible"], 12)
        self.assertAlmostEqual(rep["raw_zero_std_fraction"], 0.4, places=4)

    def test_length_bucketing_reduces_straggler_bubble(self) -> None:
        items = [{"task_id": f"i{i}", "est_tokens": 50 + (i % 10) * 150} for i in range(64)]
        batches, rep = length_bucket_batches(items, batch_size=8, seed=42)
        self.assertEqual(len(batches), 8)
        self.assertLess(rep["bucketed_bubble_pct"], rep["unbucketed_bubble_pct"])
        self.assertGreater(rep["straggler_bubble_reduction_pct"], 50.0)

    def test_verl_schema_builders(self) -> None:
        c = build_verl_code_row(task_id="MBPP/1", prompt="Add x and y", test_code="assert add(1,2)==3", benchmark="mbppplus")
        self.assertEqual(c["ability"], "code")
        self.assertEqual(c["reward_model"]["style"], "rule")
        m = build_verl_math_row(task_id="MATH/1", problem="2+2?", answer="4")
        self.assertEqual(m["data_source"], "math500")
        self.assertEqual(m["reward_model"]["ground_truth"], "4")


if __name__ == "__main__":
    unittest.main()
