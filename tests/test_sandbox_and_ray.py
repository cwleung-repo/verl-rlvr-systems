"""Unit tests for hardened isolated Python verifier, Ray/ThreadPool sandbox, and verl reward fn."""

from __future__ import annotations

import json
import unittest

from verl_rlvr.sandbox.code_verifier import extract_python_code, verify_python_solution
from verl_rlvr.sandbox.ray_sandbox import benchmark_sandbox
from verl_rlvr.sandbox.verl_reward_fn import compute_score, compute_score_batch


class TestSandboxAndReward(unittest.TestCase):
    def test_extract_strips_think_block(self) -> None:
        text = "<think>Let me solve this carefully...</think>\n```python\ndef sq(x):\n    return x * x\n```"
        code, mode = extract_python_code(text, entry_point="sq")
        self.assertEqual(mode, "fenced")
        self.assertIn("def sq(x):", code)
        self.assertNotIn("Let me solve", code)

    def test_defeats_sys_exit_zero_reward_hack(self) -> None:
        res = verify_python_solution("```python\nimport sys\nsys.exit(0)\n```", "assert 1 == 2", "assert_suite")
        self.assertFalse(res.passed)
        self.assertEqual(res.binary_reward, 0.0)
        self.assertEqual(res.category, "runtime_or_timeout_error")
        self.assertEqual(res.error_head, "early_exit_without_passing_tests")

    def test_five_way_taxonomy_categories(self) -> None:
        r_pass = verify_python_solution("```python\ndef add(a,b): return a+b\n```", "assert add(2,3)==5", "mbppplus")
        self.assertTrue(r_pass.passed)
        self.assertEqual(r_pass.category, "passed")

        r_assert = verify_python_solution("```python\ndef add(a,b): return a-b\n```", "assert add(2,3)==5", "mbppplus")
        self.assertEqual(r_assert.category, "assertion_or_edge_case_fail")

        r_syn = verify_python_solution("```python\ndef add(a,b) return a+b\n```", "assert add(2,3)==5", "mbppplus")
        self.assertEqual(r_syn.category, "syntax_or_import_error")

        r_fmt = verify_python_solution("I cannot solve this.", "assert True", "mbppplus")
        self.assertEqual(r_fmt.category, "format_or_extract_error")

        r_to = verify_python_solution("```python\nwhile True:\n    pass\n```", "assert True", "mbppplus", timeout_sec=0.5)
        self.assertEqual(r_to.category, "runtime_or_timeout_error")
        self.assertEqual(r_to.error_head, "TimeoutExpired")

    def test_humanevalplus_check_wrapper(self) -> None:
        test_code = "def check(candidate):\n    assert candidate([1, 2, 3]) == 6"
        res = verify_python_solution(
            "```python\ndef total(xs): return sum(xs)\n```",
            test_code,
            benchmark="humanevalplus",
            entry_point="total",
        )
        self.assertTrue(res.passed)

    def test_kodcode_pytest_style_and_solution_import(self) -> None:
        test_code = (
            "from solution import find_missing\n"
            "def test_basic():\n"
            "    assert find_missing([0, 1, 3]) == 2\n"
            "def test_zero():\n"
            "    assert find_missing([1, 2]) == 0\n"
        )
        ok = verify_python_solution(
            "```python\ndef find_missing(nums):\n    n = len(nums)\n    return n*(n+1)//2 - sum(nums)\n```",
            test_code,
            benchmark="kodcode",
        )
        self.assertTrue(ok.passed)

        # Must actually execute test_basic/test_zero and catch wrong logic (not silently pass!)
        bad = verify_python_solution(
            "```python\ndef find_missing(nums):\n    return -1\n```",
            test_code,
            benchmark="kodcode",
        )
        self.assertFalse(bad.passed)
        self.assertEqual(bad.category, "assertion_or_edge_case_fail")

    def test_sandbox_sequential_vs_parallel_exact_parity(self) -> None:
        items = [
            {"task_id": "ok", "completion": "```python\ndef f(x): return x+1\n```", "test_code": "assert f(1)==2"},
            {"task_id": "bad", "completion": "```python\ndef f(x): return x\n```", "test_code": "assert f(1)==2"},
            {"task_id": "hack", "completion": "```python\nimport os; os._exit(0)\n```", "test_code": "assert False"},
            {"task_id": "fmt", "completion": "no code here", "test_code": "assert True"},
        ]
        bench = benchmark_sandbox(items, parallel_backend="thread", gate_max_wall_sec=5.0)
        self.assertTrue(bench["verdict_parity_exact"])
        self.assertTrue(bench["gate_passed"])

    def test_verl_reward_fn_single_and_batch(self) -> None:
        gt_code = json.dumps({"benchmark": "mbppplus", "test_code": "assert double(4) == 8"})
        s_ok = compute_score("mbppplus", "```python\ndef double(x): return 2*x\n```", gt_code)
        self.assertEqual(s_ok["score"], 1.0)
        s_math = compute_score("math500", "Hence \\boxed{\\frac{1}{2}}.", "0.5")
        self.assertEqual(s_math["score"], 1.0)

        batch = compute_score_batch(
            ["mbppplus", "math500", "mbppplus"],
            ["```python\ndef double(x): return 2*x\n```", "Answer: \\boxed{42}", "```python\ndef double(x): return x\n```"],
            [gt_code, "42", gt_code],
            backend="thread",
        )
        self.assertEqual([b["score"] for b in batch], [1.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
