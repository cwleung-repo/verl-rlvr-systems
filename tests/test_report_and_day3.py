"""Unit tests for Day 3-4 SFT/RL builders and standalone HTML + XML-valid SVG report generator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from verl_rlvr.profiling.step_profiler import (
    build_optimization_ladder,
    parse_verl_timing_dict,
    summarize_opt_stage,
)
from verl_rlvr.report.html_report import (
    build_html_report,
    render_step_breakdown_svg,
    render_taxonomy_svg,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_day3_module():
    spec = importlib.util.spec_from_file_location(
        "run_day3_filter_and_sft",
        REPO_ROOT / "scripts" / "colab" / "run_day3_filter_and_sft.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestReportAndDay3(unittest.TestCase):
    def test_assistant_only_masking(self) -> None:
        mod = _load_day3_module()
        labels = mod.mask_assistant_only_labels([1, 2, 3, 4, 5], prompt_len=2)
        self.assertEqual(labels, [-100, -100, 3, 4, 5])
        with self.assertRaises(ValueError):
            mod.mask_assistant_only_labels([1, 2], prompt_len=5)

    def test_day3_dataset_builder(self) -> None:
        mod = _load_day3_module()
        probes = [
            {
                "task_id": f"k_{i}",
                "prompt": "Problem " + ("abc " * (10 + (i % 6) * 20)),
                "tests": "assert True",
                "n_passed": i % 9,
                "n_samples": 8,
                "verified_solution": "```python\ndef f(): return 1\n```" if (i % 9) > 0 else "",
            }
            for i in range(45)
        ]
        out = mod.build_sft_and_rl_datasets(probes, rl_target_size=20, sft_target_size=15, batch_size=5)
        self.assertEqual(len(out["rl_rows"]), 20)
        self.assertEqual(len(out["rl_rows_bucketed"]), 20)
        self.assertEqual(len(out["sft_rows"]), 15)

    def test_svg_charts_are_xml_valid_and_html_renders(self) -> None:
        r0 = parse_verl_timing_dict(
            {"timing_s/gen": 40.0, "timing_s/reward": 10.0, "timing_s/old_log_prob": 5.0, "timing_s/update_actor": 15.0},
            step=1, raw_tokens=32768, effective_grad_tokens=16384, peak_vram_gib=24.0,
        )
        r4 = parse_verl_timing_dict(
            {"timing_s/gen": 15.0, "timing_s/reward": 1.5, "timing_s/old_log_prob": 2.0, "timing_s/update_actor": 5.0, "timing_s/sleep": 0.5},
            step=1, raw_tokens=32768, effective_grad_tokens=29491, peak_vram_gib=30.0,
        )
        ladder = build_optimization_ladder(
            [
                summarize_opt_stage("opt0_baseline", [r0, r0], skip_warmup_steps=1),
                summarize_opt_stage("opt4_bucket_dapo", [r4, r4], skip_warmup_steps=1),
            ]
        )
        step_svg = render_step_breakdown_svg(ladder["rows"])
        ET.fromstring(step_svg)  # Raises ParseError if invalid XML

        tax_svg = render_taxonomy_svg(
            [
                ("M0_Base", {"pcts": {"passed": 42.0, "assertion_or_edge_case_fail": 30.0, "runtime_or_timeout_error": 10.0, "syntax_or_import_error": 12.0, "format_or_extract_error": 6.0}}),
                ("M3_DAPO", {"pcts": {"passed": 58.0, "assertion_or_edge_case_fail": 28.0, "runtime_or_timeout_error": 8.0, "syntax_or_import_error": 5.0, "format_or_extract_error": 1.0}}),
            ]
        )
        ET.fromstring(tax_svg)

        html = build_html_report(ladder=ladder, parity={"parity_status": "PASS_TIGHT", "p99_abs_delta_logp": 0.004})
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("opt4_bucket_dapo", html)
        self.assertIn("PASS_TIGHT", html)


if __name__ == "__main__":
    unittest.main()
