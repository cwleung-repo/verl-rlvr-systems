"""Single-file interactive HTML + inline XML-valid SVG report for Cohere portfolio showcase.

Renders strictly from real JSON artifacts (or marks sections NOT YET RUN explicitly):
  1. 5-Segment RL Step Decomposition Stacked Bar SVG (`Opt-0 -> Opt-4`)
  2. Raw vs. Effective Gradient tok/s Comparison SVG
  3. M0 -> M1 -> M2 -> M3 Capability Table (EvalPlus n=542, MATH-500 OOD n=200, Exact McNemar p, 95% CI)
  4. 5-Way Mutually Exclusive Error Taxonomy Stacked SVG
  5. Trainer–Rollout Logprob Numerical Parity Audit Card
"""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any, Sequence

SEGMENT_COLORS = {
    "gen": "#38bdf8",
    "reward": "#f59e0b",
    "log_prob": "#a78bfa",
    "update_actor": "#34d399",
    "sync_sleep": "#fb7185",
}

TAXONOMY_COLORS = {
    "passed": "#22c55e",
    "assertion_or_edge_case_fail": "#f59e0b",
    "runtime_or_timeout_error": "#f97316",
    "syntax_or_import_error": "#ef4444",
    "format_or_extract_error": "#94a3b8",
}


def render_step_breakdown_svg(ladder_rows: Sequence[dict[str, Any]]) -> str:
    """Render an XML-valid inline SVG stacked horizontal bar chart for Opt-0..Opt-4 step segments."""
    if not ladder_rows:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="80"><text x="20" y="45" fill="#94a3b8" font-size="14">No profiling ladder data recorded yet (Not yet run).</text></svg>'

    max_sec = max(float(r["mean_step_sec"]) for r in ladder_rows) or 1.0
    row_h = 46
    top_pad = 44
    left_pad = 165
    bar_w = 470
    height = top_pad + len(ladder_rows) * row_h + 24

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 {height}" width="100%" role="img" aria-label="5-Segment RL Step Decomposition">',
        f'<rect width="780" height="{height}" rx="10" fill="#0f172a"/>',
    ]
    # Legend
    lx = left_pad
    for seg, col in SEGMENT_COLORS.items():
        parts.append(f'<rect x="{lx}" y="12" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 17}" y="22" fill="#cbd5e1" font-size="11" font-family="ui-monospace, monospace">{escape(seg)}</text>')
        lx += 98 if seg != "update_actor" else 116

    for idx, r in enumerate(ladder_rows):
        y = top_pad + idx * row_h
        label = escape(str(r["stage"]))
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 20}" text-anchor="end" fill="#e2e8f0" '
            f'font-size="12" font-family="ui-monospace, monospace">{label}</text>'
        )
        cur_x = float(left_pad)
        segs = r["segments_sec"]
        for seg, col in SEGMENT_COLORS.items():
            val = float(segs.get(seg, 0.0))
            w = (val / max_sec) * bar_w
            if w > 0.5:
                parts.append(
                    f'<rect x="{cur_x:.1f}" y="{y + 4}" width="{w:.1f}" height="24" fill="{col}">'
                    f'<title>{label} | {seg}: {val:.2f}s</title></rect>'
                )
            cur_x += w
        spd = float(r.get("step_speedup_vs_opt0", 1.0))
        tot = float(r["mean_step_sec"])
        parts.append(
            f'<text x="{cur_x + 8:.1f}" y="{y + 20}" fill="#f8fafc" font-size="12" '
            f'font-family="ui-monospace, monospace">{tot:.1f}s ({spd:.2f}x)</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_taxonomy_svg(arm_taxonomies: Sequence[tuple[str, dict[str, Any]]]) -> str:
    """Render a 100%-stacked horizontal bar chart of the 5-way Error Taxonomy across M0..M3."""
    if not arm_taxonomies:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="80"><text x="20" y="45" fill="#94a3b8" font-size="14">No error taxonomy data recorded yet (Not yet run).</text></svg>'

    row_h = 44
    top_pad = 44
    left_pad = 150
    bar_w = 500
    height = top_pad + len(arm_taxonomies) * row_h + 24

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 {height}" width="100%" role="img" aria-label="Error Taxonomy Shift">',
        f'<rect width="780" height="{height}" rx="10" fill="#0f172a"/>',
    ]
    short_names = {
        "passed": "passed",
        "assertion_or_edge_case_fail": "assert_fail",
        "runtime_or_timeout_error": "runtime/to",
        "syntax_or_import_error": "syntax/imp",
        "format_or_extract_error": "format_err",
    }
    lx = left_pad
    for cat, col in TAXONOMY_COLORS.items():
        parts.append(f'<rect x="{lx}" y="12" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 16}" y="22" fill="#cbd5e1" font-size="11" font-family="ui-monospace, monospace">{short_names[cat]}</text>')
        lx += 106

    for idx, (arm_name, tax) in enumerate(arm_taxonomies):
        y = top_pad + idx * row_h
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 20}" text-anchor="end" fill="#e2e8f0" '
            f'font-size="12" font-family="ui-monospace, monospace">{escape(arm_name)}</text>'
        )
        cur_x = float(left_pad)
        pcts = tax.get("pcts", {})
        for cat, col in TAXONOMY_COLORS.items():
            pct = float(pcts.get(cat, 0.0))
            w = (pct / 100.0) * bar_w
            if w > 0.5:
                parts.append(
                    f'<rect x="{cur_x:.1f}" y="{y + 4}" width="{w:.1f}" height="24" fill="{col}">'
                    f'<title>{escape(arm_name)} | {cat}: {pct:.1f}%</title></rect>'
                )
            cur_x += w
        pass_pct = float(pcts.get("passed", 0.0))
        parts.append(
            f'<text x="{left_pad + bar_w + 10}" y="{y + 20}" fill="#86efac" font-size="12" '
            f'font-family="ui-monospace, monospace">{pass_pct:.1f}% pass</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def build_html_report(
    *,
    title: str = "verl-rlvr-systems — Post-Training Capability & RL Profiling Report",
    status_badge: str = "MEASURED",
    ladder: dict[str, Any] | None = None,
    parity: dict[str, Any] | None = None,
    arm_rows: Sequence[dict[str, Any]] = (),
    arm_taxonomies: Sequence[tuple[str, dict[str, Any]]] = (),
) -> str:
    """Assemble a self-contained single-file HTML report with inline SVGs."""
    ladder_svg = render_step_breakdown_svg(ladder["rows"] if ladder else [])
    tax_svg = render_taxonomy_svg(arm_taxonomies)

    arm_trs = []
    for r in arm_rows:
        arm_trs.append(
            "<tr>"
            f"<td><code>{escape(str(r.get('arm', '')))}</code></td>"
            f"<td>{escape(str(r.get('evalplus_pass1', '—')))}</td>"
            f"<td>{escape(str(r.get('delta_pp', '—')))}</td>"
            f"<td>{escape(str(r.get('mcnemar_p', '—')))}</td>"
            f"<td>{escape(str(r.get('ci_95', '—')))}</td>"
            f"<td>{escape(str(r.get('math500_ood', '—')))}</td>"
            "</tr>"
        )
    if not arm_trs:
        arm_trs.append('<tr><td colspan="6" style="color:#94a3b8;">Not yet run — awaiting Colab GPU execution.</td></tr>')

    parity_html = (
        f"<pre>{escape(json.dumps(parity, indent=2))}</pre>"
        if parity
        else '<p style="color:#94a3b8;">Trainer–Rollout numerical parity audit not yet run.</p>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:32px; line-height:1.55; }}
  .wrap {{ max-width:960px; margin:0 auto; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; background:#1e293b; color:#38bdf8; font-size:12px; font-weight:600; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:20px; margin:20px 0; }}
  h1 {{ font-size:24px; margin:8px 0 4px; }}
  h2 {{ font-size:17px; color:#7dd3fc; margin-top:0; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; font-weight:600; }}
  pre {{ background:#020617; padding:14px; border-radius:8px; overflow-x:auto; font-size:12px; color:#cbd5e1; }}
</style>
</head>
<body>
<div class="wrap">
  <span class="badge">{escape(status_badge)}</span>
  <h1>{escape(title)}</h1>
  <div class="card">
    <h2>1. Capability Ablation (EvalPlus n=542 + MATH-500 OOD n=200)</h2>
    <table>
      <thead><tr><th>Arm</th><th>EvalPlus+ Pass@1</th><th>Δ vs SFT</th><th>Exact McNemar p</th><th>95% Bootstrap CI</th><th>MATH-500 OOD</th></tr></thead>
      <tbody>{"".join(arm_trs)}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>2. 5-Stage RL Step Profiling Ladder (Opt-0 &rarr; Opt-4)</h2>
    {ladder_svg}
  </div>
  <div class="card">
    <h2>3. 5-Way Mutually Exclusive Error Taxonomy Shift</h2>
    {tax_svg}
  </div>
  <div class="card">
    <h2>4. Trainer–Rollout Logprob Numerical Parity Audit</h2>
    {parity_html}
  </div>
</div>
</body>
</html>
"""


def write_html_report(out_path: Path, **kwargs: Any) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html_report(**kwargs), encoding="utf-8")
    return out_path
