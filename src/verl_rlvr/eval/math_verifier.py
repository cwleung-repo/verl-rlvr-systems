"""Pure-stdlib MATH-500 OOD forgetting-guard verifier (\\boxed{} extraction + canonical matching)."""

from __future__ import annotations

from fractions import Fraction
import re
from typing import Any

from verl_rlvr.sandbox.code_verifier import strip_reasoning_blocks

_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")


def extract_last_boxed(text: str) -> str | None:
    """Extract the content inside the last balanced `\\boxed{...}` expression."""
    cleaned = strip_reasoning_blocks(text)
    idx = cleaned.rfind("\\boxed{")
    if idx == -1:
        # Fallback: check unstripped text in case model boxed inside reasoning block
        idx = (text or "").rfind("\\boxed{")
        if idx == -1:
            return None
        cleaned = text

    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(cleaned) and depth > 0:
        ch = cleaned[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return cleaned[start : pos - 1].strip()


def normalize_math_answer(expr: str) -> str:
    """Normalize LaTeX math strings into canonical form for exact/numeric comparison."""
    s = (expr or "").strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\%", "%")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    # Convert simple \frac{a}{b} -> (a)/(b)
    prev = None
    while prev != s:
        prev = s
        s = _FRAC_RE.sub(r"(\1)/(\2)", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", "", s)
    # Remove trailing punctuation or thousands separators in plain numbers
    s = s.rstrip(".")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    return s


def _try_numeric(norm: str) -> float | None:
    try:
        # Handle (a)/(b) or a/b
        m = re.fullmatch(r"\(?(-?\d+)\)?/\(?(-?\d+)\)?", norm)
        if m:
            den = int(m.group(2))
            if den == 0:
                return None
            return float(Fraction(int(m.group(1)), den))
        return float(norm)
    except Exception:
        return None


def verify_math_answer(completion: str, ground_truth: str, *, tol: float = 1e-6) -> dict[str, Any]:
    """Grade a MATH-500 completion against ground truth without external CAS dependencies."""
    extracted = extract_last_boxed(completion)
    if extracted is None:
        return {"passed": False, "extracted": None, "reason": "no_boxed_answer"}

    pred_norm = normalize_math_answer(extracted)
    gt_norm = normalize_math_answer(ground_truth)
    if pred_norm == gt_norm:
        return {"passed": True, "extracted": extracted, "reason": "exact_match"}

    p_num = _try_numeric(pred_norm)
    g_num = _try_numeric(gt_norm)
    if p_num is not None and g_num is not None:
        if abs(p_num - g_num) <= tol * max(1.0, abs(g_num)):
            return {"passed": True, "extracted": extracted, "reason": "numeric_match"}

    return {"passed": False, "extracted": extracted, "reason": "wrong_answer"}
