"""Hardened isolated Python code verifier with 5-way mutually exclusive Error Taxonomy.

Anti-reward-hacking & isolation guarantees:
  1. Per-execution random UUID pass sentinel printed strictly AFTER all assertions succeed
     (defeats `sys.exit(0)` and `os._exit(0)` reward hacking).
  2. Minimal sanitized subprocess environment (no HF_TOKEN, HOME, or host secrets).
  3. POSIX `resource.setrlimit` CPU & memory caps inside child process (Linux + macOS safe).
  4. `start_new_session=True` + `os.killpg(..., SIGKILL)` on timeout so forked children die cleanly.
  5. Pure Python stdlib (zero torch/ray imports) for deterministic local unit tests and remote RLVR.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover (non-POSIX)
    resource = None  # type: ignore[assignment]

TAXONOMY_CATEGORIES = (
    "passed",
    "assertion_or_edge_case_fail",
    "runtime_or_timeout_error",
    "syntax_or_import_error",
    "format_or_extract_error",
)

_THINK_RE = re.compile(r"(?:<think>.*?</think>|<\|channel>thought.*?<channel\|>)", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:python3|python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_SYNTAX_ERR_RE = re.compile(
    r"\b(SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError|NameError)\b"
)
_ASSERT_ERR_RE = re.compile(r"\bAssertionError\b|^FAIL:\s|\bFAILED\s*\(failures=", re.MULTILINE)


@dataclass
class VerifyResult:
    passed: bool
    category: str
    extraction_mode: str
    returncode: int
    wall_sec: float
    error_head: str
    binary_reward: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def strip_reasoning_blocks(text: str) -> str:
    """Remove closed/unclosed reasoning blocks (`<think>...</think>`, `<|channel>thought...`) before extraction."""
    cleaned = _THINK_RE.sub("", text or "")
    for marker in ("<think>", "<|channel>thought"):
        idx = cleaned.find(marker)
        if idx != -1:
            cleaned = cleaned[:idx]
    for tok in ("<|im_end|>", "<|endoftext|>", "<turn|>", "<|turn>model", "<eos>"):
        cleaned = cleaned.replace(tok, "")
    return cleaned.strip()


def extract_python_code(text: str, entry_point: str = "") -> tuple[str, str]:
    """Extract executable Python code from model completion -> `(code, extraction_mode)`."""
    cleaned = strip_reasoning_blocks(text)
    if not cleaned:
        return "", "empty"

    blocks = [m.group(1).rstrip() for m in _FENCE_RE.finditer(cleaned) if m.group(1).strip()]
    if blocks:
        if entry_point:
            ep_pat = re.compile(rf"\bdef\s+{re.escape(entry_point)}\s*\(")
            matching = [b for b in blocks if ep_pat.search(b)]
            if matching:
                return matching[-1], "fenced"
        return max(blocks, key=len), "fenced"

    m_open = re.search(r"```(?:python3|python|py)?\s*\n(.*)", cleaned, re.DOTALL | re.IGNORECASE)
    if m_open and m_open.group(1).strip():
        return m_open.group(1).rstrip(), "fenced"

    lines = cleaned.splitlines()
    for i, line in enumerate(lines):
        s = line.lstrip()
        if s.startswith(("def ", "import ", "class ", "async def ", "@")) or re.match(
            r"^from\s+[A-Za-z_][A-Za-z0-9_.]*\s+import\s+", s
        ):
            raw_code = "\n".join(lines[i:]).rstrip()
            if raw_code.strip():
                return raw_code, "raw_def"

    return "", "empty"


def _classify_failure(returncode: int, stderr: str, stdout: str, timed_out: bool) -> tuple[str, str]:
    if timed_out:
        return "runtime_or_timeout_error", "TimeoutExpired"
    combined = (stderr or "") + "\n" + (stdout or "")
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
    head = lines[-1][:180] if lines else f"exit_code={returncode}"
    if _SYNTAX_ERR_RE.search(combined):
        return "syntax_or_import_error", head
    if _ASSERT_ERR_RE.search(combined):
        return "assertion_or_edge_case_fail", head
    return "runtime_or_timeout_error", head


def _make_preexec_limits(cpu_sec: int, mem_mb: int) -> Any:
    """Build a POSIX child-process preexec_fn setting new session + resource limits."""
    def _apply() -> None:
        os.setsid()
        if resource is None:
            return
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            cap = cpu_sec if hard == resource.RLIM_INFINITY else min(cpu_sec, hard)
            resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
        except Exception:
            pass
        # RLIMIT_AS works reliably on Linux (Colab); macOS raises ValueError on small RLIMIT_AS
        if sys.platform.startswith("linux") and mem_mb > 0:
            try:
                mem_bytes = mem_mb * 1024 * 1024
                _, hard = resource.getrlimit(resource.RLIMIT_AS)
                cap = mem_bytes if hard == resource.RLIM_INFINITY else min(mem_bytes, hard)
                resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
            except Exception:
                pass
    return _apply


def verify_python_solution(
    completion_or_code: str,
    test_code: str,
    benchmark: str = "assert_suite",
    entry_point: str = "",
    *,
    is_raw_code: bool = False,
    prepend_prompt: str = "",
    timeout_sec: float = 5.0,
    mem_limit_mb: int = 1024,
) -> VerifyResult:
    """Execute candidate Python code against unit tests in an isolated subprocess."""
    t0 = time.perf_counter()
    if is_raw_code:
        code = (completion_or_code or "").rstrip()
        mode = "raw_code" if code.strip() else "empty"
    else:
        code, mode = extract_python_code(completion_or_code, entry_point=entry_point)

    if not code.strip():
        return VerifyResult(
            passed=False,
            category="format_or_extract_error",
            extraction_mode=mode,
            returncode=-2,
            wall_sec=round(time.perf_counter() - t0, 4),
            error_head="no_python_code_extracted",
            binary_reward=0.0,
        )

    full_code = code
    if prepend_prompt and entry_point:
        if not re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", code):
            full_code = prepend_prompt.rstrip() + "\n" + code

    try:
        compile(full_code, "<candidate>", "exec")
    except SyntaxError as exc:
        return VerifyResult(
            passed=False,
            category="syntax_or_import_error",
            extraction_mode=mode,
            returncode=-3,
            wall_sec=round(time.perf_counter() - t0, 4),
            error_head=f"SyntaxError: {exc.msg} (line {exc.lineno})",
            binary_reward=0.0,
        )

    pass_sentinel = f"__VERL_RLVR_OK_{uuid.uuid4().hex}__"
    bm = benchmark.lower().strip()
    use_pytest = False
    if bm == "humanevalplus":
        script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\nprint({pass_sentinel!r})\n"
    elif bm in ("mbppplus", "assert_suite", "acecode"):
        script = f"{full_code}\n\n{test_code}\nprint({pass_sentinel!r})\n"
    elif bm == "kodcode":
        # KodCode tests use `def test_*(): ...` and often `from solution import ...`
        if "import pytest" in test_code or "from pytest" in test_code or "@pytest" in test_code:
            use_pytest = True
            script = test_code
        else:
            script = (
                "import inspect, sys\n"
                "sys.path.insert(0, '.')\n"
                f"{full_code}\n\n"
                f"{test_code}\n\n"
                "_test_fns = [v for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]\n"
                "if not _test_fns:\n"
                "    raise RuntimeError('no_test_functions_found')\n"
                "for _fn in _test_fns:\n"
                "    _fn()\n"
                f"print({pass_sentinel!r})\n"
            )
    elif bm == "bigcodebench":
        script = (
            "import sys, unittest\n"
            f"{full_code}\n\n"
            f"{test_code}\n\n"
            "if __name__ == '__main__':\n"
            "    res = unittest.main(verbosity=0, exit=False)\n"
            "    if res.result.wasSuccessful():\n"
            f"        print({pass_sentinel!r})\n"
            "    else:\n"
            "        sys.exit(1)\n"
        )
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark!r}")

    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }

    with tempfile.TemporaryDirectory(prefix="verl_sbx_") as tmpdir:
        clean_env["TMPDIR"] = tmpdir
        # Always write solution.py so KodCode tests using `from solution import ...` resolve cleanly
        (Path(tmpdir) / "solution.py").write_text(full_code, encoding="utf-8")
        if use_pytest:
            test_path = Path(tmpdir) / "test_solution.py"
            test_path.write_text(
                "import sys\nsys.path.insert(0, '.')\nfrom solution import *\n\n" + test_code,
                encoding="utf-8",
            )
            runner_path = Path(tmpdir) / "run_pytest_guard.py"
            runner_path.write_text(
                "import sys, pytest\n"
                f"rc = int(pytest.main(['-q', '--tb=short', '-o', 'cache_dir=/tmp/pytest_cache_sbx', {str(test_path)!r}]))\n"
                "if rc == 0:\n"
                f"    print({pass_sentinel!r})\n"
                "sys.exit(rc)\n",
                encoding="utf-8",
            )
            exec_target = runner_path
        else:
            script_path = Path(tmpdir) / "solution_test.py"
            script_path.write_text(script, encoding="utf-8")
            exec_target = script_path

        cpu_cap = max(2, int(timeout_sec) + 1)
        proc = subprocess.Popen(
            [sys.executable, "-B", str(exec_target)],
            cwd=tmpdir,
            env=clean_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=_make_preexec_limits(cpu_cap, mem_limit_mb),
        )
        try:
            out, err = proc.communicate(timeout=timeout_sec)
            timed_out = False
            rc = int(proc.returncode or 0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.communicate()
            timed_out = True
            rc = -9
            out = ""
            err = "TimeoutExpired"

    wall = round(time.perf_counter() - t0, 4)
    sentinel_hit = pass_sentinel in (out or "")
    if not timed_out and rc == 0 and sentinel_hit:
        return VerifyResult(
            passed=True,
            category="passed",
            extraction_mode=mode,
            returncode=0,
            wall_sec=wall,
            error_head="",
            binary_reward=1.0,
        )

    if not timed_out and rc == 0 and not sentinel_hit:
        cat, head = "runtime_or_timeout_error", "early_exit_without_passing_tests"
    else:
        cat, head = _classify_failure(rc, err, out, timed_out)

    return VerifyResult(
        passed=False,
        category=cat,
        extraction_mode=mode,
        returncode=rc,
        wall_sec=wall,
        error_head=head,
        binary_reward=0.0,
    )
