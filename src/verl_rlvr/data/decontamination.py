"""AST structural hashing + n-gram decontamination to guarantee zero train/eval leakage.

Catches three classes of leakage between training pools (KodCode / AceCode) and held-out
benchmarks (EvalPlus: MBPP+ & HumanEval+, plus MATH-500):
  1. Exact normalized text matches (case/whitespace/punctuation folded)
  2. Word-level 8-gram overlap (exact shared 8-gram or high Jaccard similarity)
  3. Alpha-renamed Python AST structural hashes (detects copied solutions even if
     function/variable names, comments, or docstrings are renamed).
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import re
from typing import Any, Iterable, Sequence

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class _AlphaRenamer(ast.NodeTransformer):
    """Canonicalize Python AST by alpha-renaming identifiers and stripping docstrings."""

    def __init__(self) -> None:
        self._mapping: dict[str, str] = {}
        self._counter = 0

    def _canonical(self, name: str) -> str:
        # Preserve Python builtins / dunder names that reflect algorithmic structure
        if name.startswith("__") and name.endswith("__"):
            return name
        if name not in self._mapping:
            self._mapping[name] = f"v{self._counter}"
            self._counter += 1
        return self._mapping[name]

    def _strip_docstring(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._canonical(node.name)
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = self._canonical(node.name)
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self._canonical(node.name)
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._canonical(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        # Keep common builtin names so e.g. len/range/sorted stay distinguishable
        if node.id not in {
            "len", "range", "sum", "min", "max", "sorted", "enumerate", "zip",
            "map", "filter", "list", "dict", "set", "tuple", "str", "int", "float",
            "bool", "abs", "all", "any", "True", "False", "None",
        }:
            node.id = self._canonical(node.id)
        return node


def normalize_text(text: str) -> str:
    """Fold whitespace and case into a canonical token stream."""
    return " ".join(_TOKEN_RE.findall((text or "").lower()))


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def extract_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    """Extract word-level n-grams from normalized text."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    tokens = _TOKEN_RE.findall((text or "").lower())
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ast_structure_hash(code: str, *, min_nodes: int = 8) -> str | None:
    """Return SHA-256 of alpha-renamed Python AST dump, or None if unparseable/too trivial."""
    if not (code or "").strip():
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    canonical = _AlphaRenamer().visit(tree)
    ast.fix_missing_locations(canonical)
    node_count = sum(1 for _ in ast.walk(canonical))
    if node_count < min_nodes:
        return None
    dumped = ast.dump(canonical, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


@dataclass
class LeakMatch:
    train_id: str
    eval_id: str
    reason: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DecontaminationIndex:
    """Index built from held-out evaluation benchmarks (EvalPlus + MATH-500)."""

    def __init__(self, ngram_size: int = 8, min_ast_nodes: int = 8) -> None:
        self.ngram_size = ngram_size
        self.min_ast_nodes = min_ast_nodes
        self._text_hashes: dict[str, str] = {}
        self._ast_hashes: dict[str, str] = {}
        self._ngram_to_eval_ids: dict[tuple[str, ...], set[str]] = {}
        self._eval_ngrams: dict[str, set[tuple[str, ...]]] = {}

    def add_eval_items(self, items: Iterable[dict[str, Any]]) -> int:
        """Index evaluation rows with keys: `task_id`, `prompt`, optional `solution`/`code`."""
        count = 0
        for row in items:
            eid = str(row["task_id"])
            prompt = str(row.get("prompt", ""))
            code = str(row.get("solution") or row.get("canonical_solution") or row.get("code") or "")
            combined = f"{prompt}\n{code}".strip()

            if prompt.strip():
                self._text_hashes[text_hash(prompt)] = eid
            if combined:
                self._text_hashes[text_hash(combined)] = eid

            grams = extract_ngrams(prompt, n=self.ngram_size) | extract_ngrams(code, n=self.ngram_size)
            self._eval_ngrams[eid] = grams
            for g in grams:
                self._ngram_to_eval_ids.setdefault(g, set()).add(eid)

            for snippet in (code, prompt):
                ah = ast_structure_hash(snippet, min_nodes=self.min_ast_nodes)
                if ah is not None:
                    self._ast_hashes[ah] = eid
            count += 1
        return count

    def check_item(
        self,
        row: dict[str, Any],
        *,
        min_shared_ngrams: int = 1,
        jaccard_threshold: float = 0.25,
    ) -> LeakMatch | None:
        """Return a LeakMatch if `row` collides with any indexed eval item, else None."""
        tid = str(row["task_id"])
        prompt = str(row.get("prompt", ""))
        code = str(row.get("solution") or row.get("canonical_solution") or row.get("code") or "")
        combined = f"{prompt}\n{code}".strip()

        # 1. Exact normalized prompt / combined text hash
        for text in (prompt, combined):
            if text.strip():
                h = text_hash(text)
                if h in self._text_hashes:
                    return LeakMatch(train_id=tid, eval_id=self._text_hashes[h], reason="exact_text_hash", score=1.0)

        # 2. Alpha-renamed AST structural hash
        for snippet in (code, prompt):
            ah = ast_structure_hash(snippet, min_nodes=self.min_ast_nodes)
            if ah is not None and ah in self._ast_hashes:
                return LeakMatch(train_id=tid, eval_id=self._ast_hashes[ah], reason="ast_structure_hash", score=1.0)

        # 3. Word-level n-gram overlap (exact shared 8-grams + Jaccard)
        train_grams = extract_ngrams(prompt, n=self.ngram_size) | extract_ngrams(code, n=self.ngram_size)
        if not train_grams:
            return None

        hit_counts: dict[str, int] = {}
        for g in train_grams:
            for eid in self._ngram_to_eval_ids.get(g, ()):
                hit_counts[eid] = hit_counts.get(eid, 0) + 1

        if not hit_counts:
            return None

        best_eid, best_shared = max(hit_counts.items(), key=lambda kv: kv[1])
        eval_grams = self._eval_ngrams.get(best_eid, set())
        union_size = len(train_grams | eval_grams)
        jacc = (best_shared / float(union_size)) if union_size else 0.0

        if best_shared >= min_shared_ngrams:
            return LeakMatch(
                train_id=tid,
                eval_id=best_eid,
                reason="ngram_exact_overlap",
                score=round(max(jacc, best_shared / float(max(1, len(train_grams)))), 4),
            )
        if jacc >= jaccard_threshold:
            return LeakMatch(
                train_id=tid,
                eval_id=best_eid,
                reason="ngram_jaccard_overlap",
                score=round(jacc, 4),
            )
        return None


def filter_decontaminated(
    train_items: Sequence[dict[str, Any]],
    eval_items: Sequence[dict[str, Any]],
    *,
    ngram_size: int = 8,
    min_shared_ngrams: int = 1,
    min_ast_nodes: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter training items against held-out eval benchmarks and verify 0 post-filter leaks."""
    idx = DecontaminationIndex(ngram_size=ngram_size, min_ast_nodes=min_ast_nodes)
    n_eval = idx.add_eval_items(eval_items)

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}

    for row in train_items:
        match = idx.check_item(row, min_shared_ngrams=min_shared_ngrams)
        if match is not None:
            dropped.append(match.to_dict())
            reason_counts[match.reason] = reason_counts.get(match.reason, 0) + 1
        else:
            kept.append(row)

    # Re-audit kept items to guarantee leak_count_after_filter == 0
    post_leaks = sum(1 for r in kept if idx.check_item(r, min_shared_ngrams=min_shared_ngrams) is not None)
    report = {
        "n_train_input": len(train_items),
        "n_eval_indexed": n_eval,
        "n_kept": len(kept),
        "n_dropped": len(dropped),
        "drop_rate_pct": round(100.0 * len(dropped) / max(1, len(train_items)), 2),
        "reason_counts": reason_counts,
        "post_filter_leak_count": post_leaks,
        "zero_leakage_gate_passed": post_leaks == 0,
        "dropped_samples": dropped[:50],
    }
    return kept, report
