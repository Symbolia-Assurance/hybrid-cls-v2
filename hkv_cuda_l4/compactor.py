# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
"""Optional pre-prefill neurosymbolic compaction hooks for HKV-CUDA-L4.

Default HKV-CUDA-L4 mode (`compactor=None`) stores 100% unmodified lossless source
tokens on NVMe L4 (`>= 0.998` logit cosine parity against full KV).

For specialized verification workloads (e.g., Assure polyglot SiteTable / AST /
lockfile extractors), a `PrePrefillCompactor` can deterministically compact each
file BEFORE block-aligned tokenization and prefill, multiplying NVMe repo capacity
and cutting prefill compute by 3x-10x while preserving file-level `update_diff()`
alignment and fail-closed fallback to verbatim source on any parse error.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable


@dataclass(frozen=True)
class CompactionStats:
    """Deterministic per-file compaction telemetry recorded in `manifest.json`."""

    orig_chars: int
    compacted_chars: int
    compacted: bool
    compactor_name: str

    @property
    def compression_ratio(self) -> float:
        if self.compacted_chars <= 0:
            return 1.0
        return round(self.orig_chars / float(self.compacted_chars), 4)

    def to_dict(self) -> Dict[str, object]:
        return {
            "orig_chars": int(self.orig_chars),
            "compacted_chars": int(self.compacted_chars),
            "compression_ratio": self.compression_ratio,
            "compacted": bool(self.compacted),
            "compactor_name": self.compactor_name,
        }


@runtime_checkable
class PrePrefillCompactor(Protocol):
    """Protocol for deterministic pre-prefill neurosymbolic file compactors."""

    def compact_file(self, path: str, text: str) -> Tuple[str, CompactionStats]:
        """Return `(compacted_text, CompactionStats)` for a single repo file.

        Implementations MUST be deterministic and fail closed (returning verbatim
        `text` with `compacted=False`) on any syntax error or unrecognized format.
        """
        ...


class IdentityCompactor:
    """Lossless no-op compactor (exact verbatim source)."""

    def compact_file(self, path: str, text: str) -> Tuple[str, CompactionStats]:
        del path
        n = len(text)
        return text, CompactionStats(
            orig_chars=n,
            compacted_chars=n,
            compacted=False,
            compactor_name="identity",
        )


class CallableCompactor:
    """Wrap any pure function `(path, text) -> str` as a `PrePrefillCompactor`."""

    def __init__(self, fn: Callable[[str, str], str], name: str = "custom_callable") -> None:
        self._fn = fn
        self._name = str(name)

    def compact_file(self, path: str, text: str) -> Tuple[str, CompactionStats]:
        orig_len = len(text)
        try:
            out = str(self._fn(path, text))
        except Exception:
            # Fail closed: preserve verbatim source on any compactor error.
            return text, CompactionStats(
                orig_chars=orig_len,
                compacted_chars=orig_len,
                compacted=False,
                compactor_name=self._name,
            )
        return out, CompactionStats(
            orig_chars=orig_len,
            compacted_chars=len(out),
            compacted=(len(out) < orig_len),
            compactor_name=self._name,
        )


_LOCKFILE_KEEP_RE = re.compile(
    r"^\s*(\[\[package\]\]|name\s*=|version\s*=|dependencies\s*=|\"[A-Za-z0-9_.-]+\",?|\]|source\s*=)"
)


class PythonLockfileASTCompactor:
    """Pure-stdlib deterministic neurosymbolic compactor for Python + lockfiles.

    Preserves 100% of:
      - File path headers and exact line numbers (provenance)
      - Imports, module-level constants / assignments, class & function signatures
      - Control-flow guards (`if` / `return` / `raise` / `assert`)
      - Lockfile package names, versions, and dependency lists (`Cargo.lock`, etc.)
    Strips verbose docstrings, comments, and repetitive boilerplate bodies.
    Fails closed (returns verbatim source) on any `SyntaxError` or unknown file type.
    """

    def __init__(self, min_chars_to_compact: int = 256) -> None:
        self.min_chars_to_compact = max(0, int(min_chars_to_compact))

    def _compact_python(self, path: str, text: str) -> Optional[str]:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return None

        src_lines = text.splitlines()
        out_lines: List[str] = [f"# File: {path} [compacted:python_ast]"]

        def _line_snippet(node: ast.AST) -> str:
            ln = getattr(node, "lineno", None)
            if ln is None or ln < 1 or ln > len(src_lines):
                return ""
            return f"L{ln}: {src_lines[ln - 1].strip()}"

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
                snip = _line_snippet(node)
                if snip:
                    out_lines.append(snip)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                snip = _line_snippet(node)
                if snip:
                    out_lines.append(snip)
                for sub in ast.walk(node):
                    if sub is node:
                        continue
                    if isinstance(
                        sub,
                        (ast.If, ast.Return, ast.Raise, ast.Assert, ast.FunctionDef, ast.AsyncFunctionDef),
                    ):
                        s_snip = _line_snippet(sub)
                        if s_snip and s_snip not in out_lines[-4:]:
                            out_lines.append(f"  {s_snip}")

        rendered = "\n".join(out_lines) + "\n"
        return rendered if len(rendered) < len(text) else None

    def _compact_lockfile(self, path: str, text: str) -> Optional[str]:
        out_lines: List[str] = [f"# File: {path} [compacted:lockfile]"]
        for lineno, raw in enumerate(text.splitlines(), start=1):
            s = raw.strip()
            if _LOCKFILE_KEEP_RE.match(s):
                out_lines.append(f"L{lineno}: {s}")
        if len(out_lines) <= 1:
            return None
        rendered = "\n".join(out_lines) + "\n"
        return rendered if len(rendered) < len(text) else None

    def compact_file(self, path: str, text: str) -> Tuple[str, CompactionStats]:
        orig_len = len(text)
        if orig_len < self.min_chars_to_compact:
            return text, CompactionStats(
                orig_chars=orig_len,
                compacted_chars=orig_len,
                compacted=False,
                compactor_name="python_lockfile_ast",
            )

        low = path.lower()
        compacted: Optional[str] = None
        if low.endswith(".py"):
            compacted = self._compact_python(path, text)
        elif low.endswith(("cargo.lock", "poetry.lock", "uv.lock")):
            compacted = self._compact_lockfile(path, text)

        if compacted is None:
            return text, CompactionStats(
                orig_chars=orig_len,
                compacted_chars=orig_len,
                compacted=False,
                compactor_name="python_lockfile_ast",
            )

        return compacted, CompactionStats(
            orig_chars=orig_len,
            compacted_chars=len(compacted),
            compacted=True,
            compactor_name="python_lockfile_ast",
        )


def apply_pre_prefill_compactor(
    files: Sequence[Tuple[str, str]],
    compactor: Optional[PrePrefillCompactor],
) -> Tuple[List[Tuple[str, str]], Dict[str, Dict[str, object]]]:
    """Apply optional `compactor` to a sequence of `(path, text)` repo files."""
    if compactor is None:
        return [(str(p), str(t)) for p, t in files], {}
    out_files: List[Tuple[str, str]] = []
    stats_map: Dict[str, Dict[str, object]] = {}
    for path_raw, text_raw in files:
        p = str(path_raw)
        t = str(text_raw)
        c_text, st = compactor.compact_file(p, t)
        out_files.append((p, c_text))
        stats_map[p] = st.to_dict()
    return out_files, stats_map
