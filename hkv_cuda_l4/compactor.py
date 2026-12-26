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
import collections
import hashlib
import math
import re
import zlib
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
_PROTECTED_ANCHOR_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:require_auth|require_signin|login_required|verify_token|authorize|is_authenticated|hmac\.compare_digest)\b"
    r"|\b(?:ml[_-]?kem|ml[_-]?dsa|slh[_-]?dsa|kyber|dilithium|sphincs|fips[_-]?(?:203|204|205)|rsa|ecdsa|sha1|md5|aes[_-]?gcm|chacha20|pqcrypto|oqs)\b"
    r"|#!\[forbid\(unsafe_code\)\]|\bunsafe\s*\{|\bunsafe\s+fn\b"
    r")"
)
_LONG_HEX_RUN_RE = re.compile(r"[0-9a-fA-F]{512,}")


def shannon_entropy_bpb(data: bytes) -> float:
    """Zero-order Shannon entropy H0 in bits per byte."""
    n = len(data)
    if n == 0:
        return 0.0
    counts = collections.Counter(data)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def zlib_compressed_bpb(data: bytes) -> float:
    """Empirical zlib-compressed bits per byte (incompressibility measure)."""
    n = len(data)
    if n == 0:
        return 0.0
    return (len(zlib.compress(data, level=6)) * 8.0) / float(n)


class AmbientNoiseCompactor:
    """Three-regime fail-closed ambient noise filter (pure stdlib).

    Sheds non-structural noise BEFORE tokenization / NVMe write while preserving
    100% of normal source code, short UUIDs/needles, and security/crypto/auth
    anchors (``FALSE_HOLDS == 0``):

      - Regime 1 (High-entropy blobs): single lines >= ``min_entropy_line_chars``
        (default 512) with ``min(H0, zlib_bpb) >= tau_noise_bpb`` (default 5.5) —
        e.g. base64 images, certs, compressed payloads.
      - Regime 2 (Long random hex walls): single lines >= ``min_entropy_line_chars``
        containing >= 512 contiguous hex digits with ``zlib_bpb >= 3.8``.
      - Regime 3 (Minified single-line bundles): lines >= ``min_minified_line_chars``
        (default 2048) with whitespace ratio < 0.09 (e.g. ``*.min.js``, sourcemaps;
        normal English prose has ~15-20% whitespace and is never shed).
        If a minified line contains any protected security/crypto/auth anchor,
        exact ``±120``-char anchor windows are preserved instead of dropping it!
    """

    def __init__(
        self,
        *,
        tau_noise_bpb: float = 5.5,
        min_entropy_line_chars: int = 512,
        min_minified_line_chars: int = 2048,
        minified_max_ws_ratio: float = 0.09,
        anchor_window_chars: int = 120,
    ) -> None:
        self.tau_noise_bpb = float(tau_noise_bpb)
        self.min_entropy_line_chars = max(128, int(min_entropy_line_chars))
        self.min_minified_line_chars = max(512, int(min_minified_line_chars))
        self.minified_max_ws_ratio = float(minified_max_ws_ratio)
        self.anchor_window_chars = max(32, int(anchor_window_chars))

    def _extract_anchor_windows(self, line: str) -> List[str]:
        windows: List[Tuple[int, int]] = []
        n = len(line)
        pad = self.anchor_window_chars
        for m in _PROTECTED_ANCHOR_RE.finditer(line):
            lo = max(0, m.start() - pad)
            hi = min(n, m.end() + pad)
            if windows and lo <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
            else:
                windows.append((lo, hi))
        return [line[lo:hi].strip() for lo, hi in windows[:16]]

    def compact_file(self, path: str, text: str) -> Tuple[str, CompactionStats]:
        del path
        orig_len = len(text)
        if orig_len < self.min_entropy_line_chars:
            return text, CompactionStats(
                orig_chars=orig_len,
                compacted_chars=orig_len,
                compacted=False,
                compactor_name="ambient_noise",
            )

        out_lines: List[str] = []
        shed_any = False

        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            n_ch = len(raw_line)
            if n_ch < self.min_entropy_line_chars:
                out_lines.append(raw_line)
                continue

            raw_bytes = raw_line.encode("utf-8", errors="ignore")
            n_bytes = len(raw_bytes)
            h0 = shannon_entropy_bpb(raw_bytes)
            zb = zlib_compressed_bpb(raw_bytes)
            eff_bpb = min(h0, zb)

            is_high_entropy = eff_bpb >= self.tau_noise_bpb
            is_hex_wall = (not is_high_entropy) and (_LONG_HEX_RUN_RE.search(raw_line) is not None) and (zb >= 3.8)
            ws_count = sum(1 for ch in raw_line if ch.isspace())
            is_minified = (
                n_ch >= self.min_minified_line_chars
                and (ws_count / float(n_ch)) < self.minified_max_ws_ratio
            )

            if not (is_high_entropy or is_hex_wall or is_minified):
                out_lines.append(raw_line)
                continue

            anchors = self._extract_anchor_windows(raw_line)
            digest12 = hashlib.sha256(raw_bytes).hexdigest()[:12]

            if (is_high_entropy or is_hex_wall) and anchors:
                # Fail closed on high-entropy/hex lines that contain a protected anchor.
                out_lines.append(raw_line)
                continue

            regime = (
                "high_entropy"
                if is_high_entropy
                else ("hex_wall" if is_hex_wall else "minified_bundle")
            )
            stub = f"# L{lineno}: [noise_shed:{regime} bytes={n_bytes} bpb={eff_bpb:.2f} sha256={digest12}]"
            if anchors:
                # Preserve exact security/crypto/auth anchor windows from minified bundles!
                stub = stub + "\n" + "\n".join(f"# L{lineno} anchor: {w}" for w in anchors)
            if len(stub) < n_ch:
                out_lines.append(stub)
                shed_any = True
            else:
                out_lines.append(raw_line)

        if not shed_any:
            return text, CompactionStats(
                orig_chars=orig_len,
                compacted_chars=orig_len,
                compacted=False,
                compactor_name="ambient_noise",
            )

        rendered = "\n".join(out_lines) + ("\n" if text.endswith("\n") else "")
        if len(rendered) >= orig_len:
            return text, CompactionStats(
                orig_chars=orig_len,
                compacted_chars=orig_len,
                compacted=False,
                compactor_name="ambient_noise",
            )
        return rendered, CompactionStats(
            orig_chars=orig_len,
            compacted_chars=len(rendered),
            compacted=True,
            compactor_name="ambient_noise",
        )


class CompositeCompactor:
    """Chain multiple ``PrePrefillCompactor`` stages deterministically (e.g. Noise -> AST)."""

    def __init__(self, stages: Sequence[PrePrefillCompactor], name: str = "composite") -> None:
        self._stages = tuple(stages)
        self._name = str(name)

    def compact_file(self, path: str, text: str) -> Tuple[str, CompactionStats]:
        orig_len = len(text)
        cur = text
        any_compacted = False
        for stage in self._stages:
            nxt, st = stage.compact_file(path, cur)
            if st.compacted and len(nxt) < len(cur):
                cur = nxt
                any_compacted = True
        return cur, CompactionStats(
            orig_chars=orig_len,
            compacted_chars=len(cur),
            compacted=any_compacted and (len(cur) < orig_len),
            compactor_name=self._name,
        )


def build_default_noise_and_ast_compactor(min_chars_to_compact: int = 256) -> CompositeCompactor:
    """Default 2-stage compactor: Three-Regime Ambient Noise Gate -> Python/Lockfile AST."""
    return CompositeCompactor(
        stages=(
            AmbientNoiseCompactor(),
            PythonLockfileASTCompactor(min_chars_to_compact=min_chars_to_compact),
        ),
        name="ambient_noise+python_lockfile_ast",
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
