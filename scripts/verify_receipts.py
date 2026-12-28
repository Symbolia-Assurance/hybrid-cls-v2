#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Benchmark receipt verification utility for HKV-CUDA-L4 (attributing
# HorizonKV v0.4.1 MIT receipt-verification discipline, Copyright (c) 2026 Ash Hart).
"""Cell-by-cell verifier checking README.md benchmark tables against raw JSON receipts.

Pure-stdlib CLI and programmatic API:
  CLI:
    python3 -B scripts/verify_receipts.py \\
      --readme <path/to/README.md> \\
      --receipt <path/to/l40s_hkv_cuda_v100_sanitized.json> [--json]

  Programmatic API:
    verify_readme_against_receipt(readme_text: str, receipt: dict) -> dict
      Returns {"ok": bool, "checked_cells": int, "failures": [...]}.

Exits 0 ONLY when every verified cell across Suites 1-4 matches the raw JSON
receipt within strict display-rounding bounds; fails loud on any missing
section, missing/extra table row, unparseable cell, or drifted/fabricated metric.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_MIB = float(1024 * 1024)
_GIB = float(1024 * 1024 * 1024)
_GB = 1e9


def _strip_md(text: str) -> str:
    """Strip inline markdown formatting (`**`, `*`, `` ` ``, `__`) without altering values."""
    cleaned = text.replace("`", "").replace("**", "").replace("__", "").replace("*", "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_int(token: str) -> Optional[int]:
    m = re.search(r"([+-]?\d[\d,]*)", token)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _parse_float(token: str) -> Optional[float]:
    m = re.search(r"([+-]?\d[\d,]*(?:\.\d+)?)", token)
    if not m:
        return None
    try:
        val = float(m.group(1).replace(",", ""))
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _extract_section(readme_text: str, heading_regex: str) -> Optional[str]:
    """Extract a markdown subsection starting at the matching heading until next heading/hr."""
    lines = readme_text.splitlines()
    start_idx: Optional[int] = None
    start_level = 3
    pat = re.compile(heading_regex, re.IGNORECASE)
    for idx, line in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if m and pat.search(line.strip()):
            start_idx = idx
            start_level = len(m.group(1))
            break
    if start_idx is None:
        return None

    out = [lines[start_idx]]
    for line in lines[start_idx + 1 :]:
        stripped = line.strip()
        if stripped == "---":
            break
        m = re.match(r"^(#{1,6})\s+", stripped)
        if m and len(m.group(1)) <= start_level:
            break
        out.append(line)
    return "\n".join(out)


def _is_separator_row(cells: Sequence[str]) -> bool:
    if not cells:
        return False
    for c in cells:
        s = c.strip()
        if not s or not re.fullmatch(r":?-{2,}:?", s):
            return False
    return True


def _split_pipe_row(line: str) -> List[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _parse_markdown_table(section_text: str) -> Tuple[List[str], List[List[str]]]:
    """Parse the first GitHub-flavored markdown pipe table in `section_text`."""
    lines = section_text.splitlines()
    for idx in range(len(lines) - 1):
        line = lines[idx].strip()
        nxt = lines[idx + 1].strip()
        if not (line.startswith("|") and nxt.startswith("|")):
            continue
        header = _split_pipe_row(line)
        sep = _split_pipe_row(nxt)
        if len(sep) == len(header) and _is_separator_row(sep):
            rows: List[List[str]] = []
            for rline in lines[idx + 2 :]:
                rs = rline.strip()
                if not rs.startswith("|"):
                    break
                row = _split_pipe_row(rs)
                if len(row) == len(header):
                    rows.append(row)
            return header, rows
    return [], []


class _Verifier:
    def __init__(self) -> None:
        self.checked_cells: int = 0
        self.failures: List[Dict[str, Any]] = []

    def fail(
        self,
        suite: str,
        cell: str,
        expected: Any,
        actual: Any,
        message: str,
    ) -> None:
        self.failures.append(
            {
                "suite": suite,
                "cell": cell,
                "expected": expected,
                "actual": actual,
                "message": message,
            }
        )

    def check_int(self, suite: str, cell: str, actual: Optional[int], expected: int) -> None:
        self.checked_cells += 1
        if actual is None or actual != expected:
            self.fail(
                suite,
                cell,
                expected,
                actual,
                f"{suite}.{cell}: expected {expected}, got {actual}",
            )

    def check_bool(self, suite: str, cell: str, actual: Optional[bool], expected: bool) -> None:
        self.checked_cells += 1
        if actual is None or actual is not expected:
            self.fail(
                suite,
                cell,
                expected,
                actual,
                f"{suite}.{cell}: expected {expected}, got {actual}",
            )

    def check_float(
        self,
        suite: str,
        cell: str,
        actual: Optional[float],
        expected: float,
        tol: float,
        label: str = "",
    ) -> None:
        self.checked_cells += 1
        if actual is None or not math.isfinite(actual) or abs(actual - expected) > tol:
            suffix = f" ({label})" if label else ""
            self.fail(
                suite,
                cell,
                round(expected, 6),
                actual,
                f"{suite}.{cell}: expected {expected:.6g} +/- {tol:g}{suffix}, got {actual}",
            )


def _find_row(rows: Sequence[Sequence[str]], needle: str) -> Optional[Sequence[str]]:
    low = needle.lower()
    for row in rows:
        if row and low in _strip_md(row[0]).lower():
            return row
    return None


def _verify_suite1(v: _Verifier, readme_text: str, receipt: Dict[str, Any]) -> None:
    suite_name = "suite1_logit_parity"
    suites = receipt.get("suites")
    if not isinstance(suites, dict) or suite_name not in suites:
        v.fail(suite_name, "receipt", "present", None, f"Missing {suite_name} in receipt")
        return
    s1 = suites[suite_name]

    section = _extract_section(readme_text, r"Suite\s*1\b")
    if section is None:
        v.fail(suite_name, "section", "Suite 1 heading", None, "Missing Suite 1 section in README")
        return

    _, rows = _parse_markdown_table(section)
    if not rows:
        v.fail(suite_name, "table", "markdown table", None, "Missing Suite 1 benchmark table")
        return

    # Context tokens in heading
    heading_line = _strip_md(section.splitlines()[0])
    ctx_m = re.search(r"([\d,]+)\s*Tokens", heading_line, re.IGNORECASE)
    ctx_actual = _parse_int(ctx_m.group(1)) if ctx_m else None
    v.check_int(suite_name, "context_tokens", ctx_actual, int(s1["context_tokens"]))

    # Row 1: Generated tokens (24 / 24, 100%)
    gen_row = _find_row(rows, "generated tokens")
    if gen_row is None or len(gen_row) < 3:
        v.fail(suite_name, "generated_tokens_row", "present", None, "Missing Generated tokens row")
    else:
        col0 = _strip_md(gen_row[0])
        col2 = _strip_md(gen_row[2])
        expected_rate = float(s1["token_exact_match_rate"])

        pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", col2)
        pct_val = float(pct_m.group(1)) if pct_m else None
        v.check_float(
            suite_name,
            "generated_tokens_pct",
            pct_val,
            expected_rate * 100.0,
            tol=0.05,
            label="percent",
        )

        frac_m = re.search(r"(\d+)\s*/\s*(\d+)", col2)
        v.checked_cells += 1
        if not frac_m:
            v.fail(
                suite_name,
                "generated_tokens_fraction",
                f"ratio={expected_rate}",
                col2,
                f"Missing '<matched> / <total>' token parity fraction in cell: {col2!r}",
            )
        else:
            num, den = int(frac_m.group(1)), int(frac_m.group(2))
            declared_m = re.search(r"(\d+)\s*tok", col0, re.IGNORECASE)
            declared_tok = int(declared_m.group(1)) if declared_m else den
            if den <= 0 or den != declared_tok or abs((num / den) - expected_rate) > 1e-6:
                v.fail(
                    suite_name,
                    "generated_tokens_fraction",
                    f"{int(round(expected_rate * declared_tok))} / {declared_tok}",
                    f"{num} / {den}",
                    f"Token parity fraction {num}/{den} disagrees with rate={expected_rate} (declared {declared_tok} tok)",
                )

    # Row 2: Top-1 match / Top-5 overlap
    top_row = _find_row(rows, "top-1")
    if top_row is None or len(top_row) < 3:
        v.fail(suite_name, "top1_top5_row", "present", None, "Missing Top-1 / Top-5 row")
    else:
        col2 = _strip_md(top_row[2])
        parts = [p.strip() for p in col2.split("/")]
        top1_actual: Optional[bool] = None
        if parts:
            low0 = parts[0].lower()
            if low0 == "true":
                top1_actual = True
            elif low0 == "false":
                top1_actual = False
        top5_actual = _parse_float(parts[1]) if len(parts) >= 2 else None
        v.check_bool(suite_name, "top1_exact_match", top1_actual, bool(s1["top1_exact_match"]))
        v.check_float(suite_name, "top5_overlap", top5_actual, float(s1["top5_overlap"]), tol=0.005)

    # Row 3: Logit cosine / Next-token KL
    cos_row = _find_row(rows, "logit cosine")
    if cos_row is None or len(cos_row) < 3:
        v.fail(suite_name, "logit_cosine_kl_row", "present", None, "Missing Logit cosine / KL row")
    else:
        col2 = _strip_md(cos_row[2])
        parts = [p.strip() for p in col2.split("/")]
        cos_actual = _parse_float(parts[0]) if len(parts) >= 1 else None
        kl_actual = _parse_float(parts[1]) if len(parts) >= 2 else None
        v.check_float(
            suite_name, "logit_cosine_sim", cos_actual, float(s1["logit_cosine_sim"]), tol=0.0005
        )
        v.check_float(
            suite_name, "next_token_kl_nats", kl_actual, float(s1["next_token_kl_nats"]), tol=0.0005
        )

    # Row 4: Repo prefill ms
    pre_row = _find_row(rows, "repo prefill")
    if pre_row is None or len(pre_row) < 3:
        v.fail(suite_name, "repo_prefill_row", "present", None, "Missing Repo prefill row")
    else:
        col1 = _strip_md(pre_row[1])
        col2 = _strip_md(pre_row[2])
        stock_ms_m = re.search(r"([\d,]+(?:\.\d+)?)\s*ms", col1, re.IGNORECASE)
        hkv_ms_m = re.search(r"([\d,]+(?:\.\d+)?)\s*ms", col2, re.IGNORECASE)
        stock_ms_actual = _parse_float(stock_ms_m.group(1)) if stock_ms_m else None
        hkv_ms_actual = _parse_float(hkv_ms_m.group(1)) if hkv_ms_m else None
        v.check_float(
            suite_name, "stock_prefill_ms", stock_ms_actual, float(s1["stock_prefill_ms"]), tol=0.6
        )
        v.check_float(
            suite_name,
            "hkv_repo_prefill_ms",
            hkv_ms_actual,
            float(s1["hkv_repo_prefill_ms"]),
            tol=0.6,
        )
        spd_m = re.search(r"\(([\d.]+)\s*[×x]\)", col2)
        if spd_m:
            spd_actual = _parse_float(spd_m.group(1))
            spd_expected = float(s1["stock_prefill_ms"]) / float(s1["hkv_repo_prefill_ms"])
            v.check_float(suite_name, "prefill_speedup_x", spd_actual, spd_expected, tol=0.06)

    # Row 5: Peak VRAM
    vram_row = _find_row(rows, "peak vram")
    if vram_row is None or len(vram_row) < 3:
        v.fail(suite_name, "peak_vram_row", "present", None, "Missing Peak VRAM row")
    else:
        for cell_name, cell_text, byte_key in (
            ("stock_peak_vram", _strip_md(vram_row[1]), "stock_peak_vram_bytes"),
            ("hkv_peak_vram", _strip_md(vram_row[2]), "hkv_peak_vram_bytes"),
        ):
            m = re.search(r"([\d.]+)\s*(GiB|GB)", cell_text)
            v.checked_cells += 1
            raw_bytes = float(s1[byte_key])
            exp_gib = raw_bytes / _GIB
            exp_gb = raw_bytes / _GB
            if not m:
                v.fail(
                    suite_name,
                    cell_name,
                    f"{exp_gib:.2f} GiB / {exp_gb:.2f} GB",
                    cell_text,
                    f"Could not parse VRAM value in {cell_text!r}",
                )
            else:
                val = float(m.group(1))
                unit = m.group(2)
                if unit == "GB":
                    ok = abs(val - exp_gb) <= 0.01
                else:
                    # Accept exact binary GiB or v1.0/v1.1 decimal-GB-formatted value; reject any drift.
                    ok = (abs(val - exp_gib) <= 0.01) or (abs(val - exp_gb) <= 0.01)
                if not ok:
                    v.fail(
                        suite_name,
                        cell_name,
                        f"{exp_gib:.2f} GiB (or {exp_gb:.2f} GB)",
                        f"{val} {unit}",
                        f"{suite_name}.{cell_name}: {val} {unit} does not match receipt {raw_bytes:.0f} B",
                    )

        if len(vram_row) >= 4:
            notes = _strip_md(vram_row[3])
            act_m = re.search(r"Active session state:\s*([\d.]+)\s*MiB", notes, re.IGNORECASE)
            if act_m and isinstance(s1.get("hkv_memory"), dict):
                v.check_float(
                    suite_name,
                    "active_session_state_mib",
                    _parse_float(act_m.group(1)),
                    float(s1["hkv_memory"]["total_active_gpu_state_mib"]),
                    tol=0.01,
                )


def _parse_decode_pair(cell_text: str) -> Tuple[Optional[float], Optional[float]]:
    cleaned = _strip_md(cell_text)
    parts = cleaned.split("/")
    if len(parts) < 2:
        return None, None
    return _parse_float(parts[0]), _parse_float(parts[1])


def _verify_rss_drift(
    v: _Verifier,
    suite_name: str,
    cell_name: str,
    cell_text: str,
    expected_bytes: int,
) -> None:
    cleaned = _strip_md(cell_text)
    m = re.search(r"([+-]?\d[\d,]*(?:\.\d+)?)\s*(GiB|MiB|KiB|B)\b", cleaned)
    v.checked_cells += 1
    if not m:
        v.fail(
            suite_name,
            cell_name,
            f"{expected_bytes} B",
            cleaned,
            f"Could not parse RSS drift in {cleaned!r}",
        )
        return
    val = float(m.group(1).replace(",", ""))
    unit = m.group(2)
    if unit == "B":
        ok = abs(val - float(expected_bytes)) <= 0.5
        exp_display = f"{expected_bytes} B"
    elif unit == "KiB":
        exp_kib = float(expected_bytes) / 1024.0
        ok = abs(val - exp_kib) <= 0.5
        exp_display = f"{exp_kib:.2f} KiB"
    elif unit == "MiB":
        exp_mib = float(expected_bytes) / _MIB
        ok = abs(val - exp_mib) <= 0.06
        exp_display = f"{exp_mib:.2f} MiB"
    else:
        exp_gib = float(expected_bytes) / _GIB
        ok = abs(val - exp_gib) <= 0.01
        exp_display = f"{exp_gib:.2f} GiB"
    if not ok:
        v.fail(
            suite_name,
            cell_name,
            exp_display,
            f"{val} {unit}",
            f"{suite_name}.{cell_name}: expected {exp_display}, got {val} {unit}",
        )


def _verify_suite2(v: _Verifier, readme_text: str, receipt: Dict[str, Any]) -> None:
    suite_name = "suite2_memory_and_latency_sweep"
    suites = receipt.get("suites")
    if not isinstance(suites, dict) or suite_name not in suites:
        v.fail(suite_name, "receipt", "present", None, f"Missing {suite_name} in receipt")
        return
    lengths = suites[suite_name].get("lengths")
    if not isinstance(lengths, list) or not lengths:
        v.fail(suite_name, "receipt.lengths", "non-empty list", lengths, "Missing Suite 2 lengths")
        return

    section = _extract_section(readme_text, r"Suite\s*2\b")
    if section is None:
        v.fail(suite_name, "section", "Suite 2 heading", None, "Missing Suite 2 section in README")
        return

    _, rows = _parse_markdown_table(section)
    if not rows:
        v.fail(suite_name, "table", "markdown table", None, "Missing Suite 2 scaling table")
        return

    by_tokens: Dict[int, Dict[str, Any]] = {int(e["actual_tokens"]): e for e in lengths}
    seen_tokens: set[int] = set()

    for idx, row in enumerate(rows):
        if len(row) < 7:
            v.fail(
                suite_name,
                f"row[{idx}]",
                "7 columns",
                len(row),
                f"Suite 2 row {idx} has {len(row)} columns (expected >= 7)",
            )
            continue

        ctx_l = _parse_int(_strip_md(row[0]))
        if ctx_l is None or ctx_l not in by_tokens:
            v.checked_cells += 1
            v.fail(
                suite_name,
                f"row[{idx}].context_l",
                sorted(by_tokens.keys()),
                ctx_l,
                f"Unbacked or unparseable Context L={ctx_l} in Suite 2 row {idx}",
            )
            continue
        if ctx_l in seen_tokens:
            v.fail(
                suite_name,
                f"L={ctx_l}.duplicate",
                "unique row",
                ctx_l,
                f"Duplicate Context L={ctx_l} row in Suite 2",
            )
            continue
        seen_tokens.add(ctx_l)
        entry = by_tokens[ctx_l]
        pfx = f"L={ctx_l}"

        v.check_int(suite_name, f"{pfx}.context_l", ctx_l, int(entry["actual_tokens"]))

        # Active GPU State (MiB)
        act_m = re.search(r"([\d,]+(?:\.\d+)?)\s*MiB", _strip_md(row[1]))
        act_actual = _parse_float(act_m.group(1)) if act_m else None
        v.check_float(
            suite_name,
            f"{pfx}.active_gpu_state_mib",
            act_actual,
            float(entry["total_active_gpu_state_bytes"]) / _MIB,
            tol=0.01,
        )

        # Query Peak VRAM (strict binary GiB)
        vram_m = re.search(r"([\d,]+(?:\.\d+)?)\s*GiB", _strip_md(row[2]))
        vram_actual = _parse_float(vram_m.group(1)) if vram_m else None
        v.check_float(
            suite_name,
            f"{pfx}.query_peak_vram_gib",
            vram_actual,
            float(entry["peak_vram_bytes"]) / _GIB,
            tol=0.01,
        )

        # NVMe Disk (MiB)
        disk_m = re.search(r"([\d,]+(?:\.\d+)?)\s*MiB", _strip_md(row[3]))
        disk_actual = _parse_float(disk_m.group(1)) if disk_m else None
        v.check_float(
            suite_name,
            f"{pfx}.nvme_disk_mib",
            disk_actual,
            float(entry["nvme_disk_bytes"]) / _MIB,
            tol=0.1,
        )

        # RSS Drift (0 MiB LRU, amortized_refresh_16)
        rss_expected = int(
            entry["zero_host_ram_lru"]["amortized_refresh_16"]["process_rss_delta_bytes"]
        )
        _verify_rss_drift(v, suite_name, f"{pfx}.rss_drift_0mib_lru", row[4], rss_expected)

        # 0 MiB LRU decode tok/s (ri=1 / ri=16)
        z0_r1, z0_r16 = _parse_decode_pair(row[5])
        v.check_float(
            suite_name,
            f"{pfx}.lru_0mib_ri1_tok_s",
            z0_r1,
            float(entry["zero_host_ram_lru"]["uncached_refresh_1"]["decode_tok_per_s"]),
            tol=0.006,
        )
        v.check_float(
            suite_name,
            f"{pfx}.lru_0mib_ri16_tok_s",
            z0_r16,
            float(entry["zero_host_ram_lru"]["amortized_refresh_16"]["decode_tok_per_s"]),
            tol=0.006,
        )

        # 64 MiB LRU decode tok/s (ri=1 / ri=16)
        p64_r1, p64_r16 = _parse_decode_pair(row[6])
        v.check_float(
            suite_name,
            f"{pfx}.lru_64mib_ri1_tok_s",
            p64_r1,
            float(entry["pinned_idx_lru"]["uncached_refresh_1"]["decode_tok_per_s"]),
            tol=0.006,
        )
        v.check_float(
            suite_name,
            f"{pfx}.lru_64mib_ri16_tok_s",
            p64_r16,
            float(entry["pinned_idx_lru"]["amortized_refresh_16"]["decode_tok_per_s"]),
            tol=0.006,
        )

    for expected_l in sorted(by_tokens.keys()):
        if expected_l not in seen_tokens:
            v.fail(
                suite_name,
                f"L={expected_l}.missing_row",
                expected_l,
                None,
                f"Receipt Context L={expected_l} missing from Suite 2 README table",
            )


def _verify_suite3(v: _Verifier, readme_text: str, receipt: Dict[str, Any]) -> None:
    suite_name = "suite3_update_diff_zero_ghosting"
    suites = receipt.get("suites")
    if not isinstance(suites, dict) or suite_name not in suites:
        v.fail(suite_name, "receipt", "present", None, f"Missing {suite_name} in receipt")
        return
    runs = suites[suite_name].get("runs")
    if not isinstance(runs, list) or not runs:
        v.fail(suite_name, "receipt.runs", "non-empty list", runs, "Missing Suite 3 runs")
        return

    section = _extract_section(readme_text, r"Suite\s*3\b")
    if section is None:
        v.fail(suite_name, "section", "Suite 3 heading", None, "Missing Suite 3 section in README")
        return

    _, rows = _parse_markdown_table(section)
    if not rows:
        v.fail(suite_name, "table", "markdown table", None, "Missing Suite 3 update_diff table")
        return

    by_tokens: Dict[int, Dict[str, Any]] = {int(r["day0_tokens"]): r for r in runs}
    seen_tokens: set[int] = set()

    for idx, row in enumerate(rows):
        if len(row) < 6:
            v.fail(
                suite_name,
                f"row[{idx}]",
                "6 columns",
                len(row),
                f"Suite 3 row {idx} has {len(row)} columns (expected >= 6)",
            )
            continue

        ctx_l = _parse_int(_strip_md(row[0]))
        if ctx_l is None or ctx_l not in by_tokens:
            v.checked_cells += 1
            v.fail(
                suite_name,
                f"row[{idx}].context_l",
                sorted(by_tokens.keys()),
                ctx_l,
                f"Unbacked or unparseable Context L={ctx_l} in Suite 3 row {idx}",
            )
            continue
        if ctx_l in seen_tokens:
            v.fail(
                suite_name,
                f"L={ctx_l}.duplicate",
                "unique row",
                ctx_l,
                f"Duplicate Context L={ctx_l} row in Suite 3",
            )
            continue
        seen_tokens.add(ctx_l)
        run = by_tokens[ctx_l]
        pfx = f"L={ctx_l}"

        v.check_int(suite_name, f"{pfx}.day0_tokens", ctx_l, int(run["day0_tokens"]))

        # Full Prefill ms -> update_diff() ms
        ms_matches = re.findall(r"([\d,]+(?:\.\d+)?)\s*ms", _strip_md(row[1]), re.IGNORECASE)
        full_ms_actual = _parse_float(ms_matches[0]) if len(ms_matches) >= 1 else None
        diff_ms_actual = _parse_float(ms_matches[1]) if len(ms_matches) >= 2 else None
        v.check_float(
            suite_name, f"{pfx}.full_prefill_ms", full_ms_actual, float(run["full_prefill_ms"]), tol=0.6
        )
        v.check_float(
            suite_name, f"{pfx}.update_diff_ms", diff_ms_actual, float(run["update_diff_ms"]), tol=0.6
        )

        # Speedup
        spd_m = re.search(r"([\d,]+(?:\.\d+)?)\s*[×x]", _strip_md(row[2]))
        spd_actual = _parse_float(spd_m.group(1)) if spd_m else None
        v.check_float(
            suite_name,
            f"{pfx}.update_diff_speedup_x",
            spd_actual,
            float(run["update_diff_speedup_x"]),
            tol=0.06,
        )

        # Tombstoned Selected (+ optional masked count)
        tomb_text = _strip_md(row[3])
        sel_m = re.match(r"(\d+)", tomb_text)
        sel_actual = int(sel_m.group(1)) if sel_m else None
        v.check_int(
            suite_name,
            f"{pfx}.tombstoned_blocks_selected_count",
            sel_actual,
            int(run["tombstoned_blocks_selected_count"]),
        )
        masked_m = re.search(r"\((\d+)\s+masked\)", tomb_text, re.IGNORECASE)
        if masked_m:
            v.check_int(
                suite_name,
                f"{pfx}.actual_tombstoned_blocks",
                int(masked_m.group(1)),
                int(run["actual_tombstoned_blocks"]),
            )

        # Recall / Ghost / False Holds
        rgf_parts = [p.strip() for p in _strip_md(row[5]).split("/")]
        recall_actual = _parse_float(rgf_parts[0]) if len(rgf_parts) >= 1 else None
        ghost_actual = _parse_float(rgf_parts[1]) if len(rgf_parts) >= 2 else None
        fh_actual = _parse_int(rgf_parts[2]) if len(rgf_parts) >= 3 else None
        v.check_float(
            suite_name,
            f"{pfx}.new_value_recall",
            recall_actual,
            float(run["new_value_recall"]),
            tol=0.005,
        )
        v.check_float(
            suite_name,
            f"{pfx}.stale_ghosting_rate",
            ghost_actual,
            float(run["stale_ghosting_rate"]),
            tol=0.005,
        )
        v.check_int(suite_name, f"{pfx}.false_holds", fh_actual, int(run["false_holds"]))

    for expected_l in sorted(by_tokens.keys()):
        if expected_l not in seen_tokens:
            v.fail(
                suite_name,
                f"L={expected_l}.missing_row",
                expected_l,
                None,
                f"Receipt Context L={expected_l} missing from Suite 3 README table",
            )


def _verify_suite4(v: _Verifier, readme_text: str, receipt: Dict[str, Any]) -> None:
    suite_name = "suite4_concurrent_multi_tenant"
    suites = receipt.get("suites")
    if not isinstance(suites, dict) or suite_name not in suites:
        v.fail(suite_name, "receipt", "present", None, f"Missing {suite_name} in receipt")
        return
    s4 = suites[suite_name]

    section = _extract_section(readme_text, r"Suite\s*4\b")
    if section is None:
        v.fail(suite_name, "section", "Suite 4 heading", None, "Missing Suite 4 section in README")
        return

    body = _strip_md(section)

    io_m = re.search(r"io_errors\s*=\s*(\d+)", body)
    v.check_int(
        suite_name,
        "io_errors",
        int(io_m.group(1)) if io_m else None,
        int(s4["io_errors"]),
    )

    bleed_m = re.search(r"cross_tenant_bleeds\s*=\s*(\d+)", body)
    v.check_int(
        suite_name,
        "cross_tenant_bleeds",
        int(bleed_m.group(1)) if bleed_m else None,
        int(s4["cross_tenant_bleeds"]),
    )

    workers = s4.get("workers")
    if not isinstance(workers, list) or not workers:
        v.fail(suite_name, "workers", "non-empty list", workers, "Missing Suite 4 workers in receipt")
        return

    min_worker_cos = min(float(w["logit_cosine_sim"]) for w in workers)
    cos_m = re.search(r"logit_cosine\s*=\s*([0-9]+(?:\.[0-9]+)?)", body)
    v.check_float(
        suite_name,
        "logit_cosine",
        _parse_float(cos_m.group(1)) if cos_m else None,
        min_worker_cos,
        tol=1e-6,
    )

    mad_m = re.search(r"max_abs_diff\s*=\s*([0-9]+(?:\.[0-9]+)?)", body)
    if mad_m:
        max_worker_mad = max(float(w["max_abs_diff"]) for w in workers)
        v.check_float(
            suite_name,
            "max_abs_diff",
            _parse_float(mad_m.group(1)),
            max_worker_mad,
            tol=1e-6,
        )

    if "PartitionTamperError" in body or "NOT_ESTABLISHED" in body:
        v.check_bool(
            suite_name,
            "wrong_hmac_key_raised_tamper_error",
            bool(s4.get("wrong_hmac_key_raised_tamper_error")),
            True,
        )
        v.check_bool(
            suite_name,
            "bridge_fail_closed_not_established",
            bool(s4.get("bridge_fail_closed_not_established")),
            True,
        )


def verify_readme_against_receipt(readme_text: str, receipt: Dict[str, Any]) -> Dict[str, Any]:
    """Verify every benchmark table metric in `readme_text` against raw JSON `receipt`.

    Returns:
        ``{"ok": bool, "checked_cells": int, "failures": list[dict]}`` where ``ok``
        is ``True`` iff zero cells failed and at least one cell was checked.
    """
    if not isinstance(readme_text, str):
        raise TypeError(f"readme_text must be str, got {type(readme_text).__name__}")
    if not isinstance(receipt, dict):
        raise TypeError(f"receipt must be dict, got {type(receipt).__name__}")

    v = _Verifier()
    _verify_suite1(v, readme_text, receipt)
    _verify_suite2(v, readme_text, receipt)
    _verify_suite3(v, readme_text, receipt)
    _verify_suite4(v, readme_text, receipt)

    ok = (len(v.failures) == 0) and (v.checked_cells > 0)
    return {
        "ok": ok,
        "checked_cells": v.checked_cells,
        "failures": v.failures,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify README.md benchmark tables cell-by-cell against a raw JSON receipt."
    )
    p.add_argument("--readme", required=True, help="Path to README.md")
    p.add_argument("--receipt", required=True, help="Path to raw JSON benchmark receipt")
    p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    readme_path = Path(args.readme)
    receipt_path = Path(args.receipt)

    readme_text = readme_path.read_text(encoding="utf-8")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    result = verify_readme_against_receipt(readme_text, receipt)

    if args.as_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        print(
            f"[{status}] verify_receipts: checked_cells={result['checked_cells']} "
            f"failures={len(result['failures'])}"
        )
        for fail in result["failures"]:
            print(f"  - {fail['message']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
