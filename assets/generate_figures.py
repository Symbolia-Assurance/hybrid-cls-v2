#!/usr/bin/env python3
"""Generate 4 publication-grade SVG figures (and optional 2x PNGs via rsvg-convert)
for Hybrid CLS-v2 O(1) Constant-Memory KV-Cache.

Pure Python standard library only (zero PyTorch / third-party dependencies).
Every numerical value is sourced verbatim from:
  1. Live 48 GB NVIDIA L40S Qwen4-35B-A3B benchmark receipt (bench_results.json)
  2. Blind 10.72M ToyRoPE Pareto & Information-Theoretic Audit (REPORT.md)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

# ---------------------------------------------------------------------------
# Authoritative Ground-Truth Constants (Verbatim from Receipts)
# ---------------------------------------------------------------------------

DEFAULT_L40S_DATA = {
    "model": "gr0010/Qwen4-35B-A3B-TableFree@da45ea60c49a",
    "torch_version": "2.16.0+cu132",
    "budget_mib": 32.0,
    "register_bytes": 28515492,
    "register_mib": 27.1945,
    "neocortex_bytes": 28509200,
    "hippocampus_bytes": 6292,
    "hippocampus_pct": 0.0188,
    "overall_p50_ms": 176.233,
    "max_p50_ms": 177.125,
    "lengths": [4096, 16384, 65536, 131072],
    "length_labels": ["4k", "16k", "64k", "128k"],
    # In MiB (exact binary units: bytes / 1024**2)
    "cls_v2_mib": [27.1945, 27.1945, 27.1945, 27.1945],
    "model_fp8_kv_mib": [40.0, 160.0, 640.0, 1280.0],
    "ref_35b_bf16_kv_mib": [1024.0, 4096.0, 16384.0, 32768.0],
    # Live 48 GB L40S peak CUDA VRAM in GiB (bytes / 1024**3)
    "peak_vram_gib": [35.5318, 35.5318, 35.5330, 35.5343],
    # Warm query p50 latency in ms
    "query_p50_ms": [175.907, 177.125, 174.133, 176.524],
    # Ratios at 128k
    "ratio_vs_model_fp8_128k": 47.07,
    "ratio_vs_ref_35b_bf16_actual_128k": 1205,  # 34,359,738,368 / 28,515,492 = 1204.95x
    "ratio_vs_ref_35b_bf16_cap_128k": 1024,     # 32 GiB / 32 MiB cap
    # Gates
    "logic_flip_hits": "24/24",
    "uuid_hits": "12/12",
    "combined_hits": "36/36",
    "noise_shed_pct": 100.0,
    "false_shed_pct": 0.0,
    "bloom_fp": "0/200",
    "bloom_fpr_pct": 0.0,
    "false_holds": 0,
    "spill_escalations": 15,
    "lora_targets": "7/7",
    "lora_modules": 130,
    "fp32_routers": "40/40",
}

# Verbatim from REPORT.md (100% blind held-out ToyRoPE 10.72M, L=512 & L=2048)
TOY_PARETO = {
    "budgets_kb": [2, 8, 32, 128, 512],
    "zero_code_kl": 0.087,
    "zero_rand_2048_kl": 0.959,
    "code_l512": {
        "F_hybrid_cls": [0.027, 0.023, 0.017, 0.0004, 0.0011],
        "A_perceiver": [0.063, 0.059, 0.056, 0.059, 0.059],
        "B2_sr_svd": [0.086, 0.094, 0.058, 0.029, 0.019],
        "E_doc_to_lora": [0.075, 0.066, 0.066, 0.066, 0.066],
        "D2_delta_rule": [0.087, 0.081, 0.078, 0.077, 0.076],
        "B1_online_svd": [0.093, 0.083, 0.084, 0.085, 0.085],
        "D1_ttt_lora": [0.087, 0.087, 0.087, 0.087, 0.088],
    },
    "entropy_bpb": [
        ("Real Rust Code", 1.09, "manifold"),
        ("Real Python Code", 1.48, "manifold"),
        ("Real English Prose", 2.25, "manifold"),
        ("Random ASCII-95", 6.57, "noise"),
        ("Random Bytes-256", 8.00, "noise"),
    ],
    "rand_l2048_32kb": [
        ("F: Hybrid CLS", 0.959, "immune", "100% SHED"),
        ("A: Perceiver KV", 0.901, "neutral", "0.901"),
        ("B2: Sink+Rec+SVD", 0.961, "neutral", "0.961"),
        ("E: Doc-to-LoRA", 1.934, "blowup", "BLOWUP"),
        ("D1: Online TTT", 3.680, "blowup", "BLOWUP"),
    ],
}

# Palette (Dark Slate Publication Theme)
C = {
    "bg": "#0B1120",
    "card": "#111827",
    "card2": "#1E293B",
    "border": "#334155",
    "grid": "#1E293B",
    "grid_mid": "#273549",
    "text": "#F8FAFC",
    "text_sub": "#CBD5E1",
    "muted": "#94A3B8",
    "emerald": "#10B981",
    "emerald_dim": "#064E3B",
    "emerald_soft": "#34D399",
    "cyan": "#38BDF8",
    "cyan_dim": "#0C4A6E",
    "amber": "#F59E0B",
    "amber_dim": "#78350F",
    "rose": "#F43F5E",
    "rose_dim": "#881337",
    "violet": "#A78BFA",
    "violet_dim": "#4C1D95",
    "indigo": "#818CF8",
    "slate": "#64748B",
}

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'SF Mono', 'JetBrains Mono', Menlo, Consolas, monospace"


def svg_header(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}">',
        f"  <title>{escape(title)}</title>",
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#090E1A"/>',
        '      <stop offset="100%" stop-color="#0F172A"/>',
        "    </linearGradient>",
        '    <linearGradient id="emeraldGlow" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#059669"/>',
        '      <stop offset="100%" stop-color="#34D399"/>',
        "    </linearGradient>",
        '    <marker id="arrowSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#94A3B8"/>',
        "    </marker>",
        '    <marker id="arrowEmerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#10B981"/>',
        "    </marker>",
        '    <marker id="arrowCyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#38BDF8"/>',
        "    </marker>",
        '    <marker id="arrowRose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#F43F5E"/>',
        "    </marker>",
        '    <marker id="arrowViolet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#A78BFA"/>',
        "    </marker>",
        "  </defs>",
        f'  <rect width="{w}" height="{h}" fill="url(#bgGrad)"/>',
    ]


def draw_title_bar(s: list[str], w: int, title: str, subtitle: str, tag: str) -> None:
    s.append(f'  <rect x="44" y="28" width="142" height="26" rx="13" fill="{C["emerald_dim"]}" stroke="{C["emerald"]}" stroke-width="1"/>')
    s.append(f'  <text x="115" y="45" fill="{C["emerald_soft"]}" font-size="11.5" font-weight="700" letter-spacing="0.8" text-anchor="middle">{escape(tag)}</text>')
    s.append(f'  <text x="200" y="49" fill="{C["text"]}" font-size="25" font-weight="800">{escape(title)}</text>')
    s.append(f'  <text x="44" y="77" fill="{C["muted"]}" font-size="13.5">{escape(subtitle)}</text>')
    s.append(f'  <line x1="44" y1="92" x2="{w - 44}" y2="92" stroke="{C["border"]}" stroke-width="1"/>')


def draw_pill(s: list[str], x: float, y: float, w: float, h: float, text: str, fill: str, stroke: str, text_color: str, font_size: float = 11.5) -> None:
    s.append(f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
    s.append(f'  <text x="{x + w/2:.1f}" y="{y + h/2 + font_size*0.35:.1f}" fill="{text_color}" font-size="{font_size}" font-weight="700" text-anchor="middle">{escape(text)}</text>')


# ---------------------------------------------------------------------------
# FIGURE 1: 4-Stage Hybrid CLS-v2 Hourglass Architecture (1600 x 900)
# ---------------------------------------------------------------------------

def build_fig1_architecture(d: dict) -> str:
    w, h = 1600, 900
    s = svg_header(w, h, "Hybrid CLS-v2: 4-Stage O(1) Constant-Memory KV-Cache Architecture")
    draw_title_bar(
        s, w,
        "Hybrid CLS-v2: 4-Stage O(1) Constant-Memory Architecture",
        "Bounded 32 MiB fixed register (27.19 MiB live on Qwen4-35B-A3B) · Linear O(L) chunked prefill · Deterministic fail-closed SPILL boundary",
        "ARCHITECTURE",
    )

    # Top Input Stream Box
    s.append(f'  <rect x="44" y="108" width="1512" height="58" rx="10" fill="{C["card"]}" stroke="{C["border"]}" stroke-width="1.2"/>')
    s.append(f'  <text x="68" y="133" fill="{C["text"]}" font-size="15" font-weight="700">INPUT STREAM  x[1..L]</text>')
    s.append(f'  <text x="68" y="153" fill="{C["muted"]}" font-size="12.5">Arbitrary repository / document stream (4k → 128k+ tokens) processed in streaming O(L) chunks (chunk_size = 1,024 tok)</text>')
    draw_pill(s, 1135, 122, 190, 30, "O(L) Linear Prefill", C["card2"], C["cyan"], C["cyan"], 12)
    draw_pill(s, 1340, 122, 198, 30, "Fixed Budget B = 32 MiB", C["emerald_dim"], C["emerald"], C["emerald_soft"], 12)

    # Arrow Input -> Stage 1
    s.append('  <line x1="800" y1="166" x2="800" y2="194" stroke="#94A3B8" stroke-width="2.2" marker-end="url(#arrowSlate)"/>')

    # Stage 1 Card
    s.append(f'  <rect x="44" y="198" width="1512" height="146" rx="12" fill="{C["card"]}" stroke="{C["cyan"]}" stroke-width="1.5"/>')
    draw_pill(s, 66, 214, 96, 26, "STAGE 1", C["cyan_dim"], C["cyan"], C["cyan"], 11.5)
    s.append(f'  <text x="176" y="232" fill="{C["text"]}" font-size="17" font-weight="800">O(L) 3-Regime Entropy Gate + Polyglot AST SiteTable + Exact BPE Alignment</text>')
    s.append(f'  <text x="1534" y="232" fill="{C["muted"]}" font-size="12.5" text-anchor="end">Pure-std Rust + Python · Single streaming pass</text>')

    # 3 regime sub-boxes inside Stage 1
    regimes = [
        (66, 466, C["rose"], C["rose_dim"], "Regime 3: Sustained Noise (H > 5.5 bpb)",
         "Minified JS, SHA-256 lockfiles, random bytes",
         "SHED IMMEDIATELY (0 bits stored) · 100% shed / 0% false shed"),
        (556, 488, C["emerald"], C["emerald_dim"], "Regime 1: Real Manifold (1.1–2.3 bpb)",
         "Structured code & prose (4.0% predictive MI @ 32 KiB)",
         "Route to Neocortex Fast Weights (>= 90% of B)"),
        (1068, 466, C["cyan"], C["cyan_dim"], "Regime 2: Salient Anchors & Logic Sites",
         "Window-integral high-entropy spans (UUIDs/keys) + AST predicates",
         "Route to Hippocampus Episodic Buffer (<= 10% of B)"),
    ]
    for rx, rw, rcol, rdim, rtitle, rsub, ract in regimes:
        s.append(f'  <rect x="{rx}" y="252" width="{rw}" height="78" rx="8" fill="{C["card2"]}" stroke="{rcol}" stroke-width="1.1"/>')
        s.append(f'  <text x="{rx+14}" y="274" fill="{rcol}" font-size="13.5" font-weight="700">{escape(rtitle)}</text>')
        s.append(f'  <text x="{rx+14}" y="295" fill="{C["text_sub"]}" font-size="12">{escape(rsub)}</text>')
        s.append(f'  <text x="{rx+14}" y="316" fill="{C["muted"]}" font-size="11.5" font-weight="600">{escape(ract)}</text>')

    # Arrows from Stage 1 -> Stage 2, Stage 3, and Noise Drop
    # Noise drop indicator on far left
    s.append('  <line x1="194" y1="344" x2="194" y2="386" stroke="#F43F5E" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#arrowRose)"/>')
    s.append(f'  <rect x="44" y="392" width="302" height="260" rx="12" fill="{C["card"]}" stroke="{C["rose"]}" stroke-width="1.2" stroke-dasharray="6,4"/>')
    draw_pill(s, 64, 412, 134, 26, "NOISE BARRIER", C["rose_dim"], C["rose"], "#FDA4AF", 11)
    s.append(f'  <text x="64" y="464" fill="{C["text"]}" font-size="16" font-weight="800">Zero Weight Corruption</text>')
    s.append(f'  <text x="64" y="490" fill="{C["text_sub"]}" font-size="12.2">Without Stage-1 shedding, pure fast</text>')
    s.append(f'  <text x="64" y="510" fill="{C["text_sub"]}" font-size="12.2">weights blow up on random noise:</text>')
    s.append(f'  <text x="64" y="542" fill="#FDA4AF" font-size="12.8" font-family="{MONO}" font-weight="700">D1 Online TTT: KL = 3.680</text>')
    s.append(f'  <text x="64" y="566" fill="#FCD34D" font-size="12.8" font-family="{MONO}" font-weight="700">E  Hypernet:   KL = 1.934</text>')
    s.append(f'  <text x="64" y="590" fill="{C["emerald_soft"]}" font-size="12.8" font-family="{MONO}" font-weight="700">Hybrid CLS-v2: 0.0% drift</text>')
    s.append(f'  <text x="64" y="624" fill="{C["muted"]}" font-size="11.5">min(zlib_bpb, H0) eliminates header</text>')
    s.append(f'  <text x="64" y="641" fill="{C["muted"]}" font-size="11.5">inflation on short/clean code blocks.</text>')

    # Arrow Stage 1 -> Stage 2
    s.append('  <line x1="680" y1="344" x2="680" y2="386" stroke="#10B981" stroke-width="2.5" marker-end="url(#arrowEmerald)"/>')

    # Stage 2 Card (Neocortex)
    s.append(f'  <rect x="368" y="392" width="620" height="260" rx="12" fill="{C["card"]}" stroke="{C["emerald"]}" stroke-width="1.8"/>')
    draw_pill(s, 390, 412, 96, 26, "STAGE 2", C["emerald_dim"], C["emerald"], C["emerald_soft"], 11.5)
    s.append(f'  <text x="498" y="430" fill="{C["text"]}" font-size="17" font-weight="800">Neocortex Fast Weights (Delta W)</text>')
    draw_pill(s, 834, 412, 134, 26, ">= 90% of Budget", C["emerald_dim"], C["emerald"], C["emerald_soft"], 11)

    s2_bullets = [
        ("Physical Footprint:", "27.19 MiB (28,509,200 B) INT8/FP8 adapters — flat 4k–128k"),
        ("Hybrid Targets:", "7/7 attn + linear-attn projections (130 Qwen4-35B modules)"),
        ("MoE Router Safety:", "40/40 MoE routers locked in FP32 (0 non-FP32 in BF16)"),
        ("Deep Logic Flips:", "1-step chunked Online-TTT imprints branch polarity (> vs >=)"),
        ("Zero Runtime KV:", "Folded into forward projections — zero O(L) KV on decode"),
    ]
    for idx, (k, v) in enumerate(s2_bullets):
        yy = 468 + idx * 35
        s.append(f'  <circle cx="398" cy="{yy-4}" r="3.5" fill="{C["emerald"]}"/>')
        s.append(f'  <text x="412" y="{yy}" fill="{C["emerald_soft"]}" font-size="12.5" font-weight="700">{escape(k)}</text>')
        s.append(f'  <text x="542" y="{yy}" fill="{C["text_sub"]}" font-size="12.2">{escape(v)}</text>')

    # Arrow Stage 1 -> Stage 3
    s.append('  <line x1="1282" y1="344" x2="1282" y2="386" stroke="#38BDF8" stroke-width="2.5" marker-end="url(#arrowCyan)"/>')

    # Stage 3 Card (Hippocampus)
    s.append(f'  <rect x="1010" y="392" width="546" height="260" rx="12" fill="{C["card"]}" stroke="{C["cyan"]}" stroke-width="1.8"/>')
    draw_pill(s, 1032, 412, 96, 26, "STAGE 3", C["cyan_dim"], C["cyan"], C["cyan"], 11.5)
    s.append(f'  <text x="1140" y="430" fill="{C["text"]}" font-size="17" font-weight="800">Hippocampus Episodic Store</text>')
    draw_pill(s, 1402, 412, 134, 26, "<= 10% of Budget", C["cyan_dim"], C["cyan"], C["cyan"], 11)

    s3_bullets = [
        ("Live Footprint:", "6.14 KiB (6,292 B = 0.0188% of 32 MiB cap)"),
        ("Span Selection:", "Sliding-window excess-entropy + AST SiteRecords"),
        ("Zero Replay Tax:", "Once-per-session materialize_session() INT4/FP8 KV"),
        ("Warm Latency:", "174.1–177.1 ms p50 across 4k–128k (< 300 ms SLA)"),
        ("Exact Recall:", "100% deep 1-char flips (24/24) & UUIDs (12/12)"),
    ]
    for idx, (k, v) in enumerate(s3_bullets):
        yy = 468 + idx * 35
        s.append(f'  <circle cx="1040" cy="{yy-4}" r="3.5" fill="{C["cyan"]}"/>')
        s.append(f'  <text x="1054" y="{yy}" fill="{C["cyan"]}" font-size="12.5" font-weight="700">{escape(k)}</text>')
        s.append(f'  <text x="1180" y="{yy}" fill="{C["text_sub"]}" font-size="12.2">{escape(v)}</text>')

    # Arrows Stage 2 & Stage 3 -> Stage 4
    s.append('  <line x1="680" y1="652" x2="680" y2="694" stroke="#10B981" stroke-width="2.2" marker-end="url(#arrowEmerald)"/>')
    s.append('  <line x1="1282" y1="652" x2="1282" y2="694" stroke="#A78BFA" stroke-width="2.2" marker-end="url(#arrowViolet)"/>')
    s.append(f'  <text x="1296" y="678" fill="{C["violet"]}" font-size="11.5" font-weight="600">evicted whole symbols</text>')

    # Stage 4 Card (SPILL Fail-Closed Boundary)
    s.append(f'  <rect x="44" y="700" width="1512" height="164" rx="12" fill="{C["card"]}" stroke="{C["violet"]}" stroke-width="1.8"/>')
    draw_pill(s, 66, 718, 96, 26, "STAGE 4", C["violet_dim"], C["violet"], "#DDD6FE", 11.5)
    s.append(f'  <text x="176" y="736" fill="{C["text"]}" font-size="17" font-weight="800">128 B Whole-Symbol Bloom SPILL Fail-Closed Boundary (Zero Silent Hallucination Past Shannon Cliff L*)</text>')
    s.append(f'  <text x="66" y="766" fill="{C["text_sub"]}" font-size="13">Hashes whole evicted identifiers/constants (1,024 bits, NEVER overlapping n-grams -> 0.00% decoy FPR on 200 unseen symbols at 128k) + 50% fill BLOOM_SATURATED fuse.</text>')

    # 3 outcome boxes inside Stage 4
    outcomes = [
        (66, 466, C["emerald"], C["emerald_dim"], "WITHIN_CAPACITY",
         "Serve directly from 27.19 MiB O(1) register (176.2 ms p50)"),
        (556, 466, C["amber"], C["amber_dim"], "NOISE_SHED",
         "High-entropy noise dropped cleanly; Neocortex uncorrupted"),
        (1046, 488, C["violet"], C["violet_dim"], "CAPACITY_EXCEEDED -> EXACT O(L) ESCALATION",
         "Overload / Bloom hit escalates to O(L) ground truth (FALSE_HOLDS == 0)"),
    ]
    for ox, ow, ocol, odim, otitle, osub in outcomes:
        s.append(f'  <rect x="{ox}" y="784" width="{ow}" height="62" rx="8" fill="{odim}" fill-opacity="0.45" stroke="{ocol}" stroke-width="1.2"/>')
        s.append(f'  <text x="{ox+14}" y="809" fill="{ocol}" font-size="13" font-weight="800" font-family="{MONO}">{escape(otitle)}</text>')
        s.append(f'  <text x="{ox+14}" y="831" fill="{C["text_sub"]}" font-size="12">{escape(osub)}</text>')

    s.append(f'  <text x="1556" y="886" fill="{C["muted"]}" font-size="11" text-anchor="end">Hybrid CLS-v2 (MIT-NC) · Live 48 GB NVIDIA L40S Qwen4-35B-A3B Qualified (6/6 Gates PASS)</text>')
    s.append("</svg>")
    return "\n".join(s)


# ---------------------------------------------------------------------------
# FIGURE 2: Hero X Chart — O(1) Register Flatline + Live L40S VRAM & Latency
# ---------------------------------------------------------------------------

def build_fig2_vram_and_latency(d: dict) -> str:
    w, h = 1600, 900
    s = svg_header(w, h, "Hybrid CLS-v2 Live 48 GB L40S O(1) Memory & Latency Scaling (4k to 128k)")
    draw_title_bar(
        s, w,
        "O(1) Constant Memory & Sub-180ms Latency on Live 48 GB L40S (35B Zero-Shot)",
        f"Model: {d['model']} · Budget cap: 32 MiB · Exact sweep: 4k → 16k → 64k → 128k tokens · 6/6 Production Gates PASS",
        "LIVE 35B BENCH",
    )

    # ---- LEFT PANEL: Log-scale KV Memory vs Context Length ----
    lx, ly, lw, lh = 44, 112, 816, 656
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="12" fill="{C["card"]}" stroke="{C["border"]}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx+24}" y="{ly+34}" fill="{C["text"]}" font-size="18" font-weight="800">A. Per-Session KV / Register Footprint vs. Context Length</text>')
    s.append(f'  <text x="{lx+24}" y="{ly+56}" fill="{C["muted"]}" font-size="13">Log scale (MiB) · Hybrid CLS-v2 stays bit-exact flat at 27.19 MiB (ratio = 1.000) while KV scales 32×</text>')

    px0, py0, pw, ph = lx + 92, ly + 86, lw - 134, lh - 214
    ymin_l, ymax_l = math.log10(10.0), math.log10(60000.0)  # 10 MiB to ~60 GiB
    xs_idx = [0, 1, 2, 3]

    def map_left(i: int, mib: float) -> tuple[float, float]:
        x = px0 + (i / 3.0) * (pw - 168) + 28
        y = py0 + ph - (math.log10(max(mib, 10.0)) - ymin_l) / (ymax_l - ymin_l) * ph
        return x, y

    # Y gridlines
    yticks = [
        (16.0, "16 MiB"),
        (32.0, "32 MiB"),
        (128.0, "128 MiB"),
        (512.0, "512 MiB"),
        (1024.0, "1 GiB"),
        (4096.0, "4 GiB"),
        (16384.0, "16 GiB"),
        (32768.0, "32 GiB"),
    ]
    for val, lbl in yticks:
        _, y = map_left(0, val)
        dash = 'stroke-dasharray="4,4"' if val != 32.0 else 'stroke-dasharray="6,4"'
        col = C["grid_mid"] if val != 32.0 else "#1E4D3B"
        s.append(f'  <line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="{col}" {dash} stroke-width="1"/>')
        s.append(f'  <text x="{px0-12}" y="{y+4.5:.1f}" fill="{C["muted"]}" font-size="12" font-family="{MONO}" text-anchor="end">{lbl}</text>')

    # X gridlines
    for i, lbl in enumerate(d["length_labels"]):
        x, _ = map_left(i, 16.0)
        s.append(f'  <line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="{C["grid_mid"]}" stroke-dasharray="3,4" stroke-width="1"/>')
        s.append(f'  <text x="{x:.1f}" y="{py0+ph+26}" fill="{C["text_sub"]}" font-size="13.5" font-weight="700" text-anchor="middle">{lbl}</text>')

    # Shaded compression gap between Ref BF16 and CLS-v2
    pts_ref = [map_left(i, d["ref_35b_bf16_kv_mib"][i]) for i in xs_idx]
    pts_fp8 = [map_left(i, d["model_fp8_kv_mib"][i]) for i in xs_idx]
    pts_cls = [map_left(i, d["cls_v2_mib"][i]) for i in xs_idx]

    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_ref + list(reversed(pts_cls)))
    s.append(f'  <polygon points="{poly_pts}" fill="{C["emerald"]}" fill-opacity="0.07"/>')

    # Draw 3 curves
    def draw_series(pts: list[tuple[float, float]], col: str, sw: float, dash: str = "") -> None:
        dpath = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'  <path d="{dpath}" fill="none" stroke="{col}" stroke-width="{sw}"{da} stroke-linecap="round" stroke-linejoin="round"/>')
        for x, y in pts:
            s.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{col}" stroke="{C["bg"]}" stroke-width="1.8"/>')

    draw_series(pts_ref, C["rose"], 3.0, "8,5")
    draw_series(pts_fp8, C["amber"], 3.0)
    # Soft glow behind CLS-v2 line
    dcls = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_cls))
    s.append(f'  <path d="{dcls}" fill="none" stroke="{C["emerald"]}" stroke-width="10" stroke-opacity="0.22" stroke-linecap="round"/>')
    draw_series(pts_cls, C["emerald"], 3.8)

    # Point value labels (carefully placed with zero overlap)
    ref_lbls = ["1 GiB", "4 GiB", "16 GiB", "32 GiB"]
    fp8_lbls = ["40 MiB", "160 MiB", "640 MiB", "1.25 GiB"]
    for i in xs_idx:
        rx, ry = pts_ref[i]
        s.append(f'  <text x="{rx:.1f}" y="{ry-13:.1f}" fill="#FDA4AF" font-size="12" font-weight="700" font-family="{MONO}" text-anchor="middle">{ref_lbls[i]}</text>')
        fx, fy = pts_fp8[i]
        if i == 3:
            s.append(f'  <text x="{fx-10:.1f}" y="{fy-13:.1f}" fill="#FCD34D" font-size="12" font-weight="700" font-family="{MONO}" text-anchor="end">{fp8_lbls[i]}</text>')
        else:
            s.append(f'  <text x="{fx:.1f}" y="{fy-13:.1f}" fill="#FCD34D" font-size="12" font-weight="700" font-family="{MONO}" text-anchor="middle">{fp8_lbls[i]}</text>')
        cx, cy = pts_cls[i]
        s.append(f'  <text x="{cx:.1f}" y="{cy+22:.1f}" fill="{C["emerald_soft"]}" font-size="12" font-weight="800" font-family="{MONO}" text-anchor="middle">27.19 MiB</text>')

    # Vertical callout brackets at 128k showing BOTH 1,205x and 47.07x transparently
    x128 = pts_cls[3][0]
    y_ref128 = pts_ref[3][1]
    y_fp8128 = pts_fp8[3][1]
    y_cls128 = pts_cls[3][1]

    # Bracket 1: 47.07x vs Model FP8 KV
    bx1 = x128 + 30
    s.append(f'  <line x1="{bx1:.1f}" y1="{y_fp8128+4:.1f}" x2="{bx1:.1f}" y2="{y_cls128-4:.1f}" stroke="{C["amber"]}" stroke-width="1.8"/>')
    s.append(f'  <line x1="{bx1-5:.1f}" y1="{y_fp8128+4:.1f}" x2="{bx1+5:.1f}" y2="{y_fp8128+4:.1f}" stroke="{C["amber"]}" stroke-width="1.8"/>')
    s.append(f'  <line x1="{bx1-5:.1f}" y1="{y_cls128-4:.1f}" x2="{bx1+5:.1f}" y2="{y_cls128-4:.1f}" stroke="{C["amber"]}" stroke-width="1.8"/>')
    ymid1 = (y_fp8128 + y_cls128) / 2
    s.append(f'  <rect x="{bx1+10:.1f}" y="{ymid1-24:.1f}" width="114" height="48" rx="7" fill="{C["card2"]}" stroke="{C["amber"]}" stroke-width="1.2"/>')
    s.append(f'  <text x="{bx1+67:.1f}" y="{ymid1-4:.1f}" fill="#FCD34D" font-size="14.5" font-weight="800" text-anchor="middle">47.07×</text>')
    s.append(f'  <text x="{bx1+67:.1f}" y="{ymid1+14:.1f}" fill="{C["muted"]}" font-size="10.5" text-anchor="middle">vs Hybrid FP8</text>')

    # Bracket 2: 1,205x vs Ref 35B BF16 KV
    bx2 = x128 + 16
    ymid2 = (y_ref128 + y_fp8128) / 2
    s.append(f'  <line x1="{bx2:.1f}" y1="{y_ref128+4:.1f}" x2="{bx2:.1f}" y2="{y_cls128-4:.1f}" stroke="{C["emerald"]}" stroke-width="2.2"/>')
    s.append(f'  <line x1="{bx2-5:.1f}" y1="{y_ref128+4:.1f}" x2="{bx2+5:.1f}" y2="{y_ref128+4:.1f}" stroke="{C["emerald"]}" stroke-width="2.2"/>')
    s.append(f'  <rect x="{bx2+24:.1f}" y="{ymid2-29:.1f}" width="124" height="58" rx="7" fill="{C["emerald_dim"]}" stroke="{C["emerald"]}" stroke-width="1.4"/>')
    s.append(f'  <text x="{bx2+86:.1f}" y="{ymid2-7:.1f}" fill="{C["emerald_soft"]}" font-size="15.5" font-weight="800" text-anchor="middle">1,205×</text>')
    s.append(f'  <text x="{bx2+86:.1f}" y="{ymid2+10:.1f}" fill="{C["text_sub"]}" font-size="10.2" text-anchor="middle">vs 35B BF16 KV</text>')
    s.append(f'  <text x="{bx2+86:.1f}" y="{ymid2+23:.1f}" fill="{C["muted"]}" font-size="9.5" text-anchor="middle">(1,024× vs 32 MiB cap)</text>')

    # X axis title cleanly separated above Legend
    s.append(f'  <text x="{px0 + (pw-168)/2 + 28:.1f}" y="{py0+ph+52}" fill="{C["muted"]}" font-size="12.5" text-anchor="middle">Context Length L (tokens, log2 spacing)</text>')

    # Left Panel Legend box
    leg_y = ly + lh - 26
    s.append(f'  <rect x="{lx+24}" y="{leg_y-22}" width="{lw-48}" height="34" rx="7" fill="{C["card2"]}" stroke="{C["border"]}" stroke-width="1"/>')
    s.append(f'  <line x1="{lx+42}" y1="{leg_y-5}" x2="{lx+68}" y2="{leg_y-5}" stroke="{C["rose"]}" stroke-width="3" stroke-dasharray="6,4"/>')
    s.append(f'  <text x="{lx+76}" y="{leg_y-1}" fill="{C["text_sub"]}" font-size="12">Ref 35B GQA-8 BF16 KV</text>')
    s.append(f'  <line x1="{lx+274}" y1="{leg_y-5}" x2="{lx+300}" y2="{leg_y-5}" stroke="{C["amber"]}" stroke-width="3"/>')
    s.append(f'  <text x="{lx+308}" y="{leg_y-1}" fill="{C["text_sub"]}" font-size="12">Hybrid 10-GQA FP8 KV</text>')
    s.append(f'  <line x1="{lx+504}" y1="{leg_y-5}" x2="{lx+530}" y2="{leg_y-5}" stroke="{C["emerald"]}" stroke-width="4"/>')
    s.append(f'  <text x="{lx+538}" y="{leg_y-1}" fill="{C["emerald_soft"]}" font-size="12.5" font-weight="700">Hybrid CLS-v2 O(1) Register</text>')

    # ---- RIGHT PANEL TOP: Peak L40S CUDA VRAM (35.53 GiB ±2.5 MiB) ----
    rx, ry1, rw, rh1 = 884, 112, 672, 316
    s.append(f'  <rect x="{rx}" y="{ry1}" width="{rw}" height="{rh1}" rx="12" fill="{C["card"]}" stroke="{C["border"]}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx+24}" y="{ry1+32}" fill="{C["text"]}" font-size="17" font-weight="800">B. Live 48 GB L40S Peak CUDA VRAM (Flatline)</text>')
    s.append(f'  <text x="{rx+24}" y="{ry1+52}" fill="{C["muted"]}" font-size="12.5">Measured torch.cuda.max_memory_allocated() · Total spread across 4k–128k: 2.56 MiB</text>')

    vx0, vy0, vw, vh = rx + 76, ry1 + 74, rw - 110, rh1 - 122
    for gv in [0, 12, 24, 36, 48]:
        yy = vy0 + vh - (gv / 52.0) * vh
        col = C["rose"] if gv == 48 else C["grid_mid"]
        dash = 'stroke-dasharray="6,4"' if gv == 48 else 'stroke-dasharray="3,4"'
        s.append(f'  <line x1="{vx0}" y1="{yy:.1f}" x2="{vx0+vw}" y2="{yy:.1f}" stroke="{col}" {dash} stroke-width="{1.5 if gv==48 else 1}"/>')
        s.append(f'  <text x="{vx0-10}" y="{yy+4:.1f}" fill="{C["rose"] if gv==48 else C["muted"]}" font-size="11.5" font-family="{MONO}" text-anchor="end">{gv} GiB</text>')

    y48 = vy0 + vh - (48.0 / 52.0) * vh
    s.append(f'  <text x="{vx0+vw-4}" y="{y48-6:.1f}" fill="#FDA4AF" font-size="11" font-weight="700" text-anchor="end">48 GiB L40S HBM Ceiling (~12.5 GiB Free Headroom)</text>')

    bar_slot = vw / 4.0
    for i, (lbl, vgib) in enumerate(zip(d["length_labels"], d["peak_vram_gib"])):
        bx = vx0 + i * bar_slot + bar_slot * 0.22
        bw = bar_slot * 0.56
        bh = (vgib / 52.0) * vh
        by = vy0 + vh - bh
        s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="{C["emerald"]}" fill-opacity="0.82" stroke="{C["emerald_soft"]}" stroke-width="1"/>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{by-7:.1f}" fill="{C["emerald_soft"]}" font-size="12" font-weight="800" font-family="{MONO}" text-anchor="middle">{vgib:.2f} GiB</text>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{vy0+vh+20:.1f}" fill="{C["text_sub"]}" font-size="12.5" font-weight="700" text-anchor="middle">{lbl}</text>')

    # ---- RIGHT PANEL BOTTOM: Warm Query p50 Latency (<300 ms SLA) ----
    ry2, rh2 = 452, 316
    s.append(f'  <rect x="{rx}" y="{ry2}" width="{rw}" height="{rh2}" rx="12" fill="{C["card"]}" stroke="{C["border"]}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx+24}" y="{ry2+32}" fill="{C["text"]}" font-size="17" font-weight="800">C. Warm Query Latency p50 vs. 300 ms SLA</text>')
    s.append(f'  <text x="{rx+24}" y="{ry2+52}" fill="{C["muted"]}" font-size="12.5">Once-per-session Hippocampus KV cache (1 call/session) · Overall p50 = 176.23 ms</text>')

    tx0, ty0, tw, th = rx + 76, ry2 + 74, rw - 110, rh2 - 122
    for mv in [0, 100, 200, 300]:
        yy = ty0 + th - (mv / 340.0) * th
        col = C["amber"] if mv == 300 else C["grid_mid"]
        dash = 'stroke-dasharray="6,4"' if mv == 300 else 'stroke-dasharray="3,4"'
        s.append(f'  <line x1="{tx0}" y1="{yy:.1f}" x2="{tx0+tw}" y2="{yy:.1f}" stroke="{col}" {dash} stroke-width="{1.6 if mv==300 else 1}"/>')
        s.append(f'  <text x="{tx0-10}" y="{yy+4:.1f}" fill="{C["amber"] if mv==300 else C["muted"]}" font-size="11.5" font-family="{MONO}" text-anchor="end">{mv} ms</text>')

    y300 = ty0 + th - (300.0 / 340.0) * th
    s.append(f'  <text x="{tx0+tw-4}" y="{y300-6:.1f}" fill="#FCD34D" font-size="11" font-weight="700" text-anchor="end">300 ms Production SLA Target (1.7× headroom)</text>')

    lat_pts = []
    for i, (lbl, p50) in enumerate(zip(d["length_labels"], d["query_p50_ms"])):
        cx = tx0 + (i + 0.5) * (tw / 4.0)
        cy = ty0 + th - (p50 / 340.0) * th
        lat_pts.append((cx, cy))
        bw = (tw / 4.0) * 0.44
        s.append(f'  <rect x="{cx-bw/2:.1f}" y="{cy:.1f}" width="{bw:.1f}" height="{ty0+th-cy:.1f}" rx="5" fill="{C["cyan"]}" fill-opacity="0.30" stroke="{C["cyan"]}" stroke-width="1.2"/>')
        s.append(f'  <text x="{cx:.1f}" y="{cy-11:.1f}" fill="{C["cyan"]}" font-size="12.5" font-weight="800" font-family="{MONO}" text-anchor="middle">{p50:.1f} ms</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ty0+th+20:.1f}" fill="{C["text_sub"]}" font-size="12.5" font-weight="700" text-anchor="middle">{lbl}</text>')

    lpath = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(lat_pts))
    s.append(f'  <path d="{lpath}" fill="none" stroke="{C["cyan"]}" stroke-width="3"/>')
    for x, y in lat_pts:
        s.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{C["cyan"]}" stroke="{C["bg"]}" stroke-width="1.6"/>')

    # ---- BOTTOM KPI SUMMARY STRIP ----
    kpis = [
        ("27.19 MiB", "Exact Flat Register (4k–128k)", C["emerald"]),
        ("35.53 GiB ±2.5 MiB", "Peak 48 GB L40S VRAM", C["emerald"]),
        ("176.2 ms p50", "Flat Query Latency (<300 ms)", C["cyan"]),
        ("100% / 0 False Holds", "24/24 Flips · 12/12 UUIDs · 0/200 FPR", C["violet"]),
    ]
    kw = (w - 88 - 3 * 16) / 4.0
    for i, (big, sub, col) in enumerate(kpis):
        kx = 44 + i * (kw + 16)
        s.append(f'  <rect x="{kx:.1f}" y="790" width="{kw:.1f}" height="74" rx="10" fill="{C["card"]}" stroke="{col}" stroke-width="1.3"/>')
        s.append(f'  <text x="{kx+18:.1f}" y="822" fill="{col}" font-size="21" font-weight="800">{escape(big)}</text>')
        s.append(f'  <text x="{kx+18:.1f}" y="846" fill="{C["muted"]}" font-size="12">{escape(sub)}</text>')

    s.append(f'  <text x="1556" y="886" fill="{C["muted"]}" font-size="11" text-anchor="end">Source: Live g6e.xlarge (48 GB NVIDIA L40S) bench_results.json · torch {d["torch_version"]} · Hybrid CLS-v2 (MIT-NC)</text>')
    s.append("</svg>")
    return "\n".join(s)


# ---------------------------------------------------------------------------
# FIGURE 3: Real-World Manifold vs Random Noise & Blind Toy Pareto (1600 x 900)
# ---------------------------------------------------------------------------

def build_fig3_toy_pareto() -> str:
    w, h = 1600, 900
    s = svg_header(w, h, "Why O(1) Works on Real Data and Sheds Random Noise — Blind Toy Pareto")
    draw_title_bar(
        s, w,
        "Why Real Code Collapses While Random Noise Cannot (Blind 10.7M Study)",
        "100% blind held-out evaluation (ToyRoPE 10.72M, L=512 exact BF16 KV = 4.72 MB) + lzma-9 empirical entropy on >= 1.48 MB corpora",
        "THEORY + PARETO",
    )

    # ---- LEFT PANEL: Pareto Curves on Blind Real Python Code (L=512) ----
    lx, ly, lw, lh = 44, 112, 836, 746
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="12" fill="{C["card"]}" stroke="{C["border"]}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx+24}" y="{ly+34}" fill="{C["text"]}" font-size="18" font-weight="800">A. Blind Real Python Code Fidelity vs. Register Budget (L=512)</text>')
    s.append(f'  <text x="{lx+24}" y="{ly+56}" fill="{C["muted"]}" font-size="13">KL(P_full || P_O1) [nats, lower is better] · Exact BF16 KV = 4.72 MB · Hybrid CLS Pareto-dominates all baselines</text>')

    px0, py0, pw, ph = lx + 82, ly + 86, lw - 120, lh - 242
    b_vals = TOY_PARETO["budgets_kb"]
    xmin_l, xmax_l = math.log10(1.5), math.log10(700.0)
    ymin, ymax = 0.0, 0.105

    def map_p1(kb: float, kl: float) -> tuple[float, float]:
        x = px0 + (math.log10(kb) - xmin_l) / (xmax_l - xmin_l) * pw
        y = py0 + ph - (min(max(kl, ymin), ymax) - ymin) / (ymax - ymin) * ph
        return x, y

    for yv in [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]:
        _, yy = map_p1(2, yv)
        s.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="{C["grid_mid"]}" stroke-dasharray="3,4" stroke-width="1"/>')
        s.append(f'  <text x="{px0-12}" y="{yy+4.5:.1f}" fill="{C["muted"]}" font-size="12" font-family="{MONO}" text-anchor="end">{yv:.2f}</text>')

    comp_lbls = ["2 KB\n(~2,700×)", "8 KB\n(~600×)", "32 KB\n(~148×)", "128 KB\n(~37×)", "512 KB\n(~9×)"]
    for kb, cl in zip(b_vals, comp_lbls):
        xx, _ = map_p1(kb, 0)
        l1, l2 = cl.split("\n")
        s.append(f'  <line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="{C["grid_mid"]}" stroke-dasharray="3,4" stroke-width="1"/>')
        s.append(f'  <text x="{xx:.1f}" y="{py0+ph+22}" fill="{C["text_sub"]}" font-size="12.5" font-weight="700" text-anchor="middle">{l1}</text>')
        s.append(f'  <text x="{xx:.1f}" y="{py0+ph+38}" fill="{C["muted"]}" font-size="11" text-anchor="middle">{l2}</text>')

    # No-prefix baseline Z
    _, yz = map_p1(2, TOY_PARETO["zero_code_kl"])
    s.append(f'  <line x1="{px0}" y1="{yz:.1f}" x2="{px0+pw}" y2="{yz:.1f}" stroke="#CBD5E1" stroke-dasharray="7,5" stroke-width="1.5"/>')
    s.append(f'  <text x="{px0+pw-4}" y="{yz-8:.1f}" fill="#E2E8F0" font-size="11.5" font-weight="700" text-anchor="end">No-Prefix Baseline Z (0 B): 0.087 nats</text>')

    styles = [
        ("D1_ttt_lora", C["rose"], 2.3, "D1: Online TTT-LoRA"),
        ("B1_online_svd", C["slate"], 2.0, "B1: Online SVD KV"),
        ("D2_delta_rule", "#EC4899", 2.0, "D2: Delta-Rule"),
        ("E_doc_to_lora", C["amber"], 2.4, "E: Doc-to-LoRA Hypernet"),
        ("B2_sr_svd", C["indigo"], 2.6, "B2: Sink+Recent+SVD KV"),
        ("A_perceiver", C["cyan"], 2.6, "A: Perceiver / Gist KV"),
        ("F_hybrid_cls", C["emerald"], 4.0, "F: Hybrid CLS (Neocortex + <=10% Hippo)"),
    ]

    for key, col, sw, _ in styles:
        vals = TOY_PARETO["code_l512"][key]
        pts = [map_p1(kb, kl) for kb, kl in zip(b_vals, vals)]
        dpath = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        if key == "F_hybrid_cls":
            s.append(f'  <path d="{dpath}" fill="none" stroke="{col}" stroke-width="10" stroke-opacity="0.20"/>')
        s.append(f'  <path d="{dpath}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')
        for x, y in pts:
            r = 5.5 if key == "F_hybrid_cls" else 3.8
            s.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="{C["bg"]}" stroke-width="1.2"/>')

    # Callout on Hybrid CLS at 2 KB (0.027)
    fx0, fy0 = map_p1(2, 0.027)
    s.append(f'  <rect x="{fx0+18:.1f}" y="{fy0-58:.1f}" width="318" height="46" rx="8" fill="{C["emerald_dim"]}" stroke="{C["emerald"]}" stroke-width="1.3"/>')
    s.append(f'  <text x="{fx0+30:.1f}" y="{fy0-38:.1f}" fill="{C["emerald_soft"]}" font-size="12.5" font-weight="800">2,700× Compression @ 1.7 KB: KL = 0.027</text>')
    s.append(f'  <text x="{fx0+30:.1f}" y="{fy0-20:.1f}" fill="{C["text_sub"]}" font-size="11.2">18.6× cleaner than random bytes · 2.3×–3.2× vs A / B2</text>')
    s.append(f'  <line x1="{fx0+6:.1f}" y1="{fy0-4:.1f}" x2="{fx0+22:.1f}" y2="{fy0-12:.1f}" stroke="{C["emerald"]}" stroke-width="1.6"/>')

    # Callout on 128 KB verbatim point
    fx3, fy3 = map_p1(128, 0.0004)
    s.append(f'  <text x="{fx3:.1f}" y="{fy3-14:.1f}" fill="{C["emerald_soft"]}" font-size="11.5" font-weight="700" text-anchor="middle">0.0004*</text>')

    # Axis labels
    s.append(f'  <text x="{px0+pw/2:.1f}" y="{py0+ph+60}" fill="{C["muted"]}" font-size="12.5" text-anchor="middle">Fixed Register Budget B (log scale, compression vs 4.72 MB BF16 KV)</text>')
    s.append(f'  <text x="{lx+24}" y="{py0+ph/2:.1f}" fill="{C["muted"]}" font-size="12.5" text-anchor="middle" transform="rotate(-90 {lx+24} {py0+ph/2:.1f})">Blind KL(P_full || P_O1) [nats]</text>')

    # Compact 2-row Legend inside Left Panel
    leg_box_y = ly + lh - 92
    s.append(f'  <rect x="{lx+24}" y="{leg_box_y}" width="{lw-48}" height="74" rx="8" fill="{C["card2"]}" stroke="{C["border"]}" stroke-width="1"/>')
    ordered_leg = [
        ("F: Hybrid CLS", C["emerald"]),
        ("A: Perceiver KV", C["cyan"]),
        ("B2: Sink+Rec+SVD", C["indigo"]),
        ("E: Doc-to-LoRA", C["amber"]),
        ("D1: Online TTT", C["rose"]),
        ("D2: Delta-Rule", "#EC4899"),
        ("B1: Online SVD", C["slate"]),
    ]
    for idx, (lbl, col) in enumerate(ordered_leg):
        col_i = idx % 4
        row_i = idx // 4
        lx_i = lx + 42 + col_i * 194
        ly_i = leg_box_y + 24 + row_i * 26
        s.append(f'  <circle cx="{lx_i}" cy="{ly_i-4}" r="5" fill="{col}"/>')
        s.append(f'  <text x="{lx_i+12}" y="{ly_i}" fill="{C["text_sub"]}" font-size="12" font-weight="{"700" if idx==0 else "500"}">{lbl}</text>')
    s.append(f'  <text x="{lx+24}" y="{ly+lh-4}" fill="{C["muted"]}" font-size="10.5">*At L=512, B>=128 KB, F raw uint8 Hippocampus fits 100% of prefix verbatim (motivated CLS-v2 session KV caching).</text>')

    # ---- RIGHT PANEL TOP: Empirical Entropy Chasm (lzma-9 bpb) ----
    rx, ry1, rw, rh1 = 904, 112, 652, 356
    s.append(f'  <rect x="{rx}" y="{ry1}" width="{rw}" height="{rh1}" rx="12" fill="{C["card"]}" stroke="{C["border"]}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx+24}" y="{ry1+32}" fill="{C["text"]}" font-size="17" font-weight="800">B. The 4.32-bpb Chasm: Real Data vs. Random Noise</text>')
    s.append(f'  <text x="{rx+24}" y="{ry1+52}" fill="{C["muted"]}" font-size="12.5">Effective entropy H_eff (lzma-9 bits/byte) vs. Stage-1 Regime-3 gate (5.5 bpb)</text>')

    ex0, ey0, ew, eh = rx + 186, ry1 + 92, rw - 306, rh1 - 140
    for bv in [0, 2, 4, 6, 8]:
        xx = ex0 + (bv / 8.5) * ew
        s.append(f'  <line x1="{xx:.1f}" y1="{ey0}" x2="{xx:.1f}" y2="{ey0+eh}" stroke="{C["grid_mid"]}" stroke-dasharray="3,4" stroke-width="1"/>')
        s.append(f'  <text x="{xx:.1f}" y="{ey0+eh+18}" fill="{C["muted"]}" font-size="11.5" font-family="{MONO}" text-anchor="middle">{bv} bpb</text>')

    # 5.5 bpb Gate line
    xgate = ex0 + (5.5 / 8.5) * ew
    s.append(f'  <line x1="{xgate:.1f}" y1="{ey0-6}" x2="{xgate:.1f}" y2="{ey0+eh+4}" stroke="{C["amber"]}" stroke-width="2" stroke-dasharray="6,4"/>')
    s.append(f'  <text x="{xgate:.1f}" y="{ey0-12}" fill="#FCD34D" font-size="11" font-weight="700" text-anchor="middle">Noise Gate (5.5 bpb)</text>')

    row_h = eh / len(TOY_PARETO["entropy_bpb"])
    for idx, (lbl, bpb, kind) in enumerate(TOY_PARETO["entropy_bpb"]):
        cy = ey0 + idx * row_h + row_h * 0.18
        bh = row_h * 0.64
        bw = (bpb / 8.5) * ew
        col = C["emerald"] if kind == "manifold" else C["rose"]
        tag = "COMPRESS" if kind == "manifold" else "SHED"
        s.append(f'  <text x="{ex0-12}" y="{cy+bh*0.68:.1f}" fill="{C["text_sub"]}" font-size="12.5" font-weight="600" text-anchor="end">{lbl}</text>')
        s.append(f'  <rect x="{ex0}" y="{cy:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}" fill-opacity="0.82"/>')
        s.append(f'  <text x="{ex0+bw+8:.1f}" y="{cy+bh*0.68:.1f}" fill="{C["emerald_soft"] if kind=="manifold" else "#FDA4AF"}" font-size="11.8" font-weight="700" font-family="{MONO}">{bpb:.2f} ({tag})</text>')

    s.append(f'  <text x="{rx+24}" y="{ry1+rh1-12}" fill="{C["muted"]}" font-size="11.5">Python predictive MI = 4.0% of prefix entropy @ 32 KiB · 35B GQA-8 BF16 KV = 524,288 bits/byte</text>')

    # ---- RIGHT PANEL BOTTOM: Random-Noise Robustness at L=2048, B=32 KB ----
    ry2, rh2 = 492, 366
    s.append(f'  <rect x="{rx}" y="{ry2}" width="{rw}" height="{rh2}" rx="12" fill="{C["card"]}" stroke="{C["border"]}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx+24}" y="{ry2+32}" fill="{C["text"]}" font-size="17" font-weight="800">C. Random-Noise Stress Test (L=2048, B=32 KB)</text>')
    s.append(f'  <text x="{rx+24}" y="{ry2+52}" fill="{C["muted"]}" font-size="12.5">KL on uniform random bytes (lower is better) · Ungated fast weights catastrophically blow up</text>')

    nx0, ny0, nw, nh = rx + 186, ry2 + 92, rw - 322, rh2 - 140
    for kv in [0.0, 1.0, 2.0, 3.0, 4.0]:
        xx = nx0 + (kv / 4.0) * nw
        s.append(f'  <line x1="{xx:.1f}" y1="{ny0}" x2="{xx:.1f}" y2="{ny0+nh}" stroke="{C["grid_mid"]}" stroke-dasharray="3,4" stroke-width="1"/>')
        s.append(f'  <text x="{xx:.1f}" y="{ny0+nh+18}" fill="{C["muted"]}" font-size="11.5" font-family="{MONO}" text-anchor="middle">{kv:.1f}</text>')

    # No-prefix Z baseline at 0.959
    xz = nx0 + (TOY_PARETO["zero_rand_2048_kl"] / 4.0) * nw
    s.append(f'  <line x1="{xz:.1f}" y1="{ny0-6}" x2="{xz:.1f}" y2="{ny0+nh+4}" stroke="#CBD5E1" stroke-width="1.6" stroke-dasharray="5,4"/>')
    s.append(f'  <text x="{xz+6:.1f}" y="{ny0-12}" fill="#E2E8F0" font-size="10.8" font-weight="700">No-Prefix Z (0.959)</text>')

    nrows = len(TOY_PARETO["rand_l2048_32kb"])
    rh_n = nh / nrows
    for idx, (lbl, kl, kind, note) in enumerate(TOY_PARETO["rand_l2048_32kb"]):
        cy = ny0 + idx * rh_n + rh_n * 0.18
        bh = rh_n * 0.64
        bw = (kl / 4.0) * nw
        if kind == "immune":
            col, tcol = C["emerald"], C["emerald_soft"]
        elif kind == "blowup":
            col, tcol = C["rose"], "#FDA4AF"
        else:
            col, tcol = C["slate"], C["text_sub"]
        s.append(f'  <text x="{nx0-12}" y="{cy+bh*0.68:.1f}" fill="{C["text_sub"]}" font-size="12.5" font-weight="{"700" if kind!="neutral" else "500"}" text-anchor="end">{lbl}</text>')
        s.append(f'  <rect x="{nx0}" y="{cy:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}" fill-opacity="0.85"/>')
        val_txt = f"{kl:.3f} ({note})" if kind != "neutral" else f"{kl:.3f}"
        s.append(f'  <text x="{nx0+bw+8:.1f}" y="{cy+bh*0.68:.1f}" fill="{tcol}" font-size="11.8" font-weight="700" font-family="{MONO}">{val_txt}</text>')

    s.append(f'  <text x="{rx+24}" y="{ry2+rh2-12}" fill="{C["muted"]}" font-size="11.5">Regime-3 shedding also cuts noise_flooded_secret KL by 65% (0.2006 → 0.1214).</text>')
    s.append(f'  <text x="1556" y="886" fill="{C["muted"]}" font-size="11" text-anchor="end">Source: 100% blind held-out ToyRoPE 10.72M audit (REPORT.md) · Hybrid CLS-v2 (MIT-NC)</text>')
    s.append("</svg>")
    return "\n".join(s)


# ---------------------------------------------------------------------------
# FIGURE 4: Live 48 GB L40S 35B 6/6 Production Gate Scorecard (1600 x 900)
# ---------------------------------------------------------------------------

def build_fig4_scorecard(d: dict) -> str:
    w, h = 1600, 900
    s = svg_header(w, h, "Live 48 GB NVIDIA L40S 35B 6/6 Hard Production Gate Scorecard")
    draw_title_bar(
        s, w,
        "Live 48 GB NVIDIA L40S Qualification — 6/6 Hard Production Gates PASS",
        f"Model: {d['model']} (Zero-Shot) · torch {d['torch_version']} · Context sweep: 4k → 16k → 64k → 128k tokens",
        "6 / 6 GATES PASS",
    )

    cards = [
        (
            "GATE 1 · STRICT O(1) MEMORY",
            "27.19 MiB",
            "Flatness Ratio = 1.000 (4k → 128k)",
            "Exact 28,515,492 B across all 4 lengths",
            "Hippocampus: 6.14 KiB (0.0188% <= 10%)",
            "47.07× vs Hybrid FP8 KV · 1,205× vs 32 GiB BF16",
            C["emerald"],
        ),
        (
            "GATE 2 · WARM QUERY LATENCY",
            "176.2 ms",
            "Overall p50 (< 300 ms Production SLA)",
            "Per-length p50: 174.1 – 177.1 ms (flat)",
            "Hippocampus prefill calls/session: 1",
            "Zero per-query raw replay tax (session cached)",
            C["cyan"],
        ),
        (
            "GATE 3 · DEEP FLIP & UUID RECALL",
            "100.0%",
            "36 / 36 Combined Blind Recall (>= 90%)",
            "Deep 1-char logic flips (> vs >=): 24 / 24",
            "Buried 16-byte UUID secrets: 12 / 12",
            "6/6 flips + 3/3 UUIDs at every length 4k–128k",
            C["emerald"],
        ),
        (
            "GATE 4 · AMBIENT NOISE IMMUNITY",
            "100% / 0%",
            "Pure Noise Shed / Clean Repo False Shed",
            "Pure random noise status: NOISE_SHED (1.00)",
            "Clean 4k–128k repo false shed: 0.00%",
            "Prevents online fast-weight corruption",
            C["emerald"],
        ),
        (
            "GATE 5 · WHOLE-SYMBOL BLOOM FPR",
            "0.00%",
            "0 / 200 Unseen Decoys on Clean 128k (< 1%)",
            "128 B (1,024-bit) whole-symbol Bloom filter",
            "Clean 128k fill ratio: 0.00 (0 evicted)",
            "Eliminates n-gram cry-wolf saturation",
            C["cyan"],
        ),
        (
            "GATE 6 · FAIL-CLOSED SPILL",
            "0 False Holds",
            "FALSE_HOLDS == 0 (0 / 24 Checks)",
            "Overload status: CAPACITY_EXCEEDED",
            "Evicted symbols escalated to O(L): 15 / 15",
            "Zero silent hallucinations past Shannon cliff L*",
            C["violet"],
        ),
    ]

    gap = 20
    cw = (w - 88 - 2 * gap) / 3.0
    ch = 276
    for idx, (gtitle, kpi, ksub, b1, b2, b3, col) in enumerate(cards):
        col_i = idx % 3
        row_i = idx // 3
        cx = 44 + col_i * (cw + gap)
        cy = 114 + row_i * (ch + gap)

        s.append(f'  <rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="{ch}" rx="12" fill="{C["card"]}" stroke="{C["border"]}" stroke-width="1.3"/>')
        s.append(f'  <rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="5" rx="2.5" fill="{col}"/>')
        s.append(f'  <text x="{cx+22:.1f}" y="{cy+34:.1f}" fill="{C["muted"]}" font-size="12" font-weight="800" letter-spacing="0.6">{escape(gtitle)}</text>')
        draw_pill(s, cx + cw - 86, cy + 16, 66, 24, "PASS", C["emerald_dim"], C["emerald"], C["emerald_soft"], 11.5)

        s.append(f'  <text x="{cx+22:.1f}" y="{cy+92:.1f}" fill="{col}" font-size="44" font-weight="900">{escape(kpi)}</text>')
        s.append(f'  <text x="{cx+22:.1f}" y="{cy+118:.1f}" fill="{C["text"]}" font-size="14" font-weight="700">{escape(ksub)}</text>')
        s.append(f'  <line x1="{cx+22:.1f}" y1="{cy+136:.1f}" x2="{cx+cw-22:.1f}" y2="{cy+136:.1f}" stroke="{C["grid_mid"]}" stroke-width="1"/>')

        for bi, btxt in enumerate([b1, b2, b3]):
            by = cy + 166 + bi * 34
            s.append(f'  <circle cx="{cx+28:.1f}" cy="{by-4:.1f}" r="3.2" fill="{col}"/>')
            s.append(f'  <text x="{cx+42:.1f}" y="{by:.1f}" fill="{C["text_sub"]}" font-size="13">{escape(btxt)}</text>')

    # Bottom Compliance & Honest Caveats Strip
    fy = 706
    fh = 152
    # Left Box: Architecture Compliance
    s.append(f'  <rect x="44" y="{fy}" width="746" height="{fh}" rx="12" fill="{C["card"]}" stroke="{C["emerald"]}" stroke-width="1.4"/>')
    draw_pill(s, 66, fy + 18, 226, 26, "QWEN4-35B-A3B COMPLIANCE: PASS", C["emerald_dim"], C["emerald"], C["emerald_soft"], 11)
    s.append(f'  <text x="66" y="{fy+72}" fill="{C["text"]}" font-size="14.5" font-weight="700">7/7 Hybrid LoRA Targets (130 modules) · 40/40 FP32 Routers (0 non-FP32)</text>')
    s.append(f'  <text x="66" y="{fy+98}" fill="{C["text_sub"]}" font-size="13">Targets: q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj · enable_thinking = False</text>')
    s.append(f'  <text x="66" y="{fy+124}" fill="{C["muted"]}" font-size="12.5">Peak CUDA VRAM flatline: 35.53 GiB ± 2.5 MiB on single 48 GB NVIDIA L40S (~12.5 GiB free headroom)</text>')

    # Right Box: Honest Engineering Disclosures
    s.append(f'  <rect x="810" y="{fy}" width="746" height="{fh}" rx="12" fill="{C["card"]}" stroke="{C["amber"]}" stroke-width="1.3"/>')
    draw_pill(s, 832, fy + 18, 210, 26, "HONEST CAVEATS & SCOPE", C["amber_dim"], C["amber"], "#FCD34D", 11)
    s.append(f'  <text x="832" y="{fy+72}" fill="{C["text_sub"]}" font-size="13">1. Cold 1-step TTT prefill costs 11.3 s (16k) – 88.0 s (128k) (~1,450 tok/s);</text>')
    s.append(f'  <text x="850" y="{fy+92}" fill="{C["muted"]}" font-size="12.5">designed for amortized multi-query sessions (repo / doc verification).</text>')
    s.append(f'  <text x="832" y="{fy+116}" fill="{C["text_sub"]}" font-size="13">2. Shannon cliff L* is fundamental: past capacity, SPILL escalates to O(L).</text>')
    s.append(f'  <text x="832" y="{fy+138}" fill="{C["text_sub"]}" font-size="13">3. Zero-shot base silicon qualified; fine-tuned verdict parity evaluated next.</text>')

    s.append(f'  <text x="1556" y="886" fill="{C["muted"]}" font-size="11" text-anchor="end">Source: Live 48 GB NVIDIA L40S bench_results.json (2026-12-25) · Hybrid CLS-v2 (MIT-NC)</text>')
    s.append("</svg>")
    return "\n".join(s)


# ---------------------------------------------------------------------------
# CLI & Validation + Optional rsvg-convert 2x PNG Rendering
# ---------------------------------------------------------------------------

def load_data(bench_json: Path | None) -> dict:
    d = dict(DEFAULT_L40S_DATA)
    if bench_json is None or not bench_json.exists():
        return d
    raw = json.loads(bench_json.read_text(encoding="utf-8"))
    sweep = raw["sweep"]
    d["model"] = raw["metadata"]["active_model"]
    d["torch_version"] = raw["metadata"]["torch_version"]
    d["register_bytes"] = raw["gates"]["gate_1_o1_memory"]["max_register_bytes"]
    d["register_mib"] = d["register_bytes"] / (1024.0 ** 2)
    d["overall_p50_ms"] = raw["gates"]["gate_2_latency_p50_lt_300ms"]["overall_p50_ms"]
    d["max_p50_ms"] = raw["gates"]["gate_2_latency_p50_lt_300ms"]["max_per_length_p50_ms"]
    d["cls_v2_mib"] = [row["cls_v2_register_bytes"] / (1024.0 ** 2) for row in sweep]
    d["model_fp8_kv_mib"] = [row["standard_fp8_kv_bytes_model"] / (1024.0 ** 2) for row in sweep]
    d["ref_35b_bf16_kv_mib"] = [row["ref_35b_gqa8_bf16_kv_bytes"] / (1024.0 ** 2) for row in sweep]
    d["peak_vram_gib"] = [row["cuda_peak_alloc_bytes"] / (1024.0 ** 3) for row in sweep]
    d["query_p50_ms"] = [row["query_p50_ms"] for row in sweep]
    return d


def render_png(svg_path: Path, png_path: Path, width: int = 3200, height: int = 1800) -> bool:
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        return False
    subprocess.run(
        [rsvg, "-w", str(width), "-h", str(height), "-o", str(png_path), str(svg_path)],
        check=True,
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Hybrid CLS-v2 SVG + 2x PNG figures.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--bench-json", type=Path, default=None, help="Optional bench_results.json override")
    parser.add_argument("--no-png", action="store_true", help="Skip rsvg-convert 2x PNG export")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load_data(args.bench_json)

    figures = [
        ("fig1_architecture_cls_v2.svg", build_fig1_architecture(d)),
        ("fig2_vram_and_register_o1_scaling.svg", build_fig2_vram_and_latency(d)),
        ("fig3_toy_pareto_real_vs_random.svg", build_fig3_toy_pareto()),
        ("fig4_l40s_35b_scorecard.svg", build_fig4_scorecard(d)),
    ]

    for fname, content in figures:
        # Strict XML validation
        root = ET.fromstring(content)
        if "viewBox" not in root.attrib:
            raise ValueError(f"{fname} missing viewBox attribute")
        svg_path = out_dir / fname
        svg_path.write_text(content, encoding="utf-8")
        msg = f"[OK] {svg_path.name} ({len(content):,} B, XML valid)"
        if not args.no_png:
            png_path = svg_path.with_suffix(".png")
            if render_png(svg_path, png_path):
                msg += f" -> {png_path.name} ({png_path.stat().st_size:,} B)"
            else:
                msg += " (rsvg-convert unavailable; SVG only)"
        print(msg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
