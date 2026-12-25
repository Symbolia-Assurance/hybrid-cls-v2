# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Minimal Domain-General Semantic Hippocampus (Zero Regexes, Zero AST, Zero Language Lock-In).

Model-intrinsic O(L) Stage-1 semantic salience detector that operates purely on the causal LM's
own next-token predictive distributions `P_t = softmax(z_{t-1})` emitted during Stage 1's single
O(L) forward pass. Requires ZERO regular expressions, ZERO AST parsers, and ZERO hardcoded
language or domain keywords — working identically across arbitrary programming languages,
natural-language prose, SQL/IAM policies, clinical notes, non-English contracts, and novel schemas.

Mathematical 2-Axis (+ Violated-Expectation Duality) Formulation:
  1. Axis 1 — Multi-Scale Cold-Start-Safe Window-Integral Excess Surprisal (`W_macro`, `W_micro`):
     Detects arbitrary high-entropy irreducible bindings (UUIDs, secret keys, contract/patient IDs,
     exact numeric amounts, novel clauses) via O(L) prefix sums over excess surprisal anchored
     against `min(flank_ambient, global_non_noise_baseline)` so document-start headers are never
     suppressed by cold-start right-flank inflation.
  2. Axis 2a — Noise-Gated Bimodal / Oligomodal Decision-Fork Detector (`F_t`):
     Detects low-surprisal closed-set semantic branches (`return True/False`, `>=` vs `>`,
     `shall not`, `ALLOW` vs `DENY`, `contraindicated`, `5 mg` vs `50 mg`, `ne doit pas`,
     `darf nicht`) where `P_t` concentrates probability mass onto a small discrete set of
     `k in {2, ..., K}` competing choices:
         F_bi(P_t)    = M_2^alpha * h_2(p_(2) / M_2)
         F_oligo(P_t) = M_K^beta  * H(P_topK / M_K) / log2(K)
         F_t          = (1 - is_noise_t) * max(F_bi(P_t), F_oligo(P_t))
     Naturally separates closed-set semantic forks from:
       - Predictable boilerplate (`p_(1) ~ 0.99` -> `h_2 ~ 0`, `F_t ~ 0`),
       - Diffuse open-class prose (`M_2 ~ 0.15`, `M_4 ~ 0.25` -> `M_2^2 ~ 0.02`, `M_4^3 ~ 0.015`),
       - Sustained random noise (`is_noise_t == True` and `M_K ~ 0` -> `F_t == 0`).
  3. Axis 2b — Noise-Gated Violated-Expectation Ratio (`R_t`):
     Dual to `F_t`: when in-context induction heads make the LM confidently expect a repeated
     pattern (`H(P_t)` tiny) and a single-token flip contradicts it (`s_t` high, e.g., one `>=`
     or `False` or `DENY` buried inside 30 identical `>` / `True` / `ALLOW` templates), `F_t ~ 0`
     while `R_t = (1 - is_noise_t) * relu(s_t - s_min) / max(H(P_t), eps_H)` spikes by 10x-100x,
     whereas diffuse open-class prose stays near `s_t / H_t ~ 1.0-1.8`.

All three signals are strictly O(L) in time and ephemeral Stage-1 memory, add < 0.2% FLOPs over
the Stage-1 forward pass (zero extra forward/backward passes), and emit standard `CandidateSpan`
objects compatible with Stage-3 `HippocampusEpisodicStore` and Stage-4 `WholeSymbolSpillBoundary`.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_compat import estimate_chunk_forward_flops, infer_vocab_size, model_forward
from .router import CandidateSpan

LN2 = math.log(2.0)


@dataclass(frozen=True)
class SemanticSalienceConfig:
    """Hyperparameters for the Minimal Domain-General Semantic Hippocampus.

    All defaults are domain-agnostic information-theoretic quantities (bits, probabilities,
    and token counts) with zero language-specific rules.
    """

    # Axis 2a: Bimodal & Oligomodal Fork Detector
    topk: int = 4
    bimodal_power: float = 2.0
    oligomodal_power: float = 3.0
    fork_threshold: float = 0.42
    fork_excess_margin: float = 0.18
    fork_max_entropy_bits: float = 3.8
    fork_min_p2: float = 0.10
    enable_fork_axis: bool = True

    # Axis 2b: Violated-Expectation Ratio (relu(s_t - s_min) / max(H_t, eps))
    violation_min_surprisal: float = 4.0
    violation_entropy_floor: float = 0.25
    violation_ratio_threshold: float = 8.0
    enable_violation_axis: bool = True

    # Axis 1: Multi-Scale Cold-Start-Safe Window-Integral Excess Surprisal
    macro_window: int = 24
    micro_window: int = 6
    macro_min_bits: float = 18.0
    micro_min_bits: float = 10.0
    use_cold_start_safe_ambient: bool = True
    cold_start_median_scale: float = 1.5
    cold_start_floor_bits: float = 2.0

    # Adaptive Contiguous Span Expansion (avoids clipping long UUIDs or multi-token clauses)
    expand_spike_bits: float = 1.50
    expand_fork_floor: float = 0.38
    expand_violation_floor: float = 6.0
    expand_gap_bridge: int = 4
    context_pad_tokens: int = 3
    max_span_tokens: int = 40
    max_merge_tokens: int = 64
    min_span_tokens: int = 3
    merge_adjacent_gap: int = 3
    dedup_overlap_ratio: float = 0.45

    # Candidate budgets & calibration guard
    max_macro_peaks: int = 24
    max_micro_peaks: int = 20
    max_fork_peaks: int = 20
    max_violation_peaks: int = 16
    max_candidates: int = 64
    calibration_entropy_ratio: float = 0.72

    def __post_init__(self) -> None:
        if self.topk < 2:
            raise ValueError(f"topk must be >= 2, got {self.topk}")
        if self.macro_window < 4 or self.micro_window < 2:
            raise ValueError("macro_window must be >= 4 and micro_window >= 2")
        if self.max_span_tokens < self.min_span_tokens:
            raise ValueError("max_span_tokens must be >= min_span_tokens")
        if self.violation_entropy_floor <= 0.0:
            raise ValueError("violation_entropy_floor must be > 0")


@dataclass
class TokenSalienceSignals:
    """Strictly ephemeral O(L) Stage-1 model-intrinsic salience tensors.

    Never stored inside `CLSV2Register` (preserves strict O(1) register memory).
    """

    surprisal_bits: torch.Tensor      # [L] float32: -log2 P_t(x_t)
    entropy_bits: torch.Tensor        # [L] float32: H(P_t) in bits
    top2_mass: torch.Tensor           # [L] float32: p_(1) + p_(2)
    topk_mass: torch.Tensor           # [L] float32: sum_{j=1..K} p_(j)
    bimodal_fork: torch.Tensor        # [L] float32: M_2^alpha * h_2(p_(2)/M_2)
    oligomodal_fork: torch.Tensor     # [L] float32: M_K^beta * H_topK / log2(K)
    fork_score: torch.Tensor          # [L] float32: noise-gated max(bimodal, oligomodal)
    violation_ratio: torch.Tensor     # [L] float32: noise-gated relu(s_t - s_min) / max(H_t, eps)
    excess_spike_bits: torch.Tensor   # [L] float32: cold-start-safe noise-gated excess surprisal
    macro_excess_bits: torch.Tensor   # [L] float32: macro sliding window integral of excess_spike_bits
    micro_excess_bits: torch.Tensor   # [L] float32: micro sliding window integral of excess_spike_bits
    is_noise: torch.Tensor            # [L] bool: Regime-3 sustained noise mask
    ambient_bpb: torch.Tensor         # [L] float32: flanking ambient rate (bits/byte)
    is_calibrated: bool               # True iff model entropy/surprisal is below uniform random guard
    extra_salience_flops: float       # Analytical extra FLOPs for top-K fork + violation computation


def estimate_salience_extra_flops(num_tokens: int, vocab_size: int, topk: int = 4) -> float:
    """Analytical FLOPs added by top-K fork & violated-expectation computation beyond Stage-1 logits.

    Stage 1 already computes `log_softmax`, `probs = log_probs.exp()`, `entropy`, and `surprisal`.
    The incremental work per token is:
      - `torch.topk(probs, k=K)` selection: ~`V * ceil(log2(K + 1))` scalar comparisons/ops
      - Fork & violation arithmetic over `K` values: ~`16 * K + 20` scalar ops
      - Prefix sums & adaptive span expansion: ~`12` scalar ops per token
    """
    k = max(2, int(topk))
    v = max(2, int(vocab_size))
    topk_ops = float(v) * float(max(2, int(math.ceil(math.log2(k + 1)))))
    per_tok = topk_ops + float(16 * k + 32)
    return float(max(0, int(num_tokens))) * per_tok


def compute_distribution_salience(
    probs: torch.Tensor,
    target_ids: torch.Tensor,
    config: Optional[SemanticSalienceConfig] = None,
    log_probs: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute exact per-token information-theoretic salience from predictive distributions `P_t`.

    Args:
        probs: Tensor of shape `[N, V]` containing valid probability distributions along dim=-1.
        target_ids: Long tensor of shape `[N]` containing observed next-token IDs.
        config: Optional `SemanticSalienceConfig`.
        log_probs: Optional precomputed `log(probs)` `[N, V]` in natural log (avoids redundant log).

    Returns:
        Dict of `[N]` float32 tensors:
          - `surprisal_bits`, `entropy_bits`, `top2_mass`, `topk_mass`,
          - `bimodal_fork`, `oligomodal_fork`, `raw_fork_score`, `raw_violation_ratio`.
    """
    cfg = config or SemanticSalienceConfig()
    if probs.ndim != 2:
        raise ValueError(f"Expected probs shape [N, V], got {tuple(probs.shape)}")
    n, vocab = int(probs.shape[0]), int(probs.shape[1])
    if n == 0:
        z = torch.zeros(0, dtype=torch.float32, device=probs.device)
        return {
            "surprisal_bits": z,
            "entropy_bits": z,
            "top2_mass": z,
            "topk_mass": z,
            "bimodal_fork": z,
            "oligomodal_fork": z,
            "raw_fork_score": z,
            "raw_violation_ratio": z,
        }

    p = probs.float()
    if log_probs is None:
        lp = torch.log(p.clamp(min=1e-12))
    else:
        lp = log_probs.float()

    # Exact predictive entropy H(P_t) and observed surprisal s_t in bits
    ent_bits = (-(p * lp).sum(dim=-1)).clamp(min=0.0) / LN2
    tg = target_ids.to(device=p.device, dtype=torch.long).clamp(0, vocab - 1)
    surp_bits = (-lp.gather(1, tg.unsqueeze(1)).squeeze(1)).clamp(min=0.0) / LN2

    # Axis 2a: Top-K Bimodal & Oligomodal Closed-Set Fork Detector
    k = min(int(cfg.topk), vocab)
    topv, _ = torch.topk(p, k=k, dim=-1, sorted=True)
    p1 = topv[:, 0]
    p2 = topv[:, 1] if k >= 2 else torch.zeros_like(p1)
    m2 = (p1 + p2).clamp(min=0.0, max=1.0)
    mk = topv.sum(dim=-1).clamp(min=0.0, max=1.0)

    # Bimodal fork: F_bi = M_2^alpha * h_2(p_2 / M_2)
    q2 = (p2 / m2.clamp(min=1e-9)).clamp(min=1e-7, max=1.0 - 1e-7)
    h2 = -(q2 * torch.log2(q2) + (1.0 - q2) * torch.log2(1.0 - q2))
    h2 = torch.where(p2 > 1e-6, h2, torch.zeros_like(h2))
    f_bi = (m2.pow(float(cfg.bimodal_power))) * h2

    # Oligomodal K-way fork: F_oligo = M_K^beta * H(topK / M_K) / log2(K)
    if k > 2:
        qk = (topv / mk.unsqueeze(-1).clamp(min=1e-9)).clamp(min=1e-9)
        hk_norm = (-(qk * torch.log2(qk)).sum(dim=-1)).clamp(min=0.0) / math.log2(float(k))
        f_oligo = (mk.pow(float(cfg.oligomodal_power))) * hk_norm
    else:
        f_oligo = f_bi

    raw_fork = torch.maximum(f_bi, f_oligo)
    # Focused-entropy & minimum competition gate (strictly suppresses uniform/diffuse tails)
    fork_gate = (ent_bits <= float(cfg.fork_max_entropy_bits)) & (p2 >= float(cfg.fork_min_p2))
    raw_fork = torch.where(fork_gate, raw_fork, torch.zeros_like(raw_fork))

    # Axis 2b: Violated-Expectation Ratio R_t = relu(s_t - s_min) / max(H_t, eps_H)
    excess_s = (surp_bits - float(cfg.violation_min_surprisal)).clamp(min=0.0)
    raw_viol = excess_s / ent_bits.clamp(min=float(cfg.violation_entropy_floor))

    return {
        "surprisal_bits": surp_bits,
        "entropy_bits": ent_bits,
        "top2_mass": m2,
        "topk_mass": mk,
        "bimodal_fork": f_bi,
        "oligomodal_fork": f_oligo,
        "raw_fork_score": raw_fork,
        "raw_violation_ratio": raw_viol,
    }


def compute_flanking_ambient(
    rate_per_tok: torch.Tensor,
    flank_inner: int = 16,
    flank_outer: int = 64,
) -> torch.Tensor:
    """Strictly O(L) flanking ambient information rate via cumulative sum.

    Isolated high-entropy needles inside clean structured context have low-entropy flanks on at
    least one side (`min(l_mean, r_mean)` is low), whereas sustained random noise has high-entropy
    flanks on BOTH sides.
    """
    L = int(rate_per_tok.numel())
    if L == 0:
        return torch.zeros(0, dtype=torch.float32)

    r = rate_per_tok.detach().cpu().float()
    global_med = float(r.median().item())
    if L < 2 * int(flank_inner):
        return torch.full_like(r, global_med)

    csum = torch.cat([torch.zeros(1, dtype=torch.float32), r.cumsum(0)])
    idx = torch.arange(L, dtype=torch.long)
    fi = int(flank_inner)
    fo = int(flank_outer)

    l_lo = (idx - fo).clamp(min=0, max=L)
    l_hi = (idx - fi).clamp(min=0, max=L)
    l_cnt = (l_hi - l_lo).float()
    l_sum = csum[l_hi] - csum[l_lo]
    l_mean = torch.where(
        l_cnt >= 8.0,
        l_sum / l_cnt.clamp(min=1.0),
        torch.full_like(l_sum, float("inf")),
    )

    r_lo = (idx + fi + 1).clamp(min=0, max=L)
    r_hi = (idx + fo + 1).clamp(min=0, max=L)
    r_cnt = (r_hi - r_lo).float()
    r_sum = csum[r_hi] - csum[r_lo]
    r_mean = torch.where(
        r_cnt >= 8.0,
        r_sum / r_cnt.clamp(min=1.0),
        torch.full_like(r_sum, float("inf")),
    )

    both_or_either = torch.minimum(l_mean, r_mean)
    return torch.where(
        torch.isfinite(both_or_either),
        both_or_either,
        torch.full_like(r, global_med),
    )


def _sliding_window_sum(vals: torch.Tensor, window: int) -> torch.Tensor:
    """Centered strictly O(L) sliding window integral via prefix sum."""
    L = int(vals.numel())
    out = torch.zeros(L, dtype=torch.float32)
    if L == 0:
        return out
    w = max(1, min(int(window), L))
    csum = torch.cat([torch.zeros(1, dtype=torch.float32), vals.cumsum(0)])
    w_sums = csum[w:] - csum[:-w]  # [L - w + 1]
    half_w = w // 2
    out[half_w : half_w + int(w_sums.numel())] = w_sums
    for i in range(half_w):
        hi = min(L, i + (w - half_w))
        out[i] = csum[hi] - csum[0]
    tail_start = half_w + int(w_sums.numel())
    for i in range(tail_start, L):
        lo = max(0, i - half_w)
        out[i] = csum[L] - csum[lo]
    return out


def _canonical_span_symbol(
    token_ids: Optional[Sequence[int]],
    start_tok: int,
    end_tok: int,
    channel: str,
) -> str:
    """Derive a deterministic, language-agnostic whole-span symbol key (ZERO regexes)."""
    if token_ids is not None and end_tok > start_tok:
        slice_ids = token_ids[start_tok:end_tok]
        payload = struct.pack(f"<{len(slice_ids)}I", *(int(t) & 0xFFFFFFFF for t in slice_ids))
        digest = hashlib.blake2b(payload, digest_size=6).hexdigest()
        return f"{channel}:{digest}"
    return f"{channel}@{start_tok}:{end_tok}"


class MinimalSemanticSalienceExtractor:
    """Minimal, domain-general, model-intrinsic Stage-1 Hippocampus candidate extractor.

    Zero regular expressions. Zero AST parsers. Zero hardcoded domain/language keywords.
    Can be used standalone (`minimal_intrinsic_only`) or composed alongside optional
    structural accelerators (`SiteTableExtractor` / `DocumentSalienceExtractor`).
    """

    def __init__(self, config: Optional[SemanticSalienceConfig] = None) -> None:
        self.config = config or SemanticSalienceConfig()

    def build_signals_from_per_token(
        self,
        surprisal_bits: torch.Tensor,
        entropy_bits: torch.Tensor,
        top2_mass: torch.Tensor,
        topk_mass: torch.Tensor,
        bimodal_fork: torch.Tensor,
        oligomodal_fork: torch.Tensor,
        raw_fork_score: torch.Tensor,
        raw_violation_ratio: torch.Tensor,
        vocab_size: int,
        tau_noise_bpb: float = 5.5,
        flank_inner: int = 16,
        flank_outer: int = 64,
        bytes_per_tok: float = 1.0,
        is_noise: Optional[torch.Tensor] = None,
        ambient_bpb: Optional[torch.Tensor] = None,
        extra_salience_flops: float = 0.0,
    ) -> TokenSalienceSignals:
        """Assemble noise-gated, cold-start-safe `TokenSalienceSignals` in strictly O(L)."""
        cfg = self.config
        surp = surprisal_bits.detach().cpu().float()
        ent = entropy_bits.detach().cpu().float()
        m2 = top2_mass.detach().cpu().float()
        mk = topk_mass.detach().cpu().float()
        f_bi = bimodal_fork.detach().cpu().float()
        f_ol = oligomodal_fork.detach().cpu().float()
        r_fork = raw_fork_score.detach().cpu().float()
        r_viol = raw_violation_ratio.detach().cpu().float()
        L = int(surp.numel())

        bpt = max(1.0, float(bytes_per_tok))
        model_bpb = surp / bpt

        # Calibration guard: random/untrained models have mean surprisal near log2(vocab_size)
        max_ent = math.log2(max(int(vocab_size), 2))
        mean_surp_bpb = float(model_bpb.mean().item()) if L > 0 else 0.0
        is_calibrated = (max_ent > 0.0) and (
            mean_surp_bpb < float(cfg.calibration_entropy_ratio) * max_ent
        )

        if ambient_bpb is None:
            amb = compute_flanking_ambient(
                model_bpb, flank_inner=flank_inner, flank_outer=flank_outer
            )
        else:
            amb = ambient_bpb.detach().cpu().float()

        if is_noise is None:
            noise_mask = amb > float(tau_noise_bpb)
            # Snap sustained noise mask cleanly to exact block boundaries via O(L) forward+backward
            # propagation across contiguous tokens with model_bpb >= tau_noise_bpb.
            # Leaves isolated high-entropy needles (no adjacent is_noise) 100% untouched while
            # eliminating 48-token noise-block fringe leakage!
            if bool(noise_mask.any().item()) and L > 1:
                hi_rate = (model_bpb >= float(tau_noise_bpb)).tolist()
                nm = noise_mask.tolist()
                for i in range(1, L):
                    if nm[i - 1] and hi_rate[i]:
                        nm[i] = True
                for i in range(L - 2, -1, -1):
                    if nm[i + 1] and hi_rate[i]:
                        nm[i] = True
                noise_mask = torch.tensor(nm, dtype=torch.bool)
        else:
            noise_mask = is_noise.detach().cpu().bool()

        # Cold-start-safe excess surprisal baseline:
        # Keeps flanking ambient for noise shedding, and caps excess-surprisal baseline by
        # `max(cold_start_floor_bits, cold_start_median_scale * global_median + 0.5)` (in bits/tok)
        # so high-surprisal document-start IDs/dates (`5-13` bits/tok) survive cold-start headers
        # without inflating routine low-surprisal cold-start boilerplate prose!
        non_noise = ~noise_mask
        if cfg.use_cold_start_safe_ambient and int(non_noise.sum().item()) > 0:
            global_non_noise_med = float(surp[non_noise].median().item())
            baseline_cap = max(
                float(cfg.cold_start_floor_bits),
                float(cfg.cold_start_median_scale) * global_non_noise_med + 0.5,
            )
            surp_baseline = torch.minimum(amb * bpt, torch.full_like(surp, baseline_cap))
        else:
            surp_baseline = amb * bpt

        raw_excess = (surp - surp_baseline).clamp(min=0.0)
        excess_spike = torch.where(noise_mask, torch.zeros_like(raw_excess), raw_excess)

        # Strictly zero fork & violation scores on Regime-3 sustained noise or uncalibrated models
        if is_calibrated:
            fork_score = torch.where(noise_mask, torch.zeros_like(r_fork), r_fork)
            viol_ratio = torch.where(noise_mask, torch.zeros_like(r_viol), r_viol)
        else:
            fork_score = torch.zeros_like(r_fork)
            viol_ratio = torch.zeros_like(r_viol)

        macro_excess = _sliding_window_sum(excess_spike, cfg.macro_window)
        micro_excess = _sliding_window_sum(excess_spike, cfg.micro_window)

        return TokenSalienceSignals(
            surprisal_bits=surp,
            entropy_bits=ent,
            top2_mass=m2,
            topk_mass=mk,
            bimodal_fork=f_bi,
            oligomodal_fork=f_ol,
            fork_score=fork_score,
            violation_ratio=viol_ratio,
            excess_spike_bits=excess_spike,
            macro_excess_bits=macro_excess,
            micro_excess_bits=micro_excess,
            is_noise=noise_mask,
            ambient_bpb=amb,
            is_calibrated=is_calibrated,
            extra_salience_flops=float(extra_salience_flops),
        )

    @torch.no_grad()
    def score_from_probs(
        self,
        probs: torch.Tensor,
        target_ids: torch.Tensor,
        tau_noise_bpb: float = 5.5,
        flank_inner: int = 16,
        flank_outer: int = 64,
        bytes_per_tok: float = 1.0,
        is_noise: Optional[torch.Tensor] = None,
        ambient_bpb: Optional[torch.Tensor] = None,
    ) -> TokenSalienceSignals:
        """Compute `TokenSalienceSignals` directly from calibrated probability distributions `[L, V]`."""
        if probs.ndim == 3 and probs.shape[0] == 1:
            probs = probs[0]
        if target_ids.ndim == 2 and target_ids.shape[0] == 1:
            target_ids = target_ids[0]
        L, vocab = int(probs.shape[0]), int(probs.shape[1])
        stats = compute_distribution_salience(probs, target_ids, config=self.config)
        extra_flops = estimate_salience_extra_flops(L, vocab, topk=self.config.topk)
        return self.build_signals_from_per_token(
            surprisal_bits=stats["surprisal_bits"],
            entropy_bits=stats["entropy_bits"],
            top2_mass=stats["top2_mass"],
            topk_mass=stats["topk_mass"],
            bimodal_fork=stats["bimodal_fork"],
            oligomodal_fork=stats["oligomodal_fork"],
            raw_fork_score=stats["raw_fork_score"],
            raw_violation_ratio=stats["raw_violation_ratio"],
            vocab_size=vocab,
            tau_noise_bpb=tau_noise_bpb,
            flank_inner=flank_inner,
            flank_outer=flank_outer,
            bytes_per_tok=bytes_per_tok,
            is_noise=is_noise,
            ambient_bpb=ambient_bpb,
            extra_salience_flops=extra_flops,
        )

    @torch.no_grad()
    def score_from_logits(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        tau_noise_bpb: float = 5.5,
        flank_inner: int = 16,
        flank_outer: int = 64,
        bytes_per_tok: float = 1.0,
        is_noise: Optional[torch.Tensor] = None,
        ambient_bpb: Optional[torch.Tensor] = None,
    ) -> TokenSalienceSignals:
        """Compute `TokenSalienceSignals` from causal logits `[1, L, V]` or `[L, V]` and `token_ids`."""
        if logits.ndim == 3 and logits.shape[0] == 1:
            logits = logits[0]
        if token_ids.ndim == 2 and token_ids.shape[0] == 1:
            token_ids = token_ids[0]
        L, vocab = int(logits.shape[0]), int(logits.shape[1])
        if L <= 1:
            z = torch.zeros(L, dtype=torch.float32)
            return self.build_signals_from_per_token(
                surprisal_bits=z,
                entropy_bits=z,
                top2_mass=z,
                topk_mass=z,
                bimodal_fork=z,
                oligomodal_fork=z,
                raw_fork_score=z,
                raw_violation_ratio=z,
                vocab_size=vocab,
                tau_noise_bpb=tau_noise_bpb,
                bytes_per_tok=bytes_per_tok,
                is_noise=is_noise,
                ambient_bpb=ambient_bpb,
            )

        log_probs = F.log_softmax(logits[:-1, :].float(), dim=-1)
        probs = log_probs.exp()
        stats = compute_distribution_salience(
            probs=probs,
            target_ids=token_ids[1:],
            config=self.config,
            log_probs=log_probs,
        )

        def _pad0(t: torch.Tensor) -> torch.Tensor:
            return torch.cat([t[:1], t], dim=0)

        extra_flops = estimate_salience_extra_flops(L - 1, vocab, topk=self.config.topk)
        return self.build_signals_from_per_token(
            surprisal_bits=_pad0(stats["surprisal_bits"]),
            entropy_bits=_pad0(stats["entropy_bits"]),
            top2_mass=_pad0(stats["top2_mass"]),
            topk_mass=_pad0(stats["topk_mass"]),
            bimodal_fork=_pad0(stats["bimodal_fork"]),
            oligomodal_fork=_pad0(stats["oligomodal_fork"]),
            raw_fork_score=_pad0(stats["raw_fork_score"]),
            raw_violation_ratio=_pad0(stats["raw_violation_ratio"]),
            vocab_size=vocab,
            tau_noise_bpb=tau_noise_bpb,
            flank_inner=flank_inner,
            flank_outer=flank_outer,
            bytes_per_tok=bytes_per_tok,
            is_noise=is_noise,
            ambient_bpb=ambient_bpb,
            extra_salience_flops=extra_flops,
        )

    @torch.no_grad()
    def extract_from_model(
        self,
        model: nn.Module,
        token_ids: torch.Tensor,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        tau_noise_bpb: float = 5.5,
        flank_inner: int = 16,
        flank_outer: int = 64,
        bytes_per_tok: float = 1.0,
        is_noise: Optional[torch.Tensor] = None,
        ambient_bpb: Optional[torch.Tensor] = None,
    ) -> Tuple[TokenSalienceSignals, List[CandidateSpan], float]:
        """Run single strictly O(L) chunked Stage-1 pass and extract intrinsic `CandidateSpan`s.

        Note: Using `chunk_overlap >= min(128, chunk_size // 3)` prevents chunk-boundary induction
        amnesia on multi-paragraph/multi-function contexts while remaining strictly O(L).

        Returns:
            `(signals, candidates, model_forward_flops)`.
        """
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        if token_ids.ndim != 2 or token_ids.shape[0] != 1:
            raise ValueError(f"Expected token_ids [1, L] or [L], got {tuple(token_ids.shape)}")

        L = int(token_ids.shape[1])
        device = token_ids.device
        vocab_size = infer_vocab_size(model)

        surp = torch.zeros(L, dtype=torch.float32)
        ent = torch.zeros(L, dtype=torch.float32)
        m2 = torch.zeros(L, dtype=torch.float32)
        mk = torch.zeros(L, dtype=torch.float32)
        f_bi = torch.zeros(L, dtype=torch.float32)
        f_ol = torch.zeros(L, dtype=torch.float32)
        r_fork = torch.zeros(L, dtype=torch.float32)
        r_viol = torch.zeros(L, dtype=torch.float32)

        c_size = max(16, int(chunk_size))
        # Ensure sufficient left-context overlap to eliminate chunk-boundary surprisal artifacts
        min_safe_ovl = min(128, c_size // 3)
        ovl = min(max(int(chunk_overlap), min_safe_ovl), c_size // 2)
        stride = max(1, c_size - ovl)

        model_flops = 0.0
        extra_flops = 0.0
        pos = 0

        while pos < L:
            c_start = max(0, pos - ovl) if pos > 0 else 0
            c_end = min(L, pos + stride) if pos > 0 else min(L, c_size)
            chunk = token_ids[:, c_start:c_end]
            c_len = int(chunk.shape[1])

            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, _ = model_forward(
                        model, chunk, past_kv=None, pos_offset=0, use_cache=False, return_hidden=False
                    )
            else:
                logits, _, _ = model_forward(
                    model, chunk, past_kv=None, pos_offset=0, use_cache=False, return_hidden=False
                )

            model_flops += estimate_chunk_forward_flops(model, c_len, lora_params=0)

            if c_len > 1:
                lp = F.log_softmax(logits[0, :-1, :].float(), dim=-1)
                pr = lp.exp()
                stats = compute_distribution_salience(
                    probs=pr,
                    target_ids=chunk[0, 1:],
                    config=self.config,
                    log_probs=lp,
                )
                extra_flops += estimate_salience_extra_flops(
                    c_len - 1, int(logits.shape[-1]), topk=self.config.topk
                )

                write_start = max(pos, c_start + 1)
                ls = write_start - (c_start + 1)
                le = c_end - (c_start + 1)

                surp[write_start:c_end] = stats["surprisal_bits"][ls:le].cpu()
                ent[write_start:c_end] = stats["entropy_bits"][ls:le].cpu()
                m2[write_start:c_end] = stats["top2_mass"][ls:le].cpu()
                mk[write_start:c_end] = stats["topk_mass"][ls:le].cpu()
                f_bi[write_start:c_end] = stats["bimodal_fork"][ls:le].cpu()
                f_ol[write_start:c_end] = stats["oligomodal_fork"][ls:le].cpu()
                r_fork[write_start:c_end] = stats["raw_fork_score"][ls:le].cpu()
                r_viol[write_start:c_end] = stats["raw_violation_ratio"][ls:le].cpu()
                del lp, pr, stats
            del logits

            if c_end >= L:
                break
            pos = c_end

        if L > 1:
            for arr in (surp, ent, m2, mk, f_bi, f_ol, r_fork, r_viol):
                arr[0] = arr[1]

        signals = self.build_signals_from_per_token(
            surprisal_bits=surp,
            entropy_bits=ent,
            top2_mass=m2,
            topk_mass=mk,
            bimodal_fork=f_bi,
            oligomodal_fork=f_ol,
            raw_fork_score=r_fork,
            raw_violation_ratio=r_viol,
            vocab_size=vocab_size,
            tau_noise_bpb=tau_noise_bpb,
            flank_inner=flank_inner,
            flank_outer=flank_outer,
            bytes_per_tok=bytes_per_tok,
            is_noise=is_noise,
            ambient_bpb=ambient_bpb,
            extra_salience_flops=extra_flops,
        )
        tok_list = token_ids[0].detach().cpu().tolist()
        candidates = self.extract_candidates(signals, token_ids=tok_list)
        return signals, candidates, model_flops

    def _adaptive_expand_span(
        self,
        center: int,
        core_half: int,
        active_mask: List[bool],
        is_noise_list: List[bool],
        L: int,
    ) -> Tuple[int, int]:
        """Adaptively expand a peak span across contiguous active tokens without clipping."""
        cfg = self.config
        t0 = max(0, center - core_half)
        t1 = min(L, center + core_half + 1)

        max_w = int(cfg.max_span_tokens)
        bridge = int(cfg.expand_gap_bridge)

        # Expand left while salient tokens continue (bridging short low-salience gaps like hyphens)
        gap = 0
        cursor = t0 - 1
        best_left = t0
        while cursor >= 0 and (t1 - cursor) <= max_w:
            if is_noise_list[cursor]:
                break
            if active_mask[cursor]:
                best_left = cursor
                gap = 0
            else:
                gap += 1
                if gap > bridge:
                    break
            cursor -= 1
        t0 = best_left

        # Expand right similarly
        gap = 0
        cursor = t1
        best_right = t1
        while cursor < L and (cursor - t0) < max_w:
            if is_noise_list[cursor]:
                break
            if active_mask[cursor]:
                best_right = cursor + 1
                gap = 0
            else:
                gap += 1
                if gap > bridge:
                    break
            cursor += 1
        t1 = best_right

        # Add compact context padding (enclosing subject / variable name / clause context)
        pad = int(cfg.context_pad_tokens)
        pad_left = min(pad, max(0, (max_w - (t1 - t0)) // 2))
        pad_right = min(pad, max(0, max_w - (t1 - t0) - pad_left))
        t0 = max(0, t0 - pad_left)
        t1 = min(L, t1 + pad_right)

        # Trim any Regime-3 noise edges strictly
        while t0 < t1 and is_noise_list[t0]:
            t0 += 1
        while t1 > t0 and is_noise_list[t1 - 1]:
            t1 -= 1
        return t0, t1

    def extract_candidates(
        self,
        signals: TokenSalienceSignals,
        token_ids: Optional[Sequence[int]] = None,
    ) -> List[CandidateSpan]:
        """Extract domain-general `CandidateSpan`s from 2-Axis (+ Violated-Expectation) signals.

        Scoring is strictly unclamped and monotonic in information leverage so true high-entropy
        bindings, genuine 1-token logic flips, and sharp closed-set decision blocks always outrank
        low-leverage background spans.
        """
        cfg = self.config
        L = int(signals.surprisal_bits.numel())
        if L <= 0:
            return []

        is_noise = signals.is_noise
        non_noise = ~is_noise
        if int(non_noise.sum().item()) == 0:
            return []

        spike = signals.excess_spike_bits
        macro = signals.macro_excess_bits
        micro = signals.micro_excess_bits
        fork = signals.fork_score
        viol = signals.violation_ratio

        # Adaptive anti-fluff fork threshold: must exceed BOTH absolute floor AND document p75 + margin
        nn_fork = fork[non_noise]
        fork_p75 = float(torch.quantile(nn_fork, 0.75).item()) if nn_fork.numel() >= 4 else 0.0
        eff_fork_thr = max(float(cfg.fork_threshold), fork_p75 + float(cfg.fork_excess_margin))

        # Active mask for adaptive contiguous span expansion
        active_t = non_noise & (
            (spike >= float(cfg.expand_spike_bits))
            | (fork >= max(float(cfg.expand_fork_floor), eff_fork_thr * 0.90))
            | (viol >= float(cfg.expand_violation_floor))
        )
        active_mask = active_t.tolist()
        noise_list = is_noise.tolist()

        raw_spans: List[CandidateSpan] = []

        # --- Channel 1a: Macro Window-Integral Excess Surprisal ---
        macro_scores = macro.clone().masked_fill(is_noise, 0.0)
        covered_macro = is_noise.clone()
        for _ in range(int(cfg.max_macro_peaks)):
            best_v, best_p = macro_scores.masked_fill(covered_macro, 0.0).max(dim=0)
            val = float(best_v.item())
            if val < float(cfg.macro_min_bits):
                break
            bp = int(best_p.item())
            t0, t1 = self._adaptive_expand_span(
                bp, core_half=min(8, max(3, cfg.macro_window // 3)), active_mask=active_mask, is_noise_list=noise_list, L=L
            )
            covered_macro[t0:t1] = True
            if t1 - t0 < int(cfg.min_span_tokens):
                covered_macro[bp] = True
                continue
            span_exc = float(spike[t0:t1].sum().item())
            # Mild cold-start attenuation for very early document-start prose blocks (pos < 24)
            # while keeping sharp high-density document-header IDs high!
            density = span_exc / float(max(t1 - t0, 1))
            cold_factor = 0.72 if (t0 < 16 and density < 3.0) else 1.0
            score = (70.0 + 1.0 * max(val, span_exc)) * cold_factor
            raw_spans.append(
                CandidateSpan(
                    start_tok=t0,
                    end_tok=t1,
                    score=score,
                    excess_bits=max(val, span_exc),
                    symbol=_canonical_span_symbol(token_ids, t0, t1, "surp"),
                    kind="intrinsic_surprisal",
                    is_critical=(max(val, span_exc) >= 48.0),
                )
            )

        # --- Channel 2b: Violated-Expectation Flips (relu(s_t - s_min) / max(H_t, eps)) ---
        if cfg.enable_violation_axis and signals.is_calibrated:
            viol_scores = viol.clone().masked_fill(is_noise, 0.0)
            covered_viol = is_noise.clone()
            for _ in range(int(cfg.max_violation_peaks)):
                best_v, best_p = viol_scores.masked_fill(covered_viol, 0.0).max(dim=0)
                val = float(best_v.item())
                if val < float(cfg.violation_ratio_threshold):
                    break
                bp = int(best_p.item())
                t0, t1 = self._adaptive_expand_span(
                    bp, core_half=2, active_mask=active_mask, is_noise_list=noise_list, L=L
                )
                covered_viol[t0:t1] = True
                if t1 - t0 < int(cfg.min_span_tokens):
                    covered_viol[bp] = True
                    continue
                span_exc = float(spike[t0:t1].sum().item())
                # Logarithmic scaling on ratio avoids drowning out UUIDs while elevating true flips!
                score = 90.0 + 18.0 * math.log2(1.0 + val) + 0.85 * span_exc
                raw_spans.append(
                    CandidateSpan(
                        start_tok=t0,
                        end_tok=t1,
                        score=score,
                        excess_bits=max(span_exc, float(signals.surprisal_bits[bp].item()) * 2.0),
                        symbol=_canonical_span_symbol(token_ids, t0, t1, "viol"),
                        kind="intrinsic_violation",
                        is_critical=(val >= 12.0),
                    )
                )

        # --- Channel 1b: Micro Window-Integral Excess Surprisal (compact IDs/amounts) ---
        micro_scores = micro.clone().masked_fill(is_noise, 0.0)
        covered_micro = is_noise.clone()
        for _ in range(int(cfg.max_micro_peaks)):
            best_v, best_p = micro_scores.masked_fill(covered_micro, 0.0).max(dim=0)
            val = float(best_v.item())
            if val < float(cfg.micro_min_bits):
                break
            bp = int(best_p.item())
            t0, t1 = self._adaptive_expand_span(
                bp, core_half=max(2, cfg.micro_window // 2), active_mask=active_mask, is_noise_list=noise_list, L=L
            )
            covered_micro[t0:t1] = True
            if t1 - t0 < int(cfg.min_span_tokens):
                covered_micro[bp] = True
                continue
            span_exc = float(spike[t0:t1].sum().item())
            score = 72.0 + 1.8 * val + 0.65 * span_exc
            raw_spans.append(
                CandidateSpan(
                    start_tok=t0,
                    end_tok=t1,
                    score=score,
                    excess_bits=max(val, span_exc),
                    symbol=_canonical_span_symbol(token_ids, t0, t1, "micro"),
                    kind="intrinsic_surprisal",
                    is_critical=(val >= 22.0),
                )
            )

        # --- Channel 2a: Bimodal / Oligomodal Closed-Set Decision Forks ---
        if cfg.enable_fork_axis and signals.is_calibrated:
            fork_excess = (fork - eff_fork_thr).clamp(min=0.0)
            fork_win = _sliding_window_sum(fork_excess, window=8)
            fork_rank = torch.where(
                fork >= eff_fork_thr,
                fork + 0.50 * fork_win + 0.04 * micro.clamp(max=24.0),
                torch.zeros_like(fork),
            ).masked_fill(is_noise, 0.0)

            covered_fork = is_noise.clone()
            for _ in range(int(cfg.max_fork_peaks)):
                best_v, best_p = fork_rank.masked_fill(covered_fork, 0.0).max(dim=0)
                val = float(best_v.item())
                if val <= 0.0:
                    break
                bp = int(best_p.item())
                f_peak = float(fork[bp].item())
                if f_peak < eff_fork_thr:
                    covered_fork[bp] = True
                    continue
                t0, t1 = self._adaptive_expand_span(
                    bp, core_half=2, active_mask=active_mask, is_noise_list=noise_list, L=L
                )
                covered_fork[t0:t1] = True
                if t1 - t0 < int(cfg.min_span_tokens):
                    covered_fork[bp] = True
                    continue
                span_exc = float(spike[t0:t1].sum().item())
                n_forks_in_span = int((fork[t0:t1] >= eff_fork_thr).sum().item())
                # Multi-fork semantic blocks (e.g., `if score >= 80: return False`) rank cleanly
                score = 82.0 + 42.0 * f_peak + 10.0 * min(n_forks_in_span, 5) + 0.85 * span_exc
                raw_spans.append(
                    CandidateSpan(
                        start_tok=t0,
                        end_tok=t1,
                        score=score,
                        excess_bits=max(span_exc, 12.0 * f_peak),
                        symbol=_canonical_span_symbol(token_ids, t0, t1, "fork"),
                        kind="intrinsic_fork",
                        is_critical=(f_peak >= 0.55 and (n_forks_in_span >= 2 or span_exc >= 3.0)),
                    )
                )

        # Merge tightly adjacent spans & deduplicate high-overlap spans (highest-scoring wins!)
        merged = self._merge_and_dedup_spans(raw_spans, token_ids=token_ids)
        merged.sort(key=lambda c: (-c.score, c.start_tok))
        if len(merged) > int(cfg.max_candidates):
            merged = merged[: int(cfg.max_candidates)]
        return merged

    def _merge_and_dedup_spans(
        self,
        spans: List[CandidateSpan],
        token_ids: Optional[Sequence[int]] = None,
    ) -> List[CandidateSpan]:
        if not spans:
            return []
        cfg = self.config
        gap_lim = int(cfg.merge_adjacent_gap)
        max_merge_w = int(cfg.max_merge_tokens)
        dedup_ovl = float(cfg.dedup_overlap_ratio)

        # Pass 1: Sort descending by score; merge/absorb overlapping spans into highest-scoring anchor
        by_score = sorted(spans, key=lambda s: (-s.score, s.start_tok))
        kept: List[CandidateSpan] = []

        for cur in by_score:
            merged_into_existing = False
            for idx, ex in enumerate(kept):
                inter = min(cur.end_tok, ex.end_tok) - max(cur.start_tok, ex.start_tok)
                min_len = max(1, min(cur.end_tok - cur.start_tok, ex.end_tok - ex.start_tok))
                is_heavy_overlap = inter > 0 and (inter / float(min_len)) >= dedup_ovl
                is_adjacent = cur.start_tok <= ex.end_tok + gap_lim and ex.start_tok <= cur.end_tok + gap_lim

                if is_heavy_overlap or is_adjacent:
                    new_start = min(ex.start_tok, cur.start_tok)
                    new_end = max(ex.end_tok, cur.end_tok)
                    multi_axis_bonus = 14.0 if cur.kind != ex.kind else 0.0
                    if (new_end - new_start) <= max_merge_w:
                        kept[idx] = CandidateSpan(
                            start_tok=new_start,
                            end_tok=new_end,
                            score=ex.score + multi_axis_bonus,
                            excess_bits=max(ex.excess_bits, cur.excess_bits),
                            symbol=_canonical_span_symbol(token_ids, new_start, new_end, ex.kind),
                            kind=ex.kind,
                            is_critical=bool(ex.is_critical or cur.is_critical),
                        )
                        merged_into_existing = True
                        break
                    elif is_heavy_overlap:
                        # Heavy overlap that cannot expand further: keep the higher-scoring span,
                        # apply multi-axis bonus without duplicating the same region!
                        kept[idx] = CandidateSpan(
                            start_tok=ex.start_tok,
                            end_tok=ex.end_tok,
                            score=ex.score + multi_axis_bonus,
                            excess_bits=max(ex.excess_bits, cur.excess_bits),
                            symbol=ex.symbol,
                            kind=ex.kind,
                            is_critical=bool(ex.is_critical or cur.is_critical),
                        )
                        merged_into_existing = True
                        break
            if not merged_into_existing:
                kept.append(cur)

        return kept


def merge_intrinsic_and_plugin_candidates(
    intrinsic_spans: Sequence[CandidateSpan],
    plugin_spans: Sequence[CandidateSpan],
    max_total: int = 128,
) -> List[CandidateSpan]:
    """Compose model-intrinsic spans with optional structural plugin spans cleanly.

    Preserves exact plugin symbols (for Stage-4 whole-symbol Bloom queries) while adding any
    uncovered model-intrinsic spans (e.g., novel languages, SQL/clinical/non-English clauses,
    or low-surprisal decision forks missed by hand-crafted plugins) and giving a reinforcement
    boost when both agree on the same token span.
    """
    combined: List[CandidateSpan] = list(plugin_spans)
    for intr in intrinsic_spans:
        overlapped_idx: Optional[int] = None
        for idx, existing in enumerate(combined):
            inter = min(intr.end_tok, existing.end_tok) - max(intr.start_tok, existing.start_tok)
            if inter > 0:
                span_min = max(1, min(intr.end_tok - intr.start_tok, existing.end_tok - existing.start_tok))
                if inter / float(span_min) >= 0.45:
                    overlapped_idx = idx
                    break
        if overlapped_idx is not None:
            ex = combined[overlapped_idx]
            combined[overlapped_idx] = CandidateSpan(
                start_tok=min(ex.start_tok, intr.start_tok),
                end_tok=max(ex.end_tok, intr.end_tok),
                score=max(ex.score, intr.score) + 12.0,
                excess_bits=max(ex.excess_bits, intr.excess_bits),
                symbol=ex.symbol,
                kind=ex.kind,
                is_critical=bool(ex.is_critical or intr.is_critical),
            )
        else:
            combined.append(intr)

    combined.sort(key=lambda c: (-c.score, c.start_tok))
    return combined[: max(1, int(max_total))]
