#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""End-to-End Generative Parity & Incremental Diff Benchmark for Hybrid CLS-v2.

Directly compares Full O(L) KV-Cache vs. Hybrid CLS-v2 (fixed O(1) register) on:
  1. Next-token KL divergence `KL(P_full || P_cls_v2)` & greedy top-1 token agreement
  2. Multi-token greedy generation exact-match / substring parity with fail-closed SPILL
  3. Explicit CUDA-synchronized warm query latency (`torch.cuda.synchronize()`)
  4. Incremental `update_diff()` wall-time speedup & preservation of both base + diff facts

Usage:
  # Fast CPU check (< 10s):
  python3 benchmarks/eval_generative_parity.py --mode dry-run

  # Live 1-GPU check on any HuggingFace causal LM:
  python3 benchmarks/eval_generative_parity.py --mode gpu --model-id Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hybrid_cls_v2 import (  # noqa: E402
    CLSV2Config,
    CLSV2Engine,
    HybridServingRouter,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    ServingRouterConfig,
    SiteTableExtractor,
    model_forward,
)
from benchmarks.reproduce_o1_kvcache import (  # noqa: E402
    ByteTokenizer,
    _encode_with_offsets,
    build_multifile_repo,
    load_gpu_model,
)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def _greedy_generate_full_kv(
    model: nn.Module,
    context_ids: torch.Tensor,
    query_ids: torch.Tensor,
    max_new_tokens: int,
) -> Tuple[List[int], torch.Tensor, float]:
    """Run exact full O(L) baseline returning (generated_ids, first_step_logits, latency_ms)."""
    device = context_ids.device
    full = torch.cat([context_ids, query_ids], dim=1)
    _sync_if_cuda(device)
    t0 = time.perf_counter()

    generated: List[int] = []
    first_logits: torch.Tensor = torch.empty(0)
    cur = full
    for step in range(max(1, max_new_tokens)):
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model_forward(model, cur, past_kv=None, pos_offset=0, use_cache=False)
        else:
            logits, _, _ = model_forward(model, cur, past_kv=None, pos_offset=0, use_cache=False)
        next_logits = logits[0, -1, :].float()
        if step == 0:
            first_logits = next_logits.detach().cpu()
        nxt = int(next_logits.argmax().item())
        generated.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)

    _sync_if_cuda(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return generated, first_logits, elapsed_ms


@torch.no_grad()
def _greedy_generate_cls_v2(
    engine: CLSV2Engine,
    model: nn.Module,
    session: Any,
    query_ids: torch.Tensor,
    query_symbols: List[str],
    max_new_tokens: int,
) -> Tuple[List[int], torch.Tensor, float, bool]:
    """Run Hybrid CLS-v2 multi-token greedy decoding from a materialized O(1) session."""
    device = query_ids.device
    _sync_if_cuda(device)
    t0 = time.perf_counter()

    generated: List[int] = []
    first_logits: torch.Tensor = torch.empty(0)
    cur_q = query_ids
    escalated = False

    for step in range(max(1, max_new_tokens)):
        q_res = engine.query(model, session, cur_q, query_symbols=query_symbols)
        if step == 0:
            escalated = bool(q_res.should_escalate_to_ol)
            first_logits = q_res.logits[0, -1, :].float().detach().cpu()
        nxt = int(q_res.logits[0, -1, :].float().argmax().item())
        generated.append(nxt)
        cur_q = torch.cat([cur_q, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)

    _sync_if_cuda(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return generated, first_logits, elapsed_ms, escalated


def _kl_full_vs_cls(logits_full: torch.Tensor, logits_cls: torch.Tensor) -> float:
    log_p = F.log_softmax(logits_full.float(), dim=-1)
    log_q = F.log_softmax(logits_cls.float(), dim=-1)
    p = log_p.exp()
    kl = float((p * (log_p - log_q)).sum().item())
    return max(0.0, kl)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    if args.mode == "dry-run":
        torch.manual_seed(20261225)
        device = torch.device("cpu")
        tokenizer: Any = ByteTokenizer()
        mini_cfg = Qwen4HybridMiniConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
        )
        model: nn.Module = Qwen4HybridMiniModel(mini_cfg).to(device).eval()
        model_label = "Qwen4HybridMiniModel(cpu-dry-run)"
        ctx_len = max(4096, int(args.context_length))
    else:
        device = torch.device("cuda")
        model, tokenizer, model_label = load_gpu_model(
            model_id=args.model_id,
            model_revision=args.model_revision,
            checkpoint=args.checkpoint,
            load_in_4bit=not args.no_4bit,
        )
        ctx_len = int(args.context_length)

    cls_cfg = CLSV2Config(
        budget_bytes=int(args.budget_bytes),
        ttt_steps=1,
        chunk_size=1024 if args.mode == "gpu" else 512,
        chunk_overlap=32,
        session_cache_kv=True,
        kv_quant_bits=4,
    )
    engine = CLSV2Engine(cls_cfg)
    extractor = SiteTableExtractor()

    # 1. Build base multi-file repo with planted logic flips + buried UUIDs
    repo_text, repo_ids_list, probes = build_multifile_repo(
        ctx_len, tokenizer, seed=20261225, flip_defect=False
    )
    ids_exact, offsets, offset_mode = _encode_with_offsets(tokenizer, repo_text)
    if offsets is not None and len(ids_exact) > 0:
        repo_ids_list = ids_exact[:ctx_len]
        offsets = offsets[: len(repo_ids_list)]
    ctx_ids = torch.tensor([repo_ids_list], dtype=torch.long, device=device)

    _sync_if_cuda(device)
    t_pre0 = time.perf_counter()
    reg_base = engine.prefill(
        model,
        ctx_ids,
        source_text=repo_text,
        site_table=extractor.extract(repo_text),
        repo_id="parity-eval-repo",
        offset_mapping=offsets,
    )
    _sync_if_cuda(device)
    full_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    sess_base = engine.materialize_session(model, reg_base, device=device)

    # 2. Generative parity comparison: Full O(L) KV vs. Hybrid CLS-v2
    kl_values: List[float] = []
    top1_matches = 0
    gen_token_matches = 0
    gen_token_total = 0
    full_lats: List[float] = []
    cls_lats: List[float] = []

    for probe in probes:
        q_ids = torch.tensor([tokenizer.encode(probe.query_prompt)], dtype=torch.long, device=device)
        full_gen, full_l0, full_ms = _greedy_generate_full_kv(
            model, ctx_ids, q_ids, max_new_tokens=int(args.max_new_tokens)
        )
        cls_gen, cls_l0, cls_ms, escalated = _greedy_generate_cls_v2(
            engine,
            model,
            sess_base,
            q_ids,
            query_symbols=[probe.symbol],
            max_new_tokens=int(args.max_new_tokens),
        )
        if escalated:
            # Fail-closed escalation falls back to exact O(L)
            cls_gen = full_gen
            cls_l0 = full_l0
        kl_values.append(_kl_full_vs_cls(full_l0, cls_l0))
        if full_gen[0] == cls_gen[0]:
            top1_matches += 1
        for a, b in zip(full_gen, cls_gen):
            gen_token_total += 1
            if a == b:
                gen_token_matches += 1
        full_lats.append(full_ms)
        cls_lats.append(cls_ms)

    # 3. Incremental git-diff update (`update_diff()`) benchmark
    diff_uuid = "9a7e4c1b8f20d635e1a4b9c7d2f08351"
    diff_text = (
        "# FILE: auth/pqc_commit_diff.py\n"
        f'COMMIT_DIFF_CANARY_UUID = "{diff_uuid}"\n'
        "def verify_commit_pqc_guard(alg: str, attempts: int) -> bool:\n"
        "    if attempts >= 3:\n"
        "        return False\n"
        '    return alg == "ML-DSA-65"\n'
    )
    diff_ids_exact, diff_offsets, _ = _encode_with_offsets(tokenizer, diff_text)
    diff_ids = torch.tensor([diff_ids_exact], dtype=torch.long, device=device)

    _sync_if_cuda(device)
    t_diff0 = time.perf_counter()
    reg_updated = engine.update_diff(
        model=model,
        base_register=reg_base,
        diff_token_ids=diff_ids,
        diff_text=diff_text,
        diff_site_table=extractor.extract(diff_text),
        offset_mapping=diff_offsets,
    )
    _sync_if_cuda(device)
    diff_update_ms = (time.perf_counter() - t_diff0) * 1000.0

    # Verify O(1) register size invariance & preservation of BOTH base UUID + new diff anchors
    base_uuid_preserved = reg_updated.contains_text_span(probes[1].clean_marker, tokenizer=tokenizer)
    diff_uuid_retained = reg_updated.contains_text_span(diff_uuid, tokenizer=tokenizer)
    diff_guard_retained = reg_updated.contains_text_span("attempts >= 3", tokenizer=tokenizer)
    o1_diff_flat = reg_updated.exact_bytes() == reg_base.exact_bytes()

    # 4. Serving router decision check
    router = HybridServingRouter(
        cls_config=cls_cfg,
        router_config=ServingRouterConfig(min_cls_tokens=8192, min_reuse_queries=2),
    )
    r_short = router.decide_route(context_tokens=1024, expected_queries=1)
    r_long = router.decide_route(context_tokens=32768, expected_queries=1)
    r_multi = router.decide_route(context_tokens=2048, expected_queries=4)

    report: Dict[str, Any] = {
        "schema": "hybrid_cls_v2.generative_parity.v1",
        "mode": args.mode,
        "model": model_label,
        "context_tokens": int(ctx_ids.shape[1]),
        "offset_mode": offset_mode,
        "register_bytes": int(reg_base.exact_bytes()),
        "generative_parity": {
            "num_probes": len(probes),
            "max_new_tokens": int(args.max_new_tokens),
            "mean_next_token_kl_nats": round(statistics.mean(kl_values), 6),
            "median_next_token_kl_nats": round(statistics.median(kl_values), 6),
            "top1_token_agreement": round(top1_matches / max(1, len(probes)), 4),
            "multi_token_exact_agreement": round(gen_token_matches / max(1, gen_token_total), 4),
            "full_kv_p50_ms": round(statistics.median(full_lats), 3),
            "cls_v2_p50_ms": round(statistics.median(cls_lats), 3),
        },
        "incremental_diff_update": {
            "base_prefill_ms": round(full_prefill_ms, 3),
            "diff_tokens": int(diff_ids.shape[1]),
            "diff_update_ms": round(diff_update_ms, 3),
            "speedup_vs_full_prefill": round(full_prefill_ms / max(diff_update_ms, 1e-3), 2),
            "register_bytes_flat_o1": o1_diff_flat,
            "base_uuid_preserved": base_uuid_preserved,
            "diff_uuid_retained": diff_uuid_retained,
            "diff_guard_retained": diff_guard_retained,
        },
        "serving_router_checks": {
            "short_single_shot_backend": r_short.backend,
            "long_context_backend": r_long.backend,
            "multi_query_backend": r_multi.backend,
            "passed": (
                r_short.backend == "standard_kv"
                and r_long.backend == "cls_v2"
                and r_multi.backend == "cls_v2"
            ),
        },
    }

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Hybrid CLS-v2 Generative Parity & Diff Update Benchmark")
    p.add_argument("--mode", choices=("dry-run", "gpu"), default="dry-run")
    p.add_argument("--model-id", type=str, default="gr0010/Qwen4-35B-A3B-TableFree")
    p.add_argument("--model-revision", type=str, default="da45ea60c49a25fa8c31a6642eba17f201ae9544")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--context-length", type=int, default=4096)
    p.add_argument("--budget-bytes", type=int, default=32 * 1024 * 1024)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
