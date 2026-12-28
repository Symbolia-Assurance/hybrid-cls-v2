#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# DFlash 2 (Block Diffusion for Flash Speculative Decoding) benchmark suite for
# Qwen4-35B-A3B (`RedHatAI/Qwen4-35B-A3B-speculator.dflash2` /
# `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0) composed with HorizonKV-L4
# NVMe sparse decoding (`hkv-cuda-l4`, MIT / Apache-2.0):
#   HorizonKV portions: Copyright (c) 2026 Ash Hart (MIT License)
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.

"""Benchmark & Bit-Exact Parity Harness for DFlash 2 Speculative Decoding on HKV-CUDA-L4.

Modes:
  - ``--mode dry-run``: Pure-stdlib (zero PyTorch) verification of lossless greedy
    block verification, exact DeltaNet SSM + QueryDeltaCache rollback across
    0/7, mixed partial, and 7/7 acceptance regimes, tombstone exclusion, and
    vLLM v1 DFlash 2 configuration output.
  - ``--mode toy``: Live PyTorch CPU/GPU verification on ``ToyQwen4HybridLM`` +
    ``Qwen4HKVCudaEngine`` + real ``NVMeL4BlockStore`` + ``update_diff()``
    tombstones using structured Assure JSON Proof Tree prompts. Proves 100%
    bit-exact generated token parity, 100% bit-exact ``QueryDeltaCache`` delta
    KV parity, 100% bit-exact linear DeltaNet ``SSMCheckpoint`` parity after
    every rollback, 0 tombstoned block leaks, and speculative step/NVMe savings.
  - ``--mode gpu``: Live 48 GB NVIDIA L40S benchmark pairing
    ``gr0010/Qwen4-35B-A3B-TableFree`` with Apache-2.0
    ``RedHatAI/Qwen4-35B-A3B-speculator.dflash2`` (or
    ``RadixArk/Qwen4-35B-A3B-Dflash2``) on structured JSON Proof Tree prompts,
    reporting baseline vs DFlash 2 parity, decode tok/s speedup, acceptance
    rate, SSM rollback telemetry, NVMe read savings, and vLLM v1 flags.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hkv_cuda_l4 import (  # noqa: E402
    DFLASH2_ALT_MODEL_ID,
    DFLASH2_DEFAULT_BLOCK_SIZE,
    DFLASH2_DEFAULT_MODEL_ID,
    DFLASH2_QWEN4_TARGET_LAYERS,
    DFlash2Config,
    DFlash2SpeculativeDecoder,
    ExactPrefixMockDrafter,
    HKVCudaL4Config,
    NVMeL4BlockStore,
    SimulatedHybridState,
    build_vllm_dflash2_speculative_config,
    load_dflash2_drafter,
)

PINNED_TARGET_MODEL_ID = "gr0010/Qwen4-35B-A3B-TableFree"
PINNED_TARGET_MODEL_REV = "da45ea60c49a25fa8c31a6642eba17f201ae9544"

STRUCTURED_PROOF_TREE_PROMPT = (
    "Verify repository requirements and emit a canonical JSON Proof Tree:\n"
    '{"schema":"assure.proof_tree.v1","requirement":"pqc_fips_203_all_deps",'
    '"verdict":"HOLDS","axioms":["propext","Classical.choice","Quot.sound"],'
    '"evidence":[{"file":"Cargo.lock","crate":"ml-kem-768","status":"verified"}],'
    '"premises":[],"false_holds":0}\n'
    "Emit structured JSON Proof Tree verdict:\n"
)

SAMPLE_REPO_FILES_DAY0: Tuple[Tuple[str, str], ...] = (
    (
        "src/auth/crypto_policy.py",
        "CRYPTO_ALGO = 'rsa-2048'\nMIN_SCORE = 80\nFIPS_PQC_ENABLED = False\n",
    ),
    (
        "Cargo.lock",
        '[[package]]\nname = "legacy-rsa"\nversion = "0.9.1"\n',
    ),
    (
        "src/api/routes.py",
        "def verify_endpoint(req):\n    return {'status': 'ok', 'policy': 'strict'}\n",
    ),
    (
        "requirements.md",
        "- All transport and signing dependencies must satisfy FIPS 203/204/205 PQC.\n"
        "- Minimum verification score threshold must be >= 95.\n",
    ),
)

SAMPLE_REPO_DIFF_FILES: Dict[str, str] = {
    "src/auth/crypto_policy.py": (
        "CRYPTO_ALGO = 'ml-kem-768'\nMIN_SCORE = 95\nFIPS_PQC_ENABLED = True\n"
    ),
    "Cargo.lock": '[[package]]\nname = "ml-kem-768"\nversion = "1.0.0"\n',
}


# ---------------------------------------------------------------------------
# Mode 1: Pure-Stdlib Dry-Run Benchmark (Zero PyTorch)
# ---------------------------------------------------------------------------


def run_dry_run_benchmark(
    *,
    block_size: int = DFLASH2_DEFAULT_BLOCK_SIZE,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Pure-stdlib bit-exact parity + rollback benchmark across 3 acceptance regimes."""
    cfg = DFlash2Config(
        block_size=block_size,
        num_speculative_tokens=block_size - 1,
        target_layer_ids=DFLASH2_QWEN4_TARGET_LAYERS,
    )
    prompt_bytes = list(STRUCTURED_PROOF_TREE_PROMPT.encode("utf-8"))
    anchor0 = prompt_bytes[-1]
    tombstones = frozenset({2, 5, 9})
    all_blocks = tuple(range(16))

    # Sequential 1-token baseline
    base_state = SimulatedHybridState(
        tombstoned_blocks=tombstones,
        live_blocks=all_blocks,
    )
    for b in prompt_bytes[:-1]:
        base_state._advance_one_token(b)
    t_b0 = time.perf_counter()
    baseline_ids: List[int] = [anchor0]
    for _ in range(max(0, max_new_tokens - 1)):
        nxt = base_state.step_token(baseline_ids[-1])
        baseline_ids.append(nxt)
    baseline_ms = (time.perf_counter() - t_b0) * 1000.0
    baseline_sig = base_state.state_signature()

    regimes: List[Tuple[str, Any]] = [
        ("zero_accept_0_of_k", 0),
        ("mixed_partial_rollback", (0, 3, 5, block_size - 1, 1, 4, 2, 6)),
        ("full_accept_k_of_k", block_size - 1),
    ]

    regime_reports: Dict[str, Any] = {}
    all_passed = True

    for label, match_sched in regimes:
        sim = SimulatedHybridState(
            tombstoned_blocks=tombstones,
            live_blocks=all_blocks,
        )
        for b in prompt_bytes[:-1]:
            sim._advance_one_token(b)

        drafter = ExactPrefixMockDrafter(
            oracle_sequence=baseline_ids,
            match_prefix_len=match_sched,
            vocab_size=256,
        )
        decoder = DFlash2SpeculativeDecoder(config=cfg, drafter=drafter)
        res = decoder.decode_dry_run(
            initial_anchor_token=anchor0,
            max_new_tokens=max_new_tokens,
            step_fn=sim.step_block,
            snapshot_state_fn=sim.snapshot,
            restore_state_fn=sim.restore_and_replay,
            single_token_step_fn=sim.step_token,
        )

        token_exact = res.generated_ids == baseline_ids
        state_exact = sim.state_signature() == baseline_sig
        tombstone_leaks = sum(1 for b in sim.last_selected_blocks if b in tombstones)
        passed = token_exact and state_exact and tombstone_leaks == 0
        all_passed = all_passed and passed

        regime_reports[label] = {
            "passed": passed,
            "token_exact_match": token_exact,
            "hybrid_state_bit_exact": state_exact,
            "tombstone_leaks": tombstone_leaks,
            "baseline_nvme_fetches": base_state.nvme_fetches,
            "speculative_nvme_fetches": sim.nvme_fetches,
            "nvme_fetch_reduction_x": round(
                base_state.nvme_fetches / max(1, sim.nvme_fetches), 4
            ),
            "stats": res.stats.to_dict(),
        }

    return {
        "mode": "dry-run",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg.to_public_dict(),
        "vllm_dflash2_config": build_vllm_dflash2_speculative_config(cfg),
        "max_new_tokens": max_new_tokens,
        "baseline_decode_ms": round(baseline_ms, 4),
        "all_passed": all_passed,
        "regimes": regime_reports,
    }


# ---------------------------------------------------------------------------
# Mode 2: Live PyTorch ToyQwen4HybridLM + NVMeL4 + update_diff() Benchmark
# ---------------------------------------------------------------------------


def _assert_ssm_checkpoints_equal(torch_mod: Any, a: Any, b: Any) -> Tuple[bool, str]:
    if a is None or b is None:
        return False, "missing SSMCheckpoint"
    if a.linear_layer_indices != b.linear_layer_indices:
        return False, f"linear_layer_indices mismatch: {a.linear_layer_indices} vs {b.linear_layer_indices}"
    if int(a.seen_tokens) != int(b.seen_tokens):
        return False, f"seen_tokens mismatch: {a.seen_tokens} vs {b.seen_tokens}"
    if set(a.states.keys()) != set(b.states.keys()):
        return False, f"state layer keys mismatch: {sorted(a.states.keys())} vs {sorted(b.states.keys())}"
    for li in sorted(a.states.keys()):
        da = a.states[li]
        db = b.states[li]
        if set(da.keys()) != set(db.keys()):
            return False, f"layer {li} tensor keys mismatch: {sorted(da.keys())} vs {sorted(db.keys())}"
        for k in sorted(da.keys()):
            ta = da[k].detach().cpu()
            tb = db[k].detach().cpu()
            if ta.shape != tb.shape or ta.dtype != tb.dtype:
                return False, f"layer {li}.{k} shape/dtype mismatch: {ta.shape}/{ta.dtype} vs {tb.shape}/{tb.dtype}"
            if not torch_mod.equal(ta, tb):
                max_diff = float((ta.float() - tb.float()).abs().max().item())
                return False, f"layer {li}.{k} tensor diverged (max_abs_diff={max_diff:.6e})"
    return True, "bit_exact"


def run_toy_benchmark(
    *,
    block_size: int = DFLASH2_DEFAULT_BLOCK_SIZE,
    max_new_tokens: int = 24,
    decode_refresh_interval: int = 32,
) -> Dict[str, Any]:
    """Run live PyTorch `ToyQwen4HybridLM` parity, rollback, tombstone & speedup suite."""
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "--mode toy requires PyTorch (use --mode dry-run for pure-stdlib verification)."
        ) from exc

    qwen4_mod = importlib.import_module("hkv_cuda_l4.qwen4_hkv_cuda")
    Qwen4HKVCudaEngine = qwen4_mod.Qwen4HKVCudaEngine
    ToyByteTokenizer = qwen4_mod.ToyByteTokenizer
    ToyQwen4Config = qwen4_mod.ToyQwen4Config
    ToyQwen4HybridLM = qwen4_mod.ToyQwen4HybridLM
    extract_ssm_checkpoint = qwen4_mod.extract_ssm_checkpoint

    torch.manual_seed(20261227)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    toy_model_cfg = ToyQwen4Config()
    model = ToyQwen4HybridLM(toy_model_cfg).to(dev).eval()
    tokenizer = ToyByteTokenizer()

    df_cfg = DFlash2Config.for_toy(
        block_size=block_size,
        num_speculative_tokens=block_size - 1,
    )

    tmp_dir = tempfile.mkdtemp(prefix="hkv_dflash2_toy_")
    try:
        hkv_cfg = HKVCudaL4Config.for_toy(
            nvme_root=tmp_dir,
            use_direct_io=False,
            decode_refresh_interval=decode_refresh_interval,
            enable_dflash2_speculative=True,
            dflash2_block_size=block_size,
            dflash2_target_layer_ids=df_cfg.target_layer_ids,
        )
        store = NVMeL4BlockStore(hkv_cfg)
        engine = Qwen4HKVCudaEngine(hkv_cfg, store=store)
        try:
            # 1. Prefill Day-0 repo + apply update_diff() so live tombstones exist!
            day0_handle = engine.prefill_files(
                model=model,
                tokenizer=tokenizer,
                tenant_id="tenant-dflash2-toy",
                repo_id="assure-pqc-demo",
                commit_sha="day0-rsa",
                files=SAMPLE_REPO_FILES_DAY0,
            )
            diff_handle = engine.update_diff(
                model=model,
                tokenizer=tokenizer,
                parent_handle=day0_handle,
                new_commit_sha="day1-pqc-mlkem",
                modified_files=SAMPLE_REPO_DIFF_FILES,
            )

            query_tokens = tokenizer.encode(STRUCTURED_PROOF_TREE_PROMPT, add_special_tokens=False)
            query_ids = torch.tensor([query_tokens], dtype=torch.long, device=dev)

            # 2. Sequential token-by-token baseline (capture exact final delta KV & SSM checkpoint!)
            with engine.open_query_session(
                model,
                diff_handle,
                device=dev,
                decode_refresh_interval=decode_refresh_interval,
            ) as base_qc:
                base_qc.reset_io_telemetry()
                pf_logits = engine.query_prefill(model, base_qc, query_ids)
                first_tok = int(pf_logits[0, -1, :].detach().float().argmax().item())
                baseline_ids: List[int] = [first_tok]
                t_b0 = time.perf_counter()
                for _ in range(max(0, max_new_tokens - 1)):
                    step_logits = engine.decode_step(model, base_qc, baseline_ids[-1])
                    baseline_ids.append(int(step_logits[0, -1, :].detach().float().argmax().item()))
                baseline_decode_ms = (time.perf_counter() - t_b0) * 1000.0
                baseline_delta_k = [
                    (dk.detach().cpu().clone() if dk is not None else None)
                    for dk in base_qc.delta_k
                ]
                baseline_delta_v = [
                    (dv.detach().cpu().clone() if dv is not None else None)
                    for dv in base_qc.delta_v
                ]
                baseline_ssm = extract_ssm_checkpoint(
                    base_qc.ssm_cache,
                    base_qc.linear_layer_indices,
                    seen_tokens=base_qc.current_pos_offset,
                )
                baseline_mem = base_qc.memory_breakdown()

            # 3. Evaluate DFlash 2 across 0/K, mixed partial rollback, and K/K full acceptance
            regimes: List[Tuple[str, Any]] = [
                ("zero_accept_0_of_k", 0),
                ("mixed_partial_rollback", (0, 3, 5, block_size - 1, 1, 4, 2, 6)),
                ("full_accept_k_of_k", block_size - 1),
            ]
            regime_reports: Dict[str, Any] = {}
            all_passed = True

            for label, match_sched in regimes:
                drafter = ExactPrefixMockDrafter(
                    oracle_sequence=baseline_ids,
                    match_prefix_len=match_sched,
                    vocab_size=toy_model_cfg.vocab_size,
                )
                decoder = DFlash2SpeculativeDecoder(
                    config=df_cfg,
                    drafter=drafter,
                    engine=engine,
                    model=model,
                )
                res = decoder.generate_torch(
                    handle_or_reader=diff_handle,
                    query_ids=query_ids,
                    max_new_tokens=max_new_tokens,
                    decode_refresh_interval=decode_refresh_interval,
                    device=dev,
                    capture_final_state=True,
                )

                token_exact = res.generated_ids == baseline_ids
                ssm_ok, ssm_msg = _assert_ssm_checkpoints_equal(
                    torch, baseline_ssm, res.final_ssm_checkpoint
                )
                expected_delta_lens = [
                    int(dk.shape[2]) if dk is not None else 0 for dk in baseline_delta_k
                ]
                delta_len_exact = res.final_delta_lengths == expected_delta_lens
                tombstone_clean = res.tombstoned_blocks_selected == 0

                # Also verify direct delta_k/delta_v tensor bit-exactness on an open session
                with engine.open_query_session(
                    model,
                    diff_handle,
                    device=dev,
                    decode_refresh_interval=decode_refresh_interval,
                ) as check_qc:
                    engine.query_prefill(model, check_qc, query_ids)
                    drafter.reset()
                    gen_chk = [baseline_ids[0]]
                    step_i = 0
                    while len(gen_chk) < max_new_tokens:
                        rem = max_new_tokens - len(gen_chk)
                        if rem == 1:
                            sl = engine.decode_step(model, check_qc, gen_chk[-1])
                            gen_chk.append(int(sl[0, -1, :].detach().float().argmax().item()))
                            break
                        k_s = min(df_cfg.num_speculative_tokens, rem - 1)
                        drafts = drafter.propose_block(
                            gen_chk[-1], k_s, prefix_tokens=gen_chk, step_index=step_i
                        )
                        _, emitted_k, _, _, _ = decoder.verify_block_torch(
                            engine=engine,
                            model=model,
                            query_cache=check_qc,
                            anchor_token=gen_chk[-1],
                            draft_tokens=drafts,
                        )
                        gen_chk.extend(emitted_k)
                        step_i += 1
                    delta_tensor_exact = True
                    for li, (bk, bv) in enumerate(zip(baseline_delta_k, baseline_delta_v)):
                        ck = check_qc.delta_k[li].detach().cpu() if check_qc.delta_k[li] is not None else None
                        cv = check_qc.delta_v[li].detach().cpu() if check_qc.delta_v[li] is not None else None
                        if bk is None or ck is None or not torch.equal(bk, ck):
                            delta_tensor_exact = False
                        if bv is None or cv is None or not torch.equal(bv, cv):
                            delta_tensor_exact = False

                passed = (
                    token_exact
                    and ssm_ok
                    and delta_len_exact
                    and delta_tensor_exact
                    and tombstone_clean
                )
                all_passed = all_passed and passed
                wall_speedup = (
                    baseline_decode_ms / res.decode_ms if res.decode_ms > 0.0 else 0.0
                )
                regime_reports[label] = {
                    "passed": passed,
                    "token_exact_match": token_exact,
                    "delta_kv_len_exact": delta_len_exact,
                    "delta_kv_tensor_bit_exact": delta_tensor_exact,
                    "ssm_checkpoint_bit_exact": ssm_ok,
                    "ssm_check_detail": ssm_msg,
                    "tombstoned_blocks_selected": res.tombstoned_blocks_selected,
                    "used_fallback_replay_count": res.used_fallback_replay_count,
                    "baseline_decode_ms": round(baseline_decode_ms, 4),
                    "speculative_decode_ms": res.decode_ms,
                    "wall_speedup_x": round(wall_speedup, 4),
                    "decode_tokens_per_sec": res.decode_tokens_per_sec,
                    "nvme_reads_decode": res.nvme_reads_decode,
                    "stats": res.stats.to_dict(),
                }

            return {
                "mode": "toy",
                "device": str(dev),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "hkv_config": hkv_cfg.to_public_dict(),
                "dflash2_config": df_cfg.to_public_dict(),
                "vllm_dflash2_config": build_vllm_dflash2_speculative_config(df_cfg),
                "tombstoned_blocks_in_partition": len(diff_handle.manifest.tombstoned_blocks),
                "max_new_tokens": max_new_tokens,
                "baseline_decode_ms": round(baseline_decode_ms, 4),
                "baseline_memory": baseline_mem.to_dict(),
                "all_passed": all_passed,
                "regimes": regime_reports,
            }
        finally:
            engine.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Mode 3: Live 48 GB NVIDIA L40S Qwen4-35B-A3B + DFlash 2 Benchmark
# ---------------------------------------------------------------------------


def run_gpu_benchmark(
    *,
    target_model_id: str = PINNED_TARGET_MODEL_ID,
    target_model_rev: str = PINNED_TARGET_MODEL_REV,
    drafter_model_id: str = DFLASH2_DEFAULT_MODEL_ID,
    block_size: int = DFLASH2_DEFAULT_BLOCK_SIZE,
    max_new_tokens: int = 64,
    decode_refresh_interval: int = 16,
    nvme_root: str = "/mnt/hkv_nvme",
    local_files_only: bool = True,
) -> Dict[str, Any]:
    """Live L40S benchmark: ``Qwen4-35B-A3B-TableFree`` + Apache-2.0 DFlash 2 drafter."""
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise RuntimeError(
            "--mode gpu requires PyTorch and transformers on a CUDA GPU host."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("--mode gpu requires an active CUDA GPU (e.g. NVIDIA L40S).")

    qwen4_mod = importlib.import_module("hkv_cuda_l4.qwen4_hkv_cuda")
    Qwen4HKVCudaEngine = qwen4_mod.Qwen4HKVCudaEngine

    dev = torch.device("cuda:0")
    df_cfg = DFlash2Config.for_qwen4_35b(
        block_size=block_size,
        num_speculative_tokens=block_size - 1,
        model_id=drafter_model_id,
    )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        target_model_id,
        revision=target_model_rev,
        local_files_only=local_files_only,
        trust_remote_code=True,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        target_model_id,
        revision=target_model_rev,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=local_files_only,
        trust_remote_code=True,
    )
    model.eval()

    drafter = load_dflash2_drafter(
        drafter_model_id,
        local_files_only=local_files_only,
        device=dev,
        dtype=torch.bfloat16,
        config=df_cfg,
    )

    os.makedirs(nvme_root, exist_ok=True)
    run_nvme_dir = tempfile.mkdtemp(prefix="hkv_dflash2_gpu_", dir=nvme_root)
    try:
        hkv_cfg = HKVCudaL4Config.for_qwen4_35b(
            nvme_root=run_nvme_dir,
            decode_refresh_interval=decode_refresh_interval,
            enable_dflash2_speculative=True,
            dflash2_block_size=block_size,
            dflash2_target_layer_ids=df_cfg.target_layer_ids,
            dflash2_model_id=drafter_model_id,
        )
        store = NVMeL4BlockStore(hkv_cfg)
        engine = Qwen4HKVCudaEngine(hkv_cfg, store=store)
        try:
            day0_handle = engine.prefill_files(
                model=model,
                tokenizer=tokenizer,
                tenant_id="tenant-l40s-dflash2",
                repo_id="assure-pqc-bench",
                commit_sha="day0-rsa",
                files=SAMPLE_REPO_FILES_DAY0,
            )
            diff_handle = engine.update_diff(
                model=model,
                tokenizer=tokenizer,
                parent_handle=day0_handle,
                new_commit_sha="day1-pqc-mlkem",
                modified_files=SAMPLE_REPO_DIFF_FILES,
            )

            q_ids = tokenizer.encode(STRUCTURED_PROOF_TREE_PROMPT, add_special_tokens=False)
            query_t = torch.tensor([q_ids], dtype=torch.long, device=dev)

            base_res = engine.generate(
                model=model,
                handle_or_reader=diff_handle,
                query_ids=query_t,
                max_new_tokens=max_new_tokens,
                decode_refresh_interval=decode_refresh_interval,
                device=dev,
            )

            decoder = DFlash2SpeculativeDecoder(
                config=df_cfg,
                drafter=drafter,
                engine=engine,
                model=model,
            )
            spec_res = decoder.generate_torch(
                handle_or_reader=diff_handle,
                query_ids=query_t,
                max_new_tokens=max_new_tokens,
                decode_refresh_interval=decode_refresh_interval,
                device=dev,
            )

            token_exact = spec_res.generated_ids == base_res.generated_ids
            speedup_x = (
                spec_res.decode_tokens_per_sec / base_res.decode_tokens_per_sec
                if base_res.decode_tokens_per_sec > 0.0
                else 0.0
            )
            return {
                "mode": "gpu",
                "gpu_name": torch.cuda.get_device_name(0),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "target_model_id": target_model_id,
                "target_model_rev": target_model_rev,
                "drafter_model_id": drafter_model_id,
                "dflash2_config": df_cfg.to_public_dict(),
                "vllm_dflash2_config": build_vllm_dflash2_speculative_config(df_cfg),
                "max_new_tokens": max_new_tokens,
                "token_exact_match": token_exact,
                "tombstoned_blocks_selected": spec_res.tombstoned_blocks_selected,
                "baseline": {
                    "prefill_ms": base_res.prefill_ms,
                    "decode_ms": base_res.decode_ms,
                    "decode_tokens_per_sec": base_res.decode_tokens_per_sec,
                    "nvme_reads_decode": base_res.nvme_reads_decode,
                    "memory": base_res.memory.to_dict(),
                },
                "dflash2_speculative": spec_res.to_public_dict(),
                "decode_speedup_x": round(speedup_x, 4),
                "all_passed": bool(token_exact and spec_res.tombstoned_blocks_selected == 0),
            }
        finally:
            engine.close()
    finally:
        shutil.rmtree(run_nvme_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "DFlash 2 (Apache-2.0) parallel block-diffusion speculative decoding "
            "parity & throughput benchmark for HKV-CUDA-L4."
        )
    )
    p.add_argument(
        "--mode",
        choices=("dry-run", "toy", "gpu"),
        default="toy",
        help="Execution mode: dry-run (pure-stdlib), toy (ToyQwen4HybridLM), or gpu (L40S Qwen4-35B).",
    )
    p.add_argument(
        "--block-size",
        type=int,
        default=DFLASH2_DEFAULT_BLOCK_SIZE,
        help="Speculative block size (1 anchor + K_spec drafts, default: 8).",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=24,
        help="Number of tokens to generate per regime (default: 24).",
    )
    p.add_argument(
        "--decode-refresh-interval",
        type=int,
        default=32,
        help="HKV NVMe L4 decode working-set refresh interval (default: 32 in toy, 16 in gpu).",
    )
    p.add_argument(
        "--target-model-id",
        type=str,
        default=PINNED_TARGET_MODEL_ID,
        help=f"Target HF model ID for --mode gpu (default: {PINNED_TARGET_MODEL_ID}).",
    )
    p.add_argument(
        "--target-model-rev",
        type=str,
        default=PINNED_TARGET_MODEL_REV,
        help="Pinned target HF revision SHA for --mode gpu.",
    )
    p.add_argument(
        "--drafter-model-id",
        type=str,
        default=DFLASH2_DEFAULT_MODEL_ID,
        help=(
            f"Apache-2.0 DFlash 2 drafter model ID for --mode gpu "
            f"(default: {DFLASH2_DEFAULT_MODEL_ID}; alt: {DFLASH2_ALT_MODEL_ID})."
        ),
    )
    p.add_argument(
        "--nvme-root",
        type=str,
        default="/mnt/hkv_nvme",
        help="NVMe directory for --mode gpu (default: /mnt/hkv_nvme).",
    )
    p.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face download if weights are not locally cached (GPU mode only).",
    )
    p.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional JSON output file path.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.mode == "dry-run":
        report = run_dry_run_benchmark(
            block_size=args.block_size,
            max_new_tokens=args.max_new_tokens,
        )
    elif args.mode == "toy":
        report = run_toy_benchmark(
            block_size=args.block_size,
            max_new_tokens=args.max_new_tokens,
            decode_refresh_interval=args.decode_refresh_interval,
        )
    else:
        report = run_gpu_benchmark(
            target_model_id=args.target_model_id,
            target_model_rev=args.target_model_rev,
            drafter_model_id=args.drafter_model_id,
            block_size=args.block_size,
            max_new_tokens=args.max_new_tokens,
            decode_refresh_interval=args.decode_refresh_interval,
            nvme_root=args.nvme_root,
            local_files_only=(not args.allow_download),
        )

    out_text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0 if report.get("all_passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
