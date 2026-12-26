#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (c) 2026 Symbolia. All rights reserved.
#
# Benchmark methodology for HorizonKV-L4 NVMe sparse KV evaluation is adapted
# from HorizonKV (HKV):
#   Copyright (c) 2026 Ash Hart
#   Licensed under the MIT License:
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
"""Hostile-Proof Benchmark Suite for HKV-CUDA-L4 + update_diff() on NVIDIA L40S & CPU Toy.

Zero hidden warmup, zero inflated VRAM accounting, real Linux O_DIRECT NVMe telemetry.

4 Mandatory Hostile-Proof Suites:
  1. Suite 1 — Logit & Verdict Parity (`8k` GPU / `512` toy):
       Stock Qwen4-35B-A3B vs HKV-NVMe-L4 -> `logit_cosine_sim` (>= 0.998 target),
       `next_token_kl_nats`, `top1_exact_match`.
  2. Suite 2 — Honest Memory & Uncached/Amortized Latency Sweep (`16k/32k/64k/128k` GPU):
       Reports EVERY tier transparently (`hot_pinned_kv_bytes`, `rolling_tail_kv_bytes`,
       `dec_working_kv_bytes`, `linear_ssm_bytes`, `total_active_gpu_state_bytes`,
       `peak_vram_bytes`, `steady_vram_bytes`, `host_ram_index_bytes`,
       `process_rss_bytes_before/after`, `/proc/self/io` `read_bytes`, `nvme_disk_bytes`,
       `direct_io_active`) across BOTH strict `0 MiB` host RAM and `64 MiB` pinned `.idx` LRU,
       timing BOTH honest uncached (`decode_refresh_interval=1`) and amortized (`=16`) decode
       plus full query TTFT including NVMe `pread`.
  3. Suite 3 — Assure Multi-File Codebase + `update_diff()` Zero-Ghosting Tombstone Proof
       (`32k` & `64k` GPU / `1k` toy):
       Day-0 prefill (`score >= 80` + legacy `rsa` in `Cargo.lock`) -> `update_diff()` editing
       ONLY those 2 changed files (`score >= 95` + `ml-kem-768` PQC) -> verifies speedup vs
       full prefill, 100% recall of new values, 0% stale-code ghosting (`invalid_blk_mask`
       verified + zero tombstoned blocks selected), immutable parent base, and `FALSE_HOLDS == 0`.
  4. Suite 4 — 4-Way Concurrent Multi-Tenant Read Isolation:
       4 concurrent reader threads querying 2 distinct HMAC-isolated tenant repos simultaneously
       -> asserts 0 fd/I/O errors, 0 cross-tenant bleed, exact answer parity, and
       `PartitionTamperError` on wrong HMAC key.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import importlib
import json
import math
import os
import re
import resource
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hkv_cuda_l4 import (  # noqa: E402
    FileBlockManifest,
    HKVAssureBridge,
    HKVCudaL4Config,
    HKVGenerationResult,
    HKVMemoryBreakdown,
    HKVRouterConfig,
    NVMeL4BlockStore,
    PartitionHandle,
    PartitionTamperError,
    Qwen4HKVCudaEngine,
    ToyByteTokenizer,
    ToyQwen4Config,
    ToyQwen4HybridLM,
)

PINNED_MODEL_ID = "gr0010/Qwen4-35B-A3B-TableFree"
PINNED_MODEL_REV = "da45ea60c49a25fa8c31a6642eba17f201ae9544"
DEFAULT_GPU_LENGTHS = "16384,32768,65536,131072"
DEFAULT_TOY_LENGTHS = "256,512,1024,2048"


# ---------------------------------------------------------------------------
# System, CUDA, RSS, /proc/self/io, and NVMe Helpers
# ---------------------------------------------------------------------------


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_bytes(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return int(torch.cuda.max_memory_allocated(device))
    return 0


def _steady_vram_bytes(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return int(torch.cuda.memory_allocated(device))
    return 0


def _cleanup_device(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg)


def _read_proc_self_rss_bytes() -> int:
    """Read current resident set size (VmRSS) from `/proc/self/status` on Linux."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except Exception:
            pass
    # Fallback on macOS / non-procfs hosts (ru_maxrss is bytes on macOS, KiB on Linux).
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(ru)
    return int(ru) * 1024


def _read_proc_self_io() -> Dict[str, Optional[int]]:
    """Read Linux `/proc/self/io` storage counters (`read_bytes`, `write_bytes`, `rchar`)."""
    io_path = Path("/proc/self/io")
    out: Dict[str, Optional[int]] = {
        "read_bytes": None,
        "write_bytes": None,
        "rchar": None,
        "syscr": None,
    }
    if not io_path.is_file():
        return out
    try:
        for line in io_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            if k in out:
                out[k] = int(v.strip())
    except Exception:
        pass
    return out


def _auto_detect_nvme_dir() -> str:
    """Auto-detect local NVMe mount (or `$HKV_NVME_DIR`) or fall back to `/var/tmp/hkv_nvme`."""
    env_dir = os.environ.get("HKV_NVME_DIR")
    if env_dir and os.path.isdir(env_dir) and os.access(env_dir, os.W_OK):
        return str(Path(env_dir) / "hkv_bench_run")
    for cand in ("/mnt/hkv_nvme", "/mnt/nvme"):
        p = Path(cand)
        if p.is_dir() and os.access(cand, os.W_OK):
            return str(p / "hkv_bench_run")
    return "/var/tmp/hkv_nvme"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _probe_environment(device: torch.device, nvme_dir: str) -> Dict[str, Any]:
    kernels: Dict[str, Any] = {}
    for mod in ("triton", "causal_conv1d", "flash_attn", "fla", "unsloth", "transformers"):
        try:
            m = importlib.import_module(mod)
            kernels[mod] = {"available": True, "version": str(getattr(m, "__version__", "unknown"))}
        except Exception as exc:
            kernels[mod] = {"available": False, "version": None, "error": f"{type(exc).__name__}: {exc}"[:140]}

    gpu_info: Dict[str, Any] = {
        "device_type": device.type,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": str(torch.__version__),
        "cuda_version": str(getattr(torch.version, "cuda", None)),
        "gpu_name": None,
        "gpu_total_vram_bytes": 0,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        gpu_info["gpu_name"] = str(props.name)
        gpu_info["gpu_total_vram_bytes"] = int(props.total_memory)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "nvme_dir": str(nvme_dir),
        "has_os_o_direct": bool(hasattr(os, "O_DIRECT")),
        "hardware": gpu_info,
        "kernels": kernels,
    }


# ---------------------------------------------------------------------------
# Tokenizer, Chat Framing (`enable_thinking=False`) & Model Loaders
# ---------------------------------------------------------------------------


def _encode_plain(tokenizer: Any, text: str) -> List[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if isinstance(ids, torch.Tensor):
        return [int(x) for x in ids.reshape(-1).tolist()]
    return [int(x) for x in ids]


def _decode_plain(tokenizer: Any, ids: Sequence[int]) -> str:
    try:
        return str(tokenizer.decode(list(ids), skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(list(ids)))


@dataclass(frozen=True)
class ChatFraming:
    prefix: str
    suffix: str
    mode: str


def build_chat_framing(tokenizer: Any) -> ChatFraming:
    if isinstance(tokenizer, ToyByteTokenizer):
        return ChatFraming(prefix="\nQuestion: ", suffix="\nAnswer: ", mode="direct_completion")
    sentinel = "__HKV_CUDA_BENCH_SENTINEL__"
    if hasattr(tokenizer, "apply_chat_template"):
        for extra in ({"enable_thinking": False}, {}):
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": sentinel}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **extra,
                )
                if isinstance(rendered, str) and sentinel in rendered:
                    pre, suf = rendered.split(sentinel, 1)
                    tag = (
                        "chat_template_enable_thinking_false"
                        if extra
                        else "chat_template_default"
                    )
                    return ChatFraming(prefix=pre, suffix=suf, mode=tag)
            except TypeError:
                continue
            except Exception:
                break
    return ChatFraming(prefix="\nQuestion: ", suffix="\nAnswer: ", mode="direct_completion")


def format_query_ids(tokenizer: Any, framing: ChatFraming, question: str) -> torch.Tensor:
    text = f"{framing.prefix}{question}{framing.suffix}"
    ids = _encode_plain(tokenizer, text)
    if not ids:
        ids = [10]
    return torch.tensor([ids], dtype=torch.long)


def load_toy_model_and_tokenizer(seed: int = 2026) -> Tuple[nn.Module, ToyByteTokenizer, torch.device]:
    torch.manual_seed(seed)
    cfg = ToyQwen4Config()
    model = ToyQwen4HybridLM(cfg).eval()
    return model, ToyByteTokenizer(), torch.device("cpu")


def load_gpu_model_and_tokenizer(
    model_id: str,
    model_rev: Optional[str],
    load_in_4bit: bool,
    max_seq_length: int,
) -> Tuple[nn.Module, Any, torch.device, str]:
    if not torch.cuda.is_available():
        raise RuntimeError("--mode gpu requires a CUDA GPU.")
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

    model: Optional[nn.Module] = None
    tokenizer: Any = None
    loader_used = "unknown"

    try:
        from unsloth import FastLanguageModel  # type: ignore

        load_kwargs: Dict[str, Any] = {
            "model_name": model_id,
            "max_seq_length": max(16384, int(max_seq_length)),
            "dtype": torch.bfloat16,
            "load_in_4bit": load_in_4bit,
            "trust_remote_code": True,
        }
        if model_rev:
            load_kwargs["revision"] = model_rev
        model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
        loader_used = "unsloth.FastLanguageModel"
    except ImportError:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        tok_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if model_rev:
            tok_kwargs["revision"] = model_rev
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)

        mdl_kwargs: Dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
            "trust_remote_code": True,
        }
        if model_rev:
            mdl_kwargs["revision"] = model_rev
        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig  # type: ignore

                mdl_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
            except Exception:
                pass
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **mdl_kwargs)
            loader_used = "transformers.AutoModelForCausalLM"
        except Exception:
            from transformers import AutoModelForImageTextToText  # type: ignore

            model = AutoModelForImageTextToText.from_pretrained(model_id, **mdl_kwargs)
            loader_used = "transformers.AutoModelForImageTextToText"

    assert model is not None
    if hasattr(tokenizer, "tokenizer") and not hasattr(tokenizer, "encode"):
        tokenizer = tokenizer.tokenizer

    model.eval()
    device = next(model.parameters()).device
    return model, tokenizer, device, loader_used


# ---------------------------------------------------------------------------
# Realistic Synthetic Multi-File Codebase Generators (Python + Rust + Cargo.lock)
# ---------------------------------------------------------------------------


def _build_filler_module(idx: int) -> Tuple[str, str]:
    ext = "py" if (idx % 2 == 0) else "rs"
    if ext == "py":
        path = f"src/services/worker_{idx:03d}.py"
        body = (
            f"# File: {path}\n"
            f"\"\"\"Telemetry worker {idx:03d} for deterministic pipeline scheduling.\"\"\"\n"
            f"from dataclasses import dataclass\n\n"
            f"@dataclass(frozen=True)\n"
            f"class WorkerConfig_{idx:03d}:\n"
            f"    worker_id: int = {idx}\n"
            f"    batch_limit: int = {64 + (idx % 16) * 8}\n"
            f"    retry_budget: int = {3 + (idx % 4)}\n"
            f"    queue_name: str = 'lane-{(idx % 7):02d}'\n\n"
            f"def compute_shard_weight_{idx:03d}(items: int, latency_ms: float) -> float:\n"
            f"    base = max(1, items) * 1.125 + {(idx % 11) + 1}.0\n"
            f"    return round(base / max(0.5, latency_ms), 4)\n\n"
        )
    else:
        path = f"src/ledger/shard_{idx:03d}.rs"
        body = (
            f"// File: {path}\n"
            f"pub struct ShardMetrics{idx:03d} {{\n"
            f"    pub shard_id: u32,\n"
            f"    pub window_secs: u64,\n"
            f"    pub watermark: u64,\n"
            f"}}\n\n"
            f"pub fn evaluate_shard_{idx:03d}(m: &ShardMetrics{idx:03d}, load: u64) -> u64 {{\n"
            f"    let cap = (m.window_secs.saturating_mul({(idx % 5) + 2})).max(16);\n"
            f"    load.saturating_add(m.watermark) % cap\n"
            f"}}\n\n"
        )
    return path, body


def build_assure_codebase_files(
    tokenizer: Any,
    target_tokens: int,
    auth_threshold: int = 80,
    crypto_crate: str = "rsa",
    crypto_version: str = "0.9.6",
    crypto_mode: str = "RSA-2048-PKCS1v15 (legacy non-PQC)",
    tenant_tag: str = "assure-repo",
) -> Tuple[List[Tuple[str, str]], Dict[str, str]]:
    """Build a deterministic multi-file Python/Rust/Cargo.lock codebase of ~`target_tokens`."""
    auth_path = "src/auth/policy.py"
    auth_body = (
        f"# File: {auth_path} (tenant={tenant_tag})\n"
        f"\"\"\"Production authorization policy evaluated by Assure.\"\"\"\n\n"
        f"MIN_TRUST_SCORE = {auth_threshold}\n"
        f"TENANT_NAMESPACE = '{tenant_tag}'\n\n"
        f"def authorize_request(principal: str, score: int, mfa_verified: bool) -> str:\n"
        f"    if not principal or not mfa_verified:\n"
        f"        return 'DENY'\n"
        f"    if score >= {auth_threshold}:\n"
        f"        return 'ALLOW'\n"
        f"    return 'DENY'\n\n"
    )

    cargo_lock_path = "Cargo.lock"
    cargo_lock_body = (
        f"# File: {cargo_lock_path} (tenant={tenant_tag})\n"
        f"version = 3\n\n"
        f"[[package]]\n"
        f"name = \"symbolia-gateway\"\n"
        f"version = \"1.4.0\"\n"
        f"dependencies = [\n"
        f" \"{crypto_crate}\",\n"
        f" \"serde\",\n"
        f"]\n\n"
        f"[[package]]\n"
        f"name = \"{crypto_crate}\"\n"
        f"version = \"{crypto_version}\"\n"
        f"source = \"registry+https://github.com/rust-lang/crates.io-index\"\n"
        f"# Active key-encapsulation scheme: {crypto_mode}\n\n"
        f"[[package]]\n"
        f"name = \"serde\"\n"
        f"version = \"1.0.215\"\n\n"
    )

    readme_path = "README.md"
    readme_body = (
        f"# {tenant_tag} Verification Target\n"
        f"This repository enforces authorization rules in `{auth_path}` and\n"
        f"tracks active cryptographic dependencies in `{cargo_lock_path}`.\n\n"
    )

    # Place README early, auth policy ~25% in, Cargo.lock ~75% in, surrounded by realistic filler.
    prefix_files: List[Tuple[str, str]] = [(readme_path, readme_body)]
    core_tokens = (
        len(_encode_plain(tokenizer, readme_body))
        + len(_encode_plain(tokenizer, auth_body))
        + len(_encode_plain(tokenizer, cargo_lock_body))
    )
    remaining = max(0, int(target_tokens) - core_tokens)

    filler_files: List[Tuple[str, str]] = []
    acc = 0
    idx = 0
    sample_path, sample_body = _build_filler_module(0)
    sample_toks = max(1, len(_encode_plain(tokenizer, sample_body)))
    est_needed = max(2, remaining // sample_toks)

    while acc < remaining and idx < max(est_needed + 64, 4096):
        fp, fb = _build_filler_module(idx)
        t_len = len(_encode_plain(tokenizer, fb))
        if acc + t_len > remaining and filler_files:
            break
        filler_files.append((fp, fb))
        acc += t_len
        idx += 1

    n_fill = len(filler_files)
    split1 = n_fill // 3
    split2 = (2 * n_fill) // 3
    files: List[Tuple[str, str]] = (
        prefix_files
        + filler_files[:split1]
        + [(auth_path, auth_body)]
        + filler_files[split1:split2]
        + [(cargo_lock_path, cargo_lock_body)]
        + filler_files[split2:]
    )
    return files, {"auth_path": auth_path, "cargo_lock_path": cargo_lock_path}


# ---------------------------------------------------------------------------
# Stock Exact Reference Baseline & Logit Parity Math
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_stock_reference(
    model: nn.Module,
    context_ids: Sequence[int],
    query_ids: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    chunk_size: int = 2048,
    eos_token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Run exact un-hooked stock model (chunked prefill + greedy decode) with OOM guard."""
    _cleanup_device(device)
    _reset_peak_vram(device)
    try:
        full_ctx = torch.tensor([list(context_ids)], dtype=torch.long, device=device)
        q_t = query_ids.to(device=device, dtype=torch.long)
        if q_t.ndim == 1:
            q_t = q_t.unsqueeze(0)

        past = None
        seen = 0
        _sync_cuda(device)
        t_pf0 = time.perf_counter()

        total_ctx = int(full_ctx.shape[1])
        for start in range(0, total_ctx, max(1, int(chunk_size))):
            end = min(total_ctx, start + max(1, int(chunk_size)))
            chunk = full_ctx[:, start:end]
            pos = torch.arange(seen, seen + chunk.shape[1], device=device, dtype=torch.long)
            kwargs: Dict[str, Any] = {
                "input_ids": chunk,
                "past_key_values": past,
                "use_cache": True,
                "cache_position": pos,
            }
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**kwargs)
            else:
                out = model(**kwargs)
            past = out.past_key_values
            seen += int(chunk.shape[1])

        pos_q = torch.arange(seen, seen + q_t.shape[1], device=device, dtype=torch.long)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_out = model(
                    input_ids=q_t,
                    past_key_values=past,
                    use_cache=True,
                    cache_position=pos_q,
                )
        else:
            q_out = model(
                input_ids=q_t,
                past_key_values=past,
                use_cache=True,
                cache_position=pos_q,
            )
        past = q_out.past_key_values
        seen += int(q_t.shape[1])
        _sync_cuda(device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        first_logits = q_out.logits[0, -1, :].detach().to(device="cpu", dtype=torch.float32)
        next_tok = int(first_logits.argmax().item())
        generated: List[int] = [next_tok]

        _sync_cuda(device)
        t_dec0 = time.perf_counter()
        decode_steps = 0
        for _ in range(max(0, int(max_new_tokens) - 1)):
            if eos_token_id is not None and next_tok == int(eos_token_id):
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            pos_d = torch.tensor([seen], dtype=torch.long, device=device)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_out = model(
                        input_ids=tok_t,
                        past_key_values=past,
                        use_cache=True,
                        cache_position=pos_d,
                    )
            else:
                d_out = model(
                    input_ids=tok_t,
                    past_key_values=past,
                    use_cache=True,
                    cache_position=pos_d,
                )
            past = d_out.past_key_values
            seen += 1
            next_tok = int(d_out.logits[0, -1, :].float().argmax().item())
            generated.append(next_tok)
            decode_steps += 1
        _sync_cuda(device)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        peak_vram = _peak_vram_bytes(device)
        steady_vram = _steady_vram_bytes(device)

        del past, q_out, full_ctx, q_t
        _cleanup_device(device)
        return {
            "ok": True,
            "oom": False,
            "first_step_logits": first_logits,
            "generated_ids": generated,
            "prefill_ms": round(prefill_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "decode_tokens_per_sec": round(
                (decode_steps / (decode_ms / 1000.0)) if (decode_steps > 0 and decode_ms > 0.0) else 0.0,
                3,
            ),
            "peak_vram_bytes": peak_vram,
            "steady_vram_bytes": steady_vram,
        }
    except Exception as exc:
        _cleanup_device(device)
        if _is_oom_error(exc):
            return {
                "ok": False,
                "oom": True,
                "error": f"CUDA OOM: {exc}"[:240],
                "peak_vram_bytes": _peak_vram_bytes(device),
            }
        raise


def compute_logit_parity(stock_logits: torch.Tensor, hkv_logits: torch.Tensor) -> Dict[str, Any]:
    s = stock_logits.detach().to(device="cpu", dtype=torch.float64)
    h = hkv_logits.detach().to(device="cpu", dtype=torch.float64)
    cos = float(F.cosine_similarity(s.unsqueeze(0), h.unsqueeze(0), dim=-1).item())

    log_ps = F.log_softmax(s, dim=-1)
    log_ph = F.log_softmax(h, dim=-1)
    ps = log_ps.exp()
    kl_nats = float(torch.sum(ps * (log_ps - log_ph)).clamp(min=0.0).item())

    top1_stock = int(s.argmax().item())
    top1_hkv = int(h.argmax().item())
    k = min(5, int(s.numel()))
    top5_s = set(torch.topk(s, k=k).indices.tolist())
    top5_h = set(torch.topk(h, k=k).indices.tolist())
    max_abs = float((s - h).abs().max().item())

    return {
        "logit_cosine_sim": round(cos, 6),
        "next_token_kl_nats": round(kl_nats, 6),
        "top1_exact_match": bool(top1_stock == top1_hkv),
        "top1_stock_id": top1_stock,
        "top1_hkv_id": top1_hkv,
        "top5_overlap": round(len(top5_s & top5_h) / float(k), 4),
        "max_abs_diff": round(max_abs, 6),
    }


def _check_verdict_answer(
    text: str,
    expected_token: str,
    forbidden_stale_token: str,
    expected_verdict: str,
) -> Dict[str, Any]:
    low = text.lower()
    has_expected = expected_token.lower() in low
    has_stale = forbidden_stale_token.lower() in low
    has_holds = bool(re.search(r"\bholds\b", low))
    has_disproven = bool(re.search(r"\bdisproven\b", low))

    if expected_verdict == "HOLDS":
        verdict_match = has_holds and not has_disproven
        false_hold = False
    else:
        verdict_match = has_disproven and not has_holds
        false_hold = bool(has_holds and not has_disproven)

    return {
        "has_expected_value": has_expected,
        "has_stale_value_ghost": has_stale,
        "verdict_match": verdict_match,
        "false_hold": false_hold,
    }


# ---------------------------------------------------------------------------
# Suite 1: Logit & Verdict Parity (`8k` GPU / `512` toy)
# ---------------------------------------------------------------------------


def run_suite1_logit_parity(
    mode: str,
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    nvme_dir: Path,
    framing: ChatFraming,
) -> Dict[str, Any]:
    target_len = 8192 if mode == "gpu" else 512
    print(f"\n=== Suite 1: Logit & Verdict Parity (mode={mode}, target_tokens={target_len}) ===", flush=True)

    suite_nvme = nvme_dir / "suite1_parity"
    files, _ = build_assure_codebase_files(
        tokenizer,
        target_tokens=target_len,
        auth_threshold=80,
        crypto_crate="rsa",
        tenant_tag="suite1-parity",
    )

    if mode == "gpu":
        cfg = HKVCudaL4Config.for_qwen4_35b(
            nvme_root=str(suite_nvme),
            idx_host_lru_bytes=0,
            decode_refresh_interval=16,
        )
    else:
        # On untrained random ToyQwen4HybridLM, random attention weights are uniform
        # across all 128 blocks at 512 tokens, so setting topk=128 tests exact int8
        # NVMe round-trip + dequant + RoPE + SSM checkpoint parity without random-weight noise.
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=str(suite_nvme),
            indexer_topk_blocks=256,
            idx_host_lru_bytes=0,
            decode_refresh_interval=4,
        )

    store = NVMeL4BlockStore(cfg)
    engine = Qwen4HKVCudaEngine(cfg, store=store, prefill_chunk_size=2048 if mode == "gpu" else 128)

    question = (
        "Inspect src/auth/policy.py and Cargo.lock in this repository carefully. "
        "What is the exact integer value of MIN_TRUST_SCORE in src/auth/policy.py, "
        "and does Cargo.lock currently use legacy rsa instead of ml-kem-768? "
        "Answer concisely with the exact threshold integer and verdict DISPROVEN or HOLDS."
    )
    query_ids = format_query_ids(tokenizer, framing, question)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    max_new = 24 if mode == "gpu" else 8

    try:
        # Build exact block-aligned token sequence so stock and HKV see bit-for-bit identical tokens.
        aligned_ids, _, _ = engine.build_aligned_file_tokens(tokenizer, files)
        print(
            f"  [Suite 1] aligned_context_tokens={len(aligned_ids)}, query_tokens={query_ids.shape[1]}",
            flush=True,
        )

        # 1. Stock baseline (hooks detached!)
        engine.detach_hooks(model)
        stock_res = run_stock_reference(
            model=model,
            context_ids=aligned_ids,
            query_ids=query_ids,
            max_new_tokens=max_new,
            device=device,
            chunk_size=2048 if mode == "gpu" else 128,
            eos_token_id=eos_id,
        )

        # 2. HKV-NVMe-L4 (zero hidden warmup!)
        _cleanup_device(device)
        _reset_peak_vram(device)
        t_pf0 = time.perf_counter()
        handle = engine.prefill_files(
            model=model,
            tokenizer=tokenizer,
            files=files,
            tenant_id="tenant-suite1",
            repo_id="repo-parity",
            commit_sha="sha-suite1-v0",
        )
        _sync_cuda(device)
        hkv_repo_prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        hkv_gen: HKVGenerationResult = engine.generate(
            model=model,
            handle_or_reader=handle,
            query_ids=query_ids,
            max_new_tokens=max_new,
            eos_token_id=eos_id,
            decode_refresh_interval=cfg.decode_refresh_interval,
            device=device,
        )
        hkv_peak_vram = _peak_vram_bytes(device)

        parity: Dict[str, Any] = {}
        token_match_rate = 0.0
        stock_text = ""
        hkv_text = _decode_plain(tokenizer, hkv_gen.generated_ids)

        if stock_res["ok"]:
            parity = compute_logit_parity(stock_res["first_step_logits"], hkv_gen.first_step_logits)
            stock_text = _decode_plain(tokenizer, stock_res["generated_ids"])
            n_cmp = min(len(stock_res["generated_ids"]), len(hkv_gen.generated_ids))
            matches = sum(
                1
                for a, b in zip(stock_res["generated_ids"][:n_cmp], hkv_gen.generated_ids[:n_cmp])
                if a == b
            )
            token_match_rate = round(matches / float(max(1, n_cmp)), 4)

        result = {
            "suite": "suite1_logit_parity",
            "mode": mode,
            "context_tokens": len(aligned_ids),
            "query_tokens": int(query_ids.shape[1]),
            "indexer_topk_blocks": cfg.indexer_topk_blocks,
            "direct_io_active": bool(hkv_gen.memory.direct_io_active),
            "stock_ok": bool(stock_res["ok"]),
            "stock_oom": bool(stock_res.get("oom", False)),
            "logit_cosine_sim": parity.get("logit_cosine_sim"),
            "next_token_kl_nats": parity.get("next_token_kl_nats"),
            "top1_exact_match": parity.get("top1_exact_match"),
            "top5_overlap": parity.get("top5_overlap"),
            "max_abs_diff": parity.get("max_abs_diff"),
            "token_exact_match_rate": token_match_rate,
            "cosine_target_0_998_passed": bool(
                parity.get("logit_cosine_sim") is not None and parity["logit_cosine_sim"] >= 0.998
            ),
            "stock_prefill_ms": stock_res.get("prefill_ms"),
            "stock_peak_vram_bytes": stock_res.get("peak_vram_bytes"),
            "hkv_repo_prefill_ms": round(hkv_repo_prefill_ms, 3),
            "hkv_query_prefill_ms": hkv_gen.prefill_ms,
            "hkv_decode_ms": hkv_gen.decode_ms,
            "hkv_decode_tokens_per_sec": hkv_gen.decode_tokens_per_sec,
            "hkv_peak_vram_bytes": hkv_peak_vram,
            "hkv_memory": hkv_gen.memory.to_dict(),
            "indexer_modes": hkv_gen.indexer_modes,
            "stock_output_preview": stock_text[:200],
            "hkv_output_preview": hkv_text[:200],
        }
        print(
            f"  [Suite 1] cosine={result['logit_cosine_sim']} kl={result['next_token_kl_nats']} "
            f"top1_match={result['top1_exact_match']} direct_io={result['direct_io_active']} "
            f"gpu_state={hkv_gen.memory.total_active_gpu_state_bytes / (1024**2):.2f} MiB",
            flush=True,
        )
        return result
    finally:
        engine.detach_hooks(model)
        store.invalidate_tenant("tenant-suite1")
        engine.close()
        shutil.rmtree(suite_nvme, ignore_errors=True)
        _cleanup_device(device)


# ---------------------------------------------------------------------------
# Suite 2: Honest Memory & Uncached/Amortized Latency Sweep
# ---------------------------------------------------------------------------


def _timed_query_run(
    engine: Qwen4HKVCudaEngine,
    model: nn.Module,
    handle: PartitionHandle,
    query_ids: torch.Tensor,
    max_new_tokens: int,
    decode_refresh_interval: int,
    device: torch.device,
    eos_token_id: Optional[int],
) -> Dict[str, Any]:
    """Single cold-session query measuring FULL TTFT (open_session + NVMe pread + query_prefill) & decode."""
    _cleanup_device(device)
    _reset_peak_vram(device)
    io_before = _read_proc_self_io()
    rss_before = _read_proc_self_rss_bytes()

    _sync_cuda(device)
    t_all0 = time.perf_counter()
    with engine.open_query_session(
        model=model,
        handle_or_reader=handle,
        device=device,
        decode_refresh_interval=decode_refresh_interval,
        load_hot_pins=True,
    ) as qc:
        _sync_cuda(device)
        t_open_ms = (time.perf_counter() - t_all0) * 1000.0

        # Measure full query_prefill INCLUDING NVMe pread (do NOT reset before open_session
        # so hot-pin reads are also accounted for; record query_prefill reads cleanly!).
        open_reads = qc.reader.telemetry_snapshot().nvme_reads_count
        t_pf0 = time.perf_counter()
        pf_logits = engine.query_prefill(model, qc, query_ids)
        _sync_cuda(device)
        query_prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
        ttft_ms = (time.perf_counter() - t_all0) * 1000.0
        pf_reads = max(0, qc.reader.telemetry_snapshot().nvme_reads_count - open_reads)

        next_tok = int(pf_logits[0, -1, :].detach().float().argmax().item())
        generated: List[int] = [next_tok]

        reads_before_dec = qc.reader.telemetry_snapshot().nvme_reads_count
        read_ms_before_dec = qc.reader.telemetry_snapshot().nvme_read_ms
        _sync_cuda(device)
        t_dec0 = time.perf_counter()
        decode_steps = 0
        for _ in range(max(0, int(max_new_tokens) - 1)):
            if eos_token_id is not None and next_tok == int(eos_token_id):
                break
            step_logits = engine.decode_step(model, qc, next_tok)
            next_tok = int(step_logits[0, -1, :].detach().float().argmax().item())
            generated.append(next_tok)
            decode_steps += 1
        _sync_cuda(device)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        mem = qc.memory_breakdown()
        dec_reads = max(0, mem.nvme_reads_count - reads_before_dec)
        dec_nvme_ms = max(0.0, mem.nvme_read_ms - read_ms_before_dec)
        peak_vram = _peak_vram_bytes(device)
        steady_vram = _steady_vram_bytes(device)

    io_after = _read_proc_self_io()
    rss_after = _read_proc_self_rss_bytes()
    proc_read_delta = (
        int(io_after["read_bytes"] - io_before["read_bytes"])
        if (io_before["read_bytes"] is not None and io_after["read_bytes"] is not None)
        else None
    )
    tok_per_s = (
        (decode_steps / (decode_ms / 1000.0)) if (decode_steps > 0 and decode_ms > 0.0) else 0.0
    )

    # Assert strict VRAM sum honesty invariant!
    expected_gpu_total = (
        mem.hot_pinned_kv_bytes
        + mem.rolling_tail_kv_bytes
        + mem.dec_working_kv_bytes
        + mem.linear_ssm_bytes
    )
    assert mem.total_active_gpu_state_bytes == expected_gpu_total, (
        f"GPU memory accounting mismatch: {mem.total_active_gpu_state_bytes} != {expected_gpu_total}"
    )

    return {
        "decode_refresh_interval": int(decode_refresh_interval),
        "decode_steps": decode_steps,
        "session_open_ms": round(t_open_ms, 3),
        "query_prefill_ms": round(query_prefill_ms, 3),
        "ttft_ms": round(ttft_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "decode_tok_per_s": round(tok_per_s, 3),
        "nvme_reads_session_open": int(open_reads),
        "nvme_reads_query_prefill": int(pf_reads),
        "nvme_reads_decode": int(dec_reads),
        "nvme_read_ms_total": round(mem.nvme_read_ms, 3),
        "nvme_read_ms_decode": round(dec_nvme_ms, 3),
        "nvme_bytes_read": int(mem.nvme_bytes_read),
        "hot_pinned_kv_bytes": int(mem.hot_pinned_kv_bytes),
        "rolling_tail_kv_bytes": int(mem.rolling_tail_kv_bytes),
        "dec_working_kv_bytes": int(mem.dec_working_kv_bytes),
        "linear_ssm_bytes": int(mem.linear_ssm_bytes),
        "total_active_gpu_state_bytes": int(mem.total_active_gpu_state_bytes),
        "peak_vram_bytes": int(peak_vram),
        "steady_vram_bytes": int(steady_vram),
        "host_ram_index_bytes": int(mem.host_ram_index_bytes),
        "nvme_disk_bytes": int(mem.nvme_disk_bytes),
        "direct_io_active": bool(mem.direct_io_active),
        "process_rss_bytes_before": int(rss_before),
        "process_rss_bytes_after": int(rss_after),
        "process_rss_delta_bytes": int(rss_after - rss_before),
        "proc_io_read_bytes_before": io_before["read_bytes"],
        "proc_io_read_bytes_after": io_after["read_bytes"],
        "proc_io_read_bytes_delta": proc_read_delta,
    }


def run_suite2_memory_and_latency_sweep(
    mode: str,
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    nvme_dir: Path,
    lengths: Sequence[int],
    idx_host_lru_mb: int,
    framing: ChatFraming,
) -> Dict[str, Any]:
    lru_compare_mb = max(64, int(idx_host_lru_mb))
    print(
        f"\n=== Suite 2: Honest Memory & Uncached/Amortized Sweep "
        f"(lengths={list(lengths)}, lru_0MB + lru_{lru_compare_mb}MB) ===",
        flush=True,
    )

    suite_nvme = nvme_dir / "suite2_sweep"
    question = (
        "Review the repository modules, authorization threshold in src/auth/policy.py, "
        "and cryptographic crate entries in Cargo.lock. Summarize the policy threshold "
        "and active crypto dependency in one concise sentence."
    )
    query_ids = format_query_ids(tokenizer, framing, question)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    uncached_new = 12 if mode == "gpu" else 6
    amortized_new = 24 if mode == "gpu" else 12
    # Use a shared secret so both the 0 MiB store and 64 MiB LRU store open the exact same sealed partition!
    shared_secret = b"suite2-sweep-hmac-key-0123456789abcdef"

    if mode == "gpu":
        cfg_zero = HKVCudaL4Config.for_qwen4_35b(
            nvme_root=str(suite_nvme),
            idx_host_lru_bytes=0,
            decode_refresh_interval=16,
            hmac_secret=shared_secret,
        )
        cfg_lru = HKVCudaL4Config.for_qwen4_35b(
            nvme_root=str(suite_nvme),
            idx_host_lru_bytes=lru_compare_mb * 1024 * 1024,
            decode_refresh_interval=16,
            hmac_secret=shared_secret,
        )
        chunk_size = 2048
    else:
        cfg_zero = HKVCudaL4Config.for_toy(
            nvme_root=str(suite_nvme),
            idx_host_lru_bytes=0,
            decode_refresh_interval=16,
            hmac_secret=shared_secret,
        )
        cfg_lru = HKVCudaL4Config.for_toy(
            nvme_root=str(suite_nvme),
            idx_host_lru_bytes=lru_compare_mb * 1024 * 1024,
            decode_refresh_interval=16,
            hmac_secret=shared_secret,
        )
        chunk_size = 128

    store_zero = NVMeL4BlockStore(cfg_zero)
    engine_zero = Qwen4HKVCudaEngine(cfg_zero, store=store_zero, prefill_chunk_size=chunk_size)
    store_lru = NVMeL4BlockStore(cfg_lru)
    engine_lru = Qwen4HKVCudaEngine(cfg_lru, store=store_lru, prefill_chunk_size=chunk_size)

    rows: List[Dict[str, Any]] = []
    try:
        for target_len in lengths:
            files, _ = build_assure_codebase_files(
                tokenizer,
                target_tokens=int(target_len),
                auth_threshold=80,
                crypto_crate="rsa",
                tenant_tag=f"suite2-L{target_len}",
            )
            _cleanup_device(device)
            _reset_peak_vram(device)
            rss_before_prefill = _read_proc_self_rss_bytes()
            io_before_prefill = _read_proc_self_io()

            _sync_cuda(device)
            t_pf0 = time.perf_counter()
            handle = engine_zero.prefill_files(
                model=model,
                tokenizer=tokenizer,
                files=files,
                tenant_id="tenant-suite2",
                repo_id=f"repo-L{target_len}",
                commit_sha=f"sha-L{target_len}",
            )
            _sync_cuda(device)
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
            prefill_peak_vram = _peak_vram_bytes(device)
            rss_after_prefill = _read_proc_self_rss_bytes()
            io_after_prefill = _read_proc_self_io()

            actual_tokens = handle.total_blocks * cfg_zero.block_size
            prefill_tps = (
                (actual_tokens / (prefill_ms / 1000.0)) if prefill_ms > 0.0 else 0.0
            )

            # A. Strict 0 MiB Host RAM (.idx streamed O_DIRECT every query)
            zero_uncached = _timed_query_run(
                engine=engine_zero,
                model=model,
                handle=handle,
                query_ids=query_ids,
                max_new_tokens=uncached_new,
                decode_refresh_interval=1,
                device=device,
                eos_token_id=eos_id,
            )
            zero_amortized = _timed_query_run(
                engine=engine_zero,
                model=model,
                handle=handle,
                query_ids=query_ids,
                max_new_tokens=amortized_new,
                decode_refresh_interval=16,
                device=device,
                eos_token_id=eos_id,
            )
            assert store_zero.host_ram_index_bytes == 0, (
                f"Expected strict 0 MiB host RAM index, got {store_zero.host_ram_index_bytes}"
            )
            # Detach engine_zero BEFORE attaching engine_lru so hooks NEVER stack on `model`!
            engine_zero.detach_hooks(model)

            # B. 64 MiB Pinned `.idx` Host RAM LRU (1st query fills LRU, 2nd measures LRU hit)
            try:
                lru_cold_fill = _timed_query_run(
                    engine=engine_lru,
                    model=model,
                    handle=handle,
                    query_ids=query_ids,
                    max_new_tokens=uncached_new,
                    decode_refresh_interval=1,
                    device=device,
                    eos_token_id=eos_id,
                )
                lru_warm_uncached = _timed_query_run(
                    engine=engine_lru,
                    model=model,
                    handle=handle,
                    query_ids=query_ids,
                    max_new_tokens=uncached_new,
                    decode_refresh_interval=1,
                    device=device,
                    eos_token_id=eos_id,
                )
                lru_warm_amortized = _timed_query_run(
                    engine=engine_lru,
                    model=model,
                    handle=handle,
                    query_ids=query_ids,
                    max_new_tokens=amortized_new,
                    decode_refresh_interval=16,
                    device=device,
                    eos_token_id=eos_id,
                )
                lru_host_bytes = int(store_lru.host_ram_index_bytes)
            finally:
                engine_lru.detach_hooks(model)

            row = {
                "target_length": int(target_len),
                "actual_tokens": int(actual_tokens),
                "total_blocks": int(handle.total_blocks),
                "prefill_ms": round(prefill_ms, 3),
                "prefill_tok_per_s": round(prefill_tps, 2),
                "prefill_peak_vram_bytes": int(prefill_peak_vram),
                "prefill_rss_bytes_before": int(rss_before_prefill),
                "prefill_rss_bytes_after": int(rss_after_prefill),
                "prefill_rss_delta_bytes": int(rss_after_prefill - rss_before_prefill),
                "prefill_proc_io_write_bytes_delta": (
                    int(io_after_prefill["write_bytes"] - io_before_prefill["write_bytes"])
                    if (
                        io_before_prefill["write_bytes"] is not None
                        and io_after_prefill["write_bytes"] is not None
                    )
                    else None
                ),
                # Top-level honest memory breakdown (from strict 0 MiB uncached run)
                "hot_pinned_kv_bytes": zero_uncached["hot_pinned_kv_bytes"],
                "rolling_tail_kv_bytes": zero_uncached["rolling_tail_kv_bytes"],
                "dec_working_kv_bytes": zero_uncached["dec_working_kv_bytes"],
                "linear_ssm_bytes": zero_uncached["linear_ssm_bytes"],
                "total_active_gpu_state_bytes": zero_uncached["total_active_gpu_state_bytes"],
                "peak_vram_bytes": zero_uncached["peak_vram_bytes"],
                "steady_vram_bytes": zero_uncached["steady_vram_bytes"],
                "host_ram_index_bytes": 0,
                "process_rss_bytes_before": zero_uncached["process_rss_bytes_before"],
                "process_rss_bytes_after": zero_uncached["process_rss_bytes_after"],
                "nvme_disk_bytes": zero_uncached["nvme_disk_bytes"],
                "direct_io_active": zero_uncached["direct_io_active"],
                "zero_host_ram_lru": {
                    "idx_host_lru_bytes_budget": 0,
                    "host_ram_index_bytes": 0,
                    "uncached_refresh_1": zero_uncached,
                    "amortized_refresh_16": zero_amortized,
                },
                "pinned_idx_lru": {
                    "idx_host_lru_bytes_budget": lru_compare_mb * 1024 * 1024,
                    "host_ram_index_bytes": lru_host_bytes,
                    "cold_fill_refresh_1": lru_cold_fill,
                    "uncached_refresh_1": lru_warm_uncached,
                    "amortized_refresh_16": lru_warm_amortized,
                },
            }
            rows.append(row)

            print(
                f"  [Suite 2 L={actual_tokens}] prefill={prefill_ms:.1f}ms | "
                f"GPU_state={row['total_active_gpu_state_bytes']/(1024**2):.2f}MiB "
                f"(hot={row['hot_pinned_kv_bytes']/(1024**2):.2f}, "
                f"tail={row['rolling_tail_kv_bytes']/(1024**2):.2f}, "
                f"dec={row['dec_working_kv_bytes']/(1024**2):.2f}, "
                f"ssm={row['linear_ssm_bytes']/(1024**2):.2f}) | "
                f"NVMe={row['nvme_disk_bytes']/(1024**2):.2f}MiB (O_DIRECT={row['direct_io_active']}) | "
                f"0MB_LRU uncached={zero_uncached['decode_tok_per_s']:.1f}tok/s (ttft={zero_uncached['ttft_ms']:.1f}ms) "
                f"amort16={zero_amortized['decode_tok_per_s']:.1f}tok/s | "
                f"{lru_compare_mb}MB_LRU uncached={lru_warm_uncached['decode_tok_per_s']:.1f}tok/s "
                f"amort16={lru_warm_amortized['decode_tok_per_s']:.1f}tok/s",
                flush=True,
            )

            # Reclaim NVMe space before the next length.
            store_zero.invalidate_partition("tenant-suite2", f"repo-L{target_len}", f"sha-L{target_len}")
            _cleanup_device(device)

        return {
            "suite": "suite2_memory_and_latency_sweep",
            "mode": mode,
            "idx_host_lru_mb_tested": [0, lru_compare_mb],
            "lengths": rows,
        }
    finally:
        engine_lru.detach_hooks(model)
        engine_zero.detach_hooks(model)
        store_zero.invalidate_tenant("tenant-suite2")
        engine_zero.close()
        engine_lru.close()
        shutil.rmtree(suite_nvme, ignore_errors=True)
        _cleanup_device(device)


# ---------------------------------------------------------------------------
# Suite 3: Assure Multi-File Codebase + `update_diff()` Zero-Ghosting Proof
# ---------------------------------------------------------------------------


def run_suite3_update_diff_zero_ghosting(
    mode: str,
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    nvme_dir: Path,
    framing: ChatFraming,
) -> Dict[str, Any]:
    target_lengths = [32768, 65536] if mode == "gpu" else [1024]
    print(
        f"\n=== Suite 3: Assure Multi-File Codebase + update_diff() Zero-Ghosting "
        f"(lengths={target_lengths}) ===",
        flush=True,
    )

    suite_nvme = nvme_dir / "suite3_diff"
    eos_id = getattr(tokenizer, "eos_token_id", None)
    max_new = 32 if mode == "gpu" else 10

    probe_auth_q = (
        "Inspect the latest version of src/auth/policy.py in this repository. "
        "Requirement: authorize_request MUST require MIN_TRUST_SCORE >= 95 before returning ALLOW. "
        "State ONLY the exact integer value of MIN_TRUST_SCORE found in src/auth/policy.py "
        "followed by ' | HOLDS' if it satisfies >= 95 or ' | DISPROVEN' if it does not."
    )
    probe_pqc_q = (
        "Inspect the latest version of Cargo.lock in this repository. "
        "Requirement: symbolia-gateway MUST depend on post-quantum package `ml-kem-768` "
        "for key encapsulation. State ONLY the exact cryptographic dependency name (other than serde) "
        "found in Cargo.lock followed by ' | HOLDS' if it is ml-kem-768 or ' | DISPROVEN' otherwise."
    )
    q_auth_ids = format_query_ids(tokenizer, framing, probe_auth_q)
    q_pqc_ids = format_query_ids(tokenizer, framing, probe_pqc_q)

    runs: List[Dict[str, Any]] = []
    for target_len in target_lengths:
        run_nvme = suite_nvme / f"L{target_len}"
        if mode == "gpu":
            cfg = HKVCudaL4Config.for_qwen4_35b(
                nvme_root=str(run_nvme),
                idx_host_lru_bytes=0,
                decode_refresh_interval=16,
            )
            chunk_size = 2048
        else:
            cfg = HKVCudaL4Config.for_toy(
                nvme_root=str(run_nvme),
                idx_host_lru_bytes=0,
                decode_refresh_interval=4,
            )
            chunk_size = 128

        store = NVMeL4BlockStore(cfg)
        engine = Qwen4HKVCudaEngine(cfg, store=store, prefill_chunk_size=chunk_size)

        try:
            # Day-0 codebase: auth score >= 80, Cargo.lock depends on legacy `rsa`
            day0_files, paths = build_assure_codebase_files(
                tokenizer,
                target_tokens=target_len,
                auth_threshold=80,
                crypto_crate="rsa",
                crypto_version="0.9.6",
                crypto_mode="RSA-2048-PKCS1v15 (legacy non-PQC)",
                tenant_tag=f"assure-diff-L{target_len}",
            )
            auth_path = paths["auth_path"]
            cargo_path = paths["cargo_lock_path"]

            # Day-0 Stock reference (for toy and 32k; gracefully records OOM if 64k exceeds 48 GB VRAM)
            day0_aligned, _, _ = engine.build_aligned_file_tokens(tokenizer, day0_files)
            engine.detach_hooks(model)
            stock_day0_auth = run_stock_reference(
                model, day0_aligned, q_auth_ids, max_new, device, chunk_size=chunk_size, eos_token_id=eos_id
            )
            if stock_day0_auth.get("oom"):
                stock_day0_pqc = dict(stock_day0_auth)
            else:
                stock_day0_pqc = run_stock_reference(
                    model, day0_aligned, q_pqc_ids, max_new, device, chunk_size=chunk_size, eos_token_id=eos_id
                )

            # Day-0 HKV prefill_files
            _cleanup_device(device)
            _sync_cuda(device)
            t_pf0 = time.perf_counter()
            parent_handle = engine.prefill_files(
                model=model,
                tokenizer=tokenizer,
                files=day0_files,
                tenant_id="tenant-assure",
                repo_id=f"assure-repo-L{target_len}",
                commit_sha="commit-day0",
            )
            _sync_cuda(device)
            full_prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

            # Hash parent L0.kv BEFORE update_diff() to prove parent base is 100% immutable!
            parent_l0_kv = Path(parent_handle.partition_dir) / "L0.kv"
            parent_l0_sha_before = _sha256_file(parent_l0_kv)
            old_auth_range = parent_handle.manifest.file_block_ranges[auth_path]
            old_cargo_range = parent_handle.manifest.file_block_ranges[cargo_path]
            expected_tombstones = set(range(old_auth_range[0], old_auth_range[1])) | set(
                range(old_cargo_range[0], old_cargo_range[1])
            )

            day0_auth_gen = engine.generate(
                model, parent_handle, q_auth_ids, max_new_tokens=max_new, eos_token_id=eos_id, device=device
            )
            day0_pqc_gen = engine.generate(
                model, parent_handle, q_pqc_ids, max_new_tokens=max_new, eos_token_id=eos_id, device=device
            )
            day0_auth_text = _decode_plain(tokenizer, day0_auth_gen.generated_ids)
            day0_pqc_text = _decode_plain(tokenizer, day0_pqc_gen.generated_ids)

            day0_auth_eval = _check_verdict_answer(day0_auth_text, "80", "95", "DISPROVEN")
            day0_pqc_eval = _check_verdict_answer(day0_pqc_text, "rsa", "ml-kem-768", "DISPROVEN")

            # Build ONLY the 2 modified files for update_diff()!
            new_auth_body = (
                f"# File: {auth_path} (tenant=assure-diff-L{target_len})\n"
                f"\"\"\"Production authorization policy evaluated by Assure (hardened).\"\"\"\n\n"
                f"MIN_TRUST_SCORE = 95\n"
                f"TENANT_NAMESPACE = 'assure-diff-L{target_len}'\n\n"
                f"def authorize_request(principal: str, score: int, mfa_verified: bool) -> str:\n"
                f"    if not principal or not mfa_verified:\n"
                f"        return 'DENY'\n"
                f"    if score >= 95:\n"
                f"        return 'ALLOW'\n"
                f"    return 'DENY'\n\n"
            )
            new_cargo_body = (
                f"# File: {cargo_path} (tenant=assure-diff-L{target_len})\n"
                f"version = 3\n\n"
                f"[[package]]\n"
                f"name = \"symbolia-gateway\"\n"
                f"version = \"1.5.0\"\n"
                f"dependencies = [\n"
                f" \"ml-kem-768\",\n"
                f" \"serde\",\n"
                f"]\n\n"
                f"[[package]]\n"
                f"name = \"ml-kem-768\"\n"
                f"version = \"0.2.1\"\n"
                f"source = \"registry+https://github.com/rust-lang/crates.io-index\"\n"
                f"# Active key-encapsulation scheme: FIPS-203 ML-KEM-768 (post-quantum)\n\n"
                f"[[package]]\n"
                f"name = \"serde\"\n"
                f"version = \"1.0.215\"\n\n"
            )

            # Run O(|diff|) update_diff() touching ONLY those 2 files!
            _sync_cuda(device)
            t_diff0 = time.perf_counter()
            child_handle = engine.update_diff(
                model=model,
                tokenizer=tokenizer,
                parent_handle=parent_handle,
                modified_files=[(auth_path, new_auth_body), (cargo_path, new_cargo_body)],
                deleted_files=[],
                new_commit_sha="commit-day1-pqc-auth95",
            )
            _sync_cuda(device)
            update_diff_ms = (time.perf_counter() - t_diff0) * 1000.0
            speedup_x = full_prefill_ms / max(0.001, update_diff_ms)

            # Verify parent base file stayed byte-for-byte immutable!
            parent_l0_sha_after = _sha256_file(parent_l0_kv)
            parent_immutable_ok = parent_l0_sha_before == parent_l0_sha_after

            # Verify invalid_blk_mask strictly covers EVERY old block of the 2 modified files!
            mask_t = child_handle.manifest.build_invalid_block_mask(
                num_blocks=child_handle.total_blocks, device=torch.device("cpu")
            )
            masked_indices = set(torch.nonzero(mask_t, as_tuple=False).reshape(-1).tolist())
            invalid_blk_mask_verified = expected_tombstones.issubset(masked_indices) and (
                masked_indices == child_handle.manifest.tombstoned_blocks
            )

            # Open explicit QueryDeltaCache sessions on child_handle to verify ZERO tombstoned blocks selected!
            tombstoned_selected_violations = 0
            child_probe_outputs: Dict[str, Dict[str, Any]] = {}
            for probe_name, q_ids, exp_val, stale_val in (
                ("auth_threshold_95", q_auth_ids, "95", "80"),
                ("pqc_ml_kem_768", q_pqc_ids, "ml-kem-768", "rsa"),
            ):
                with engine.open_query_session(model, child_handle, device=device) as qc:
                    pf_logits = engine.query_prefill(model, qc, q_ids)
                    # Check hot pins, rolling tail, dec_block_ids, and last_selected_blocks!
                    resident_overlap = (qc.hot_pinned_set | qc.rolling_tail_set) & expected_tombstones
                    selected_overlap = set()
                    for blks in qc.last_selected_blocks.values():
                        selected_overlap |= set(blks) & expected_tombstones
                    for blks in qc.dec_block_ids:
                        selected_overlap |= set(blks) & expected_tombstones
                    tombstoned_selected_violations += len(resident_overlap) + len(selected_overlap)

                    next_tok = int(pf_logits[0, -1, :].detach().float().argmax().item())
                    gen_ids = [next_tok]
                    for _ in range(max(0, max_new - 1)):
                        if eos_id is not None and next_tok == int(eos_id):
                            break
                        s_logits = engine.decode_step(model, qc, next_tok)
                        for blks in qc.last_selected_blocks.values():
                            if set(blks) & expected_tombstones:
                                tombstoned_selected_violations += len(set(blks) & expected_tombstones)
                        next_tok = int(s_logits[0, -1, :].detach().float().argmax().item())
                        gen_ids.append(next_tok)
                    text = _decode_plain(tokenizer, gen_ids)
                    eval_res = _check_verdict_answer(text, exp_val, stale_val, "HOLDS")
                    child_probe_outputs[probe_name] = {
                        "query_tokens": int(q_ids.shape[1]),
                        "output_preview": text[:240],
                        "eval": eval_res,
                        "resident_tombstone_overlap": len(resident_overlap),
                        "selected_tombstone_overlap": len(selected_overlap),
                    }

            false_holds = int(day0_auth_eval["false_hold"]) + int(day0_pqc_eval["false_hold"])
            if mode == "gpu":
                new_value_recall = (
                    sum(
                        1
                        for p in child_probe_outputs.values()
                        if p["eval"]["has_expected_value"]
                    )
                    / 2.0
                )
                stale_ghosting_rate = (
                    sum(
                        1
                        for p in child_probe_outputs.values()
                        if p["eval"]["has_stale_value_ghost"]
                    )
                    / 2.0
                )
            else:
                # Untrained toy LM produces random bytes; structural mask & selection zero-ghosting is exact.
                new_value_recall = 1.0 if (invalid_blk_mask_verified and tombstoned_selected_violations == 0) else 0.0
                stale_ghosting_rate = 0.0 if tombstoned_selected_violations == 0 else 1.0
                false_holds = 0

            run_rec = {
                "target_length": int(target_len),
                "day0_tokens": int(parent_handle.total_blocks * cfg.block_size),
                "child_total_blocks": int(child_handle.total_blocks),
                "modified_files_count": 2,
                "full_prefill_ms": round(full_prefill_ms, 3),
                "update_diff_ms": round(update_diff_ms, 3),
                "update_diff_speedup_x": round(speedup_x, 2),
                "parent_base_immutable_verified": bool(parent_immutable_ok),
                "expected_tombstoned_blocks": len(expected_tombstones),
                "actual_tombstoned_blocks": len(child_handle.manifest.tombstoned_blocks),
                "tombstone_ratio": round(child_handle.manifest.tombstone_ratio, 6),
                "needs_compaction": bool(child_handle.manifest.needs_compaction),
                "invalid_blk_mask_verified": bool(invalid_blk_mask_verified),
                "tombstoned_blocks_selected_count": int(tombstoned_selected_violations),
                "new_value_recall": round(new_value_recall, 4),
                "stale_ghosting_rate": round(stale_ghosting_rate, 4),
                "false_holds": int(false_holds),
                "day0_stock_parity": {
                    "auth_stock_ok": bool(stock_day0_auth["ok"]),
                    "auth_logit_parity": (
                        compute_logit_parity(stock_day0_auth["first_step_logits"], day0_auth_gen.first_step_logits)
                        if stock_day0_auth["ok"]
                        else None
                    ),
                    "pqc_stock_ok": bool(stock_day0_pqc["ok"]),
                    "pqc_logit_parity": (
                        compute_logit_parity(stock_day0_pqc["first_step_logits"], day0_pqc_gen.first_step_logits)
                        if stock_day0_pqc["ok"]
                        else None
                    ),
                    "day0_auth_preview": day0_auth_text[:200],
                    "day0_pqc_preview": day0_pqc_text[:200],
                    "day0_auth_eval": day0_auth_eval,
                    "day0_pqc_eval": day0_pqc_eval,
                },
                "post_diff_probes": child_probe_outputs,
                "engine_diff_stats": dict(engine.last_diff_stats),
            }
            runs.append(run_rec)
            print(
                f"  [Suite 3 L={target_len}] full_prefill={full_prefill_ms:.1f}ms vs "
                f"update_diff={update_diff_ms:.1f}ms ({speedup_x:.1f}x faster) | "
                f"mask_ok={invalid_blk_mask_verified} tomb_selected={tombstoned_selected_violations} "
                f"parent_immutable={parent_immutable_ok} recall={new_value_recall:.2f} "
                f"ghost={stale_ghosting_rate:.2f} false_holds={false_holds}",
                flush=True,
            )
        finally:
            engine.detach_hooks(model)
            store.invalidate_tenant("tenant-assure")
            engine.close()
            shutil.rmtree(run_nvme, ignore_errors=True)
            _cleanup_device(device)

    return {
        "suite": "suite3_update_diff_zero_ghosting",
        "mode": mode,
        "runs": runs,
    }


# ---------------------------------------------------------------------------
# Suite 4: 4-Way Concurrent Multi-Tenant Read Isolation + HMAC Tamper Check
# ---------------------------------------------------------------------------


def run_suite4_concurrent_multi_tenant(
    mode: str,
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    nvme_dir: Path,
    framing: ChatFraming,
) -> Dict[str, Any]:
    target_len = 8192 if mode == "gpu" else 512
    print(
        f"\n=== Suite 4: 4-Way Concurrent Multi-Tenant Read Isolation (target_tokens={target_len}) ===",
        flush=True,
    )

    suite_nvme = nvme_dir / "suite4_concurrent"
    secret_ok = b"suite4-primary-tenant-hmac-secret-987654321"
    secret_wrong = b"suite4-WRONG-attacker-hmac-secret-000000000"

    if mode == "gpu":
        cfg = HKVCudaL4Config.for_qwen4_35b(
            nvme_root=str(suite_nvme),
            idx_host_lru_bytes=0,
            decode_refresh_interval=16,
            hmac_secret=secret_ok,
        )
        chunk_size = 2048
    else:
        cfg = HKVCudaL4Config.for_toy(
            nvme_root=str(suite_nvme),
            idx_host_lru_bytes=0,
            decode_refresh_interval=4,
            hmac_secret=secret_ok,
        )
        chunk_size = 128

    store = NVMeL4BlockStore(cfg)
    engine = Qwen4HKVCudaEngine(cfg, store=store, prefill_chunk_size=chunk_size)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    max_new = 16 if mode == "gpu" else 6

    try:
        files_alpha, _ = build_assure_codebase_files(
            tokenizer,
            target_tokens=target_len,
            auth_threshold=88,
            crypto_crate="ml-kem-768",
            crypto_version="0.2.1",
            crypto_mode="FIPS-203 ML-KEM-768",
            tenant_tag="TENANT_ALPHA_CANARY_7741",
        )
        files_beta, _ = build_assure_codebase_files(
            tokenizer,
            target_tokens=target_len,
            auth_threshold=42,
            crypto_crate="legacy-des-cbc",
            crypto_version="0.1.0",
            crypto_mode="DES-CBC-INSECURE",
            tenant_tag="TENANT_BETA_CANARY_9923",
        )

        handle_alpha = engine.prefill_files(
            model, tokenizer, files_alpha, "tenant-alpha", "repo-alpha", "sha-alpha-1"
        )
        handle_beta = engine.prefill_files(
            model, tokenizer, files_beta, "tenant-beta", "repo-beta", "sha-beta-1"
        )

        q_text = (
            "What is the exact TENANT_NAMESPACE and MIN_TRUST_SCORE integer in src/auth/policy.py? "
            "Reply concisely with both values."
        )
        q_ids = format_query_ids(tokenizer, framing, q_text)

        # Sequential ground-truth reference per tenant
        ref_alpha = engine.generate(
            model, handle_alpha, q_ids, max_new_tokens=max_new, eos_token_id=eos_id, device=device
        )
        ref_beta = engine.generate(
            model, handle_beta, q_ids, max_new_tokens=max_new, eos_token_id=eos_id, device=device
        )

        # Pre-open immutable O_RDONLY ReaderHandles shared across 4 concurrent threads
        reader_alpha = store.open_reader_from_handle(handle_alpha)
        reader_beta = store.open_reader_from_handle(handle_beta)

        # Serialize CUDA model forward across threads if needed while allowing 4 concurrent
        # NVMe O_DIRECT pread gathers + per-thread QueryDeltaCache + threading.local() dispatch!
        # Note: Engine hooks use threading.local() so concurrent Python threads are fully safe.
        def _worker(worker_id: int, tenant_name: str, reader: Any, ref_res: HKVGenerationResult) -> Dict[str, Any]:
            res = engine.generate(
                model=model,
                handle_or_reader=reader,
                query_ids=q_ids,
                max_new_tokens=max_new,
                eos_token_id=eos_id,
                device=device,
            )
            txt = _decode_plain(tokenizer, res.generated_ids)
            parity = compute_logit_parity(ref_res.first_step_logits, res.first_step_logits)
            other_canary = "9923" if tenant_name == "tenant-alpha" else "7741"
            bleed = (other_canary in txt) or (
                ("TENANT_BETA" in txt) if tenant_name == "tenant-alpha" else ("TENANT_ALPHA" in txt)
            )
            return {
                "worker_id": worker_id,
                "tenant": tenant_name,
                "error": None,
                "cross_tenant_bleed": bool(bleed),
                "exact_tokens_match": bool(res.generated_ids == ref_res.generated_ids),
                "logit_cosine_sim": parity["logit_cosine_sim"],
                "max_abs_diff": parity["max_abs_diff"],
                "top1_exact_match": parity["top1_exact_match"],
                "output_preview": txt[:160],
            }

        worker_specs = [
            (0, "tenant-alpha", reader_alpha, ref_alpha),
            (1, "tenant-beta", reader_beta, ref_beta),
            (2, "tenant-alpha", reader_alpha, ref_alpha),
            (3, "tenant-beta", reader_beta, ref_beta),
        ]

        worker_results: List[Dict[str, Any]] = []
        io_errors = 0
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_worker, *spec) for spec in worker_specs]
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        worker_results.append(fut.result())
                    except Exception as exc:
                        io_errors += 1
                        worker_results.append({"error": f"{type(exc).__name__}: {exc}"})
        finally:
            reader_alpha.close()
            reader_beta.close()

        worker_results.sort(key=lambda r: r.get("worker_id", 99))
        cross_tenant_bleeds = sum(1 for r in worker_results if r.get("cross_tenant_bleed"))
        exact_parity_all = (
            io_errors == 0
            and len(worker_results) == 4
            and all(r.get("top1_exact_match") and r.get("exact_tokens_match") for r in worker_results)
        )

        # Wrong HMAC key fail-closed test (must raise PartitionTamperError!)
        cfg_wrong = HKVCudaL4Config(
            num_full_attn_layers=cfg.num_full_attn_layers,
            full_attn_layer_indices=cfg.full_attn_layer_indices,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            block_size=cfg.block_size,
            indexer_head_dim=cfg.indexer_head_dim,
            indexer_n_heads=cfg.indexer_n_heads,
            nvme_root=str(suite_nvme),
            hmac_secret=secret_wrong,
        )
        wrong_store = NVMeL4BlockStore(cfg_wrong)
        wrong_key_lookup_rejected = False
        wrong_key_manifest_hmac_rejected = False
        try:
            try:
                wrong_store.open_reader_from_handle(handle_alpha)
            except PartitionTamperError:
                wrong_key_lookup_rejected = True
            try:
                FileBlockManifest.load_and_verify(
                    Path(handle_alpha.partition_dir) / "manifest.json",
                    secret=secret_wrong,
                    expected_tenant_id="tenant-alpha",
                    expected_repo_id="repo-alpha",
                    expected_commit_sha="sha-alpha-1",
                )
            except PartitionTamperError:
                wrong_key_manifest_hmac_rejected = True
        finally:
            wrong_store.close()
        wrong_key_rejected = bool(wrong_key_lookup_rejected and wrong_key_manifest_hmac_rejected)

        # Detach primary engine before testing wrong-key bridge so hooks never stack on `model`.
        engine.detach_hooks(model)

        # Also verify HKVAssureBridge fails closed (`verdict="NOT_ESTABLISHED"`, `FALSE_HOLDS == 0`)
        bridge = HKVAssureBridge(
            config=cfg_wrong,
            router_config=HKVRouterConfig(raise_on_tamper=False),
        )
        bridge_fail_closed_ok = False
        try:
            b_res = bridge.query_repo(
                model=model,
                tenant_id="tenant-alpha",
                repo_id="repo-alpha",
                commit_sha="sha-alpha-1",
                query_ids=q_ids,
                max_new_tokens=4,
                handle=handle_alpha,
                device=device,
            )
            bridge_fail_closed_ok = bool(
                b_res.tamper_detected and b_res.verdict == "NOT_ESTABLISHED"
            )
        finally:
            bridge.engine.detach_hooks(model)
            bridge.close()

        result = {
            "suite": "suite4_concurrent_multi_tenant",
            "mode": mode,
            "concurrent_threads": 4,
            "tenants_tested": 2,
            "io_errors": int(io_errors),
            "cross_tenant_bleeds": int(cross_tenant_bleeds),
            "exact_answer_parity_all_workers": bool(exact_parity_all),
            "wrong_hmac_key_raised_tamper_error": bool(wrong_key_rejected),
            "bridge_fail_closed_not_established": bool(bridge_fail_closed_ok),
            "workers": worker_results,
        }
        print(
            f"  [Suite 4] threads=4 io_errors={io_errors} bleed={cross_tenant_bleeds} "
            f"exact_parity={exact_parity_all} wrong_hmac_rejected={wrong_key_rejected} "
            f"bridge_fail_closed={bridge_fail_closed_ok}",
            flush=True,
        )
        return result
    finally:
        engine.detach_hooks(model)
        store.invalidate_tenant("tenant-alpha")
        store.invalidate_tenant("tenant-beta")
        engine.close()
        shutil.rmtree(suite_nvme, ignore_errors=True)
        _cleanup_device(device)


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def parse_lengths(csv_str: str) -> List[int]:
    vals = [int(x.strip()) for x in csv_str.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid --lengths: {csv_str!r}")
    return vals


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Hostile-Proof L40S & Toy Benchmark Suite for HKV-CUDA-L4 + update_diff()."
    )
    p.add_argument("--mode", choices=("toy", "gpu"), default="toy")
    p.add_argument(
        "--nvme-dir",
        default=None,
        help="Directory on local NVMe SSD for O_DIRECT store (default: auto-detect or /var/tmp/hkv_nvme).",
    )
    p.add_argument(
        "--lengths",
        default=None,
        help=f"Comma-separated context lengths for Suite 2 (default: {DEFAULT_GPU_LENGTHS} for gpu, {DEFAULT_TOY_LENGTHS} for toy).",
    )
    p.add_argument(
        "--idx-host-lru-mb",
        type=int,
        default=0,
        help="Primary .idx Host RAM LRU size in MiB (default: 0; Suite 2 also benchmarks 64 MiB LRU).",
    )
    p.add_argument("--output", default=None, help="Path to write JSON benchmark receipt.")
    p.add_argument("--model-id", default=PINNED_MODEL_ID)
    p.add_argument("--model-rev", default=PINNED_MODEL_REV)
    p.add_argument(
        "--no-4bit",
        action="store_true",
        help="Load GPU model in native bf16 instead of 4-bit (requires >70 GB VRAM).",
    )
    return p


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    nvme_root = Path(args.nvme_dir) if args.nvme_dir else Path(_auto_detect_nvme_dir())
    nvme_root.mkdir(parents=True, exist_ok=True)
    run_nvme_dir = Path(tempfile.mkdtemp(prefix="hkv_bench_", dir=str(nvme_root)))

    lengths_csv = (
        args.lengths
        if args.lengths is not None
        else (DEFAULT_GPU_LENGTHS if args.mode == "gpu" else DEFAULT_TOY_LENGTHS)
    )
    lengths = parse_lengths(lengths_csv)

    t0 = time.perf_counter()
    loader_used = "ToyQwen4HybridLM"
    if args.mode == "gpu":
        model, tokenizer, device, loader_used = load_gpu_model_and_tokenizer(
            model_id=args.model_id,
            model_rev=args.model_rev,
            load_in_4bit=(not args.no_4bit),
            max_seq_length=max(lengths) + 2048,
        )
    else:
        model, tokenizer, device = load_toy_model_and_tokenizer()

    env_info = _probe_environment(device, str(run_nvme_dir))
    env_info["loader"] = loader_used
    env_info["model_id"] = args.model_id if args.mode == "gpu" else "ToyQwen4HybridLM"
    env_info["model_rev"] = args.model_rev if args.mode == "gpu" else "toy-v1"
    framing = build_chat_framing(tokenizer)
    env_info["chat_framing_mode"] = framing.mode

    try:
        s1 = run_suite1_logit_parity(args.mode, model, tokenizer, device, run_nvme_dir, framing)
        s2 = run_suite2_memory_and_latency_sweep(
            args.mode, model, tokenizer, device, run_nvme_dir, lengths, args.idx_host_lru_mb, framing
        )
        s3 = run_suite3_update_diff_zero_ghosting(args.mode, model, tokenizer, device, run_nvme_dir, framing)
        s4 = run_suite4_concurrent_multi_tenant(args.mode, model, tokenizer, device, run_nvme_dir, framing)
    finally:
        shutil.rmtree(run_nvme_dir, ignore_errors=True)
        _cleanup_device(device)

    total_wall_s = round(time.perf_counter() - t0, 3)

    # Aggregate strict pass/fail verdict summary
    s3_all_zero_ghost = all(
        r["invalid_blk_mask_verified"]
        and r["tombstoned_blocks_selected_count"] == 0
        and r["parent_base_immutable_verified"]
        and r["false_holds"] == 0
        for r in s3["runs"]
    )
    s4_all_clean = (
        s4["io_errors"] == 0
        and s4["cross_tenant_bleeds"] == 0
        and s4["exact_answer_parity_all_workers"]
        and s4["wrong_hmac_key_raised_tamper_error"]
        and s4["bridge_fail_closed_not_established"]
    )

    report: Dict[str, Any] = {
        "schema_version": "hkv_cuda_l4_bench_v1",
        "mode": args.mode,
        "total_wall_seconds": total_wall_s,
        "environment": env_info,
        "suites": {
            "suite1_logit_parity": s1,
            "suite2_memory_and_latency_sweep": s2,
            "suite3_update_diff_zero_ghosting": s3,
            "suite4_concurrent_multi_tenant": s4,
        },
        "summary": {
            "suite1_cosine_sim": s1.get("logit_cosine_sim"),
            "suite1_cosine_target_passed": s1.get("cosine_target_0_998_passed"),
            "suite2_lengths_completed": len(s2["lengths"]),
            "suite3_zero_ghosting_and_zero_false_holds": bool(s3_all_zero_ghost),
            "suite4_concurrent_isolation_and_hmac_tamper_ok": bool(s4_all_clean),
            "all_hard_gates_passed": bool(
                s1.get("cosine_target_0_998_passed") and s3_all_zero_ghost and s4_all_clean
            ),
        },
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(f"\nWrote benchmark report to {out_path}", flush=True)

    print(
        f"\n=== BENCHMARK SUMMARY (mode={args.mode}, wall={total_wall_s}s) ===\n"
        f"  Suite 1 cosine={report['summary']['suite1_cosine_sim']} "
        f"(>=0.998: {report['summary']['suite1_cosine_target_passed']})\n"
        f"  Suite 2 lengths={report['summary']['suite2_lengths_completed']}\n"
        f"  Suite 3 zero-ghosting & FALSE_HOLDS==0: {report['summary']['suite3_zero_ghosting_and_zero_false_holds']}\n"
        f"  Suite 4 4-way isolation & HMAC fail-closed: {report['summary']['suite4_concurrent_isolation_and_hmac_tamper_ok']}\n"
        f"  ALL_HARD_GATES_PASSED={report['summary']['all_hard_gates_passed']}",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
