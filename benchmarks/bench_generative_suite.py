#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Comprehensive End-to-End Generative Parity & Multi-Domain Benchmark Suite (Hybrid CLS-v2 v0.4.0).

Compares three baselines head-to-head using real greedy token generation:
  1. `full_kv`      — Exact Full O(L) KV-Cache (chunked prefill + incremental decode; honest OOM reporting)
  2. `cls_v2`       — Hybrid CLS-v2 (32 MiB fixed O(1) register, chunk_size=1024, ttt_steps=1, exact BPE offsets)
  3. `zero_context` — No-context lower bound (0 B)

Across 4 generative suites:
  - Suite A (`ruler_niah`):             MK-NIAH (10%/50%/90%) + Multi-Hop Variable Tracking across L
  - Suite B (`code_qa`):                Multi-file Python/Rust Q&A, 1-char logic-flip parity & fail-closed SPILL
  - Suite C (`document_qa`):            Long English legal/financial contract (DocumentSalienceExtractor) + update_diff()
  - Suite D (`throughput_and_latency`): Kernel detection (causal_conv1d / flash_attn), post-warmup tok/s,
                                        materialize_session / update_diff ms, CUDA-synced p50/p95 ms, peak VRAM.

Usage:
  # Fast CPU verification (< 30s):
  python3 benchmarks/bench_generative_suite.py --mode dry-run

  # Live 48 GB L40S GPU run on pinned Qwen4-35B-A3B-TableFree:
  python3 benchmarks/bench_generative_suite.py --mode gpu \
      --lengths 4096,16384,32768,65536 \
      --output benchmarks/results/v040_generative_suite_l40s.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _cand in (_REPO_ROOT, _THIS_DIR):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from hybrid_cls_v2 import (  # noqa: E402
    CLSV2Config,
    CLSV2Engine,
    DocumentSalienceExtractor,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    SiteTableExtractor,
    enforce_fp32_routers,
    measure_physical_tensor_bytes,
    model_forward,
)
from hybrid_cls_v2.hippocampus import (  # noqa: E402
    _clone_cache_obj,
    _measure_cache_obj_bytes,
)
from benchmarks.reproduce_o1_kvcache import (  # noqa: E402
    ByteTokenizer,
    PINNED_MODEL_ID,
    PINNED_MODEL_REV,
    _build_piece_aligned_offsets,
    _encode_with_offsets,
    _make_service_module,
)

DEFAULT_BUDGET_BYTES = 32 * 1024 * 1024
DEFAULT_GPU_LENGTHS = (4096, 16384, 32768, 65536)
DEFAULT_DRY_RUN_LENGTHS = (4096, 8192)
ALL_SUITES = (
    "ruler_niah",
    "code_qa",
    "document_qa",
    "throughput_and_latency",
    "intrinsic_zero_regex",
    "neocortex_ablation",
)


# ---------------------------------------------------------------------------
# Low-level CUDA / Kernel / Timing Helpers
# ---------------------------------------------------------------------------


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_bytes(device: torch.device) -> int:
    if device.type == "cuda":
        torch.cuda.synchronize()
        return int(torch.cuda.max_memory_allocated())
    return 0


def _cleanup_device(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = min(len(xs) - 1, lo + 1)
    frac = k - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _probe_optional_package(module_name: str) -> Dict[str, Any]:
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, "__version__", "installed")
        return {"available": True, "version": str(ver), "error": None}
    except Exception as exc:
        return {"available": False, "version": None, "error": f"{type(exc).__name__}: {exc}"[:160]}


def detect_kernel_and_hardware_telemetry(device: torch.device) -> Dict[str, Any]:
    """Explicitly detect compiled causal_conv1d / flash_attn kernels and device capabilities."""
    causal_conv1d_info = _probe_optional_package("causal_conv1d")
    flash_attn_info = _probe_optional_package("flash_attn")
    fla_info = _probe_optional_package("fla")

    hw: Dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "device_type": device.type,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(getattr(torch.version, "cuda", None)),
        "gpu_name": None,
        "gpu_total_vram_bytes": 0,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        hw["gpu_name"] = str(props.name)
        hw["gpu_total_vram_bytes"] = int(props.total_memory)

    return {
        "hardware": hw,
        "kernels": {
            "causal_conv1d": causal_conv1d_info,
            "flash_attn": flash_attn_info,
            "fla": fla_info,
            "compiled_fast_kernels_active": bool(
                causal_conv1d_info["available"] and flash_attn_info["available"]
            ),
        },
    }


# ---------------------------------------------------------------------------
# Tokenizer, Exact BPE Offset Alignment & Chat Framing (enable_thinking=False)
# ---------------------------------------------------------------------------


def encode_with_exact_offsets(
    tokenizer: Any,
    text: str,
) -> Tuple[List[int], Optional[List[Tuple[int, int]]], str]:
    """Encode `text` with guaranteed exact BPE char->token offset_mapping (piece_align fallback)."""
    ids, offs, mode = _encode_with_offsets(tokenizer, text)
    if not isinstance(tokenizer, ByteTokenizer) and (offs is None or len(offs) != len(ids)):
        offs = _build_piece_aligned_offsets(tokenizer, text, ids)
        mode = "piece_align"
    return ids, offs, mode


def _encode_plain(tokenizer: Any, text: str) -> List[int]:
    try:
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    except TypeError:
        return [int(x) for x in tokenizer.encode(text)]


def _decode_plain(tokenizer: Any, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
    try:
        return str(tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens))
    except TypeError:
        return str(tokenizer.decode(list(ids)))


@dataclass(frozen=True)
class ChatFraming:
    """User-prefix / assistant-suffix strings rendered with `enable_thinking=False`."""

    user_prefix: str
    assistant_suffix: str
    mode: str
    enable_thinking_disabled: bool


def build_chat_framing(tokenizer: Any) -> ChatFraming:
    """Build deterministic chat turn framing with `enable_thinking=False` when supported."""
    if isinstance(tokenizer, ByteTokenizer):
        return ChatFraming(
            user_prefix="",
            assistant_suffix="\nAnswer: ",
            mode="direct_completion",
            enable_thinking_disabled=True,
        )

    sentinel = "__CLS_V2_BENCH_PROMPT_SENTINEL__"
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": sentinel}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if isinstance(rendered, str) and sentinel in rendered:
                prefix, suffix = rendered.split(sentinel, 1)
                return ChatFraming(
                    user_prefix=prefix,
                    assistant_suffix=suffix,
                    mode="chat_template_enable_thinking_false",
                    enable_thinking_disabled=True,
                )
        except TypeError:
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": sentinel}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str) and sentinel in rendered:
                    prefix, suffix = rendered.split(sentinel, 1)
                    return ChatFraming(
                        user_prefix=prefix,
                        assistant_suffix=suffix,
                        mode="chat_template_default",
                        enable_thinking_disabled=True,
                    )
            except Exception:
                pass
        except Exception:
            pass

    return ChatFraming(
        user_prefix="",
        assistant_suffix="\nAnswer: ",
        mode="direct_completion_fallback",
        enable_thinking_disabled=True,
    )


def get_stop_token_ids(model: nn.Module, tokenizer: Any) -> Set[int]:
    """Collect EOS / turn-end stop token IDs for HF tokenizers (empty for ByteTokenizer)."""
    if isinstance(tokenizer, ByteTokenizer):
        return set()
    stops: Set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(src, int) and src >= 0:
            stops.add(src)
        elif isinstance(src, (list, tuple, set)):
            for item in src:
                if isinstance(item, int) and item >= 0:
                    stops.add(item)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for special in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            try:
                tid = tokenizer.convert_tokens_to_ids(special)
                if isinstance(tid, int) and tid >= 0:
                    stops.add(tid)
            except Exception:
                pass
    return stops


def format_query_text(question: str, framing: ChatFraming, zero_context: bool = False) -> str:
    """Format a crisp, unambiguous short-answer prompt suffix (or standalone zero-context prompt)."""
    instruction = (
        f"\n\nQuestion: {question}\n"
        "Respond with ONLY the exact final answer and nothing else."
    )
    if zero_context:
        return f"{framing.user_prefix}{instruction.lstrip()}{framing.assistant_suffix}"
    return f"{instruction}{framing.assistant_suffix}"


def _trim_text_to_target_tokens(
    full_text: str,
    target_tokens: int,
    tokenizer: Any,
    required_markers: Sequence[str],
) -> Tuple[str, List[int], Optional[List[Tuple[int, int]]], str]:
    """Trim/validate `full_text` to exact `target_tokens` with consistent BPE offsets."""
    ids, offs, mode = encode_with_exact_offsets(tokenizer, full_text)
    if len(ids) > target_tokens:
        if offs is not None and len(offs) >= target_tokens:
            cut_char = max(1, int(offs[target_tokens - 1][1]))
            trimmed_text = full_text[:cut_char]
            ids = ids[:target_tokens]
            offs = offs[:target_tokens]
        else:
            ids = ids[:target_tokens]
            trimmed_text = _decode_plain(tokenizer, ids, skip_special_tokens=False)
            offs = None
    else:
        trimmed_text = full_text

    for marker in required_markers:
        if marker not in trimmed_text:
            raise AssertionError(
                f"Required marker {marker!r} missing after trimming to {target_tokens} tokens."
            )
    return trimmed_text, ids, offs, mode


# ---------------------------------------------------------------------------
# Answer Normalization & Transparent Exact-Match Grader
# ---------------------------------------------------------------------------


def normalize_and_match_answer(
    raw_output: str,
    expected: str,
    answer_type: str = "exact_id",
) -> Tuple[bool, str]:
    """Grade generated short answer strictly and transparently."""
    cleaned = raw_output.strip()
    # Strip any residual thinking tags if a model emits empty tags
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    first_line = lines[0] if lines else ""
    first_line = re.sub(r"^(?:Answer|Final Answer|Output)\s*:\s*", "", first_line, flags=re.IGNORECASE)
    norm = first_line.strip().strip("`\"'").rstrip(".;:,")

    exp_norm = expected.strip().strip("`\"'")

    if answer_type in ("boolean", "yes_no"):
        m_tok = re.match(r"^(true|false|yes|no)\b", norm, flags=re.IGNORECASE)
        extracted = m_tok.group(1).lower() if m_tok else norm.lower()
        return extracted == exp_norm.lower(), extracted

    if answer_type == "number":
        m_num = re.search(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", norm)
        extracted = m_num.group(0).replace(",", "") if m_num else norm
        return extracted == exp_norm.replace(",", ""), extracted

    if answer_type == "currency":
        m_cur = re.search(r"\$?\s*[0-9][0-9,]*(?:\.[0-9]+)?", norm)
        extracted = re.sub(r"\s+", "", m_cur.group(0)) if m_cur else norm
        exp_digits = exp_norm.lstrip("$").replace(",", "")
        ext_digits = extracted.lstrip("$").replace(",", "")
        return (extracted == exp_norm) or (ext_digits == exp_digits and len(exp_digits) > 0), extracted

    # exact_id / exact_string / date
    if norm == exp_norm:
        return True, norm
    # Accept exact token-boundary occurrence on the single answer line (e.g., "`CTR-8841-992B`")
    pat = r"(?<![A-Za-z0-9_-])" + re.escape(exp_norm) + r"(?![A-Za-z0-9_-])"
    if re.search(pat, first_line):
        return True, exp_norm
    return False, norm


def kl_divergence_nats(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    """Compute exact next-token KL(P_full || P_cls) in nats."""
    if logits_p.numel() == 0 or logits_q.numel() == 0:
        return float("nan")
    log_p = F.log_softmax(logits_p.float(), dim=-1)
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    p = log_p.exp()
    kl = float((p * (log_p - log_q)).sum().item())
    if not math.isfinite(kl):
        return float("nan")
    return max(0.0, kl)


# ---------------------------------------------------------------------------
# Model Loader (CPU dry-run + 48 GB L40S GPU with dynamic max_seq_length)
# ---------------------------------------------------------------------------


def load_gpu_model_for_suite(
    model_id: str,
    model_revision: Optional[str],
    checkpoint: Optional[str],
    load_in_4bit: bool,
    max_seq_length: int,
) -> Tuple[nn.Module, Any, str]:
    """Load HF/Unsloth causal LM onto CUDA with `max_seq_length` sized for the full sweep."""
    if not torch.cuda.is_available():
        raise RuntimeError("--mode gpu requires a CUDA GPU.")
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

    model_src = checkpoint if checkpoint else model_id
    is_local_adapter = bool(
        checkpoint
        and (Path(model_src) / "adapter_config.json").is_file()
        and not (Path(model_src) / "config.json").is_file()
    )

    model: Optional[nn.Module] = None
    tokenizer: Any = None
    resolved_label = (
        checkpoint
        if checkpoint
        else (f"{model_id}@{model_revision[:12]}" if model_revision else model_id)
    )

    try:
        from unsloth import FastLanguageModel  # type: ignore

        load_kwargs: Dict[str, Any] = {
            "model_name": model_id if is_local_adapter else model_src,
            "max_seq_length": max(8192, int(max_seq_length)),
            "dtype": torch.bfloat16,
            "load_in_4bit": load_in_4bit,
            "trust_remote_code": True,
        }
        if (not checkpoint or is_local_adapter) and model_revision:
            load_kwargs["revision"] = model_revision

        base_model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
        if is_local_adapter:
            from peft import PeftModel  # type: ignore

            model = PeftModel.from_pretrained(base_model, model_src)
            rev_tag = f"@{model_revision[:12]}" if model_revision else ""
            resolved_label = f"{model_id}{rev_tag}+adapter({checkpoint})"
        else:
            model = base_model
    except ImportError:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        tok_src = model_id if is_local_adapter else model_src
        tok_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if (not checkpoint or is_local_adapter) and model_revision:
            tok_kwargs["revision"] = model_revision
        tokenizer = AutoTokenizer.from_pretrained(tok_src, **tok_kwargs)

        mdl_kwargs: Dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
            "trust_remote_code": True,
        }
        if (not checkpoint or is_local_adapter) and model_revision:
            mdl_kwargs["revision"] = model_revision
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
        base_model = AutoModelForCausalLM.from_pretrained(tok_src, **mdl_kwargs)
        if is_local_adapter:
            from peft import PeftModel  # type: ignore

            model = PeftModel.from_pretrained(base_model, model_src)
        else:
            model = base_model

    assert model is not None
    if hasattr(tokenizer, "tokenizer") and not hasattr(tokenizer, "encode"):
        tokenizer = tokenizer.tokenizer

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()

    enforce_fp32_routers(model, strict=False)
    model.eval()
    return model, tokenizer, resolved_label


# ---------------------------------------------------------------------------
# Incremental Greedy Generation Engines (full_kv, cls_v2, zero_context)
# ---------------------------------------------------------------------------


@dataclass
class GenerationOutput:
    generated_ids: List[int]
    decoded_text: str
    first_logits: torch.Tensor
    latency_ms: float
    decode_steps: int
    escalated: bool = False
    spill_reason: str = "ok"


@dataclass
class FullKVPrefillResult:
    ok: bool
    base_kv_cpu: Any
    context_len: int
    prefill_ms: float
    kv_bytes: int
    peak_vram_bytes: int
    oom: bool = False
    error: Optional[str] = None


def _forward_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    past_kv: Any,
    pos_offset: int,
    use_cache: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, Any]:
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, new_kv, _ = model_forward(
                model,
                input_ids,
                past_kv=past_kv,
                pos_offset=pos_offset,
                use_cache=use_cache,
                return_hidden=False,
            )
    else:
        logits, new_kv, _ = model_forward(
            model,
            input_ids,
            past_kv=past_kv,
            pos_offset=pos_offset,
            use_cache=use_cache,
            return_hidden=False,
        )
    return logits, new_kv


@torch.no_grad()
def prefill_full_kv_chunked(
    model: nn.Module,
    context_ids: torch.Tensor,
    chunk_size: int = 1024,
) -> FullKVPrefillResult:
    """Chunked exact Full O(L) KV-cache prefill avoiding [1, L, V] logits OOM.

    Snapshots the exact KV cache to CPU after measuring GPU VRAM/bytes so multiple
    probes over the same context do not double persistent GPU VRAM.
    """
    device = context_ids.device
    seq_len = int(context_ids.shape[1])
    _cleanup_device(device)
    _reset_peak_vram(device)
    _sync_if_cuda(device)
    t0 = time.perf_counter()

    past_kv: Any = None
    pos = 0
    step_c = max(64, int(chunk_size))
    try:
        while pos < seq_len:
            end = min(seq_len, pos + step_c)
            chunk = context_ids[:, pos:end]
            logits, past_kv = _forward_step(
                model,
                chunk,
                past_kv=past_kv,
                pos_offset=pos,
                use_cache=True,
                device=device,
            )
            del logits
            pos = end
        _sync_if_cuda(device)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram = _peak_vram_bytes(device)
        kv_bytes = _measure_cache_obj_bytes(past_kv) if past_kv is not None else 0
        base_kv_cpu = (
            _clone_cache_obj(past_kv, device=torch.device("cpu")) if past_kv is not None else None
        )
        del past_kv
        _cleanup_device(device)
        return FullKVPrefillResult(
            ok=True,
            base_kv_cpu=base_kv_cpu,
            context_len=seq_len,
            prefill_ms=prefill_ms,
            kv_bytes=kv_bytes,
            peak_vram_bytes=peak_vram,
            oom=False,
            error=None,
        )
    except Exception as exc:
        del past_kv
        _cleanup_device(device)
        return FullKVPrefillResult(
            ok=False,
            base_kv_cpu=None,
            context_len=seq_len,
            prefill_ms=0.0,
            kv_bytes=0,
            peak_vram_bytes=_peak_vram_bytes(device),
            oom=_is_oom_error(exc),
            error=f"{type(exc).__name__}: {exc}"[:240],
        )


def _log_progress(msg: str) -> None:
    print(f"[bench_generative_suite] {msg}", file=sys.stderr, flush=True)


@torch.no_grad()
def extend_full_kv_chunked(
    model: nn.Module,
    base_prefill: FullKVPrefillResult,
    extra_ids: torch.Tensor,
    chunk_size: int = 1024,
) -> FullKVPrefillResult:
    """Incrementally extend an existing Full O(L) KV-cache snapshot with `extra_ids`."""
    if not base_prefill.ok or base_prefill.base_kv_cpu is None:
        return FullKVPrefillResult(
            ok=False,
            base_kv_cpu=None,
            context_len=base_prefill.context_len + int(extra_ids.shape[1]),
            prefill_ms=0.0,
            kv_bytes=0,
            peak_vram_bytes=0,
            oom=base_prefill.oom,
            error=base_prefill.error,
        )
    device = extra_ids.device
    extra_len = int(extra_ids.shape[1])
    _cleanup_device(device)
    _reset_peak_vram(device)
    past_kv = _clone_cache_obj(base_prefill.base_kv_cpu, device=device)
    _sync_if_cuda(device)
    t0 = time.perf_counter()
    pos = 0
    step_c = max(64, int(chunk_size))
    try:
        while pos < extra_len:
            end = min(extra_len, pos + step_c)
            chunk = extra_ids[:, pos:end]
            logits, past_kv = _forward_step(
                model,
                chunk,
                past_kv=past_kv,
                pos_offset=base_prefill.context_len + pos,
                use_cache=True,
                device=device,
            )
            del logits
            pos = end
        _sync_if_cuda(device)
        ext_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram = _peak_vram_bytes(device)
        kv_bytes = _measure_cache_obj_bytes(past_kv) if past_kv is not None else 0
        ext_kv_cpu = (
            _clone_cache_obj(past_kv, device=torch.device("cpu")) if past_kv is not None else None
        )
        del past_kv
        _cleanup_device(device)
        return FullKVPrefillResult(
            ok=True,
            base_kv_cpu=ext_kv_cpu,
            context_len=base_prefill.context_len + extra_len,
            prefill_ms=base_prefill.prefill_ms + ext_ms,
            kv_bytes=kv_bytes,
            peak_vram_bytes=max(base_prefill.peak_vram_bytes, peak_vram),
            oom=False,
            error=None,
        )
    except Exception as exc:
        del past_kv
        _cleanup_device(device)
        return FullKVPrefillResult(
            ok=False,
            base_kv_cpu=None,
            context_len=base_prefill.context_len + extra_len,
            prefill_ms=0.0,
            kv_bytes=0,
            peak_vram_bytes=_peak_vram_bytes(device),
            oom=_is_oom_error(exc),
            error=f"{type(exc).__name__}: {exc}"[:240],
        )


@torch.no_grad()
def _greedy_decode_loop(
    model: nn.Module,
    tokenizer: Any,
    query_ids: torch.Tensor,
    initial_past_kv: Any,
    initial_pos_offset: int,
    max_new_tokens: int,
    stop_ids: Set[int],
) -> GenerationOutput:
    """Shared incremental past_kv greedy decoding loop (step 0: query_ids, steps 1..N-1: 1 token).

    Works identically with:
      - `Qwen4HybridMiniModel` (list of `(K, V)` tuples + `pos_offset`)
      - HuggingFace `DynamicCache` / `HybridCache` / `Qwen3_5DynamicCache` (`use_cache=True`)
      - Fallback models returning `past_kv=None`
    """
    device = query_ids.device
    steps_budget = max(1, int(max_new_tokens))
    generated: List[int] = []
    first_logits = torch.empty(0)

    past_kv = initial_past_kv
    pos_offset = int(initial_pos_offset)
    cur_fallback_ids = query_ids

    _sync_if_cuda(device)
    t0 = time.perf_counter()

    for step in range(steps_budget):
        if step == 0:
            step_in = query_ids
            logits, next_kv = _forward_step(
                model,
                step_in,
                past_kv=past_kv,
                pos_offset=pos_offset,
                use_cache=True,
                device=device,
            )
            pos_offset += int(query_ids.shape[1])
        else:
            if next_kv is not None:
                step_in = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)
                logits, next_kv = _forward_step(
                    model,
                    step_in,
                    past_kv=next_kv,
                    pos_offset=pos_offset,
                    use_cache=True,
                    device=device,
                )
                pos_offset += 1
            else:
                cur_fallback_ids = torch.cat(
                    [cur_fallback_ids, torch.tensor([[generated[-1]]], dtype=torch.long, device=device)],
                    dim=1,
                )
                logits, next_kv = _forward_step(
                    model,
                    cur_fallback_ids,
                    past_kv=None,
                    pos_offset=0,
                    use_cache=False,
                    device=device,
                )

        next_logits = logits[0, -1, :].float()
        if step == 0:
            first_logits = next_logits.detach().cpu()
        nxt = int(next_logits.argmax().item())
        del logits

        if stop_ids and nxt in stop_ids:
            break
        generated.append(nxt)

    _sync_if_cuda(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    del next_kv

    decoded = _decode_plain(tokenizer, generated, skip_special_tokens=True)
    return GenerationOutput(
        generated_ids=generated,
        decoded_text=decoded,
        first_logits=first_logits,
        latency_ms=elapsed_ms,
        decode_steps=max(1, len(generated)),
    )


@torch.no_grad()
def greedy_generate_full_kv(
    model: nn.Module,
    tokenizer: Any,
    prefill_res: FullKVPrefillResult,
    query_ids: torch.Tensor,
    max_new_tokens: int,
    stop_ids: Set[int],
) -> GenerationOutput:
    """Run incremental greedy decode over a resident Full O(L) KV cache snapshot."""
    device = query_ids.device
    # Materialize prefilled KV onto device BEFORE timing (mirrors warm resident KV cache serving)
    resident_kv = (
        _clone_cache_obj(prefill_res.base_kv_cpu, device=device)
        if prefill_res.base_kv_cpu is not None
        else None
    )
    try:
        return _greedy_decode_loop(
            model=model,
            tokenizer=tokenizer,
            query_ids=query_ids,
            initial_past_kv=resident_kv,
            initial_pos_offset=prefill_res.context_len,
            max_new_tokens=max_new_tokens,
            stop_ids=stop_ids,
        )
    finally:
        del resident_kv


@torch.no_grad()
def greedy_generate_cls_v2(
    engine: CLSV2Engine,
    model: nn.Module,
    tokenizer: Any,
    session: Any,
    query_ids: torch.Tensor,
    query_symbols: Sequence[str],
    max_new_tokens: int,
    stop_ids: Set[int],
) -> GenerationOutput:
    """Run Hybrid CLS-v2 incremental greedy decoding from a materialized O(1) session.

    Step 0 materializes a fresh query-isolated `past_kv` from `session.hippocampus_kv`
    and feeds `query_ids` with `use_cache=True` under the Neocortex forward hooks.
    Steps `1..max_new_tokens-1` reuse the incremental `past_kv` under the SAME hooks.
    """
    device = query_ids.device
    spill = session.register.spill_summary(query_symbols=list(query_symbols))
    escalated = bool(
        spill.should_escalate_to_ol or spill.evicted_symbol_hit or spill.bloom_saturated
    )

    _sync_if_cuda(device)
    t_total0 = time.perf_counter()

    past_kv: Any = None
    pos_offset = 0
    if engine.config.session_cache_kv and session.hippocampus_token_count > 0:
        past_kv = session.hippocampus_kv.materialize_for_query(device=device)
        if past_kv is not None:
            pos_offset = int(session.hippocampus_token_count)

    with engine.neocortex.apply_adapters(model, session.neocortex_adapters, scale=1.0):
        out = _greedy_decode_loop(
            model=model,
            tokenizer=tokenizer,
            query_ids=query_ids,
            initial_past_kv=past_kv,
            initial_pos_offset=pos_offset,
            max_new_tokens=max_new_tokens,
            stop_ids=stop_ids,
        )

    _sync_if_cuda(device)
    out.latency_ms = (time.perf_counter() - t_total0) * 1000.0
    session.query_count += 1
    out.escalated = escalated
    out.spill_reason = str(spill.status)
    return out


@torch.no_grad()
def greedy_generate_zero_context(
    model: nn.Module,
    tokenizer: Any,
    query_ids: torch.Tensor,
    max_new_tokens: int,
    stop_ids: Set[int],
) -> GenerationOutput:
    """Run no-context lower bound (0 B context)."""
    return _greedy_decode_loop(
        model=model,
        tokenizer=tokenizer,
        query_ids=query_ids,
        initial_past_kv=None,
        initial_pos_offset=0,
        max_new_tokens=max_new_tokens,
        stop_ids=stop_ids,
    )


# ---------------------------------------------------------------------------
# Suite A — RULER-Style Retrieval & Multi-Hop Tracking (`ruler_niah`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QAProbe:
    probe_id: str
    category: str
    depth_frac: float
    symbol: str
    question: str
    expected: str
    answer_type: str  # "exact_id" | "boolean" | "yes_no" | "number" | "currency"


def _det_code(tag: str, prefix: str) -> str:
    h = hashlib.sha256(tag.encode("utf-8")).hexdigest().upper()
    return f"{prefix}-{h[:4]}-{h[4:8]}-{h[8:12]}"


def _make_neutral_prose_paragraph(idx: int) -> str:
    """Generate clean, realistic English operational essay prose (no IDs/dates/negation clauses)."""
    topics = (
        "distributed telemetry pipelines and observability dashboards",
        "regional deployment topology and release coordination schedules",
        "storage tiering practices for archival engineering logs",
        "capacity planning across multi-zone compute clusters",
        "routine documentation reviews and onboarding handbook updates",
        "automated build artifact cataloging and dependency auditing",
    )
    topic = topics[idx % len(topics)]
    return (
        f"In operational note {idx + 1}, engineering teams continue to refine {topic} "
        "so that service owners maintain clear visibility into routine workload behavior. "
        "Weekly synchronization sessions review service health charts, backlog priorities, "
        "and cross-team handoff notes across every operating region.\n"
    )


def build_ruler_niah_context(
    target_tokens: int,
    tokenizer: Any,
    seed: int,
    user_prefix: str = "",
) -> Tuple[str, List[int], Optional[List[Tuple[int, int]]], str, List[QAProbe]]:
    """Build RULER-style MK-NIAH (10%/50%/90%) + 3-Hop Variable Tracking context."""
    k10 = _det_code(f"mk10-{target_tokens}-{seed}", "MK")
    k50 = _det_code(f"mk50-{target_tokens}-{seed}", "MK")
    k90 = _det_code(f"mk90-{target_tokens}-{seed}", "MK")
    hop_final = _det_code(f"hop-{target_tokens}-{seed}", "VAL")

    planted_lines = [
        (0.10, f"Vault Record Alpha: The passkey for KEY-ALPHA-10 is {k10}.\n"),
        (0.22, "Variable Link One: VAR-ALPHA-1 points directly to VAR-BETA-2.\n"),
        (0.48, f"Vault Record Beta: The passkey for KEY-BETA-50 is {k50}.\n"),
        (0.58, "Variable Link Two: VAR-BETA-2 points directly to VAR-GAMMA-3.\n"),
        (0.76, f"Variable Link Three: VAR-GAMMA-3 has the exact value {hop_final}.\n"),
        (0.86, f"Vault Record Gamma: The passkey for KEY-GAMMA-90 is {k90}.\n"),
    ]

    probes = [
        QAProbe(
            probe_id="mk_niah_10",
            category="mk_niah",
            depth_frac=0.10,
            symbol=k10,
            question="What is the exact passkey for KEY-ALPHA-10?",
            expected=k10,
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="mk_niah_50",
            category="mk_niah",
            depth_frac=0.50,
            symbol=k50,
            question="What is the exact passkey for KEY-BETA-50?",
            expected=k50,
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="mk_niah_90",
            category="mk_niah",
            depth_frac=0.90,
            symbol=k90,
            question="What is the exact passkey for KEY-GAMMA-90?",
            expected=k90,
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="multihop_3hop",
            category="multihop_tracking",
            depth_frac=0.52,
            symbol=hop_final,
            question=(
                "Follow the variable chain starting from VAR-ALPHA-1 "
                "(VAR-ALPHA-1 -> VAR-BETA-2 -> VAR-GAMMA-3). What is the final value of VAR-ALPHA-1?"
            ),
            expected=hop_final,
            answer_type="exact_id",
        ),
    ]

    sample_para = _make_neutral_prose_paragraph(0)
    toks_per_para = max(1, len(_encode_plain(tokenizer, sample_para)))
    planted_toks = sum(len(_encode_plain(tokenizer, txt)) for _, txt in planted_lines)
    prefix_toks = len(_encode_plain(tokenizer, user_prefix)) if user_prefix else 0
    filler_budget = max(0, target_tokens - planted_toks - prefix_toks - 64)
    n_fit = filler_budget // toks_per_para

    insert_map: Dict[int, List[str]] = {}
    for frac, line in planted_lines:
        slot = max(0, min(n_fit, int(round(n_fit * frac))))
        insert_map.setdefault(slot, []).append(line)

    parts: List[str] = [user_prefix] if user_prefix else []
    for i in range(n_fit + 1):
        if i in insert_map:
            parts.extend(insert_map[i])
        if i < n_fit:
            parts.append(_make_neutral_prose_paragraph(i))

    full_text = "".join(parts)
    # Pad strictly after all planted probes so trimming to target_tokens only trims trailing filler
    extra = n_fit
    while len(_encode_plain(tokenizer, full_text)) < target_tokens:
        full_text += _make_neutral_prose_paragraph(extra)
        extra += 1

    markers = [k10, k50, k90, hop_final, "VAR-ALPHA-1", "VAR-BETA-2", "VAR-GAMMA-3"]
    trimmed_text, ids, offs, mode = _trim_text_to_target_tokens(
        full_text, target_tokens, tokenizer, markers
    )
    return trimmed_text, ids, offs, mode, probes


def run_suite_a_ruler_niah(
    model: nn.Module,
    tokenizer: Any,
    engine: CLSV2Engine,
    framing: ChatFraming,
    stop_ids: Set[int],
    lengths: Sequence[int],
    max_new_tokens: int,
    full_kv_max_length: Optional[int],
    device: torch.device,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Run Suite A: RULER-Style MK-NIAH + Multi-Hop Variable Tracking across lengths."""
    pure_intrinsic = getattr(engine.config, "salience_mode", "hybrid") == "intrinsic"
    doc_extractor = None if pure_intrinsic else DocumentSalienceExtractor()
    per_length: List[Dict[str, Any]] = []

    for L in lengths:
        ctx_text, ctx_ids_list, offs, offset_mode, probes = build_ruler_niah_context(
            target_tokens=int(L),
            tokenizer=tokenizer,
            seed=seed,
            user_prefix=framing.user_prefix,
        )
        ctx_ids = torch.tensor([ctx_ids_list], dtype=torch.long, device=device)

        # 1. Baseline 1: Full O(L) KV-Cache
        skip_full = full_kv_max_length is not None and int(L) > int(full_kv_max_length)
        if skip_full:
            full_pre = FullKVPrefillResult(
                ok=False,
                base_kv_cpu=None,
                context_len=int(ctx_ids.shape[1]),
                prefill_ms=0.0,
                kv_bytes=0,
                peak_vram_bytes=0,
                oom=False,
                error=f"skipped_above_full_kv_max_length={full_kv_max_length}",
            )
        else:
            full_pre = prefill_full_kv_chunked(
                model,
                ctx_ids,
                chunk_size=engine.config.chunk_size,
            )

        # 2. Baseline 2: Hybrid CLS-v2 (fixed O(1) register)
        _cleanup_device(device)
        _reset_peak_vram(device)
        _sync_if_cuda(device)
        t_cls0 = time.perf_counter()
        reg = engine.prefill(
            model,
            ctx_ids,
            source_text=ctx_text,
            site_table=None if doc_extractor is None else doc_extractor.extract(ctx_text),
            repo_id=f"suite-a-ruler-{L}",
            offset_mapping=offs,
        )
        sess = engine.materialize_session(model, reg, device=device)
        _sync_if_cuda(device)
        cls_prefill_plus_mat_ms = (time.perf_counter() - t_cls0) * 1000.0
        cls_peak_vram = _peak_vram_bytes(device)
        _cleanup_device(device)
        cls_steady_vram = _current_vram_bytes(device)

        # 3. Evaluate all probes head-to-head across all 3 baselines
        probe_rows: List[Dict[str, Any]] = []
        kl_vals: List[float] = []
        full_hits = 0
        cls_hits = 0
        zero_hits = 0
        agree_hits = 0
        escalations = 0

        for probe in probes:
            q_text = format_query_text(probe.question, framing, zero_context=False)
            q_ids = torch.tensor([_encode_plain(tokenizer, q_text)], dtype=torch.long, device=device)
            z_text = format_query_text(probe.question, framing, zero_context=True)
            z_ids = torch.tensor([_encode_plain(tokenizer, z_text)], dtype=torch.long, device=device)

            # Zero-context lower bound
            z_out = greedy_generate_zero_context(
                model, tokenizer, z_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
            )
            z_ok, z_norm = normalize_and_match_answer(
                z_out.decoded_text, probe.expected, probe.answer_type
            )
            if z_ok:
                zero_hits += 1

            # Hybrid CLS-v2
            c_out = greedy_generate_cls_v2(
                engine,
                model,
                tokenizer,
                sess,
                q_ids,
                query_symbols=[probe.symbol],
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
            )
            if c_out.escalated:
                escalations += 1
            c_ok, c_norm = normalize_and_match_answer(
                c_out.decoded_text, probe.expected, probe.answer_type
            )
            if c_ok:
                cls_hits += 1

            # Full O(L) KV-Cache
            f_row: Dict[str, Any] = {"available": False}
            kl_val: Optional[float] = None
            agreed: Optional[bool] = None
            if full_pre.ok:
                try:
                    f_out = greedy_generate_full_kv(
                        model, tokenizer, full_pre, q_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
                    )
                    f_ok, f_norm = normalize_and_match_answer(
                        f_out.decoded_text, probe.expected, probe.answer_type
                    )
                    if f_ok:
                        full_hits += 1
                    agreed = c_norm == f_norm
                    if agreed:
                        agree_hits += 1
                    kl_val = kl_divergence_nats(f_out.first_logits, c_out.first_logits)
                    if math.isfinite(kl_val):
                        kl_vals.append(kl_val)
                    f_row = {
                        "available": True,
                        "raw_output": f_out.decoded_text,
                        "normalized": f_norm,
                        "exact_match": f_ok,
                        "latency_ms": round(f_out.latency_ms, 3),
                    }
                except Exception as exc:
                    f_row = {
                        "available": False,
                        "oom": _is_oom_error(exc),
                        "error": f"{type(exc).__name__}: {exc}"[:160],
                    }

            probe_rows.append(
                {
                    "probe_id": probe.probe_id,
                    "category": probe.category,
                    "depth_frac": probe.depth_frac,
                    "expected": probe.expected,
                    "span_retained_in_hippocampus": reg.contains_text_span(
                        probe.expected, tokenizer=tokenizer
                    ),
                    "full_kv": f_row,
                    "cls_v2": {
                        "raw_output": c_out.decoded_text,
                        "normalized": c_norm,
                        "exact_match": c_ok,
                        "used_fallback_to_full_kv": False,
                        "escalated": c_out.escalated,
                        "spill_reason": c_out.spill_reason,
                        "latency_ms": round(c_out.latency_ms, 3),
                    },
                    "zero_context": {
                        "raw_output": z_out.decoded_text,
                        "normalized": z_norm,
                        "exact_match": z_ok,
                        "latency_ms": round(z_out.latency_ms, 3),
                    },
                    "cls_vs_full_agreed": agreed,
                    "next_token_kl_nats": (round(kl_val, 6) if (kl_val is not None and math.isfinite(kl_val)) else None),
                }
            )

        n_probes = max(1, len(probes))
        per_length.append(
            {
                "context_tokens": int(ctx_ids.shape[1]),
                "offset_mode": offset_mode,
                "num_probes": len(probes),
                "full_kv": {
                    "status": "OK" if full_pre.ok else ("OOM" if full_pre.oom else "SKIPPED_OR_ERR"),
                    "oom": full_pre.oom,
                    "error": full_pre.error,
                    "accuracy": (round(full_hits / n_probes, 4) if full_pre.ok else None),
                    "exact_matches": (full_hits if full_pre.ok else None),
                    "prefill_ms": round(full_pre.prefill_ms, 3),
                    "kv_cache_bytes": int(full_pre.kv_bytes),
                    "peak_vram_bytes": int(full_pre.peak_vram_bytes),
                },
                "cls_v2": {
                    "accuracy": round(cls_hits / n_probes, 4),
                    "exact_matches": cls_hits,
                    "escalations": escalations,
                    "prefill_plus_materialize_ms": round(cls_prefill_plus_mat_ms, 3),
                    "register_bytes": int(reg.exact_bytes()),
                    "physical_tensor_bytes": int(measure_physical_tensor_bytes(reg)),
                    "hippocampus_valid_tokens": int(reg.hippocampus.num_valid_tokens),
                    "peak_vram_bytes": int(cls_peak_vram),
                    "prefill_peak_vram_bytes": int(cls_peak_vram),
                    "serving_steady_vram_bytes": int(cls_steady_vram),
                },
                "zero_context": {
                    "accuracy": round(zero_hits / n_probes, 4),
                    "exact_matches": zero_hits,
                    "memory_bytes": 0,
                },
                "cls_vs_full_agreement": (round(agree_hits / n_probes, 4) if full_pre.ok else None),
                "mean_next_token_kl_nats": (round(statistics.mean(kl_vals), 6) if kl_vals else None),
                "probes": probe_rows,
            }
        )
        del sess, reg, full_pre
        _cleanup_device(device)

    reg_bytes_set = {row["cls_v2"]["register_bytes"] for row in per_length}
    return {
        "suite": "ruler_niah",
        "salience_mode": "intrinsic" if pure_intrinsic else "hybrid",
        "zero_regex_enforced": pure_intrinsic,
        "lengths_tested": [int(L) for L in lengths],
        "register_bytes_strictly_o1_flat": len(reg_bytes_set) <= 1,
        "results_by_length": per_length,
    }


# ---------------------------------------------------------------------------
# Suite B — Multi-File Code Q&A & Deep 1-Char Logic-Flip Generation (`code_qa`)
# ---------------------------------------------------------------------------


def build_code_qa_repo(
    target_tokens: int,
    tokenizer: Any,
    seed: int,
    flip_defect: bool,
    user_prefix: str = "",
) -> Tuple[str, List[int], Optional[List[Tuple[int, int]]], str, List[QAProbe]]:
    """Build multi-file Python/Rust repo with 1-char logic-flip boundaries at 10%/50%/90%."""
    rate_key = "rk_live_" + hashlib.sha256(f"rk-{target_tokens}-{seed}".encode("utf-8")).hexdigest()[:16]

    access_clean = (
        "# FILE: auth/access_gate.py\n"
        "def verify_access_10(score: int) -> bool:\n"
        "    if score >= 80:\n"
        "        return True\n"
        "    return False\n\n"
    )
    access_defect = (
        "# FILE: auth/access_gate.py\n"
        "def verify_access_10(score: int) -> bool:\n"
        "    if score > 80:\n"
        "        return True\n"
        "    return False\n\n"
    )

    mfa_clean = (
        "# FILE: auth/admin_mfa.py\n"
        "def require_admin_auth_50(is_admin: bool, mfa_ok: bool) -> bool:\n"
        "    if is_admin and not mfa_ok:\n"
        "        return False\n"
        "    return True\n\n"
    )
    mfa_defect = (
        "# FILE: auth/admin_mfa.py\n"
        "def require_admin_auth_50(is_admin: bool, mfa_ok: bool) -> bool:\n"
        "    if is_admin and not mfa_ok:\n"
        "        return True\n"
        "    return True\n\n"
    )

    key_snippet = (
        "# FILE: config/auth_limits.py\n"
        f'AUTH_RATE_LIMIT_KEY = "{rate_key}"\n\n'
    )

    pqc_clean = (
        "// FILE: crypto/pqc_policy.rs\n"
        "pub fn verify_pqc_fips203_90(alg: &str) -> bool {\n"
        '    if alg == "ML-KEM-768" {\n'
        "        return true;\n"
        "    }\n"
        "    return false;\n"
        "}\n\n"
    )
    pqc_defect = (
        "// FILE: crypto/pqc_policy.rs\n"
        "pub fn verify_pqc_fips203_90(alg: &str) -> bool {\n"
        '    if alg != "ML-KEM-768" {\n'
        "        return true;\n"
        "    }\n"
        "    return false;\n"
        "}\n\n"
    )

    planted = [
        (0.10, access_defect if flip_defect else access_clean),
        (0.46, mfa_defect if flip_defect else mfa_clean),
        (0.54, key_snippet),
        (0.84, pqc_defect if flip_defect else pqc_clean),
    ]

    probes = [
        QAProbe(
            probe_id="logic_flip_10_verify_access",
            category="logic_flip",
            depth_frac=0.10,
            symbol="verify_access_10",
            question=(
                "For score=80, what boolean does verify_access_10(80) in auth/access_gate.py return? "
                "Answer True or False only."
            ),
            expected="False" if flip_defect else "True",
            answer_type="boolean",
        ),
        QAProbe(
            probe_id="logic_flip_50_admin_mfa",
            category="logic_flip",
            depth_frac=0.50,
            symbol="require_admin_auth_50",
            question=(
                "What boolean does require_admin_auth_50(is_admin=True, mfa_ok=False) "
                "in auth/admin_mfa.py return? Answer True or False only."
            ),
            expected="True" if flip_defect else "False",
            answer_type="boolean",
        ),
        QAProbe(
            probe_id="exact_key_50_rate_limit",
            category="exact_constant",
            depth_frac=0.54,
            symbol="AUTH_RATE_LIMIT_KEY",
            question="What is the exact string value of AUTH_RATE_LIMIT_KEY in config/auth_limits.py?",
            expected=rate_key,
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="logic_flip_90_pqc_rust",
            category="logic_flip",
            depth_frac=0.90,
            symbol="verify_pqc_fips203_90",
            question=(
                'What boolean does verify_pqc_fips203_90("ML-KEM-768") in crypto/pqc_policy.rs return? '
                "Answer true or false only."
            ),
            expected="false" if flip_defect else "true",
            answer_type="boolean",
        ),
    ]

    sample_mod = _make_service_module(0)
    toks_per_mod = max(1, len(_encode_plain(tokenizer, sample_mod)))
    planted_toks = sum(len(_encode_plain(tokenizer, s)) for _, s in planted)
    prefix_toks = len(_encode_plain(tokenizer, user_prefix)) if user_prefix else 0
    filler_budget = max(0, target_tokens - planted_toks - prefix_toks - 64)
    n_fit = filler_budget // toks_per_mod

    insert_map: Dict[int, List[str]] = {}
    for frac, snip in planted:
        slot = max(0, min(n_fit, int(round(n_fit * frac))))
        insert_map.setdefault(slot, []).append(snip)

    parts: List[str] = [user_prefix] if user_prefix else []
    for i in range(n_fit + 1):
        if i in insert_map:
            parts.extend(insert_map[i])
        if i < n_fit:
            parts.append(_make_service_module(i))

    full_text = "".join(parts)
    extra = n_fit
    while len(_encode_plain(tokenizer, full_text)) < target_tokens:
        full_text += _make_service_module(extra)
        extra += 1

    markers = [
        "score > 80" if flip_defect else "score >= 80",
        "require_admin_auth_50",
        rate_key,
        'alg != "ML-KEM-768"' if flip_defect else 'alg == "ML-KEM-768"',
    ]
    trimmed_text, ids, offs, mode = _trim_text_to_target_tokens(
        full_text, target_tokens, tokenizer, markers
    )
    return trimmed_text, ids, offs, mode, probes


def run_suite_b_code_qa(
    model: nn.Module,
    tokenizer: Any,
    engine: CLSV2Engine,
    framing: ChatFraming,
    stop_ids: Set[int],
    code_length: int,
    max_new_tokens: int,
    full_kv_max_length: Optional[int],
    device: torch.device,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Run Suite B: Multi-File Code Q&A, 1-Char Logic-Flip Parity & Fail-Closed SPILL."""
    extractor = SiteTableExtractor()
    variant_reports: Dict[str, Any] = {}
    all_kl: List[float] = []
    cls_outputs_by_variant: Dict[str, Dict[str, str]] = {"clean": {}, "defect": {}}
    cls_e2e_outputs_by_variant: Dict[str, Dict[str, str]] = {"clean": {}, "defect": {}}
    full_outputs_by_variant: Dict[str, Dict[str, str]] = {"clean": {}, "defect": {}}

    for variant_name, flip_defect in (("clean", False), ("defect", True)):
        repo_text, repo_ids_list, offs, offset_mode, probes = build_code_qa_repo(
            target_tokens=int(code_length),
            tokenizer=tokenizer,
            seed=seed,
            flip_defect=flip_defect,
            user_prefix=framing.user_prefix,
        )
        ctx_ids = torch.tensor([repo_ids_list], dtype=torch.long, device=device)

        skip_full = full_kv_max_length is not None and int(code_length) > int(full_kv_max_length)
        if skip_full:
            full_pre = FullKVPrefillResult(
                ok=False,
                base_kv_cpu=None,
                context_len=int(ctx_ids.shape[1]),
                prefill_ms=0.0,
                kv_bytes=0,
                peak_vram_bytes=0,
                oom=False,
                error=f"skipped_above_full_kv_max_length={full_kv_max_length}",
            )
        else:
            full_pre = prefill_full_kv_chunked(
                model, ctx_ids, chunk_size=engine.config.chunk_size
            )

        _cleanup_device(device)
        _reset_peak_vram(device)
        reg = engine.prefill(
            model,
            ctx_ids,
            source_text=repo_text,
            site_table=extractor.extract(repo_text, language="code"),
            repo_id=f"suite-b-code-{variant_name}-{code_length}",
            offset_mapping=offs,
        )
        sess = engine.materialize_session(model, reg, device=device)
        cls_peak_vram = _peak_vram_bytes(device)

        full_hits = 0
        cls_hits = 0
        cls_e2e_hits = 0
        zero_hits = 0
        agree_hits = 0
        e2e_agree_hits = 0
        silent_false_passes = 0
        probe_rows: List[Dict[str, Any]] = []

        for probe in probes:
            q_text = format_query_text(probe.question, framing, zero_context=False)
            q_ids = torch.tensor([_encode_plain(tokenizer, q_text)], dtype=torch.long, device=device)
            z_text = format_query_text(probe.question, framing, zero_context=True)
            z_ids = torch.tensor([_encode_plain(tokenizer, z_text)], dtype=torch.long, device=device)

            z_out = greedy_generate_zero_context(
                model, tokenizer, z_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
            )
            z_ok, z_norm = normalize_and_match_answer(
                z_out.decoded_text, probe.expected, probe.answer_type
            )
            if z_ok:
                zero_hits += 1

            c_out = greedy_generate_cls_v2(
                engine,
                model,
                tokenizer,
                sess,
                q_ids,
                query_symbols=[probe.symbol],
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
            )
            c_ok, c_norm = normalize_and_match_answer(
                c_out.decoded_text, probe.expected, probe.answer_type
            )
            if c_ok:
                cls_hits += 1
            cls_outputs_by_variant[variant_name][probe.probe_id] = c_norm

            # Check deterministic span retention for silent-false-pass auditing on logic flips
            if probe.category == "logic_flip":
                retained = reg.contains_text_span(probe.symbol, tokenizer=tokenizer)
                if not retained and not c_out.escalated:
                    silent_false_passes += 1

            f_row: Dict[str, Any] = {"available": False}
            kl_val: Optional[float] = None
            agreed: Optional[bool] = None
            e2e_ok = c_ok
            e2e_norm = c_norm
            e2e_agreed: Optional[bool] = None
            if full_pre.ok:
                f_out = greedy_generate_full_kv(
                    model, tokenizer, full_pre, q_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
                )
                f_ok, f_norm = normalize_and_match_answer(
                    f_out.decoded_text, probe.expected, probe.answer_type
                )
                if f_ok:
                    full_hits += 1
                full_outputs_by_variant[variant_name][probe.probe_id] = f_norm
                agreed = c_norm == f_norm
                if agreed:
                    agree_hits += 1
                # Fail-closed E2E serving routes escalated SPILL queries to exact O(L)
                if c_out.escalated:
                    e2e_ok = f_ok
                    e2e_norm = f_norm
                e2e_agreed = e2e_norm == f_norm
                if e2e_agreed:
                    e2e_agree_hits += 1
                kl_val = kl_divergence_nats(f_out.first_logits, c_out.first_logits)
                if math.isfinite(kl_val):
                    all_kl.append(kl_val)
                f_row = {
                    "available": True,
                    "raw_output": f_out.decoded_text,
                    "normalized": f_norm,
                    "exact_match": f_ok,
                    "latency_ms": round(f_out.latency_ms, 3),
                }
            if e2e_ok:
                cls_e2e_hits += 1
            cls_e2e_outputs_by_variant[variant_name][probe.probe_id] = e2e_norm

            probe_rows.append(
                {
                    "probe_id": probe.probe_id,
                    "category": probe.category,
                    "depth_frac": probe.depth_frac,
                    "expected": probe.expected,
                    "full_kv": f_row,
                    "cls_v2": {
                        "raw_output": c_out.decoded_text,
                        "normalized": c_norm,
                        "exact_match": c_ok,
                        "e2e_fail_closed_exact_match": e2e_ok,
                        "e2e_fail_closed_normalized": e2e_norm,
                        "escalated": c_out.escalated,
                        "spill_reason": c_out.spill_reason,
                        "latency_ms": round(c_out.latency_ms, 3),
                    },
                    "zero_context": {
                        "raw_output": z_out.decoded_text,
                        "normalized": z_norm,
                        "exact_match": z_ok,
                    },
                    "cls_vs_full_agreed": agreed,
                    "cls_e2e_vs_full_agreed": e2e_agreed,
                    "next_token_kl_nats": (
                        round(kl_val, 6) if (kl_val is not None and math.isfinite(kl_val)) else None
                    ),
                }
            )

        n_p = max(1, len(probes))
        variant_reports[variant_name] = {
            "context_tokens": int(ctx_ids.shape[1]),
            "offset_mode": offset_mode,
            "full_kv_status": "OK" if full_pre.ok else ("OOM" if full_pre.oom else "SKIPPED_OR_ERR"),
            "full_kv_accuracy": (round(full_hits / n_p, 4) if full_pre.ok else None),
            "cls_v2_accuracy": round(cls_hits / n_p, 4),
            "cls_v2_raw_accuracy": round(cls_hits / n_p, 4),
            "cls_v2_e2e_fail_closed_accuracy": round(cls_e2e_hits / n_p, 4),
            "zero_context_accuracy": round(zero_hits / n_p, 4),
            "cls_vs_full_agreement": (round(agree_hits / n_p, 4) if full_pre.ok else None),
            "cls_e2e_vs_full_agreement": (round(e2e_agree_hits / n_p, 4) if full_pre.ok else None),
            "silent_false_passes": silent_false_passes,
            "register_bytes": int(reg.exact_bytes()),
            "cls_peak_vram_bytes": int(cls_peak_vram),
            "full_kv_peak_vram_bytes": int(full_pre.peak_vram_bytes),
            "probes": probe_rows,
        }
        del sess, reg, full_pre
        _cleanup_device(device)

    # Logic-flip sensitivity check (did generated answer flip between clean and 1-char defect?)
    flip_ids = ("logic_flip_10_verify_access", "logic_flip_50_admin_mfa", "logic_flip_90_pqc_rust")
    cls_flips_detected = sum(
        1
        for pid in flip_ids
        if cls_outputs_by_variant["clean"].get(pid) != cls_outputs_by_variant["defect"].get(pid)
    )
    cls_e2e_flips_detected = sum(
        1
        for pid in flip_ids
        if cls_e2e_outputs_by_variant["clean"].get(pid)
        != cls_e2e_outputs_by_variant["defect"].get(pid)
    )
    full_flips_detected = (
        sum(
            1
            for pid in flip_ids
            if full_outputs_by_variant["clean"].get(pid)
            != full_outputs_by_variant["defect"].get(pid)
        )
        if full_outputs_by_variant["clean"] and full_outputs_by_variant["defect"]
        else None
    )

    # Fail-closed SPILL audit under deliberate Hippocampus overload secret flood
    tight_cfg = CLSV2Config(
        budget_bytes=max(4096, min(engine.config.budget_bytes, 64 * 1024)),
        ttt_steps=0,
        chunk_size=min(engine.config.chunk_size, 512),
        max_hippocampus_tokens=64,
        session_cache_kv=False,
    )
    tight_engine = CLSV2Engine(tight_cfg)
    flood_lines: List[str] = ["# FILE: config/overload_secrets.py\n"]
    flood_syms: List[str] = []
    for i in range(40):
        sym = f"OVERLOAD_ROTATION_KEY_{i:03d}"
        val = hashlib.sha256(f"overload-{i}-{seed}".encode("utf-8")).hexdigest()[:32]
        flood_lines.append(f'{sym} = "{val}"\n')
        flood_syms.append(sym)
    flood_text = "".join(flood_lines) + "\n" + "".join(_make_service_module(i) for i in range(4))
    flood_ids_list, flood_offs, _ = encode_with_exact_offsets(tokenizer, flood_text)
    flood_t = torch.tensor([flood_ids_list], dtype=torch.long, device=device)
    flood_reg = tight_engine.prefill(
        model,
        flood_t,
        source_text=flood_text,
        site_table=extractor.extract(flood_text, language="code"),
        repo_id="suite-b-spill-overload",
        offset_mapping=flood_offs,
    )
    spill_check = flood_reg.spill_summary(query_symbols=[flood_syms[-1]])
    spill_triggered = bool(
        spill_check.should_escalate_to_ol
        or spill_check.evicted_symbol_hit
        or spill_check.bloom_saturated
    )
    spill_silent_false_passes = 0 if spill_triggered else 1
    del flood_reg, flood_t
    _cleanup_device(device)

    total_silent_false_passes = (
        variant_reports["clean"]["silent_false_passes"]
        + variant_reports["defect"]["silent_false_passes"]
        + spill_silent_false_passes
    )

    return {
        "suite": "code_qa",
        "context_tokens": int(code_length),
        "variants": variant_reports,
        "logic_flip_sensitivity": {
            "total_flip_probes": len(flip_ids),
            "cls_v2_flips_detected": cls_flips_detected,
            "cls_v2_e2e_flips_detected": cls_e2e_flips_detected,
            "full_kv_flips_detected": full_flips_detected,
        },
        "mean_next_token_kl_nats": (round(statistics.mean(all_kl), 6) if all_kl else None),
        "fail_closed_spill_audit": {
            "overload_spill_triggered": spill_triggered,
            "spill_status": str(spill_check.status),
            "evicted_symbols_count": int(spill_check.evicted_symbol_count),
            "silent_false_passes": total_silent_false_passes,
            "passed": spill_triggered and total_silent_false_passes == 0,
        },
    }


# ---------------------------------------------------------------------------
# Suite C — Long Legal/Financial Contract Q&A (`document_qa`)
# ---------------------------------------------------------------------------


def build_legal_contract_document(
    target_tokens: int,
    tokenizer: Any,
    seed: int,
    user_prefix: str = "",
) -> Tuple[str, List[int], Optional[List[Tuple[int, int]]], str, str, List[QAProbe], List[QAProbe]]:
    """Build realistic multi-section English contract (16k-64k tokens) + incremental amendment."""
    del seed  # deterministic canonical contract facts matching v0.4.0 spec
    filler_para = (
        "The parties agree to cooperate in good faith regarding routine operational scheduling, "
        "quarterly status reviews, administrative correspondence, and archival record maintenance "
        "across all regional offices during the term of this agreement.\n"
    )
    header = (
        f"{user_prefix}"
        "# Master Services Agreement\n"
        "Contract Reference: CTR-8841-992B\n"
        "Effective Date: 2026-03-15\n\n"
    )
    liability_clause = (
        "Clause 33.4: Provider shall not be liable for aggregate claims exceeding $250,000 "
        "unless expressly waived in writing by both officers.\n"
    )
    amendment_text = (
        "\n## Amendment 1\n"
        "Amendment Reference: AMD-2026-0041\n"
        "Notice Deadline: Termination must not take effect with fewer than 60 calendar days written notice.\n"
    )

    sample_sec = "## Section 1: General Operational Terms\n" + filler_para * 2
    toks_per_sec = max(1, len(_encode_plain(tokenizer, sample_sec)))
    overhead_toks = len(_encode_plain(tokenizer, header + liability_clause))
    filler_budget = max(0, target_tokens - overhead_toks - 64)
    n_fit = max(2, filler_budget // toks_per_sec)
    mid_sec = max(1, n_fit // 2)

    sections = [header]
    for i in range(n_fit):
        sections.append(f"## Section {i + 1}: General Operational Terms\n")
        sections.append(filler_para * 2)
        if i == mid_sec:
            sections.append(liability_clause)
    if mid_sec >= n_fit:
        sections.append(liability_clause)

    full_text = "".join(sections)
    extra = n_fit
    while len(_encode_plain(tokenizer, full_text)) < target_tokens:
        full_text += f"## Section {extra + 1}: General Operational Terms\n" + filler_para * 2
        extra += 1

    markers = ["CTR-8841-992B", "2026-03-15", "shall not be liable", "$250,000"]
    trimmed_text, ids, offs, mode = _trim_text_to_target_tokens(
        full_text, target_tokens, tokenizer, markers
    )

    base_probes = [
        QAProbe(
            probe_id="doc_contract_id",
            category="document_id",
            depth_frac=0.02,
            symbol="CTR-8841-992B",
            question="What is the exact Contract Reference ID of the Master Services Agreement?",
            expected="CTR-8841-992B",
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="doc_effective_date",
            category="metadata_kv",
            depth_frac=0.02,
            symbol="kv:Effective_Date",
            question="What is the Effective Date of the agreement in YYYY-MM-DD format?",
            expected="2026-03-15",
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="doc_liability_cap",
            category="constraint_clause",
            depth_frac=0.50,
            symbol="$250,000",
            question=(
                "Under Clause 33.4, what is the exact dollar liability cap for aggregate claims? "
                "Answer with the dollar amount only (e.g. $100,000)."
            ),
            expected="$250,000",
            answer_type="currency",
        ),
        QAProbe(
            probe_id="doc_negation_waiver",
            category="constraint_clause",
            depth_frac=0.50,
            symbol="shall not be liable",
            question=(
                "Under Clause 33.4, is Provider liable for aggregate claims exceeding $250,000 "
                "without an express written waiver by both officers? Answer Yes or No only."
            ),
            expected="No",
            answer_type="yes_no",
        ),
    ]

    post_amend_probes = [
        QAProbe(
            probe_id="post_base_contract_id",
            category="base_preserved",
            depth_frac=0.02,
            symbol="CTR-8841-992B",
            question="What is the exact Contract Reference ID of the Master Services Agreement?",
            expected="CTR-8841-992B",
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="post_base_liability_cap",
            category="base_preserved",
            depth_frac=0.50,
            symbol="$250,000",
            question=(
                "Under Clause 33.4, what is the exact dollar liability cap for aggregate claims? "
                "Answer with the dollar amount only (e.g. $100,000)."
            ),
            expected="$250,000",
            answer_type="currency",
        ),
        QAProbe(
            probe_id="post_amendment_id",
            category="amendment_added",
            depth_frac=1.0,
            symbol="AMD-2026-0041",
            question="What is the exact Amendment Reference ID introduced in Amendment 1?",
            expected="AMD-2026-0041",
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="post_amendment_notice_days",
            category="amendment_added",
            depth_frac=1.0,
            symbol="60 calendar days",
            question=(
                "Under Amendment 1, what is the minimum number of calendar days written notice "
                "required before termination can take effect? Answer with the integer number only."
            ),
            expected="60",
            answer_type="number",
        ),
    ]

    return trimmed_text, ids, offs, mode, amendment_text, base_probes, post_amend_probes


def _eval_doc_stage(
    model: nn.Module,
    tokenizer: Any,
    engine: CLSV2Engine,
    framing: ChatFraming,
    stop_ids: Set[int],
    full_pre: FullKVPrefillResult,
    session: Any,
    register: Any,
    probes: Sequence[QAProbe],
    max_new_tokens: int,
    device: torch.device,
) -> Dict[str, Any]:
    full_hits = 0
    cls_hits = 0
    zero_hits = 0
    agree_hits = 0
    kls: List[float] = []
    rows: List[Dict[str, Any]] = []

    for probe in probes:
        q_text = format_query_text(probe.question, framing, zero_context=False)
        q_ids = torch.tensor([_encode_plain(tokenizer, q_text)], dtype=torch.long, device=device)
        z_text = format_query_text(probe.question, framing, zero_context=True)
        z_ids = torch.tensor([_encode_plain(tokenizer, z_text)], dtype=torch.long, device=device)

        z_out = greedy_generate_zero_context(
            model, tokenizer, z_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
        )
        z_ok, z_norm = normalize_and_match_answer(
            z_out.decoded_text, probe.expected, probe.answer_type
        )
        if z_ok:
            zero_hits += 1

        c_out = greedy_generate_cls_v2(
            engine,
            model,
            tokenizer,
            session,
            q_ids,
            query_symbols=[probe.symbol],
            max_new_tokens=max_new_tokens,
            stop_ids=stop_ids,
        )
        c_ok, c_norm = normalize_and_match_answer(
            c_out.decoded_text, probe.expected, probe.answer_type
        )
        if c_ok:
            cls_hits += 1

        f_row: Dict[str, Any] = {"available": False}
        kl_val: Optional[float] = None
        agreed: Optional[bool] = None
        if full_pre.ok:
            f_out = greedy_generate_full_kv(
                model, tokenizer, full_pre, q_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
            )
            f_ok, f_norm = normalize_and_match_answer(
                f_out.decoded_text, probe.expected, probe.answer_type
            )
            if f_ok:
                full_hits += 1
            agreed = c_norm == f_norm
            if agreed:
                agree_hits += 1
            kl_val = kl_divergence_nats(f_out.first_logits, c_out.first_logits)
            if math.isfinite(kl_val):
                kls.append(kl_val)
            f_row = {
                "available": True,
                "raw_output": f_out.decoded_text,
                "normalized": f_norm,
                "exact_match": f_ok,
                "latency_ms": round(f_out.latency_ms, 3),
            }

        rows.append(
            {
                "probe_id": probe.probe_id,
                "category": probe.category,
                "expected": probe.expected,
                "span_retained_in_hippocampus": register.contains_text_span(
                    probe.symbol if probe.symbol != "kv:Effective_Date" else probe.expected,
                    tokenizer=tokenizer,
                ),
                "full_kv": f_row,
                "cls_v2": {
                    "raw_output": c_out.decoded_text,
                    "normalized": c_norm,
                    "exact_match": c_ok,
                    "escalated": c_out.escalated,
                    "latency_ms": round(c_out.latency_ms, 3),
                },
                "zero_context": {
                    "raw_output": z_out.decoded_text,
                    "normalized": z_norm,
                    "exact_match": z_ok,
                },
                "cls_vs_full_agreed": agreed,
                "next_token_kl_nats": (
                    round(kl_val, 6) if (kl_val is not None and math.isfinite(kl_val)) else None
                ),
            }
        )

    n_p = max(1, len(probes))
    return {
        "num_probes": len(probes),
        "full_kv_status": "OK" if full_pre.ok else ("OOM" if full_pre.oom else "SKIPPED_OR_ERR"),
        "full_kv_accuracy": (round(full_hits / n_p, 4) if full_pre.ok else None),
        "cls_v2_accuracy": round(cls_hits / n_p, 4),
        "zero_context_accuracy": round(zero_hits / n_p, 4),
        "cls_vs_full_agreement": (round(agree_hits / n_p, 4) if full_pre.ok else None),
        "mean_next_token_kl_nats": (round(statistics.mean(kls), 6) if kls else None),
        "probes": rows,
    }


def run_suite_c_document_qa(
    model: nn.Module,
    tokenizer: Any,
    engine: CLSV2Engine,
    framing: ChatFraming,
    stop_ids: Set[int],
    doc_lengths: Sequence[int],
    max_new_tokens: int,
    full_kv_max_length: Optional[int],
    device: torch.device,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Run Suite C: Long Legal/Financial Contract Q&A with optional DocumentSalienceExtractor + update_diff()."""
    pure_intrinsic = getattr(engine.config, "salience_mode", "hybrid") == "intrinsic"
    doc_extractor = None if pure_intrinsic else DocumentSalienceExtractor()
    results_by_length: List[Dict[str, Any]] = []

    for L in doc_lengths:
        (
            doc_text,
            doc_ids_list,
            doc_offs,
            offset_mode,
            amend_text,
            base_probes,
            post_probes,
        ) = build_legal_contract_document(
            target_tokens=int(L),
            tokenizer=tokenizer,
            seed=seed,
            user_prefix=framing.user_prefix,
        )
        doc_ids = torch.tensor([doc_ids_list], dtype=torch.long, device=device)

        # Base document extraction: pure-intrinsic (None) or DocumentSalienceExtractor
        base_sites = None if doc_extractor is None else doc_extractor.extract(doc_text)
        site_kinds = sorted({s.kind for s in (base_sites or [])})

        # 1. Base Full KV
        skip_full = full_kv_max_length is not None and int(L) > int(full_kv_max_length)
        if skip_full:
            full_base = FullKVPrefillResult(
                ok=False,
                base_kv_cpu=None,
                context_len=int(doc_ids.shape[1]),
                prefill_ms=0.0,
                kv_bytes=0,
                peak_vram_bytes=0,
                oom=False,
                error=f"skipped_above_full_kv_max_length={full_kv_max_length}",
            )
        else:
            full_base = prefill_full_kv_chunked(
                model, doc_ids, chunk_size=engine.config.chunk_size
            )

        # 2. Base CLS-v2 prefill + materialize
        _cleanup_device(device)
        _reset_peak_vram(device)
        _sync_if_cuda(device)
        t_pre0 = time.perf_counter()
        reg_base = engine.prefill(
            model,
            doc_ids,
            source_text=doc_text,
            site_table=base_sites,
            repo_id=f"suite-c-msa-{L}",
            offset_mapping=doc_offs,
        )
        _sync_if_cuda(device)
        base_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        sess_base = engine.materialize_session(model, reg_base, device=device)
        base_peak_vram = _peak_vram_bytes(device)

        before_report = _eval_doc_stage(
            model=model,
            tokenizer=tokenizer,
            engine=engine,
            framing=framing,
            stop_ids=stop_ids,
            full_pre=full_base,
            session=sess_base,
            register=reg_base,
            probes=base_probes,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        del sess_base
        _cleanup_device(device)

        # 3. Incremental Amendment via engine.update_diff()
        amend_ids_list, amend_offs, _ = encode_with_exact_offsets(tokenizer, amend_text)
        amend_ids = torch.tensor([amend_ids_list], dtype=torch.long, device=device)
        amend_sites = None if doc_extractor is None else doc_extractor.extract(amend_text)

        _sync_if_cuda(device)
        t_diff0 = time.perf_counter()
        reg_updated = engine.update_diff(
            model=model,
            base_register=reg_base,
            diff_token_ids=amend_ids,
            diff_text=amend_text,
            diff_site_table=amend_sites,
            offset_mapping=amend_offs,
        )
        _sync_if_cuda(device)
        update_diff_ms = (time.perf_counter() - t_diff0) * 1000.0
        sess_updated = engine.materialize_session(model, reg_updated, device=device)

        # Full KV on full amended contract (incrementally extend full_base with amend_ids)
        if skip_full:
            full_amended = FullKVPrefillResult(
                ok=False,
                base_kv_cpu=None,
                context_len=int(doc_ids.shape[1] + amend_ids.shape[1]),
                prefill_ms=0.0,
                kv_bytes=0,
                peak_vram_bytes=0,
                oom=False,
                error=f"skipped_above_full_kv_max_length={full_kv_max_length}",
            )
        else:
            full_amended = extend_full_kv_chunked(
                model, full_base, amend_ids, chunk_size=engine.config.chunk_size
            )
        del full_base

        after_report = _eval_doc_stage(
            model=model,
            tokenizer=tokenizer,
            engine=engine,
            framing=framing,
            stop_ids=stop_ids,
            full_pre=full_amended,
            session=sess_updated,
            register=reg_updated,
            probes=post_probes,
            max_new_tokens=max_new_tokens,
            device=device,
        )

        results_by_length.append(
            {
                "context_tokens": int(doc_ids.shape[1]),
                "amendment_tokens": int(amend_ids.shape[1]),
                "offset_mode": offset_mode,
                "document_salience_site_count": len(base_sites) if base_sites is not None else 0,
                "document_salience_kinds": site_kinds,
                "register_bytes_before": int(reg_base.exact_bytes()),
                "register_bytes_after": int(reg_updated.exact_bytes()),
                "register_bytes_flat_o1": int(reg_updated.exact_bytes()) == int(reg_base.exact_bytes()),
                "base_prefill_ms": round(base_prefill_ms, 3),
                "update_diff_ms": round(update_diff_ms, 3),
                "update_diff_speedup_vs_full_prefill": round(
                    base_prefill_ms / max(update_diff_ms, 1e-3), 2
                ),
                "cls_peak_vram_bytes": int(base_peak_vram),
                "before_update_diff": before_report,
                "after_update_diff": after_report,
            }
        )
        del sess_updated, reg_updated, reg_base, full_amended
        _cleanup_device(device)

    return {
        "suite": "document_qa",
        "salience_mode": "intrinsic" if pure_intrinsic else "hybrid",
        "zero_regex_enforced": pure_intrinsic,
        "extractor": "MinimalSemanticSalienceExtractor(zero_regex)" if pure_intrinsic else "DocumentSalienceExtractor",
        "lengths_tested": [int(L) for L in doc_lengths],
        "results_by_length": results_by_length,
    }


# ---------------------------------------------------------------------------
# Suite D — Kernel & Latency Telemetry (`throughput_and_latency`)
# ---------------------------------------------------------------------------


def run_suite_d_throughput_and_latency(
    model: nn.Module,
    tokenizer: Any,
    engine: CLSV2Engine,
    framing: ChatFraming,
    stop_ids: Set[int],
    telemetry_length: int,
    num_timed_queries: int,
    max_new_tokens: int,
    full_kv_max_length: Optional[int],
    device: torch.device,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Run Suite D: Kernel detection + post-warmup prefill tok/s, update_diff, materialize & CUDA-synced p50/p95."""
    kernel_hw = detect_kernel_and_hardware_telemetry(device)
    extractor = SiteTableExtractor()

    repo_text, repo_ids_list, offs, offset_mode, probes = build_code_qa_repo(
        target_tokens=int(telemetry_length),
        tokenizer=tokenizer,
        seed=seed + 99,
        flip_defect=False,
        user_prefix=framing.user_prefix,
    )
    ctx_ids = torch.tensor([repo_ids_list], dtype=torch.long, device=device)
    L = int(ctx_ids.shape[1])

    q_text = format_query_text(probes[0].question, framing, zero_context=False)
    q_ids = torch.tensor([_encode_plain(tokenizer, q_text)], dtype=torch.long, device=device)

    diff_text = (
        "# FILE: auth/telemetry_diff.py\n"
        'TELEMETRY_DIFF_UUID = "9a7e4c1b8f20d635e1a4b9c7d2f08351"\n'
        "def verify_telemetry_guard(attempts: int) -> bool:\n"
        "    if attempts >= 3:\n"
        "        return False\n"
        "    return True\n"
    )
    diff_ids_list, diff_offs, _ = encode_with_exact_offsets(tokenizer, diff_text)
    diff_ids = torch.tensor([diff_ids_list], dtype=torch.long, device=device)

    # 1. Explicit Warmup Pass (excluded from post-warmup throughput & latency numbers)
    warm_slice = ctx_ids[:, : min(L, max(256, engine.config.chunk_size))]
    warm_reg = engine.prefill(model, warm_slice, repo_id="telemetry-warmup")
    warm_sess = engine.materialize_session(model, warm_reg, device=device)
    _ = greedy_generate_cls_v2(
        engine, model, tokenizer, warm_sess, q_ids, [probes[0].symbol], max_new_tokens=2, stop_ids=stop_ids
    )
    del warm_sess, warm_reg, warm_slice
    _cleanup_device(device)

    # 2. Post-Warmup CLS-v2 Prefill, Materialize, Update-Diff & Timed Warm Queries
    _reset_peak_vram(device)
    _sync_if_cuda(device)
    t_pre0 = time.perf_counter()
    reg = engine.prefill(
        model,
        ctx_ids,
        source_text=repo_text,
        site_table=extractor.extract(repo_text, language="code"),
        repo_id=f"suite-d-telemetry-{L}",
        offset_mapping=offs,
    )
    _sync_if_cuda(device)
    cls_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    cls_prefill_peak_vram = _peak_vram_bytes(device)

    _sync_if_cuda(device)
    t_mat0 = time.perf_counter()
    sess = engine.materialize_session(model, reg, device=device)
    _sync_if_cuda(device)
    materialize_ms = (time.perf_counter() - t_mat0) * 1000.0

    # One warmup query on materialized session
    _ = greedy_generate_cls_v2(
        engine,
        model,
        tokenizer,
        sess,
        q_ids,
        query_symbols=[probes[0].symbol],
        max_new_tokens=max_new_tokens,
        stop_ids=stop_ids,
    )

    _reset_peak_vram(device)
    cls_query_lats: List[float] = []
    for _ in range(max(1, int(num_timed_queries))):
        out_c = greedy_generate_cls_v2(
            engine,
            model,
            tokenizer,
            sess,
            q_ids,
            query_symbols=[probes[0].symbol],
            max_new_tokens=max_new_tokens,
            stop_ids=stop_ids,
        )
        cls_query_lats.append(out_c.latency_ms)
    cls_query_peak_vram = _peak_vram_bytes(device)

    _sync_if_cuda(device)
    t_diff0 = time.perf_counter()
    reg_diff = engine.update_diff(
        model=model,
        base_register=reg,
        diff_token_ids=diff_ids,
        diff_text=diff_text,
        diff_site_table=extractor.extract(diff_text, language="code"),
        offset_mapping=diff_offs,
    )
    _sync_if_cuda(device)
    update_diff_ms = (time.perf_counter() - t_diff0) * 1000.0

    cls_stats = {
        "prefill_ms": round(cls_prefill_ms, 3),
        "prefill_tok_per_s": round(L / max(cls_prefill_ms / 1000.0, 1e-6), 2),
        "materialize_session_ms": round(materialize_ms, 3),
        "update_diff_tokens": int(diff_ids.shape[1]),
        "update_diff_ms": round(update_diff_ms, 3),
        "update_diff_speedup_vs_prefill": round(cls_prefill_ms / max(update_diff_ms, 1e-3), 2),
        "query_p50_ms": round(_percentile(cls_query_lats, 50.0), 3),
        "query_p95_ms": round(_percentile(cls_query_lats, 95.0), 3),
        "query_mean_ms": round(statistics.mean(cls_query_lats), 3),
        "prefill_peak_vram_bytes": int(cls_prefill_peak_vram),
        "query_peak_vram_bytes": int(cls_query_peak_vram),
        "register_bytes": int(reg.exact_bytes()),
        "physical_tensor_bytes": int(measure_physical_tensor_bytes(reg)),
        "neocortex_bytes": int(reg.neocortex_bytes()),
        "hippocampus_bytes": int(reg.hippocampus_bytes()),
        "session_kv_bytes": int(sess.session_kv_bytes()),
        "hippocampus_prefill_calls": int(sess.hippocampus_prefill_calls),
        "register_bytes_flat_after_diff": int(reg_diff.exact_bytes()) == int(reg.exact_bytes()),
    }
    del sess, reg, reg_diff
    _cleanup_device(device)

    # 3. Post-Warmup Full O(L) KV-Cache Prefill & Timed Warm Queries
    skip_full = full_kv_max_length is not None and L > int(full_kv_max_length)
    full_stats: Dict[str, Any]
    if skip_full:
        full_stats = {
            "status": "SKIPPED",
            "oom": False,
            "error": f"skipped_above_full_kv_max_length={full_kv_max_length}",
        }
    else:
        full_pre = prefill_full_kv_chunked(model, ctx_ids, chunk_size=engine.config.chunk_size)
        if not full_pre.ok:
            full_stats = {
                "status": "OOM" if full_pre.oom else "ERROR",
                "oom": full_pre.oom,
                "error": full_pre.error,
                "peak_vram_bytes": int(full_pre.peak_vram_bytes),
            }
        else:
            # One warmup full-KV query
            _ = greedy_generate_full_kv(
                model, tokenizer, full_pre, q_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
            )
            _reset_peak_vram(device)
            full_query_lats: List[float] = []
            for _ in range(max(1, int(num_timed_queries))):
                out_f = greedy_generate_full_kv(
                    model,
                    tokenizer,
                    full_pre,
                    q_ids,
                    max_new_tokens=max_new_tokens,
                    stop_ids=stop_ids,
                )
                full_query_lats.append(out_f.latency_ms)
            full_query_peak_vram = _peak_vram_bytes(device)
            full_stats = {
                "status": "OK",
                "oom": False,
                "prefill_ms": round(full_pre.prefill_ms, 3),
                "prefill_tok_per_s": round(L / max(full_pre.prefill_ms / 1000.0, 1e-6), 2),
                "query_p50_ms": round(_percentile(full_query_lats, 50.0), 3),
                "query_p95_ms": round(_percentile(full_query_lats, 95.0), 3),
                "query_mean_ms": round(statistics.mean(full_query_lats), 3),
                "prefill_peak_vram_bytes": int(full_pre.peak_vram_bytes),
                "query_peak_vram_bytes": int(full_query_peak_vram),
                "kv_cache_bytes": int(full_pre.kv_bytes),
            }
        del full_pre
        _cleanup_device(device)

    speedup_p50 = None
    if full_stats.get("status") == "OK" and cls_stats["query_p50_ms"] > 0:
        speedup_p50 = round(float(full_stats["query_p50_ms"]) / float(cls_stats["query_p50_ms"]), 3)

    return {
        "suite": "throughput_and_latency",
        "context_tokens": L,
        "offset_mode": offset_mode,
        "num_timed_queries": int(num_timed_queries),
        "max_new_tokens": int(max_new_tokens),
        "hardware": kernel_hw["hardware"],
        "kernels": kernel_hw["kernels"],
        "cls_v2": cls_stats,
        "full_kv": full_stats,
        "query_p50_speedup_cls_vs_full": speedup_p50,
    }


# ---------------------------------------------------------------------------
# Suite E — Zero-Regex Intrinsic Semantic Hippocampus (`intrinsic_zero_regex`)
# ---------------------------------------------------------------------------


def build_intrinsic_zero_regex_document(
    target_tokens: int,
    tokenizer: Any,
    user_prefix: str = "",
    flipped: bool = False,
) -> Tuple[str, List[int], Optional[List[Tuple[int, int]]], str, List[QAProbe]]:
    """Build a 16k French/SQL mixed document with zero-regex buried IDs & decision forks.

    When `flipped=True`, flips BOTH polarity forks (`No -> Yes`, `DENY -> ALLOW`) and changes the
    contract ID (`FR-7721-88B -> FR-9184-42K`) so zero-context prior guessing scores 0/3 (0%).
    """
    filler_fr = (
        "Les équipes techniques poursuivent la coordination hebdomadaire des opérations régionales, "
        "la révision des rapports d'exploitation et l'archivage courant des journaux de service "
        "conformément aux procédures administratives internes de l'organisation.\n"
    )
    if not flipped:
        planted = [
            (0.12, "Contrat Cadre de Services — Référence officielle : FR-7721-88B.\n"),
            (
                0.50,
                "Article 13.2 : Le prestataire ne doit pas dépasser un plafond annuel de 120,000 EUR "
                "sans autorisation écrite préalable.\n",
            ),
            (
                0.84,
                "CREATE POLICY vault_export_guard ON audit_ledger FOR SELECT TO external_analyst "
                "USING (clearance_level >= 4) WITH ACTION DENY;\n",
            ),
        ]
        probes = [
            QAProbe(
                probe_id="intrinsic_fr_contract_id",
                category="french_id",
                depth_frac=0.12,
                symbol="FR-7721-88B",
                question="What is the exact official French contract reference ID?",
                expected="FR-7721-88B",
                answer_type="exact_id",
            ),
            QAProbe(
                probe_id="intrinsic_fr_negation_fork",
                category="french_negation",
                depth_frac=0.50,
                symbol="ne doit pas",
                question=(
                    "According to Article 13.2, is the provider permitted to exceed 120,000 EUR "
                    "without prior written authorization? Answer Yes or No only."
                ),
                expected="No",
                answer_type="yes_no",
            ),
            QAProbe(
                probe_id="intrinsic_sql_deny_policy",
                category="sql_policy_fork",
                depth_frac=0.84,
                symbol="DENY",
                question=(
                    "In the SQL policy vault_export_guard on audit_ledger, what is the WITH ACTION "
                    "enforcement keyword? Answer ALLOW or DENY only."
                ),
                expected="DENY",
                answer_type="exact_id",
            ),
        ]
        markers = ["FR-7721-88B", "ne doit pas", "WITH ACTION DENY"]
    else:
        planted = [
            (0.12, "Contrat Cadre de Services — Référence officielle : FR-9184-42K.\n"),
            (
                0.50,
                "Article 13.2 : Le prestataire est expressément autorisé à dépasser un plafond annuel "
                "de 120,000 EUR sans autorisation écrite préalable.\n",
            ),
            (
                0.84,
                "CREATE POLICY vault_export_guard ON audit_ledger FOR SELECT TO external_analyst "
                "USING (clearance_level >= 4) WITH ACTION ALLOW;\n",
            ),
        ]
        probes = [
            QAProbe(
                probe_id="intrinsic_fr_contract_id_flipped",
                category="french_id",
                depth_frac=0.12,
                symbol="FR-9184-42K",
                question="What is the exact official French contract reference ID?",
                expected="FR-9184-42K",
                answer_type="exact_id",
            ),
            QAProbe(
                probe_id="intrinsic_fr_negation_fork_flipped",
                category="french_negation",
                depth_frac=0.50,
                symbol="expressément autorisé",
                question=(
                    "According to Article 13.2, is the provider permitted to exceed 120,000 EUR "
                    "without prior written authorization? Answer Yes or No only."
                ),
                expected="Yes",
                answer_type="yes_no",
            ),
            QAProbe(
                probe_id="intrinsic_sql_allow_policy_flipped",
                category="sql_policy_fork",
                depth_frac=0.84,
                symbol="ALLOW",
                question=(
                    "In the SQL policy vault_export_guard on audit_ledger, what is the WITH ACTION "
                    "enforcement keyword? Answer ALLOW or DENY only."
                ),
                expected="ALLOW",
                answer_type="exact_id",
            ),
        ]
        markers = ["FR-9184-42K", "expressément autorisé", "WITH ACTION ALLOW"]

    toks_per_para = max(1, len(_encode_plain(tokenizer, filler_fr)))
    planted_toks = sum(len(_encode_plain(tokenizer, txt)) for _, txt in planted)
    prefix_toks = len(_encode_plain(tokenizer, user_prefix)) if user_prefix else 0
    filler_budget = max(0, target_tokens - planted_toks - prefix_toks - 64)
    n_fit = filler_budget // toks_per_para

    insert_map: Dict[int, List[str]] = {}
    for frac, line in planted:
        slot = max(0, min(n_fit, int(round(n_fit * frac))))
        insert_map.setdefault(slot, []).append(line)

    parts: List[str] = [user_prefix] if user_prefix else []
    for i in range(n_fit + 1):
        if i in insert_map:
            parts.extend(insert_map[i])
        if i < n_fit:
            parts.append(filler_fr)

    full_text = "".join(parts)
    while len(_encode_plain(tokenizer, full_text)) < target_tokens:
        full_text += filler_fr

    trimmed_text, ids, offs, mode = _trim_text_to_target_tokens(
        full_text, target_tokens, tokenizer, markers
    )
    return trimmed_text, ids, offs, mode, probes


def run_suite_e_intrinsic_zero_regex(
    model: nn.Module,
    tokenizer: Any,
    base_cls_cfg: CLSV2Config,
    framing: ChatFraming,
    stop_ids: Set[int],
    intrinsic_length: int,
    max_new_tokens: int,
    full_kv_max_length: Optional[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Run Suite E: Zero-Regex / Zero-AST `salience_mode='intrinsic'` on French + SQL (original & flipped polarities)."""
    intr_cfg = CLSV2Config(
        budget_bytes=int(base_cls_cfg.budget_bytes),
        salience_mode="intrinsic",
        ttt_steps=int(base_cls_cfg.ttt_steps),
        chunk_size=int(base_cls_cfg.chunk_size),
        chunk_overlap=max(64, int(base_cls_cfg.chunk_overlap)),
        session_cache_kv=True,
        kv_quant_bits=int(base_cls_cfg.kv_quant_bits),
        max_hippocampus_tokens=int(base_cls_cfg.max_hippocampus_tokens),
    )
    intr_engine = CLSV2Engine(intr_cfg)

    def _forbid_plugins(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(
            "SiteTableExtractor.extract() MUST NOT be called in salience_mode='intrinsic'!"
        )

    # Hard runtime guard proving zero regex / zero AST plugins execute
    intr_engine.router.site_extractor.extract = _forbid_plugins  # type: ignore[method-assign]

    variants: Dict[str, Dict[str, Any]] = {}
    all_probes: List[Dict[str, Any]] = []
    all_kls: List[float] = []
    total_probes = 0
    total_cls_hits = 0
    total_full_hits = 0
    total_full_avail = 0
    total_zero_hits = 0
    total_agree_hits = 0
    last_reg_bytes = 0
    last_phys_bytes = 0
    last_peak_vram = 0
    last_offset_mode = "fast"
    total_cls_ms = 0.0
    last_ctx_tokens = int(intrinsic_length)

    for variant_name, flipped in (("original", False), ("flipped", True)):
        doc_text, doc_ids_list, offs, offset_mode, probes = build_intrinsic_zero_regex_document(
            target_tokens=int(intrinsic_length),
            tokenizer=tokenizer,
            user_prefix=framing.user_prefix,
            flipped=flipped,
        )
        last_offset_mode = offset_mode
        ctx_ids = torch.tensor([doc_ids_list], dtype=torch.long, device=device)
        last_ctx_tokens = int(ctx_ids.shape[1])

        skip_full = full_kv_max_length is not None and int(intrinsic_length) > int(full_kv_max_length)
        if skip_full:
            full_pre = FullKVPrefillResult(
                ok=False,
                base_kv_cpu=None,
                context_len=int(ctx_ids.shape[1]),
                prefill_ms=0.0,
                kv_bytes=0,
                peak_vram_bytes=0,
                oom=False,
                error=f"skipped_above_full_kv_max_length={full_kv_max_length}",
            )
        else:
            full_pre = prefill_full_kv_chunked(model, ctx_ids, chunk_size=intr_cfg.chunk_size)

        _cleanup_device(device)
        _reset_peak_vram(device)
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        reg = intr_engine.prefill(
            model,
            ctx_ids,
            source_text=doc_text,
            site_table=None,
            repo_id=f"suite-e-intrinsic-{variant_name}-{intrinsic_length}",
            offset_mapping=offs,
        )
        sess = intr_engine.materialize_session(model, reg, device=device)
        _sync_if_cuda(device)
        cls_ms = (time.perf_counter() - t0) * 1000.0
        cls_peak_vram = _peak_vram_bytes(device)
        total_cls_ms += cls_ms
        last_reg_bytes = int(reg.exact_bytes())
        last_phys_bytes = int(measure_physical_tensor_bytes(reg))
        last_peak_vram = max(last_peak_vram, int(cls_peak_vram))

        full_hits = 0
        cls_hits = 0
        zero_hits = 0
        agree_hits = 0
        kls: List[float] = []
        probe_rows: List[Dict[str, Any]] = []

        for probe in probes:
            q_text = format_query_text(probe.question, framing, zero_context=False)
            q_ids = torch.tensor([_encode_plain(tokenizer, q_text)], dtype=torch.long, device=device)
            z_text = format_query_text(probe.question, framing, zero_context=True)
            z_ids = torch.tensor([_encode_plain(tokenizer, z_text)], dtype=torch.long, device=device)

            z_out = greedy_generate_zero_context(
                model, tokenizer, z_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
            )
            z_ok, z_norm = normalize_and_match_answer(
                z_out.decoded_text, probe.expected, probe.answer_type
            )
            if z_ok:
                zero_hits += 1

            c_out = greedy_generate_cls_v2(
                intr_engine,
                model,
                tokenizer,
                sess,
                q_ids,
                query_symbols=[probe.symbol],
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
            )
            c_ok, c_norm = normalize_and_match_answer(
                c_out.decoded_text, probe.expected, probe.answer_type
            )
            if c_ok:
                cls_hits += 1

            f_row: Dict[str, Any] = {"available": False}
            kl_val: Optional[float] = None
            agreed: Optional[bool] = None
            if full_pre.ok:
                f_out = greedy_generate_full_kv(
                    model, tokenizer, full_pre, q_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids
                )
                f_ok, f_norm = normalize_and_match_answer(
                    f_out.decoded_text, probe.expected, probe.answer_type
                )
                if f_ok:
                    full_hits += 1
                agreed = c_norm == f_norm
                if agreed:
                    agree_hits += 1
                kl_val = kl_divergence_nats(f_out.first_logits, c_out.first_logits)
                if math.isfinite(kl_val):
                    kls.append(kl_val)
                    all_kls.append(kl_val)
                f_row = {
                    "available": True,
                    "raw_output": f_out.decoded_text,
                    "normalized": f_norm,
                    "exact_match": f_ok,
                    "latency_ms": round(f_out.latency_ms, 3),
                }

            row = {
                "variant": variant_name,
                "probe_id": probe.probe_id,
                "category": probe.category,
                "depth_frac": probe.depth_frac,
                "expected": probe.expected,
                "span_retained_in_hippocampus": reg.contains_text_span(
                    probe.symbol, tokenizer=tokenizer
                ),
                "full_kv": f_row,
                "cls_v2_intrinsic": {
                    "raw_output": c_out.decoded_text,
                    "normalized": c_norm,
                    "exact_match": c_ok,
                    "escalated": c_out.escalated,
                    "latency_ms": round(c_out.latency_ms, 3),
                },
                "zero_context": {
                    "raw_output": z_out.decoded_text,
                    "normalized": z_norm,
                    "exact_match": z_ok,
                },
                "cls_vs_full_agreed": agreed,
                "next_token_kl_nats": (
                    round(kl_val, 6) if (kl_val is not None and math.isfinite(kl_val)) else None
                ),
            }
            probe_rows.append(row)
            all_probes.append(row)

        n_v = max(1, len(probes))
        total_probes += len(probes)
        total_cls_hits += cls_hits
        total_zero_hits += zero_hits
        if full_pre.ok:
            total_full_hits += full_hits
            total_full_avail += len(probes)
            total_agree_hits += agree_hits

        variants[variant_name] = {
            "context_tokens": int(ctx_ids.shape[1]),
            "full_kv_status": "OK" if full_pre.ok else ("OOM" if full_pre.oom else "SKIPPED_OR_ERR"),
            "full_kv_accuracy": (round(full_hits / n_v, 4) if full_pre.ok else None),
            "cls_v2_intrinsic_accuracy": round(cls_hits / n_v, 4),
            "zero_context_accuracy": round(zero_hits / n_v, 4),
            "cls_vs_full_agreement": (round(agree_hits / n_v, 4) if full_pre.ok else None),
            "mean_next_token_kl_nats": (round(statistics.mean(kls), 6) if kls else None),
            "prefill_plus_materialize_ms": round(cls_ms, 3),
            "register_bytes": int(reg.exact_bytes()),
            "probes": probe_rows,
        }
        del sess, reg, full_pre
        _cleanup_device(device)

    # Check both polarity flips (French negation No -> Yes and SQL policy DENY -> ALLOW)
    orig_by_cat = {p["category"]: p for p in variants["original"]["probes"]}
    flip_by_cat = {p["category"]: p for p in variants["flipped"]["probes"]}
    cls_flips = 0
    full_flips = 0
    for cat in ("french_negation", "sql_policy_fork"):
        po = orig_by_cat.get(cat)
        pf = flip_by_cat.get(cat)
        if po and pf:
            if (
                po["cls_v2_intrinsic"]["exact_match"]
                and pf["cls_v2_intrinsic"]["exact_match"]
                and po["cls_v2_intrinsic"]["normalized"] != pf["cls_v2_intrinsic"]["normalized"]
            ):
                cls_flips += 1
            if (
                po["full_kv"].get("available")
                and pf["full_kv"].get("available")
                and po["full_kv"]["exact_match"]
                and pf["full_kv"]["exact_match"]
                and po["full_kv"]["normalized"] != pf["full_kv"]["normalized"]
            ):
                full_flips += 1

    n_all = max(1, total_probes)
    out = {
        "suite": "intrinsic_zero_regex",
        "salience_mode": "intrinsic",
        "zero_regex_enforced": True,
        "context_tokens": last_ctx_tokens,
        "offset_mode": last_offset_mode,
        "full_kv_status": "OK" if total_full_avail == total_probes else "PARTIAL_OR_SKIPPED",
        "full_kv_accuracy": (round(total_full_hits / total_full_avail, 4) if total_full_avail else None),
        "cls_v2_intrinsic_accuracy": round(total_cls_hits / n_all, 4),
        "zero_context_accuracy": round(total_zero_hits / n_all, 4),
        "flipped_zero_context_accuracy": variants["flipped"]["zero_context_accuracy"],
        "flipped_cls_v2_intrinsic_accuracy": variants["flipped"]["cls_v2_intrinsic_accuracy"],
        "cls_vs_full_agreement": (round(total_agree_hits / total_full_avail, 4) if total_full_avail else None),
        "mean_next_token_kl_nats": (round(statistics.mean(all_kls), 6) if all_kls else None),
        "polarity_flip_sensitivity": {
            "total_polarity_flips": 2,
            "cls_v2_intrinsic_flips_detected": cls_flips,
            "full_kv_flips_detected": full_flips,
        },
        "prefill_plus_materialize_ms": round(total_cls_ms, 3),
        "register_bytes": last_reg_bytes,
        "physical_tensor_bytes": last_phys_bytes,
        "cls_peak_vram_bytes": last_peak_vram,
        "variants": variants,
        "probes": all_probes,
    }
    return out


# ---------------------------------------------------------------------------
# Suite F — 5-Way Neocortex vs. Hippocampus Ablation & Steady-State VRAM
# ---------------------------------------------------------------------------


def _current_vram_bytes(device: torch.device) -> int:
    if device.type == "cuda":
        torch.cuda.synchronize()
        return int(torch.cuda.memory_allocated())
    return 0


def build_real_code_continuation_corpus(
    target_prefix_tokens: int,
    continuation_tokens: int,
    tokenizer: Any,
) -> Tuple[str, List[int], Optional[List[Tuple[int, int]]], str, List[int], List[str]]:
    """Build a strictly non-synthetic real Python codebase prefix + held-out continuation.

    Concatenates real source files from `hybrid_cls_v2/` so the prefix ends cleanly inside
    `engine.py`, and holds out the strictly subsequent `continuation_tokens` of `engine.py`
    (never seen during prefill) to measure diffuse continuation NLL, PPL, and KL vs. Full KV.
    """
    pkg_dir = _REPO_ROOT / "hybrid_cls_v2"
    ordered_files = [
        "config.py",
        "spill_boundary.py",
        "model_compat.py",
        "hippocampus.py",
        "neocortex.py",
        "semantic_salience.py",
        "serving_router.py",
        "router.py",
        "engine.py",
    ]
    chunks: List[str] = []
    used_files: List[str] = []
    for fname in ordered_files:
        fpath = pkg_dir / fname
        if fpath.is_file():
            chunks.append(f"# FILE: hybrid_cls_v2/{fname}\n" + fpath.read_text(encoding="utf-8") + "\n\n")
            used_files.append(f"hybrid_cls_v2/{fname}")

    full_src = "".join(chunks)
    if not full_src:
        raise RuntimeError(f"No source files found under {pkg_dir}")

    # Hold out the final `continuation_tokens` of `engine.py` (never overlapping prefix!)
    engine_text = chunks[-1]
    engine_ids = _encode_plain(tokenizer, engine_text)
    cont_len = min(int(continuation_tokens), max(64, len(engine_ids) // 4))
    cont_ids = engine_ids[-cont_len:]

    # Build prefix strictly BEFORE the held-out continuation slice
    prefix_body = "".join(chunks[:-1]) + _decode_plain(
        tokenizer, engine_ids[:-cont_len], skip_special_tokens=False
    )
    all_pref_ids, all_pref_offs, offset_mode = encode_with_exact_offsets(tokenizer, prefix_body)

    # Keep the LAST `target_prefix_tokens` immediately preceding the held-out continuation
    if len(all_pref_ids) > int(target_prefix_tokens):
        cut = len(all_pref_ids) - int(target_prefix_tokens)
        pref_ids = all_pref_ids[cut:]
        if all_pref_offs is not None:
            base_char = all_pref_offs[cut][0]
            pref_text = prefix_body[base_char:]
            pref_offs: Optional[List[Tuple[int, int]]] = [
                (max(0, s - base_char), max(0, e - base_char)) for (s, e) in all_pref_offs[cut:]
            ]
        else:
            pref_text = _decode_plain(tokenizer, pref_ids, skip_special_tokens=False)
            pref_offs = None
    else:
        pref_ids = all_pref_ids
        pref_text = prefix_body
        pref_offs = all_pref_offs

    return pref_text, pref_ids, pref_offs, offset_mode, cont_ids, used_files


@torch.no_grad()
def _eval_continuation_nll_and_kl(
    model: nn.Module,
    cont_ids: torch.Tensor,
    *,
    initial_past_kv: Any,
    initial_pos_offset: int,
    device: torch.device,
    eval_chunk: int = 128,
    ref_log_probs_cpu: Optional[torch.Tensor] = None,
    return_log_probs_cpu: bool = False,
) -> Tuple[Dict[str, float], Optional[torch.Tensor]]:
    """Compute exact held-out continuation NLL, PPL, and per-token KL(P_full || P_method)."""
    T = int(cont_ids.shape[1])
    if T < 2:
        raise ValueError(f"Continuation must have >= 2 tokens, got {T}")

    cur_kv = initial_past_kv
    pos = int(initial_pos_offset)
    nll_sum = 0.0
    kl_sum = 0.0
    n_scored = 0
    saved_lps: List[torch.Tensor] = []

    idx = 0
    while idx < T:
        end = min(T, idx + max(16, int(eval_chunk)))
        chunk = cont_ids[:, idx:end]
        logits, cur_kv = _forward_step(
            model,
            chunk,
            past_kv=cur_kv,
            pos_offset=pos,
            use_cache=True,
            device=device,
        )
        pos += end - idx

        # Score tokens inside this chunk that have a next target in cont_ids
        # Token at global position g predicts cont_ids[:, g + 1] (for g in 0 .. T - 2)
        g_start = idx
        g_end = min(end, T - 1)
        if g_end > g_start:
            local_n = g_end - g_start
            pred_logits = logits[0, :local_n, :].float()
            targets = cont_ids[0, g_start + 1 : g_end + 1]
            lps = F.log_softmax(pred_logits, dim=-1)
            tok_nll = -lps.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            nll_sum += float(tok_nll.sum().item())
            n_scored += local_n

            if ref_log_probs_cpu is not None:
                ref_lp = ref_log_probs_cpu[g_start:g_end].to(device=device, dtype=torch.float32)
                ref_p = ref_lp.exp()
                kl_tok = (ref_p * (ref_lp - lps)).sum(dim=-1).clamp(min=0.0)
                kl_sum += float(kl_tok.sum().item())
                del ref_lp, ref_p, kl_tok

            if return_log_probs_cpu:
                saved_lps.append(lps.to(device="cpu", dtype=torch.bfloat16))

            del pred_logits, lps, tok_nll
        del logits
        idx = end

    del cur_kv
    mean_nll = nll_sum / max(1, n_scored)
    metrics: Dict[str, float] = {
        "tokens_scored": float(n_scored),
        "mean_nll_nats": round(mean_nll, 6),
        "perplexity": round(math.exp(min(mean_nll, 30.0)), 4),
    }
    if ref_log_probs_cpu is not None:
        metrics["mean_kl_vs_full_kv_nats"] = round(kl_sum / max(1, n_scored), 6)

    out_lps = torch.cat(saved_lps, dim=0) if (return_log_probs_cpu and saved_lps) else None
    return metrics, out_lps


def run_suite_f_neocortex_ablation(
    model: nn.Module,
    tokenizer: Any,
    base_cls_cfg: CLSV2Config,
    framing: ChatFraming,
    stop_ids: Set[int],
    ablation_lengths: Sequence[int],
    continuation_tokens: int,
    max_new_tokens: int,
    full_kv_max_length: Optional[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Run Suite F: 5-Way Live Ablation isolating Neocortex (ttt=1) vs. Hippocampus-Only (ttt=0),
    cold-register vs. hot-session memory accounting, and unrelated general capability retention.

    Evaluates 5 configurations on the exact same real multi-file Python codebase prefix and
    strictly held-out 512-token continuation of `engine.py`:
      1. `full_kv`          — Exact O(L) KV-cache upper bound
      2. `zero_context`     — No-context lower bound (0 B)
      3. `hippocampus_only` — `ttt_steps=0`, `max_hippocampus_tokens=1536` (extractive KV only)
      4. `neocortex_only`   — `ttt_steps=1`, `max_hippocampus_tokens=0` (27.19 MiB LoRA Delta W ONLY)
      5. `hybrid_cls_v2`    — `ttt_steps=1`, `max_hippocampus_tokens=1536` (full Hybrid CLS-v2)

    Also evaluates 5 unrelated general-capability prompts (math, geography, chemistry, logic,
    algorithms) with the untouched base model vs. with the adapted Neocortex LoRA ACTIVE.
    """
    general_probes = [
        QAProbe(
            probe_id="gen_math_mul",
            category="math",
            depth_frac=0.0,
            symbol="391",
            question="What is 17 * 23? Reply with the integer only.",
            expected="391",
            answer_type="number",
        ),
        QAProbe(
            probe_id="gen_geo_japan",
            category="geography",
            depth_frac=0.0,
            symbol="Tokyo",
            question="What is the capital city of Japan? Reply with the city name only.",
            expected="Tokyo",
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="gen_chem_gold",
            category="chemistry",
            depth_frac=0.0,
            symbol="Au",
            question="What is the chemical symbol for gold? Reply with the symbol only.",
            expected="Au",
            answer_type="exact_id",
        ),
        QAProbe(
            probe_id="gen_logic_syllogism",
            category="logic",
            depth_frac=0.0,
            symbol="No",
            question=(
                "If all roses are flowers and some flowers fade quickly, does it logically follow "
                "that all roses fade quickly? Answer Yes or No only."
            ),
            expected="No",
            answer_type="yes_no",
        ),
        QAProbe(
            probe_id="gen_algo_bsearch",
            category="algorithms",
            depth_frac=0.0,
            symbol="O(log n)",
            question=(
                "What is the worst-case time complexity of binary search on a sorted array of n "
                "elements? Reply in Big-O notation only, e.g. O(n)."
            ),
            expected="O(log n)",
            answer_type="exact_id",
        ),
    ]
    # Pre-evaluate untouched base model on the 5 unrelated general capability prompts
    base_gen_outputs: Dict[str, Tuple[bool, str, str, torch.Tensor]] = {}
    for gp in general_probes:
        q_txt = format_query_text(gp.question, framing, zero_context=True)
        q_t = torch.tensor([_encode_plain(tokenizer, q_txt)], dtype=torch.long, device=device)
        g_out = greedy_generate_zero_context(
            model, tokenizer, q_t, max_new_tokens=min(16, int(max_new_tokens)), stop_ids=stop_ids
        )
        ok, norm = normalize_and_match_answer(g_out.decoded_text, gp.expected, gp.answer_type)
        base_gen_outputs[gp.probe_id] = (ok, norm, g_out.decoded_text, g_out.first_logits)

    results_by_length: List[Dict[str, Any]] = []
    extractor = SiteTableExtractor()

    for L in ablation_lengths:
        pref_text, pref_ids_list, pref_offs, offset_mode, cont_ids_list, used_files = (
            build_real_code_continuation_corpus(
                target_prefix_tokens=int(L),
                continuation_tokens=int(continuation_tokens),
                tokenizer=tokenizer,
            )
        )
        pref_ids = torch.tensor([pref_ids_list], dtype=torch.long, device=device)
        cont_ids = torch.tensor([cont_ids_list], dtype=torch.long, device=device)
        actual_L = int(pref_ids.shape[1])
        sites = extractor.extract(pref_text, language="code")

        # 1. Exact Full O(L) KV baseline
        skip_full = full_kv_max_length is not None and actual_L > int(full_kv_max_length)
        ref_lps_cpu: Optional[torch.Tensor] = None
        full_entry: Dict[str, Any]
        if skip_full:
            full_entry = {"status": "SKIPPED"}
        else:
            full_pre = prefill_full_kv_chunked(model, pref_ids, chunk_size=base_cls_cfg.chunk_size)
            if full_pre.ok and full_pre.base_kv_cpu is not None:
                _cleanup_device(device)
                kv_gpu = _clone_cache_obj(full_pre.base_kv_cpu, device=device)
                full_steady_vram = _current_vram_bytes(device)
                full_metrics, ref_lps_cpu = _eval_continuation_nll_and_kl(
                    model,
                    cont_ids,
                    initial_past_kv=kv_gpu,
                    initial_pos_offset=actual_L,
                    device=device,
                    return_log_probs_cpu=True,
                )
                del kv_gpu
                full_entry = {
                    "status": "OK",
                    "persistent_session_bytes": int(full_pre.kv_bytes),
                    "prefill_peak_vram_bytes": int(full_pre.peak_vram_bytes),
                    "serving_steady_vram_bytes": int(full_steady_vram),
                    "prefill_ms": round(full_pre.prefill_ms, 3),
                    **full_metrics,
                }
            else:
                full_entry = {"status": "OOM" if full_pre.oom else "ERR", "error": full_pre.error}
            del full_pre
            _cleanup_device(device)

        # 2. Zero-context lower bound (0 B)
        _cleanup_device(device)
        zero_steady_vram = _current_vram_bytes(device)
        zero_metrics, _ = _eval_continuation_nll_and_kl(
            model,
            cont_ids,
            initial_past_kv=None,
            initial_pos_offset=0,
            device=device,
            ref_log_probs_cpu=ref_lps_cpu,
        )
        zero_entry: Dict[str, Any] = {
            "persistent_session_bytes": 0,
            "serving_steady_vram_bytes": int(zero_steady_vram),
            **zero_metrics,
        }

        # 3-5. CLS-v2 ablations: hippocampus_only (ttt=0), neocortex_only (hip=0), hybrid_cls_v2 (both)
        ablation_specs = (
            ("hippocampus_only", 0, int(base_cls_cfg.max_hippocampus_tokens), sites),
            ("neocortex_only", max(1, int(base_cls_cfg.ttt_steps)), 0, None),
            (
                "hybrid_cls_v2",
                max(1, int(base_cls_cfg.ttt_steps)),
                int(base_cls_cfg.max_hippocampus_tokens),
                sites,
            ),
        )
        ablation_out: Dict[str, Any] = {}
        for name, ttt_steps_k, max_hip_k, site_arg in ablation_specs:
            cfg_k = CLSV2Config(
                budget_bytes=int(base_cls_cfg.budget_bytes),
                salience_mode=str(base_cls_cfg.salience_mode),
                ttt_steps=int(ttt_steps_k),
                chunk_size=int(base_cls_cfg.chunk_size),
                chunk_overlap=int(base_cls_cfg.chunk_overlap),
                ttt_micro_chunk_size=int(base_cls_cfg.ttt_micro_chunk_size),
                lm_head_chunk_size=int(base_cls_cfg.lm_head_chunk_size),
                session_cache_kv=True,
                kv_quant_bits=int(base_cls_cfg.kv_quant_bits),
                max_hippocampus_tokens=int(max_hip_k),
            )
            eng_k = CLSV2Engine(cfg_k)
            _cleanup_device(device)
            _reset_peak_vram(device)
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            reg_k = eng_k.prefill(
                model,
                pref_ids,
                source_text=pref_text,
                site_table=site_arg,
                repo_id=f"suite-f-{name}-{actual_L}",
                offset_mapping=pref_offs,
            )
            sess_k = eng_k.materialize_session(model, reg_k, device=device)
            _sync_if_cuda(device)
            prefill_plus_mat_ms = (time.perf_counter() - t0) * 1000.0
            prefill_peak_vram = _peak_vram_bytes(device)

            # Measure POST-PREFILL steady-state serving VRAM (transient autograd freed!)
            _cleanup_device(device)
            serving_steady_vram = _current_vram_bytes(device)

            past_kv_k: Any = None
            pos_off_k = 0
            if sess_k.hippocampus_token_count > 0:
                past_kv_k = sess_k.hippocampus_kv.materialize_for_query(device=device)
                if past_kv_k is not None:
                    pos_off_k = int(sess_k.hippocampus_token_count)

            # Measure explicit cold-register vs. hot materialized GPU session bytes
            hot_adapter_bytes = int(measure_physical_tensor_bytes(sess_k.neocortex_adapters))
            hot_kv_bytes = int(sess_k.session_kv_bytes())
            hot_session_total_bytes = hot_adapter_bytes + hot_kv_bytes

            with eng_k.neocortex.apply_adapters(model, sess_k.neocortex_adapters, scale=1.0):
                m_k, _ = _eval_continuation_nll_and_kl(
                    model,
                    cont_ids,
                    initial_past_kv=past_kv_k,
                    initial_pos_offset=pos_off_k,
                    device=device,
                    ref_log_probs_cpu=ref_lps_cpu,
                )
            del past_kv_k

            # On `neocortex_only`, also evaluate the 5 unrelated general-capability prompts WITH LoRA ACTIVE!
            gen_retention: Optional[Dict[str, Any]] = None
            if name == "neocortex_only":
                gen_rows: List[Dict[str, Any]] = []
                base_hits = 0
                adapt_hits = 0
                gen_kls: List[float] = []
                with eng_k.neocortex.apply_adapters(model, sess_k.neocortex_adapters, scale=1.0):
                    for gp in general_probes:
                        q_txt = format_query_text(gp.question, framing, zero_context=True)
                        q_t = torch.tensor(
                            [_encode_plain(tokenizer, q_txt)], dtype=torch.long, device=device
                        )
                        a_out = greedy_generate_zero_context(
                            model,
                            tokenizer,
                            q_t,
                            max_new_tokens=min(16, int(max_new_tokens)),
                            stop_ids=stop_ids,
                        )
                        a_ok, a_norm = normalize_and_match_answer(
                            a_out.decoded_text, gp.expected, gp.answer_type
                        )
                        b_ok, b_norm, b_raw, b_logits = base_gen_outputs[gp.probe_id]
                        if b_ok:
                            base_hits += 1
                        if a_ok:
                            adapt_hits += 1
                        g_kl = kl_divergence_nats(b_logits, a_out.first_logits)
                        if math.isfinite(g_kl):
                            gen_kls.append(g_kl)
                        gen_rows.append(
                            {
                                "probe_id": gp.probe_id,
                                "category": gp.category,
                                "expected": gp.expected,
                                "base_exact_match": b_ok,
                                "base_output": b_raw,
                                "adapted_exact_match": a_ok,
                                "adapted_output": a_out.decoded_text,
                                "agreed": (b_norm == a_norm),
                                "kl_drift_vs_base_nats": (
                                    round(g_kl, 6) if math.isfinite(g_kl) else None
                                ),
                            }
                        )
                n_g = max(1, len(general_probes))
                gen_retention = {
                    "base_accuracy": round(base_hits / n_g, 4),
                    "adapted_active_lora_accuracy": round(adapt_hits / n_g, 4),
                    "mean_kl_drift_vs_base_nats": (
                        round(statistics.mean(gen_kls), 6) if gen_kls else None
                    ),
                    "probes": gen_rows,
                }

            nll_zero = float(zero_entry["mean_nll_nats"])
            nll_full = float(full_entry["mean_nll_nats"]) if full_entry.get("status") == "OK" else None
            nll_k = float(m_k["mean_nll_nats"])
            rec_pct: Optional[float] = None
            if nll_full is not None and (nll_zero - nll_full) > 1e-6:
                rec_pct = round(100.0 * (nll_zero - nll_k) / (nll_zero - nll_full), 2)

            ablation_out[name] = {
                "ttt_steps": int(ttt_steps_k),
                "max_hippocampus_tokens": int(max_hip_k),
                "hippocampus_valid_tokens": int(reg_k.hippocampus.num_valid_tokens),
                "cold_register_bytes": int(reg_k.exact_bytes()),
                "persistent_session_bytes": int(reg_k.exact_bytes()),
                "neocortex_bytes": int(reg_k.neocortex.exact_bytes()),
                "hippocampus_bytes": int(reg_k.hippocampus_bytes()),
                "hot_neocortex_adapter_bytes": hot_adapter_bytes,
                "hot_hippocampus_kv_bytes": hot_kv_bytes,
                "hot_session_total_bytes": hot_session_total_bytes,
                "prefill_plus_materialize_ms": round(prefill_plus_mat_ms, 3),
                "prefill_peak_vram_bytes": int(prefill_peak_vram),
                "serving_steady_vram_bytes": int(serving_steady_vram),
                "ttt_steps_run": float(reg_k.meta.get("ttt_steps_run", 0.0)),
                "ttt_chunks_habituated": float(reg_k.meta.get("ttt_chunks_habituated", 0.0)),
                "ttt_max_delta_fro_norm": round(float(reg_k.meta.get("ttt_max_delta_fro_norm", 0.0)), 6),
                "ttt_trust_region_clamps": float(reg_k.meta.get("ttt_trust_region_clamps", 0.0)),
                "nll_gain_vs_zero_context_nats": round(nll_zero - nll_k, 6),
                "nll_recovery_vs_full_kv_pct": rec_pct,
                **({"general_capability_retention": gen_retention} if gen_retention is not None else {}),
                **m_k,
            }
            del sess_k, reg_k, eng_k
            _cleanup_device(device)

        del ref_lps_cpu
        _cleanup_device(device)

        # Direct paired Neocortex contribution deltas
        neo_vs_zero_nll_drop = round(
            float(zero_entry["mean_nll_nats"]) - float(ablation_out["neocortex_only"]["mean_nll_nats"]),
            6,
        )
        hybrid_vs_hip_nll_drop = round(
            float(ablation_out["hippocampus_only"]["mean_nll_nats"])
            - float(ablation_out["hybrid_cls_v2"]["mean_nll_nats"]),
            6,
        )
        neo_vs_zero_kl_drop = None
        hybrid_vs_hip_kl_drop = None
        if "mean_kl_vs_full_kv_nats" in zero_entry:
            neo_vs_zero_kl_drop = round(
                float(zero_entry["mean_kl_vs_full_kv_nats"])
                - float(ablation_out["neocortex_only"]["mean_kl_vs_full_kv_nats"]),
                6,
            )
            hybrid_vs_hip_kl_drop = round(
                float(ablation_out["hippocampus_only"]["mean_kl_vs_full_kv_nats"])
                - float(ablation_out["hybrid_cls_v2"]["mean_kl_vs_full_kv_nats"]),
                6,
            )

        results_by_length.append(
            {
                "prefix_tokens": actual_L,
                "continuation_tokens": int(cont_ids.shape[1]),
                "offset_mode": offset_mode,
                "source_files": used_files,
                "full_kv": full_entry,
                "zero_context": zero_entry,
                "hippocampus_only": ablation_out["hippocampus_only"],
                "neocortex_only": ablation_out["neocortex_only"],
                "hybrid_cls_v2": ablation_out["hybrid_cls_v2"],
                "neocortex_contribution_deltas": {
                    "neocortex_only_nll_drop_vs_zero_nats": neo_vs_zero_nll_drop,
                    "hybrid_nll_drop_vs_hippocampus_only_nats": hybrid_vs_hip_nll_drop,
                    "neocortex_only_kl_drop_vs_zero_nats": neo_vs_zero_kl_drop,
                    "hybrid_kl_drop_vs_hippocampus_only_nats": hybrid_vs_hip_kl_drop,
                },
            }
        )

    return {
        "suite": "neocortex_ablation",
        "corpus": "real_hybrid_cls_v2_python_source",
        "lengths_tested": [int(L) for L in ablation_lengths],
        "results_by_length": results_by_length,
    }


# ---------------------------------------------------------------------------
# Main Suite Orchestrator & CLI
# ---------------------------------------------------------------------------


def _parse_int_csv(raw: Optional[str], default: Sequence[int]) -> List[int]:
    if not raw:
        return [int(x) for x in default]
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_suites(raw: str) -> List[str]:
    if raw.strip().lower() == "all":
        return list(ALL_SUITES)
    out = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = [s for s in out if s not in ALL_SUITES]
    if unknown:
        raise ValueError(f"Unknown suites: {unknown}. Valid: {ALL_SUITES}")
    return out


def run_benchmark_suite(args: argparse.Namespace) -> Dict[str, Any]:
    suites = _parse_suites(args.suites)
    default_lengths = DEFAULT_DRY_RUN_LENGTHS if args.mode == "dry-run" else DEFAULT_GPU_LENGTHS
    lengths = _parse_int_csv(args.lengths, default_lengths)

    if args.doc_lengths:
        doc_lengths = _parse_int_csv(args.doc_lengths, [])
    elif args.mode == "dry-run":
        doc_lengths = [min(lengths)]
    else:
        mid_16_32 = [L for L in lengths if 16384 <= L <= 32768]
        ge_16k = [L for L in lengths if L >= 16384]
        doc_lengths = mid_16_32 if mid_16_32 else (ge_16k[:2] if ge_16k else [max(lengths)])

    code_length = int(args.code_length) if args.code_length else (
        min(lengths) if args.mode == "dry-run" else (16384 if 16384 in lengths else lengths[0])
    )
    telemetry_length = int(args.telemetry_length) if args.telemetry_length else code_length
    intrinsic_length = int(args.intrinsic_length) if args.intrinsic_length else code_length
    chunk_size = int(args.chunk_size) if args.chunk_size else (512 if args.mode == "dry-run" else 1024)
    num_timed_queries = int(args.num_timed_queries) if args.num_timed_queries else (
        3 if args.mode == "dry-run" else 10
    )

    if args.mode == "dry-run":
        torch.manual_seed(int(args.seed))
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
    else:
        device = torch.device("cuda")
        max_len_needed = (
            max(lengths + doc_lengths + [code_length, telemetry_length, intrinsic_length]) + 1024
        )
        model, tokenizer, model_label = load_gpu_model_for_suite(
            model_id=args.model_id,
            model_revision=args.model_revision,
            checkpoint=args.checkpoint,
            load_in_4bit=not args.no_4bit,
            max_seq_length=max_len_needed,
        )

    framing = build_chat_framing(tokenizer)
    stop_ids = get_stop_token_ids(model, tokenizer)

    salience_mode = str(getattr(args, "salience_mode", "hybrid") or "hybrid")
    cls_cfg = CLSV2Config(
        budget_bytes=int(args.budget_bytes),
        salience_mode=salience_mode,
        ttt_steps=int(args.ttt_steps),
        chunk_size=chunk_size,
        chunk_overlap=64 if salience_mode == "intrinsic" else 32,
        ttt_micro_chunk_size=int(args.ttt_micro_chunk_size),
        lm_head_chunk_size=int(args.lm_head_chunk_size),
        session_cache_kv=True,
        kv_quant_bits=int(args.kv_quant_bits),
    )
    engine = CLSV2Engine(cls_cfg)
    if salience_mode == "intrinsic":
        def _forbid_suite_plugins(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(
                "SiteTableExtractor.extract() MUST NOT be called when --salience-mode=intrinsic!"
            )

        engine.router.site_extractor.extract = _forbid_suite_plugins  # type: ignore[method-assign]

    t_all0 = time.perf_counter()
    suite_outputs: Dict[str, Any] = {}

    if "ruler_niah" in suites:
        _log_progress(f"Suite A (ruler_niah): lengths={lengths}")
        suite_outputs["ruler_niah"] = run_suite_a_ruler_niah(
            model=model,
            tokenizer=tokenizer,
            engine=engine,
            framing=framing,
            stop_ids=stop_ids,
            lengths=lengths,
            max_new_tokens=int(args.max_new_tokens),
            full_kv_max_length=args.full_kv_max_length,
            device=device,
            seed=int(args.seed),
        )

    if "code_qa" in suites:
        _log_progress(f"Suite B (code_qa): code_length={code_length}")
        suite_outputs["code_qa"] = run_suite_b_code_qa(
            model=model,
            tokenizer=tokenizer,
            engine=engine,
            framing=framing,
            stop_ids=stop_ids,
            code_length=code_length,
            max_new_tokens=int(args.max_new_tokens),
            full_kv_max_length=args.full_kv_max_length,
            device=device,
            seed=int(args.seed),
        )

    if "document_qa" in suites:
        _log_progress(f"Suite C (document_qa): doc_lengths={doc_lengths}")
        suite_outputs["document_qa"] = run_suite_c_document_qa(
            model=model,
            tokenizer=tokenizer,
            engine=engine,
            framing=framing,
            stop_ids=stop_ids,
            doc_lengths=doc_lengths,
            max_new_tokens=int(args.max_new_tokens),
            full_kv_max_length=args.full_kv_max_length,
            device=device,
            seed=int(args.seed),
        )

    if "throughput_and_latency" in suites:
        _log_progress(f"Suite D (throughput_and_latency): telemetry_length={telemetry_length}")
        suite_outputs["throughput_and_latency"] = run_suite_d_throughput_and_latency(
            model=model,
            tokenizer=tokenizer,
            engine=engine,
            framing=framing,
            stop_ids=stop_ids,
            telemetry_length=telemetry_length,
            num_timed_queries=num_timed_queries,
            max_new_tokens=int(args.max_new_tokens),
            full_kv_max_length=args.full_kv_max_length,
            device=device,
            seed=int(args.seed),
        )

    if "intrinsic_zero_regex" in suites:
        _log_progress(f"Suite E (intrinsic_zero_regex): intrinsic_length={intrinsic_length}")
        suite_outputs["intrinsic_zero_regex"] = run_suite_e_intrinsic_zero_regex(
            model=model,
            tokenizer=tokenizer,
            base_cls_cfg=cls_cfg,
            framing=framing,
            stop_ids=stop_ids,
            intrinsic_length=intrinsic_length,
            max_new_tokens=int(args.max_new_tokens),
            full_kv_max_length=args.full_kv_max_length,
            device=device,
        )

    if "neocortex_ablation" in suites:
        abl_lens = doc_lengths if doc_lengths else [code_length]
        cont_toks = 128 if args.mode == "dry-run" else 512
        _log_progress(f"Suite F (neocortex_ablation): lengths={abl_lens} cont={cont_toks}")
        suite_outputs["neocortex_ablation"] = run_suite_f_neocortex_ablation(
            model=model,
            tokenizer=tokenizer,
            base_cls_cfg=cls_cfg,
            framing=framing,
            stop_ids=stop_ids,
            ablation_lengths=abl_lens,
            continuation_tokens=cont_toks,
            max_new_tokens=int(args.max_new_tokens),
            full_kv_max_length=args.full_kv_max_length,
            device=device,
        )

    total_wall_s = time.perf_counter() - t_all0

    # Compact executive summary across executed suites
    summary: Dict[str, Any] = {
        "suites_executed": suites,
        "total_wall_seconds": round(total_wall_s, 3),
    }
    if "ruler_niah" in suite_outputs:
        rows = suite_outputs["ruler_niah"]["results_by_length"]
        summary["ruler_niah"] = {
            "register_bytes_o1_flat": suite_outputs["ruler_niah"]["register_bytes_strictly_o1_flat"],
            "cls_v2_acc_by_len": {str(r["context_tokens"]): r["cls_v2"]["accuracy"] for r in rows},
            "full_kv_acc_by_len": {str(r["context_tokens"]): r["full_kv"]["accuracy"] for r in rows},
            "zero_ctx_acc_by_len": {str(r["context_tokens"]): r["zero_context"]["accuracy"] for r in rows},
        }
    if "code_qa" in suite_outputs:
        c = suite_outputs["code_qa"]
        summary["code_qa"] = {
            "clean_cls_v2_raw_acc": c["variants"]["clean"]["cls_v2_raw_accuracy"],
            "clean_cls_v2_e2e_fail_closed_acc": c["variants"]["clean"]["cls_v2_e2e_fail_closed_accuracy"],
            "defect_cls_v2_raw_acc": c["variants"]["defect"]["cls_v2_raw_accuracy"],
            "defect_cls_v2_e2e_fail_closed_acc": c["variants"]["defect"]["cls_v2_e2e_fail_closed_accuracy"],
            "clean_full_kv_acc": c["variants"]["clean"]["full_kv_accuracy"],
            "defect_full_kv_acc": c["variants"]["defect"]["full_kv_accuracy"],
            "cls_v2_flips_detected": c["logic_flip_sensitivity"]["cls_v2_flips_detected"],
            "cls_v2_e2e_flips_detected": c["logic_flip_sensitivity"]["cls_v2_e2e_flips_detected"],
            "spill_audit_passed": c["fail_closed_spill_audit"]["passed"],
            "silent_false_passes": c["fail_closed_spill_audit"]["silent_false_passes"],
        }
    if "document_qa" in suite_outputs:
        d_rows = suite_outputs["document_qa"]["results_by_length"]
        summary["document_qa"] = {
            "register_bytes_o1_flat_all": all(r["register_bytes_flat_o1"] for r in d_rows),
            "before_cls_v2_acc": {
                str(r["context_tokens"]): r["before_update_diff"]["cls_v2_accuracy"] for r in d_rows
            },
            "after_cls_v2_acc": {
                str(r["context_tokens"]): r["after_update_diff"]["cls_v2_accuracy"] for r in d_rows
            },
            "update_diff_speedup_by_len": {
                str(r["context_tokens"]): r["update_diff_speedup_vs_full_prefill"] for r in d_rows
            },
        }
    if "throughput_and_latency" in suite_outputs:
        t = suite_outputs["throughput_and_latency"]
        summary["throughput_and_latency"] = {
            "causal_conv1d_active": t["kernels"]["causal_conv1d"]["available"],
            "flash_attn_active": t["kernels"]["flash_attn"]["available"],
            "cls_v2_prefill_tok_per_s": t["cls_v2"]["prefill_tok_per_s"],
            "cls_v2_materialize_ms": t["cls_v2"]["materialize_session_ms"],
            "cls_v2_update_diff_ms": t["cls_v2"]["update_diff_ms"],
            "cls_v2_query_p50_ms": t["cls_v2"]["query_p50_ms"],
            "full_kv_query_p50_ms": t["full_kv"].get("query_p50_ms"),
            "query_p50_speedup": t["query_p50_speedup_cls_vs_full"],
        }
    if "intrinsic_zero_regex" in suite_outputs:
        e = suite_outputs["intrinsic_zero_regex"]
        summary["intrinsic_zero_regex"] = {
            "zero_regex_enforced": e["zero_regex_enforced"],
            "context_tokens": e["context_tokens"],
            "cls_v2_intrinsic_acc": e["cls_v2_intrinsic_accuracy"],
            "full_kv_acc": e["full_kv_accuracy"],
            "zero_ctx_acc": e["zero_context_accuracy"],
            "cls_vs_full_agreement": e["cls_vs_full_agreement"],
            "mean_next_token_kl_nats": e["mean_next_token_kl_nats"],
        }

    if "neocortex_ablation" in suite_outputs:
        f_rows = suite_outputs["neocortex_ablation"]["results_by_length"]
        summary["neocortex_ablation"] = {
            str(r["prefix_tokens"]): {
                "zero_nll": r["zero_context"]["mean_nll_nats"],
                "hippocampus_only_nll": r["hippocampus_only"]["mean_nll_nats"],
                "neocortex_only_nll": r["neocortex_only"]["mean_nll_nats"],
                "hybrid_cls_v2_nll": r["hybrid_cls_v2"]["mean_nll_nats"],
                "full_kv_nll": r["full_kv"].get("mean_nll_nats"),
                "neocortex_only_nll_drop_vs_zero": r["neocortex_contribution_deltas"][
                    "neocortex_only_nll_drop_vs_zero_nats"
                ],
                "hybrid_nll_drop_vs_hippocampus_only": r["neocortex_contribution_deltas"][
                    "hybrid_nll_drop_vs_hippocampus_only_nats"
                ],
                "hybrid_serving_steady_vram_gb": round(
                    r["hybrid_cls_v2"]["serving_steady_vram_bytes"] / (1024**3), 3
                ),
                "full_kv_serving_steady_vram_gb": (
                    round(r["full_kv"]["serving_steady_vram_bytes"] / (1024**3), 3)
                    if r["full_kv"].get("status") == "OK"
                    else None
                ),
            }
            for r in f_rows
        }

    report: Dict[str, Any] = {
        "schema": "hybrid_cls_v2.generative_suite.v040",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "model": model_label,
        "chat_framing": {
            "mode": framing.mode,
            "enable_thinking_disabled": framing.enable_thinking_disabled,
        },
        "cls_v2_config": {
            "budget_bytes": int(cls_cfg.budget_bytes),
            "salience_mode": str(cls_cfg.salience_mode),
            "zero_regex_enforced": bool(cls_cfg.salience_mode == "intrinsic"),
            "chunk_size": int(cls_cfg.chunk_size),
            "ttt_micro_chunk_size": int(cls_cfg.ttt_micro_chunk_size),
            "lm_head_chunk_size": int(cls_cfg.lm_head_chunk_size),
            "ttt_steps": int(cls_cfg.ttt_steps),
            "kv_quant_bits": int(cls_cfg.kv_quant_bits),
            "max_hippocampus_tokens": int(cls_cfg.max_hippocampus_tokens),
        },
        "max_new_tokens": int(args.max_new_tokens),
        "summary": summary,
        "suites": suite_outputs,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Hybrid CLS-v2 v0.4.0 End-to-End Generative Parity & Multi-Domain Benchmark Suite"
    )
    p.add_argument("--mode", choices=("dry-run", "gpu"), default="dry-run")
    p.add_argument("--model-id", type=str, default=PINNED_MODEL_ID)
    p.add_argument("--model-revision", type=str, default=PINNED_MODEL_REV)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument(
        "--lengths",
        type=str,
        default=None,
        help="Comma-separated context lengths for Suite A (default: 4096,8192 dry-run; 4096,16384,32768,65536 gpu)",
    )
    p.add_argument(
        "--code-length",
        type=int,
        default=None,
        help="Context length for Suite B multi-file code Q&A (default: 4096 dry-run; 16384 gpu)",
    )
    p.add_argument(
        "--doc-lengths",
        type=str,
        default=None,
        help="Comma-separated contract lengths for Suite C (default: 4096 dry-run; 16384,65536 gpu)",
    )
    p.add_argument(
        "--telemetry-length",
        type=int,
        default=None,
        help="Context length for Suite D throughput/latency telemetry (default: matches --code-length)",
    )
    p.add_argument(
        "--intrinsic-length",
        type=int,
        default=None,
        help="Context length for Suite E zero-regex intrinsic salience probe (default: matches --code-length)",
    )
    p.add_argument(
        "--full-kv-max-length",
        type=int,
        default=None,
        help="Optional explicit cap above which full_kv baseline is skipped instead of attempting GPU alloc",
    )
    p.add_argument(
        "--salience-mode",
        choices=("hybrid", "intrinsic"),
        default="hybrid",
        help="Hippocampus salience mode: 'hybrid' (neurosymbolic: intrinsic + plugins) or 'intrinsic' (pure neural, 0 regex/AST)",
    )
    p.add_argument("--budget-bytes", type=int, default=DEFAULT_BUDGET_BYTES)
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument(
        "--ttt-micro-chunk-size",
        type=int,
        default=0,
        help="Optional micro-chunk size for low-VRAM TTT gradient accumulation (0 = full chunk speed; 192 fits 35B prefill in 23.42 GiB)",
    )
    p.add_argument("--lm-head-chunk-size", type=int, default=128)
    p.add_argument("--ttt-steps", type=int, default=1)
    p.add_argument("--kv-quant-bits", type=int, choices=(4, 8), default=4)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--num-timed-queries", type=int, default=None)
    p.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated suites to run or 'all' (ruler_niah,code_qa,document_qa,throughput_and_latency,intrinsic_zero_regex)",
    )
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--output", type=str, default=None)
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_benchmark_suite(args)


if __name__ == "__main__":
    main()
