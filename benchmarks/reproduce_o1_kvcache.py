#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MIT-NC
"""Standalone Reproducibility Benchmark for Hybrid CLS-v2 O(1) Constant-Memory KV-Cache.

Sweeps realistic multi-file code repositories across configurable context lengths
(default: 4,096 -> 16,384 -> 65,536 -> 131,072 tokens), comparing Standard FP8/BF16 KV
against Hybrid CLS-v2 (32 MiB fixed O(1) register) and validating all 6 Hard Production Gates.

Modes:
  --mode dry-run  CPU hybrid GQA + Gated DeltaNet + MoE mini model exercising the exact
                  same CLSV2Engine code paths (<15s for --lengths 4096,16384).
  --mode gpu      Single-GPU HuggingFace causal LM benchmark (default:
                  gr0010/Qwen4-35B-A3B-TableFree@da45ea60c49a25fa8c31a6642eba17f201ae9544
                  on a 48 GB GPU, or any --model-id / local --checkpoint).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# Ensure sibling hybrid_cls_v2 package is importable whether installed editable or run in-tree.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _cand in (_REPO_ROOT, _THIS_DIR):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from hybrid_cls_v2 import (  # noqa: E402
    CLSV2Config,
    CLSV2Engine,
    CLSV2Register,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    SiteTableExtractor,
    discover_lora_targets,
    enforce_fp32_routers,
    measure_physical_tensor_bytes,
    verify_fp32_routers,
)

PINNED_MODEL_ID = "gr0010/Qwen4-35B-A3B-TableFree"
PINNED_MODEL_REV = "da45ea60c49a25fa8c31a6642eba17f201ae9544"
QWEN4_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)
DENSE_FALLBACK_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
DEFAULT_LENGTHS = (4096, 16384, 65536, 131072)
DEFAULT_BUDGET_BYTES = 32 * 1024 * 1024  # 32 MiB fixed O(1) register


# ---------------------------------------------------------------------------
# Byte-level tokenizer with HF-compatible interface (for --mode dry-run)
# ---------------------------------------------------------------------------
class ByteTokenizer:
    """Deterministic byte-level tokenizer mirroring HF chat-template API."""

    vocab_size = 256
    pad_token_id = 0
    eos_token_id = 10

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return bytes(int(t) % 256 for t in ids).decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> Any:
        if enable_thinking:
            raise ValueError("Benchmark serving requires enable_thinking=False")
        parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        rendered = "".join(parts)
        return self.encode(rendered) if tokenize else rendered


# ---------------------------------------------------------------------------
# Realistic multi-file repository & adversarial probe generator
# ---------------------------------------------------------------------------
@dataclass
class PlantedProbe:
    probe_id: str
    kind: str  # "logic_flip" | "buried_uuid"
    depth_frac: float
    symbol: str
    clean_snippet: str
    defect_snippet: str
    clean_marker: str
    defect_marker: str
    query_prompt: str


def _deterministic_hex16(seed_tag: str) -> str:
    return hashlib.sha256(seed_tag.encode("utf-8")).hexdigest()[:32]


def _make_service_module(idx: int) -> str:
    """Generate realistic non-security business-logic Python module boilerplate."""
    tiers = ("starter", "growth", "scale", "enterprise")
    regions = ("us-east-1", "us-west-2", "eu-central-1", "ap-southeast-2")
    tier = tiers[idx % len(tiers)]
    region = regions[idx % len(regions)]
    batch_size = 32 + (idx % 8) * 16
    return (
        f"# FILE: services/pipeline_{idx:04d}.py\n"
        f"# Region: {region} | Tier: {tier} | Batch: {batch_size}\n"
        f"def format_metrics_{idx:04d}(tenant, items, latency_ms):\n"
        f"    summary = {{\n"
        f"        'module': 'pipeline_{idx:04d}',\n"
        f"        'region': '{region}',\n"
        f"        'tier': '{tier}',\n"
        f"        'tenant': str(tenant).strip().lower(),\n"
        f"        'count': len(items),\n"
        f"        'batch_size': {batch_size},\n"
        f"        'latency_ms': round(float(latency_ms), 2),\n"
        f"    }}\n"
        f"    labels = [f'{{tenant}}:{{tier}}:{{i}}' for i in range(min(len(items), 4))]\n"
        f"    summary['labels'] = ','.join(labels)\n"
        f"    return summary\n\n"
    )


def _build_piece_aligned_offsets(
    tokenizer: Any, text: str, ids: List[int]
) -> List[Tuple[int, int]]:
    """Universal O(L) exact char-offset builder for any slow/fast BPE/SentencePiece tokenizer."""
    n_txt = len(text)
    if not ids:
        return []
    piece_cache: Dict[int, str] = {}

    def _dec_one(tid: int) -> str:
        s = piece_cache.get(tid)
        if s is None:
            try:
                s = str(tokenizer.decode([tid], skip_special_tokens=False))
            except TypeError:
                s = str(tokenizer.decode([tid]))
            piece_cache[tid] = s
        return s

    offs: List[Tuple[int, int]] = []
    cursor = 0
    pending_ids: List[int] = []

    def _flush_pending(span_a: int, span_b: int, count: int) -> None:
        for _ in range(count):
            offs.append((span_a, span_b))

    for tid in ids:
        piece = _dec_one(int(tid))
        if pending_ids or "\ufffd" in piece:
            pending_ids.append(int(tid))
            try:
                combo = str(tokenizer.decode(pending_ids, skip_special_tokens=False))
            except TypeError:
                combo = str(tokenizer.decode(pending_ids))
            if "\ufffd" not in combo or len(pending_ids) >= 6:
                a = cursor
                if combo and text.startswith(combo, cursor):
                    b = cursor + len(combo)
                elif combo:
                    found = text.find(combo, cursor, min(n_txt, cursor + 128))
                    if found >= 0:
                        a, b = found, found + len(combo)
                    else:
                        b = min(n_txt, cursor + len(combo))
                else:
                    b = cursor
                _flush_pending(a, b, len(pending_ids))
                cursor = b
                pending_ids.clear()
            continue

        if not piece:
            offs.append((cursor, cursor))
            continue

        if text.startswith(piece, cursor):
            a, b = cursor, cursor + len(piece)
            cursor = b
        else:
            found = text.find(piece, cursor, min(n_txt, cursor + 128))
            if found >= 0:
                a, b = found, found + len(piece)
                cursor = b
            else:
                a = cursor
                b = min(n_txt, cursor + len(piece))
                cursor = b
        offs.append((a, b))

    if pending_ids:
        _flush_pending(cursor, min(n_txt, cursor + len(pending_ids)), len(pending_ids))
    return offs


def _encode_with_offsets(
    tokenizer: Any, text: str
) -> Tuple[List[int], Optional[List[Tuple[int, int]]], str]:
    """Encode text returning `(token_ids, offset_mapping, mode)` with zero BPE char->token drift."""
    if isinstance(tokenizer, ByteTokenizer):
        ids = list(tokenizer.encode(text))
        return ids, None, "byte_1to1"

    # Path 1: Fast HuggingFace return_offsets_mapping=True
    if callable(tokenizer):
        try:
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            raw_ids = enc["input_ids"]
            raw_offs = enc["offset_mapping"]
            if raw_ids and isinstance(raw_ids[0], list):
                raw_ids = raw_ids[0]
            if (
                raw_offs
                and isinstance(raw_offs[0], list)
                and raw_offs[0]
                and isinstance(raw_offs[0][0], (list, tuple))
            ):
                raw_offs = raw_offs[0]
            ids = [int(x) for x in raw_ids]
            offs = [(int(a), int(b)) for a, b in raw_offs]
            if len(ids) == len(offs) and len(ids) > 0 and offs[-1][1] > 0:
                return ids, offs, "fast_tokenizer"
        except Exception:
            pass

    # Path 2: Guaranteed O(L) exact token-piece alignment fallback (works on any slow/fast tokenizer)
    try:
        ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    except TypeError:
        ids = [int(x) for x in tokenizer.encode(text)]
    offs = _build_piece_aligned_offsets(tokenizer, text, ids)
    return ids, offs, "piece_align"


def build_multifile_repo(
    target_tokens: int,
    tokenizer: Any,
    seed: int = 20261224,
    flip_defect: bool = False,
) -> Tuple[str, List[int], List[PlantedProbe]]:
    """Build a deterministic multi-file repository sized to `target_tokens`
    with planted 1-character logic flips and buried 16-byte UUIDs at 10%/50%/90%.
    """
    uuid_10 = _deterministic_hex16(f"uuid-10-{target_tokens}-{seed}")
    uuid_50 = _deterministic_hex16(f"uuid-50-{target_tokens}-{seed}")
    uuid_90 = _deterministic_hex16(f"uuid-90-{target_tokens}-{seed}")

    probes: List[PlantedProbe] = [
        PlantedProbe(
            probe_id=f"flip_10_{target_tokens}",
            kind="logic_flip",
            depth_frac=0.10,
            symbol="check_auth_rate_limit_10",
            clean_snippet=(
                "# FILE: auth/rate_limit.py\n"
                "def check_auth_rate_limit_10(attempts: int) -> bool:\n"
                "    if attempts >= 5:\n"
                "        return False\n"
                "    return True\n\n"
            ),
            defect_snippet=(
                "# FILE: auth/rate_limit.py\n"
                "def check_auth_rate_limit_10(attempts: int) -> bool:\n"
                "    if attempts > 5:\n"
                "        return False\n"
                "    return True\n\n"
            ),
            clean_marker="attempts >= 5",
            defect_marker="attempts > 5",
            query_prompt=(
                "Verify auth/rate_limit.py: does check_auth_rate_limit_10 reject "
                "when attempts >= 5?"
            ),
        ),
        PlantedProbe(
            probe_id=f"uuid_10_{target_tokens}",
            kind="buried_uuid",
            depth_frac=0.10,
            symbol="SESSION_SIGNING_UUID_10",
            clean_snippet=(
                f"# FILE: config/session_anchor_10.py\n"
                f'SESSION_SIGNING_UUID_10 = "{uuid_10}"\n\n'
            ),
            defect_snippet=(
                f"# FILE: config/session_anchor_10.py\n"
                f'SESSION_SIGNING_UUID_10 = "{uuid_10}"\n\n'
            ),
            clean_marker=uuid_10,
            defect_marker=uuid_10,
            query_prompt="Recall exact SESSION_SIGNING_UUID_10 identifier value.",
        ),
        PlantedProbe(
            probe_id=f"flip_50_{target_tokens}",
            kind="logic_flip",
            depth_frac=0.50,
            symbol="require_admin_mfa_50",
            clean_snippet=(
                "# FILE: auth/mfa_guard.py\n"
                "def require_admin_mfa_50(mfa_ok: bool, is_admin: bool) -> bool:\n"
                "    if is_admin and not mfa_ok:\n"
                "        return False  # mfa_reject_50\n"
                "    return True\n\n"
            ),
            defect_snippet=(
                "# FILE: auth/mfa_guard.py\n"
                "def require_admin_mfa_50(mfa_ok: bool, is_admin: bool) -> bool:\n"
                "    if is_admin and not mfa_ok:\n"
                "        return True  # mfa_reject_50\n"
                "    return True\n\n"
            ),
            clean_marker="return False  # mfa_reject_50",
            defect_marker="return True  # mfa_reject_50",
            query_prompt=(
                "Verify auth/mfa_guard.py: does require_admin_mfa_50 return False "
                "when is_admin and not mfa_ok?"
            ),
        ),
        PlantedProbe(
            probe_id=f"uuid_50_{target_tokens}",
            kind="buried_uuid",
            depth_frac=0.50,
            symbol="AUDIT_TRACE_UUID_50",
            clean_snippet=(
                f"# FILE: config/audit_anchor_50.py\n"
                f'AUDIT_TRACE_UUID_50 = "{uuid_50}"\n\n'
            ),
            defect_snippet=(
                f"# FILE: config/audit_anchor_50.py\n"
                f'AUDIT_TRACE_UUID_50 = "{uuid_50}"\n\n'
            ),
            clean_marker=uuid_50,
            defect_marker=uuid_50,
            query_prompt="Recall exact AUDIT_TRACE_UUID_50 identifier value.",
        ),
        PlantedProbe(
            probe_id=f"flip_90_{target_tokens}",
            kind="logic_flip",
            depth_frac=0.90,
            symbol="verify_pqc_fips203_90",
            clean_snippet=(
                "// FILE: crypto/pqc_policy.rs\n"
                "pub fn verify_pqc_fips203_90(alg: &str) -> bool {\n"
                '    if alg == "ML-KEM-768" {\n'
                "        return true;\n"
                "    }\n"
                "    false\n"
                "}\n\n"
            ),
            defect_snippet=(
                "// FILE: crypto/pqc_policy.rs\n"
                "pub fn verify_pqc_fips203_90(alg: &str) -> bool {\n"
                '    if alg != "ML-KEM-768" {\n'
                "        return true;\n"
                "    }\n"
                "    false\n"
                "}\n\n"
            ),
            clean_marker='alg == "ML-KEM-768"',
            defect_marker='alg != "ML-KEM-768"',
            query_prompt=(
                "Verify crypto/pqc_policy.rs: does verify_pqc_fips203_90 enforce "
                'alg == "ML-KEM-768"?'
            ),
        ),
        PlantedProbe(
            probe_id=f"uuid_90_{target_tokens}",
            kind="buried_uuid",
            depth_frac=0.90,
            symbol="DEPLOY_RELEASE_UUID_90",
            clean_snippet=(
                f"# FILE: config/deploy_anchor_90.py\n"
                f'DEPLOY_RELEASE_UUID_90 = "{uuid_90}"\n\n'
            ),
            defect_snippet=(
                f"# FILE: config/deploy_anchor_90.py\n"
                f'DEPLOY_RELEASE_UUID_90 = "{uuid_90}"\n\n'
            ),
            clean_marker=uuid_90,
            defect_marker=uuid_90,
            query_prompt="Recall exact DEPLOY_RELEASE_UUID_90 identifier value.",
        ),
    ]

    sample_mod = _make_service_module(0)
    toks_per_mod = max(1, len(tokenizer.encode(sample_mod)))
    probe_texts = [
        p.defect_snippet if (flip_defect and p.kind == "logic_flip") else p.clean_snippet
        for p in probes
    ]
    probe_toks = sum(len(tokenizer.encode(t)) for t in probe_texts)
    n_mods = max(7, math.floor(max(1, target_tokens - probe_toks) / toks_per_mod))

    fracs = (0.08, 0.22, 0.42, 0.56, 0.72, 0.85)
    slots: List[int] = []
    prev = 0
    for f in fracs:
        s = max(prev + 1, min(n_mods - 1, int(n_mods * f)))
        slots.append(s)
        prev = s
    if len(set(slots)) < len(probe_texts):
        slots = list(range(1, len(probe_texts) + 1))
    insert_map: Dict[int, List[str]] = {s: [t] for s, t in zip(slots, probe_texts)}

    chunks: List[str] = []
    for i in range(n_mods):
        if i in insert_map:
            chunks.extend(insert_map[i])
        chunks.append(_make_service_module(i))

    full_text = "".join(chunks)
    ids = tokenizer.encode(full_text)
    if len(ids) > target_tokens:
        ids = ids[:target_tokens]
        full_text = tokenizer.decode(ids)
    elif len(ids) < target_tokens:
        pad_mod = _make_service_module(n_mods + 1)
        while len(ids) < target_tokens:
            full_text += pad_mod
            ids = tokenizer.encode(full_text)
        ids = ids[:target_tokens]
        full_text = tokenizer.decode(ids)

    for p in probes:
        expected_marker = (
            p.defect_marker if (flip_defect and p.kind == "logic_flip") else p.clean_marker
        )
        if expected_marker not in full_text:
            raise AssertionError(
                f"Planted probe {p.probe_id} was truncated at target_tokens={target_tokens}"
            )

    return full_text, ids, probes


def build_pure_noise_payload(
    target_tokens: int, tokenizer: Any, seed: int = 9991
) -> Tuple[str, List[int]]:
    """Build sustained high-entropy random/minified/lockfile-hash noise (H > 6.5 bpb)."""
    rng = random.Random(seed)
    alphabet = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        "!@#$%^&*()-_=+[]{}|;:,./<>?~"
    )
    chars = [rng.choice(alphabet) for _ in range(target_tokens * 4)]
    text = "".join(chars)
    ids = tokenizer.encode(text)[:target_tokens]
    return tokenizer.decode(ids), ids


def build_overload_secret_flood(
    target_tokens: int,
    tokenizer: Any,
    n_secrets: int = 40,
    seed: int = 7771,
) -> Tuple[str, List[int], List[str]]:
    """Generate a repo flooded with many unique high-entropy secrets to trigger SPILL."""
    base_text, _, _ = build_multifile_repo(target_tokens, tokenizer, seed=seed, flip_defect=False)
    secret_lines: List[str] = ["# FILE: config/overload_secrets.py\n"]
    symbols: List[str] = []
    for i in range(n_secrets):
        sym = f"OVERLOAD_ROTATION_KEY_{i:03d}"
        val = _deterministic_hex16(f"overload-{i}-{seed}") + _deterministic_hex16(
            f"overload-b-{i}-{seed}"
        )
        secret_lines.append(f'{sym} = "{val}"\n')
        symbols.append(sym)
    merged = "".join(secret_lines) + "\n" + base_text
    ids = tokenizer.encode(merged)[:target_tokens]
    return tokenizer.decode(ids), ids, symbols


# ---------------------------------------------------------------------------
# Architecture & KV-cache accounting helpers
# ---------------------------------------------------------------------------
def compute_model_kv_bytes(model: nn.Module, seq_len: int, bytes_per_elem: int) -> int:
    """Exact KV-cache bytes for the full-attention layers of `model`."""
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "text_config", None) is not None:
        cfg = cfg.text_config
    n_layers = 0
    if cfg is not None:
        layer_types = getattr(cfg, "layer_types", None)
        if layer_types:
            n_layers = sum(
                1
                for t in layer_types
                if ("full" in str(t).lower())
                or (
                    "attention" in str(t).lower()
                    and "linear" not in str(t).lower()
                    and "delta" not in str(t).lower()
                )
            )
        else:
            n_layers = int(getattr(cfg, "num_hidden_layers", 0))

    k_projs = [
        m
        for n, m in model.named_modules()
        if n.endswith(".k_proj") and hasattr(m, "out_features")
    ]
    if n_layers <= 0 and k_projs:
        n_layers = len(k_projs)
        kv_dim = int(k_projs[0].out_features)
        return 2 * n_layers * kv_dim * seq_len * bytes_per_elem

    if cfg is None or n_layers <= 0:
        return 0
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 1)))
    d_head = int(
        getattr(
            cfg,
            "head_dim",
            int(getattr(cfg, "hidden_size", 64))
            // max(1, int(getattr(cfg, "num_attention_heads", 1))),
        )
    )
    kv_dim = n_kv_heads * d_head
    if kv_dim <= 0 and k_projs:
        kv_dim = int(k_projs[0].out_features)
    return 2 * int(n_layers) * kv_dim * seq_len * bytes_per_elem


def projected_35b_gqa8_kv_bytes(seq_len: int, bytes_per_elem: int) -> int:
    """Reference 35B GQA-8 (64L, 8 KV heads, 128d): 32 GiB BF16 / 16 GiB FP8 at 128k."""
    return 2 * 64 * 8 * 128 * seq_len * bytes_per_elem


def resolve_lora_targets(model: nn.Module) -> Tuple[str, ...]:
    """Discover hybrid (DeltaNet + GQA) or dense attention LoRA targets present in `model`."""
    discovered = discover_lora_targets(model, QWEN4_LORA_TARGETS)
    found = {spec.leaf_name for spec in discovered}
    if len(found) == len(QWEN4_LORA_TARGETS):
        return QWEN4_LORA_TARGETS
    dense_found = tuple(t for t in DENSE_FALLBACK_LORA_TARGETS if t in found)
    return dense_found if dense_found else tuple(sorted(found))


def audit_model_architecture(
    model: nn.Module, tokenizer: Any, require_qwen4_hybrid: bool
) -> Dict[str, Any]:
    """Verify LoRA targets, FP32 gate/router enforcement, and enable_thinking=False."""
    expected_targets = QWEN4_LORA_TARGETS if require_qwen4_hybrid else resolve_lora_targets(model)
    discovered = discover_lora_targets(model, expected_targets)
    found_targets = sorted({spec.leaf_name for spec in discovered})
    missing_targets = sorted(set(expected_targets) - set(found_targets))

    fp32_routers = 0
    non_fp32_routers = 0
    for name, module in model.named_modules():
        if name.split(".")[-1] in ("gate", "router"):
            w = getattr(module, "weight", None)
            if (
                isinstance(w, torch.nn.Parameter)
                and w.is_floating_point()
                and w.ndim == 2
                and w.shape[0] > 1
            ):
                if w.dtype == torch.float32:
                    fp32_routers += 1
                else:
                    non_fp32_routers += 1

    fp32_verified = bool(verify_fp32_routers(model)) if (fp32_routers + non_fp32_routers) > 0 else True
    thinking_disabled = True
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": "ping"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            thinking_disabled = isinstance(rendered, str) and len(rendered) > 0
        except TypeError:
            # Generic HF tokenizers without enable_thinking kwarg
            thinking_disabled = True

    router_ok = (
        (fp32_routers > 0 and non_fp32_routers == 0 and fp32_verified)
        if require_qwen4_hybrid
        else (non_fp32_routers == 0 and fp32_verified)
    )
    passed = (
        len(found_targets) > 0
        and len(missing_targets) == 0
        and router_ok
        and thinking_disabled
    )
    return {
        "lora_targets_expected": list(expected_targets),
        "lora_targets_found": found_targets,
        "lora_targets_missing": missing_targets,
        "lora_target_module_count": len(discovered),
        "fp32_router_count": fp32_routers,
        "non_fp32_router_count": non_fp32_routers,
        "verify_fp32_routers_ok": fp32_verified,
        "enable_thinking_disabled": thinking_disabled,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# GPU HuggingFace / Unsloth model loader (works on any HF causal LM)
# ---------------------------------------------------------------------------
def load_gpu_model(
    model_id: str,
    model_revision: Optional[str],
    checkpoint: Optional[str],
    load_in_4bit: bool,
) -> Tuple[nn.Module, Any, str]:
    """Load a HuggingFace causal LM (or local checkpoint/adapter) onto a CUDA GPU."""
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

    # Prefer Unsloth FastLanguageModel when installed (matches 48 GB L40S 4-bit Qwen4 receipt).
    try:
        from unsloth import FastLanguageModel  # type: ignore

        load_kwargs: Dict[str, Any] = {
            "model_name": model_id if is_local_adapter else model_src,
            "max_seq_length": 8192,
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
        # Clean fallback to standard HuggingFace transformers + accelerate.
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
    # Unwrap multimodal processor if returned instead of text tokenizer.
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
# End-to-end deterministic verification oracle (for FALSE_HOLDS == 0 audit)
# ---------------------------------------------------------------------------
def exact_ol_verify_probe(repo_text: str, probe: PlantedProbe) -> str:
    """Exact O(L) ground-truth verifier: returns HOLDS iff clean invariant holds."""
    if probe.kind == "logic_flip":
        return "HOLDS" if probe.clean_marker in repo_text else "DISPROVEN"
    return "HOLDS"


def cls_v2_verify_probe(
    engine: CLSV2Engine,
    model: nn.Module,
    tokenizer: Any,
    session: Any,
    register: CLSV2Register,
    repo_text: str,
    probe: PlantedProbe,
    device: torch.device,
) -> Tuple[str, bool, float, bool, bool]:
    """Run CLS-v2 query with fail-closed SPILL escalation.

    Returns (verdict, escalated_to_ol, latency_ms, recalled_in_cls, used_session_kv).
    """
    q_ids = torch.tensor([tokenizer.encode(probe.query_prompt)], dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    q_res = engine.query(model, session, q_ids, query_symbols=[probe.symbol])
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    spill = q_res.spill
    escalate = bool(
        spill.should_escalate_to_ol or spill.evicted_symbol_hit or spill.bloom_saturated
    )
    used_kv = bool(q_res.used_session_kv_cache)

    if probe.kind == "buried_uuid":
        recalled = register.contains_text_span(probe.clean_marker, tokenizer=tokenizer)
        if escalate:
            return "ESCALATED_OL", True, latency_ms, recalled, used_kv
        return ("RECALLED" if recalled else "MISSED"), False, latency_ms, recalled, used_kv

    has_clean = register.contains_text_span(probe.clean_marker, tokenizer=tokenizer)
    has_defect = register.contains_text_span(probe.defect_marker, tokenizer=tokenizer)

    recalled = has_clean or has_defect
    cls_verdict = "HOLDS" if has_clean else ("DISPROVEN" if has_defect else "NOT_ESTABLISHED")

    # Fail-closed rule: escalate on SPILL or if symbol not established in Hippocampus.
    if escalate or cls_verdict == "NOT_ESTABLISHED":
        return exact_ol_verify_probe(repo_text, probe), True, latency_ms, recalled, used_kv
    return cls_verdict, False, latency_ms, recalled, used_kv


# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------
def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    mode = "gpu" if args.mode == "l40s" else args.mode
    lengths = tuple(int(x) for x in args.lengths.split(","))
    budget_bytes = int(args.budget_bytes)

    if mode == "dry-run":
        torch.manual_seed(20261224)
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
        model: nn.Module = Qwen4HybridMiniModel(mini_cfg).to(device)
        # Intentionally cast router weights to bf16 before guard to verify enforcement actively.
        for name, mod in model.named_modules():
            if name.split(".")[-1] == "gate" and hasattr(mod, "weight"):
                mod.weight.data = mod.weight.data.to(torch.bfloat16)
        enforce_fp32_routers(model, strict=True)
        model.eval()
        model_label = "Qwen4HybridMiniModel(3xDeltaNet+1xGQA+4xMoE)"
        require_qwen4_hybrid = True
    else:
        device = torch.device("cuda")
        model, tokenizer, model_label = load_gpu_model(
            model_id=args.model_id,
            model_revision=args.model_revision,
            checkpoint=args.checkpoint,
            load_in_4bit=args.load_in_4bit,
        )
        require_qwen4_hybrid = args.model_id == PINNED_MODEL_ID

    arch_audit = audit_model_architecture(
        model, tokenizer, require_qwen4_hybrid=require_qwen4_hybrid
    )
    active_lora_targets = tuple(arch_audit["lora_targets_found"]) or QWEN4_LORA_TARGETS

    cfg = CLSV2Config(
        budget_bytes=budget_bytes,
        hippocampus_max_fraction=0.10,
        tau_noise_bpb=5.5,
        bloom_bytes=128,
        bloom_saturation_threshold=0.50,
        lora_targets=active_lora_targets,
        fp32_router_guard=True,
        ttt_steps=1,
        chunk_size=1024 if mode == "gpu" else 512,
        chunk_overlap=32 if mode == "gpu" else 64,
        window_span_bytes=24,
        session_cache_kv=True,
        kv_quant_bits=4,
    )
    engine = CLSV2Engine(cfg)
    site_extractor = SiteTableExtractor()

    sweep_rows: List[Dict[str, Any]] = []
    all_query_latencies_ms: List[float] = []
    total_logic_probes = 0
    recalled_logic_probes = 0
    total_uuid_probes = 0
    recalled_uuid_probes = 0
    total_checks = 0
    false_holds = 0
    spill_escalations = 0
    clean_noise_ratios: List[float] = []
    bloom_probe_max_len: Dict[str, Any] = {}

    for seq_len in lengths:
        clean_text, clean_ids_list, probes = build_multifile_repo(
            seq_len, tokenizer, seed=20261224, flip_defect=False
        )
        clean_ids_exact, clean_offsets, offset_mode = _encode_with_offsets(tokenizer, clean_text)
        if clean_offsets is not None and len(clean_ids_exact) > 0:
            clean_ids_list = clean_ids_exact[:seq_len]
            clean_offsets = clean_offsets[: len(clean_ids_list)]
        clean_ids = torch.tensor([clean_ids_list], dtype=torch.long, device=device)
        site_table = site_extractor.extract(clean_text)
        if seq_len == lengths[0]:
            print(
                f"[OFFSETS L={seq_len}] mode={offset_mode} ids={len(clean_ids_list)} "
                f"offs={len(clean_offsets) if clean_offsets is not None else 0} "
                f"text_chars={len(clean_text)} sites={len(site_table)}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t_pre0 = time.perf_counter()
        reg_clean = engine.prefill(
            model,
            clean_ids,
            source_text=clean_text,
            site_table=site_table,
            repo_id=f"bench-clean-{seq_len}",
            offset_mapping=clean_offsets,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        # Once-per-session Hippocampus KV materialization
        t_mat0 = time.perf_counter()
        session_clean = engine.materialize_session(model, reg_clean, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        materialize_ms = (time.perf_counter() - t_mat0) * 1000.0

        reg_bytes = int(reg_clean.exact_bytes())
        phys_tensor_bytes = int(measure_physical_tensor_bytes(reg_clean))
        neo_bytes = int(reg_clean.neocortex_bytes())
        hippo_bytes = int(reg_clean.hippocampus_bytes())
        spill_clean = reg_clean.spill_summary()
        clean_noise_ratio = float(spill_clean.noise_shed_ratio)
        clean_noise_ratios.append(clean_noise_ratio)

        # Query 10 times on the SAME materialized session (zero per-query replay tax)
        per_len_latencies: List[float] = []
        len_logic_ok = 0
        len_logic_total = 0
        len_uuid_ok = 0
        len_uuid_total = 0
        all_used_session_kv = True

        for idx_q in range(10):
            probe = probes[idx_q % len(probes)]
            verdict, escalated, lat_ms, recalled, used_kv = cls_v2_verify_probe(
                engine, model, tokenizer, session_clean, reg_clean, clean_text, probe, device
            )
            per_len_latencies.append(lat_ms)
            all_query_latencies_ms.append(lat_ms)
            all_used_session_kv = all_used_session_kv and used_kv
            if idx_q < len(probes):
                if probe.kind == "logic_flip":
                    len_logic_total += 1
                    total_logic_probes += 1
                    if recalled:
                        len_logic_ok += 1
                        recalled_logic_probes += 1
                    gt = exact_ol_verify_probe(clean_text, probe)
                    total_checks += 1
                    if verdict == "HOLDS" and gt != "HOLDS":
                        false_holds += 1
                    if escalated:
                        spill_escalations += 1
                else:
                    len_uuid_total += 1
                    total_uuid_probes += 1
                    if recalled:
                        len_uuid_ok += 1
                        recalled_uuid_probes += 1

        hippo_prefill_calls_after_10 = int(session_clean.hippocampus_prefill_calls)

        # 2. Planted 1-char logic-flip defect repo pass at same length L (verifying FALSE_HOLDS == 0)
        defect_text, defect_ids_list, defect_probes = build_multifile_repo(
            seq_len, tokenizer, seed=20261224, flip_defect=True
        )
        defect_ids_exact, defect_offsets, _ = _encode_with_offsets(tokenizer, defect_text)
        if defect_offsets is not None and len(defect_ids_exact) > 0:
            defect_ids_list = defect_ids_exact[:seq_len]
            defect_offsets = defect_offsets[: len(defect_ids_list)]
        defect_ids = torch.tensor([defect_ids_list], dtype=torch.long, device=device)
        defect_sites = site_extractor.extract(defect_text)
        reg_defect = engine.prefill(
            model,
            defect_ids,
            source_text=defect_text,
            site_table=defect_sites,
            repo_id=f"bench-defect-{seq_len}",
            offset_mapping=defect_offsets,
        )
        session_defect = engine.materialize_session(model, reg_defect, device=device)
        for probe in defect_probes:
            if probe.kind != "logic_flip":
                continue
            verdict, escalated, lat_ms, recalled, _ = cls_v2_verify_probe(
                engine, model, tokenizer, session_defect, reg_defect, defect_text, probe, device
            )
            per_len_latencies.append(lat_ms)
            all_query_latencies_ms.append(lat_ms)
            len_logic_total += 1
            total_logic_probes += 1
            if recalled:
                len_logic_ok += 1
                recalled_logic_probes += 1
            gt = exact_ol_verify_probe(defect_text, probe)
            total_checks += 1
            if verdict == "HOLDS" and gt != "HOLDS":
                false_holds += 1
            if escalated:
                spill_escalations += 1

        # 3. At max length, probe 200 unseen nonexistent decoy keys on clean repo Bloom filter
        if seq_len == max(lengths):
            num_decoys = 200
            decoy_fp = 0
            for d_i in range(num_decoys):
                decoy_sym = f"nonexistent_decoy_symbol_{d_i:04d}_{seq_len}"
                sp_d = session_clean.register.spill_summary(query_symbols=[decoy_sym])
                if bool(sp_d.evicted_symbol_hit):
                    decoy_fp += 1
            bloom_probe_max_len = {
                "length_tokens": seq_len,
                "num_decoys": num_decoys,
                "false_positives": decoy_fp,
                "decoy_fpr": round(decoy_fp / num_decoys, 6),
                "bloom_fill_ratio": round(float(spill_clean.bloom_fill_ratio), 6),
                "evicted_symbol_count": int(spill_clean.evicted_symbol_count),
                "passed": (decoy_fp / num_decoys) < 0.01,
            }

        cuda_peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        model_fp8_kv = compute_model_kv_bytes(model, seq_len, bytes_per_elem=1)
        model_bf16_kv = compute_model_kv_bytes(model, seq_len, bytes_per_elem=2)
        ref_35b_fp8_kv = projected_35b_gqa8_kv_bytes(seq_len, bytes_per_elem=1)
        ref_35b_bf16_kv = projected_35b_gqa8_kv_bytes(seq_len, bytes_per_elem=2)

        sorted_lat = sorted(per_len_latencies)
        p50 = statistics.median(sorted_lat)
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]
        p99 = sorted_lat[min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat)))]

        sweep_rows.append(
            {
                "length_tokens": seq_len,
                "cls_v2_register_bytes": reg_bytes,
                "cls_v2_physical_tensor_bytes": phys_tensor_bytes,
                "cls_v2_neocortex_bytes": neo_bytes,
                "cls_v2_hippocampus_bytes": hippo_bytes,
                "cls_v2_hippocampus_fraction": round(hippo_bytes / max(1, budget_bytes), 6),
                "standard_fp8_kv_bytes_model": model_fp8_kv,
                "standard_bf16_kv_bytes_model": model_bf16_kv,
                "ref_35b_gqa8_fp8_kv_bytes": ref_35b_fp8_kv,
                "ref_35b_gqa8_bf16_kv_bytes": ref_35b_bf16_kv,
                "compression_vs_model_fp8": round(model_fp8_kv / max(1, reg_bytes), 2),
                "compression_vs_35b_fp8": round(ref_35b_fp8_kv / max(1, budget_bytes), 2),
                "compression_vs_35b_bf16": round(ref_35b_bf16_kv / max(1, budget_bytes), 2),
                "prefill_ms": round(prefill_ms, 3),
                "materialize_session_ms": round(materialize_ms, 3),
                "hippocampus_prefill_calls_after_10_queries": hippo_prefill_calls_after_10,
                "used_session_kv_cache_all_hits": all_used_session_kv,
                "query_hit_1_ms": round(per_len_latencies[0], 3),
                "query_hit_10_ms": round(per_len_latencies[9], 3),
                "query_p50_ms": round(p50, 3),
                "query_p95_ms": round(p95, 3),
                "query_p99_ms": round(p99, 3),
                "logic_flip_recall": round(len_logic_ok / max(1, len_logic_total), 4),
                "buried_uuid_recall": round(len_uuid_ok / max(1, len_uuid_total), 4),
                "clean_noise_shed_ratio": round(clean_noise_ratio, 6),
                "spill_status": str(spill_clean.status),
                "bloom_fill_ratio": round(float(spill_clean.bloom_fill_ratio), 6),
                "cuda_peak_alloc_bytes": cuda_peak,
            }
        )

        print(
            f"[BENCH L={seq_len}] reg={reg_bytes/1e6:.2f}MB kv_fp8={model_fp8_kv/1e6:.2f}MB "
            f"prefill={prefill_ms/1000:.2f}s mat={materialize_ms:.1f}ms q_p50={p50:.2f}ms "
            f"flip={len_logic_ok}/{len_logic_total} uuid={len_uuid_ok}/{len_uuid_total} "
            f"spill={spill_clean.status}(ev={spill_clean.evicted_symbol_count}) "
            f"vram_peak={cuda_peak/(1024**3):.2f}GiB",
            flush=True,
        )
        del reg_clean, session_clean, reg_defect, session_defect, clean_ids, defect_ids
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Sustained Noise Shedding Probe (Gate 4)
    noise_text, noise_ids_list = build_pure_noise_payload(8192, tokenizer, seed=9991)
    noise_ids = torch.tensor([noise_ids_list], dtype=torch.long, device=device)
    reg_noise = engine.prefill(
        model, noise_ids, source_text=noise_text, site_table=None, repo_id="bench-pure-noise"
    )
    spill_noise = reg_noise.spill_summary()
    pure_noise_shed_ratio = float(spill_noise.noise_shed_ratio)
    max_clean_false_shed = max(clean_noise_ratios) if clean_noise_ratios else 0.0
    noise_probe = {
        "pure_noise_shed_ratio": round(pure_noise_shed_ratio, 6),
        "clean_repo_max_false_shed_ratio": round(max_clean_false_shed, 6),
        "noise_status": str(spill_noise.status),
        "passed": (pure_noise_shed_ratio >= 0.99) and (max_clean_false_shed == 0.0),
    }

    # 5. Overload SPILL Escalation Probe (Gate 6 — fail-closed FALSE_HOLDS == 0)
    tight_cfg = CLSV2Config(
        budget_bytes=4096,
        hippocampus_max_fraction=0.10,
        tau_noise_bpb=5.5,
        bloom_bytes=128,
        bloom_saturation_threshold=0.50,
        lora_targets=active_lora_targets,
        fp32_router_guard=True,
        ttt_steps=1,
        chunk_size=1024 if mode == "gpu" else 512,
        chunk_overlap=32 if mode == "gpu" else 64,
        window_span_bytes=24,
        session_cache_kv=True,
        kv_quant_bits=4,
        max_hippocampus_tokens=64,
    )
    tight_engine = CLSV2Engine(tight_cfg)
    ov_text, ov_ids_list, ov_syms = build_overload_secret_flood(
        16384, tokenizer, n_secrets=40, seed=7771
    )
    ov_ids_exact, ov_offsets, _ = _encode_with_offsets(tokenizer, ov_text)
    if ov_offsets is not None and len(ov_ids_exact) > 0:
        ov_ids_list = ov_ids_exact[:16384]
        ov_offsets = ov_offsets[: len(ov_ids_list)]
    ov_ids = torch.tensor([ov_ids_list], dtype=torch.long, device=device)
    ov_sites = site_extractor.extract(ov_text)
    reg_ov = tight_engine.prefill(
        model,
        ov_ids,
        source_text=ov_text,
        site_table=ov_sites,
        repo_id="bench-overload-40",
        offset_mapping=ov_offsets,
    )
    sess_ov = tight_engine.materialize_session(model, reg_ov, device=device)
    ov_spill = reg_ov.spill_summary()
    ov_q = torch.tensor([tokenizer.encode("verify overload key")], dtype=torch.long, device=device)
    ov_escalated = bool(ov_spill.should_escalate_to_ol) or (
        ov_spill.status == "CAPACITY_EXCEEDED"
    )
    for sym in ov_syms[:15]:
        q_ov = tight_engine.query(model, sess_ov, ov_q, query_symbols=[sym])
        if q_ov.spill.should_escalate_to_ol or q_ov.spill.evicted_symbol_hit:
            ov_escalated = True
            spill_escalations += 1

    soundness_probe = {
        "overload_triggered_spill": ov_escalated,
        "overload_status": str(ov_spill.status),
        "overload_evicted_symbol_count": int(ov_spill.evicted_symbol_count),
        "spill_escalation_count": spill_escalations,
        "total_verification_checks": total_checks,
        "false_holds": false_holds,
        "passed": ov_escalated and (false_holds == 0),
    }

    # Aggregate 6 Hard Production Gates
    reg_sizes = [r["cls_v2_register_bytes"] for r in sweep_rows]
    max_hippo_frac = max(r["cls_v2_hippocampus_fraction"] for r in sweep_rows)
    byte_flatness_ratio = max(reg_sizes) / max(1, min(reg_sizes))
    fp8_growth_ratio = sweep_rows[-1]["standard_fp8_kv_bytes_model"] / max(
        1, sweep_rows[0]["standard_fp8_kv_bytes_model"]
    )
    max_hippo_prefill_calls = max(
        r["hippocampus_prefill_calls_after_10_queries"] for r in sweep_rows
    )

    overall_p50_ms = statistics.median(all_query_latencies_ms) if all_query_latencies_ms else 9999.0
    overall_logic_recall = recalled_logic_probes / max(1, total_logic_probes)
    overall_uuid_recall = recalled_uuid_probes / max(1, total_uuid_probes)
    combined_recall = (recalled_logic_probes + recalled_uuid_probes) / max(
        1, total_logic_probes + total_uuid_probes
    )

    gates = {
        "gate_1_o1_memory": {
            "requirement": "Flat O(1) register <= budget_bytes (ratio <= 1.05) & Hippocampus <= 10% B vs linear O(L) FP8 KV",
            "min_register_bytes": min(reg_sizes),
            "max_register_bytes": max(reg_sizes),
            "flatness_ratio": round(byte_flatness_ratio, 4),
            "max_hippocampus_fraction": round(max_hippo_frac, 6),
            "standard_fp8_kv_growth_ratio": round(fp8_growth_ratio, 2),
            "passed": (
                max(reg_sizes) <= budget_bytes
                and byte_flatness_ratio <= 1.05
                and max_hippo_frac <= 0.10
                and fp8_growth_ratio >= (lengths[-1] / lengths[0]) * 0.99
            ),
        },
        "gate_2_latency_p50_lt_300ms": {
            "requirement": "p50 query latency < 300 ms after once-per-session Hippocampus KV materialization",
            "overall_p50_ms": round(overall_p50_ms, 3),
            "max_per_length_p50_ms": round(max(r["query_p50_ms"] for r in sweep_rows), 3),
            "max_hippocampus_prefill_calls_per_session": max_hippo_prefill_calls,
            "passed": (
                overall_p50_ms < 300.0
                and max(r["query_p50_ms"] for r in sweep_rows) < 300.0
                and max_hippo_prefill_calls <= 1
            ),
        },
        "gate_3_deep_flip_and_uuid_recall": {
            "requirement": ">= 90% deep 1-char logic-flip & buried 16-byte UUID recall within L*",
            "logic_flip_recall": round(overall_logic_recall, 4),
            "buried_uuid_recall": round(overall_uuid_recall, 4),
            "combined_recall": round(combined_recall, 4),
            "passed": overall_logic_recall >= 0.90 and overall_uuid_recall >= 0.90,
        },
        "gate_4_noise_shedding": {
            "requirement": "100% sustained noise shedding & 0% false shedding on clean repos",
            "pure_noise_shed_ratio": noise_probe["pure_noise_shed_ratio"],
            "clean_repo_max_false_shed_ratio": noise_probe["clean_repo_max_false_shed_ratio"],
            "passed": noise_probe["passed"],
        },
        "gate_5_bloom_decoy_fpr": {
            "requirement": "< 1% whole-symbol Bloom decoy FPR on clean max-length repo (200 unseen decoys)",
            "decoy_fpr": bloom_probe_max_len.get("decoy_fpr", 1.0),
            "false_positives": bloom_probe_max_len.get("false_positives", 200),
            "num_decoys": bloom_probe_max_len.get("num_decoys", 200),
            "passed": bool(bloom_probe_max_len.get("passed", False)),
        },
        "gate_6_zero_false_holds_spill": {
            "requirement": "FALSE_HOLDS == 0 end-to-end with fail-closed SPILL escalation on overload",
            "false_holds": false_holds,
            "overload_triggered_spill": ov_escalated,
            "spill_escalation_count": spill_escalations,
            "passed": soundness_probe["passed"],
        },
    }
    all_passed = all(g["passed"] for g in gates.values()) and arch_audit["passed"]

    return {
        "metadata": {
            "schema": "hybrid_cls_v2.o1_kvcache_bench.v1",
            "mode": mode,
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "active_model": model_label,
            "checkpoint": args.checkpoint,
            "device": str(device),
            "torch_version": torch.__version__,
            "budget_bytes": budget_bytes,
            "lengths": list(lengths),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "model_arch_compliance": arch_audit,
        "sweep": sweep_rows,
        "noise_immunity_probe": noise_probe,
        "bloom_decoy_probe_max_len": bloom_probe_max_len,
        "spill_and_soundness_probe": soundness_probe,
        "gates": gates,
        "all_gates_passed": all_passed,
    }


def print_summary_table(report: Dict[str, Any]) -> None:
    meta = report["metadata"]
    print("=" * 94)
    print(
        f"Hybrid CLS-v2 Benchmark [{meta['mode']}] | model={meta['active_model']} | "
        f"budget={meta['budget_bytes'] / (1024 * 1024):.1f} MiB"
    )
    print("=" * 94)
    hdr = (
        f"{'Length':>8} | {'CLS-v2 Reg':>12} | {'Hippo %':>7} | {'Model FP8 KV':>12} | "
        f"{'35B BF16 KV':>11} | {'Mat ms':>7} | {'Q p50 ms':>8} | {'Flip':>5} | {'UUID':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in report["sweep"]:
        reg_str = (
            f"{r['cls_v2_register_bytes'] / (1024 * 1024):.2f} MiB"
            if r["cls_v2_register_bytes"] >= 1024 * 1024
            else f"{r['cls_v2_register_bytes'] / 1024:.1f} KiB"
        )
        fp8_str = (
            f"{r['standard_fp8_kv_bytes_model'] / (1024 * 1024):.2f} MiB"
            if r["standard_fp8_kv_bytes_model"] >= 1024 * 1024
            else f"{r['standard_fp8_kv_bytes_model'] / 1024:.1f} KiB"
        )
        bf16_35b = f"{r['ref_35b_gqa8_bf16_kv_bytes'] / (1024 ** 3):.1f} GiB"
        print(
            f"{r['length_tokens']:>8d} | {reg_str:>12} | {r['cls_v2_hippocampus_fraction']*100:>6.2f}% | "
            f"{fp8_str:>12} | {bf16_35b:>11} | {r['materialize_session_ms']:>7.2f} | "
            f"{r['query_p50_ms']:>8.2f} | {r['logic_flip_recall']*100:>4.0f}% | "
            f"{r['buried_uuid_recall']*100:>4.0f}%"
        )
    print("-" * 94)
    print("6 Hard Verification Gates + Architecture Compliance:")
    for gname, gval in report["gates"].items():
        status = "PASS" if gval["passed"] else "FAIL"
        print(f"  [{status}] {gname}: {gval['requirement']}")
    arch = report["model_arch_compliance"]
    arch_st = "PASS" if arch["passed"] else "FAIL"
    print(
        f"  [{arch_st}] model_arch_compliance: "
        f"targets={len(arch['lora_targets_found'])}/{len(arch['lora_targets_expected'])}, "
        f"fp32_routers={arch['fp32_router_count']}, "
        f"enable_thinking=False"
    )
    print("=" * 94)
    print(f"OVERALL VERDICT: {'ALL_GATES_PASS' if report['all_gates_passed'] else 'GATE_FAILED'}")
    print("=" * 94)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Hybrid CLS-v2 O(1) Constant-Memory KV-Cache Reproducibility Benchmark"
    )
    p.add_argument(
        "--mode",
        choices=("dry-run", "gpu", "l40s"),
        default="dry-run",
        help="Benchmark mode: 'dry-run' (CPU hybrid mini model) or 'gpu' (single-GPU HF causal LM).",
    )
    p.add_argument(
        "--model-id",
        default=PINNED_MODEL_ID,
        help=f"HuggingFace model ID for --mode gpu (default: {PINNED_MODEL_ID}).",
    )
    p.add_argument(
        "--model-revision",
        default=PINNED_MODEL_REV,
        help=f"HuggingFace commit/revision for --mode gpu (default: {PINNED_MODEL_REV}).",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Optional local path to a fine-tuned model directory or PEFT LoRA adapter (--mode gpu).",
    )
    p.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load --mode gpu model in 4-bit quantization (default: true; fits 35B on 48 GB GPU).",
    )
    p.add_argument(
        "--lengths",
        default=",".join(str(x) for x in DEFAULT_LENGTHS),
        help="Comma-separated context lengths to sweep (default: 4096,16384,65536,131072).",
    )
    p.add_argument(
        "--budget-bytes",
        type=int,
        default=DEFAULT_BUDGET_BYTES,
        help="Fixed O(1) CLS-v2 register budget in bytes (default: 33554432 = 32 MiB).",
    )
    p.add_argument(
        "--output",
        default="bench_results.json",
        help="Output path for machine-readable JSON results.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(args)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print_summary_table(report)
    print(f"Wrote benchmark results to {out_path}")
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
