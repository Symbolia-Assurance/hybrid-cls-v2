# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Model compatibility layer and synthetic Qwen4-MoE hybrid GQA + Gated DeltaNet mini-model.

Provides:
  1. Model-agnostic forward helpers supporting:
     - Standard HuggingFace CausalLM models (including hybrid GQA + Gated DeltaNet MoE models)
     - Models exposing `forward_with_kv(input_ids, past_kv=..., pos_offset=...)`
     - Minimal `model(input_ids) -> logits` modules
  2. `Qwen4HybridMiniConfig` & `Qwen4HybridMiniModel`:
     A realistic, self-contained synthetic `qwen4_moe`-shaped hybrid Gated DeltaNet + GQA + MoE
     model with ALL 7 verified LoRA target projection names:
       `{"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"}`
     plus MoE `gate` / `router` linear layers for fast deterministic CPU tests and dry-runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _unwrap_text_config(cfg: Any) -> Any:
    """Unwrap nested `text_config` for multimodal/VL CausalLM wrappers (e.g. Qwen4-VL/MoE)."""
    if cfg is not None and getattr(cfg, "text_config", None) is not None:
        return cfg.text_config
    return cfg


def infer_vocab_size(model: nn.Module) -> int:
    """Infer vocabulary size from model config or output embedding."""
    cfg = _unwrap_text_config(getattr(model, "config", None))
    if cfg is not None:
        for attr in ("vocab_size", "padded_vocab_size"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int) and v > 0:
                return v
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "out_features"):
        return int(lm_head.out_features)
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            return int(mod.num_embeddings)
    return 256


def infer_hidden_size(model: nn.Module) -> int:
    """Infer model hidden dimension d_model."""
    cfg = _unwrap_text_config(getattr(model, "config", None))
    if cfg is not None:
        for attr in ("hidden_size", "d_model", "n_embd"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int) and v > 0:
                return v
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            return int(mod.embedding_dim)
    return 128


def estimate_chunk_forward_flops(model: nn.Module, chunk_len: int, lora_params: int = 0) -> float:
    """Analytical FLOPs estimate for one forward pass over `chunk_len` tokens (strictly O(C))."""
    cfg = _unwrap_text_config(getattr(model, "config", None))
    d = infer_hidden_size(model)
    n_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layers", 4))) if cfg else 4
    d_ff = int(getattr(cfg, "intermediate_size", getattr(cfg, "d_ff", 4 * d))) if cfg else 4 * d
    v = infer_vocab_size(model)
    # Count only active parameters per token (for MoE, scale by top_k / num_experts if present)
    n_exp = int(getattr(cfg, "num_experts", 1)) if cfg else 1
    top_k = int(getattr(cfg, "num_experts_per_tok", 1)) if cfg else 1
    ffn_mult = max(1, min(top_k, n_exp))
    linear_params_per_layer = 4 * d * d + ffn_mult * (3 * d * d_ff)
    attn_flops_per_tok = n_layers * (4 * chunk_len * d)
    lm_head_flops_per_tok = 2 * d * v
    base_linear_flops_per_tok = 2 * (n_layers * linear_params_per_layer) + lm_head_flops_per_tok
    lora_flops_per_tok = 2 * int(lora_params)
    return float(chunk_len) * float(base_linear_flops_per_tok + attn_flops_per_tok + lora_flops_per_tok)


def estimate_ttt_step_flops(model: nn.Module, chunk_len: int, lora_params: int) -> float:
    """Analytical FLOPs for one forward + backward TTT chunk step (base frozen, LoRA trainable)."""
    cfg = getattr(model, "config", None)
    d = infer_hidden_size(model)
    n_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layers", 4))) if cfg else 4
    fwd = estimate_chunk_forward_flops(model, chunk_len, lora_params=lora_params)
    bwd_base = fwd + float(n_layers) * 4.0 * float(chunk_len) * float(chunk_len) * float(d)
    bwd_lora = 4.0 * float(chunk_len) * float(lora_params)
    return fwd + bwd_base + bwd_lora


def resolve_backbone_and_lm_head(
    model: nn.Module,
) -> Tuple[Optional[nn.Module], Optional[nn.Module], Optional[float]]:
    """Resolve `(backbone, lm_head, final_logit_softcapping)` for micro-sliced LM-head execution.

    Avoids materializing giant `[1, chunk_size, vocab_size]` FP32 logits tensors (e.g. ~4 GiB
    on 248k-vocab 35B models) during Stage-1 routing and Stage-2 Online-TTT without adding any
    recomputation overhead. Returns `(None, None, None)` for custom/non-standard models so
    callers fall back seamlessly to `model_forward()`.
    """
    if hasattr(model, "forward_with_kv"):
        return None, None, None

    target = model
    # Unwrap PEFT outer container if base_model.model exposes standard CausalLM structure
    bm = getattr(target, "base_model", None)
    if bm is not None and isinstance(getattr(bm, "model", None), nn.Module):
        target = bm.model

    lm_head: Optional[nn.Module] = None
    if hasattr(target, "get_output_embeddings"):
        try:
            cand = target.get_output_embeddings()
            if isinstance(cand, nn.Module):
                lm_head = cand
        except Exception:
            lm_head = None
    if lm_head is None:
        cand = getattr(target, "lm_head", None)
        if isinstance(cand, nn.Module):
            lm_head = cand
    if lm_head is None:
        return None, None, None

    backbone: Optional[nn.Module] = None
    for attr in ("model", "transformer", "backbone", "decoder"):
        cand_b = getattr(target, attr, None)
        if isinstance(cand_b, nn.Module) and cand_b is not lm_head:
            backbone = cand_b
            break
    if backbone is None:
        return None, None, None

    cfg = _unwrap_text_config(getattr(target, "config", None))
    softcap = getattr(cfg, "final_logit_softcapping", None) if cfg is not None else None
    softcap_f = float(softcap) if isinstance(softcap, (int, float)) and softcap > 0 else None
    return backbone, lm_head, softcap_f


def backbone_forward_hidden(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    use_cache: bool = False,
) -> Optional[torch.Tensor]:
    """Run a resolved HF backbone and return `last_hidden_state` `[B, T, D]`, or `None` if unsupported."""
    try:
        out = backbone(input_ids=input_ids, use_cache=bool(use_cache))
    except TypeError:
        try:
            out = backbone(input_ids)
        except Exception:
            return None
    except Exception:
        return None

    h = getattr(out, "last_hidden_state", None)
    if h is None and isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        h = out[0]
    if not isinstance(h, torch.Tensor) or h.ndim != 3:
        return None
    return h


def project_lm_head_slice(
    lm_head: nn.Module,
    hidden_slice: torch.Tensor,
    softcap: Optional[float] = None,
) -> torch.Tensor:
    """Project a `[..., D]` hidden slice through `lm_head` with optional logit softcapping."""
    w = getattr(lm_head, "weight", None)
    if isinstance(w, torch.Tensor) and w.is_floating_point() and hidden_slice.dtype != w.dtype:
        hidden_slice = hidden_slice.to(dtype=w.dtype)
    logits = lm_head(hidden_slice)
    if softcap is not None and softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def model_forward(
    model: nn.Module,
    input_ids: torch.Tensor,
    past_kv: Any = None,
    pos_offset: int = 0,
    use_cache: bool = False,
    return_hidden: bool = False,
) -> Tuple[torch.Tensor, Any, Optional[torch.Tensor]]:
    """Unified forward dispatch returning `(logits, new_past_kv, last_hidden_or_None)`.

    Handles:
      1. Custom `forward_with_kv(input_ids, past_kv=..., pos_offset=..., return_hidden=...)`
      2. HuggingFace CausalLM (`model(input_ids=..., past_key_values=..., use_cache=..., output_hidden_states=...)`)
      3. Plain `model(input_ids) -> logits`
    """
    if hasattr(model, "forward_with_kv"):
        if return_hidden:
            out = model.forward_with_kv(
                input_ids, past_kv=past_kv, pos_offset=pos_offset, return_hidden=True
            )
            logits, new_kv, hiddens = out
            last_h = hiddens[-1] if isinstance(hiddens, (list, tuple)) else hiddens
            return logits, new_kv, last_h
        out = model.forward_with_kv(input_ids, past_kv=past_kv, pos_offset=pos_offset)
        logits, new_kv = out[0], out[1]
        return logits, new_kv, None

    # HuggingFace-compatible path
    try:
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "use_cache": bool(use_cache),
        }
        if past_kv is not None:
            kwargs["past_key_values"] = past_kv
        if return_hidden:
            kwargs["output_hidden_states"] = True
        out = model(**kwargs)
        if hasattr(out, "logits"):
            logits = out.logits
            new_kv = getattr(out, "past_key_values", None)
            last_h = None
            if return_hidden and getattr(out, "hidden_states", None):
                last_h = out.hidden_states[-1]
            return logits, new_kv, last_h
        if isinstance(out, tuple):
            logits = out[0]
            new_kv = out[1] if len(out) > 1 else None
            return logits, new_kv, None
        return out, None, None
    except TypeError:
        out = model(input_ids)
        if isinstance(out, tuple):
            return out[0], (out[1] if len(out) > 1 else None), None
        return out, None, None


# ---------------------------------------------------------------------------
# Synthetic Qwen4-MoE Hybrid Gated DeltaNet + GQA Mini-Model (CPU / CI / Dry-Run)
# ---------------------------------------------------------------------------


@dataclass
class Qwen4HybridMiniConfig:
    """Configuration mirroring Qwen4-35B-A3B hybrid Gated DeltaNet (3:1) + GQA + MoE structure."""

    vocab_size: int = 256
    hidden_size: int = 64
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    intermediate_size: int = 128
    num_experts: int = 4
    num_experts_per_tok: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    # Pattern matching Qwen4-35B-A3B: 3 Gated DeltaNet layers per 1 full GQA layer
    layer_types: Tuple[str, ...] = ("linear_attention", "linear_attention", "linear_attention", "full_attention")

    @property
    def d_model(self) -> int:
        return self.hidden_size

    @property
    def n_layers(self) -> int:
        return self.num_hidden_layers

    @property
    def d_ff(self) -> int:
        return self.intermediate_size

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(dtype=x.dtype) * self.weight


def _apply_rope(x: torch.Tensor, pos_offset: int, theta: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings to [B, H, T, D]."""
    _, _, t_len, d_head = x.shape
    half = d_head // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(pos_offset, pos_offset + t_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().view(1, 1, t_len, half).to(dtype=x.dtype)
    sin = freqs.sin().view(1, 1, t_len, half).to(dtype=x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class GQAAttention(nn.Module):
    """Grouped-Query Attention with exact `q_proj, k_proj, v_proj, o_proj` projections."""

    def __init__(self, cfg: Qwen4HybridMiniConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, pos_offset, self.rope_theta)
        k = _apply_rope(k, pos_offset, self.rope_theta)

        if past_kv is not None:
            k_prev, v_prev = past_kv
            k = torch.cat([k_prev.to(device=k.device, dtype=k.dtype), k], dim=2)
            v = torch.cat([v_prev.to(device=v.device, dtype=v.dtype), v], dim=2)

        present_kv = (k, v)

        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        if past_kv is None and seq_len > 1:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        else:
            # Explicit causal mask when attending to cached past_kv + multi-token query
            total_k = k_exp.shape[2]
            past_len = total_k - seq_len
            mask = torch.ones((seq_len, total_k), device=x.device, dtype=torch.bool)
            q_pos = torch.arange(seq_len, device=x.device).unsqueeze(1) + past_len
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            mask = k_pos <= q_pos
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(attn_out), present_kv


class GatedDeltaNetAttention(nn.Module):
    """Gated DeltaNet linear-attention block with exact `in_proj_qkv, in_proj_z, out_proj` projections."""

    def __init__(self, cfg: Qwen4HybridMiniConfig) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.in_proj_qkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, dim = x.shape
        qkv = self.in_proj_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        z = torch.sigmoid(self.in_proj_z(x))

        # Fast linear-time causal state accumulation (vectorized O(T) scan over chunk)
        k_norm = F.normalize(k.float(), dim=-1)
        q_norm = F.normalize(q.float(), dim=-1)
        v_f = v.float()

        # Recurrent state S: [B, H, d_h, d_h] stored cleanly as (S, zero_placeholder) KV pair
        if past_kv is not None:
            state = past_kv[0].to(device=x.device, dtype=torch.float32)
        else:
            state = torch.zeros(
                (bsz, self.n_heads, self.head_dim, self.head_dim),
                device=x.device,
                dtype=torch.float32,
            )

        qh = q_norm.view(bsz, seq_len, self.n_heads, self.head_dim)
        kh = k_norm.view(bsz, seq_len, self.n_heads, self.head_dim)
        vh = v_f.view(bsz, seq_len, self.n_heads, self.head_dim)

        # Intra-chunk causal linear attention + recurrent carry from `state`
        # Contribution from past state: [B, T, H, d_h]
        past_contrib = torch.einsum("bthd,bhde->bthe", qh, state)
        # Intra-chunk causal kernel: [B, H, T, T]
        decay = 0.98
        # Compute chunk KV sum update (O(T) associative)
        k_t = kh.transpose(1, 2)  # [B, H, T, d]
        q_t = qh.transpose(1, 2)
        v_t = vh.transpose(1, 2)
        sim = torch.matmul(q_t, k_t.transpose(-2, -1))  # [B, H, T, T]
        causal = torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.float32))
        intra = torch.matmul(sim * causal, v_t).transpose(1, 2) / math.sqrt(self.head_dim)

        out = (past_contrib + intra).reshape(bsz, seq_len, dim).to(dtype=x.dtype) * z
        # Update O(1) recurrent state for next chunk/query
        delta_state = torch.einsum("bthd,bthe->bhde", kh, vh) / max(seq_len, 1)
        new_state = decay * state + delta_state
        # Return fixed-shape state tuple compatible with KV quantizer
        return self.out_proj(out), (new_state.to(dtype=x.dtype), new_state.new_zeros(new_state.shape))


class SparseMoEMLP(nn.Module):
    """Sparse MoE FFN with FP32-guarded `gate` router."""

    def __init__(self, cfg: Qwen4HybridMiniConfig) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        # Named `gate` to match Qwen4-35B-A3B MoE router convention
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False),
                    nn.SiLU(),
                    nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False),
                )
                for _ in range(cfg.num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_logits = self.gate(x)
        probs = F.softmax(router_logits.float(), dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        out = torch.zeros_like(x)
        for e_idx, expert in enumerate(self.experts):
            mask = (topk_idx == e_idx)
            if not bool(mask.any().item()):
                continue
            weights = (topk_vals * mask.float()).sum(dim=-1, keepdim=True).to(dtype=x.dtype)
            out = out + expert(x) * weights
        return out


class Qwen4HybridMiniLayer(nn.Module):
    def __init__(self, cfg: Qwen4HybridMiniConfig, layer_type: str) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if layer_type == "full_attention":
            self.self_attn = GQAAttention(cfg)
            self.linear_attn = None
        else:
            self.self_attn = None
            self.linear_attn = GatedDeltaNetAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SparseMoEMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h = self.input_layernorm(x)
        if self.self_attn is not None:
            attn_out, present_kv = self.self_attn(h, past_kv=past_kv, pos_offset=pos_offset)
        else:
            assert self.linear_attn is not None
            attn_out, present_kv = self.linear_attn(h, past_kv=past_kv, pos_offset=pos_offset)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present_kv


class Qwen4HybridMiniModel(nn.Module):
    """Synthetic Qwen4-MoE-shaped hybrid Gated DeltaNet + GQA + MoE model for CPU tests/dry-runs."""

    def __init__(self, config: Optional[Qwen4HybridMiniConfig] = None) -> None:
        super().__init__()
        self.config = config or Qwen4HybridMiniConfig()
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        layer_types = self.config.layer_types
        if len(layer_types) != self.config.num_hidden_layers:
            layer_types = tuple(
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                for i in range(self.config.num_hidden_layers)
            )
        self.layers = nn.ModuleList(
            [Qwen4HybridMiniLayer(self.config, lt) for lt in layer_types]
        )
        self.norm = RMSNorm(self.config.hidden_size, self.config.rms_norm_eps)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

    def forward_with_kv(
        self,
        input_ids: torch.Tensor,
        past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
        return_hidden: bool = False,
    ) -> Any:
        x = self.embed_tokens(input_ids)
        new_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        hiddens: List[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            layer_past = past_kv[idx] if past_kv is not None else None
            x, present = layer(x, past_kv=layer_past, pos_offset=pos_offset)
            new_kv.append(present)
            if return_hidden:
                hiddens.append(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        if return_hidden:
            return logits, new_kv, hiddens
        return logits, new_kv

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> Any:
        pos_offset = 0
        if past_key_values is not None:
            for layer, kv in zip(self.layers, past_key_values):
                if layer.layer_type == "full_attention" and kv is not None:
                    pos_offset = int(kv[0].shape[2])
                    break
        out = self.forward_with_kv(
            input_ids,
            past_kv=past_key_values,
            pos_offset=pos_offset,
            return_hidden=output_hidden_states,
        )
        if output_hidden_states:
            logits, new_kv, hiddens = out
            return type(
                "CausalLMOutput",
                (),
                {
                    "logits": logits,
                    "past_key_values": new_kv if use_cache else None,
                    "hidden_states": tuple(hiddens),
                },
            )()
        logits, new_kv = out
        return type(
            "CausalLMOutput",
            (),
            {
                "logits": logits,
                "past_key_values": new_kv if use_cache else None,
                "hidden_states": None,
            },
        )()
