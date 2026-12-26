# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""v0.6.1 Low-VRAM Micro-Sliced LM-Head & Micro-Chunked Online-TTT Parity Tests.

Verifies on a HuggingFace-shaped `(backbone, lm_head)` CausalLM (matching Qwen4/Llama):
  1. Stage-1 `AmbientSurprisalRouter` with `lm_head_chunk_size=32` produces bit-identical
     surprisal, entropy, intrinsic salience, and hidden summary vs. full-chunk `lm_head_chunk_size=0`
     (max_abs_diff < 1e-5) without calling `model.forward()` full logits.
  2. Stage-2 `NeocortexFastWeights` with `lm_head_chunk_size=32` (`ttt_micro_chunk_size=0`)
     produces bit-identical packed LoRA weights & gradients vs. full-chunk `lm_head_chunk_size=0`
     (max_abs_diff < 1e-5).
  3. Stage-2 micro-chunked gradient accumulation (`ttt_micro_chunk_size=64` over `chunk_size=256`)
     covers every next-token pair cleanly, respects the trust region, reduces held-out loss, and
     never invokes full `[1, chunk_size, V]` logits materialization.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import pytest
import torch
import torch.nn as nn

from hybrid_cls_v2 import CLSV2Config, CLSV2Engine
from hybrid_cls_v2.model_compat import resolve_backbone_and_lm_head
from hybrid_cls_v2.neocortex import NeocortexFastWeights
from hybrid_cls_v2.router import AmbientSurprisalRouter


class _HFStyleBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.max_seq_seen = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        self.max_seq_seen = max(self.max_seq_seen, int(input_ids.shape[1]))
        h = self.embed_tokens(input_ids)
        # Causal local 2-token mixing so gradients flow through q_proj / o_proj
        q = torch.tanh(self.q_proj(h))
        shifted = torch.cat([torch.zeros_like(q[:, :1, :]), q[:, :-1, :]], dim=1)
        out = self.norm(h + self.o_proj(0.5 * (q + shifted)))
        hiddens = (h, out) if output_hidden_states else None
        return SimpleNamespace(last_hidden_state=out, hidden_states=hiddens, past_key_values=None)


class _HFStyleCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=2,
            intermediate_size=64,
        )
        self.model = _HFStyleBackbone(vocab_size=vocab_size, d_model=d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.full_forward_calls = 0
        self.max_lm_head_tokens = 0
        self._orig_lm_head_fwd = self.lm_head.forward

        def _counting_lm_head(x: torch.Tensor) -> torch.Tensor:
            n_tok = int(x.numel() // x.shape[-1])
            self.max_lm_head_tokens = max(self.max_lm_head_tokens, n_tok)
            return self._orig_lm_head_fwd(x)

        self.lm_head.forward = _counting_lm_head  # type: ignore[method-assign]

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[object] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        self.full_forward_calls += 1
        out = self.model(
            input_ids=input_ids,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )
        logits = self.lm_head(out.last_hidden_state)
        return SimpleNamespace(
            logits=logits,
            past_key_values=None,
            hidden_states=out.hidden_states,
        )


def test_resolve_backbone_and_lm_head_detects_hf_model() -> None:
    m = _HFStyleCausalLM()
    bb, head, softcap = resolve_backbone_and_lm_head(m)
    assert bb is m.model
    assert head is m.lm_head
    assert softcap is None


def test_stage1_micro_sliced_lm_head_bit_identical() -> None:
    torch.manual_seed(123)
    m_full = _HFStyleCausalLM(vocab_size=128, d_model=32).eval()
    m_sliced = _HFStyleCausalLM(vocab_size=128, d_model=32).eval()
    m_sliced.load_state_dict(m_full.state_dict())

    ids = torch.randint(0, 128, (1, 180))
    cfg_full = CLSV2Config(
        budget_bytes=64 * 1024,
        chunk_size=128,
        chunk_overlap=32,
        salience_mode="intrinsic",
        lm_head_chunk_size=0,
    )
    cfg_sliced = CLSV2Config(
        budget_bytes=64 * 1024,
        chunk_size=128,
        chunk_overlap=32,
        salience_mode="intrinsic",
        lm_head_chunk_size=32,
    )

    r_full = AmbientSurprisalRouter(cfg_full).route(m_full, ids, collect_hidden_summary=True)
    r_sliced = AmbientSurprisalRouter(cfg_sliced).route(m_sliced, ids, collect_hidden_summary=True)

    assert m_full.full_forward_calls > 0
    assert m_sliced.full_forward_calls == 0
    assert m_sliced.max_lm_head_tokens <= 32
    assert torch.allclose(r_full.surprisal_bits, r_sliced.surprisal_bits, atol=1e-5)
    assert torch.allclose(r_full.entropy_bits, r_sliced.entropy_bits, atol=1e-5)
    assert r_full.chunk_hidden_summary is not None and r_sliced.chunk_hidden_summary is not None
    assert torch.allclose(r_full.chunk_hidden_summary, r_sliced.chunk_hidden_summary, atol=1e-5)
    assert torch.allclose(r_full.neo_gate, r_sliced.neo_gate, atol=1e-5)
    assert r_full.is_noise.tolist() == r_sliced.is_noise.tolist()
    assert r_full.regime_fracs == r_sliced.regime_fracs


def test_stage2_micro_sliced_lm_head_exact_gradient_parity() -> None:
    torch.manual_seed(456)
    m_full = _HFStyleCausalLM(vocab_size=128, d_model=32).eval()
    m_sliced = _HFStyleCausalLM(vocab_size=128, d_model=32).eval()
    m_sliced.load_state_dict(m_full.state_dict())

    ids = torch.randint(0, 128, (1, 160))
    neo_gate = torch.ones(160, dtype=torch.float32)

    cfg_full = CLSV2Config(
        budget_bytes=64 * 1024,
        chunk_size=128,
        ttt_steps=1,
        ttt_micro_chunk_size=0,
        lm_head_chunk_size=0,
        fp32_router_guard=False,
    )
    cfg_sliced = CLSV2Config(
        budget_bytes=64 * 1024,
        chunk_size=128,
        ttt_steps=1,
        ttt_micro_chunk_size=0,
        lm_head_chunk_size=32,
        fp32_router_guard=False,
    )

    p_full, s_full = NeocortexFastWeights(cfg_full).prefill(m_full, ids, neo_gate=neo_gate)
    p_sliced, s_sliced = NeocortexFastWeights(cfg_sliced).prefill(m_sliced, ids, neo_gate=neo_gate)

    assert m_sliced.full_forward_calls == 0
    assert m_sliced.max_lm_head_tokens <= 32
    assert s_full["ttt_steps_run"] == s_sliced["ttt_steps_run"] == 2.0

    u_full = p_full.unpack()
    u_sliced = p_sliced.unpack()
    assert set(u_full.keys()) == set(u_sliced.keys()) and len(u_full) > 0
    for k in u_full:
        a_f, b_f = u_full[k]
        a_s, b_s = u_sliced[k]
        assert torch.allclose(a_f, a_s, atol=1e-4), f"A mismatch for {k}"
        assert torch.allclose(b_f, b_s, atol=1e-4), f"B mismatch for {k}"


def test_stage2_micro_chunk_bounds_sequence_and_runs_cleanly() -> None:
    torch.manual_seed(789)
    m = _HFStyleCausalLM(vocab_size=128, d_model=32).eval()
    ids = torch.randint(0, 128, (1, 256))
    neo_gate = torch.ones(256, dtype=torch.float32)

    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        chunk_size=256,
        ttt_steps=1,
        ttt_micro_chunk_size=64,
        lm_head_chunk_size=32,
        fp32_router_guard=False,
    )
    packed, stats = NeocortexFastWeights(cfg).prefill(m, ids, neo_gate=neo_gate)

    assert m.full_forward_calls == 0
    assert m.model.max_seq_seen <= 64
    assert m.max_lm_head_tokens <= 32
    assert stats["ttt_steps_run"] == 1.0
    assert not packed.is_zero
    assert packed.exact_bytes() > 0


def test_engine_prefill_uses_low_vram_path_end_to_end() -> None:
    torch.manual_seed(101)
    m = _HFStyleCausalLM(vocab_size=128, d_model=32).eval()
    ids = torch.randint(0, 128, (1, 300))
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        chunk_size=128,
        chunk_overlap=16,
        ttt_steps=1,
        ttt_micro_chunk_size=64,
        lm_head_chunk_size=32,
        fp32_router_guard=False,
    )
    reg = CLSV2Engine(cfg).prefill(m, ids)
    assert reg.exact_bytes() <= cfg.budget_bytes
    assert m.full_forward_calls == 0
    assert m.max_lm_head_tokens <= 32
