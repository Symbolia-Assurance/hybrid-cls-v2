# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""v0.4.0 Tests: End-to-End Generative Parity & Multi-Domain Benchmark Suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.bench_generative_suite import (  # noqa: E402
    build_arg_parser,
    build_chat_framing,
    encode_with_exact_offsets,
    extend_full_kv_chunked,
    greedy_generate_cls_v2,
    greedy_generate_full_kv,
    kl_divergence_nats,
    normalize_and_match_answer,
    prefill_full_kv_chunked,
    run_benchmark_suite,
    run_suite_a_ruler_niah,
    run_suite_b_code_qa,
    run_suite_c_document_qa,
)
from benchmarks.reproduce_o1_kvcache import ByteTokenizer  # noqa: E402
from hybrid_cls_v2 import (  # noqa: E402
    CLSV2Config,
    CLSV2Engine,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    measure_physical_tensor_bytes,
)


def _make_mini_model(seed: int = 2026) -> Qwen4HybridMiniModel:
    torch.manual_seed(seed)
    cfg = Qwen4HybridMiniConfig(
        vocab_size=256,
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        num_experts=4,
        num_experts_per_tok=2,
    )
    return Qwen4HybridMiniModel(cfg).eval()


# ---------------------------------------------------------------------------
# Realistic Mutable HuggingFace Hybrid/Dynamic Cache Mock (Qwen4-style)
# ---------------------------------------------------------------------------


class _MockHFHybridCache:
    """Mimics HuggingFace DynamicCache / Qwen3_5DynamicCache with in-place mutation."""

    def __init__(self) -> None:
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self.recurrent_states: List[torch.Tensor] = []

    def get_seq_length(self) -> int:
        if not self.key_cache:
            return 0
        return int(self.key_cache[0].shape[2])

    def update(self, k: torch.Tensor, v: torch.Tensor, rec: torch.Tensor) -> None:
        if not self.key_cache:
            self.key_cache.append(k)
            self.value_cache.append(v)
            self.recurrent_states.append(rec)
        else:
            # Mutate in-place exactly like HuggingFace DynamicCache / HybridCache
            self.key_cache[0] = torch.cat([self.key_cache[0], k], dim=2)
            self.value_cache[0] = torch.cat([self.value_cache[0], v], dim=2)
            self.recurrent_states[0] = 0.9 * self.recurrent_states[0] + rec


class _MockHFHybridCausalLM(nn.Module):
    """HuggingFace-style CausalLM (no `forward_with_kv`) returning mutable `_MockHFHybridCache`."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = type(
            "MockCfg",
            (),
            {
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 64,
            },
        )()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(hidden_size, hidden_size, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.recorded_step_shapes: List[Tuple[int, int]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[_MockHFHybridCache] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> Any:
        bsz, seq_len = input_ids.shape
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        self.recorded_step_shapes.append((past_len, int(seq_len)))

        x = self.embed(input_ids)
        q = self.q_proj(x).unsqueeze(1)
        k = self.k_proj(x).unsqueeze(1)
        v = self.v_proj(x).unsqueeze(1)
        rec = self.in_proj_qkv(x).mean(dim=1) * torch.sigmoid(self.in_proj_z(x).mean(dim=1))

        cache = past_key_values if past_key_values is not None else _MockHFHybridCache()
        if use_cache or past_key_values is not None:
            cache.update(k, v, rec)
            k_full = cache.key_cache[0]
            v_full = cache.value_cache[0]
            rec_state = cache.recurrent_states[0]
        else:
            k_full, v_full, rec_state = k, v, rec

        # Simple causal/prefix-aware attention over cached K/V + recurrent state
        scores = torch.matmul(q, k_full.transpose(-2, -1)) / (x.shape[-1] ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_full).squeeze(1)
        h = x + self.o_proj(ctx) + self.out_proj(rec_state.unsqueeze(1).expand_as(x))
        logits = self.lm_head(h)

        return type(
            "CausalLMOutput",
            (),
            {
                "logits": logits,
                "past_key_values": cache if use_cache else None,
                "hidden_states": (h,) if output_hidden_states else None,
            },
        )()


# ---------------------------------------------------------------------------
# Slow Subword Tokenizer Without `return_offsets_mapping`
# ---------------------------------------------------------------------------


class _SlowSubwordTokenizer:
    """Slow tokenizer that rejects `return_offsets_mapping=True` to test `piece_align` fallback."""

    eos_token_id = 2

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {"<pad>": 0, "<bos>": 1, "<|im_end|>": 2}
        self._id2tok: Dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<|im_end|>"}

    def _intern(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = len(self._vocab)
            self._vocab[piece] = tid
            self._id2tok[tid] = piece
        return tid

    def __call__(self, text: str, return_offsets_mapping: bool = False, **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        if return_offsets_mapping:
            raise NotImplementedError("Slow tokenizer does not implement return_offsets_mapping")
        return {"input_ids": self.encode(text)}

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        ids: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            step = min(3, n - i) if text[i].isalnum() else 1
            ids.append(self._intern(text[i : i + step]))
            i += step
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        for tid in ids:
            tok = self._id2tok.get(int(tid), "")
            if skip_special_tokens and int(tid) in (0, 1, 2):
                continue
            out.append(tok)
        return "".join(out)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> Any:
        assert enable_thinking is False
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        rendered = "".join(parts)
        return self.encode(rendered) if tokenize else rendered


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_cls_v2_incremental_greedy_decode_tuple_kv_determinism_and_no_replay():
    model = _make_mini_model(seed=101)
    tok = ByteTokenizer()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=256,
        max_hippocampus_tokens=256,
        session_cache_kv=True,
        kv_quant_bits=4,
    )
    engine = CLSV2Engine(cfg)

    ctx_text = (
        "# FILE: auth/gate.py\n"
        "def verify_access_10(score: int) -> bool:\n"
        "    if score >= 80:\n"
        "        return True\n"
        "    return False\n"
    ) * 16
    ctx_ids = torch.tensor([tok.encode(ctx_text)], dtype=torch.long)
    reg = engine.prefill(model, ctx_ids, source_text=ctx_text, repo_id="test/tuple-kv")
    sess = engine.materialize_session(model, reg, device=torch.device("cpu"))
    assert sess.hippocampus_prefill_calls == 1

    q_ids = torch.tensor([tok.encode("Question: verify_access_10(80)?\nAnswer: ")], dtype=torch.long)
    out1 = greedy_generate_cls_v2(
        engine, model, tok, sess, q_ids, ["verify_access_10"], max_new_tokens=8, stop_ids=set()
    )
    out2 = greedy_generate_cls_v2(
        engine, model, tok, sess, q_ids, ["verify_access_10"], max_new_tokens=8, stop_ids=set()
    )

    assert len(out1.generated_ids) == 8
    assert out1.generated_ids == out2.generated_ids
    assert torch.allclose(out1.first_logits, out2.first_logits, atol=1e-6)
    assert sess.hippocampus_prefill_calls == 1
    assert sess.query_count == 2


def test_cls_v2_incremental_greedy_decode_hf_dynamic_cache_compat():
    torch.manual_seed(202)
    model = _MockHFHybridCausalLM(vocab_size=256, hidden_size=32).eval()
    tok = ByteTokenizer()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=128,
        max_hippocampus_tokens=96,
        session_cache_kv=True,
        kv_quant_bits=4,
    )
    engine = CLSV2Engine(cfg)

    ctx_text = 'SECRET_KEY_A = "a1b2c3d4e5f60718293a4b5c6d7e8f90"\n' + ("routine line\n" * 40)
    ctx_ids = torch.tensor([tok.encode(ctx_text)], dtype=torch.long)
    reg = engine.prefill(model, ctx_ids, source_text=ctx_text, repo_id="test/hf-cache")
    sess = engine.materialize_session(model, reg, device=torch.device("cpu"))

    assert sess.hippocampus_kv.raw_fallback_cache is not None
    hippo_len = sess.hippocampus_token_count
    assert sess.hippocampus_kv.raw_fallback_cache.get_seq_length() == hippo_len

    q_ids = torch.tensor([tok.encode("SECRET_KEY_A?")], dtype=torch.long)
    q_len = int(q_ids.shape[1])

    model.recorded_step_shapes.clear()
    out1 = greedy_generate_cls_v2(
        engine, model, tok, sess, q_ids, ["SECRET_KEY_A"], max_new_tokens=5, stop_ids=set()
    )
    # Verify exact incremental past_kv progression: (H, Q), (H+Q, 1), (H+Q+1, 1), ...
    expected_shapes = [(hippo_len, q_len)] + [(hippo_len + q_len + i, 1) for i in range(4)]
    assert model.recorded_step_shapes == expected_shapes
    # Verify underlying session cache was NOT mutated in place!
    assert sess.hippocampus_kv.raw_fallback_cache.get_seq_length() == hippo_len

    out2 = greedy_generate_cls_v2(
        engine, model, tok, sess, q_ids, ["SECRET_KEY_A"], max_new_tokens=5, stop_ids=set()
    )
    assert out1.generated_ids == out2.generated_ids
    assert torch.allclose(out1.first_logits, out2.first_logits, atol=1e-6)

    # Also verify full_kv chunked prefill + incremental extend on mutable HF cache
    full_pre = prefill_full_kv_chunked(model, ctx_ids, chunk_size=128)
    assert full_pre.ok is True
    assert full_pre.base_kv_cpu.get_seq_length() == int(ctx_ids.shape[1])
    extra_ids = torch.tensor([tok.encode("\nAmendment: 60 days\n")], dtype=torch.long)
    full_ext = extend_full_kv_chunked(model, full_pre, extra_ids, chunk_size=128)
    assert full_ext.ok is True
    assert full_ext.base_kv_cpu.get_seq_length() == int(ctx_ids.shape[1] + extra_ids.shape[1])
    f_out = greedy_generate_full_kv(model, tok, full_ext, q_ids, max_new_tokens=4, stop_ids=set())
    assert len(f_out.generated_ids) == 4


def test_piece_align_slow_tokenizer_exact_bpe_offsets():
    slow_tok = _SlowSubwordTokenizer()
    sample = (
        "Contract Reference: CTR-8841-992B\n"
        "Clause 33.4: Provider shall not be liable for aggregate claims exceeding $250,000.\n"
    )
    ids, offs, mode = encode_with_exact_offsets(slow_tok, sample)
    assert mode == "piece_align"
    assert offs is not None
    assert len(offs) == len(ids)
    # Every offset span reconstructs the exact original text slice
    reconstructed = "".join(sample[a:b] for a, b in offs)
    assert reconstructed == sample

    framing = build_chat_framing(slow_tok)
    assert framing.mode == "chat_template_enable_thinking_false"
    assert framing.enable_thinking_disabled is True
    assert "<think>\n\n</think>" in framing.assistant_suffix


def test_answer_normalizer_and_kl_divergence():
    assert normalize_and_match_answer("CTR-8841-992B.", "CTR-8841-992B", "exact_id")[0] is True
    assert normalize_and_match_answer("<think>\n</think>\n`True`", "True", "boolean")[0] is True
    assert normalize_and_match_answer("False", "True", "boolean")[0] is False
    assert normalize_and_match_answer("No.", "No", "yes_no")[0] is True
    assert normalize_and_match_answer("Yes", "No", "yes_no")[0] is False
    assert normalize_and_match_answer("$250,000.", "$250,000", "currency")[0] is True
    assert normalize_and_match_answer("60 calendar days", "60", "number")[0] is True

    logits = torch.tensor([1.0, 2.0, -0.5, 0.2])
    assert kl_divergence_nats(logits, logits) == 0.0
    assert kl_divergence_nats(logits, logits * 0.25) > 0.0


def test_suite_a_ruler_niah_o1_flat_and_span_retention():
    model = _make_mini_model(seed=301)
    tok = ByteTokenizer()
    framing = build_chat_framing(tok)
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=1024,
        session_cache_kv=True,
    )
    engine = CLSV2Engine(cfg)

    res = run_suite_a_ruler_niah(
        model=model,
        tokenizer=tok,
        engine=engine,
        framing=framing,
        stop_ids=set(),
        lengths=(2048, 4096),
        max_new_tokens=6,
        full_kv_max_length=None,
        device=torch.device("cpu"),
        seed=20261225,
    )
    assert res["register_bytes_strictly_o1_flat"] is True
    assert len(res["results_by_length"]) == 2
    for row in res["results_by_length"]:
        assert row["full_kv"]["status"] == "OK"
        assert row["cls_v2"]["register_bytes"] == row["cls_v2"]["physical_tensor_bytes"]
        assert row["cls_v2"]["escalations"] == 0
        assert row["mean_next_token_kl_nats"] is not None
        # All 3 MK-NIAH needles + multi-hop final value retained verbatim in Hippocampus!
        for p in row["probes"]:
            assert p["span_retained_in_hippocampus"] is True


def test_suite_b_code_qa_logic_flip_and_fail_closed_spill():
    model = _make_mini_model(seed=302)
    tok = ByteTokenizer()
    framing = build_chat_framing(tok)
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=1024,
        session_cache_kv=True,
    )
    engine = CLSV2Engine(cfg)

    res = run_suite_b_code_qa(
        model=model,
        tokenizer=tok,
        engine=engine,
        framing=framing,
        stop_ids=set(),
        code_length=2048,
        max_new_tokens=6,
        full_kv_max_length=None,
        device=torch.device("cpu"),
        seed=20261225,
    )
    assert res["variants"]["clean"]["full_kv_status"] == "OK"
    assert res["variants"]["defect"]["full_kv_status"] == "OK"
    assert "cls_v2_raw_accuracy" in res["variants"]["clean"]
    assert "cls_v2_e2e_fail_closed_accuracy" in res["variants"]["clean"]
    assert "cls_v2_e2e_flips_detected" in res["logic_flip_sensitivity"]
    assert res["fail_closed_spill_audit"]["overload_spill_triggered"] is True
    assert res["fail_closed_spill_audit"]["silent_false_passes"] == 0
    assert res["fail_closed_spill_audit"]["passed"] is True


def test_suite_c_document_qa_salience_and_update_diff():
    model = _make_mini_model(seed=303)
    tok = ByteTokenizer()
    framing = build_chat_framing(tok)
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=1024,
        session_cache_kv=True,
    )
    engine = CLSV2Engine(cfg)

    res = run_suite_c_document_qa(
        model=model,
        tokenizer=tok,
        engine=engine,
        framing=framing,
        stop_ids=set(),
        doc_lengths=(4096,),
        max_new_tokens=6,
        full_kv_max_length=None,
        device=torch.device("cpu"),
        seed=20261225,
    )
    row = res["results_by_length"][0]
    assert row["register_bytes_flat_o1"] is True
    assert {"document_id", "constraint_clause", "metadata_kv", "section_heading"} <= set(
        row["document_salience_kinds"]
    )
    assert row["update_diff_speedup_vs_full_prefill"] > 1.0
    for p in row["before_update_diff"]["probes"]:
        assert p["span_retained_in_hippocampus"] is True
    for p in row["after_update_diff"]["probes"]:
        assert p["span_retained_in_hippocampus"] is True


def test_neocortex_trust_region_and_synaptic_habituation_anti_parrot():
    """Verify O(r^2) Frobenius trust-region clamp & synaptic habituation prevent boilerplate parroting."""
    from hybrid_cls_v2.neocortex import lora_effective_fro_norm

    # 1. Verify O(r^2(d_in + d_out)) Frobenius helper matches dense ||scale * (B @ A)||_F exactly
    torch.manual_seed(777)
    a_test = torch.randn(8, 64)
    b_test = torch.randn(48, 8)
    fast_fro = lora_effective_fro_norm(a_test, b_test, scale=0.35)
    dense_fro = float(torch.linalg.norm(0.35 * (b_test @ a_test), ord="fro").item())
    assert abs(fast_fro - dense_fro) < 1e-4

    # 2. Stress-test across 4k -> 16k -> 32k of identical repeated legal contract boilerplate
    model = _make_mini_model(seed=405)
    tok = ByteTokenizer()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        ttt_lr=3e-3,
        chunk_size=512,
        max_hippocampus_tokens=1024,
        session_cache_kv=False,
    )
    engine = CLSV2Engine(cfg)
    max_norm = 0.15

    repeated_para = (
        "The parties agree to cooperate in good faith regarding routine operational scheduling, "
        "quarterly status reviews, administrative correspondence, and archival record maintenance "
        "across all regional offices during the term of this agreement.\n"
    )
    header = "# Master Services Agreement\nContract Reference: CTR-8841-992B\n"

    reg_32k = None
    steps_by_len: Dict[int, float] = {}
    for target_len in (4096, 16384, 32768):
        text = header + repeated_para * ((target_len // len(repeated_para)) + 2)
        ids = torch.tensor([tok.encode(text)[:target_len]], dtype=torch.long)
        reg = engine.prefill(model, ids, source_text=text[:target_len], repo_id=f"anti-parrot-{target_len}")
        steps_by_len[target_len] = float(reg.meta["ttt_steps_run"])

        # Every unpacked module Delta W = B_u @ A_u MUST strictly obey ||Delta W||_F <= max_norm!
        unpacked = reg.neocortex.unpack(device=torch.device("cpu"), dtype=torch.float32)
        for mod_name, (a_u, b_u) in unpacked.items():
            fn = lora_effective_fro_norm(a_u, b_u, scale=1.0)
            assert fn <= max_norm + 1e-3, (
                f"Module {mod_name} at L={target_len} exceeded trust region: {fn:.4f} > {max_norm}"
            )
        if target_len == 32768:
            reg_32k = reg

    # Synaptic habituation MUST prevent 32k identical boilerplate from taking 64 unrestrained steps!
    assert steps_by_len[32768] < 16.0, f"Expected habituation on 32k boilerplate, got {steps_by_len[32768]} steps"

    # 3. Repeated incremental update_diff() commits MUST also stay strictly inside the trust region!
    assert reg_32k is not None
    reg_cur = reg_32k
    for commit_idx in range(15):
        diff_txt = (
            f"## Amendment {commit_idx + 1}\n"
            f"Amendment Reference: AMD-2026-{commit_idx:04d}\n"
            "Notice Deadline: Termination must not take effect with fewer than 60 calendar days written notice.\n"
        )
        reg_cur = engine.update_diff(
            model,
            reg_cur,
            torch.tensor([tok.encode(diff_txt)], dtype=torch.long),
            diff_text=diff_txt,
        )
        unpacked = reg_cur.neocortex.unpack(device=torch.device("cpu"), dtype=torch.float32)
        for mod_name, (a_u, b_u) in unpacked.items():
            fn = lora_effective_fro_norm(a_u, b_u, scale=1.0)
            assert fn <= max_norm + 1e-3, (
                f"Module {mod_name} drifted past trust region on update_diff #{commit_idx}: {fn:.4f}"
            )


def test_end_to_end_dry_run_all_four_suites_and_json_output(tmp_path: Path):
    out_file = tmp_path / "v040_dry_run.json"
    parser = build_arg_parser()
    # Verify default --max-new-tokens bumped to 24 (avoids truncating 24-char API keys)
    default_args = parser.parse_args([])
    assert default_args.max_new_tokens == 24

    args = parser.parse_args(
        [
            "--mode",
            "dry-run",
            "--lengths",
            "2048,4096",
            "--code-length",
            "2048",
            "--doc-lengths",
            "4096",
            "--telemetry-length",
            "2048",
            "--intrinsic-length",
            "2048",
            "--max-new-tokens",
            "6",
            "--num-timed-queries",
            "2",
            "--output",
            str(out_file),
        ]
    )
    report = run_benchmark_suite(args)

    assert report["schema"] == "hybrid_cls_v2.generative_suite.v040"
    assert report["mode"] == "dry-run"
    assert set(report["suites"].keys()) == {
        "ruler_niah",
        "code_qa",
        "document_qa",
        "throughput_and_latency",
        "intrinsic_zero_regex",
        "neocortex_ablation",
    }
    intr = report["suites"]["intrinsic_zero_regex"]
    assert intr["salience_mode"] == "intrinsic"
    assert intr["zero_regex_enforced"] is True
    assert intr["full_kv_status"] == "OK"
    assert intr["register_bytes"] == intr["physical_tensor_bytes"]

    tel = report["suites"]["throughput_and_latency"]
    assert "causal_conv1d" in tel["kernels"]
    assert "flash_attn" in tel["kernels"]
    assert tel["cls_v2"]["hippocampus_prefill_calls"] == 1
    assert tel["cls_v2"]["register_bytes_flat_after_diff"] is True
    assert tel["cls_v2"]["register_bytes"] == tel["cls_v2"]["physical_tensor_bytes"]
    assert tel["full_kv"]["status"] == "OK"

    assert out_file.is_file()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["schema"] == "hybrid_cls_v2.generative_suite.v040"
