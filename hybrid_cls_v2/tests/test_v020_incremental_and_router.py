# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""v0.2.0 Tests: Incremental `update_diff()` (<2s commit updates) & `HybridServingRouter`."""

from __future__ import annotations

import torch

from hybrid_cls_v2 import (
    CLSV2Config,
    CLSV2Engine,
    HybridServingRouter,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    ServingRouterConfig,
    measure_physical_tensor_bytes,
)


def _encode(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long).unsqueeze(0)


def _make_model(seed: int = 2026) -> Qwen4HybridMiniModel:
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


def _make_base_repo(n_modules: int = 40) -> tuple[str, str]:
    base_uuid = "4f8c2a91e30b7d56c1a2e4f8b90d3512"
    parts = [
        "# FILE: config/root_anchor.py\n"
        f'ROOT_SIGNING_UUID = "{base_uuid}"\n\n'
    ]
    for i in range(n_modules):
        parts.append(
            f"def compute_pipeline_{i:03d}(xs):\n"
            f"    return sum(x + {i % 7} for x in xs)\n\n"
        )
    return "".join(parts), base_uuid


def test_incremental_update_diff_10_commits_strict_o1_and_fact_preservation():
    model = _make_model()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=1024,
    )
    engine = CLSV2Engine(cfg)

    base_text, base_uuid = _make_base_repo(n_modules=80)
    reg = engine.prefill(model, _encode(base_text), source_text=base_text, repo_id="org/monorepo")
    base_bytes = reg.exact_bytes()
    base_prefill_flops = reg.meta["prefill_flops"]
    assert base_bytes == measure_physical_tensor_bytes(reg)
    assert reg.contains_text_span(base_uuid)

    diff_uuid = "7d3e9b10f4a28c65e1b9a3d7c0f24861"
    for commit_i in range(1, 11):
        if commit_i == 5:
            diff_text = (
                "# FILE: auth/pqc_commit_5.py\n"
                f'COMMIT5_PQC_UUID = "{diff_uuid}"\n'
                "def check_commit5_auth(attempts: int) -> bool:\n"
                "    if attempts >= 5:\n"
                "        return False\n"
                "    return True\n"
            )
        else:
            diff_text = (
                f"# FILE: services/diff_mod_{commit_i:02d}.py\n"
                f"def handle_batch_{commit_i:02d}(items):\n"
                f"    return len(items) + {commit_i}\n"
            )

        reg = engine.update_diff(
            model=model,
            base_register=reg,
            diff_token_ids=_encode(diff_text),
            diff_text=diff_text,
        )
        # Strictly O(1) flat bytes across all 10 incremental commits!
        assert reg.exact_bytes() == base_bytes
        assert reg.exact_bytes() == measure_physical_tensor_bytes(reg)
        assert reg.verify_isolation("org/monorepo") is True
        assert reg.meta["diff_updates_applied"] == float(commit_i)
        # Strictly O(|diff|) compute: each small commit uses far fewer FLOPs than full repo prefill
        assert reg.meta["last_diff_flops"] < base_prefill_flops * 0.25

    # Both the original commit-0 UUID AND commit-5 diff UUID + auth guard survive!
    assert reg.contains_text_span(base_uuid)
    assert reg.contains_text_span(diff_uuid)
    assert reg.contains_text_span("attempts >= 5")


def test_incremental_update_diff_pure_noise_preserves_state_bit_for_bit():
    model = _make_model()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=512,
    )
    engine = CLSV2Engine(cfg)

    base_text, base_uuid = _make_base_repo(n_modules=20)
    reg0 = engine.prefill(model, _encode(base_text), source_text=base_text, repo_id="org/noise-diff")

    gen = torch.Generator().manual_seed(999)
    pure_noise = torch.randint(0, 256, (1, 2048), generator=gen, dtype=torch.long)
    reg1 = engine.update_diff(model=model, base_register=reg0, diff_token_ids=pure_noise)

    assert reg1.meta["noise_shed_ratio"] >= 0.98
    assert reg1.meta["ttt_steps_run"] == 0.0
    # Pure noise commit MUST leave Neocortex Delta W & Hippocampus bit-for-bit untouched!
    assert torch.equal(reg0.neocortex.q_weights, reg1.neocortex.q_weights)
    assert torch.equal(reg0.neocortex.scales, reg1.neocortex.scales)
    assert torch.equal(reg0.hippocampus.tokens, reg1.hippocampus.tokens)
    assert reg1.contains_text_span(base_uuid)


def test_hybrid_serving_router_routing_lru_diff_and_spill_fail_closed():
    model = _make_model()
    cls_cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=512,
    )
    router = HybridServingRouter(
        cls_config=cls_cfg,
        router_config=ServingRouterConfig(
            min_cls_tokens=4096,
            min_reuse_queries=2,
            max_cached_sessions=2,
            force_mode="auto",
        ),
    )

    short_ctx = _encode("def add(a, b):\n    return a + b\n")
    query = _encode("def test_add(): return add(1, 2)\n")

    # 1. Short single-shot prompt -> standard_kv (zero TTT overhead)
    out_short = router.query_context(model, short_ctx, query, expected_queries=1)
    assert out_short.backend_used == "standard_kv"
    assert out_short.route.reason == "short_single_shot_zero_ttt_overhead"
    assert router.cached_session_count == 0

    # 2. Multi-query session -> cls_v2, cached in LRU and reused on hit #2!
    base_text, base_uuid = _make_base_repo(n_modules=30)
    base_ids = _encode(base_text)
    out_q1 = router.query_context(
        model,
        base_ids,
        query,
        session_key="repo-alpha",
        expected_queries=4,
        source_text=base_text,
    )
    assert out_q1.backend_used == "cls_v2"
    assert out_q1.escalated_from_spill is False
    assert router.cached_session_count == 1

    out_q2 = router.query_context(
        model,
        base_ids,
        query,
        session_key="repo-alpha",
        expected_queries=1,
    )
    assert out_q2.backend_used == "cls_v2"
    assert out_q2.route.cache_hit is True
    assert torch.allclose(out_q1.logits, out_q2.logits, atol=1e-5)

    # 3. Incremental diff applied directly on cached session
    diff_text = 'NEW_ROUTER_UUID = "a1b2c3d4e5f60718293a4b5c6d7e8f90"\n'
    sess_after = router.apply_diff(
        model,
        session_key="repo-alpha",
        diff_token_ids=_encode(diff_text),
        diff_text=diff_text,
    )
    assert sess_after.register.contains_text_span(base_uuid)
    assert sess_after.register.contains_text_span("a1b2c3d4e5f60718293a4b5c6d7e8f90")

    # 4. Fail-closed SPILL escalation -> transparently falls back to standard_kv!
    tight_router = HybridServingRouter(
        cls_config=CLSV2Config(
            budget_bytes=4096,
            ttt_steps=0,
            chunk_size=512,
            max_hippocampus_tokens=64,
        ),
        router_config=ServingRouterConfig(force_mode="cls_v2"),
    )
    flood_lines = [
        f'SECRET_FLOOD_{i:02d} = "{i:08x}a1b2c3d4e5f6071899887766"\n' for i in range(30)
    ]
    flood_text = "".join(flood_lines)
    out_spill = tight_router.query_context(
        model,
        _encode(flood_text),
        query,
        session_key="repo-flood",
        query_symbols=["SECRET_FLOOD_25"],
        source_text=flood_text,
    )
    assert out_spill.escalated_from_spill is True
    assert out_spill.backend_used == "standard_kv"


def test_document_salience_extractor_general_prose_contract_o1_recall():
    """Verify domain-general O(1) memory on a 32 KB multi-section English legal/financial document."""
    from hybrid_cls_v2 import DocumentSalienceExtractor

    model = _make_model(seed=404)
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=1024,
    )
    engine = CLSV2Engine(cfg)

    filler_para = (
        "The parties agree to cooperate in good faith regarding routine operational scheduling, "
        "quarterly status reviews, administrative correspondence, and archival record maintenance "
        "across all regional offices during the term of this agreement.\n"
    )
    sections = [
        "# Master Services Agreement\n",
        "Contract Reference: CTR-8841-992B\n",
        "Effective Date: 2026-03-15\n\n",
    ]
    for i in range(65):
        sections.append(f"## Section {i + 1}: General Operational Terms\n")
        sections.append(filler_para * 2)
        if i == 32:
            sections.append(
                "Clause 33.4: Provider shall not be liable for aggregate claims exceeding $250,000 "
                "unless expressly waived in writing by both officers.\n"
            )
    doc_text = "".join(sections)
    assert len(doc_text) >= 32_768

    # 1. DocumentSalienceExtractor finds IDs, metadata dates, and negation/threshold clauses in O(L)
    doc_sites = DocumentSalienceExtractor().extract(doc_text)
    kinds = {s.kind for s in doc_sites}
    assert {"document_id", "constraint_clause", "metadata_kv", "section_heading"} <= kinds

    # 2. Auto-mode prefill preserves buried ID, date, and liability cap inside flat O(1) register
    reg = engine.prefill(model, _encode(doc_text), source_text=doc_text, repo_id="legal/msa-2026")
    base_bytes = reg.exact_bytes()
    assert base_bytes == measure_physical_tensor_bytes(reg)
    assert reg.meta["noise_shed_ratio"] == 0.0
    assert reg.contains_text_span("CTR-8841-992B")
    assert reg.contains_text_span("2026-03-15")
    assert reg.contains_text_span("shall not be liable")
    assert reg.contains_text_span("$250,000")

    # 3. Incremental amendment via update_diff keeps bytes strictly flat and retains all critical terms
    amendment = (
        "## Amendment 1\n"
        "Notice Deadline: Termination must not take effect with fewer than 60 calendar days written notice.\n"
    )
    reg2 = engine.update_diff(model, reg, _encode(amendment), diff_text=amendment)
    assert reg2.exact_bytes() == base_bytes
    assert reg2.contains_text_span("CTR-8841-992B")
    assert reg2.contains_text_span("$250,000")
    assert reg2.contains_text_span("60 calendar days")
