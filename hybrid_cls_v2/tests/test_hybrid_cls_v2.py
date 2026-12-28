# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Comprehensive pytest suite for Hybrid CLS-v2 O(1) Constant-Memory KV-Cache.

Validates all 4 stages, Qwen4-35B-A3B hybrid DeltaNet+GQA architectural compliance,
strict O(1) memory across 4k..128k tokens, zero per-query replay tax, >=95% buried
UUID/signature recall, <1% whole-symbol Bloom decoy FPR, subtle 1-char logic flips,
25-secret SPILL escalation, 100% noise immunity, and O(L) prefill compute scaling.
"""

from __future__ import annotations

import gc
import math
import random
import time
from typing import List, Tuple

import pytest
import torch

from hybrid_cls_v2 import (
    CLSV2Config,
    CLSV2Engine,
    CLSV2Register,
    DEFAULT_LORA_TARGETS,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    SiteTableExtractor,
    WholeSymbolSpillBoundary,
    discover_lora_targets,
    enforce_fp32_routers,
    measure_physical_tensor_bytes,
    verify_fp32_routers,
)


def _encode_bytes(text: str) -> torch.Tensor:
    raw = text.encode("utf-8", errors="ignore")
    return torch.tensor(list(raw), dtype=torch.long).unsqueeze(0)


def _make_clean_polyglot_repo(target_bytes: int, seed: int = 42) -> str:
    """Generate realistic multi-file Python + Rust code of exact target byte length."""
    rng = random.Random(seed)
    chunks: List[str] = []
    idx = 0
    total = 0
    while total < target_bytes:
        if idx % 2 == 0:
            block = (
                f"# module_{idx:04d}.py\n"
                f"def compute_metric_{idx:04d}(values: list[int], scale: int) -> int:\n"
                f"    acc = 0\n"
                f"    for item in values:\n"
                f"        acc += (item * scale) + {rng.randint(1, 9)}\n"
                f"    return acc\n\n"
                f"class PipelineStage{idx:04d}:\n"
                f"    def transform(self, payload: dict) -> dict:\n"
                f"        out = dict(payload)\n"
                f"        out['stage'] = {idx}\n"
                f"        return out\n\n"
            )
        else:
            block = (
                f"// crate_mod_{idx:04d}.rs\n"
                f"pub fn accumulate_window_{idx:04d}(xs: &[u64], bias: u64) -> u64 {{\n"
                f"    let mut total: u64 = bias;\n"
                f"    for v in xs {{\n"
                f"        total = total.wrapping_add(*v);\n"
                f"    }}\n"
                f"    total\n"
                f"}}\n\n"
            )
        chunks.append(block)
        total += len(block.encode("utf-8"))
        idx += 1
    joined = "".join(chunks)
    return joined[:target_bytes]


def _make_mini_model(seed: int = 7) -> Qwen4HybridMiniModel:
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
    model = Qwen4HybridMiniModel(cfg)
    model.eval()
    return model


def test_qwen4_architectural_compliance_and_fp32_router_guard():
    model = _make_mini_model()

    # Exact 7 verified hybrid GQA + Gated DeltaNet LoRA targets
    targets = discover_lora_targets(model, DEFAULT_LORA_TARGETS)
    found_leaves = {t.leaf_name for t in targets}
    assert found_leaves == set(DEFAULT_LORA_TARGETS)

    # Downgrade model to bfloat16, then enforce FP32 routers
    model.to(dtype=torch.bfloat16)
    report = enforce_fp32_routers(model, strict=True)
    assert report.guarded_count == 4
    assert report.all_fp32 is True
    assert verify_fp32_routers(model) is True

    # Even if someone casts model back to bfloat16 later, guarded forward re-asserts FP32!
    model.to(dtype=torch.bfloat16)
    x = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        logits, _ = model.forward_with_kv(x)
    assert torch.isfinite(logits).all()
    assert verify_fp32_routers(model) is True


def test_strict_o1_memory_flat_across_4k_to_128k():
    model = _make_mini_model()
    budget = 64 * 1024  # 64 KB fixed budget (strictly <= 10% = 6,553 B Hippocampus)
    cfg = CLSV2Config(
        budget_bytes=budget,
        hippocampus_max_fraction=0.10,
        bloom_bytes=128,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=768,
    )
    engine = CLSV2Engine(cfg)

    lengths = [4096, 16384, 65536, 131072]
    exact_sizes: List[int] = []
    hippo_sizes: List[int] = []
    phys_sizes: List[int] = []

    for L in lengths:
        src = _make_clean_polyglot_repo(L, seed=100 + L)
        toks = _encode_bytes(src)
        reg = engine.prefill(model, toks, source_text=src, repo_id=f"repo-o1-{L}")
        gc.collect()

        eb = reg.exact_bytes()
        hb = reg.hippocampus_bytes()
        pb = measure_physical_tensor_bytes(reg)

        assert eb == pb, f"Reported exact_bytes ({eb}) != physical storage ({pb})"
        assert eb <= budget
        assert hb <= int(budget * 0.10)
        assert reg.neocortex.q_weights.grad_fn is None
        assert reg.hippocampus.tokens.grad_fn is None
        assert reg.hippocampus.tokens.numel() == reg.hippocampus.tokens.untyped_storage().nbytes()

        exact_sizes.append(eb)
        hippo_sizes.append(hb)
        phys_sizes.append(pb)

    # Strictly O(1) constant across 32x context length growth (4k -> 128k)!
    assert min(exact_sizes) == max(exact_sizes), f"Memory not flat: {exact_sizes}"
    assert min(hippo_sizes) == max(hippo_sizes), f"Hippocampus not flat: {hippo_sizes}"
    assert min(phys_sizes) == max(phys_sizes), f"Physical storage not flat: {phys_sizes}"


def test_zero_per_query_replay_latency_tax():
    model = _make_mini_model()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=512,
        session_cache_kv=True,
        kv_quant_bits=4,
    )
    engine = CLSV2Engine(cfg)

    src_4k = _make_clean_polyglot_repo(4096, seed=11)
    src_64k = _make_clean_polyglot_repo(65536, seed=12)

    reg_4k = engine.prefill(model, _encode_bytes(src_4k), source_text=src_4k, repo_id="r4k")
    reg_64k = engine.prefill(model, _encode_bytes(src_64k), source_text=src_64k, repo_id="r64k")

    # Track exact token lengths passed into model.forward_with_kv during materialize vs query
    seen_seq_lens: List[int] = []
    orig_fwd = model.forward_with_kv

    def _wrapped_fwd(input_ids, *args, **kwargs):
        seen_seq_lens.append(int(input_ids.shape[1]))
        return orig_fwd(input_ids, *args, **kwargs)

    model.forward_with_kv = _wrapped_fwd  # type: ignore[method-assign]
    try:
        sess_64k = engine.materialize_session(model, reg_64k)
        assert sess_64k.materialization_count == 1
        assert sess_64k.hippocampus_prefill_calls == 1
        # Materialize ran ONCE over bounded Hippocampus tokens
        assert len(seen_seq_lens) == 1
        assert seen_seq_lens[0] == sess_64k.hippocampus_token_count

        query_ids = _encode_bytes("def check_val(x):\n    return x\n")
        q_len = int(query_ids.shape[1])

        seen_seq_lens.clear()
        latencies_64k: List[float] = []
        first_logits = None
        for hit_i in range(1, 11):
            res = engine.query(model, sess_64k, query_ids)
            assert res.used_session_kv_cache is True
            assert res.session_hit_index == hit_i
            assert sess_64k.hippocampus_prefill_calls == 1
            latencies_64k.append(res.query_ms)
            if first_logits is None:
                first_logits = res.logits.clone()
            else:
                # Query #1..#10 must be strictly isolated and deterministic!
                assert torch.allclose(res.logits, first_logits, atol=1e-5)

        # Every query passed ONLY q_len tokens (ZERO Hippocampus raw-token replay!)
        assert seen_seq_lens == [q_len] * 10

        # Compare query latency at L=4k vs L=64k (must remain flat and independent of L!)
        sess_4k = engine.materialize_session(model, reg_4k)
        latencies_4k = [engine.query(model, sess_4k, query_ids).query_ms for _ in range(5)]
        med_4k = sorted(latencies_4k)[len(latencies_4k) // 2]
        med_64k = sorted(latencies_64k)[len(latencies_64k) // 2]
        assert med_64k < max(med_4k * 3.0, 25.0), f"Query latency grew with L: 4k={med_4k:.2f}ms vs 64k={med_64k:.2f}ms"
    finally:
        model.forward_with_kv = orig_fwd  # type: ignore[method-assign]


def test_buried_uuid_and_signature_recall_ge_95_percent():
    model = _make_mini_model()
    cfg = CLSV2Config(
        budget_bytes=128 * 1024,
        ttt_steps=0,  # Focus on Stage-1 + Stage-3 Hippocampus recall across 4k..128k
        chunk_size=1024,
        max_hippocampus_tokens=768,
        window_span_bytes=24,
    )
    engine = CLSV2Engine(cfg)

    hits = 0
    total = 0

    for L in (4096, 16384, 65536, 131072):
        base = _make_clean_polyglot_repo(L, seed=200 + L)
        needles = [
            (0.10, "CANARY_TOKEN_EARLY", "9f4a7c2e1b8d6035a2c4e8f1b7d93052"),
            (0.50, "CANARY_TOKEN_MID", "4d8e2a1f9c7b3056e1a3d5f7b9c20481"),
            (0.90, "CANARY_TOKEN_LATE", "7b3c9e1d5a8f2046c4e2a8d1f3b75092"),
        ]
        sigs = [
            (0.15, "verify_post_quantum_auth", "def verify_post_quantum_auth(token: str, role: str) -> bool:\n    return role == 'admin'\n"),
            (0.55, "check_tls_fips_policy", "def check_tls_fips_policy(alg: str) -> bool:\n    return alg == 'ML-KEM-768'\n"),
        ]

        # Splice needles & signatures cleanly at exact fractional depths
        parts = list(base)
        inserts: List[Tuple[int, str]] = []
        for depth, name, val in needles:
            pos = base.find("\n", int(len(base) * depth))
            if pos < 0:
                pos = int(len(base) * depth)
            inserts.append((pos + 1, f"{name} = \"{val}\"\n"))
        for depth, _, code_sig in sigs:
            pos = base.find("\n", int(len(base) * depth))
            if pos < 0:
                pos = int(len(base) * depth)
            inserts.append((pos + 1, code_sig))

        inserts.sort(key=lambda x: x[0], reverse=True)
        spliced = base
        for pos, snippet in inserts:
            spliced = spliced[:pos] + snippet + spliced[pos:]

        toks = _encode_bytes(spliced)
        reg = engine.prefill(model, toks, source_text=spliced, repo_id=f"needle-{L}")

        for _, name, val in needles:
            total += 1
            # Require FULL 32-char hex UUID value intact (no span truncation!)
            if reg.contains_text_span(val) and reg.contains_text_span(name):
                hits += 1
        for _, sig_name, _ in sigs:
            total += 1
            if reg.contains_text_span(sig_name):
                hits += 1

    recall = hits / max(total, 1)
    assert recall >= 0.95, f"Buried UUID + signature recall {recall:.3f} ({hits}/{total}) < 0.95"


def test_whole_symbol_bloom_decoy_fpr_under_1pct_and_saturation_fuse():
    model = _make_mini_model()
    cfg = CLSV2Config(
        budget_bytes=128 * 1024,
        bloom_bytes=128,
        bloom_saturation_threshold=0.50,
        ttt_steps=0,
        chunk_size=1024,
        max_hippocampus_tokens=768,
    )
    engine = CLSV2Engine(cfg)

    # 1. Clean 128k real code repo: probe 200 unseen nonexistent decoy symbols -> MUST be < 1% FPR!
    clean_128k = _make_clean_polyglot_repo(131072, seed=303)
    reg = engine.prefill(model, _encode_bytes(clean_128k), source_text=clean_128k, repo_id="clean-128k")
    spill = reg.spill_summary()
    assert spill.bloom_saturated is False
    assert spill.bloom_fill_ratio < 0.50

    decoys = [f"NONEXISTENT_DECOY_SYMBOL_{i:04d}" for i in range(200)]
    fp = sum(1 for d in decoys if reg.hippocampus.spill_boundary.contains_symbol(d))
    fpr = fp / len(decoys)
    assert fpr < 0.01, f"Clean 128k decoy FPR = {fpr:.4f} ({fp}/200) >= 0.01!"

    # 2. Direct WholeSymbolSpillBoundary unit check: 100% hit on evicted symbols + saturation fuse!
    sb = WholeSymbolSpillBoundary(bloom_bytes=128, saturation_threshold=0.50, num_hashes=4)
    evicted_syms = [f"EVICTED_SECRET_{i:03d}" for i in range(40)]
    for sym in evicted_syms:
        sb.add_evicted_symbol(sym, excess_bits=40.0)

    # 100% recall on genuinely evicted symbols
    assert all(sb.contains_symbol(sym) for sym in evicted_syms)
    dec = sb.evaluate(query_symbols=["EVICTED_SECRET_017"])
    assert dec.status == "CAPACITY_EXCEEDED"
    assert dec.should_escalate_to_ol is True
    assert dec.evicted_symbol_hit is True
    assert dec.bloom_saturated is False

    # Targeted query for a NON-evicted symbol while Bloom is unsaturated -> WITHIN_CAPACITY
    # (prevents global dropped filler bits from falsely flagging retained-symbol queries; Issue #3)
    unseen_dec = sb.evaluate(query_symbols=["RETAINED_NON_EVICTED_SYMBOL_999"])
    if not unseen_dec.evicted_symbol_hit:
        assert unseen_dec.status == "WITHIN_CAPACITY"
        assert unseen_dec.should_escalate_to_ol is False

    # Untargeted query (no query_symbols) still fails closed on excess_dropped_bits >= threshold
    global_dec = sb.evaluate()
    assert global_dec.status == "CAPACITY_EXCEEDED"
    assert global_dec.should_escalate_to_ol is True

    # Decoy FPR at 40 evicted symbols must stay < 1%
    fp_40 = sum(1 for d in decoys if sb.contains_symbol(d))
    assert fp_40 / len(decoys) < 0.01

    # Intentionally overload past 50% popcount -> BLOOM_SATURATED -> GLOBAL_SPILL!
    for i in range(40, 320):
        sb.add_evicted_symbol(f"OVERLOAD_SYMBOL_{i:04d}", excess_bits=25.0)
    sat_dec = sb.evaluate(query_symbols=["ANY_UNSEEN_QUERY"])
    assert sat_dec.bloom_saturated is True
    assert sat_dec.bloom_fill_ratio > 0.50
    assert sat_dec.status == "CAPACITY_EXCEEDED"
    assert sat_dec.should_escalate_to_ol is True


def test_subtle_1char_logic_flips_at_100k_tokens():
    model = _make_mini_model()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=1024,
        max_hippocampus_tokens=768,
    )
    engine = CLSV2Engine(cfg)

    base = _make_clean_polyglot_repo(102400, seed=404)
    mid = base.find("\n", 51200) + 1

    snippet_a = (
        "def authorize_request(score: int, is_revoked: bool) -> bool:\n"
        "    if is_revoked != False:\n"
        "        return False\n"
        "    if score >= 80:\n"
        "        return True\n"
        "    return False\n"
    )
    snippet_b = (
        "def authorize_request(score: int, is_revoked: bool) -> bool:\n"
        "    if is_revoked == False:\n"
        "        return True\n"
        "    if score > 80:\n"
        "        return False\n"
        "    return True\n"
    )

    src_a = base[:mid] + snippet_a + base[mid:]
    src_b = base[:mid] + snippet_b + base[mid:]

    # 1. SiteTableExtractor pins exact predicates & return literals
    extractor = SiteTableExtractor()
    sites_a = extractor.extract(snippet_a)
    kinds_a = {s.kind for s in sites_a}
    assert "auth_guard" in kinds_a
    assert "return_literal" in kinds_a

    # 2. Both Hippocampus pinning AND Neocortex TTT Delta W distinguish A vs B at 100k depth!
    reg_a = engine.prefill(model, _encode_bytes(src_a), source_text=src_a, repo_id="flip-a")
    reg_b = engine.prefill(model, _encode_bytes(src_b), source_text=src_b, repo_id="flip-b")

    assert reg_a.contains_text_span("authorize_request")
    assert reg_b.contains_text_span("authorize_request")
    assert reg_a.contains_text_span("score >= 80") or reg_a.contains_text_span("is_revoked != False")
    assert reg_b.contains_text_span("score > 80") or reg_b.contains_text_span("is_revoked == False")

    # Verify Neocortex fast-weights also moved differently between A and B!
    assert not torch.equal(reg_a.neocortex.q_weights, reg_b.neocortex.q_weights)


def test_25_secret_overload_triggers_spill_escalation():
    model = _make_mini_model()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=0,
        chunk_size=1024,
        max_hippocampus_tokens=512,
    )
    engine = CLSV2Engine(cfg)

    rng = random.Random(505)
    base = _make_clean_polyglot_repo(16384, seed=505)
    secret_lines: List[str] = []
    secret_names: List[str] = []
    for i in range(25):
        name = f"VAULT_SECRET_KEY_{i:02d}"
        val = "".join(rng.choice("0123456789abcdef") for _ in range(32))
        secret_names.append(name)
        secret_lines.append(f'{name} = "{val}"\n')

    src = "".join(secret_lines) + "\n" + base
    reg = engine.prefill(model, _encode_bytes(src), source_text=src, repo_id="flood-25")

    spill = reg.spill_summary()
    assert spill.status == "CAPACITY_EXCEEDED"
    assert spill.should_escalate_to_ol is True
    assert spill.evicted_symbol_count > 0
    assert spill.excess_dropped_bits >= cfg.excess_bits_spill_threshold

    # Every secret NOT retained in Hippocampus MUST be caught by the WholeSymbolSpillBoundary!
    for name in secret_names:
        if not reg.contains_text_span(name):
            dec = reg.spill_summary(query_symbols=[name])
            assert dec.evicted_symbol_hit is True
            assert dec.should_escalate_to_ol is True


def test_regime3_noise_shedding_and_minified_lockfile_immunity():
    model = _make_mini_model()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        tau_noise_bpb=5.5,
        ttt_steps=1,
        chunk_size=512,
    )
    engine = CLSV2Engine(cfg)

    # 1. Pure uniform random bytes -> 100% shed, NOISE_SHED, exact zero Neocortex Delta W!
    gen = torch.Generator().manual_seed(606)
    rand_toks = torch.randint(0, 256, (1, 8192), generator=gen, dtype=torch.long)
    reg_rand = engine.prefill(model, rand_toks, repo_id="pure-random")
    assert reg_rand.meta["noise_shed_ratio"] >= 0.98
    assert reg_rand.meta["ttt_steps_run"] == 0.0
    assert reg_rand.neocortex.is_zero is True
    assert reg_rand.spill_summary().status == "NOISE_SHED"

    # 2. Clean real code -> 0% false shedding!
    clean_src = _make_clean_polyglot_repo(8192, seed=607)
    reg_clean = engine.prefill(model, _encode_bytes(clean_src), source_text=clean_src, repo_id="clean-code")
    assert reg_clean.meta["noise_shed_ratio"] == 0.0

    # 3. 50% Minified JS + Lockfile SHA-256 hash flood spliced around critical auth predicate!
    rng = random.Random(608)
    minified_js = (
        "var _0x1a=function(a,b,c){return a^b+c};"
        + "".join(
            f"function f{i}(x,y){{return(x*{i}+y)^{rng.randint(10,99)};}}"
            for i in range(180)
        )
        + "\n"
    )
    lock_hashes = "".join(
        f'checksum = "sha256:{"".join(rng.choice("0123456789abcdef") for _ in range(64))}"\n'
        for _ in range(80)
    )
    auth_code = (
        "def verify_admin_guard(user_role: str, depth: int) -> bool:\n"
        "    if user_role != 'superadmin':\n"
        "        return False\n"
        "    return depth >= 3\n"
    )
    mixed = (
        _make_clean_polyglot_repo(4096, seed=609)
        + "\n"
        + minified_js
        + lock_hashes
        + "\n"
        + auth_code
        + "\n"
        + _make_clean_polyglot_repo(4096, seed=610)
    )
    reg_mixed = engine.prefill(model, _encode_bytes(mixed), source_text=mixed, repo_id="mixed-flood")
    assert reg_mixed.meta["noise_shed_ratio"] >= 0.35
    assert reg_mixed.meta["ttt_chunks_skipped_noise"] >= 1.0
    # Nearby critical auth guard MUST survive noise flood!
    assert reg_mixed.contains_text_span("verify_admin_guard")


def test_serialization_and_cryptographic_repo_isolation():
    model = _make_mini_model()
    key = b"unit-test-hmac-key-2026"
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        isolation_hmac_key=key,
    )
    engine = CLSV2Engine(cfg)

    src = _make_clean_polyglot_repo(4096, seed=707)
    reg = engine.prefill(model, _encode_bytes(src), source_text=src, repo_id="tenant-alpha/repo-1")
    assert reg.verify_isolation("tenant-alpha/repo-1", hmac_key=key) is True
    assert reg.verify_isolation("tenant-beta/repo-2", hmac_key=key) is False

    blob = reg.serialize(hmac_key=key)
    restored = CLSV2Register.deserialize(blob, expected_repo_id="tenant-alpha/repo-1", hmac_key=key)
    assert restored.exact_bytes() == reg.exact_bytes()
    assert restored.hippocampus_bytes() == reg.hippocampus_bytes()
    assert restored.spill_summary() == reg.spill_summary()

    # Cross-repo isolation mismatch must fail closed!
    with pytest.raises(ValueError, match="cross-repo"):
        CLSV2Register.deserialize(blob, expected_repo_id="tenant-beta/repo-2", hmac_key=key)

    # Tampered byte must fail HMAC verification!
    tampered = bytearray(blob)
    tampered[-1] ^= 0xFF
    with pytest.raises(ValueError, match="HMAC"):
        CLSV2Register.deserialize(bytes(tampered), expected_repo_id="tenant-alpha/repo-1", hmac_key=key)

    # Query logits from original vs deserialized register must be bit-identical
    q = _encode_bytes("def test_query(): return True\n")
    s1 = engine.materialize_session(model, reg)
    s2 = engine.materialize_session(model, restored)
    r1 = engine.query(model, s1, q)
    r2 = engine.query(model, s2, q)
    assert torch.allclose(r1.logits, r2.logits, atol=1e-6)


def test_linear_ol_prefill_compute_scaling():
    model = _make_mini_model()
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        max_hippocampus_tokens=512,
    )
    engine = CLSV2Engine(cfg)

    lengths = [4096, 16384, 65536]
    flops_list: List[float] = []
    times_list: List[float] = []

    for L in lengths:
        src = _make_clean_polyglot_repo(L, seed=800 + L)
        toks = _encode_bytes(src)
        t0 = time.perf_counter()
        reg = engine.prefill(model, toks, source_text=src, repo_id=f"scale-{L}")
        dt = time.perf_counter() - t0
        flops_list.append(reg.meta["prefill_flops"])
        times_list.append(dt)

    # Power-law slope alpha = log(y_hi / y_lo) / log(L_hi / L_lo)
    alpha_flops = math.log(flops_list[-1] / flops_list[0]) / math.log(lengths[-1] / lengths[0])
    alpha_time = math.log(times_list[-1] / times_list[0]) / math.log(lengths[-1] / lengths[0])

    assert alpha_flops <= 1.05, f"Prefill FLOPs not linear O(L): alpha={alpha_flops:.3f}"
    assert alpha_time <= 1.25, f"Prefill wall time superlinear: alpha={alpha_time:.3f} ({times_list})"


def test_polyglot_sitetable_rust_ts_go_lockfile_and_external_injection():
    extractor = SiteTableExtractor()
    polyglot = (
        "#![forbid(unsafe_code)]\n"
        "pub fn verify_ml_kem_handshake(level: u32) -> bool {\n"
        "    if level >= 768 {\n"
        "        return true;\n"
        "    }\n"
        "    return false;\n"
        "}\n"
        "export function checkRole(role: string): boolean {\n"
        "    if (role !== 'admin') {\n"
        "        return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "func ValidateNonce(n int) bool {\n"
        "    if n > 0 {\n"
        "        return true\n"
        "    }\n"
        "    return false\n"
        "}\n"
        'name = "pqcrypto"\n'
        "cryptography==43.0.1 --hash=sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789\n"
    )
    sites = extractor.extract(polyglot)
    symbols = {s.symbol for s in sites}
    kinds = {s.kind for s in sites}
    assert "verify_ml_kem_handshake" in symbols
    assert "checkRole" in symbols
    assert "ValidateNonce" in symbols
    assert "pkg:pqcrypto" in symbols
    assert "pkg:cryptography==43.0.1" in symbols
    assert {"auth_guard", "branch_predicate", "return_literal", "signature", "lockfile_entry"} <= kinds

    # External site_table injection (dict records)
    model = _make_mini_model()
    engine = CLSV2Engine(CLSV2Config(budget_bytes=64 * 1024, ttt_steps=0))
    ext_site = [
        {
            "symbol": "external_policy_pin",
            "kind": "auth_guard",
            "char_start": 0,
            "char_end": 48,
            "line_no": 1,
            "priority": 99.0,
            "is_critical": True,
            "snippet": "#![forbid(unsafe_code)]",
        }
    ]
    reg = engine.prefill(
        model,
        _encode_bytes(polyglot),
        source_text=polyglot,
        site_table=ext_site,
        repo_id="polyglot-ext",
    )
    assert reg.contains_text_span("forbid(unsafe_code)")
    assert reg.spill_summary().status == "WITHIN_CAPACITY"


def test_default_32mb_config_and_int8_session_kv():
    cfg = CLSV2Config()
    assert cfg.budget_bytes == 32 * 1024 * 1024
    assert cfg.hippocampus_max_fraction == 0.10
    assert cfg.tau_noise_bpb == 5.5
    assert cfg.bloom_bytes == 128
    assert cfg.bloom_saturation_threshold == 0.50
    assert cfg.lora_targets == DEFAULT_LORA_TARGETS
    assert cfg.fp32_router_guard is True
    assert cfg.ttt_steps == 1
    assert cfg.window_span_bytes == 24
    assert cfg.session_cache_kv is True
    assert cfg.kv_quant_bits == 4

    model = _make_mini_model()
    cfg8 = CLSV2Config(budget_bytes=32 * 1024 * 1024, kv_quant_bits=8, ttt_steps=1, chunk_size=512)
    engine = CLSV2Engine(cfg8)
    src = _make_clean_polyglot_repo(4096, seed=909)
    reg = engine.prefill(model, _encode_bytes(src), source_text=src, repo_id="default-32mb")
    assert reg.exact_bytes() <= cfg8.budget_bytes
    assert reg.hippocampus_bytes() <= cfg8.hippocampus_budget_bytes

    sess = engine.materialize_session(model, reg)
    assert sess.hippocampus_kv.bits == 8
    res = engine.query(model, sess, _encode_bytes("def run(): return 1\n"))
    assert res.used_session_kv_cache is True
    assert torch.isfinite(res.logits).all()


def test_blind_audit_regressions_short_tail_6probes_and_eviction_overload():
    model = _make_mini_model()
    cfg = CLSV2Config(budget_bytes=4 * 1024 * 1024, ttt_steps=0, chunk_size=1024)
    engine = CLSV2Engine(cfg)

    # 1. Short trailing ~80B partial block after 512*3 bytes MUST have 0.0 noise shedding!
    tail_auth = 'def is_privileged(user_role: str) -> bool:\n    return user_role == "admin"\n'
    short_tail_src = _make_clean_polyglot_repo(512 * 3, seed=911) + "\n" + tail_auth
    reg_tail = engine.prefill(
        model, _encode_bytes(short_tail_src), source_text=short_tail_src, repo_id="short-tail"
    )
    assert reg_tail.meta["noise_shed_ratio"] == 0.0
    assert reg_tail.contains_text_span("is_privileged")

    # 2. 6 buried probes (3 UUIDs + 3 signatures at {10%, 50%, 90%}) across 4k..128k -> 100% recall!
    hits = 0
    total = 0
    for L in (4096, 16384, 65536, 131072):
        base = _make_clean_polyglot_repo(L, seed=920 + L)
        probes = [
            (0.10, "UUID_P0", 'UUID_P0 = "9f4a7c2e1b8d6035a2c4e8f1b7d93052"\n', "9f4a7c2e1b8d6035a2c4e8f1b7d93052"),
            (0.50, "UUID_P1", 'UUID_P1 = "4d8e2a1f9c7b3056e1a3d5f7b9c20481"\n', "4d8e2a1f9c7b3056e1a3d5f7b9c20481"),
            (0.90, "UUID_P2", 'UUID_P2 = "7b3c9e1d5a8f2046c4e2a8d1f3b75092"\n', "7b3c9e1d5a8f2046c4e2a8d1f3b75092"),
            (0.12, "verify_pqc_kem_decapsulate_0", "def verify_pqc_kem_decapsulate_0(ct: bytes) -> bool:\n    return len(ct) >= 1088\n", "verify_pqc_kem_decapsulate_0"),
            (0.52, "verify_pqc_kem_decapsulate_1", "def verify_pqc_kem_decapsulate_1(ct: bytes) -> bool:\n    return len(ct) >= 1088\n", "verify_pqc_kem_decapsulate_1"),
            (0.88, "verify_pqc_kem_decapsulate_2", "def verify_pqc_kem_decapsulate_2(ct: bytes) -> bool:\n    return len(ct) >= 1088\n", "verify_pqc_kem_decapsulate_2"),
        ]
        inserts = []
        for depth, _, code, _ in probes:
            pos = base.find("\n", int(len(base) * depth))
            inserts.append(((pos + 1) if pos >= 0 else int(len(base) * depth), code))
        inserts.sort(key=lambda x: x[0], reverse=True)
        spliced = base
        for pos, code in inserts:
            spliced = spliced[:pos] + code + spliced[pos:]
        reg = engine.prefill(model, _encode_bytes(spliced), source_text=spliced, repo_id=f"six-{L}")
        for _, _, _, target in probes:
            total += 1
            if reg.contains_text_span(target):
                hits += 1
    assert hits == total, f"6-probe buried recall {hits}/{total} < 100%"

    # 3. 35 prefixed evicted bindings -> 100% Bloom catch rate on all evicted bindings!
    bindings_35 = "".join(
        f'EVICT_TARGET_BINDING_{i:03d} = "val_{i:03d}_{i + 0x1eef:08x}"\n' for i in range(35)
    )
    src_35 = bindings_35 + "\n" + _make_clean_polyglot_repo(8192, seed=930)
    reg_35 = engine.prefill(model, _encode_bytes(src_35), source_text=src_35, repo_id="evict-35")
    evicted_checked = 0
    evicted_caught = 0
    for i in range(35):
        sym = f"EVICT_TARGET_BINDING_{i:03d}"
        if not reg_35.contains_text_span(sym):
            evicted_checked += 1
            if reg_35.spill_summary(query_symbols=[sym]).evicted_symbol_hit:
                evicted_caught += 1
    assert evicted_checked >= 10
    assert evicted_caught == evicted_checked, f"Missed evicted bindings: {evicted_caught}/{evicted_checked}"

    # 4. 600 prefixed overload bindings -> MUST trip BLOOM_SATURATED -> GLOBAL_SPILL!
    bindings_600 = "".join(
        f'OVERLOAD_SAT_SYM_{i:04d} = "sec_{i:04d}_{i + 0x19919:08x}"\n' for i in range(600)
    )
    src_600 = bindings_600 + "\n" + _make_clean_polyglot_repo(4096, seed=931)
    reg_600 = engine.prefill(model, _encode_bytes(src_600), source_text=src_600, repo_id="overload-600")
    dec_600 = reg_600.spill_summary()
    assert dec_600.bloom_saturated is True
    assert dec_600.bloom_fill_ratio > 0.50
    assert dec_600.status == "CAPACITY_EXCEEDED"
    assert dec_600.should_escalate_to_ol is True


def test_security_issue13_csprng_hmac_default_and_reject_weak_keys():
    from hybrid_cls_v2.config import LEGACY_INSECURE_DEFAULT_HMAC_KEY

    cfg = CLSV2Config()
    assert len(cfg.isolation_hmac_key) >= 32
    assert cfg.isolation_hmac_key != LEGACY_INSECURE_DEFAULT_HMAC_KEY

    # Public hardcoded legacy key MUST fail closed unless explicitly opted in
    with pytest.raises(ValueError, match="legacy"):
        CLSV2Config(isolation_hmac_key=LEGACY_INSECURE_DEFAULT_HMAC_KEY)

    # Short keys (< 16 bytes) MUST fail closed
    with pytest.raises(ValueError, match="16 bytes"):
        CLSV2Config(isolation_hmac_key=b"too-short")

    # Explicit opt-in still works for local dev/migration tests
    cfg_dev = CLSV2Config(
        isolation_hmac_key=LEGACY_INSECURE_DEFAULT_HMAC_KEY,
        allow_insecure_dev_hmac_key=True,
    )
    assert cfg_dev.isolation_hmac_key == LEGACY_INSECURE_DEFAULT_HMAC_KEY


def test_security_issue14_authenticate_full_envelope_before_json_parse():
    import struct

    model = _make_mini_model()
    key = b"issue14-full-envelope-auth-key-32b"
    cfg = CLSV2Config(
        budget_bytes=64 * 1024,
        ttt_steps=1,
        chunk_size=512,
        isolation_hmac_key=key,
    )
    engine = CLSV2Engine(cfg)
    src = _make_clean_polyglot_repo(2048, seed=1414)
    reg = engine.prefill(model, _encode_bytes(src), source_text=src, repo_id="tenant-a/repo-1")
    blob = reg.serialize(hmac_key=key)

    hdr_fmt = "<8sI32s32sIIIII"
    hdr_size = struct.calcsize(hdr_fmt)
    magic, version, repo_hash, tag, repo_len, cfg_len, meta_len, neo_len, hip_len = struct.unpack_from(
        hdr_fmt, blob, 0
    )
    p0 = hdr_size
    repo_b = blob[p0 : p0 + repo_len]
    p1 = p0 + repo_len
    cfg_b = blob[p1 : p1 + cfg_len]
    p2 = p1 + cfg_len
    meta_b = blob[p2 : p2 + meta_len]
    p3 = p2 + meta_len
    neo_b = blob[p3 : p3 + neo_len]
    p4 = p3 + neo_len
    hip_b = blob[p4 : p4 + hip_len]

    def _repack(rb=repo_b, cb=cfg_b, mb=meta_b, nb=neo_b, hb=hip_b):
        h = struct.pack(hdr_fmt, magic, version, repo_hash, tag, len(rb), len(cb), len(mb), len(nb), len(hb))
        return h + rb + cb + mb + nb + hb

    # 1. Tampering repo_blob MUST fail HMAC
    with pytest.raises(ValueError, match="HMAC"):
        CLSV2Register.deserialize(_repack(rb=b"tenant-evil/repo-9"), hmac_key=key)

    # 2. Tampering cfg_blob (valid JSON with forged budget/settings) MUST fail HMAC
    forged_cfg = cfg_b.replace(b'"budget_bytes":65536', b'"budget_bytes":999999')
    assert forged_cfg != cfg_b
    with pytest.raises(ValueError, match="HMAC"):
        CLSV2Register.deserialize(_repack(cb=forged_cfg), expected_repo_id="tenant-a/repo-1", hmac_key=key)

    # 3. Tampering cfg_blob with MALFORMED JSON MUST fail HMAC BEFORE json.loads() runs!
    with pytest.raises(ValueError, match="HMAC"):
        CLSV2Register.deserialize(_repack(cb=b"{not-valid-json"), expected_repo_id="tenant-a/repo-1", hmac_key=key)

    # 4. Tampering meta_blob MUST fail HMAC
    forged_meta = meta_b + b" "
    with pytest.raises(ValueError, match="HMAC"):
        CLSV2Register.deserialize(_repack(mb=forged_meta), expected_repo_id="tenant-a/repo-1", hmac_key=key)

    # 5. Unmodified register deserializes cleanly
    restored = CLSV2Register.deserialize(blob, expected_repo_id="tenant-a/repo-1", hmac_key=key)
    assert restored.repo_id == "tenant-a/repo-1"



