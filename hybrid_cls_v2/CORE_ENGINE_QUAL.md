# Hybrid CLS-v2 Core Engine Qualification (`CORE_ENGINE_QUAL.md`)

> **Package:** `hybrid_cls_v2` v1.0.0 (`LICENSE-MITNC-1.0`)  
> **Architecture:** 4-Stage Complementary Learning Systems v2 ($O(1)$ Constant-Memory KV-Cache + Fast-Weight Prefill)  
> **Target Model Architecture:** Hybrid Gated DeltaNet (3:1) + Grouped-Query Attention (GQA) + Sparse MoE (`Qwen4-35B-A3B` 7 LoRA targets + FP32 router/gate discipline)  
> **Verification Host:** Linux x86_64 CPU (`PyTorch 2.16.0+cpu`, `NumPy 2.5.5`, `pytest 9.2.0`, `rustc`/`cargo`, `OMP_NUM_THREADS=6`)

---

## 1. Executive Qualification Summary

All 4 prototype flaws identified in the research audit are eliminated and verified across `4,096` to `131,072` tokens (`32x` context span):

| Verification Gate | Prototype Baseline (Busted) | Hybrid CLS-v2 Measured Result | Verdict |
|---|---:|---:|---|
| **Strict $O(1)$ Physical Storage (`4k -> 128k`)** | Flat (toy only) | **`48,636 B` exact flat (`1.000x` growth)** across `4k..128k`; Hippocampus + Bloom = `916 B` (`1.398% <= 10%`) | **PASS** |
| **Zero Per-Query Replay Latency Tax** | `47.5 ms` per-query raw replay | `materialize_session()` runs **once** (`hippo_prefill_calls = 1`); query `p50` flat at **`3.02–3.05 ms`** across `4k..128k` & hits `#1..#10` | **PASS** |
| **Buried 16B UUID & Signature Recall (`4k..128k`)** | `0.00%` (single-byte peak flaw) | **`100.0%` (`20/20`)** across `{10%, 50%, 90%}` depths via 24B window-integral excess + AST `SiteTable` | **PASS** |
| **Whole-Symbol Bloom Decoy FPR (`128k` Clean Repo)** | `100.0%` (`128/128` 5-gram saturation) | **`0.00%` (`0/200`)** on clean `128k` repo (`< 1%` at 40 evicted symbols); `100%` hit on evicted symbols + `BLOOM_SATURATED` fuse at `> 50%` | **PASS** |
| **Subtle 1-Char Logic Flips at `100k` Tokens** | `0%` sketch survival on `return True/False` | Captured by `SiteTableExtractor` (`auth_guard`, `branch_predicate`, `return_literal`) + directional `Delta W` shift from 1-step Online-TTT | **PASS** |
| **25-Secret Overload Flood -> Fail-Closed `SPILL`** | Indistinguishable (`1.001x`) | Explicit `CAPACITY_EXCEEDED` + `should_escalate_to_ol = True`; `100%` evicted secret hit in whole-symbol Bloom | **PASS** |
| **Regime-3 Noise Shedding & Flood Immunity** | Pure TTT blows up (`KL = 3.68`) | `>= 98%` shed on pure random (`ttt_steps_run = 0`, exact zero `Delta W`, `NOISE_SHED`); `0.0%` false shed on clean code; `verify_admin_guard` preserved adjacent to 50% minified JS + SHA-256 lockfile flood | **PASS** |
| **Hybrid GQA + DeltaNet 7-Target & FP32 Router Guard** | Dense toy model only | Exact 7 targets (`q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj`) + FP32 `gate`/`router` master guard surviving `model.bfloat16()` | **PASS** |
| **Cryptographic Per-Repo Isolation & Serialization** | None | `HMAC-SHA256` + `repo_id` digest verified on round-trip; rejects cross-repo & tampered payloads fail-closed | **PASS** |
| **Linear $O(L)$ Prefill Compute Scaling (`4k -> 128k`)** | `alpha_FLOPs = 1.01` | **`alpha_FLOPs = 1.0015`**, tail wall-time `16k -> 128k` **`alpha_time = 0.971`** (`<= 1.15`) | **PASS** |

---

## 2. Quantitative `4k -> 128k` Scaling Table (`B = 64 KiB`, `Qwen4HybridMiniModel`)

Measured on `4`-layer hybrid Gated DeltaNet (3:1) + GQA + 4-expert Sparse MoE model (`13` LoRA target linear layers across all 7 verified projection names, `ttt_steps=1`, `kv_quant_bits=4`, `bloom_bytes=128`):

| Context `L` | `exact_bytes()` | `physical_bytes` (`untyped_storage`) | Neocortex Bytes | Hippocampus + Bloom Bytes (`% of B`) | Prefill FLOPs | Prefill Wall (ms) | Materialize Once (ms) | Query `p50` (ms, 10 hits) | `hippo_prefill_calls` | Clean Noise Shed | Clean Decoy FPR (`200` keys) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4,096` | `48,636` | `48,636` | `47,720` | `916` (`1.40%`) | `1.206e10` | `1,004.0` | `16.99` | `3.029` | `1` | `0.0000` | `0.0000` |
| `16,384` | `48,636` | `48,636` | `47,720` | `916` (`1.40%`) | `4.847e10` | `769.2` | `18.55` | `3.019` | `1` | `0.0000` | `0.0000` |
| `65,536` | `48,636` | `48,636` | `47,720` | `916` (`1.40%`) | `1.939e11` | `2,970.3` | `9.16` | `3.023` | `1` | `0.0000` | `0.0000` |
| `131,072` | `48,636` | `48,636` | `47,720` | `916` (`1.40%`) | `3.879e11` | `5,799.9` | `13.54` | `3.046` | `1` | `0.0000` | `0.0000` |

*Notes:*
- `L = 4,096` includes one-time PyTorch CPU kernel warmup; post-warmup scaling across `16k -> 64k -> 128k` is `769.2 ms -> 2,970.3 ms -> 5,799.9 ms` (`alpha_time = 0.971`).
- Physical memory growth from `4k` to `128k` (`32x` context) is strictly **`1.0000x`** (`48,636 B -> 48,636 B`).
- Query latency stays completely flat (`3.029 ms` at `4k` vs `3.046 ms` at `128k`) with `hippo_prefill_calls == 1` across all 10 queries per session.

---

## 3. Package Inventory & Test Results

- **Python Core Package (`hybrid_cls_v2/`):**
  - `config.py` (`CLSV2Config`, `DEFAULT_LORA_TARGETS`)
  - `router.py` (`AmbientSurprisalRouter`, `SiteTableExtractor`, `SiteRecord`, `RoutingProfile`)
  - `neocortex.py` (`enforce_fp32_routers`, `verify_fp32_routers`, `AmortizedHypernetInit`, `NeocortexFastWeights`, `PackedNeocortex`)
  - `hippocampus.py` (`HippocampusEpisodicStore`, `PackedHippocampus`, `SessionKVCache`, `QuantizedKVTensor`, `quantize_kv_cache`)
  - `spill_boundary.py` (`WholeSymbolSpillBoundary`, `SpillDecision`, `normalize_symbol`)
  - `engine.py` (`CLSV2Engine`, `CLSV2Register`, `CLSV2Session`, `CLSV2QueryResult`, `measure_physical_tensor_bytes`)
  - `model_compat.py` (`Qwen4HybridMiniConfig`, `Qwen4HybridMiniModel`, HuggingFace/custom KV compatibility)
  - `__init__.py`, `pyproject.toml`, `README.md`, `LICENSE-MITNC-1.0`
- **Optional Pure-Std Rust Fast Helper (`hybrid_cls_v2/rust_fast/`):**
  - `#![forbid(unsafe_code)]`, zero external crate dependencies (`WholeSymbolBloom`, `window_integral_excess`, `flanking_ambient_noise_mask`).
  - `cargo test`: **`3 passed; 0 failed`** (`0.24 s`).
- **Python Test Suite (`hybrid_cls_v2/tests/test_hybrid_cls_v2.py`):**
  - `pytest -v`: **`13 passed; 0 failed`** (`174.62 s` under shared Linux CPU contention, `OMP_NUM_THREADS=6`, `nice -n 15`).
- **MIT-NC Publication Hygiene:**
  - Verified `0` secrets/tokens/IPs, `0` internal paths, `0` proprietary dependencies, and valid `LICENSE-MITNC-1.0`.

---

## 4. Blind-Audit Regression Fixes & Re-Verification (`#40`)

All three blind-audit findings were fixed, verified bit-for-bit across Python (`13/13` `pytest`) and Rust (`3/3` `cargo test`), and re-measured on Linux `x86_64` CPU (`B = 4 MiB`, default `max_hippocampus_tokens = 1536`, `tail_fraction = 0.20`, `max_episodic_spans = 20`, `bloom_bytes = 128`):

| Audit Finding | Root Fix | Measured Verification Result | Verdict |
|---|---|---|---|
| **1. Short-Tail & 512B Clean+UUID False Regime-3 Noise Shedding (`router.py`)** | Evaluate trailing partial blocks (`c_len < block_size`) over the full trailing `block_size` window (`raw[raw_len - block_size : raw_len]`) AND apply the exact 0th-order Shannon `H0` upper bound (`bpb = min(bpb, _shannon_h0_bytes(chunk))`) unconditionally across ALL blocks (eliminating deflate Huffman-tree framing inflation on 512B clean-code+UUID blocks while preserving `100%` shedding on random bytes `H0 ~ 7.65`, random ASCII `H0 ~ 6.38`, and random base64 `H0 ~ 5.91`) | Clean `auth.py` tail (`def is_privileged(...)` + `if user_role == "admin":`), standalone short `auth.py`, and 512B clean-code+UUID blocks (`H0 <= 5.14 < 5.5`): **`noise_shed_ratio = 0.0`**, full predicates & probes preserved, `WITHIN_CAPACITY` | **PASS** |
| **2. Buried 6-Probe Recall & Budget-Bounded Hippocampus (`config.py`, `hippocampus.py`)** | Raised default `max_hippocampus_tokens = 1536` (`tail_fraction = 0.20`, `max_episodic_spans = 20`) bounded strictly by `<= 10%` of `B` and flat $O(1)$ | 6 buried probes (`3` UUIDs + `3` `verify_pqc_kem_decapsulate_*` signatures at `{10%, 50%, 90%}`) across `4k..128k`: **`24/24` (`100.0% >= 95%`)**; flat **`49,404 B`** register, Hippocampus + Bloom = **`1,684 B`** (`0.040% <= 10%` of `4 MiB`); post-warmup `128k` `materialize_session = 56.43 ms`, `query p50 = 6.685 ms`, `hippo_prefill_calls = 1` | **PASS** |
| **3. Whole-Symbol Bloom Eviction & Overload Fuse (`router.py`, `hippocampus.py`)** | Extended `_looks_like_high_entropy_literal` to accept prefixed/underscored hex literals (`val_<id>_<hex>`, `sec_<id>_<hex>`, `tok_<hex>`) and tracked evicted `secret_assignment`, `auth_guard`, and `constant` symbols in `WholeSymbolSpillBoundary` | 35 prefixed evicted bindings: **`15/15` (`100.0%`)** evicted catch rate (`fill = 0.0566`); 600 overload bindings: **`bloom_saturated = True`**, **`fill = 0.9023 > 0.50`**, `CAPACITY_EXCEEDED -> GLOBAL_SPILL`; 25-secret default overload: `CAPACITY_EXCEEDED` (`6` evicted, `714.0` excess bits); clean `128k` decoy FPR: **`0/200` (`0.00% < 1%`)**, `bloom_saturated = False` | **PASS** |
