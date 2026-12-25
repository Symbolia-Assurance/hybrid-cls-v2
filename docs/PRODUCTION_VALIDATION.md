# Hybrid CLS-v2 Validation Dossier

This document summarizes both empirical validation pillars behind Hybrid CLS-v2:
1. **Live 48 GB NVIDIA L40S 35B Silicon Validation** (`gr0010/Qwen4-35B-A3B-TableFree`), machine-readable receipt in [`benchmarks/results/l40s_qwen4_35b_results.json`](../benchmarks/results/l40s_qwen4_35b_results.json).
2. **Toy-Model Strictly Blind Pareto & Adversarial Study** (`ToyRoPETransformer 10.72M`, `0` train/val/blind overlap).

---

## 1. Live 48 GB NVIDIA L40S Benchmark (`Qwen4-35B-A3B-TableFree`)

- **Model:** `gr0010/Qwen4-35B-A3B-TableFree` at pinned revision `da45ea60c49a25fa8c31a6642eba17f201ae9544` (4-bit quantized base, `bfloat16` compute, `40` FP32 MoE routers, `130` LoRA target modules across all `7/7` hybrid targets, `enable_thinking=False`)
- **Hardware / Runtime:** Single 48 GB NVIDIA L40S GPU, `PyTorch 2.16.0+cu132`, `chunk_size=1024`, `budget_bytes=33,554,432` (`32.0 MiB` cap), exact $O(L)$ BPE piece-aligned char offsets
- **Verdict:** **`ALL_GATES_PASS` (`6/6` Hard Gates + `qwen4_arch_compliance` PASS)**

### 1.1 Context-Length Sweep (`4,096 -> 131,072` Tokens)

| Length $L$ | CLS-v2 Register | Hippocampus Share (`%` of $B$) | Model FP8 KV (`10` GQA L) | Ref 35B GQA-8 BF16 KV | Compression vs. Model FP8 KV | Compression vs. 35B BF16 KV (actual / `32 MiB` cap) | Peak L40S VRAM | Prefill (1-step TTT) | Materialize Once | Query p50 (`10` hits) | 1-Char Flip Recall | Buried UUID Recall | Spill Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **4,096** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `40.00 MiB` | `1.00 GiB` | `1.47x` | `37.65x` / `32.0x` | `35.53 GiB` | `121.10 s` *(cold JIT)* | `1,198.40 ms` | **`175.91 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **16,384** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `160.00 MiB` | `4.00 GiB` | `5.88x` | `150.62x` / `128.0x` | `35.53 GiB` | `11.35 s` (`1,444 tok/s`) | `260.96 ms` | **`177.12 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **65,536** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `640.00 MiB` | `16.00 GiB` | `23.53x` | `602.47x` / `512.0x` | `35.53 GiB` | `45.54 s` (`1,439 tok/s`) | `258.59 ms` | **`174.13 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **131,072** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `1,280.00 MiB` | `32.00 GiB` | **`47.07x`** | **`1,205x`** / **`1,024x`** | **`35.53 GiB`** (`±2.5 MiB`) | `88.00 s` (`1,489 tok/s`) | `261.15 ms` | **`176.52 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |

> **Compression Ratio Distinction:**
> - **`47.07x`** compares the actual `27.19 MiB` (`28,515,492 B`) CLS-v2 register against `Qwen4-35B-A3B`'s native 10-GQA-layer FP8 KV cache at `128k` (`1,342,177,280 B` = `1.25 GiB`).
> - **`1,205x`** compares the actual `27.19 MiB` register against a standard 35B GQA-8 BF16 KV cache at `128k` (`34,359,738,368 B` = `32.0 GiB`, or **`1,024x`** against the `32.0 MiB` budget cap and **`602x` / `512x`** against 35B GQA-8 FP8 KV at `16.0 GiB`).

### 1.2 Six Hard Production Gates + Architecture Compliance

| Gate | Requirement | Live L40S Result | Status |
|---|---|---|---:|
| **Gate 1 — Strict $O(1)$ Memory** | Flat register $\le B$ (ratio $\le 1.05$), Hippocampus $\le 10\% B$, vs. linear $O(L)$ FP8 KV | `flatness_ratio = 1.0000` (`28,515,492 B` exact across `4k..128k`), `max_hippocampus_fraction = 0.000188`, Model FP8 KV grew `32.0x`, Peak VRAM `35.53 GiB ± 2.5 MiB` (`38,151,985,152`–`38,154,664,960 B`) | **PASS** |
| **Gate 2 — Latency `< 300 ms` p50** | Once-per-session `materialize_session()`, `< 300 ms` query p50 | `overall_p50_ms = 176.233 ms` (`max_per_length_p50_ms = 177.125 ms`), `max_hippocampus_prefill_calls_per_session = 1`, `used_session_kv_cache_all_hits = true` | **PASS** |
| **Gate 3 — Deep Flip & UUID Recall** | $\ge 90\%$ deep 1-char logic-flip & buried 16-byte UUID recall across `10%/50%/90%` depths | `logic_flip_recall = 1.0000` (`24/24`), `buried_uuid_recall = 1.0000` (`12/12`), `combined_recall = 1.0000` (`36/36`) | **PASS** |
| **Gate 4 — Noise Shedding** | `100%` sustained noise shedding & `0%` false shedding on clean repos | `pure_noise_shed_ratio = 1.0000` (`NOISE_SHED`), `clean_repo_max_false_shed_ratio = 0.0000` | **PASS** |
| **Gate 5 — Bloom Decoy FPR** | `< 1%` whole-symbol Bloom decoy FPR on clean `128k` repo (`200` unseen decoys) | `decoy_fpr = 0.0000` (`0/200`), `bloom_fill_ratio = 0.0`, `evicted_symbol_count = 0` | **PASS** |
| **Gate 6 — Fail-Closed `SPILL` (`FALSE_HOLDS == 0`)** | `FALSE_HOLDS == 0` end-to-end + `CAPACITY_EXCEEDED` escalation on 40-secret overload | `false_holds = 0` (`0/24` checks), `overload_triggered_spill = true` (`CAPACITY_EXCEEDED`, `15` evicted symbols, `15` spill escalations) | **PASS** |
| **Qwen4 Architecture Compliance** | `7/7` hybrid LoRA targets, `0` non-FP32 routers, `enable_thinking=False` | `7/7` targets (`130` modules), `40/40` FP32 routers (`0` non-FP32), `enable_thinking_disabled = true` | **PASS** |

---

## 2. Strictly Blind Toy-Model Pareto Frontier (`10.72M` RoPE Transformer)

Before scaling to `35B`, seven $O(1)$ register families were evaluated on a strictly blind held-out split (`0` train/val/blind overlaps) of a `10.72M`-parameter byte-level RoPE Transformer (`4.72 MB` full BF16 KV at `L = 512`):

| Method | Family | `L=512` Code KL (`32 KB`) | `L=512` Prose KL (`32 KB`) | `L=2048` Random Bytes KL (`32 KB`) | `L=2048` 1-Char Flip DirAcc / $\Delta$ (`32 KB`) | `L=2048` Multi-Hop KL (`32 KB`) |
|---|---|---:|---:|---:|---:|---:|
| `Z_zero_context` | Lower bound (`0 B`) | `0.087` (`NCRS +0.00`) | `0.151` (`+0.00`) | `0.959` | `0%` (`+0.00`) | `0.195` |
| `A_perceiver_gist_kv` | Virtual KV | `0.056` (`+0.35`) | `0.087` (`+0.42`) | `0.901` | `0%` (`+0.00`) | `0.130` |
| `B1_online_svd_kv` | Virtual KV | `0.084` (`+0.03`) | `0.093` (`+0.38`) | `0.956` | `0%` (`+0.00`) | `0.175` |
| `B2_sink_recent_svd_kv` | Virtual KV | `0.058` (`+0.34`) | `0.081` (`+0.46`) | `0.961` | `25%` (`-0.00`) | `0.154` |
| `D1_ttt_lora` | Pure Fast Weights | `0.087` (`+0.00`) | `0.151` (`+0.00`) | **`3.680` (blowup)** | **`100%`** (`+0.12`, `+0.41` @512K) | `0.195` |
| `D2_delta_rule` | Pure Fast Weights | `0.078` (`+0.11`) | `0.137` (`+0.09`) | `0.712` | `0%` (`-0.01`) | `0.182` |
| `E_doc_to_lora` | Hypernet $\Delta W$ | `0.066` (`+0.24`) | `0.105` (`+0.31`) | **`1.934` (blowup)** | `0%` (`+0.00`) | `0.147` |
| **`F_hybrid_cls`** | **Hybrid CLS** | **`0.017` (`+0.80`)** | **`0.037` (`+0.75`)** | **`0.959` (100% shed)** | **`88%`** (`+0.10`, `True/False +0.38`) | **`0.089`** |

Key takeaways confirmed at toy scale and carried directly into production `hybrid_cls_v2`:
- At `B = 2 KB` (`1,732 B`, `~2,700x` compression vs. `4.72 MB` BF16 KV), Hybrid CLS hits `KL = 0.027` (`NCRS = +0.69`) on blind Python code — **`18.6x` cleaner** than uniform random bytes (`0.501`), **`2.3x` cleaner** than Perceiver (`0.063`), and **`3.2x` cleaner** than Sink+Recent+SVD (`0.086`).
- Pure fast weights without Regime-3 noise gating catastrophically corrupt weights on random noise (`D1: 3.680`, `E: 1.934`); adding ambient noise shedding cuts `noise_flooded_secret` KL by **`65%`** (`0.2006 -> 0.1214`).
- Pure virtual-KV (`A`, `B1`), Delta-Rule (`D2`), and Hypernetwork (`E`) methods collapse to **`0%`** directional accuracy on deep single-character logic flips (`>` vs `>=`, `return True` vs `return False`), whereas online TTT preserves branch polarity because $\nabla_W \log p(\text{True} \mid c)$ and $\nabla_W \log p(\text{False} \mid c)$ point in opposite directions even when scalar surprisal is low.

---

## 3. CPU Scaling & Adversarial Regression Verification

Verified on Linux `x86_64` (`hybrid_cls_v2/tests/test_hybrid_cls_v2.py` + `hybrid_cls_v2/rust_fast/`):
- **Linear $O(L)$ Prefill Compute (`4k -> 128k`):** `alpha_FLOPs = 1.0002`, `alpha_cpu = 1.0918`, `alpha_time = 1.1055` (`1.365M -> 1.366M FLOPs/tok`; zero hidden quadratic $O(L^2)$ prefill).
- **Adversarial Blind Probes (`FALSE_HOLDS == 0`):** `100k` 1-char logic flips, 25-secret and 40-secret overload floods (`CAPACITY_EXCEEDED` + `100%` evicted catch), 600-symbol saturation fuse (`BLOOM_SATURATED -> GLOBAL_SPILL`), 50% minified JS + SHA-256 lockfile flood (`0.0%` clean false shed while preserving adjacent guards), and HMAC-SHA256 tamper/cross-repo rejection.
- **Test Suites:** `17/17` Python `pytest` tests (including `DocumentSalienceExtractor` 32 KB legal/financial prose recall, `update_diff()` 10-commit $O(1)$ stability, and `HybridServingRouter` auto-routing) + `3/3` pure-std Rust `cargo test` tests PASS.

---

## 4. Known Limitations & Open Engineering Work

1. **Hard Shannon / Fano Capacity Cliff ($L^*_{\text{exact}}(B) = \lfloor 8B / H \rfloor$):** Any $O(1)$ register has finite information capacity; when high-entropy bindings exceed capacity, CLS-v2 intentionally fails closed (`CAPACITY_EXCEEDED`) and escalates to exact $O(L)$ retrieval/prefill rather than hallucinating.
2. **Cold Prefill Cost of 1-Step Online-TTT & Optional Fused Kernels:** Post-warmup L40S prefill runs at `~1,440–1,489 tok/s` (`11.35 s` at `16k`, `88.00 s` at `128k`; `121.10 s` at `4k` includes one-time CUDA/JIT warmup), which amortizes over repeated per-session queries (`176.2 ms` p50) and incremental `update_diff()` commits (`HybridServingRouter` routes throwaway single-turn prompts directly to standard KV). Building `docker/Dockerfile.gpu` with compiled `causal-conv1d` and `flash-attn` reduces both cold prefill and query latency further.
3. **End-to-End Generative Parity on Fine-Tuned Models:** The live L40S benchmark validates off-the-shelf `gr0010/Qwen4-35B-A3B-TableFree` zero-shot on memory flatness, latency, deep span retention, noise immunity, and fail-closed `SPILL`. Before enabling active CLS-v2 serving on domain fine-tuned checkpoints, run shadow-mode generative parity validation (`benchmarks/eval_generative_parity.py`) against full $O(L)$ serving on your target task distribution.
