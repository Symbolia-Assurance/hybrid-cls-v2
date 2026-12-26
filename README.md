# Hybrid CLS-v2: O(1) Constant-Memory KV-Cache & Fast-Weight Prefill

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](paper.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](pyproject.toml)
[![Rust: Pure std, forbid(unsafe_code)](https://img.shields.io/badge/Rust-pure--std%20%7C%20forbid(unsafe)-DEA584.svg)](hybrid_cls_v2/rust_fast/Cargo.toml)

> **Implementation Paper:** [Compiled PDF (`paper.pdf`)](paper.pdf) · [Markdown (`paper/PAPER.md`)](paper/PAPER.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex) · [High-Res Figures (`assets/`)](assets/)

**Constant `27.19 MiB` cold persistent register (`141.7–143.9 MiB` hot materialized GPU session, strictly flat `20.766 GiB ± 0.3 MiB` post-prefill steady-state serving VRAM — `2.47 GiB` *lower* than Full KV's `23.233 GiB` at `64k`) on a live 35B model (`Qwen4-35B-A3B-TableFree`, 4-bit base) on a single 48 GB NVIDIA L40S GPU — `100.0%` end-to-end generative parity across Pure-Neural Zero-Regex (`salience_mode="intrinsic"`: `16/16` Legal Contracts + `16.48x` `update_diff`, `6/6` Original & Flipped French/SQL with `0%` zero-ctx on flipped, `4/4` 3-Hop `4k→64k`), Neurosymbolic Hybrid (`salience_mode="hybrid"`: `16/16` RULER `4k→64k` with `0/16` escalations / `WITHIN_CAPACITY`, `16/16` Legal Contracts, `75%` raw / `100%` fail-closed E2E Code Q&A with `0` silent false passes), and a live 35B 5-way Neocortex vs. Hippocampus ablation (`neocortex_only` with `0` Hippocampus tokens drops held-out continuation NLL `-0.102` to `-0.106` nats with `5/5 = 100%` active-LoRA general capability retention at `< 0.01` nats drift).**

`hybrid_cls_v2` is a domain-general, zero-proprietary-dependency PyTorch + optional pure-std Rust implementation of **Hybrid Complementary Learning Systems v2 (CLS-v2)**: a bounded **O(1)** constant-memory serving register for real-world long-context LLM workloads with sparse high-salience structure — **coding & autonomous AI agents**, **long-document & multilingual Q&A** (legal contracts, financial filings, SQL/IAM policies, clinical notes, research corpora), **multi-session / edge serving**, and **high-assurance systems**. It does **not** claim to bypass Shannon's capacity bound for arbitrary incompressible dense recall; instead, it collapses linear **O(L)** KV-cache growth within capacity `L*` into:
- a trust-region-bounded fast-weight **Neocortex** (**≥ 90%** of budget `B`),
- a **Neurosymbolic Hippocampus** (**≤ 10%** of `B`, materialized once per session) supporting both **Pure Neural (`intrinsic`, `0` regexes)** and **Neurosymbolic Hybrid (`hybrid`, optional plugins)** modes,
- a **3-Regime Ambient Noise Gate**, and
- a calibrated fail-closed **Whole-Symbol `SPILL` Boundary** past the Shannon capacity cliff `L*`.

### Memory Accounting & Neurosymbolic Hippocampus (`intrinsic` vs. `hybrid`)

**All Four Measured Memory Tiers (Explicit Accounting, `Qwen4-35B-A3B-TableFree` on L40S):**
- **Cold persistent register (`CLSV2Register`):** strictly **`27.19 MiB` (`28,515,492 B`)** flat from `4k → 128k` (`28.51 MB` INT8 Neocortex LoRA + `6.29 KB` Hippocampus token IDs + `128 B` Bloom). This is the RAM/SSD/multi-session persistent footprint.
- **Hot materialized GPU session (`CLSV2Session`):** **`141.7–143.9 MiB` (`148.6–150.9 MB`)** active on GPU (`57.0 MB` unpacked BF16 LoRA + `91.6–93.9 MB` materialized Hippocampus KV in HuggingFace `HybridCache`; `9.6x` smaller than `1.45 GB` Qwen4 hybrid KV at `64k` and `~220x` smaller than `32 GiB` standard 35B GQA-8 BF16 KV at `128k`).
- **Post-prefill steady-state serving VRAM (`serving_steady_vram_bytes`):** strictly flat **`20.766 GiB ± 0.3 MiB`** across `4k → 64k` (`22.297 GB`) — **`250 MiB` lower than Full KV at `16k` (`21.008 GiB`), `578 MiB` lower at `32k` (`21.330 GiB`), and `2.47 GiB` LOWER than Full KV at `64k` (`23.233 GiB`)**. Query peak VRAM at `16k` is **`20.887 GiB`** (`380 MiB` lower than Full KV's `21.266 GiB`).
- **Transient prefill peak VRAM (`34.46 GiB` full-speed default / `23.424 GiB` in `v0.6.1` 24 GB Consumer GPU Mode):** peak CUDA allocation *during* the 1-step TTT backward chunk (`~20.6 GiB` 4-bit base weights + transient autograd activations, freed immediately after `prefill()`). In `v0.6.1`, `lm_head_chunk_size=128` is enabled by default (bit-identical gradients, zero speed loss, cuts FP32 logits overhead), and opt-in **`ttt_micro_chunk_size=192`** collapses live **35B** prefill peak by **`-11.03 GiB` (`34.46 → 23.424 GiB`)** — fitting full **35B `64k` prefill + serving inside a single 24 GB consumer RTX 4090 / 3090** ([`benchmarks/results/l40s_low_vram_v061_results.json`](benchmarks/results/l40s_low_vram_v061_results.json): `8/8 = 100%` RULER `16k`/`64k`, `0/8` escalations, `KL = 0.0064–0.0101`, `803.4 ms` `update_diff`, `343.1 ms` query p50; trades prefill speed to `348.3 tok/s` on 256-expert MoE vs. `1,740 tok/s` full-chunk default).

**Two Explicit Hippocampus Modes:**
- **Pure Neural (`salience_mode="intrinsic"` — `0` regexes, `0` AST):** Selects Hippocampus spans purely from Stage 1's already-computed next-token probability distribution (`+0.0415%` FLOPs: multi-scale excess surprisal, bimodal/oligomodal decision-fork geometry, and violated-expectation ratio). Generalizes across arbitrary languages and domains (French, German, SQL, clinical notes, contracts, code) with zero hand-written rules.
- **Neurosymbolic Hybrid (`salience_mode="hybrid"` — default):** Combines that pure-neural core with optional, pluggable `O(L)` deterministic extractors (`SiteTableExtractor` for code, `DocumentSalienceExtractor` for structured documents, or your own parser) plus the deterministic `128 B` Whole-Symbol Bloom `SPILL` boundary. Where explicit schemas exist, symbolic anchors give hard structural guarantees (lifting dense synthetic MK-NIAH raw `O(1)` recall from `56.25%` → `100.0%` with `0/16` escalations); where schemas don't exist, the pure-neural core handles the rest.

Both modes and the 5-way Neocortex vs. Hippocampus ablation are benchmarked side-by-side below on live `48 GB L40S` silicon (pure-intrinsic runs monkey-patch `_forbid_plugins` at runtime so zero regex/AST code can execute).

![Hybrid CLS-v2 4-Stage Architecture](docs/figures/fig1_architecture_cls_v2.svg)

---

## Live 48 GB NVIDIA L40S End-to-End Generative Parity & Ablations (`v0.6.0`, `Qwen4-35B-A3B-TableFree`)

Measured live on a single 48 GB NVIDIA L40S GPU (`max_new_tokens=24`, `enable_thinking=False`, `budget_bytes=32 MiB`, strictly flat **`27.19 MiB` / `28,515,492 B`** cold register, `fla 0.5.1` active without compiled `causal_conv1d`/`flash_attn`).

### 1. Live 35B 5-Way Neocortex vs. Hippocampus Ablation + Active-LoRA General Capability Retention (`Suite F`, Issue #1)
Machine-readable receipt: [`benchmarks/results/l40s_neocortex_ablation_results.json`](benchmarks/results/l40s_neocortex_ablation_results.json) (`446.9 s` total wall time, real non-synthetic `hybrid_cls_v2/*.py` source prefix `16,384` & `32,768` tokens → strictly held-out `512`-token `engine.py` continuation, `511` tokens scored).

| Configuration (`16k` / `32k` Real Code Prefix → Held-Out 512-Tok Continuation) | Cold / Hot Session | Steady Serving VRAM (`16k` / `32k`) | Mean NLL (`16k` / `32k`) | Perplexity (`16k` / `32k`) | KL vs. Full KV (`16k` / `32k`) | NLL Recovery (`16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|
| **`zero_context`** (`0 B`) | `0` / `0` | `20.625` / `20.625 GiB` | `1.1398` / `1.1398` | `3.126` / `3.126` | `0.9288` / `0.9392` | `0.00%` / `0.00%` |
| **`neocortex_only`** (`ttt=1`, **`0` Hippocampus tokens**) | `27.19` / `54.38 MiB` | `20.678` / `20.678 GiB` | **`1.0375` / `1.0335`** | **`2.822` / `2.811`** | **`0.8134` / `0.8211`** | **`10.59%` / `11.05%`** |
| **`hippocampus_only`** (`ttt=0`, `1,264–1,373` tok) | `27.19` / `141.7–143.9 MiB` | `20.763` / `20.766 GiB` | `0.5733` / `0.5953` | `1.774` / `1.814` | `0.3629` / `0.3967` | `58.65%` / `56.57%` |
| **`hybrid_cls_v2`** (`ttt=1` + `1,264–1,373` tok) | `27.19` / `141.7–143.9 MiB` | **`20.763` / `20.766 GiB`** | **`0.5686` / `0.5758`** | **`1.766` / `1.779`** | **`0.3586` / `0.3819`** | **`59.14%` / `58.59%`** |
| **`full_kv`** (`O(L)` native Qwen4 KV) | `391.9` / `721.9 MiB` | `21.008` / `21.330 GiB` | `0.1739` / `0.1773` | `1.190` / `1.194` | `0.0000` / `0.0000` | `100.00%` / `100.00%` |

- **Candid Attribution:** On open-ended code continuation, the Hippocampus carries the larger share (`56.6%–58.7%` NLL recovery), while the conservatively clamped (`||ΔW||_F <= 0.15`) 1-step TTT Neocortex **provably compresses real 35B context with zero extracted tokens** (`neocortex_only` drops NLL `-0.1023` to `-0.1063` nats / KL `-0.1154` to `-0.1181` nats = `10.6%–11.1%` standalone recovery) AND adds **`-0.0047` nats at `16k` → `-0.0194` nats at `32k`** (`4.1x` larger incremental gain as context doubles!) on top of Hippocampus.
- **Zero Catastrophic Forgetting (Active-LoRA General Capability Retention):** With the `16k`- and `32k`-adapted Neocortex LoRA **active**, accuracy on 5 unrelated prompts (math, geography, chemistry, logic, CS) stayed **`5/5 (100.0%)` vs. `5/5 (100.0%)` base** with **`0.0086` nats (`16k`)** and **`0.0097` nats (`32k`)** mean KL drift.

### 2. Pure Neural Zero-Regex Mode (`salience_mode="intrinsic"`, `_forbid_plugins` Runtime-Enforced, `0` Regex/AST)
Machine-readable receipt: [`benchmarks/results/l40s_pure_intrinsic_results.json`](benchmarks/results/l40s_pure_intrinsic_results.json) (`449.4 s` wall time, `document_salience_site_count = 0`).

| Suite & Domain (Pure Neural, `0` Regex) | Context `L` | Cold Register | Full KV Size | CLS-v2 Exact Match | Full KV Match | Zero-Ctx Match | CLS vs. Full Agree | Next-Token KL | Key Systems Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Suite C: Legal Contracts + `update_diff`** | `16k` & `32k` | **`27.19 MiB`** *(flat)* | `410.9 / 757.0 MB` | **`16/16 (100.0%)`** | `16/16 (100.0%)` | `0–25%` *(0% post-diff)* | **`100.0%`** | **`0.0067–0.0179`** | **`0` regexes, `0` escalations**; `update_diff` **`882.6 ms` (`16.48x`)** at `32k` |
| **Suite E: French + SQL (Orig. & Flipped)** | `16,384` | **`27.19 MiB`** *(flat)* | `410.9 MB` | **`6/6 (100.0%)`** *(3/3 orig + **3/3 flipped**)* | `6/6 (100.0%)` | `66.7%` orig / **`0.0%` flipped** | **`100.0%`** | **`0.00492`** | **`2/2` polarity flips** (`No→Yes`, `DENY→ALLOW`) + `FR-9184-42K`; `0` escalations |
| **Suite A: RULER 3-Hop + MK-NIAH** | `4k → 64k` | **`27.19 MiB`** *(flat)* | `151.4 → 1,449.0 MB` | **`4/4 (100%)` 3-Hop** · `9/16 (56.3%)` raw `O(1)` / **`16/16` E2E** | `16/16 (100.0%)` | `0/16 (0.0%)` | `56.3%` raw / **`100%` E2E** | `0.006–0.017` *(retained)* | **`7/7` evictions caught fail-closed** (`CAPACITY_EXCEEDED`, `0` hallucinations) |

### 3. Neurosymbolic Hybrid Mode (`salience_mode="hybrid"`, Intrinsic Core + Optional Deterministic Plugins)
Machine-readable receipts: [`benchmarks/results/l40s_neocortex_ablation_results.json`](benchmarks/results/l40s_neocortex_ablation_results.json) (fresh `v0.5.1+` Suite A `0/16` escalations + steady serving VRAM) & [`benchmarks/results/l40s_generative_parity_results.json`](benchmarks/results/l40s_generative_parity_results.json) (Suites B, C, D).

| Suite & Domain (Neurosymbolic Hybrid) | Context `L` | Cold Register | Steady VRAM vs. Full KV | Full KV Size | CLS-v2 Exact Match | Full KV Match | Zero-Ctx Match | Next-Token KL | Key Systems Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Suite A: RULER MK-NIAH + 3-Hop (`v0.6.0`)** | `4k → 64k` | **`27.19 MiB`** *(flat)* | **`20.766 GiB`** vs `21.25→23.23 GiB` | `151.4 → 1,449.0 MB` | **`16/16 (100.0%)`** | `16/16 (100.0%)` | `0/16 (0.0%)` | **`0.0107–0.0173`** | **`0/16` escalations (`WITHIN_CAPACITY`)**, `0` Full-KV fallbacks, **`-2.47 GiB` steady VRAM at `64k`** |
| **Suite B: Code Q&A + Logic Flips** | `16,384` | `27.19 MiB` | — | `410.9 MB` | `75%` raw / **`100%` E2E** | `8/8 (100.0%)` | `37.5%` | `0.6327` | `47` evicted overload symbols → intentional fail-closed `O(L)` fallback (`0` silent false passes) |
| **Suite C: Legal Contracts + `update_diff`** | `16k` & `32k` | **`27.19 MiB`** *(flat)* | — | `410.9 / 757.0 MB` | **`16/16 (100.0%)`** | `16/16 (100.0%)` | `0–25%` | **`0.0078–0.0164`** | **`0` escalations**; `update_diff` **`892 ms` (`16.16x`)** at `32k` |
| **Suite D: Latency & Throughput** | `16,384` | `27.19 MiB` | — | `410.9 MB` | **`341.3 ms` p50** | `324.5 ms` p50 | — | — | `0.951x` Full KV (within 5%); `materialize 281 ms`, `prefill 1,740 tok/s`, `update_diff 870 ms (10.8x)` |

![Live 48 GB L40S 35B Generative Parity and Online-TTT Trust-Region Law](docs/figures/fig5_l40s_35b_generative_parity.svg)

### Two Key Systems Breakthroughs (`v0.4.0`–`v0.6.0`)

1. **The Online-TTT Trust-Region & Synaptic Habituation Law (`neocortex.py`):** On live 35B `32k`/`64k` RULER and `16k`/`32k` repetitive contracts, naive unscaled AdamW at fixed `lr=3e-3` caused `||ΔW||_F` to grow with `L` (`KL = 2.94–11.56`, `0%` accuracy boilerplate parroting, `2,132 ms` runaway decode despite `100%` Hippocampus span retention). Combining (i) length-invariant effective LR (`eff_lr = lr0 * min(1, 4 / n_active_chunks)`), (ii) biological synaptic habituation (ephemeral 8-token shingle novelty skip + low-loss skip + AdamW step-LR modulation), and (iii) an exact `O(r²(d_in + d_out))` per-module Frobenius trust-region clamp (`||scale * (B @ A)||_F <= 0.15` via Gram trace) collapsed next-token KL by **`171x–710x`** (`0% → 100.0%` at `32k`/`64k`), cut query p50 **`6.25x`** (`2,132 → 341.3 ms`), and lifted prefill throughput **`+22%`** (`1,429 → 1,740 tok/s`).
2. **Neurosymbolic Hippocampus & Zero-Regex Intrinsic Core (`semantic_salience.py`):** Operating purely on Stage 1's already-computed next-token probabilities (`torch.topk(probs, k=4)`, **`+0.0415%` FLOPs**, **0 regexes, 0 AST**), our 3-channel model-intrinsic detector (multi-scale cold-start-safe excess surprisal + bimodal/oligomodal decision-fork geometry + violated-expectation ratio) scores **`24/24 (100.0%)`** across 6 domains on `Qwen/Qwen2.5-0.5B` and, live on 35B with `_forbid_plugins` enforced, achieves **`16/16 (100.0%)`** on `16k`/`32k` Legal Contracts + `16.48x` `update_diff()`, **`6/6 (100.0%)`** on Original + Flipped French/SQL (**`0%` zero-context** on flipped `FR-9184-42K`/`Yes`/`ALLOW`, **`2/2`** polarity flips, `KL = 0.00492`), and **`4/4 (100.0%)`** on RULER 3-Hop (`4k→64k`), while Stage 4 catches `7/7` pure-intrinsic MK-NIAH evictions fail-closed (`0` hallucinations) and optional symbolic plugins (`hybrid` mode) lift raw `O(1)` MK-NIAH recall from `56.3% → 100.0%` (`16/16`).

---

## Live 48 GB NVIDIA L40S `4k → 128k` Structural Scaling (`6/6 ALL_GATES_PASS`)

Measured live on a single 48 GB NVIDIA L40S GPU (`PyTorch 2.16.0+cu132`, `chunk_size=1024`, `budget_bytes=32 MiB`) running off-the-shelf [`gr0010/Qwen4-35B-A3B-TableFree`](https://huggingface.co/gr0010/Qwen4-35B-A3B-TableFree) (`da45ea60c49a25fa8c31a6642eba17f201ae9544`, 4-bit quantized base, `40/40` FP32 MoE routers, `7/7` hybrid LoRA targets across `130` modules, `enable_thinking=False`). Full machine-readable receipt: [`benchmarks/results/l40s_qwen4_35b_results.json`](benchmarks/results/l40s_qwen4_35b_results.json).

| Context `L` | CLS-v2 Register (Flat `O(1)`) | Hippocampus (`%` of `B`) | Model FP8 KV (`10` GQA L) | Ref 35B GQA-8 BF16 KV | Compression vs. Model FP8 KV | Compression vs. 35B BF16 KV *(actual / `32 MiB` cap)* | Peak L40S VRAM | Prefill (1-step TTT) | Materialize Once | Query p50 (`10` hits) | 1-Char Flip Recall | Buried UUID Recall | Spill Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **4,096** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `40.00 MiB` | `1.00 GiB` | `1.47x` | `37.65x` / `32.0x` | `35.53 GiB` | `121.1 s` *(cold JIT)* | `1,198.4 ms` | **`175.91 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **16,384** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `160.00 MiB` | `4.00 GiB` | `5.88x` | `150.62x` / `128.0x` | `35.53 GiB` | `11.35 s` (`1,444 tok/s`) | `260.96 ms` | **`177.12 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **65,536** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `640.00 MiB` | `16.00 GiB` | `23.53x` | `602.47x` / `512.0x` | `35.53 GiB` | `45.54 s` (`1,439 tok/s`) | `258.59 ms` | **`174.13 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **131,072** | **`27.19 MiB`** (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `1,280.00 MiB` (`1.25 GiB`) | `32.00 GiB` | **`47.07x`** | **`1,205x`** / **`1,024x`** | **`35.53 GiB ± 2.5 MiB`** | `88.00 s` (`1,489 tok/s`) | `261.15 ms` | **`176.52 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |

> **Benchmark Scope Note:** The `4k → 128k` sweep above validates structural and systems fidelity (`O(1)` register & VRAM flatline, warm single-step query latency, `100%` deep flip/UUID span retention, `100%` noise shedding, `0.00%` Bloom decoy FPR, and fail-closed `SPILL`), while the 5-suite `v0.4.0` table at the top validates live end-to-end multi-token generative parity (`benchmarks/bench_generative_suite.py`). Compiled `causal_conv1d` / `flash_attn` acceleration (`docker/Dockerfile.gpu`) is packaged directly in this release.

**Headline 6/6 Gate Summary (`l40s_qwen4_35b_results.json`):**
- **Strict `O(1)` Memory:** `28,515,492 B` (`27.19 MiB`) exact flatness ratio `1.0000` across `4k → 128k` (`32x` span), peak CUDA allocation flat at `35.53 GiB ± 2.5 MiB` (`38,151,985,152` to `38,154,664,960 B`).
  - **`47.07x`** reduction vs. `Qwen4-35B-A3B`'s native 10-GQA-layer FP8 KV cache (`1.25 GiB` at `128k`).
  - **`1,205x`** reduction vs. a reference 35B GQA-8 BF16 KV cache (`32.0 GiB` at `128k`; `1,024x` against the `32.0 MiB` budget cap, and `512x` against `16.0 GiB` 35B GQA-8 FP8 KV).
- **Sub-200 ms Flat Query Latency:** `176.23 ms` overall p50 (`174.13–177.12 ms` across `4k..128k`) with `hippocampus_prefill_calls == 1` per session (zero per-query raw-token replay).
- **100% Deep Recall (`10% / 50% / 90%` depths):** `100.0%` (`24/24`) on single-character logic flips (`>=` vs `>`, `return False` vs `return True`, `==` vs `!=`) and `100.0%` (`12/12`) on buried 16-byte UUIDs.
- **Exact Fast & Slow Tokenizer Span Alignment (`piece_align`):** In live 35B runs, `Qwen4`'s HuggingFace tokenizer dropped `return_offsets_mapping=True`; our universal `O(L)` memoized `piece_align` fallback guarantees exact character-to-token span alignment across both fast and slow tokenizers with zero BPE drift (`0% → 100%` buried-UUID recall).
- **100% Noise Immunity:** `1.0000` shedding on sustained high-entropy random noise (`NOISE_SHED`), `0.0000` false shedding on clean repositories.
- **0.00% Whole-Symbol Bloom Decoy FPR:** `0/200` unseen decoy false positives on a clean `128k` context (`bloom_fill_ratio = 0.0`).
- **Fail-Closed `SPILL` Overflow Boundary (`0` Silent False Positives):** `0` false holds across `24` strict probes, with `15/15` overload symbol evictions escalating fail-closed (`CAPACITY_EXCEEDED`) to exact `O(L)` retrieval/prefill.

![O(1) Register and Flat VRAM Scaling](docs/figures/fig2_vram_and_register_o1_scaling.svg)

![Live 48 GB L40S 6/6 Production Scorecard](docs/figures/fig4_l40s_35b_scorecard.svg)

---

## Why Hybrid CLS? (Strictly Blind Toy-Model Pareto Proof)

Prior to scaling to `35B`, we benchmarked seven `O(1)` register families on a strictly blind held-out split (`0` train/val/blind overlaps) of a `10.72M`-parameter RoPE Transformer (`4.72 MB` full BF16 KV at `L=512`):

- **Pareto Dominance on Real Data:** At `B = 2 KB` (`1,732 B`, `~2,700x` compression vs. `4.72 MB` BF16 KV), Hybrid CLS achieves **`KL = 0.027` nats (`NCRS = +0.69`)** on blind Python code — **`18.6x` cleaner** than uniform random bytes (`0.501`), **`2.3x` cleaner** than Perceiver Gist KV (`0.063`), and **`3.2x` cleaner** than Sink+Recent+SVD (`0.086`). At `B = 32 KB`, Hybrid CLS reaches `KL = 0.017` (`NCRS = +0.80`) on code and `0.037` (`+0.75`) on English prose.
- **Online-TTT Rescues Deep 1-Char Logic Flips:** On deep single-character logic flips (`>` vs `>=`, `return True` vs `return False`) at `L = 2048`, every pure virtual-KV (`A`, `B1`), Delta-Rule (`D2`), and Hypernetwork (`E`) compressor collapsed to **`0%` directional accuracy (`Δflip = 0.00`)**. Online TTT fast weights rescued deep flips (`D1`: `100%` dir-acc; Hybrid CLS via TTT Neocortex: `88%` dir-acc, `True/False Δflip = +0.38`) because `∇_W log p(True | c)` and `∇_W log p(False | c)` point in opposite directions even when scalar token surprisal is low.
- **Regime-3 Noise Gate Prevents Fast-Weight Blowup:** Ungated fast weights catastrophically corrupt weights on random noise at `L = 2048` (`D1_ttt_lora KL = 3.680`, `E_doc_to_lora KL = 1.934`). Adding Hybrid CLS's ambient surprisal gate (`tau_noise_bpb = 5.5`) achieves `100%` noise shedding (`KL = 0.959`, matching zero-context) and cuts `noise_flooded_secret` KL by **`65%`** (`0.2006 → 0.1214`).
- **Four Prototype Flaws Fixed in CLS-v2:** CLS-v2 structurally resolves all four failure modes exposed by our adversarial audit (`0%` buried-UUID survival → `100%` via 24B window-integral + AST `SiteTable`; `100%` 5-gram Bloom saturation → `0.00%` via `>= 64 B` whole-symbol Bloom + saturation fuse; `47.5 ms` per-query raw replay → once-per-session `materialize_session()` INT4/INT8 KV; short-tail/512B DEFLATE header false shedding → `min(zlib_bpb, H0)`).

![Toy-Model Blind Pareto Frontier](docs/figures/fig3_toy_pareto_real_vs_random.svg)

---

## 3-Command Quickstart (CPU, `< 5 s`)

```bash
# 1. Clone and install editable (CPU PyTorch + NumPy)
pip install -e ".[dev]"

# 2. Run the 60-line CPU demo (flat O(1) register, 100% noise shedding, fail-closed SPILL)
python examples/quickstart_o1_memory.py

# 3. Run the standalone CPU dry-run benchmark (6/6 ALL_GATES_PASS in <15s)
python benchmarks/reproduce_o1_kvcache.py --mode dry-run --lengths 4096,16384
```

Run the full Python test suite (`34` tests covering `O(1)` memory, zero-regex intrinsic salience, trust-region & habituation anti-parrot bounds, code + general document salience, incremental diffs, generative parity, and serving auto-routing) and optional pure-std Rust kernel tests (`3` tests):

```bash
pytest -v
(cd hybrid_cls_v2/rust_fast && cargo test)
```

---

## Single-GPU Reproduction (`48 GB` L40S, `Qwen4-35B-A3B`)

On a single 48 GB CUDA GPU (e.g., NVIDIA L40S / A6000 / A100-80GB) with `transformers` + `accelerate` (and optionally `unsloth` for 4-bit Qwen4 parity):

```bash
pip install -e ".[gpu]"

# Exact reproduction of benchmarks/results/l40s_qwen4_35b_results.json (4k -> 128k)
python benchmarks/reproduce_o1_kvcache.py \
  --mode gpu \
  --model-id gr0010/Qwen4-35B-A3B-TableFree \
  --model-revision da45ea60c49a25fa8c31a6642eba17f201ae9544 \
  --lengths 4096,16384,65536,131072 \
  --budget-bytes 33554432 \
  --output my_l40s_results.json
```

You can also benchmark **any** HuggingFace causal LM or local fine-tuned checkpoint/PEFT adapter:

```bash
python benchmarks/reproduce_o1_kvcache.py \
  --mode gpu \
  --model-id <your-hf-org/your-causal-lm> \
  --model-revision main \
  --lengths 4096,16384,65536
```

---

## Minimal Python API

```python
import torch
from hybrid_cls_v2 import CLSV2Config, CLSV2Engine, Qwen4HybridMiniModel, SiteTableExtractor

model = Qwen4HybridMiniModel().eval()
engine = CLSV2Engine(CLSV2Config(budget_bytes=32 * 1024 * 1024))
extractor = SiteTableExtractor()

source = "def verify_access(score: int) -> bool:\n    return score >= 80\n"
token_ids = torch.tensor(list(source.encode("utf-8")), dtype=torch.long).unsqueeze(0)

# 1. O(L) Prefill -> strictly O(1) cold register (with per-repo HMAC-SHA256 isolation)
register = engine.prefill(
    model, token_ids, source_text=source, site_table=extractor.extract(source), repo_id="org/repo"
)
print(register.exact_bytes(), register.hippocampus_bytes(), register.spill_summary())

# 2. Materialize quantized Hippocampus KV ONCE per active session
session = engine.materialize_session(model, register)

# 3. Serve flat-latency queries with ZERO raw-token replay
query_ids = torch.tensor(list(b"verify_access(80)"), dtype=torch.long).unsqueeze(0)
result = engine.query(model, session, query_ids, query_symbols=["verify_access"])
assert not result.should_escalate_to_ol

# 4. Incremental O(|diff|) update (warm-starts Delta W + merges Hippocampus spans, stays O(1)!)
diff = 'API_SIGNING_KEY = "9a7e4c1b8f20d635e1a4b9c7d2f08351"\n'
diff_ids = torch.tensor(list(diff.encode("utf-8")), dtype=torch.long).unsqueeze(0)
register = engine.update_diff(model, register, diff_ids, diff_text=diff)
assert register.exact_bytes() <= engine.config.budget_bytes
```

### General Recipe for Any Domain (`salience_mode="intrinsic"` vs. `"hybrid"`)

1. **Zero-Regex Out of the Box (`salience_mode="intrinsic"`):** Works immediately on any language or schema (French/German contracts, SQL/IAM policies, clinical dosage notes, logs, unseen programming languages) using only the causal LM's existing Stage-1 probabilities (`+0.04%` FLOPs, zero regexes, zero AST):

```python
from hybrid_cls_v2 import CLSV2Config, CLSV2Engine

engine = CLSV2Engine(CLSV2Config(budget_bytes=32 * 1024 * 1024, salience_mode="intrinsic"))
reg = engine.prefill(model, doc_ids, repo_id="intl/french-sql-policy")
```

2. **Optional 15-Line Domain Plugin (`salience_mode="hybrid"`, default):** Compose the zero-regex intrinsic extractor with an optional lightweight `SiteRecord` plugin whenever you want deterministic tie-breaking on high-stakes schemas under tight budgets or exact symbol keys for Stage-4 Bloom lookups. Two built-in reference examples ship out of the box—`SiteTableExtractor` (Python/Rust/TS/JS/Go/lockfiles) and `DocumentSalienceExtractor` (legal/financial contracts):

```python
from hybrid_cls_v2 import CLSV2Config, CLSV2Engine, DocumentSalienceExtractor

contract = (
    "Contract Reference: CTR-8841-992B\nEffective Date: 2026-03-15\n"
    "Clause 23.4: Provider shall not be liable for claims exceeding $250,000 unless waived in writing.\n"
)
doc_ids = torch.tensor(list(contract.encode("utf-8")), dtype=torch.long).unsqueeze(0)
reg = engine.prefill(
    model, doc_ids, source_text=contract,
    site_table=DocumentSalienceExtractor().extract(contract), repo_id="legal/msa-2026",
)
assert reg.contains_text_span("CTR-8841-992B") and reg.contains_text_span("$250,000")
```

### Drop-In Length & Reuse Auto-Router (`HybridServingRouter`)

Route short single-shot prompts (`L < 8192`, `queries == 1`) directly to native standard KV (zero TTT overhead) while routing long contexts and multi-query sessions automatically to Hybrid CLS-v2 with fail-closed `SPILL` fallback:

```python
from hybrid_cls_v2 import HybridServingRouter, ServingRouterConfig

router = HybridServingRouter(
    router_config=ServingRouterConfig(min_cls_tokens=8192, min_reuse_queries=2)
)
out = router.query_context(
    model, token_ids, query_ids, session_key="org/repo", expected_queries=4, source_text=source
)
print(out.backend_used, out.route.reason, out.escalated_from_spill)
```

### End-to-End 5-Suite Generative Parity & Fast-Kernel GPU Docker (`causal_conv1d` + `flash-attn`)

```bash
# Run the full 5-suite generative parity benchmark (RULER, Code Q&A, Legal Contracts, Latency, Zero-Regex):
python3 benchmarks/bench_generative_suite.py --mode dry-run
python3 benchmarks/bench_generative_suite.py --mode gpu --model-id gr0010/Qwen4-35B-A3B-TableFree

# Build pre-baked GPU container with compiled causal_conv1d + FlashAttention-2 (3,000-5,000+ tok/s prefill):
docker build -f docker/Dockerfile.gpu -t hybrid-cls-v2:gpu .
```

---

## Where It Fits & Production Case Study

Hybrid CLS-v2 is designed as a drop-in `O(1)` memory layer for any long-context LLM deployment:
- **Coding & Autonomous AI Agents:** Keep hundreds of `128k+` workspaces warm in `~27 MiB` each and update incrementally in milliseconds via `engine.update_diff()`.
- **Long-Document & Enterprise RAG / Q&A:** Retain exact contract IDs, monetary thresholds, dates, and negation clauses across legal, financial, clinical, and research corpora via `DocumentSalienceExtractor` (or zero-regex `salience_mode="intrinsic"`).
- **16 GB Consumer Laptops & Edge AI:** Replace `1.3–32.0 GiB` of dynamic KV cache with a flat `27 MiB` register (`< 0.2%` of 16 GB RAM).
- **High-Assurance Systems (Case Study):** Originally stress-tested at **Symbolia** on demanding multi-file codebase analysis (including Symbolia's Assure platform and the open-source OpenPremise library), where missing a single `>` vs `>=` or silently hallucinating past `L*` is unacceptable — motivating Stage 1's deterministic structural anchors and Stage 4's fail-closed `SPILL` boundary (`0` silent false positives).

---

## Honest Limitations

1. **Hard Shannon / Fano Capacity Cliff (`L*_exact(B) = ⌊8B / H⌋`):** No `O(1)` register of `B` bytes can losslessly memorize arbitrary incompressible secrets or `M > 8B` independent arbitrary decisions past `L*`. CLS-v2 does not bypass Shannon's bound or replace quadratic attention on dense unstructured recall; when episodic capacity overflows, it emits an explicit fail-closed `CAPACITY_EXCEEDED` / `SPILL` decision so callers escalate to exact `O(L)` retrieval or full prefill rather than silently hallucinating (as verified in Suite B: `75%` raw → `100.0%` fail-closed E2E with `0` silent false passes).
2. **Initial 1-Step TTT Prefill Cost & Decode Overhead vs. `update_diff()` Amortization:** Because `prefill()` runs a 1-step backward pass per 1,024-token chunk, initial prefill is `2.6x–3.7x` slower than plain forward prefill (`12.3 s` vs `3.3 s` at `16k`; `47.7 s` vs `18.2 s` at `64k`, `1,739.9 tok/s` post-habituation without compiled `causal_conv1d`/`flash_attn`), and peak VRAM spikes transiently to `34.46–35.53 GiB` during that chunk before settling flat at `20.766 GiB` (`2.47 GiB` below Full KV at `64k`). Multi-token 24-token decode is `~5%–8%` slower than native Full KV (`341.3 ms` vs `324.5 ms` single-answer p50; `2.17 s` vs `2.01 s` 24-token RULER mean at `64k`) due to LoRA adapter matmul and reference PyTorch `causal_conv1d`. This cost amortizes cleanly over multi-query sessions, multi-session residency (`27.19 MiB` cold / `~144 MiB` hot flat), and `engine.update_diff()` incremental updates (`870–892 ms`, **`10.8x–16.5x`** faster than full re-prefill at `16k`/`32k`; `HybridServingRouter` routes throwaway single-turn prompts directly to standard KV).
3. **Neocortex vs. Hippocampus Attribution:** In the live 35B `Suite F` ablation on real held-out Python source (`16k`/`32k`), the Hippocampus carries the larger share of continuation NLL recovery (`56.6%–58.7%`), while the conservatively clamped (`||ΔW||_F <= 0.15`) 1-step TTT Neocortex contributes `+10.6%–11.1%` standalone (`0` Hippocampus tokens, `-0.102` to `-0.106` nats) and `-0.0047 → -0.0194` nats additive gain on top of Hippocampus (`4.1x` growth from `16k` to `32k`) with `5/5 (100%)` active-LoRA general capability retention (`< 0.01` nats drift).
4. **Shadow-Mode Parity on Fine-Tuned Checkpoints:** While `v0.4.0–v0.6.0` proves live zero-shot 6-suite end-to-end generative parity & ablations on off-the-shelf `gr0010/Qwen4-35B-A3B-TableFree`, operators deploying custom fine-tuned models should validate shadow-mode generative parity (`benchmarks/bench_generative_suite.py`) against exact `O(L)` serving on their target distribution before flipping active traffic.

---

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 4-stage pipeline, Zero-Regex Minimal General Hippocampus, Online-TTT Trust-Region & Habituation Law, hybrid GQA/DeltaNet + FP32 router discipline, and Rust kernels
- [`docs/PRODUCTION_VALIDATION.md`](docs/PRODUCTION_VALIDATION.md) — Live 48 GB L40S generative parity + 6/6 structural scorecard, trust-region & zero-regex ablations, and blind toy-model Pareto frontier
- [`benchmarks/results/l40s_low_vram_v061_results.json`](benchmarks/results/l40s_low_vram_v061_results.json) — Raw live L40S `v0.6.1` 24 GB Consumer GPU Mode receipt (`23.424 GiB` peak 35B prefill VRAM across `16k → 64k`, `8/8 = 100%` RULER, `0/8` escalations, `20.887 GiB` query peak VRAM, `803.4 ms` `update_diff`)
- [`benchmarks/results/l40s_neocortex_ablation_results.json`](benchmarks/results/l40s_neocortex_ablation_results.json) — Raw live L40S `v0.6.0` Suite A (`0/16` escalations, `20.766 GiB` flat steady serving VRAM) + Suite F (5-way Neocortex ablation + active-LoRA capability retention) receipt
- [`benchmarks/results/l40s_pure_intrinsic_results.json`](benchmarks/results/l40s_pure_intrinsic_results.json) — Raw live L40S `v0.5.0` Pure-Neural Zero-Regex (`_forbid_plugins` enforced) receipt
- [`benchmarks/results/l40s_generative_parity_results.json`](benchmarks/results/l40s_generative_parity_results.json) — Raw live L40S `v0.4.0` 5-suite Neurosymbolic Hybrid generative parity receipt
- [`benchmarks/results/l40s_qwen4_35b_results.json`](benchmarks/results/l40s_qwen4_35b_results.json) — Raw live L40S `4k -> 128k` structural 6/6 JSON receipt

---

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE). Permissive MIT-style rights (use, copy, modify, merge, publish, distribute, sublicense, and/or sell, including commercial and research use) are granted to everyone except Excluded Parties as defined in Section 2 of [`LICENSE`](LICENSE).
