# Hybrid CLS-v2: Fixed-Size Context Memory for Long-Context LLMs

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](paper.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](pyproject.toml)
[![Rust: Pure std, forbid(unsafe_code)](https://img.shields.io/badge/Rust-pure--std%20%7C%20forbid(unsafe)-DEA584.svg)](hybrid_cls_v2/rust_fast/Cargo.toml)

> **Paper & Figures:** [PDF (`paper.pdf`)](paper.pdf) · [Markdown (`paper/PAPER.md`)](paper/PAPER.md) · [LaTeX (`paper/paper.tex`)](paper/paper.tex) · [Figures (`assets/`)](assets/)

`hybrid_cls_v2` is a standalone PyTorch (+ optional pure-`std` Rust) library that compresses long LLM contexts into a **fixed-size `27.19 MiB` cold state (`~142 MiB` active on GPU)** instead of keeping a growing $O(L)$ KV cache.

It targets real-world contexts with sparse important facts (codebases, contracts, logs, docs, multi-session agents) and returns an explicit **overflow signal** whenever dense recall exceeds capacity.

---

## How It Works

Module names follow McClelland et al.'s (1995) *Complementary Learning Systems* terminology (`neocortex.py` / `hippocampus.py`), but the actual implementation is four simple components:

1. **Fixed `27.19 MiB` INT8 LoRA (`neocortex.py`):** Runs a 1-step online gradient update per chunk during `prefill()` over a frozen base model, using length-scaled LR, duplicate-chunk skipping, and a per-module Frobenius norm clamp (`||ΔW||_F <= 0.15`) so it does not overfit boilerplate or degrade general capabilities.
2. **Small selected-token KV cache (`<= 1,536` tokens, `hippocampus.py`, `semantic_salience.py`):** Keeps high-surprisal / decision-fork spans and materializes their KV cache once per session (`~142 MiB` total active GPU state). Supports two explicit modes:
   - **`salience_mode="intrinsic"` (zero regexes, zero AST):** Selects spans purely from the model's own next-token probability distribution (`+0.04%` extra FLOPs). Works across arbitrary languages and domains (French, German, SQL, contracts, code).
   - **`salience_mode="hybrid"` (default):** Adds optional lightweight parsers (`SiteTableExtractor` for code, `DocumentSalienceExtractor` for structured documents) on top of the intrinsic selector.
3. **128-byte Bloom overflow guard (`spill_boundary.py`):** Tracks evicted symbols. If a query asks about dense content that overflowed capacity, it raises an explicit `CAPACITY_EXCEEDED` flag so you can fall back to exact $O(L)$ retrieval/prefill (`0` silent false passes).
4. **Incremental edits (`engine.update_diff()`):** Patches an existing `27.19 MiB` state when a file or document changes (`~0.80–0.89 s` at `32k`, **`16×` faster** than re-prefilling).

![Hybrid CLS-v2 4-Stage Architecture](docs/figures/fig1_architecture_cls_v2.svg)

---

## Memory Breakdown (Live 35B `Qwen4-35B-A3B-TableFree`, 4-bit Base, 48 GB L40S)

| Memory Tier | Measured Size | Notes |
|---|---:|---|
| **Cold persistent state (`CLSV2Register`)** | **`27.19 MiB`** (`28,515,492 B`) | Strictly flat `4k → 128k` (`28.51 MB` INT8 LoRA + `6.29 KB` token IDs + `128 B` Bloom). What you store in RAM/SSD per session. |
| **Active GPU session (`CLSV2Session`)** | **`141.7–143.9 MiB`** | Unpacked BF16 LoRA (`57.0 MB`) + materialized `<= 1,536`-token KV (`91.6–93.9 MB`). `~10×` smaller than Qwen4's `1.45 GB` hybrid KV at `64k`; `~220×` smaller than `32 GiB` dense 35B BF16 KV at `128k`. |
| **Post-prefill steady VRAM (`4k → 64k`)** | **`20.766 GiB ± 0.3 MiB`** | `20.625 GiB` 4-bit 35B weights + `~144 MiB` session. Lower than Full KV steady VRAM at `16k` (`21.008 GiB`), `32k` (`21.330 GiB`), and Full KV peak at `64k` (`23.233 GiB`). `16k` query peak is `20.887 GiB` vs. Full KV `21.266 GiB`. |
| **Transient prefill peak (full speed)** | `34.46 GiB` | Autograd activations during `1,024`-token 1-step TTT chunk (`1,740 tok/s`, `lm_head_chunk_size=128` default), freed right after `prefill()`. |
| **Transient prefill peak (24 GB GPU mode)** | **`23.424 GiB`** | Opt-in `--ttt-micro-chunk-size 192` (`v0.6.1`): fits live **35B `64k` prefill + serving on a 24 GB GPU**, trading MoE prefill speed to `348.3 tok/s`. |

---

## Live 35B Benchmarks (`Qwen4-35B-A3B-TableFree`, Single 48 GB L40S)

All runs use `max_new_tokens=24`, `enable_thinking=False`, `budget_bytes=32 MiB`, `fla 0.5.1` (without compiled `causal_conv1d`/`flash_attn`), and commit full raw JSON receipts under `benchmarks/results/`.

### 1. Pure Neural Mode — Zero Regexes, Zero AST (`salience_mode="intrinsic"`)
Plugins are runtime-blocked (`_forbid_plugins`). Receipt: [`l40s_pure_intrinsic_results.json`](benchmarks/results/l40s_pure_intrinsic_results.json).

| Task (Zero Regexes) | Context `L` | Full KV Size | CLS-v2 Match | Full KV Match | Zero-Ctx Match | Next-Token KL | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Legal Contracts + `update_diff`** | `16k` & `32k` | `410.9 / 757.0 MB` | **`16/16 (100%)`** | `16/16 (100%)` | `0–25%` *(0% post-diff)* | `0.0067–0.0179` | `0` escalations; `update_diff` **`882.6 ms` (`16.48×`)** at `32k` |
| **French + SQL (Orig. & Flipped)** | `16,384` | `410.9 MB` | **`6/6 (100%)`** | `6/6 (100%)` | `66.7%` orig / **`0%` flipped** | `0.00492` | `2/2` polarity flips (`No→Yes`, `DENY→ALLOW`), `0` escalations |
| **RULER 3-Hop + MK-NIAH** | `4k → 64k` | `151–1,449 MB` | **`4/4` 3-Hop** · `9/16` raw / **`16/16` E2E** | `16/16 (100%)` | `0/16 (0%)` | `0.006–0.017` *(retained)* | `7/7` evictions caught fail-closed (`0` hallucinations) |

### 2. Hybrid Mode — Intrinsic Core + Optional Parsers (`salience_mode="hybrid"`)
Receipts: [`l40s_neocortex_ablation_results.json`](benchmarks/results/l40s_neocortex_ablation_results.json) (`Suite A`), [`l40s_generative_parity_results.json`](benchmarks/results/l40s_generative_parity_results.json) (`Suites B–D`), and [`l40s_low_vram_v061_results.json`](benchmarks/results/l40s_low_vram_v061_results.json) (`24 GB GPU mode`).

| Task (Hybrid Mode) | Context `L` | Full KV Size | CLS-v2 Match | Full KV Match | Zero-Ctx Match | Next-Token KL | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **RULER MK-NIAH + 3-Hop (`v0.6.0`)** | `4k → 64k` | `151–1,449 MB` | **`16/16 (100%)`** | `16/16 (100%)` | `0/16 (0%)` | `0.0107–0.0173` | **`0/16` escalations**, `0` fallbacks, flat `20.766 GiB` steady VRAM |
| **RULER 24 GB GPU Mode (`v0.6.1`)** | `16k` & `64k` | `411 / 1,449 MB` | **`8/8 (100%)`** | `8/8 (100%)` | `0/8 (0%)` | `0.0064–0.0101` | **`23.424 GiB` peak prefill**, `0/8` escalations, `803.4 ms` `update_diff` |
| **Overloaded Code Q&A + Logic Flips** | `16,384` | `410.9 MB` | `75%` raw / **`100%` E2E** | `8/8 (100%)` | `37.5%` | `0.6327` | `47` evicted symbols → fail-closed `O(L)` fallback (`0` silent false passes) |
| **Legal Contracts + `update_diff`** | `16k` & `32k` | `410.9 / 757.0 MB` | **`16/16 (100%)`** | `16/16 (100%)` | `0–25%` | `0.0078–0.0164` | `0` escalations; `update_diff` **`892 ms` (`16.16×`)** at `32k` |
| **Latency & Throughput (`Suite D`)** | `16,384` | `410.9 MB` | **`341.3 ms` p50** | `324.5 ms` p50 | — | — | `materialize 281 ms`, `prefill 1,740 tok/s`, `update_diff 870 ms (10.8×)` |

![Live 48 GB L40S 35B Generative Parity and Online-TTT Trust-Region Law](docs/figures/fig5_l40s_35b_generative_parity.svg)

### 3. `4k → 128k` Structural Scaling (`l40s_qwen4_35b_results.json`)

| Context `L` | Cold State | Model FP8 KV | Ref 35B BF16 KV | Prefill (1-step TTT) | Warm Single-Step p50 | 1-Char Flip Recall | Buried UUID Recall | Spill |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4,096` | `27.19 MiB` | `40 MiB` | `1.00 GiB` | `121.1 s` *(cold JIT)* | `175.9 ms` | `100%` | `100%` | `WITHIN_CAPACITY` |
| `16,384` | `27.19 MiB` | `160 MiB` | `4.00 GiB` | `11.35 s` (`1,444 tok/s`) | `177.1 ms` | `100%` | `100%` | `WITHIN_CAPACITY` |
| `65,536` | `27.19 MiB` | `640 MiB` | `16.00 GiB` | `45.54 s` (`1,439 tok/s`) | `174.1 ms` | `100%` | `100%` | `WITHIN_CAPACITY` |
| `131,072` | **`27.19 MiB`** | `1,280 MiB` (`47×`) | `32.00 GiB` (`1,205×`) | `88.00 s` (`1,489 tok/s`) | `176.5 ms` | `100%` | `100%` | `WITHIN_CAPACITY` |

- Also verified on `4k → 128k`: `100%` random-noise shedding (`0%` false shedding on clean code), `0/200` Bloom decoy false positives, and `15/15` overload evictions caught fail-closed.

![O(1) Register and Flat VRAM Scaling](docs/figures/fig2_vram_and_register_o1_scaling.svg)

### 4. Dense Verbatim Code Continuation Ablation & Capability Retention (`Suite F`)
Targeted Q&A hits `100%` (`KL ~0.01`) when key facts fit in capacity, whereas this stress test scores unbounded token-for-token continuation over every comment, identifier, and formatting detail of an unseen `512`-token file slice after discarding `~96%` of the preceding `32k` codebase. 

Lower NLL recovery on unbounded generation does **not** mean the compressed memory is failing to store salient information or add value - it simply reflects that a fixed `27 MB` register is designed for salient retrieval and bounded-state recall rather than verbatim token-for-token generative parity with a full $O(L)$ KV cache on open-ended generation, and that high surprisal input tokens play a disproportionate role in conditioning model next token generation.

Real `hybrid_cls_v2/*.py` source prefix (`16,384` & `32,768` tokens) predicting a strictly held-out `512`-token `engine.py` continuation ([`l40s_neocortex_ablation_results.json`](benchmarks/results/l40s_neocortex_ablation_results.json)):

| Configuration (`16k` / `32k` Prefix) | Cold / Active State | Steady VRAM (`16k` / `32k`) | Mean NLL (`16k` / `32k`) | Perplexity (`16k` / `32k`) | NLL Recovery (`16k` / `32k`) |
|---|---:|---:|---:|---:|---:|
| `zero_context` (`0 B`) | `0` / `0` | `20.625` / `20.625 GiB` | `1.1398` / `1.1398` | `3.126` / `3.126` | `0.00%` / `0.00%` |
| **`neocortex_only`** (`ttt=1`, **`0` cached tokens**) | `27.19` / `54.38 MiB` | `20.678` / `20.678 GiB` | **`1.0375` / `1.0335`** | **`2.822` / `2.811`** | **`10.59%` / `11.05%`** |
| `hippocampus_only` (`ttt=0`, `1,264–1,373` tok) | `27.19` / `141.7–143.9 MiB` | `20.763` / `20.766 GiB` | `0.5733` / `0.5953` | `1.774` / `1.814` | `58.65%` / `56.57%` |
| **`hybrid_cls_v2`** (`ttt=1` + cached tokens) | `27.19` / `141.7–143.9 MiB` | **`20.763` / `20.766 GiB`** | **`0.5686` / `0.5758`** | **`1.766` / `1.779`** | **`59.14%` / `58.59%`** |
| `full_kv` ($O(L)$ native Qwen4 KV) | `391.9` / `721.9 MiB` | `21.008` / `21.330 GiB` | `0.1739` / `0.1773` | `1.190` / `1.194` | `100.00%` / `100.00%` |

- **Honest attribution:** Selected tokens carry the larger share (`56.6%–58.7%`), while the `27 MB` LoRA alone (with **0 cached tokens**) drops NLL `-0.102` to `-0.106` nats (`10.6%–11.1%` standalone recovery) and adds `-0.0047 → -0.0194` nats on top of selected tokens (`4.1×` growth from `16k` to `32k`).
- **No catastrophic forgetting:** With the `16k`- and `32k`-adapted LoRA active, accuracy on 5 unrelated prompts (math, geography, chemistry, logic, CS) stayed **`5/5 (100%)`** vs. `5/5` base (`0.0086` / `0.0097` nats KL drift).

---

## Key Engineering Lessons (Why Naive Online-TTT Fails at 32k+)

On live 35B repetitive long documents, naive fixed-LR AdamW (`lr=3e-3`) caused weight drift to grow with context length (`KL = 2.94–11.56`, `0%` accuracy boilerplate parroting, `2,132 ms` runaway decode). Adding three simple guardrails in `neocortex.py` fixed it completely:
1. **Length-scaled LR:** `eff_lr = lr0 * min(1, 4 / n_active_chunks)`
2. **Duplicate-chunk & low-loss skipping:** Skips repeated 8-token shingles and low-NLL boilerplate chunks
3. **Per-module Frobenius clamp:** Keeps `||scale * (B @ A)||_F <= 0.15` in $O(r^2(d_{\text{in}} + d_{\text{out}}))$ via Gram trace

Result: next-token KL dropped **`171×–710×`** (`0% → 100%` at `32k`/`64k`), query p50 dropped **`6.25×`** (`2,132 → 341.3 ms`), and prefill speed rose **`+22%`** (`1,429 → 1,740 tok/s`).

---

## Quickstart (CPU, `< 5 s`)

```bash
pip install -e ".[dev]"

# 60-line CPU demo (flat state, noise shedding, fail-closed overflow)
python examples/quickstart_o1_memory.py

# Dry-run structural benchmark (CPU)
python benchmarks/reproduce_o1_kvcache.py --mode dry-run --lengths 4096,16384

# Full test suite (39 Python tests + 3 optional Rust tests)
pytest -v
(cd hybrid_cls_v2/rust_fast && cargo test)
```

### Reproduce on GPU (`Qwen4-35B-A3B` or Any HuggingFace Causal LM)

```bash
pip install -e ".[gpu]"

# Full generative suite (full-speed default)
python benchmarks/bench_generative_suite.py --mode gpu --model-id gr0010/Qwen4-35B-A3B-TableFree

# 24 GB GPU mode (fits 35B 64k prefill in 23.42 GiB peak VRAM)
python benchmarks/bench_generative_suite.py --mode gpu --ttt-micro-chunk-size 192

# Optional GPU container with compiled causal_conv1d + flash-attn
docker build -f docker/Dockerfile.gpu -t hybrid-cls-v2:gpu .
```

---

## Minimal Python API

```python
import torch
from hybrid_cls_v2 import CLSV2Config, CLSV2Engine, Qwen4HybridMiniModel, SiteTableExtractor

model = Qwen4HybridMiniModel().eval()
engine = CLSV2Engine(CLSV2Config(budget_bytes=32 * 1024 * 1024))  # or salience_mode="intrinsic" for 0 regexes
extractor = SiteTableExtractor()

source = "def verify_access(score: int) -> bool:\n    return score >= 80\n"
token_ids = torch.tensor(list(source.encode("utf-8")), dtype=torch.long).unsqueeze(0)

# 1. Compress context -> fixed-size cold state (with per-repo HMAC-SHA256 isolation)
register = engine.prefill(
    model, token_ids, source_text=source, site_table=extractor.extract(source), repo_id="org/repo"
)

# 2. Materialize active GPU session once
session = engine.materialize_session(model, register)

# 3. Query with fail-closed overflow check
query_ids = torch.tensor(list(b"verify_access(80)"), dtype=torch.long).unsqueeze(0)
result = engine.query(model, session, query_ids, query_symbols=["verify_access"])
assert not result.should_escalate_to_ol

# 4. Incremental edit update (stays fixed-size)
diff = 'API_SIGNING_KEY = "9a7e4c1b8f20d635e1a4b9c7d2f08351"\n'
diff_ids = torch.tensor(list(diff.encode("utf-8")), dtype=torch.long).unsqueeze(0)
register = engine.update_diff(model, register, diff_ids, diff_text=diff)
```

For mixed workloads, `HybridServingRouter` routes short single-turn prompts (`L < 8192`, `queries == 1`) straight to native KV (zero TTT prefill cost) and routes long or multi-query sessions to CLS-v2:

```python
from hybrid_cls_v2 import HybridServingRouter, ServingRouterConfig

router = HybridServingRouter(router_config=ServingRouterConfig(min_cls_tokens=8192, min_reuse_queries=2))
out = router.query_context(model, token_ids, query_ids, session_key="org/repo", expected_queries=4, source_text=source)
```

---

## Limitations & Tradeoffs

1. **Not lossless past Shannon's bound:** No fixed `27 MiB` state can losslessly store arbitrary dense incompressible facts past capacity. When capacity overflows, CLS-v2 emits `CAPACITY_EXCEEDED` so callers fall back to exact $O(L)$ retrieval/prefill (`75%` raw → `100%` E2E on overloaded Code Q&A, `0` silent false passes).
2. **Slower initial prefill (amortized on reuse & edits):** 1-step TTT `prefill()` is `2.6×–3.7×` slower than plain forward prefill (`12.3 s` vs `3.3 s` at `16k`; `47.7 s` vs `18.2 s` at `64k`), and 24-token decode is `~5%–8%` slower without compiled `causal_conv1d`. It pays off on multi-query sessions, multi-session memory density (`27 MiB` cold / `~142 MiB` hot), and incremental `update_diff()` (`803–892 ms`, `10.8×–16.5×` faster than full re-prefill).
3. **24 GB GPU mode trades MoE prefill speed for VRAM:** `--ttt-micro-chunk-size 192` drops live 35B `64k` prefill peak from `34.46 → 23.42 GiB`, but slows 256-expert MoE prefill to `348.3 tok/s` (`5×` slower than `1,740 tok/s` full-chunk default).
4. **Device & checkpoint scope:** The PyTorch core is device-agnostic (CPU/CUDA/MPS); live 35B receipts ran on an NVIDIA L40S without compiled `causal_conv1d`/`flash_attn`. Validate shadow-mode parity before deploying on custom fine-tuned checkpoints.

---

## Raw Receipts & Docs

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/PRODUCTION_VALIDATION.md`](docs/PRODUCTION_VALIDATION.md)
- [`benchmarks/results/l40s_low_vram_v061_results.json`](benchmarks/results/l40s_low_vram_v061_results.json) — `v0.6.1` 24 GB GPU mode (`23.424 GiB` peak prefill, `8/8` RULER, `0/8` escalations)
- [`benchmarks/results/l40s_neocortex_ablation_results.json`](benchmarks/results/l40s_neocortex_ablation_results.json) — `v0.6.0` Suite A (`0/16` escalations, flat `20.766 GiB` steady VRAM) + Suite F 5-way ablation
- [`benchmarks/results/l40s_pure_intrinsic_results.json`](benchmarks/results/l40s_pure_intrinsic_results.json) — `v0.5.0` zero-regex (`_forbid_plugins`) live 35B receipt
- [`benchmarks/results/l40s_generative_parity_results.json`](benchmarks/results/l40s_generative_parity_results.json) — `v0.4.0` 5-suite hybrid receipt
- [`benchmarks/results/l40s_qwen4_35b_results.json`](benchmarks/results/l40s_qwen4_35b_results.json) — `4k → 128k` structural scaling receipt

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE). Permissive MIT-style rights (including commercial and research use) are granted to everyone except Excluded Parties as defined in Section 2 of [`LICENSE`](LICENSE).
