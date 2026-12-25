# Hybrid CLS-v2: $O(1)$ Constant-Memory KV-Cache & Fast-Weight Prefill

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](paper.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](pyproject.toml)
[![Rust: Pure std, forbid(unsafe_code)](https://img.shields.io/badge/Rust-pure--std%20%7C%20forbid(unsafe)-DEA584.svg)](hybrid_cls_v2/rust_fast/Cargo.toml)

> **Implementation Paper:** [Compiled PDF (`paper.pdf`)](paper.pdf) · [Markdown (`paper/PAPER.md`)](paper/PAPER.md) · [LaTeX Source (`paper/paper.tex`)](paper/paper.tex) · [High-Res Figures (`assets/`)](assets/)

**Constant `27.19 MiB` serving state from `4k` to `128k` tokens on a live 35B model (`Qwen4-35B-A3B`) on a single 48 GB NVIDIA L40S GPU — `35.53 GiB ± 2.5 MiB` flat VRAM, `176.2 ms` p50 query latency, `100%` deep 1-char flip & buried UUID recall, `100%` noise shedding, `0.00%` Bloom decoy FPR, and zero silent false positives under fail-closed `SPILL`.**

`hybrid_cls_v2` is a domain-general, zero-proprietary-dependency PyTorch + optional pure-std Rust implementation of **Hybrid Complementary Learning Systems v2 (CLS-v2)**: a universal $O(1)$ constant-memory serving register for any long-context LLM workload — **coding & autonomous AI agents**, **long-document Q&A (legal contracts, financial filings, clinical notes, research corpora)**, **16 GB consumer laptops & local AI**, and **high-assurance verification**. It collapses linear $O(L)$ KV-cache growth into a fixed-budget fast-weight **Neocortex** ($\ge 90\%$ of budget $B$), a bounded episodic **Hippocampus** ($\le 10\%$ of $B$, materialized to INT4/INT8 KV once per session), a **3-Regime Ambient Noise Gate**, pluggable **Code + Document Structural Salience Extractors**, and a calibrated fail-closed **Whole-Symbol `SPILL` Boundary** past the Shannon capacity cliff $L^*$.

![Hybrid CLS-v2 4-Stage Architecture](docs/figures/fig1_architecture_cls_v2.svg)

---

## Live 48 GB NVIDIA L40S Results (`Qwen4-35B-A3B-TableFree`, `6/6 ALL_GATES_PASS`)

Measured live on a single 48 GB NVIDIA L40S GPU (`PyTorch 2.16.0+cu132`, `chunk_size=1024`, `budget_bytes=32 MiB`) running off-the-shelf [`gr0010/Qwen4-35B-A3B-TableFree`](https://huggingface.co/gr0010/Qwen4-35B-A3B-TableFree) (`da45ea60c49a25fa8c31a6642eba17f201ae9544`, 4-bit quantized base, `40/40` FP32 MoE routers, `7/7` hybrid LoRA targets across `130` modules, `enable_thinking=False`). Full machine-readable receipt: [`benchmarks/results/l40s_qwen4_35b_results.json`](benchmarks/results/l40s_qwen4_35b_results.json).

| Context $L$ | CLS-v2 Register (Flat $O(1)$) | Hippocampus (`%` of $B$) | Model FP8 KV (`10` GQA L) | Ref 35B GQA-8 BF16 KV | Compression vs. Model FP8 KV | Compression vs. 35B BF16 KV *(actual / `32 MiB` cap)* | Peak L40S VRAM | Prefill (1-step TTT) | Materialize Once | Query p50 (`10` hits) | 1-Char Flip Recall | Buried UUID Recall | Spill Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **4,096** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `40.00 MiB` | `1.00 GiB` | `1.47x` | `37.65x` / `32.0x` | `35.53 GiB` | `121.1 s` *(cold JIT)* | `1,198.4 ms` | **`175.91 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **16,384** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `160.00 MiB` | `4.00 GiB` | `5.88x` | `150.62x` / `128.0x` | `35.53 GiB` | `11.35 s` (`1,444 tok/s`) | `260.96 ms` | **`177.12 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **65,536** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `640.00 MiB` | `16.00 GiB` | `23.53x` | `602.47x` / `512.0x` | `35.53 GiB` | `45.54 s` (`1,439 tok/s`) | `258.59 ms` | **`174.13 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |
| **131,072** | **`27.19 MiB`** (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `1,280.00 MiB` (`1.25 GiB`) | `32.00 GiB` | **`47.07x`** | **`1,205x`** / **`1,024x`** | **`35.53 GiB ± 2.5 MiB`** | `88.00 s` (`1,489 tok/s`) | `261.15 ms` | **`176.52 ms`** | **`100.0%`** | **`100.0%`** | `WITHIN_CAPACITY` |

> **Benchmark Scope Note:** This 35B sweep measures zero-shot, off-the-shelf `Qwen4-35B-A3B-TableFree` structural and systems fidelity (`O(1)` register & VRAM flatline, warm query latency, `100%` deep flip/UUID span retention, `100%` noise shedding, `0.00%` Bloom decoy FPR, and fail-closed `SPILL` with zero silent false positives). End-to-end generative parity across domain fine-tuned checkpoints (`benchmarks/eval_generative_parity.py`) and compiled `causal_conv1d` prefill speedup (`~1,489 -> 3,000–5,000+ tok/s`, see `docker/Dockerfile.gpu`) are supported directly in this release (`benchmarks/reproduce_o1_kvcache.py` wraps `engine.query()` with explicit pre/post `torch.cuda.synchronize()` on CUDA).

**Headline 6/6 Gate Summary (`l40s_qwen4_35b_results.json`):**
- **Strict $O(1)$ Memory:** `28,515,492 B` (`27.19 MiB`) exact flatness ratio `1.0000` across `4k -> 128k` (`32x` span), peak CUDA allocation flat at `35.53 GiB ± 2.5 MiB` (`38,151,985,152` to `38,154,664,960 B`).
  - **`47.07x`** reduction vs. `Qwen4-35B-A3B`'s native 10-GQA-layer FP8 KV cache (`1.25 GiB` at `128k`).
  - **`1,205x`** reduction vs. a reference 35B GQA-8 BF16 KV cache (`32.0 GiB` at `128k`; `1,024x` against the `32.0 MiB` budget cap, and `512x` against `16.0 GiB` 35B GQA-8 FP8 KV).
- **Sub-200 ms Flat Query Latency:** `176.23 ms` overall p50 (`174.13–177.12 ms` across `4k..128k`) with `hippocampus_prefill_calls == 1` per session (zero per-query raw-token replay).
- **100% Deep Recall (`10% / 50% / 90%` depths):** `100.0%` (`24/24`) on single-character logic flips (`>=` vs `>`, `return False` vs `return True`, `==` vs `!=`) and `100.0%` (`12/12`) on buried 16-byte UUIDs.
- **Exact Fast & Slow Tokenizer Span Alignment (`piece_align`):** In live 35B runs, `Qwen4`'s HuggingFace tokenizer dropped `return_offsets_mapping=True`; our universal $O(L)$ memoized `piece_align` fallback guarantees exact character-to-token span alignment across both fast and slow tokenizers with zero BPE drift (`0% -> 100%` buried-UUID recall).
- **100% Noise Immunity:** `1.0000` shedding on sustained high-entropy random noise (`NOISE_SHED`), `0.0000` false shedding on clean repositories.
- **0.00% Whole-Symbol Bloom Decoy FPR:** `0/200` unseen decoy false positives on a clean `128k` context (`bloom_fill_ratio = 0.0`).
- **Fail-Closed `SPILL` Overflow Boundary (`0` Silent False Positives):** `0` false holds across `24` strict probes, with `15/15` overload symbol evictions escalating fail-closed (`CAPACITY_EXCEEDED`) to exact $O(L)$ retrieval/prefill.

![O(1) Register and Flat VRAM Scaling](docs/figures/fig2_vram_and_register_o1_scaling.svg)

![Live 48 GB L40S 6/6 Production Scorecard](docs/figures/fig4_l40s_35b_scorecard.svg)

---

## Why Hybrid CLS? (Strictly Blind Toy-Model Pareto Proof)

Prior to scaling to `35B`, we benchmarked seven $O(1)$ register families on a strictly blind held-out split (`0` train/val/blind overlaps) of a `10.72M`-parameter RoPE Transformer (`4.72 MB` full BF16 KV at `L=512`):

- **Pareto Dominance on Real Data:** At `B = 2 KB` (`1,732 B`, `~2,700x` compression vs. `4.72 MB` BF16 KV), Hybrid CLS achieves **`KL = 0.027` nats (`NCRS = +0.69`)** on blind Python code — **`18.6x` cleaner** than uniform random bytes (`0.501`), **`2.3x` cleaner** than Perceiver Gist KV (`0.063`), and **`3.2x` cleaner** than Sink+Recent+SVD (`0.086`). At `B = 32 KB`, Hybrid CLS reaches `KL = 0.017` (`NCRS = +0.80`) on code and `0.037` (`+0.75`) on English prose.
- **Online-TTT Rescues Deep 1-Char Logic Flips:** On deep single-character logic flips (`>` vs `>=`, `return True` vs `return False`) at `L = 2048`, every pure virtual-KV (`A`, `B1`), Delta-Rule (`D2`), and Hypernetwork (`E`) compressor collapsed to **`0%` directional accuracy (`Δflip = 0.00`)**. Online TTT fast weights rescued deep flips (`D1`: `100%` dir-acc; Hybrid CLS via TTT Neocortex: `88%` dir-acc, `True/False Δflip = +0.38`) because $\nabla_W \log p(\text{True} \mid c)$ and $\nabla_W \log p(\text{False} \mid c)$ point in opposite directions even when scalar token surprisal is low.
- **Regime-3 Noise Gate Prevents Fast-Weight Blowup:** Ungated fast weights catastrophically corrupt weights on random noise at `L = 2048` (`D1_ttt_lora KL = 3.680`, `E_doc_to_lora KL = 1.934`). Adding Hybrid CLS's ambient surprisal gate (`tau_noise_bpb = 5.5`) achieves `100%` noise shedding (`KL = 0.959`, matching zero-context) and cuts `noise_flooded_secret` KL by **`65%`** (`0.2006 -> 0.1214`).
- **Four Prototype Flaws Fixed in CLS-v2:** CLS-v2 structurally resolves all four failure modes exposed by our adversarial audit (`0%` buried-UUID survival -> `100%` via 24B window-integral + AST `SiteTable`; `100%` 5-gram Bloom saturation -> `0.00%` via `>= 64 B` whole-symbol Bloom + saturation fuse; `47.5 ms` per-query raw replay -> once-per-session `materialize_session()` INT4/INT8 KV; short-tail/512B DEFLATE header false shedding -> `min(zlib_bpb, H0)`).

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

Run the full Python test suite (`17` tests covering $O(1)$ memory, code + general document salience, incremental diffs, and serving auto-routing) and optional pure-std Rust kernel tests (`3` tests):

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

### General-Document / Long-Prose Q&A (Legal, Financial, Clinical, Agent Memory)

`CLSV2Engine` works out of the box on arbitrary natural-language documents — automatically invoking `DocumentSalienceExtractor` to pin exact IDs, dates, monetary/numeric thresholds, and negation/constraint clauses (`shall not`, `unless`, `not exceed`) alongside 1-step Neocortex fast weights:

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

### End-to-End Generative Parity & Fast-Kernel GPU Docker (`causal_conv1d` + `flash-attn`)

```bash
# Measure next-token KL, greedy token agreement, and update_diff() speedup (CPU or 1-GPU):
python3 benchmarks/eval_generative_parity.py --mode dry-run
python3 benchmarks/eval_generative_parity.py --mode gpu --model-id Qwen/Qwen2.5-7B-Instruct

# Build pre-baked GPU container with compiled causal_conv1d + FlashAttention-2 (3,000-5,000+ tok/s prefill):
docker build -f docker/Dockerfile.gpu -t hybrid-cls-v2:gpu .
```

---

## Where It Fits & Production Case Study

Hybrid CLS-v2 is designed as a drop-in $O(1)$ memory layer for any long-context LLM deployment:
- **Coding & Autonomous AI Agents:** Keep hundreds of `128k+` workspaces warm in `~27 MiB` each and update incrementally in milliseconds via `engine.update_diff()`.
- **Long-Document & Enterprise RAG / Q&A:** Retain exact contract IDs, monetary thresholds, dates, and negation clauses across legal, financial, clinical, and research corpora via `DocumentSalienceExtractor`.
- **16 GB Consumer Laptops & Edge AI:** Replace `1.3–32.0 GiB` of dynamic KV cache with a flat `27 MiB` register (`< 0.2%` of 16 GB RAM).
- **High-Assurance Systems (Case Study):** Originally stress-tested at **Symbolia** on demanding multi-file codebase analysis (including Symbolia's Assure platform and the open-source OpenPremise library), where missing a single `>` vs `>=` or silently hallucinating past $L^*$ is unacceptable — motivating Stage 1's deterministic structural anchors and Stage 4's fail-closed `SPILL` boundary (`0` silent false positives).

---

## Honest Limitations

1. **Hard Shannon / Fano Capacity Cliff ($L^*_{\text{exact}}(B) = \lfloor 8B / H \rfloor$):** No $O(1)$ register of $B$ bytes can losslessly memorize arbitrary incompressible secrets or $M > 8B$ independent arbitrary decisions past $L^*$. CLS-v2 does not bypass Shannon's bound; when episodic capacity overflows, it emits an explicit fail-closed `CAPACITY_EXCEEDED` / `SPILL` decision so callers escalate to exact $O(L)$ retrieval or full prefill rather than silently hallucinating.
2. **Cold Prefill Amortization & Fused Kernel Acceleration:** 1-step chunked Online-TTT scales strictly linearly in $O(L)$ (`~1,440–1,489 tok/s` post-warmup on a single L40S, `11.35 s` at `16k`, `88.00 s` at `128k`; the `4k` `121.1 s` measurement includes one-time CUDA/JIT warmup), which amortizes cleanly over multi-query sessions (`176.2 ms` p50), cached workspaces, and `engine.update_diff()` incremental updates (`HybridServingRouter` routes throwaway single-turn prompts directly to standard KV with zero TTT overhead). Building `docker/Dockerfile.gpu` with compiled `causal-conv1d` and `flash-attn` accelerates prefill and query latency further.
3. **End-to-End Generative Parity on Downstream Tasks:** The live 48 GB L40S `6/6` benchmark validates off-the-shelf `gr0010/Qwen4-35B-A3B-TableFree` zero-shot on memory flatness, latency, deep span retention, noise immunity, and fail-closed `SPILL`. Before switching active CLS-v2 serving on domain fine-tuned models, run shadow-mode generative parity validation (`benchmarks/eval_generative_parity.py`) against full $O(L)$ serving on your target evaluation suite.

---

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 4-stage pipeline, information-theoretic factorization, hybrid GQA/DeltaNet + FP32 router discipline, and Rust kernels
- [`docs/PRODUCTION_VALIDATION.md`](docs/PRODUCTION_VALIDATION.md) — Live 48 GB L40S 6/6 scorecard, blind toy-model Pareto frontier, and regression summary
- [`benchmarks/results/l40s_qwen4_35b_results.json`](benchmarks/results/l40s_qwen4_35b_results.json) — Raw sanitized L40S JSON receipt

---

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE). Permissive MIT-style rights (use, copy, modify, merge, publish, distribute, sublicense, and/or sell, including commercial and research use) are granted to everyone except Excluded Parties as defined in Section 2 of [`LICENSE`](LICENSE).
