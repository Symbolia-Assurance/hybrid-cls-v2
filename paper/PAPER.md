# Hybrid CLS-v2: Constant-Memory $O(1)$ Context Compression for Real-World Code and Language via Dual-Store Fast Weights, Structural Salience, and Fail-Closed Spill Boundaries

**Symbolia Systems Research**  
*Implementation & Systems Technical Report — December 2026*  
*Companion Artifacts:* [LaTeX Source (`paper.tex`)](paper.tex) · [BibTeX (`references.bib`)](references.bib) · [Figures (`../assets/`)](../assets/)

---

## Abstract

Standard Transformer serving stores an $O(L)$ Key–Value (KV) cache whose memory footprint grows linearly with context length $L$—consuming `1.0–32.0 GiB` in BF16 across `4k–128k` tokens for a standard 64-layer 35B GQA-8 model (`40–1,280 MiB` in FP8 even for a 3:1 hybrid Gated DeltaNet/GQA architecture). Yet worst-case Shannon source coding bounds govern uniform incompressible noise (`8.0 bits/byte`), whereas real-world source code and English prose occupy a low-entropy structured manifold (`1.09–2.25 bits/byte` under universal compression; `2.59–3.03 bits/byte` under a 10.7M byte-level language model) whose predictive mutual information decays to `4.0%` of prefix entropy at `32 KiB`. Across scales from `10.7M` to `35B` parameters, BF16 KV caches exhibit $10^4\times$–$10^6\times$ raw headroom over source entropy, factorizable into architecture/quantization, KV representation bloat (`4,096×`–`524,288×`), and genuine real-world manifold redundancy (`3.55×`–`7.36×` lossless, and orders of magnitude more in the lossy predictive regime).

We present **Hybrid CLS-v2**, a domain-general, constant-memory $O(1)$ context compression engine modeled on Complementary Learning Systems (CLS) and hardened through adversarial red-teaming. Designed as a universal long-context serving layer across coding agents, long-document Q&A (legal, financial, clinical, multilingual, SQL, research), 16 GB local devices, and high-assurance systems, Hybrid CLS-v2 combines four strictly $O(L)$-prefill, $O(1)$-storage stages: (1) an $O(L)$ 3-regime ambient surprisal router (`tau_noise = 5.5` bits/byte, flanking windows, and Shannon-clamped empirical rates) paired with a **Zero-Regex Minimal Domain-General Semantic Hippocampus** (`salience_mode="intrinsic"`, adding `+0.0415%` FLOPs on Stage 1's existing probabilities) plus optional pluggable structural extractors (`salience_mode="hybrid"`: `SiteTableExtractor` for code and `DocumentSalienceExtractor` for legal/financial contracts) and exact $O(L)$ BPE token-piece alignment (`piece_align`); (2) a **Neocortex** fast-weight store ($\ge 90\%$ of budget $B$) packing INT8/FP8 LoRA updates across all 7 hybrid GQA and Gated DeltaNet linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`) with mandatory FP32 MoE router preservation and an **Online-TTT Trust-Region & Synaptic Habituation Law** (length-invariant effective LR, biological shingle/loss habituation, and an exact $O(r^2(d_{\text{in}}+d_{\text{out}}))$ per-module Frobenius norm clamp $\|\frac{\alpha}{\sqrt{r}} B A\|_F \le 0.15$); (3) a **Hippocampus** episodic store ($\le 10\%$ of $B$) retaining salient spans with once-per-session INT4/INT8 KV materialization; and (4) a fixed `128 B` (`1,024`-bit) **Whole-Symbol Bloom `SPILL` Boundary** with a `50%` popcount saturation fuse (`BLOOM_SATURATED -> GLOBAL_SPILL`) that converts silent hallucination past the Shannon capacity cliff $L^*$ into explicit fail-closed $O(L)$ escalation.

In controlled blind ablations on a `10.72M`-parameter RoPE Transformer across `L ∈ {128..4096}` and `B ∈ {2..512} KiB`, Hybrid CLS strictly Pareto-dominates pure virtual-KV (`Perceiver`, `Online SVD`, `Sink+Recent+SVD`) and pure fast-weight (`TTT-LoRA`, `Delta-Rule`, `Doc-to-LoRA`) baselines on real Python code (`KL = 0.027` nats at `1,732 B`, `2,700×` compression, `18.6×` cleaner than random bytes) and English prose (`KL = 0.037` at `32 KiB`), while revealing four concrete prototype flaws that CLS-v2 mathematically eliminates. Validated zero-shot on live silicon (**single 48 GB NVIDIA L40S**, `Qwen4-35B-A3B-TableFree`, `4k → 128k` tokens), Hybrid CLS-v2 achieves: (i) **6/6 structural serving gates** with a flat **`27.19 MiB` (`28,515,492 B`) register** (`47.07×` smaller than the hybrid model's `1,280 MiB` FP8 KV and `1,205×` smaller than a `32.0 GiB` reference 35B GQA-8 BF16 KV cache), flat peak VRAM (**`35.53 GiB ± 2.5 MiB`**), flat **`176.2 ms` p50** single-step query latency, `100%` deep logic-flip (`24/24`) & buried UUID (`12/12`) span recall, `100%` noise shedding / `0%` false shedding, `0.00%` Bloom decoy FPR (`0/200`), and `0/24` silent false positives; and (ii) **5-suite end-to-end generative parity (`max_new_tokens = 24`)**, reaching **`16/16 (100.0%)`** exact generated match on RULER MK-NIAH + 3-hop tracking (`4k → 64k`, `KL = 0.0087–0.0172 nats`, `27.19 MiB` vs `1,449.0 MB` Full KV at `64k`), **`16/16 (100.0%)`** on `16k`/`32k` Legal Contracts before & after `update_diff()` amendments (`892 ms` at `32k`, `16.16×` speedup, `0` escalations), **`3/3 (100.0%)`** in **zero-regex `salience_mode="intrinsic"`** on a `16k` French + SQL document (`KL = 0.00279 nats`), **`8/8 (100.0%)`** fail-closed E2E (`75%` raw, `0` silent false passes) on `16k` Code Q&A, and **`341.3 ms`** generative query p50 vs `324.5 ms` Full KV (`0.951×`, within 5%) after our Online-TTT Trust-Region Law collapsed next-token KL by **`171×–710×`** (`0% → 100.0%` at `32k`/`64k`). We conclude with honest limitations—including the Shannon cliff $L^*$, cold prefill amortization (`1,740 tok/s`), semantic-vs-stylistic fork ties under extreme `< 12%` budgets, and shadow-mode parity checks on fine-tuned checkpoints.

---

## 1. Introduction

### 1.1 The $O(L)$ KV-Cache Wall vs. the Biological Existence Proof

Modern autoregressive Transformers [Vaswani et al., 2017] achieve constant-time per-step attention over past context by materializing a layer-wise Key–Value (KV) cache whose memory footprint grows linearly as $O(L)$ with sequence length $L$. For a standard 64-layer, 35B-parameter Grouped-Query Attention (GQA-8) model [Ainslie et al., 2023], caching BF16 keys and values consumes `256 KiB/token` (`2,097,152 bits/token`), reaching **`32.0 GiB` per session at `L = 128k`**—nearly exhausting the entire HBM capacity of a `48 GB` workstation GPU before a second concurrent repository can even be resident. Even aggressive architectural reductions such as 3:1 hybrid Gated DeltaNet + GQA attention [Yang et al., 2024] combined with FP8 KV quantization still grow strictly linearly (`32.0×` from `4k` to `128k`), reaching `1,280 MiB` per session at `128k` tokens.

Nature provides a stark physical counterexample to $O(L)$ memory scaling. The human brain operates in a strictly $O(1)$ physical volume (**`1.4 kg`, `20 W`**), processing on the order of $10^{10}$ linguistic and cognitive tokens over an 80-year lifetime with roughly $8.6 \times 10^{10}$ neurons and $10^{14}$ synapses. Using Bartol et al.'s [2015] nanoconnectomic measurement of `4.7 bits/synapse`, total raw synaptic storage capacity is approximately **`58.8 TB`**. Over $10^{10}$ lifetime tokens, a 35B Dense MHA BF16 KV cache would require **`20.97 PB` (`357×` brain capacity)**, a 35B GQA-8 BF16 KV cache would require **`2.62 PB` (`44.6×` brain capacity)**, and even a 35B Multi-Head Latent Attention (MLA-512) BF16 cache [DeepSeek-AI, 2024] would require **`0.655 PB` (`11.1×` brain capacity)**. Yet the Shannon lossless information content of $10^{10}$ English BPE tokens (`9.00 bits/token`) is only **`11.2 GB`—`5,222×` smaller than human synaptic capacity**. Biology achieves constant-memory intelligence via **Complementary Learning Systems (CLS)** [McClelland et al., 1995]: a high-capacity, slowly consolidated semantic manifold (Neocortex) paired with a compact, sparse episodic index for salient bindings (Hippocampus)—and crucially, humans *also* obey information-theoretic limits, consulting external $O(L)$ storage (files, search, paper) whenever asked to recall an arbitrary 128-bit UUID or an isolated comparison operator buried in 100,000 lines of unfamiliar code.

### 1.2 Why Worst-Case Shannon Bounds Overstate Real-World Memory by $10^4\times$–$10^6\times$

Why has $O(1)$ context compression been widely treated as theoretically hopeless? Because worst-case information theory [Shannon, 1948] analyzes uniform incompressible random streams ($H = 8.0\text{ bits/byte}$), where no query-agnostic fixed register of $B$ bytes can retain more than $B$ bytes of arbitrary payload. Real-world software repositories and natural language prose violate this worst-case assumption dramatically:

1. **Low Intrinsic Entropy:** Empirically measured on multi-megabyte standard corpora, real Rust code (`1.087 b/B`), Python code (`1.481 b/B`), and English prose (`2.251 b/B`) carry `3.55×`–`7.36×` fewer bits per byte than uniform random bytes (`8.000 b/B`), and average `~2–4 b/B` under even small causal language models.
2. **Massive KV Representation Bloat:** Storing precomputed layer-wise key/value projections inflates each raw token by **`4,096×`** (35B MLA-512 INT4) to **`524,288×`** (35B Dense MHA BF16) relative to raw token bytes—explaining why storing a tiny bounded set of raw salient token IDs (`1–4 B/tok`) is orders of magnitude denser than storing precomputed KV tensors.
3. **Sublinear Predictive Mutual Information:** Even beyond the lossless verbatim Shannon cliff $L^*_{\text{exact}}(B) = \lfloor 8B / H \rfloor$, the predictive mutual information $I(X_{1:L}; X_{L+1:L+Q})$ carried into future tokens grows sublinearly [Hilberg, 1990], decaying to just **`4.0%` (`322 B`)** of prefix entropy at `L = 32 KiB` of Python code.

### 1.3 The "Right Lesson": Separating Learned Manifolds from Exact Deterministic Primitives

Our central systems thesis—validated across both controlled toy ablations and live 35B silicon—is that **neither pure neural compression nor pure deterministic indexing suffices alone**:

- **Pure virtual-KV compressors** (`Perceiver`, `Online SVD`, `Sink+Recent+SVD`) and **pure hypernetworks** (`Doc-to-LoRA`) compress smooth prose and code style cleanly, yet collapse to **`0%` directional accuracy (`Δflip = 0.00`)** on deep single-character logic flips (`>` vs `>=`, `return True` vs `return False`).
- **Pure online fast weights** (`TTT-LoRA`) preserve deep low-surprisal logic-flip gradients (`100%` directional accuracy), yet catastrophically corrupt weights on incompressible random noise (`KL = 3.680`, `NCRS = -2.80`) and cannot perform exact multi-byte verbatim recall.
- **Pure unsupervised surprisal gating** sheds sustained random noise with `100%` precision and recall, yet suffers a provable blind spot on low-surprisal semantic flips (`return True` vs `return False` registers `z = +0.26`, yielding `0%` episodic sketch survival).

The "Right Lesson" is a **general narrow-waist separation of concerns**—applicable wherever worst-case theory overstates structured real-world complexity (whether in long-context LLM serving, agent memory, enterprise document Q&A, or program analysis):

1. Let **learned fast weights (Neocortex $\Delta W$)** compress the smooth semantic manifold and imprint low-surprisal decision gradients, strictly shielded by a **Regime-3 ambient noise gate** and bounded by an **Online-TTT Trust-Region & Synaptic Habituation Law** so long or repetitive contexts never induce weight blowup.
2. Let a **Neurosymbolic Hippocampus ($\le 10\%$ of $B$)**—exposed in two explicit, separately benchmarked modes—pin irreducible exact bindings whose KV cache is materialized **once per session**:
   - **Pure Neural (`salience_mode="intrinsic"`, zero regexes, zero AST):** selects spans purely from Stage 1's already-computed next-token probability distribution (`+0.0415%` FLOPs) via multi-scale excess surprisal, bimodal/oligomodal decision-fork geometry, and violated-expectation ratios across arbitrary languages and domains.
   - **Neurosymbolic Hybrid (`salience_mode="hybrid"`, default):** pairs that pure-neural core with optional lightweight $O(L)$ deterministic structural extractors (`SiteTableExtractor` for code; `DocumentSalienceExtractor` for structured prose/contracts, or user-supplied parsers) where explicit syntax exists.
3. Pair the register with a **calibrated `128 B` Whole-Symbol Bloom `SPILL` Boundary** that emits an explicit, fail-closed `CAPACITY_EXCEEDED` escalation signal whenever irreducible symbols exceed $L^*$, eliminating silent hallucination.

![Hybrid CLS-v2 4-Stage Architecture](../assets/fig1_architecture_cls_v2.svg)

### 1.4 Contributions

1. **Exact Information-Theoretic Accounting & 3-Way Headroom Factorization (Section 2):** We quantify exact KV bits/token across `10.7M → 35B` architectures, separate KV representation bloat from lossless manifold redundancy and lossy predictive MI, derive exact verbatim cliffs $L^*_{\text{exact}}(B)$ and Fano/Random Access Coding lower bounds, and mathematically recover the `>= 90% / <= 10%` CLS split via reverse-water-filling.
2. **Hybrid CLS-v2 4-Stage Architecture, Zero-Regex Minimal Hippocampus & Online-TTT Trust-Region Law (Section 3):** We specify the complete algorithms, exact byte accounting, FP32 MoE router guard, exact $O(L)$ BPE token-piece alignment (`piece_align`), the 3-channel zero-regex `MinimalSemanticSalienceExtractor` (`+0.0415%` FLOPs), the **Online-TTT Trust-Region & Synaptic Habituation Law** preventing long-context fast-weight collapse, once-per-session quantized KV materialization, and the whole-symbol Bloom saturation fuse.
3. **Controlled Blind Toy Pareto Ablations & Red-Team Evolution (Section 4):** Across `1,732` strictly blind evaluation records on a `10.72M` RoPE Transformer (`L ∈ {128..4096}`, `B ∈ {2..512} KiB`), we benchmark 7 $O(1)$ candidates against zero-context and exact $O(L)$ KV, uncovering and mathematically eliminating 4 concrete prototype flaws.
4. **Live Zero-Shot 35B Silicon Validation & 5-Suite End-to-End Generative Parity on 48 GB NVIDIA L40S (Section 5):** On `Qwen4-35B-A3B-TableFree`, we validate both (a) **6/6 hard structural serving gates** across `4k → 128k` (`27.19 MiB` flat register, `35.53 GiB ± 2.5 MiB` flat VRAM, `176.2 ms` p50, `100%` flip & UUID recall, `100%` noise shedding, `0.00%` decoy FPR, `0/24` silent false positives) and (b) **5-suite end-to-end generative parity** (`100.0%` RULER `4k→64k`, `100.0%` Legal Contracts `16k`/`32k` + `update_diff()` `16.16×` speedup, `100.0%` Zero-Regex French+SQL `salience_mode="intrinsic"`, `100.0%` Fail-Closed Code Q&A, `0.951×` query p50 vs Full KV), alongside a 6-domain `Qwen/Qwen2.5-0.5B` zero-regex ablation (`24/24 = 100%`) and `34` Python + `3` Rust automated tests.
5. **Honest Scaling & Universal Deployment Analysis (Section 6):** We document the Shannon cliff $L^*$, cold 1-step TTT prefill throughput (`1,740 tok/s` with habituation), `10.8×–16.2×` faster `update_diff()` incremental updates, length/reuse auto-routing, multi-session register sharding (`~650` warm sessions per L40S), consumer 16 GB laptop deployment, and shadow-mode parity testing on fine-tuned models.

---

## 2. Information-Theoretic Capacity Bounds & the Shannon Cliff $L^*$

### 2.1 Exact KV-Cache Storage Across Model Scales

For standard Multi-Head Attention (MHA) and Grouped-Query Attention (GQA) with $L_{\text{layers}}$ full-attention layers, $n_{\text{kv}}$ KV heads, head dimension $d_{\text{head}}$, and $b \in \{16, 8, 4\}$ bits per element (BF16, FP8, INT4):

$$\mathrm{KV}_{\text{MHA/GQA}}(b) = 2 \cdot L_{\text{layers}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b \quad \text{bits/token.}$$

For Multi-Head Latent Attention (MLA) [DeepSeek-AI, 2024] with joint compressed latent dimension $d_c$ and optional decoupled RoPE key dimension $d_R$:

$$\mathrm{KV}_{\text{MLA}}(b) = L_{\text{layers}} \cdot (d_c + d_R) \cdot b \quad \text{bits/token.}$$

| Model Scale & Attention | Layers / KVH / $d_{\text{head}}$ | BF16 bits/tok (Bytes/tok) | FP8 bits/tok | INT4 bits/tok | BF16 KV @ `4k` | BF16 KV @ `128k` |
|---|---:|---:|---:|---:|---:|---:|
| **Toy RoPE 10.7M** *(byte-level)* | 6L / 6KVH / 64d | `73,728` (`9.0 KiB`) | `36,864` | `18,432` | `36.00 MiB` | `1.12 GiB` |
| **GPT-2 Small 124M** *(BPE ~4 B)* | 12L / 12KVH / 64d | `294,912` (`36.0 KiB`) | `147,456` | `73,728` | `144.00 MiB` | `4.50 GiB` |
| **7B Dense MHA** | 32L / 32KVH / 128d | `4,194,304` (`512.0 KiB`) | `2,097,152` | `1,048,576` | `2.00 GiB` | `64.00 GiB` |
| **7B GQA-8** | 32L / 8KVH / 128d | `1,048,576` (`128.0 KiB`) | `524,288` | `262,144` | `512.00 MiB` | `16.00 GiB` |
| **35B Dense MHA** | 64L / 64KVH / 128d | `16,777,216` (`2.00 MiB`) | `8,388,608` | `4,194,304` | `8.00 GiB` | `256.00 GiB` |
| **35B GQA-8** *(standard ref.)* | 64L / 8KVH / 128d | `2,097,152` (`256.0 KiB`) | `1,048,576` | `524,288` | `1.00 GiB` | `32.00 GiB` |
| **35B MLA-512** *(latent only)* | 64L / $d_c=512$ | `524,288` (`64.0 KiB`) | `262,144` | `131,072` | `256.00 MiB` | `8.00 GiB` |
| **35B MLA-512 + $d_R=64$** | 64L / $512+64$ | `589,824` (`72.0 KiB`) | `294,912` | `147,456` | `288.00 MiB` | `9.00 GiB` |

*Scale-Invariance Observation:* Because our `10.7M` Toy RoPE model operates at byte granularity (`1 B/tok`, `9.0 KiB/byte`) while GPT-2 Small uses BPE (`~4 B/tok`, `36.0 KiB / 4 B = 9.0 KiB/byte`), the toy harness matches GPT-2 Small's per-byte KV representation bloat identically, while `7B–35B` models amplify representation bloat by an additional `1.8×`–`56.9×`.

### 2.2 Empirical Entropy of Code, Prose, and Uniform Noise

We measured empirical entropy rates on $\ge 1.41\text{ MiB}$ deterministic corpora using plug-in 0th-order entropy $H_0$, strictly held-out 80/20 Witten–Bell smoothed 2nd-order Markov cross-entropy $H_2^{\text{ho}}$ (eliminating finite-sample trigram plug-in bias), universal lossless compressors (`zstd -19`, `lzma -9`), and live blind cross-entropy from our trained `10.72M` byte-level RoPE Transformer (`blind_test`, zero training overlap):

| Domain (Sample Size) | $H_0$ (b/B) | $H_2^{\text{ho}}$ WB (b/B) | `zstd -19` (b/B) | **`lzma -9` $H_{\text{eff}}$ (b/B)** | BPE (~4 B/tok) bits/tok | **Toy 10.7M LM `blind_test` (b/B)** | Surprisal Ratio vs. Python LM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Real Rust Code** (`core/alloc/std`, `2.00 MiB`) | 4.872 | 2.569 | 1.0986 | **1.0868** | **4.35** | 3.8024 *(OOD)* | 1.47× |
| **Real Python Code** (`stdlib`, `2.00 MiB`) | 4.566 | 2.658 | 1.5078 | **1.4814** | **5.93** | **2.5897** (PPL 6.02) | 1.00× |
| **Real English Prose** (essays/docs, `1.41 MiB`) | 5.048 | 3.096 | 2.3042 | **2.2509** | **9.00** | **3.0326** (PPL 8.18) | 1.17× |
| **Uniform Random ASCII-95** (`PCG64`, `2.00 MiB`) | 6.570 | 6.770 | 6.6490 | **6.5699** *(exact)* | **26.28** | **8.8869** | **3.43×** |
| **Uniform Random Bytes-256** (`PCG64`, `2.00 MiB`) | 8.000 | 8.726 | 8.0002 | **8.0000** *(exact)* | **32.00** | **13.7097** | **5.29×** |

This measurement immediately reveals a **`3.7+`-bit surprisal chasm** between structured code/prose (`2.59–3.80 b/B` under the LM; `1.09–2.25 b/B` under `lzma -9`) and sustained incompressible noise (`6.57–8.00 b/B` exact; `8.89–13.71 b/B` under the LM)—providing the physical basis for our `tau_noise = 5.5` bpb ambient noise gate.

### 2.3 Three-Way Headroom Factorization (Anti-Hype Decomposition)

To avoid conflating architectural bloat with data compressibility, every total headroom ratio $\mathcal{M} = \mathrm{KV}_{\text{MHA,BF16}} / H_{\text{source}}$ factorizes into three orthogonal terms:

$$\underbrace{\frac{\mathrm{KV}_{\text{MHA,BF16}}}{H_{\text{source}}}}_{\text{Total dense headroom}} = \underbrace{\frac{\mathrm{KV}_{\text{MHA,BF16}}}{\mathrm{KV}_{\text{arch,prec}}}}_{\text{(1) Architecture / Quant}} \times \underbrace{\frac{\mathrm{KV}_{\text{arch,prec}}}{8 \cdot b_{\text{tok}}}}_{\text{(2) KV Representation Bloat}} \times \underbrace{\frac{8.0}{H_{\text{bpb}}}}_{\text{(3) Lossless Data Redundancy}}$$

where $b_{\text{tok}}$ is bytes per token (`1.0` byte-level, `4.0` BPE baseline):

| Model Scale & Precision | KV bits/tok | Eaten vs. MHA-BF16 | Repr. Bloat vs. Raw Bytes | **Rust (`1.09 b/B`)** | **Python (`1.48 b/B`)** | **English (`2.25 b/B`)** | **Rand Bytes (`8.00 b/B`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Toy RoPE 10.7M (BF16)** | `73,728` | `1.0×` | `9,216×` | **67,840×** | **49,769×** | 32,755× | `9,216×` |
| **GPT-2 Small 124M (BF16)** | `294,912` | `1.0×` | `9,216×` | **67,840×** | **49,769×** | 32,755× | `9,216×` |
| **7B Dense MHA (BF16)** | `4,194,304` | `1.0×` | `131,072×` | **964,829×** | **707,828×** | 465,847× | `131,072×` |
| **7B GQA-8 (BF16 / FP8 / INT4)** | `1.05M / 524K / 262K` | `4× / 8× / 16×` | `32,768× → 8,192×` | **241K× → 60K×** | **177K× → 44K×** | 116K× → 29K× | `32.8K× → 8.2K×` |
| **35B Dense MHA (BF16)** | `16,777,216` | `1.0×` | `524,288×` | **3.86M×** | **2.83M×** | 1.86M× | `524,288×` |
| **35B GQA-8 (BF16 / FP8 / INT4)** | `2.10M / 1.05M / 524K` | `8× / 16× / 32×` | `65,536× → 16,384×` | **482K× → 121K×** | **354K× → 88K×** | 233K× → 58K× | `65.5K× → 16.4K×` |
| **35B MLA-512 (BF16 / INT4)** | `524,288 / 131,072` | `32× / 128×` | `16,384× / 4,096×` | **121K× / 30.2K×** | **88.5K× / 22.1K×** | 58.2K× / 14.6K× | `16.4K× / 4,096×` |

**Key Insight:** Even after 35B MLA-512 + INT4 consumes `128×` of dense BF16 MHA storage, **`22,120×` headroom remains on Python**—of which `4,096×` is representation bloat over raw bytes and `5.40×` (`3.55×–7.36×` across domains) is lossless data-manifold redundancy. Pushing beyond lossless capacity requires lossy predictive compression.

### 2.4 Verbatim Shannon Cliff $L^*_{\text{exact}}(B)$, Fano/RAC Converses, and Predictive MI Decay

For any fixed register $Z = E(X_{1:L}) \in \{0, 1\}^{8B}$ of $B$ bytes encoding a stationary ergodic source of entropy rate $H_{\text{source}}$ bits/symbol, the **hard verbatim capacity cliff** is:

$$L^*_{\text{exact}}(B) = \left\lfloor \frac{8B}{H_{\text{source}}} \right\rfloor.$$

Past this cliff (overload ratio $\rho = L / L^*_{\text{exact}}(B) > 1$), three universal converses hold independent of architecture [Cover & Thomas, 2006; Nayak, 1999]:

1. **Exact-Sequence AEP Converse:** $P(\hat{X}^L = X^L) \le 2^{-(L H_{\text{source}} - 8B - o(L))}$ and $P_e(\text{seq}) \ge 1 - \frac{8B + 1}{L H_{\text{source}}}$.
2. **Per-Symbol Fano Bound:** For alphabet $\mathcal{A}$, per-symbol error $p_e$ satisfies
   $$h_2(p_e) + p_e \log_2(|\mathcal{A}| - 1) \ge H_{\text{source}}\left(1 - \frac{1}{\rho}\right).$$
3. **Random Access Coding (RAC) Logic-Flip Bound:** If a context contains $M > 8B$ independent binary semantic decisions (`>` vs `>=`, `return True` vs `return False`) and the encoder is query-agnostic at prefill time, any decoder incurs error rate
   $$\delta \ge h_2^{-1}\!\left(1 - \frac{8B}{M}\right).$$

**Phase Transition at `(B = 2 KiB, L = 4096 B)`:** Exact Toy BF16 KV fits `0` tokens (`9,216 B/tok`). Lossless Shannon cliffs sit at `15,075 B` (Rust), `11,059 B` (Python), and `7,278 B` (English)—all strictly feasible—whereas uniform random ASCII (`L^* = 2,493 B`, Fano $p_e \ge 0.265$) and random bytes (`L^* = 2,048 B`, Fano $p_e \ge 0.381$) are provably past the cliff. At `B = 256 MiB` (BPE ~4 B/tok), exact BF16 KV holds only `128` (35B MHA), `1,024` (35B GQA-8), or `4,096` (35B MLA-512) tokens, whereas Shannon lossless capacity spans **`494M` Rust / `362M` Python / `239M` English BPE tokens**.

**Why Smooth Continuation Survives Past $L^*$:** By the chain rule of mutual information and the Data Processing Inequality,

$$\mathbb{E}_X\Big[\mathrm{KL}\big(P_{\text{full}}(Y \mid X) \,\|\, P_{O(1)}(Y \mid Z)\big)\Big] = I(X; Y \mid Z) = I(X; Y) - I(Z; Y) \ge \max\big(0,\; I_{\text{pred}}(L, Q) - 8B\big).$$

Measuring conditional `lzma -9` predictive mutual information $\widehat{I}(X_{1:L}; X_{L+1:L+2048})$ directly on our corpora confirms rapid sublinear saturation:

| Domain | $L=128\text{ B}$ | $L=512\text{ B}$ | $L=2048\text{ B}$ | $L=8192\text{ B}$ | **$L=32768\text{ B}$ (% of prefix)** | Pairwise Lag MI ($\Delta=1 \to 1024$) |
|---|---:|---:|---:|---:|---:|---:|
| **Real Rust Code** | 610 b (66.8%) | 1,312 b (53.9%) | 2,177 b (37.0%) | 2,806 b (17.1%) | **3,157 b (6.1%)** | `1.437` → `0.0062` b |
| **Real Python Code** | 478 b (64.8%) | 1,014 b (54.3%) | 1,806 b (32.8%) | 2,237 b (11.8%) | **2,573 b (4.0%)** | `1.195` → `0.0169` b |
| **Real English Prose** | 484 b (50.3%) | 1,081 b (37.0%) | 2,004 b (21.7%) | 2,942 b (9.9%) | **3,800 b (3.9%)** | `1.175` → `0.0078` b |
| **Uniform Random Bytes** | 32 b (3.0%) | 32 b (0.8%) | 32 b (0.2%) | 32 b (0.1%) | **32 b (0.0%)** | `0.003` → `0.0022` b |

At `L = 32 KiB` of Python (`65,075` compressed prefix bits—`3.0×` past the `2 KiB` verbatim cliff), only **`2,573` bits (`322 B`, `4.0%`)** carry predictive information for the next `2 KiB`, fitting with `6.4×` headroom inside `2 KiB`.

### 2.5 Two-Tier Surprisal-Gated CLS Rate-Distortion & the `>= 90% / <= 10%` Split

Real code and prose form a **non-stationary 3-regime mixture**: (1) structured manifold (fraction $p_S$, entropy $H_S \approx 1.1\text{–}2.2\text{ b/B}$), (2) isolated high-surprisal symbol spikes (fraction $p_E \approx 1\text{–}3\%$, $H_E \approx 6.57\text{ b/B}$), and (3) sustained zero-MI random noise (fraction $p_N$, $H_N = 8.0\text{ b/B}$: minified bundles, cryptographic hashes, binary blobs).

- **Noise Shedding Gain:** A uniform compressor wastes fraction $\frac{p_N H_N}{p_S H_S + p_E H_E + p_N H_N}$ of budget $B$ on zero-MI noise. At $p_N = 25\%$, uniform encoding wastes **`62.8%` of all entropy bits**; shedding Regime-3 noise yields a **`2.68×` effective capacity gain** (`6.05×` at $p_N = 50\%$, where `83.5%` would otherwise be wasted).
- **Optimal Reverse-Water-Filling Partition:** Memorizing isolated unshared spikes inside dense low-rank Neocortex weights $\Delta W$ incurs an interference tax $c_{\text{interf}} \gg 1$, whereas storing them orthogonally in a sparse episodic Hippocampus costs $\approx p_E H_E$. Reverse-water-filling yields optimal Hippocampus share
  $$\frac{B_{\text{hipp}}}{B} = \frac{p_E H_E}{p_S H_S + p_E H_E} = \mathbf{8.3\%} \quad (\text{at } p_E = 2\%,\; H_S = 1.48,\; H_E = 6.57),$$
  mathematically recovering the **`>= 90%` Neocortex / `<= 10%` Hippocampus** budget partition.

---

## 3. Hybrid CLS-v2 Architecture

Hybrid CLS-v2 compresses an arbitrarily long input stream $x_{1:L}$ in strictly $O(L)$ prefill time into a strictly $O(1)$ cold register `CLSV2Register` of physical size $\le B$ (default `B = 32 MiB`), split into **Neocortex ($\ge 90\%$ of $B$)** and **Hippocampus + Spill Boundary ($\le 10\%$ of $B$)**, with cryptographic per-repository HMAC-SHA256 isolation (`repo_id_hash`, `isolation_tag`) and zero retained $O(L)$ buffers or autograd graphs.

### 3.1 Stage 1: $O(L)$ 3-Regime Ambient Surprisal Router, Polyglot AST `SiteTable`, and Exact BPE Alignment

Stage 1 processes $x_{1:L}$ in sliding chunks of length $C$ (`chunk_size = 256` CPU / `1024` L40S) with overlap $O$ (`chunk_overlap = 32`) in a single no-grad forward pass, extracting per-token model surprisal $s_t^{\text{model}} = -\log_2 p_\theta(x_t \mid x_{c:t-1})$ and an $O(1)$ pooled last-layer hidden summary $\bar{h} \in \mathbb{R}^{d_{\text{model}}}$.

#### Shannon-Clamped Empirical Rate & Flanking Ambient Estimator
To achieve `0%` false shedding on clean repositories and `100%` shedding on sustained noise—even on untrained or out-of-distribution models—we combine the causal LM rate (`model_bpb_t = s_t^{\text{model}} / \bar{b}_{\text{tok}}`) with a strictly $O(L)$ block-wise empirical rate over `512 B` windows:

$$r^{\text{emp}}_k = \min\!\left(8.0,\; \max\!\left(0.2,\; \min\!\left(\frac{8 \cdot \max(1, |\mathrm{zlib}_1(B_k)| - 11)}{|B_k|},\; H_0(B_k)\right)\right)\right).$$

Two subtle details caught during blind red-teaming are critical: (i) any trailing partial block ($|B_k| < 512$) is evaluated over the full trailing `512 B` slice so clean code tails retain LZ77 dictionary history; and (ii) clamping by exact 0th-order Shannon entropy $H_0(B_k)$ obeys Shannon's theorem ($H_\infty \le H_0$) and eliminates DEFLATE Huffman-tree framing inflation on `512 B` clean-code blocks containing an isolated UUID.

Because true source entropy rate cannot exceed either a valid lossless compressor or a calibrated causal LM, we form the effective ambient input $\tilde{r}_t = \min(\mathrm{model\_bpb}_t, r^{\text{emp}}_t)$ and compute left/right flanking means via a single $O(L)$ prefix sum with inner exclusion radius $f_{\text{in}} = 16$ and outer radius $f_{\text{out}} = 64$:

$$\mu_L(t) = \frac{1}{|I_L(t)|}\sum_{j \in [t-f_{\text{out}},\, t-f_{\text{in}})} \tilde{r}_j, \qquad \mu_R(t) = \frac{1}{|I_R(t)|}\sum_{j \in (t+f_{\text{in}},\, t+f_{\text{out}}]} \tilde{r}_j, \qquad \bar{a}_t = \min\big(\mu_L(t),\, \mu_R(t)\big).$$

Taking the minimum of the two flanks guarantees that an isolated `16–36`-byte UUID embedded in clean code sees low-entropy flanks and is **never shed**, whereas a sustained random block sees high-entropy flanks on both sides. A deterministic $O(L)$ structural noise mask also marks sustained minified lines ($\ge 300$ chars with $< 4\%$ whitespace) and sustained lockfile cryptographic hash runs ($\ge 2$ SHA-256/512/SRI lines inside a 4-line window totaling $\ge 120\text{ B}$), elevating their ambient rate to $\ge \tau_{\text{noise}} + 2.0$. With $\tau_{\text{noise}} = 5.5\text{ bpb}$ and $T_{\text{noise}} = 0.35$:

$$\mathrm{is\_noise}_t = \mathbb{I}[\bar{a}_t > \tau_{\text{noise}}], \qquad g_t = (1 - \mathrm{is\_noise}_t) \cdot \sigma\!\left(\frac{\tau_{\text{noise}} - \bar{a}_t}{T_{\text{noise}}}\right).$$

#### Sliding Window-Integral Excess Surprisal
Per-token excess surprisal is $e_t = (1 - \mathrm{is\_noise}_t)\cdot \max(0, \mathrm{eff\_bpb}_t - \bar{a}_t)$. Instead of greedy single-byte peak picking (which fails on multi-byte secrets), Stage 1 computes the $O(L)$ sliding window integral over $w = 24$ tokens via prefix sums:

$$W_t = \sum_{j = t - \lfloor w/2 \rfloor}^{t + \lceil w/2 \rceil - 1} e_j.$$

#### Zero-Regex Minimal Domain-General Semantic Hippocampus (`salience_mode="intrinsic"`) & Optional Plugins (`salience_mode="hybrid"`)
Because low-surprisal polarity flips carry disproportionate semantic weight (`return True` vs `return False` in code registers only `2.46 nats`, `z = +0.26`; similarly `"shall not"`, `"ne doit pas"`, or SQL `DENY`), Stage 1 implements a **Minimal Domain-General Semantic Hippocampus** (`MinimalSemanticSalienceExtractor`) that operates purely on Stage 1's already-computed next-token predictive probabilities $P_t = \mathrm{softmax}(z_{t-1})$ using a single `torch.topk(probs, k=4)` call (`+0.0415%` FLOPs, zero extra forward pass, **zero regular expressions, zero AST parsers, zero language lock-in**):

1. **Axis 1 — Multi-Scale Cold-Start-Safe Excess Surprisal ($W_{\text{macro}}, W_{\text{micro}}$):** Anchors excess surprisal to $b_t = \min\!\big(\bar{a}_t \cdot \bar{b}_{\text{tok}},\; \max(2.0,\; 1.5 \cdot \mathrm{median}(s_{\neg\text{noise}}) + 0.5)\big)$ so document-start headers (`CTR-8841-992B`, `FR-7721-88B`, `2026-03-15`) are never suppressed by cold-start right-flank inflation at `pos < 64`, then integrates centered $O(L)$ prefix sums at macro ($w = 24$, multi-token UUIDs/clauses) and micro ($w = 6$, compact numbers/IDs like `$250,000`, `50 mg`, `LIMIT 100`) scales with adaptive contiguous span expansion (`max_span_tokens = 40`, `max_merge_tokens = 64`).
2. **Axis 2a — Noise-Gated Bimodal / Oligomodal Decision-Fork Detector ($F_t$):** Let $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(K)}$ ($K=4$) be the top-$K$ probabilities of $P_t$ with mass concentrations $M_2 = p_{(1)} + p_{(2)}$ and $M_K = \sum_{j=1}^K p_{(j)}$:
   $$F_{\text{bi}}(P_t) = M_2^2 \cdot h_2\!\left(\frac{p_{(2)}}{M_2}\right), \qquad F_{\text{oligo}}(P_t) = M_K^3 \cdot \frac{H(P_{\text{top}K} / M_K)}{\log_2 K},$$
   $$F_t = (1 - \mathrm{is\_noise}_t) \cdot \mathbb{I}[H_t \le 3.8 \;\land\; p_{(2)} \ge 0.10] \cdot \max\!\big(F_{\text{bi}}(P_t),\; F_{\text{oligo}}(P_t)\big).$$
   This cleanly separates closed-set semantic forks (`return True/False` $\to F_t = 0.89$; `>=, >, <=, <` $\to F_t = 0.88$) from predictable boilerplate ($F_t = 0.00$), diffuse open-class prose ($F_t = 0.00$), and uniform noise ($F_t = 0.00$).
3. **Axis 2b — Violated-Expectation Ratio ($R_t$):** Dual to $F_t$: when in-context induction heads over-fit a repeating template ($H_t \approx 0.01$, $F_t \approx 0$) and a single-token flip contradicts it ($s_t = 12.4\text{ bits}$),
   $$R_t = (1 - \mathrm{is\_noise}_t) \cdot \frac{\max(s_t - 4.0,\; 0)}{\max(H_t,\; 0.25)}$$
   spikes by `10×–100×` while diffuse prose stays near `1.0`. (Two alternative candidates—output-embedding cosine divergence `1 - cos(e_1, e_2)` and per-token embedding gradient norms `||dL/dh_t||_2`—were empirically tested and rejected on `Qwen2.5-0.5B`: distributional antonyms have higher cosine similarity than punctuation, and gradient norms exceed the `< 1%` FLOPs budget by `> 300×`.)

**General Recipe for Any Domain (`salience_mode`):**
- **Out-of-the-box (`salience_mode="intrinsic"`):** Zero regexes, zero AST parsers, zero language keywords—works immediately across arbitrary programming languages, natural languages (English, French, German), SQL/IAM policies, clinical notes, and novel schemas.
- **Optional deterministic tie-breaker (`salience_mode="hybrid"`, default):** Composes `MinimalSemanticSalienceExtractor` with any optional ~15-line `SiteRecord` plugin for exact Stage-4 whole-symbol Bloom keys and extreme `< 12%` budget tie-breaking on high-stakes schemas. We ship two built-in reference plugins: `SiteTableExtractor` (Python AST + polyglot lexical pass for Python, Rust, TypeScript, JavaScript, Go, and lockfiles) and `DocumentSalienceExtractor` (exact IDs, dates, monetary/numeric caps, and negation/obligation clauses in legal/financial prose).

Under BPE tokenizers, proportional scaling `char_idx * L / len(text)` drifts by tens of tokens in large `128k` repositories because whitespace and indentation tokenize unevenly. When a fast tokenizer's `offset_mapping` is unavailable (e.g., slow or custom SentencePiece/BPE wrappers), CLS-v2 executes a universal $O(L)$ **token-piece alignment pass (`piece_align`)** that decodes each token ID through a memoized piece cache (buffering split multi-byte UTF-8 sequences containing `\ufffd` until complete), aligns each piece against the source cursor in $O(1)$ amortized time, and maps character spans `[char_start, char_end)` to exact token spans `[t_0, t_1)` via $O(\log L)$ binary search (`bisect_right` / `bisect_left`) with $\pm 1$-token boundary padding.

### 3.2 Stage 2: Neocortex Fast Weights ($\ge 90\%$ of $B$), FP32 MoE Router Guard & Online-TTT Trust-Region Law

Stage 2 allocates $B_{\text{neo}} = B - \lfloor 0.10 B \rfloor$ bytes to packed low-rank weight updates $\Delta W = \frac{\alpha}{\sqrt{r}} B_m A_m$ across all 7 verified hybrid attention/state-space target linear projections:

$$\mathcal{T}_{\text{hybrid}} = \big\{\underbrace{\texttt{q\_proj},\; \texttt{k\_proj},\; \texttt{v\_proj},\; \texttt{o\_proj}}_{\text{Full GQA layers}},\; \underbrace{\texttt{in\_proj\_qkv},\; \texttt{in\_proj\_z},\; \texttt{out\_proj}}_{\text{Gated DeltaNet layers}}\big\}.$$

1. **Exact Budget Planner:** `plan_neocortex_budget` inspects all linear layers matching $\mathcal{T}_{\text{hybrid}}$ (ordered deepest-first so tight budgets prioritize layers closest to `lm_head`) and selects the maximum rank $r \in \{1, \dots, 32\}$ whose packed INT8/FP8 footprint plus two FP32 scales per target satisfies
   $$\mathrm{Bytes}_{\text{neo}}(r) = \sum_{m \in \mathcal{T}} \big(r(d_{\text{in}}^{(m)} + d_{\text{out}}^{(m)}) + 8\big) \le B_{\text{neo}} - 128.$$
   On `Qwen4-35B-A3B` (`130` target modules = `10` GQA layers $\times 4$ + `30` Gated DeltaNet layers $\times 3$) at `B = 32 MiB`, this allocates **`28,509,200 B` (`27.19 MiB`)** deterministically.
2. **Mandatory FP32 MoE Router Discipline (`enforce_fp32_routers`):** Sparse Mixture-of-Experts models suffer expert routing collapse when router gates run in BF16/FP16 during online adaptation. CLS-v2 promotes every `gate`/`router` master weight (and bias) to `float32` and wraps its `forward` pass with `torch.autocast(..., enabled=False)` and `x.float()`, re-asserting FP32 invariants idempotently before prefill and materialization (`40/40` routers guarded on `Qwen4-35B-A3B`).
3. **The Online-TTT Trust-Region & Synaptic Habituation Law:** A critical systems failure surfaced during live 35B long-context generative evaluation (`32k–64k` RULER and `16k–32k` repetitive legal contracts): running unscaled sequential AdamW steps at fixed `lr = 3e-3` causes $\|\Delta W\|_F$ to grow with context length $L$, overwriting base instruction-following and EOS generation into repetitive boilerplate parroting (`KL = 2.94–11.56 nats`, `0%` accuracy, `2,132 ms` runaway decode) *even when the Hippocampus retained 100% of target spans*. Furthermore, AdamW's normalized update $m / \sqrt{v}$ is scale-invariant to loss rescaling, so simply down-weighting token loss cannot prevent drift on repetitive boilerplate. CLS-v2 eliminates this failure mode mathematically via three coupled controls:
   - **Length-Invariant Effective Plasticity Budget ($O(1)$ total update energy):** Pre-counts non-noise active chunks $N_{\text{active}}$ in $O(L/C)$ and scales the optimizer learning rate inversely:
     $$\eta_{\text{eff}} = \eta_0 \cdot \min\!\left(1.0,\; \frac{c_{\text{ref}}}{\max(1,\, N_{\text{active}})}\right), \qquad c_{\text{ref}} = 4.0.$$
   - **Biological Synaptic Habituation:** Maintains an ephemeral bounded 8-token shingle set (`max_seen = 4096`, `0 B` stored in register) to compute chunk novelty $\nu_c \in [0, 1]$: repeated boilerplate chunks ($\nu_c < 0.08$ for $c > 0$) or already-memorized chunks ($\bar{\mathcal{L}}_c < 0.35$) are skipped completely (zero backward pass), predictable tokens are damped by $h_t = \sigma((\mathrm{CE}_t - 0.55)/0.25)$, and AdamW's step learning rate is directly modulated by $\eta_c = \eta_{\text{eff}} \cdot \mathrm{clip}((\bar{\mathcal{L}}_c - 0.35)/1.15,\, 0.05,\, 1.0) \cdot \max(0.08, \nu_c)$—bypassing AdamW's scale invariance.
   - **Exact $O(r^2(d_{\text{in}} + d_{\text{out}}))$ Per-Module Frobenius Trust-Region Clamp:** After every TTT step and immediately before INT8 packing (covering both `prefill()` and repeated `update_diff()` commits), each target module's effective update norm is evaluated via Gram trace *without ever materializing the $d_{\text{out}} \times d_{\text{in}}$ matrix*:
     $$\left\|\frac{\alpha}{\sqrt{r}} B_m A_m\right\|_F = \frac{\alpha}{\sqrt{r}} \sqrt{\operatorname{tr}\!\big((A_m A_m^\top)(B_m^\top B_m)\big)} \le \tau_F \qquad (\tau_F = 0.15).$$
     Whenever a module exceeds $\tau_F$, $(A_m, B_m)$ are rescaled symmetrically by $\sqrt{\tau_F / \|\Delta W_m\|_F}$. On live 35B silicon (Section 5.3), this law collapses next-token KL by **`171×–710×`**, restores **`0% → 100.0%`** exact generative accuracy at `32k`/`64k`, cuts query p50 **`6.25×`** (`2,132 → 341.3 ms`), and lifts prefill throughput **`+22%`** (`1,429 → 1,740 tok/s`).
   - **Noise Immunity & Incremental Diffs:** If $\frac{1}{L}\sum_t g_t < 0.02$, Stage 2 emits an exact zero $\Delta W$ (`is_zero = True`); chunks with $\bar{g}_c < 0.05$ are skipped outright. For `update_diff()`, adapters warm-start from the existing register with EMA retention decay ($\gamma = 0.96$) and obey the exact same trust-region cap across unlimited commits. Final adapters are symmetrically quantized per matrix to INT8 (`scale = max(|T|) / 127`) and stored as detached, contiguous CPU tensors.

### 3.3 Stage 3: Hippocampus Bounded Episodic Store ($\le 10\%$ of $B$) & Once-per-Session KV Materialization

Stage 3 enforces the hard invariant $\mathrm{Bytes}_{\text{hipp}} + \mathrm{Bytes}_{\text{spill}} \le \lfloor 0.10 B \rfloor$. After reserving `bloom_bytes + 20` bytes for the spill boundary and `valid_len` counter, the cold register holds up to $N_{\text{cap}} = \min(\lfloor B_{\text{avail}} / w_{\text{tok}} \rfloor, 1536)$ compact token IDs ($w_{\text{tok}} = 1\text{ B}$ for byte vocabularies, $4\text{ B}$ for BPE vocabularies):

- **Span Selection:** Reserves `tail_fraction = 0.20` of $N_{\text{cap}}$ for the non-noise recency tail, then greedily selects up to `max_episodic_spans = 24` highest-scoring non-overlapping spans from the merged `SiteTable` + window-integral candidate list, assembling selected spans in chronological order separated by a delimiter token followed by the recency tail.
- **Once-per-Session Materialization (`materialize_session`):** Eliminating the toy prototype's `47.5 ms` per-query raw-token replay tax, `materialize_session` unpacks Neocortex $\Delta W$ once to the target device dtype (`bfloat16` on CUDA) and runs **exactly one** forward pass over the active Hippocampus tokens to produce an immutable `SessionKVCache`:
  - For standard list-of-`(K, V)` caches, keys and values are symmetrically quantized per row along the head dimension to **INT4** (nibble-packed signed `[-7, +7]`, 2 elements/byte + FP32 scale) or **INT8**.
  - For hybrid Hugging Face `Cache`/`HybridCache` objects (e.g., `Qwen4` GQA + recurrent Gated DeltaNet states), CLS-v2 snapshots an immutable detached deep clone and hands each `query()` a fresh isolated clone (`hippocampus_prefill_calls == 1` across all queries in the session).

### 3.4 Stage 4: 128 B Whole-Symbol Bloom `SPILL` Boundary & Saturation Fuse

Every candidate span evicted by Stage 3's capacity ceiling is tested for irreducibility (`kind ∈ {secret_assignment, auth_guard, constant}`, `is_critical`, or `excess_bits >= 48.0`). Each distinct evicted irreducible symbol $s$ is canonicalized and inserted **once as a whole symbol** (never overlapping byte n-grams!) into a fixed `bloom_bytes = 128 B` (`m = 1,024` bits) Bloom filter [Bloom, 1970] using Kirsch–Mitzenmacher double hashing [Kirsch & Mitzenmacher, 2008] over a 16-byte BLAKE2b digest ($k = 4$ hash probes):

$$h_i(s) = \big(h_1(s) + i \cdot ((h_2(s) \mid 1) \bmod m)\big) \bmod m, \qquad i \in \{0, 1, 2, 3\}.$$

Alongside the `128 B` bitset, `WholeSymbolSpillBoundary` stores `16 B` (`float32[4]`) of scalar telemetry (`evicted_symbol_count`, `excess_dropped_bits`, `noise_shed_ratio`, `bloom_saturated_fuse`), totaling exactly **`144 B`**. If the Bloom popcount fill ratio exceeds `50%` (`> 512/1024` bits), the 1-bit saturation fuse latches (`BLOOM_SATURATED -> GLOBAL_SPILL`). At query time, `evaluate(query_symbols)` deterministically outputs one of three states:

- **`CAPACITY_EXCEEDED` (`should_escalate_to_ol = True`):** If `bloom_saturated` is set, any queried symbol hits the Bloom filter, or `excess_dropped_bits >= 48.0`. Callers fail closed to exact $O(L)$ retrieval/verification.
- **`NOISE_SHED` (`should_escalate_to_ol = False`):** If `noise_shed_ratio >= 0.80` and `evicted_symbol_count == 0`.
- **`WITHIN_CAPACITY` (`should_escalate_to_ol = False`):** All irreducible symbols fit within $L^*$; the query proceeds directly on the $O(1)$ materialized session.

### 3.5 Exact Algorithms (`PREFILL`, `MATERIALIZE_SESSION`, `QUERY`, `WHOLE_SYMBOL_SPILL`)

```text
ALGORITHM 1: PREFILL(model, token_ids[1..L], source_text, site_table, repo_id, offset_mapping, cfg)
  1.  IF cfg.fp32_router_guard: enforce_fp32_routers(model)
  2.  # Stage 1: Single O(L) chunked forward pass
  3.  Compute per-token surprisal s[1..L] and pooled hidden summary h_bar via chunked forward (C, overlap)
  4.  Compute emp_bpb[1..L] over 512B blocks with trailing-window fix & Shannon clamp min(zlib_bpb, H0)
  5.  eff_amb <- min(s / bytes_per_tok, emp_bpb);  compute flanking ambient a_bar via O(L) prefix sums
  6.  Boost a_bar >= tau_noise + 2.0 on structural noise mask (minified JS, sustained lockfile SHA runs)
  7.  is_noise <- (a_bar > tau_noise);  g <- (1 - is_noise) * sigmoid((tau_noise - a_bar) / T_noise)
  8.  intrinsic_cands <- MinimalSemanticSalienceExtractor(probs, s, H, a_bar, is_noise)  # +0.04% FLOPs, 0 regex!
  9.  IF cfg.salience_mode == "intrinsic": candidates <- intrinsic_cands
 10.  ELSE: candidates <- merge(intrinsic_cands, OptionalPluginSpans(source_text, site_table, piece_align))
 11.  # Stage 2: Neocortex Fast Weights (>= 90% B) + Trust-Region & Synaptic Habituation Law
 12.  plan <- plan_neocortex_budget(model, B - floor(0.10*B), 7 hybrid LoRA targets, max_rank=32)
 13.  IF mean(g) < 0.02: packed_neo <- ZeroPackedNeocortex(plan)  # 100% Regime-3 noise immunity
 14.  ELSE:
 15.      DeltaW <- AmortizedHypernetInit(plan, h_bar);  eff_lr <- lr0 * min(1, 4 / max(1, n_active_chunks))
 16.      FOR chunk c in chunks(token_ids, C):
 17.          IF mean(g[c]) < 0.05 OR (c > 0 AND shingle_novelty(c) < 0.08): CONTINUE  # noise/habituation skip
 18.          IF chunk_nll(c) < 0.35: CONTINUE;  step_lr <- eff_lr * loss_gate(c) * novelty_scale(c)
 19.          1-step AdamW on habituated CE loss (grad_clip=1.0) -> Gram-trace clamp ||scale*(B@A)||_F <= 0.15
 20.      packed_neo <- QuantizeINT8(clamp_trust_region(DeltaW, 0.97 * 0.15), plan)
 20.  # Stage 3 & Stage 4: Hippocampus (<= 10% B) + WholeSymbolSpillBoundary (144 B)
 21.  Reserve tail_idx (20% non-noise recency tail); greedily pick <= 24 non-overlapping spans from candidates
 22.  spill <- WholeSymbolSpillBoundary(128B, k=4, sat_thresh=0.50); spill.noise_shed_ratio <- mean(is_noise)
 23.  FOR evicted cand in unselected(candidates):
 24.      IF cand.is_irreducible: WHOLE_SYMBOL_SPILL_ADD(spill, cand.symbol, cand.excess_bits)
 25.  packed_hip <- PackTokens(sort_chrono(selected_spans) + sep + tail_idx, spill)
 26.  ASSERT bytes(packed_hip) <= floor(0.10*B) AND bytes(packed_neo) + bytes(packed_hip) <= B
 27.  Sign (repo_id_hash, packed_neo, packed_hip) with HMAC-SHA256 -> RETURN CLSV2Register

ALGORITHM 2: MATERIALIZE_SESSION(model, register, device)
  1.  IF register.config.fp32_router_guard: enforce_fp32_routers(model)
  2.  adapters <- register.neocortex.unpack(device, dtype=(bf16 if cuda else fp32))
  3.  WITH apply_forward_hooks(model, adapters):
  4.      (_, past_kv) <- model_forward(model, register.hippocampus.active_tokens(), use_cache=True)
  5.      session_kv <- quantize_or_snapshot_kv(past_kv, bits=register.config.kv_quant_bits)
  6.  RETURN CLSV2Session(register, adapters, session_kv, hippocampus_prefill_calls=1)

ALGORITHM 3: QUERY(model, session, query_ids[1..Q], query_symbols)
  1.  spill <- WHOLE_SYMBOL_SPILL_EVAL(session.register.spill_boundary, query_symbols)
  2.  past_kv <- session.hippocampus_kv.materialize_for_query(device)  # ZERO raw-token replay!
  3.  WITH apply_forward_hooks(model, session.neocortex_adapters):
  4.      logits <- model_forward(model, query_ids, past_kv=past_kv, pos_offset=session.hippocampus_token_count)
  5.  RETURN CLSV2QueryResult(logits, spill, used_session_kv_cache=(past_kv != None))

ALGORITHM 4: WHOLE_SYMBOL_SPILL_EVAL(spill, query_symbols)
  1.  matched <- [s for s in query_symbols if all(bit(h_i(norm(s))) == 1 for i in 0..k-1)]
  2.  IF spill.popcount / m > 0.50 OR spill.bloom_saturated_fuse == 1:
  3.      RETURN SpillDecision(status=CAPACITY_EXCEEDED, should_escalate_to_ol=True, bloom_saturated=True)
  4.  IF len(matched) > 0 OR spill.excess_dropped_bits >= 48.0:
  5.      RETURN SpillDecision(status=CAPACITY_EXCEEDED, should_escalate_to_ol=True, evicted_symbol_hit=(len(matched)>0))
  6.  IF spill.noise_shed_ratio >= 0.80 AND spill.evicted_symbol_count == 0:
  7.      RETURN SpillDecision(status=NOISE_SHED, should_escalate_to_ol=False)
  8.  RETURN SpillDecision(status=WITHIN_CAPACITY, should_escalate_to_ol=False)
```

---

## 4. Controlled Toy-Model Pareto Ablations & Red-Team Evolution

Before scaling to 35B parameters, we ran a controlled, 100% blind ablation study on a `10,720,128`-parameter byte-level `ToyRoPETransformer` (`6L/6H/64d`, $d_{\text{model}} = 384$, $d_{\text{ff}} = 1536$, RoPE $\theta = 100{,}000$; exact BF16 full KV = `9,216 B/tok`, reaching `4.72 MB` at `L = 512` and `37.75 MB` at `L = 4096`). Corpus splits had strictly `0` path and `0` SHA-256 overlaps across `train` / `val` / `blind_test` (`code`: `1,197 / 256 / 256` files; `prose`: `18 / 4 / 4` files), and all 7 $O(1)$ candidates were evaluated strictly on `blind_test` (`1,732` blind records) by an independent red-team harness checking memory constancy (`untyped_storage()`), autograd/slice/side-channel leaks, FLOPs scaling $\alpha_{\text{FLOPs}}$, and 5 stress tests (`ST1–ST5`).

![Real-World Manifold vs Uniform Noise Pareto Frontier](../assets/fig3_toy_pareto_real_vs_random.svg)

### 4.1 Master Blind Audit Scorecard (`L ∈ {128..4096}`, `B = 32 KiB`)

| Method | Family | `O(1)` Storage (`B=32KB`, `L=128..4096`) | `@4096` Prefill / Eval ms (`α_FLOPs`) | ST1 `L=512` Code KL / NCRS | ST1 `L=512` Prose KL / NCRS | ST1 `L=2048` Random KL | ST2 `L=2048` Secret KL / Surv | ST3 `L=2048` 1-Char Flip Δ / DirAcc | ST4 `L=2048` Hop KL |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Z_zero_context`** | Lower bound | `0 B` (flat) | `0.05` / `8.3` | `0.087 / +0.00` | `0.151 / +0.00` | `0.959` | `0.322 / 0%` | `+0.00 / 0%` | `0.195` |
| **`C_exact_full_kv`** | Exact $O(L)$ | `1.18 → 37.75 MB` (`32×`) | `496.6` / `45.1` (`1.38`) | `0.000 / +1.00` | `0.000 / +1.00` | `0.000` | `0.000 / 100%` | `+0.54 / 50%` | `0.000` |
| **`A_perceiver_gist_kv`** | Virtual KV | `32,640 B` (+`6.60 MB` params) | **`483.5` / `7.9`** (`1.00`) | `0.056 / +0.35` | `0.087 / +0.42` | `0.901` | `0.238 / —` | `+0.00 / 0%` | `0.130` |
| **`B1_online_svd_kv`** | Virtual KV | `31,824 B` (`0 B` params) | `1260.5` / `10.3` (`1.00`) | `0.084 / +0.03` | `0.093 / +0.38` | `0.956` | `0.311 / —` | `+0.00 / 0%` | `0.175` |
| **`B2_sink_recent_svd_kv`** | Virtual KV | `31,824 B` (`0 B` params) | `1237.2` / `11.0` (`1.00`) | `0.058 / +0.34` | `0.081 / +0.46` | `0.961` | `0.265 / —` | `-0.00 / 25%` | `0.154` |
| **`D1_ttt_lora`** | Fast Weights | `32,304 B` (`0 B` params) | `1172.6` / `8.3` (`1.00`) | `0.087 / +0.00` | `0.151 / +0.00` | **`3.680` (BLOWUP)** | `0.333 / —` | **`+0.12 / 100%`** (`+0.41` @512K) | `0.195` |
| **`D2_delta_rule`** | Fast Weights | `32,304 B` (`0 B` params) | `883.8` / `10.8` (`1.00`) | `0.078 / +0.11` | `0.137 / +0.09` | `0.712` | `0.302 / —` | `-0.01 / 0%` | `0.182` |
| **`E_doc_to_lora`** | Hypernet $\Delta W$ | `16,384 B`\* (`1.18 MB` eval $\Delta W$) | **`452.6`** / `10.8` (`1.00`) | `0.066 / +0.24` | `0.105 / +0.31` | **`1.934` (BLOWUP)** | `0.210 / —` | `+0.00 / 0%` | `0.147` |
| **`F_hybrid_cls`** *(proto)* | **Hybrid CLS** | `28,160 B` (Hippo `1.27% <= 10%`) | `1869.1` / `47.5` (`1.01`) | **`0.017 / +0.80`** | **`0.037 / +0.75`** | **`0.959` (IMMUNE)** | **`0.135 / 0%`** (`50%` on 2c) | **`+0.10 / 88%`** (`T/F +0.38`) | **`0.089`** |

*\*Mandatory Integrity Disclosures:* Every $O(1)$ method passed strict storage constancy (`growth = 1.00`), zero slice/autograd/module leaks, `0.00e+00` side-channel error, and strictly linear prefill FLOPs ($\alpha_{\text{FLOPs}} = 1.00\text{–}1.01$ vs. `1.38` for quadratic full attention). However, `E_doc_to_lora` expands its `16,384 B` stored latent $z$ into `1.18 MB` of FP16 $\Delta W(z)$ at eval (`72×` runtime expansion, plus `5.28 MB` shared hypernet params).

### 4.2 In-Distribution Budget Sweep (`L = 512`, Full BF16 KV = `4.72 MB`)

Values report blind `KL(P_full || P_O1)` in nats and `(NCRS = 1 - KL_O1 / KL_empty)`:

| Method | Domain | `B = 2 KB` (`~2,700×`) | `B = 8 KB` (`~600×`) | `B = 32 KB` (`~148×`) | `B = 128 KB` (`~37×`) | `B = 512 KB` (`~9×`) |
|---|---|---:|---:|---:|---:|---:|
| `Z_zero_context` | `code` / `prose` / `random` | `0.087 / 0.151 / 0.501` | — | — | — | — |
| `A_perceiver_gist_kv` | `code` | `0.063 (+0.28)` | `0.059 (+0.33)` | `0.056 (+0.35)` | `0.059 (+0.32)` | `0.059 (+0.32)` |
| `B2_sink_recent_svd_kv` | `code` | `0.086 (+0.02)` | `0.094 (-0.08)` | `0.058 (+0.34)` | `0.029 (+0.67)` | `0.019 (+0.78)` |
| `E_doc_to_lora` | `code` / `random` | `0.075 (+0.14)` / `1.594` | `0.066 (+0.24)` / `1.505` | `0.066 (+0.24)` / `1.573` | `0.066` / `1.573` | `0.066` / `1.573` |
| **`F_hybrid_cls`** | **`code`** | **`0.027 (+0.69)`** | **`0.023 (+0.74)`** | **`0.017 (+0.80)`** | **`0.0004 (+0.995)`**\* | **`0.0011 (+0.987)`**\* |
| **`F_hybrid_cls`** | **`prose`** | **`0.057 (+0.62)`** | **`0.052 (+0.65)`** | **`0.037 (+0.75)`** | **`0.025 (+0.83)`**\* | **`0.025 (+0.83)`**\* |
| **`F_hybrid_cls`** | **`random`** | `0.501 (0.00)` | `0.501 (0.00)` | `0.501 (0.00)` | `0.501 (0.00)` | `0.501 (0.00)` |

*\*At `L = 512, B >= 128 KB`, `F_hybrid_cls`'s `512 B` `uint8` Hippocampus fits 100% of the prefix verbatim.*

**Three Decisive Empirical Discoveries:**
1. **Real-World Manifold Separation (`18.6×`):** At `B = 2 KB` (`1,732 B`, `2,700×` compression), `F_hybrid_cls` reaches `KL = 0.027` (`NCRS = +0.69`) on blind Python code and `0.057` (`+0.62`) on prose versus `0.501` (`0.00`) on uniform random bytes—`18.6×` cleaner on real code than random noise, and `2.3×–3.2×` cleaner than `Perceiver` (`0.063`) and `Sink+Recent+SVD` (`0.086`). Note that at `L >= 2048` (past the toy model's `seq_len = 256/512` training window), exact full KV suffers RoPE drift (`val` `PPL_full` degrades from `3.31` at `L=512` to `10.74` at `L=4096`), causing compact registers (`F`, `B2`) to achieve strictly lower perplexity than full KV (`dPPL = -2.58` to `-3.64`).
2. **Noise Shedding Prevents Weight Collapse:** Without Regime-3 noise shedding, pure fast weights (`D1`: `KL = 3.680`; `E`: `KL = 1.934`) catastrophically explode on `L = 2048` random noise. On `noise_flooded_secret` (30% spliced random block), disabling Method `F`'s noise gate (`F_no_noise_shed`) degrades target-span KL by **`+65%`** (`0.1214 → 0.2006`), whereas active noise shedding achieves `100%` noise shedding and `0%` false shedding.
3. **Shock Discovery on Deep 1-Char Logic Flips (ST3):** All pure virtual-KV (`A`, `B1`), Delta-Rule (`D2`), and Hypernetwork (`E`) methods collapsed to **`Δflip = 0.00` (`0%` directional accuracy)** at `L = 2048`. Only online gradient fast weights—**`D1_ttt_lora` (`100%` dir-acc, `Δflip = +0.12 → +0.41` at 512 KB)** and **`F_hybrid_cls` via its TTT Neocortex (`88%` dir-acc, `true_vs_false = +0.38` despite `0%` Hippocampus sketch survival)**—preserved deep low-surprisal single-character logic flips. Even when `return True` vs `return False` has near-zero excess scalar surprisal (`z = +0.26`), the **gradient vector** $\nabla_W \log p(\texttt{True} \mid c)$ points opposite to $\nabla_W \log p(\texttt{False} \mid c)$, imprinting branch polarity directly into $\Delta W$.

### 4.3 Four Prototype Flaws Busted by Blind Red-Teaming & Eliminated in CLS-v2

| # | Prototype Flaw Exposed by Blind Audit | Quantitative Failure Mode | Mathematical Elimination in Hybrid CLS-v2 | Verified Post-Fix Result |
|---|---|---|---|---|
| **1** | **Greedy Single-Byte Spike Picker** | **`0.00%`** buried UUID & signature recall at `L >= 2048` (1-byte syntax outliers at `10–14 b/B` outscored 16-byte hex secrets at `6.78 b/B` mean) | Sliding `24`-token **window-integral excess surprisal** + deterministic polyglot AST **`SiteTable`** + exact $O(L)$ BPE **`piece_align`** | **`100.0%`** buried UUID (`12/12` L40S; `24/24` CPU blind) & **`100.0%`** 1-char flip recall (`24/24` L40S) |
| **2** | **128-Bit 5-Gram Bloom Saturation** | **`128/128` bits (`100%` decoy FPR)** on clean code at `L >= 2048` (`> 500` overlapping 5-grams); `dropped_bits` indistinguishable (`3,227 b` clean vs `3,231 b` 25-secret flood) | **`128 B` (`1,024`-bit) whole-symbol BLAKE2b Bloom** (1 insertion per evicted irreducible symbol, never n-grams) + excess-above-manifold bits + `> 50%` **`BLOOM_SATURATED -> GLOBAL_SPILL`** fuse | **`0.00%` (`0/200`)** decoy FPR on clean `128k` repo; `100%` evicted catch; `0.9961` overload fuse trip |
| **3** | **Per-Query Raw-Token Replay Tax** | **`47.54 ms`** eval latency (`5.7×` slower than `D1`'s `8.34 ms`, slower than full KV's `45.14 ms`) from re-prefilling `384–512` raw Hippocampus tokens on every query | **Once-per-session `materialize_session()`** computing immutable INT4/INT8 quantized or snapshotted `SessionKVCache` reused across every query | **`1` Hippocampus prefill/session**; flat **`176.2 ms` p50** on 35B L40S (`1.95–2.04 ms` CPU, `1.04×` ratio across 10 hits) |
| **4** | **DEFLATE Framing & Short-Tail Inflation** | `512 B` clean-code + UUID block scored `zlib_bpb = 5.56 > 5.5` despite `H0 = 5.14 < 5.5`; trailing `< 512 B` code tails lacked LZ77 dictionary history, causing false shedding | Full trailing `512 B` window evaluation + unconditional **Shannon clamp** `emp_bpb = min(zlib_bpb, H0)` + `min(model_bpb, emp_bpb)` | **`0.0%`** false shedding on clean repos; **`100.0%`** pure noise shedding (`49.8%` on 50% minified JS + SHA-256 flood) |

---

## 5. Live Zero-Shot 35B Silicon Validation (48 GB NVIDIA L40S)

We validated Hybrid CLS-v2 zero-shot on a single **48 GB NVIDIA L40S GPU** (`torch 2.16.0+cu132`) running off-the-shelf **`gr0010/Qwen4-35B-A3B-TableFree`** (revision `da45ea60c49a25fa8c31a6642eba17f201ae9544`, 4-bit quantized base weights, BF16 compute autocast, `enable_thinking=False`) with `budget_bytes = 32 MiB` (`33,554,432 B`), `chunk_size = 1024`, `chunk_overlap = 32`, `ttt_steps = 1`, `window_span_bytes = 24`, `tau_noise_bpb = 5.5`, `bloom_bytes = 128`, and exact $O(L)$ BPE token-piece alignment (`piece_align`).

Across `L ∈ {4096, 16384, 65536, 131072}` tokens, the benchmark constructs realistic multi-file Python and Rust repositories with planted 1-character logic flips (`>=` vs `>`, `return False` vs `return True`, `==` vs `!=` across auth rate-limiting, admin MFA guards, and FIPS 203 `ML-KEM-768` policy checks) and buried 16-byte UUIDs at `{10%, 50%, 90%}` depths, alongside pure sustained-noise, `200`-key unseen decoy Bloom, and `40`-secret overload `SPILL` probes.

![Live 48 GB L40S O(1) Memory Flatline and Latency Scaling](../assets/fig2_vram_and_register_o1_scaling.svg)

### 5.1 Live `4k → 16k → 64k → 128k` Silicon Sweep (`Qwen4-35B-A3B-TableFree`)

To prevent any ambiguity between hybrid and dense attention baselines, we report compression ratios separately against **(a) `Qwen4-35B-A3B`'s own 10-GQA-layer FP8 KV cache** (`40 MiB → 1,280 MiB`) and **(b) a standard 64-layer 35B GQA-8 BF16 KV cache** (`1.0 GiB → 32.0 GiB`):

| Context `L` | CLS-v2 Register (Exact Bytes) | Hippocampus `%` of `B` | Model 10-GQA FP8 KV | Ref 35B GQA-8 BF16 KV | Compression (vs. Model FP8 / vs. Ref 35B BF16)\* | Peak L40S VRAM | Prefill (1-step TTT) | Mat ms | Query p50 | 1-Char Flip Recall | Buried UUID Recall | Spill Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **4,096** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `40.00 MiB` | `1.0 GiB` | `1.47×` / `37.7×` | `35.53 GiB` | `121.1 s` *(cold JIT)* | `1,198.4 ms` | **`175.91 ms`** | **`100.0%` (`6/6`)** | **`100.0%` (`3/3`)** | `WITHIN_CAPACITY` |
| **16,384** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `160.00 MiB` | `4.0 GiB` | `5.88×` / `150.6×` | `35.53 GiB` | `11.35 s` (`1,444 tok/s`) | `260.96 ms` | **`177.12 ms`** | **`100.0%` (`6/6`)** | **`100.0%` (`3/3`)** | `WITHIN_CAPACITY` |
| **65,536** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `640.00 MiB` | `16.0 GiB` | `23.53×` / `602.5×` | `35.53 GiB` | `45.54 s` (`1,439 tok/s`) | `258.59 ms` | **`174.13 ms`** | **`100.0%` (`6/6`)** | **`100.0%` (`3/3`)** | `WITHIN_CAPACITY` |
| **131,072** | `27.19 MiB` (`28,515,492 B`) | `0.0188%` (`6,292 B`) | `1,280.00 MiB` | `32.0 GiB` | **`47.07×` / `1,205×`** | **`35.53 GiB`** (`±2.5 MiB`) | `88.00 s` (`1,489 tok/s`) | `261.15 ms` | **`176.52 ms`** | **`100.0%` (`6/6`)** | **`100.0%` (`3/3`)** | `WITHIN_CAPACITY` |

*\*All compression ratios divide uniformly by the actual `27.19 MiB` (`28,515,492 B`) CLS-v2 register (`37.7× / 150.6× / 602.5× / 1,205×` vs. the reference 35B GQA-8 BF16 KV cache, corresponding to exact `32× / 128× / 512× / 1,024×` relative to the `32 MiB` nominal budget cap; and `1.47× / 5.88× / 23.53× / 47.07×` vs. `Qwen4-35B-A3B`'s own 10-GQA-layer FP8 KV cache, or `94.14×` vs. its `2,560 MiB` BF16 KV cache at `128k`). Peak CUDA VRAM spans `38,151,985,152 B` to `38,154,664,960 B` (`2.56 MiB` total variation across a `32×` context jump).*

> **Scope & Tokenizer Alignment Note:** Sections 5.1–5.2 measure zero-shot structural and systems fidelity across `4k → 128k` tokens; Section 5.3 below directly validates **live 48 GB L40S 5-suite end-to-end generative parity** (`max_new_tokens = 24`) on the same `Qwen4-35B-A3B-TableFree` checkpoint. On live L40S runs, `Qwen4`'s HuggingFace tokenizer dropped `return_offsets_mapping=True`, and our universal $O(L)$ memoized `piece_align` fallback guaranteed exact char→token span alignment across both fast and slow tokenizers (`reproduce_o1_kvcache.py` and `bench_generative_suite.py` enforce explicit pre/post `torch.cuda.synchronize()` around `engine.query()` on CUDA).

### 5.2 Six Hard Production Gates & Architectural Compliance Scorecard

![Live 48 GB L40S 6/6 Hard Production Gate Scorecard](../assets/fig4_l40s_35b_scorecard.svg)

| Production Gate | Requirement | Live 48 GB L40S Measurement (`bench_results.json`) | Verdict |
|---|---|---|---:|
| **Gate 1 — Strict $O(1)$ Memory** | Flat register $\le 32\text{ MiB}$ (`ratio <= 1.05`), Hippocampus $\le 10\%\,B$ | `flatness_ratio = 1.000`, `28,515,492 B` (`27.19 MiB`: `28,509,200 B` Neo + `6,292 B` Hippo = `0.0188% B`), vs `32.0×` linear FP8 KV growth | **PASS** |
| **Gate 2 — Latency `< 300 ms` p50** | Flat `< 300 ms` p50, `1` Hippocampus prefill/session | `overall_p50_ms = 176.233 ms` (`max_per_length_p50 = 177.125 ms`; warm p95/p99 `177.82–178.56 ms`), `1` prefill/session, `used_session_kv_cache = true` | **PASS** |
| **Gate 3 — Flip & UUID Recall** | $\ge 90\%$ deep 1-char flip & buried UUID recall within $L^*$ | **`100.0%` (`24/24`)** 1-char logic flips, **`100.0%` (`12/12`)** buried UUIDs, **`100.0%` (`36/36`)** combined | **PASS** |
| **Gate 4 — Noise Shedding** | `100%` sustained noise shed, `0%` clean false shed | `pure_noise_shed_ratio = 1.0`, `clean_repo_max_false_shed_ratio = 0.0`, `noise_status = NOISE_SHED` | **PASS** |
| **Gate 5 — Bloom Decoy FPR** | `< 1%` decoy FPR on clean `128k` repo (`200` unseen decoys) | **`0.00%` (`0/200`)** false positives (`bloom_fill_ratio = 0.0`, `evicted_symbol_count = 0`) | **PASS** |
| **Gate 6 — Fail-Closed `SPILL` Soundness** | `0` silent false positives, fail-closed `SPILL` on overload | **`0/24`** false passes; overload triggered `CAPACITY_EXCEEDED` with `15/15` fail-closed escalations | **PASS** |
| **Qwen4 Arch Compliance** | `7/7` hybrid LoRA targets, `100%` FP32 routers, no thinking | `7/7` targets across **`130` linear modules**, **`40/40` FP32 routers** (`0` non-FP32), `enable_thinking = False` | **PASS** |

### 5.3 Live 48 GB L40S End-to-End Generative Parity & 5-Way Neocortex Ablation (`Qwen4-35B-A3B-TableFree`, `v0.4.0–v0.6.0`)

Beyond structural span retention, we executed three complementary live 35B end-to-end generative runs on a single 48 GB NVIDIA L40S (`benchmarks/bench_generative_suite.py`, `max_new_tokens = 24`, `enable_thinking = False`, `budget_bytes = 32 MiB`, strictly flat `27.19 MiB` / `28,515,492 B` cold register, `fla 0.5.1` active without compiled `causal_conv1d` or `flash_attn`):
1. **Neurosymbolic Hybrid (`salience_mode="hybrid"`, `l40s_generative_parity_results.json`, `502.8 s`):** intrinsic neural core + optional deterministic structural extractors (`DocumentSalienceExtractor` / `SiteTableExtractor`).
2. **Pure Neural Zero-Regex (`salience_mode="intrinsic"`, `l40s_pure_intrinsic_results.json`, `449.4 s`, `_forbid_plugins` runtime-enforced, `document_salience_site_count = 0`):** zero regexes, zero AST plugins — strictly Stage 1's own next-token probability distribution, including **flipped polarity controls** (`No → Yes`, `DENY → ALLOW`) where zero-context prior guessing drops to `0.0%`.
3. **Suite A (`0/16` Escalations + Steady Serving VRAM) & Suite F 5-Way Neocortex Ablation (`l40s_neocortex_ablation_results.json`, `446.9 s`, `v0.6.0`):** targeted `WholeSymbolSpillBoundary.evaluate()` verification across `4k → 64k` RULER (`16/16 = 100%`, **`0/16` escalations / `WITHIN_CAPACITY`**, flat **`20.766 GiB ± 0.3 MiB`** post-prefill steady-state serving VRAM — **`2.47 GiB` lower than Full KV's `23.233 GiB` at `64k`**), paired with a 5-way ablation on real non-synthetic `hybrid_cls_v2/*.py` source (`16,384` & `32,768` prefix → strictly held-out `512`-token `engine.py` continuation) plus 5-prompt active-LoRA general capability retention.

#### Live 35B 5-Way Neocortex vs. Hippocampus Ablation + Active-LoRA Capability Retention (`Suite F`, `l40s_neocortex_ablation_results.json`)

| Configuration (`16k` / `32k` Real Code Prefix → Held-Out 512-Tok Continuation) | Cold / Hot Session | Steady Serving VRAM (`16k` / `32k`) | Mean NLL (`16k` / `32k`) | Perplexity (`16k` / `32k`) | KL vs. Full KV (`16k` / `32k`) | NLL Recovery (`16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|
| **`zero_context`** (`0 B`) | `0` / `0` | `20.625` / `20.625 GiB` | `1.1398` / `1.1398` | `3.126` / `3.126` | `0.9288` / `0.9392` | `0.00%` / `0.00%` |
| **`neocortex_only`** (`ttt=1`, **`0` Hippocampus tokens**) | `27.19` / `54.38 MiB` | `20.678` / `20.678 GiB` | **`1.0375` / `1.0335`** | **`2.822` / `2.811`** | **`0.8134` / `0.8211`** | **`10.59%` / `11.05%`** |
| **`hippocampus_only`** (`ttt=0`, `1,264–1,373` tok) | `27.19` / `141.7–143.9 MiB` | `20.763` / `20.766 GiB` | `0.5733` / `0.5953` | `1.774` / `1.814` | `0.3629` / `0.3967` | `58.65%` / `56.57%` |
| **`hybrid_cls_v2`** (`ttt=1` + `1,264–1,373` tok) | `27.19` / `141.7–143.9 MiB` | **`20.763` / `20.766 GiB`** | **`0.5686` / `0.5758`** | **`1.766` / `1.779`** | **`0.3586` / `0.3819`** | **`59.14%` / `58.59%`** |
| **`full_kv`** (`O(L)` native Qwen4 KV) | `391.9` / `721.9 MiB` | `21.008` / `21.330 GiB` | `0.1739` / `0.1773` | `1.190` / `1.194` | `0.0000` / `0.0000` | `100.00%` / `100.00%` |

- **Candid Attribution & Zero Catastrophic Forgetting:** On held-out Python continuation, the Hippocampus carries `56.6%–58.7%` of NLL recovery while the conservatively clamped (`||ΔW||_F <= 0.15`) 1-step TTT Neocortex **provably compresses real 35B context with zero extracted tokens** (`neocortex_only` drops NLL `-0.1023` to `-0.1063` nats / KL `-0.1154` to `-0.1181` nats, `10.6%–11.1%` standalone recovery) and adds **`-0.0047` nats at `16k` → `-0.0194` nats at `32k`** (`4.1×` growth as context doubles) on top of Hippocampus. Across 5 unrelated general-capability prompts (math, geography, chemistry, logic, CS) evaluated with the `16k`- and `32k`-adapted Neocortex LoRA **active**, accuracy remained **`5/5 (100.0%)`** vs. `5/5 (100.0%)` base with **`0.0086` (`16k`)** and **`0.0097` (`32k`) nats** mean KL drift.
- **Explicit 4-Tier Memory Accounting & `v0.6.1` 24 GB Consumer GPU Mode (`l40s_neocortex_ablation_results.json` & `l40s_low_vram_v061_results.json`):** Cold persistent register `27.19 MiB` (`28,515,492 B`) flat; hot materialized GPU session `141.7–143.9 MiB`; post-prefill steady-state serving VRAM strictly flat **`20.766 GiB ± 0.3 MiB`** across `4k → 64k` (`2.47 GiB` *below* Full KV's `23.233 GiB` at `64k`), with `16k` query peak VRAM **`20.887 GiB`** (`380 MiB` below Full KV's `21.266 GiB`). Transient 1-step TTT prefill peak is `34.46 GiB` in full-speed mode (`1,740 tok/s`, `ttt_micro_chunk_size=0`, `lm_head_chunk_size=128` micro-sliced LM head enabled by default) and drops **`-11.03 GiB` to `23.424 GiB`** (fitting live **35B `64k` prefill + serving inside a single 24 GB RTX 4090**) under opt-in `ttt_micro_chunk_size=192` (`8/8 = 100%` RULER `16k`/`64k`, `0/8` escalations, `KL = 0.0064–0.0101`, `803.4 ms` `update_diff`, `343.1 ms` query p50, `348.3 tok/s` MoE micro-chunk prefill). Fresh Suite A RULER `4k → 64k` achieved **`16/16 (100.0%)`** with **`0/16` escalations (`WITHIN_CAPACITY`)**, `0` Full-KV fallbacks, and `KL = 0.0107–0.0173 nats`.

![Live 48 GB L40S 35B Generative Parity and Online-TTT Trust-Region Law](../assets/fig5_l40s_35b_generative_parity.svg)

#### Pure Neural Zero-Regex (`salience_mode="intrinsic"`, `0` Regex / `0` AST)

| Suite & Domain (Pure Neural, `0` Regex) | Context $L$ | CLS-v2 Register | Full KV Size | CLS-v2 Exact Match | Full KV Match | Zero-Ctx Match | CLS vs. Full Agree | Next-Token KL (nats) | Key Systems Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Suite C: Legal Contract + `update_diff`** | `16,384` | **`27.19 MiB`** | `410.9 MB` | **`8/8 (100.0%)`** | `8/8 (100.0%)` | `25%` / **`0%` post** | **`100.0%`** | **`0.0067–0.0179`** | `0` regexes, `0` escalations; `update_diff` `1,983 ms` (`4.21×`) |
| **Suite C: Legal Contract + `update_diff`** | `32,768` | **`27.19 MiB`** | `757.0 MB` | **`8/8 (100.0%)`** | `8/8 (100.0%)` | `25%` / **`0%` post** | **`100.0%`** | **`0.0139–0.0163`** | `0` regexes, `0` escalations; `update_diff` **`882.6 ms` (`16.48×`)** |
| **Suite E: French + SQL (Original)** | `16,384` | **`27.19 MiB`** | `410.9 MB` | **`3/3 (100.0%)`** | `3/3 (100.0%)` | `66.7%` | **`100.0%`** | **`0.00203`** | `FR-7721-88B`, `No`, `DENY`; `0` escalations |
| **Suite E: French + SQL (Flipped Polarity)** | `16,384` | **`27.19 MiB`** | `410.9 MB` | **`3/3 (100.0%)`** | `3/3 (100.0%)` | **`0/3 (0.0%)`** | **`100.0%`** | **`0.00781`** | **`2/2` flips** (`No→Yes`, `DENY→ALLOW`) + `FR-9184-42K`; `0` escalations |
| **Suite A: RULER 3-Hop + MK-NIAH** | `4k → 64k` | **`27.19 MiB`** | `151–1,449 MB` | **`4/4 (100%)` 3-Hop** · `9/16` raw / **`16/16` E2E** | `16/16 (100.0%)` | `0/16 (0.0%)` | `56.3%` raw / **`100%` E2E** | `0.006–0.017` *(retained)* | **`7/7` evictions caught fail-closed** (`CAPACITY_EXCEEDED`, `0` hallucinations) |

#### Neurosymbolic Hybrid (`salience_mode="hybrid"`, Intrinsic Core + Optional Plugins)

| Suite & Domain | Context $L$ | CLS-v2 Register | Full KV Size | CLS-v2 Exact Match | Full KV Exact Match | Zero-Ctx Exact Match | CLS vs. Full Agreement | Next-Token KL (nats) | Key Systems Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Suite A: RULER MK-NIAH + 3-Hop** | `4,096` | `27.19 MiB` | `151.4 MB` | **`4/4 (100.0%)`** | `4/4 (100.0%)` | `0/4 (0.0%)` | **`100.0%`** | **`0.0087`** | `10%/50%/90%` + 3-hop chain |
| **Suite A: RULER MK-NIAH + 3-Hop** | `16,384` | `27.19 MiB` | `410.9 MB` | **`4/4 (100.0%)`** | `4/4 (100.0%)` | `0/4 (0.0%)` | **`100.0%`** | **`0.0107`** | `14.4×` smaller than hybrid KV |
| **Suite A: RULER MK-NIAH + 3-Hop** | `32,768` | `27.19 MiB` | `757.0 MB` | **`4/4 (100.0%)`** | `4/4 (100.0%)` | `0/4 (0.0%)` | **`100.0%`** | **`0.0172`** | `26.5×` smaller than hybrid KV |
| **Suite A: RULER MK-NIAH + 3-Hop** | `65,536` | **`27.19 MiB`** | `1,449.0 MB` | **`4/4 (100.0%)`** | `4/4 (100.0%)` | `0/4 (0.0%)` | **`100.0%`** | **`0.0119`** | `50.8×` byte ratio (`53.3×` MB/MiB) |
| **Suite B: Code Q&A + Logic Flips** | `16,384` | `27.19 MiB` | `410.9 MB` | `75%` raw / **`100%` E2E** | `8/8 (100.0%)` | `37.5%` | **`100.0%` E2E** | `0.6327` | `3/3` flips E2E; exact 24-char key; `0` silent false passes |
| **Suite C: Legal Contract + `update_diff`** | `16,384` | `27.19 MiB` | `410.9 MB` | **`8/8 (100.0%)`** | `8/8 (100.0%)` | `12.5%` | **`100.0%`** | **`0.0078–0.0116`** | `0` escalations; `update_diff` `1,997 ms` (`4.27×`) |
| **Suite C: Legal Contract + `update_diff`** | `32,768` | **`27.19 MiB`** | `757.0 MB` | **`8/8 (100.0%)`** | `8/8 (100.0%)` | `12.5%` | **`100.0%`** | **`0.0163–0.0164`** | `0` escalations; `update_diff` **`892 ms` (`16.16×`)** |
| **Suite E: Zero-Regex French + SQL** | `16,384` | **`27.19 MiB`** | `410.9 MB` | **`3/3 (100.0%)`** | `3/3 (100.0%)` | `66.7%` | **`100.0%`** | **`0.00279`** | **`salience_mode="intrinsic"` (`0` regex/AST)**, `4.81 s` |

- **Suite D — Latency & Throughput (`16k`, reference PyTorch floor without `causal_conv1d`/`flash_attn`, `fla 0.5.1` active):** `cls_v2_query_p50 = 341.3 ms` (`341.263 ms`) vs. `full_kv_query_p50 = 324.5 ms` (`324.493 ms`, **`0.951×`** — within `5%` of exact Full KV!), `materialize_session = 281.3 ms` (`1` Hippocampus prefill call), `prefill = 1,739.9 tok/s` (`9,416.6 ms`), and `update_diff = 870.3 ms` (`83` tokens, **`10.82×` speedup** over full prefill, register strictly flat at `28,515,492 B`).
- **Suite B Transparent Raw vs. Fail-Closed E2E Disclosure:** On `16k` multi-file Code Q&A (clean + defect variants, `47` evicted overload symbols triggering `CAPACITY_EXCEEDED`), raw CLS-v2 without escalation scored `6/8 (75.0%)`—recovering the exact 24-character synthetic rate-limit key constant (`RATE_LIMIT_KEY`) and `1/3` deep flips directly—while fail-closed production routing (`should_escalate_to_ol == True` $\to$ exact $O(L)$) achieved **`8/8 (100.0%)`** with **`3/3` logic flips detected** and **`0` silent false passes** (`spill_audit_passed = true`).

#### Live 35B Before vs. After Ablation: The Online-TTT Trust-Region & Synaptic Habituation Law

| Live 48 GB L40S Probe (`Qwen4-35B-A3B`) | Before (Unscaled `lr=3e-3`) KL / Acc | After (Trust-Region + Habituation) KL / Acc | KL Reduction |
|---|---:|---:|---:|
| **RULER MK-NIAH + 3-Hop (`4k`)** | `0.092 nats` / `100%` | **`0.0087 nats` / `100.0%`** | **`10.6×`** |
| **RULER MK-NIAH + 3-Hop (`16k`)** | `0.613 nats` / `100%` | **`0.0107 nats` / `100.0%`** | **`57×`** |
| **RULER MK-NIAH + 3-Hop (`32k`)** | `2.941 nats` / **`0%` (parroting)** | **`0.0172 nats` / `100.0%`** | **`171×`** |
| **RULER MK-NIAH + 3-Hop (`64k`)** | `4.296 nats` / **`0%` (parroting)** | **`0.0119 nats` / `100.0%`** | **`361×`** |
| **Legal Contract Q&A (`16k`, base)** | `7.946 nats` / **`0%` (parroting)** | **`0.0116 nats` / `100.0%`** | **`688×`** |
| **Legal Contract Q&A (`32k`, base)** | `11.559 nats` / **`0%` (parroting)** | **`0.0163 nats` / `100.0%`** | **`710×`** |
| **Query p50 Latency (`16k`, Suite D)** | `2,132 ms` *(runaway decode)* | **`341.3 ms`** (`0.951×` Full KV) | **`6.25×` faster** |
| **Prefill Throughput (`16k`, Suite D)** | `1,429 tok/s` | **`1,739.9 tok/s`** | **`+22%` faster** |

#### Zero-Regex Minimal General Hippocampus 6-Domain Ablation (`Qwen/Qwen2.5-0.5B`)

To prove domain generality without regex or AST lock-in, we ran a 4-way Stage-1 ablation on real pretrained **`Qwen/Qwen2.5-0.5B`** (`V = 151,936`, `chunk_size = 512`, `overlap = 128`) across 6 multi-domain documents (`12.3%–16.0%` token budget), including 3 strictly novel domains unseen by any plugin (SQL access-control policy, clinical dosage note, French/German contracts):

| Domain (`L` toks / Budget) | Targets | Pure Window Surprisal | **Minimal Intrinsic ONLY (`0` regex)** | Hand-Crafted Plugins ONLY | Minimal + Optional Plugins (`hybrid`) | Extra FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| Python/Rust Code (`2089 / 256`) | 5 | `5/5` (`100%`) | **`5/5` (`100%`)** | `5/5` (`100%`) | `5/5` (`100%`) | `0.0415%` |
| English Legal Contract (`1496 / 239`) | 4 | `4/4` (`100%`) | **`4/4` (`100%`)** | `4/4` (`100%`) | `4/4` (`100%`) | `0.0415%` |
| SQL Policy *(novel, 0-regex)* (`1082 / 173`) | 3 | `3/3` (`100%`) | **`3/3` (`100%`)** | `0/3` (`0.0%`) | `3/3` (`100%`) | `0.0416%` |
| Clinical Dosage Note *(novel, 0-regex)* (`1100 / 176`) | 4 | `4/4` (`100%`) | **`4/4` (`100%`)** | `4/4` (`100%`) | `4/4` (`100%`) | `0.0416%` |
| French + German Contracts *(novel, 0-regex)* (`1753 / 256`) | 6 | `6/6` (`100%`) | **`6/6` (`100%`)** | `2/6` (`33.3%`) | `6/6` (`100%`) | `0.0415%` |
| Same-Template 1-Char Flip (`870 / 139`) | 2 | `2/2` (`100%`) | **`2/2` (`100%`)** | `0/2` (`0.0%`) | `2/2` (`100%`) | `0.0415%` |
| **ALL 6 DOMAINS AGGREGATE** | **24** | `24/24` (`100.0%`) | **`24/24` (`100.0%`)** | `15/24` (`62.5%`) | **`24/24` (`100.0%`)** | **`0.0415%`** |
| **3 NOVEL ZERO-REGEX DOMAINS** | **13** | `13/13` (`100.0%`) | **`13/13` (`100.0%`)** | `6/13` (`46.2%`) | **`13/13` (`100.0%`)** | **`0.0416%`** |

On calibrated low-surprisal forks ($z \approx +0.26$, `L = 1024`, `13.7%` budget with diffuse prose distractors), pure window surprisal misses bimodal/oligomodal forks and 1-token flips (`<= 2/5 = 40%`), whereas `MinimalSemanticSalienceExtractor` retains **`5/5 (100.0%)`** while driving open-class prose distractors to `fork_score = 0.0`—and on live 35B Suite E above (`salience_mode="intrinsic"`, `zero_regex_enforced=true`), it achieves **`3/3 (100.0%)`** exact generated parity (`KL = 0.00279 nats`) on a `16k` French + SQL document in `4.81 s`.

### 5.4 Complementary Independent Linux CPU Blind Audit

An independent Linux `x86_64` blind red-team suite on a synthetic `Qwen4`-shaped hybrid model (3 Gated DeltaNet + 1 GQA + 4-expert MoE) verified properties difficult to stress solely in a single-tenant GPU run:
- **Strictly Linear Prefill Complexity:** Measured `alpha_flops = 1.0002` (`1.365M → 1.366M FLOPs/tok`), `alpha_cpu = 1.0918`, and `alpha_time = 1.1055` across `4k → 128k`.
- **Adversarial Overload & Saturation Fuse:** Under a `600`-symbol overload flood, the 128 B Bloom filter tripped `BLOOM_SATURATED -> GLOBAL_SPILL` cleanly (`fill = 0.9961`), while catching `14/14` (`100.0%`) evicted bindings and maintaining `0/200` (`0.00%`) decoy FPR on clean `128k` repos (`fill = 0.2324`). On a `50%` minified JS + SHA-256 lockfile flood, it shed `49.8%` noise and `0.0%` clean code with Neocortex $\Delta W$ norm ratio `1.0004` vs. clean.
- **Cryptographic Cross-Tenant Isolation & Secret Hygiene:** HMAC-SHA256 repository tagging produced `0.0` cross-tenant logit perturbation, `0` cross-tenant hits, rejected tampered blobs, and leaked `0` raw credentials across telemetry, exceptions, and logs.

### 5.5 Universal Workload Fit & Serving Primitives (`v0.4.0`, `34` Python + `3` Rust Tests)

Hybrid CLS-v2 is domain-general by construction—its core engine has zero dependency on any application stack, passes **`34/34` Python `pytest` tests** + **`3/3` pure-std Rust `cargo test` tests** with `0` hygiene findings, and supports four broad deployment regimes:

1. **Coding & Autonomous AI Agents:** Each multi-file workspace compiles into an isolated `~27 MiB` HMAC-SHA256-authenticated `CLSV2Register` updated incrementally on edits via `update_diff()` (`870–892 ms` on 35B L40S, `10.8×–16.2×` faster than full prefill; `149.2×` on 4k CPU dry-run), allowing a single GPU to keep hundreds of active `128k+` sessions resident simultaneously.
2. **Long-Document & Multilingual Q&A (Legal, Financial, Clinical, SQL, Research):** Works out of the box with zero regexes (`salience_mode="intrinsic"`, `100%` live 35B French+SQL parity), or composes with optional 15-line `SiteRecord` plugins (`salience_mode="hybrid"`, e.g. `DocumentSalienceExtractor` achieving `16/16 = 100%` live 35B parity on `16k`/`32k` legal contracts before & after `update_diff()`).
3. **16 GB Consumer Laptops & Edge Inference:** Replacing `1.3–32.0 GiB` of dynamic KV cache with a flat `27.19 MiB` register (`< 0.2%` of 16 GB RAM) brings `128k+` long-context serving directly to local hardware.
4. **High-Assurance Stress Test & Auto-Routing:** Originally battle-tested at **Symbolia** on multi-file codebase analysis (including Symbolia's Assure platform and the open-source OpenPremise library [Symbolia, 2026]), motivating Stage 4's fail-closed `SPILL` boundary (`0` silent false passes). `HybridServingRouter` dispatches short single-shot prompts (`L < 8,192`, `expected_queries == 1`) directly to native standard KV while routing long contexts and multi-query sessions automatically to Hybrid CLS-v2, and `docker/Dockerfile.gpu` packages compiled `causal-conv1d` and `flash-attn` for full fused CUDA kernel throughput.

---

## 6. Honest Limitations, Scaling Beyond 128k & Edge Implications

Rigorous systems engineering requires stating exact limits as plainly as breakthroughs:

1. **Hard Shannon Cliff $L^*$ & Multi-Session Sharding:** No $O(1)$ register of `32 MiB` can losslessly memorize an unbounded million-token corpus containing thousands of independent high-entropy bindings past $L^*$. Hybrid CLS-v2 does not claim to break Shannon's converse: once irreducible bindings overflow the Hippocampus cap (`max_episodic_spans = 24`, tunable per SLA), Stage 4 triggers `CAPACITY_EXCEEDED` and escalates fail-closed to exact $O(L)$ ground truth (as demonstrated in Suite B where raw `75%` became `100.0%` fail-closed E2E with `0` silent false passes). For multi-million-token monorepos or document libraries, the natural scaling unit is **per-service, per-collection, or per-session `27 MiB` cold register sharding**.
2. **Initial 1-Step TTT Prefill Cost, Transient Autograd Peak & Decode Overhead:** Because `prefill()` executes a 1-step backward pass per 1,024-token chunk, initial prefill is `2.6×–3.7×` slower than plain forward prefill (`12.3 s` vs `3.3 s` at `16k`; `47.7 s` vs `18.2 s` at `64k`; `1,739.9 tok/s` post-habituation without compiled `causal_conv1d`/`flash_attn`), and peak CUDA VRAM spikes transiently to `34.46–35.53 GiB` during that chunk before settling strictly flat at **`20.766 GiB ± 0.3 MiB`** post-prefill steady serving VRAM (`2.47 GiB` *lower* than Full KV's `23.233 GiB` at `64k`). Multi-token 24-token decode is `~5%–8%` slower than native Full KV (`341.3 ms` vs `324.5 ms` single-answer p50; `2.17 s` vs `2.01 s` 24-token RULER mean at `64k`). This strictly $O(L)$ initial cost amortizes across multi-query sessions, multi-session residency (`27.19 MiB` cold / `141.7–143.9 MiB` hot), **incremental `update_diff()`** (`870–892 ms`, `10.8×–16.5×` speedup at `16k`/`32k`), **`HybridServingRouter`**, and compiled CUDA kernels (`docker/Dockerfile.gpu`).
3. **Neocortex vs. Hippocampus Attribution & Semantic vs. Stylistic Fork Boundary:** In live 35B Suite F code continuation (`16k`/`32k`), the Hippocampus carries `56.6%–58.7%` of NLL recovery while the conservatively clamped (`||ΔW||_F <= 0.15`) 1-step TTT Neocortex contributes `+10.6%–11.1%` standalone (`0` Hippocampus tokens) and `-0.0047 → -0.0194 nats` additive gain (`4.1×` growth from `16k` to `32k`) with `5/5 (100%)` active-LoRA general capability retention (`< 0.01 nats` drift). Under extreme `< 12%` non-repetitive budgets, optional 15-line `SiteRecord` plugins (`salience_mode="hybrid"`), Stage-2 Neocortex Online-TTT gradients, or a future 1-layer learned leverage gate separate semantic from stylistic closed-set forks cleanly.
4. **Shadow-Mode Parity on Domain Fine-Tuned Checkpoints & Edge Deployment:** Operators deploying custom fine-tuned checkpoints should run shadow-mode generative parity (`benchmarks/bench_generative_suite.py`) against exact $O(L)$ KV before flipping active production traffic. Replacing `1.3–32.0 GiB` of dynamic $O(L)$ KV cache with a flat `27.19 MiB` cold register (`141.7–143.9 MiB` hot GPU session) removes the primary memory wall for multi-session and edge long-context reasoning.

---

## 7. Conclusion

Constant-memory $O(1)$ context compression for real-world code and language is neither impossible nor magic—it is a sharply partitioned systems problem. Worst-case Shannon bounds govern uniform random noise, while real-world code and prose sit `4–6` orders of magnitude inside BF16 KV-cache storage and exhibit rapid predictive mutual information decay. By uniting a noise-shielded, trust-region-bounded **Neocortex fast-weight manifold ($\ge 90\%$)** governed by the **Online-TTT Trust-Region & Synaptic Habituation Law**, a **Zero-Regex Minimal Domain-General Semantic Hippocampus ($\le 10\%$)** with once-per-session KV materialization and optional lightweight domain plugins, and a calibrated **`128 B` Whole-Symbol Bloom `SPILL` Boundary**, Hybrid CLS-v2 achieves strictly flat `27.19 MiB` cold register memory (`141.7–143.9 MiB` hot session), strictly flat `20.766 GiB ± 0.3 MiB` post-prefill steady serving VRAM (`2.47 GiB` below Full KV at `64k`), `100.0%` end-to-end generative parity across RULER (`4k→64k`, `0/16` escalations), Legal Contracts + `update_diff()` (`16k`/`32k`, `16.16×–16.48×` diff speedup), Zero-Regex French + SQL (original & flipped polarity, `0%` zero-ctx on flipped), Fail-Closed Code Q&A (`0` silent false passes), and live 35B standalone Neocortex compression with `5/5 (100%)` general capability retention on a single 48 GB NVIDIA L40S.

---

## References

- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023.
- Bartol, T. M., Jr., Bromer, C., Kinney, J., Chirillo, M. A., Bourne, J. N., Harris, K. M., & Sejnowski, T. J. (2015). *Nanoconnectomic upper bound on the variability of synaptic plasticity*. eLife, 4, e10778.
- Bloom, B. H. (1970). *Space/Time Trade-offs in Hash Coding with Allowable Errors*. Communications of the ACM, 13(7), 422–426.
- Cover, T. M., & Thomas, J. A. (2006). *Elements of Information Theory* (2nd ed.). Wiley-Interscience.
- DeepSeek-AI. (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434.
- gr0010. (2026). *Qwen4-35B-A3B-TableFree: Hybrid Gated DeltaNet and Grouped-Query Attention Mixture-of-Experts Checkpoint (rev. `da45ea60c49a`)*. Hugging Face Model Checkpoint.
- Hilberg, W. (1990). *Der bekannte Grenzwert der redundanzfreien Information in Texten — eine Fehlinterpretation der Shannonschen Experimente?* Frequenz, 44(9–10), 243–248.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
- Jaegle, A., Gimeno, F., Brock, A., Vinyals, O., Zisserman, A., & Carreira, J. (2021). *Perceiver: General Perception with Iterative Attention*. ICML 2021.
- Kirsch, A., & Mitzenmacher, M. (2008). *Less Hashing, Same Performance: Building a Better Bloom Filter*. Random Structures & Algorithms, 33(2), 187–218.
- Liberty, E. (2013). *Simple and Deterministic Matrix Sketching*. ACM SIGKDD 2013.
- McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). *Why There Are Complementary Learning Systems in the Hippocampus and Neocortex*. Psychological Review, 102(3), 419–457.
- Nayak, A. (1999). *Optimal Lower Bounds for Quantum Automata and Random Access Codes*. IEEE FOCS 1999.
- Rice, H. G. (1953). *Classes of Recursively Enumerable Sets and Their Decision Problems*. Transactions of the AMS, 74(2), 358–366.
- Schlag, I., Irie, K., & Schmidhuber, J. (2021). *Linear Transformers Are Secretly Fast Weight Programmers*. ICML 2021.
- Schmidhuber, J. (1992). *Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks*. Neural Computation, 4(1), 131–139.
- Shannon, C. E. (1948). *A Mathematical Theory of Communication*. The Bell System Technical Journal, 27(3), 379–423.
- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing, 568, 127063.
- Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., & Guestrin, C. (2024). *Learning to (Learn at Test Time): RNNs with Expressive Hidden States*. arXiv:2407.04620.
- Symbolia. (2026). *OpenPremise: Compositional Formal Verification Models and Combinators in Lean 4*. Apache-2.0 Open-Source Formal Library.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. arXiv:2412.06464.
