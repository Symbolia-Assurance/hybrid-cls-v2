# Hybrid CLS-v2 Architecture

## 1. Motivation: Why $O(1)$ Memory Works on Real Data (and Where It Stops)

Standard Transformer KV-caches grow linearly with context length $L$, consuming `2.0 MiB/tok` for a 35B Dense MHA BF16 model (`256 GiB` at `128k`), `256 KiB/tok` for a reference 35B GQA-8 BF16 model (`32.0 GiB` at `128k`), and `10 KiB/tok` even for a hybrid 3:1 Gated DeltaNet + 10-GQA-layer FP8 cache (`1.25 GiB` at `128k`).

Information-theoretic analysis reveals a 3-way factorization of the gap between dense KV-caches and source entropy:

$$\frac{\text{KV}_{\text{MHA,BF16}}}{H_{\text{source}}} = \underbrace{\frac{\text{KV}_{\text{MHA,BF16}}}{\text{KV}_{\text{arch,prec}}}}_{\text{(1) GQA/MLA/Quant}} \times \underbrace{\frac{\text{KV}_{\text{arch,prec}}}{8 \cdot b_{\text{tok}}}}_{\text{(2) KV Representation Bloat}} \times \underbrace{\frac{8.0}{H_{\text{bpb}}}}_{\text{(3) Lossless Data Redundancy}}$$

- Real corpora sit on a low-entropy manifold (`lzma -9` effective entropy: Rust `1.087 b/B`, Python `1.481 b/B`, English prose `2.251 b/B`), compared to uniform random ASCII (`6.570 b/B`) and uniform random bytes (`8.000 b/B`).
- Predictive mutual information decays sublinearly with context length: at `L = 32 KiB` of Python, only `4.0%` of compressed prefix bits (`322 B`) predict the next `2 KiB`.
- **Hard Shannon / Fano / RAC Cliff:** Past $L^*_{\text{exact}}(B) = \lfloor 8B / H \rfloor$, no query-agnostic $O(1)$ register of size $B$ bytes can losslessly retain arbitrary incompressible tokens or $M > 8B$ independent single-bit decisions ($\delta \ge h_2^{-1}(1 - 8B/M)$).

Hybrid CLS-v2 exploits this exact partition: it compresses the structured manifold into fixed-budget fast weights, pins high-salience verbatim anchors in a bounded episodic store, sheds zero-mutual-information ambient noise, and emits a calibrated fail-closed `SPILL` boundary past $L^*$.

---

## 2. Four-Stage Narrow-Waist Pipeline

```text
Input Stream x_{1:L} (chunked O(L))
   │
   ├─► Stage 1: AmbientSurprisalRouter + MinimalSemanticSalienceExtractor (router.py, semantic_salience.py)
   │     • 3-Regime Ambient Noise Gate (tau_noise_bpb = 5.5, bpb = min(zlib_bpb, H0))
   │       sheds 100% of sustained random noise, minified JS bundles, and lockfile hashes
   │       while maintaining 0.0% false shedding on clean code and prose.
   │     • Zero-Regex Minimal Domain-General Semantic Hippocampus (`salience_mode="intrinsic"`,
   │       +0.0415% FLOPs on Stage-1 probabilities, 0 regex/AST):
   │       - Axis 1: Cold-start-safe macro (w=24) + micro (w=6) window-integral excess surprisal.
   │       - Axis 2a: Noise-gated bimodal/oligomodal decision-fork detector F_t (top-4 probs).
   │       - Axis 2b: Violated-expectation ratio R_t = relu(s_t - 4.0) / max(H_t, 0.25).
   │     • Optional Pluggable Structural Extractors (`salience_mode="hybrid"`, default):
   │       - SiteTableExtractor (Python, Rust, TypeScript, JavaScript, Go, lockfiles).
   │       - DocumentSalienceExtractor (legal, financial, clinical, technical prose).
   │     • Exact O(L) BPE piece-aligned char->token offset mapping (zero offset drift).
   │
   ├─► Stage 2: NeocortexFastWeights (neocortex.py) — >= 90% of budget B
   │     • Fixed-budget INT8/FP8 low-rank Delta W across hybrid attention & DeltaNet
   │       projections: {q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj}.
   │     • FP32 master-weight & autocast-disabled MoE router/gate guard (enforce_fp32_routers).
   │     • Online-TTT Trust-Region & Synaptic Habituation Law:
   │       - Length-invariant LR: eff_lr = base_lr * min(1, 4 / max(1, n_active_chunks)).
   │       - Biological synaptic habituation: ephemeral 8-token shingle novelty skip +
   │         low-loss chunk skip (< 0.35 nats) + AdamW step-LR modulation.
   │       - Exact O(r^2(d_in+d_out)) Gram-trace Frobenius clamp ||scale*(B@A)||_F <= 0.15
   │         after every TTT step and before packing (both prefill() and update_diff()).
   │
   ├─► Stage 3: HippocampusEpisodicStore (hippocampus.py) — <= 10% of budget B
   │     • Bounded episodic store holding salient token spans + AST bindings + recency tail
   │       (tokens + metadata + spill boundary strictly <= 10% of B).
   │     • Once-per-session INT4/INT8 KV materialization via materialize_session(),
   │       eliminating per-query raw-token replay latency across all subsequent queries.
   │
   └─► Stage 4: WholeSymbolSpillBoundary (spill_boundary.py) — inside <= 10% budget
         • >= 64 B (default 128 B = 1,024-bit) whole-symbol BLAKE2b Bloom filter
           (1 insertion per evicted symbol, never overlapping byte n-grams).
         • Tracks excess_dropped_bits, noise_shed_ratio, and a 1-bit BLOOM_SATURATED
           -> GLOBAL_SPILL fuse (trips when fill ratio exceeds 50%).
         • Emits explicit SpillDecision: WITHIN_CAPACITY | NOISE_SHED | CAPACITY_EXCEEDED.
```

---

## 3. Core Engineering Invariants

### 3.1 Physical $O(1)$ Memory Accounting
`CLSV2Register` stores only detached, fixed-budget tensors and $O(1)$ scalar metadata. It never retains $O(L)$ raw token sequences, source text buffers, surprisal arrays, or PyTorch autograd graphs. Physical storage is directly verifiable via deduplicated `untyped_storage().nbytes()` (`measure_physical_tensor_bytes(register)`), enforcing:

$$\text{neocortex\_bytes} + \text{hippocampus\_bytes} \le B, \qquad \text{hippocampus\_bytes} \le 0.10 \cdot B.$$

### 3.2 Hybrid GQA + Gated DeltaNet + Sparse MoE Compatibility
Modern hybrid models such as `Qwen4-35B-A3B` combine Gated DeltaNet recurrent layers (3:1 ratio), Grouped-Query Attention (GQA) layers, and Sparse MoE blocks. CLS-v2 handles this architecture natively:

1. **7 Hybrid LoRA Targets:** `q_proj`, `k_proj`, `v_proj`, `o_proj` (GQA) and `in_proj_qkv`, `in_proj_z`, `out_proj` (Gated DeltaNet).
2. **FP32 MoE Router Guard:** `enforce_fp32_routers()` pins all `gate`/`router` master weights to `float32` and disables low-precision autocast on router forward hooks, preventing routing collapse under `bfloat16`/4-bit execution.
3. **Dense Fallback:** On standard dense Transformer causal LMs, `discover_lora_targets()` automatically binds to `{q_proj, k_proj, v_proj, o_proj}`.

### 3.3 Eliminating All Four Prototype Failure Modes
The initial toy-model research audit uncovered four concrete flaws in the prototype Hybrid CLS design. Every one is resolved structurally in `hybrid_cls_v2`:

| Prototype Flaw | Root Cause | CLS-v2 Structural Fix |
|---|---|---|
| `0.00%` buried-UUID survival at $L \ge 2048$ | Single-byte peak salience let 1-byte syntax outliers beat 16-byte hex runs | 24-byte sliding window-integral excess surprisal + polyglot AST/lexical `SiteTableExtractor` |
| `100%` Bloom decoy FPR at $L \ge 2048$ | Inserting overlapping byte 5-grams saturated a 16 B Bloom filter to `128/128` bits | `>= 64 B` (default `128 B`) whole-symbol BLAKE2b Bloom (1 hash per evicted symbol) + `BLOOM_SATURATED` fuse at `> 50%` fill |
| `47.5 ms` per-query raw replay tax | Re-prefilling Hippocampus raw tokens on every query | `materialize_session()` computes & quantizes (INT4/INT8) Hippocampus KV **once per session** (`hippocampus_prefill_calls == 1`) |
| False Regime-3 shedding on short tails & `512 B` clean+UUID blocks | DEFLATE header/Huffman overhead inflated `zlib` bits-per-byte above `5.5 bpb` | Evaluate trailing partial blocks over full trailing `block_size` window AND bound `bpb = min(zlib_bpb, H0)` unconditionally |

### 3.4 Cryptographic Per-Repo Isolation
Every serialized `CLSV2Register` binds its `neocortex` and `hippocampus` blobs to `SHA-256(repo_id)` with an `HMAC-SHA256` authentication tag (`CLSV2Register.serialize()` / `CLSV2Register.deserialize()`). Deserialization rejects cross-repo substitutions and byte tampering fail-closed, ensuring zero cross-tenant register leakage.

### 3.5 Optional Pure-Std Rust Fast Kernels (`hybrid_cls_v2/rust_fast/`)
`hybrid_cls_v2/rust_fast/` provides `#![forbid(unsafe_code)]`, zero-dependency Rust implementations of the deterministic hot kernels:
- `WholeSymbolBloom` (1,024-bit deterministic whole-symbol Bloom + saturation fuse)
- `window_integral_excess` ($O(L)$ prefix-sum sliding window excess surprisal)
- `flanking_ambient_noise_mask` (3-regime ambient noise gate)

### 3.6 Zero-Regex Minimal General Hippocampus & Online-TTT Trust-Region Law (`v0.4.0`)

1. **Minimal Domain-General Semantic Hippocampus (`hybrid_cls_v2/semantic_salience.py`):** Uses a single `torch.topk(probs, k=4)` over Stage 1's existing probabilities (`+0.0415%` FLOPs, zero extra forward pass, zero regex/AST):
   - **Cold-start-safe multi-scale excess surprisal** ($w = 24$ macro, $w = 6$ micro) anchored to $b_t = \min(a_t \cdot \bar{b}_{\text{tok}}, \max(2.0, 1.5 \cdot \text{median}(s_{\neg\text{noise}}) + 0.5))$.
   - **Bimodal / oligomodal fork detector:** $F_{\text{bi}} = M_2^2 h_2(p_{(2)}/M_2)$, $F_{\text{oligo}} = M_4^3 H(P_{\text{top}4}/M_4)/\log_2 4$, gated by $(1 - \text{is\_noise}_t)\mathbb{I}[H_t \le 3.8 \land p_{(2)} \ge 0.10]$.
   - **Violated-expectation ratio:** $R_t = (1 - \text{is\_noise}_t)\max(s_t - 4.0, 0)/\max(H_t, 0.25)$ catching confident single-token template contradictions.
   - **General Recipe:** Use `salience_mode="intrinsic"` out of the box on any unseen language/schema, or `salience_mode="hybrid"` (default) with an optional ~15-line `SiteRecord` plugin for exact Stage-4 Bloom keys and extreme `< 12%` budget tie-breaking.
2. **Online-TTT Trust-Region & Synaptic Habituation Law (`hybrid_cls_v2/neocortex.py`):** Prevents sequential AdamW updates from drifting base instruction-following or EOS generation on long (`32k–64k`) or repetitive contexts via (i) length-invariant `eff_lr = base_lr * min(1, 4 / n_active_chunks)`, (ii) ephemeral 8-token shingle novelty skip (`< 0.08`) + low-loss skip (`< 0.35`) + direct AdamW step-LR modulation (defeating `m/sqrt(v)` scale invariance), and (iii) an exact $O(r^2(d_{\text{in}}+d_{\text{out}}))$ Gram-trace Frobenius norm clamp $\|\frac{\alpha}{\sqrt{r}} B A\|_F \le 0.15$ applied after every TTT step and before packing across both `prefill()` and `update_diff()`.

---

## 4. Module Map

| File | Responsibility |
|---|---|
| `hybrid_cls_v2/config.py` | `CLSV2Config` (incl. `salience_mode`), budget invariants, `DEFAULT_LORA_TARGETS` |
| `hybrid_cls_v2/semantic_salience.py` | Zero-regex `MinimalSemanticSalienceExtractor`, `compute_distribution_salience`, `merge_intrinsic_and_plugin_candidates` |
| `hybrid_cls_v2/router.py` | Stage 1: `AmbientSurprisalRouter`, `SiteTableExtractor`, `DocumentSalienceExtractor`, `SiteRecord`, `RoutingProfile` |
| `hybrid_cls_v2/neocortex.py` | Stage 2: `NeocortexFastWeights`, Trust-Region Gram-trace clamp, Synaptic Habituation, `enforce_fp32_routers`, `PackedNeocortex` |
| `hybrid_cls_v2/hippocampus.py` | Stage 3: `HippocampusEpisodicStore`, `PackedHippocampus`, `SessionKVCache`, INT4/INT8 KV quantization |
| `hybrid_cls_v2/spill_boundary.py` | Stage 4: `WholeSymbolSpillBoundary`, `SpillDecision`, `normalize_symbol` |
| `hybrid_cls_v2/engine.py` | Unified `CLSV2Engine` (`prefill`, `update_diff`, `materialize_session`, `query`), `CLSV2Register`, `CLSV2Session`, HMAC isolation |
| `hybrid_cls_v2/serving_router.py` | `HybridServingRouter` length/reuse auto-routing, bounded LRU sessions, and fail-closed `SPILL` fallback |
| `hybrid_cls_v2/model_compat.py` | `Qwen4HybridMiniModel` (CPU test/benchmark model) and HuggingFace/custom KV compatibility layer |
| `hybrid_cls_v2/rust_fast/` | Pure-std `#![forbid(unsafe_code)]` Rust reference kernels (`cargo test`) |
