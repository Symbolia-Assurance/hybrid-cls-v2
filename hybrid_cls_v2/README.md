# Hybrid CLS-v2: O(1) Constant-Memory KV-Cache & Fast-Weight Prefill

`hybrid_cls_v2` is a standalone, zero-proprietary-dependency PyTorch implementation of the **Hybrid Complementary Learning Systems v2 (CLS-v2)** $O(1)$ constant-memory serving register (`32 MB` fixed register vs. `32 GB` BF16 KV cache at `128k` context = `1,000x` smaller).

## 4-Stage Architecture

```text
Input Stream x_{1:L} (chunked O(L))
   │
   ├─► Stage 1: AmbientSurprisalRouter + SiteTableExtractor (router.py)
   │     • O(L) 3-regime ambient noise gate (tau_noise_bpb = 5.5) sheds 100% of sustained
   │       random bytes, minified JS bundles, and lockfile SHA-256/512 hash floods
   │       (0% false shedding on clean code/prose).
   │     • Sliding window-integral excess surprisal (24 B window) + deterministic polyglot
   │       AST/lexical SiteTable (Python/Rust/TS/JS/Go) pinning UUID/secret assignments,
   │       auth guards, branch predicates (>, >=, ==, !=), and return literals.
   │
   ├─► Stage 2: NeocortexFastWeights (neocortex.py) — >= 90% of budget B
   │     • Fixed-budget INT8/FP8 low-rank Delta W across the 7 hybrid GQA + Gated DeltaNet
   │       targets: {q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj}.
   │     • FP32 master weight & autocast-disabled router/gate discipline (enforce_fp32_routers).
   │     • 1-pass Amortized Hypernetwork Delta W_0 init + 1-step Chunked Online-TTT LoRA
   │       (strictly O(L), strictly skipping Regime-3 noise chunks).
   │
   ├─► Stage 3: HippocampusEpisodicStore (hippocampus.py) — <= 10% of budget B
   │     • Fixed-capacity episodic store (tokens + spill boundary strictly <= 10% of B).
   │     • Once-per-session INT4/INT8 KV materialization (materialize_session), eliminating
   │       per-query raw-token replay latency across all subsequent queries.
   │
   └─► Stage 4: WholeSymbolSpillBoundary (spill_boundary.py) — inside <= 10% budget
         • >= 64 B (default 128 B = 1,024-bit) whole-symbol BLAKE2b Bloom filter (1 hash
           per evicted symbol, never overlapping byte n-grams) + excess_dropped_bits +
           noise_shed_ratio + 1-bit BLOOM_SATURATED -> GLOBAL_SPILL fuse (> 50% fill).
         • Explicit SpillDecision: WITHIN_CAPACITY | NOISE_SHED | CAPACITY_EXCEEDED.
```

## Quick Start

```python
import torch
from hybrid_cls_v2 import CLSV2Config, CLSV2Engine, Qwen4HybridMiniModel

model = Qwen4HybridMiniModel().eval()
engine = CLSV2Engine(CLSV2Config(budget_bytes=32 * 1024 * 1024))

source = "def verify_access(score: int) -> bool:\n    return score >= 80\n"
token_ids = torch.tensor(list(source.encode("utf-8")), dtype=torch.long).unsqueeze(0)

# 1. O(L) Prefill -> strictly O(1) cold register (with per-repo HMAC isolation)
register = engine.prefill(model, token_ids, source_text=source, repo_id="org/repo")
print(register.exact_bytes(), register.hippocampus_bytes(), register.spill_summary())

# 2. Materialize Hippocampus INT4 KV ONCE per active session
session = engine.materialize_session(model, register)

# 3. Serve flat-latency queries with ZERO raw-token replay
query_ids = torch.tensor(list(b"verify_access(80)"), dtype=torch.long).unsqueeze(0)
result = engine.query(model, session, query_ids, query_symbols=["verify_access"])
assert not result.should_escalate_to_ol
```

## License

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)** — see [`LICENSE-MITNC-1.0`](LICENSE-MITNC-1.0). Permissive MIT-style rights (including commercial and research use) apply to everyone except Excluded Parties defined in Section 2.
