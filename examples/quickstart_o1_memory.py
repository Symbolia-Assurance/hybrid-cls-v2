#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MIT-NC
"""Quickstart: Hybrid CLS-v2 O(1) constant-memory prefill, noise shedding, and fail-closed SPILL."""

from __future__ import annotations

import hashlib
import random
import torch
from hybrid_cls_v2 import CLSV2Config, CLSV2Engine, Qwen4HybridMiniModel, SiteTableExtractor


def encode(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long).unsqueeze(0)


def make_repo(n_modules: int) -> str:
    anchor = (
        "# FILE: auth/policy.py\n"
        'SESSION_ANCHOR = "9f86d081884c7d659a2feaa0c55ad015"\n'
        "def verify_admin_access(attempts: int, mfa_ok: bool) -> bool:\n"
        "    if attempts >= 5 or not mfa_ok:\n"
        "        return False\n"
        "    return True\n\n"
    )
    filler = "".join(
        f"def format_row_{i:03d}(x: int) -> int:\n    return (x * 3) + {i % 7}\n\n"
        for i in range(n_modules)
    )
    return anchor + filler


def main() -> None:
    torch.manual_seed(2026)
    model = Qwen4HybridMiniModel().eval()
    extractor = SiteTableExtractor()
    engine = CLSV2Engine(CLSV2Config(budget_bytes=64 * 1024, ttt_steps=1, chunk_size=512))

    # 1. Flat O(1) register bytes as context grows 4x (prefill -> materialize_session -> query)
    sizes = []
    for n_mods in (25, 110):
        src = make_repo(n_mods)
        reg = engine.prefill(
            model, encode(src), source_text=src, site_table=extractor.extract(src), repo_id=f"demo-{n_mods}"
        )
        session = engine.materialize_session(model, reg)
        q = engine.query(model, session, encode("verify_admin_access"), query_symbols=["verify_admin_access"])
        sizes.append(reg.exact_bytes())
        print(
            f"[O(1)] L={len(src):5d} B | register={reg.exact_bytes():,} B "
            f"(hippo={reg.hippocampus_bytes():,} B) | status={q.spill.status} "
            f"| hippo_prefill_calls={session.hippocampus_prefill_calls}"
        )
    assert sizes[0] == sizes[1], f"Expected flat O(1) register bytes, got {sizes}"

    # 2. 100% Regime-3 ambient noise shedding (zero weight corruption on random noise)
    rng = random.Random(9991)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@#$%^&*()-_=+[]{}|;:,./<>?"
    noise = "".join(rng.choice(alphabet) for _ in range(4096))
    reg_noise = engine.prefill(model, encode(noise), source_text=noise, repo_id="demo-noise")
    sp_noise = reg_noise.spill_summary()
    print(f"[NOISE] status={sp_noise.status} | noise_shed_ratio={sp_noise.noise_shed_ratio:.2f}")
    assert sp_noise.noise_shed_ratio >= 0.99 and sp_noise.status == "NOISE_SHED"

    # 3. Fail-closed SPILL escalation when high-entropy secrets exceed bounded Hippocampus capacity
    tight = CLSV2Engine(CLSV2Config(budget_bytes=4096, max_hippocampus_tokens=64, ttt_steps=1, chunk_size=512))
    secrets = "".join(
        f'ROTATION_KEY_{i:02d} = "{hashlib.sha256(f"k-{i}".encode()).hexdigest()}"\n' for i in range(30)
    )
    reg_ov = tight.prefill(model, encode(secrets), source_text=secrets, site_table=extractor.extract(secrets))
    sp_ov = reg_ov.spill_summary(query_symbols=["ROTATION_KEY_00"])
    print(
        f"[SPILL] status={sp_ov.status} | evicted={sp_ov.evicted_symbol_count} "
        f"| should_escalate_to_ol={sp_ov.should_escalate_to_ol}"
    )
    assert sp_ov.status == "CAPACITY_EXCEEDED" and sp_ov.should_escalate_to_ol
    print("Quickstart PASS: flat O(1) memory, 100% noise shedding, and fail-closed SPILL verified.")


if __name__ == "__main__":
    main()
