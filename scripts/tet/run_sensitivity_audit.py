#!/usr/bin/env python3
"""
Reproducible post-hoc sensitivity audit for Paper 1 (Wu & Ma, 2026).

Computes nominal (unadjusted) two-sided item-level paired bootstrap p-values
(B=2,000, seed=42) directly from archived per-item JSONL files under:
  - Full split (D2[20:100], N=80; D3[0:40], N=40)
  - Deduplicated split (dropping D2 idx=95 [dup of 56], N=79; D3 idx=38 [dup of 18], N=39)
  - Non-overlapping split relative to exploratory D2[20:50] (D2[50:100], N=50)
  - Joint non-overlapping + deduplicated intersection (D2[50:100] \\ {95}, N=49)

For 3-seed stochastic sampling (seeds {101, 202, 303}), outputs are first
averaged across the 3 seeds within each item_idx, and paired bootstrap
resampling is performed strictly at the item level (never treating 3*N rows
as independent observations).

Usage (from repository root):
    python scripts/tet/run_sensitivity_audit.py
"""
import argparse
import json
import os
import random
import statistics as st
from pathlib import Path


def paired_bootstrap_p(diffs, B=2000, seed=42):
    rng = random.Random(seed)
    n = len(diffs)
    obs = sum(diffs) / n
    if obs == 0:
        return 1.0
    cross = 0
    for _ in range(B):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        if (obs > 0 and s <= 0) or (obs < 0 and s >= 0):
            cross += 1
    return max(2.0 * cross / B, 1.0 / B)


def load_paired_metric(path, arm_key, arm0, arm1, metric, is_3seed=False):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    if is_3seed:
        b0, b1 = {}, {}
        for r in rows:
            if r[arm_key] == arm0:
                b0.setdefault(r["item_idx"], []).append(r[metric])
            elif r[arm_key] == arm1:
                b1.setdefault(r["item_idx"], []).append(r[metric])
        m0 = {k: st.mean(v) for k, v in b0.items()}
        m1 = {k: st.mean(v) for k, v in b1.items()}
    else:
        m0 = {r["item_idx"]: r[metric] for r in rows if r[arm_key] == arm0}
        m1 = {r["item_idx"]: r[metric] for r in rows if r[arm_key] == arm1}
    return m0, m1


def main():
    ap = argparse.ArgumentParser(description="Post-hoc sensitivity audit on archived JSONLs")
    ap.add_argument(
        "--results_dir",
        default=str(Path(__file__).resolve().parents[2] / "results" / "tet_and_steering"),
        help="Path to results/tet_and_steering directory",
    )
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    base = Path(args.results_dir)

    d2_specs = [
        (
            "Qwen2.5-7B@16k 3-seed F1",
            base / "paper1_nextgen_suite" / "qwen25_7b" / "stage3_sampling_B16000.jsonl",
            "arm", "baseline", "late_mlp_neg10", "f1", 100.0, True,
        ),
        (
            "Qwen2.5-7B@512 Rev+1.5v F1",
            base / "steering_7b_d2_d3" / "causal_reverse_7b_d2_512" / "steering_runs.jsonl",
            "cond", "00_short_baseline_unsteered", "03_inject_mlp_late_a-1.5", "f1", 100.0, False,
        ),
        (
            "Qwen3-8B@30k Late-1.0v F1",
            base / "paper1_nextgen_suite" / "qwen3_8b" / "stage2_steer_fwd_B30000.jsonl",
            "arm", "00_baseline", "02_late_mlp_neg10", "f1", 100.0, False,
        ),
        (
            "Qwen3-8B@30k 3-seed F1",
            base / "paper1_nextgen_suite" / "qwen3_8b" / "stage3_sampling_B30000.jsonl",
            "arm", "baseline", "late_mlp_neg10", "f1", 100.0, True,
        ),
        (
            "GLM-4-9B@30k Early-1.0v F1",
            base / "paper1_nextgen_suite" / "glm4_9b" / "stage2_steer_fwd_B30000.jsonl",
            "arm", "00_baseline", "05_ctrl_early_mlp", "f1", 100.0, False,
        ),
        (
            "GLM-4-9B@30k Mid-1.0v F1",
            base / "paper1_nextgen_suite" / "glm4_9b" / "stage2_steer_fwd_B30000.jsonl",
            "arm", "00_baseline", "04_mid_mlp_neg10", "f1", 100.0, False,
        ),
        (
            "Gemma-2-9B@7.5k Late-1.0v Boil",
            base / "paper1_nextgen_suite" / "gemma2_9b" / "stage2_steer_fwd_B7500.jsonl",
            "arm", "00_baseline", "02_late_mlp_neg10", "is_boiler", 100.0, False,
        ),
        (
            "Gemma-2-9B@512 Rev+1.5v F1",
            base / "paper1_nextgen_suite" / "gemma2_9b" / "stage2_steer_rev_B512.jsonl",
            "arm", "r00_baseline_512", "r02_late_mlp_pos15", "f1", 100.0, False,
        ),
    ]

    print(f"=== D2 Post-Hoc Sensitivity Audit (B={args.B}, seed={args.seed}, nominal unadjusted p) ===")
    print(f"{'Comparison':30s} | {'Full N=80':16s} | {'Dedup N=79':16s} | {'Clean N=50':16s} | {'Clean+Dedup N=49':16s}")
    print("-" * 106)
    for label, path, akey, a0, a1, met, scale, is_3s in d2_specs:
        m0, m1 = load_paired_metric(path, akey, a0, a1, met, is_3seed=is_3s)
        all_idx = sorted(set(m0) & set(m1))
        splits = [
            all_idx,
            [i for i in all_idx if i != 95],
            [i for i in all_idx if i >= 50],
            [i for i in all_idx if i >= 50 and i != 95],
        ]
        cells = []
        for idxs in splits:
            diffs = [scale * (m1[i] - m0[i]) for i in idxs]
            delta = st.mean(diffs)
            pval = paired_bootstrap_p(diffs, B=args.B, seed=args.seed)
            cells.append(f"{delta:+6.2f} ({pval:.4f})")
        print(f"{label:30s} | {cells[0]:16s} | {cells[1]:16s} | {cells[2]:16s} | {cells[3]:16s}")

    # D3 cross-lingual deduplication (dropping idx=38 which shares question with idx=18)
    d3_path = base / "steering_7b_d2_d3" / "causal_steer_7b_d3_crosslingual" / "steering_runs.jsonl"
    d3_rows = [json.loads(line) for line in open(d3_path, encoding="utf-8")]
    d3_arms = sorted(set(r["cond"] for r in d3_rows))
    attn_arm = [a for a in d3_arms if "attn" in a.lower()][0]
    m0, m1 = load_paired_metric(d3_path, "cond", "00_baseline_unsteered", attn_arm, "gen_tokens", is_3seed=False)
    print("\n=== D3 Cross-Lingual Deduplication (dropping idx=38) ===")
    for tag, idxs in [("Full N=40", sorted(m0)), ("Dedup N=39", [i for i in sorted(m0) if i != 38])]:
        diffs = [m1[i] - m0[i] for i in idxs]
        print(f"  {tag:12s} ({attn_arm}): delta={st.mean(diffs):+.2f}t, p={paired_bootstrap_p(diffs, B=args.B, seed=args.seed):.4f}")


if __name__ == "__main__":
    main()
