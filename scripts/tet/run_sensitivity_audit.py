#!/usr/bin/env python3
"""
Reproducible full-arm sensitivity, MLP-vs-Attention, precision, and strict D1 audit.

Computes two-sided item-level paired bootstrap statistics (default B=2,000, seed=42)
with 95% percentile CIs and Holm-Bonferroni family-wise adjustment directly from
archived per-item JSONL files under:
  - Full split        : D2[20:100] (N=80), D3[0:40] (N=40)
  - Deduplicated split: D2[20:100] \\ {95} (N=79), D3[0:40] \\ {38} (N=39)
  - Clean split       : D2[50:100] (N=50, zero overlap with exploratory D2[20:50])
  - Clean+Dedup split : D2[50:100] \\ {95} (N=49)

For 3-seed stochastic sampling (seeds {101, 202, 303}), outputs are first averaged
across seeds within each item_idx, and paired bootstrap resampling is performed
strictly at the item level.

Usage (from repository root):
    python scripts/tet/run_sensitivity_audit.py
"""
import argparse
import json
import random
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


def paired_bootstrap_stats(diffs, B=2000, seed=42):
    rng = random.Random(seed)
    n = len(diffs)
    obs = sum(diffs) / n
    if n == 0:
        return 0.0, 1.0, 0.0, 0.0
    boots = []
    le0 = ge0 = 0
    for _ in range(B):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
        if s <= 0.0:
            le0 += 1
        if s >= 0.0:
            ge0 += 1
    boots.sort()
    if obs == 0.0:
        p_two = 1.0
    else:
        p_one = (le0 / B) if obs > 0.0 else (ge0 / B)
        p_two = min(1.0, max(1.0 / B, 2.0 * p_one))
    return obs, p_two, boots[int(0.025 * B)], boots[int(0.975 * B)]


def holm_adjust(p_dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def load_arm_metric(path, arm_key, arm_name, metric, is_3seed=False):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if is_3seed:
        bucket = defaultdict(list)
        for r in rows:
            if r[arm_key] == arm_name:
                bucket[int(r["item_idx"])].append(float(r[metric]))
        return {k: st.mean(v) for k, v in bucket.items()}
    return {int(r["item_idx"]): float(r[metric]) for r in rows if r[arm_key] == arm_name}


def d2_splits(all_idx):
    return [
        ("Full N=80", all_idx),
        ("Dedup N=79", [i for i in all_idx if i != 95]),
        ("Clean N=50", [i for i in all_idx if i >= 50]),
        ("Clean+Dedup N=49", [i for i in all_idx if i >= 50 and i != 95]),
    ]


def audit_nextgen_forward_model(label, path, B, seed):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    by_arm = defaultdict(dict)
    for r in rows:
        by_arm[r["arm"]][int(r["item_idx"])] = r
    arms = sorted(by_arm.keys())
    print(f"\n--- {label} ({path.name}) | All Arms (incl. Null/Negative & Controls) ---")
    print(
        f"{'Arm':26s} {'Role':8s} | {'Full N=80 dF1 (p / pH)':26s} | {'Clean N=50 dF1 (p / pH)':26s} | "
        f"{'Clean+Ded N=49 dF1 (p)':23s} | {'Prec(Full/Cln)':14s} | {'FullRec(F/C)':12s}"
    )
    print("-" * 145)

    # First pass: compute raw p-values per split for primary family (01..07)
    split_keys = ["Full", "Dedup", "Clean", "CleanDedup"]
    p_primary = {sk: {} for sk in split_keys}
    cache = {}
    for arm in arms:
        if arm in ("00_baseline", "08_cap256_baseline"):
            continue
        ref = "08_cap256_baseline" if ("cap256" in arm and "08_cap256_baseline" in by_arm) else "00_baseline"
        common = sorted(set(by_arm[arm]) & set(by_arm[ref]))
        sp_map = {
            "Full": common,
            "Dedup": [i for i in common if i != 95],
            "Clean": [i for i in common if i >= 50],
            "CleanDedup": [i for i in common if i >= 50 and i != 95],
        }
        cache[arm] = {}
        for sk, idxs in sp_map.items():
            diffs = [100.0 * (by_arm[arm][i]["f1"] - by_arm[ref][i]["f1"]) for i in idxs]
            obs, p, lo, hi = paired_bootstrap_stats(diffs, B=B, seed=seed)
            cache[arm][sk] = (obs, p, lo, hi)
            if arm[:2] in ("01", "02", "03", "04", "05", "06", "07"):
                p_primary[sk][arm] = p

    holm_map = {sk: holm_adjust(p_primary[sk]) for sk in split_keys}

    # Print baseline row first
    for base_arm in ("00_baseline", "08_cap256_baseline"):
        if base_arm not in by_arm:
            continue
        idxs_f = sorted(by_arm[base_arm])
        idxs_c = [i for i in idxs_f if i >= 50]
        f1_f = 100.0 * st.mean(by_arm[base_arm][i]["f1"] for i in idxs_f)
        f1_c = 100.0 * st.mean(by_arm[base_arm][i]["f1"] for i in idxs_c)
        pr_f = 100.0 * st.mean(by_arm[base_arm][i]["prec"] for i in idxs_f)
        pr_c = 100.0 * st.mean(by_arm[base_arm][i]["prec"] for i in idxs_c)
        rc_f = 100.0 * st.mean(by_arm[base_arm][i]["full_rec"] for i in idxs_f)
        rc_c = 100.0 * st.mean(by_arm[base_arm][i]["full_rec"] for i in idxs_c)
        print(
            f"{base_arm:26s} {'BASE':8s} | {'F1=' + f'{f1_f:5.2f}%':26s} | {'F1=' + f'{f1_c:5.2f}%':26s} | "
            f"{'---':23s} | {pr_f:5.1f}/{pr_c:5.1f}%  | {rc_f:5.1f}/{rc_c:5.1f}%"
        )

    for arm in arms:
        if arm in ("00_baseline", "08_cap256_baseline"):
            continue
        role = "CONTROL" if ("ctrl" in arm or "prompt" in arm) else "PRIMARY"
        if "cap256" in arm:
            role = "CAP256"
        o_f, p_f, _, _ = cache[arm]["Full"]
        o_c, p_c, _, _ = cache[arm]["Clean"]
        o_cd, p_cd, _, _ = cache[arm]["CleanDedup"]
        ph_f = f"{holm_map['Full'][arm]:.4f}" if arm in holm_map["Full"] else "  n/a "
        ph_c = f"{holm_map['Clean'][arm]:.4f}" if arm in holm_map["Clean"] else "  n/a "
        idxs_f = sorted(by_arm[arm])
        idxs_c = [i for i in idxs_f if i >= 50]
        pr_f = 100.0 * st.mean(by_arm[arm][i]["prec"] for i in idxs_f)
        pr_c = 100.0 * st.mean(by_arm[arm][i]["prec"] for i in idxs_c)
        rc_f = 100.0 * st.mean(by_arm[arm][i]["full_rec"] for i in idxs_f)
        rc_c = 100.0 * st.mean(by_arm[arm][i]["full_rec"] for i in idxs_c)
        c1 = f"{o_f:+6.2f} ({p_f:.4f}/{ph_f})"
        c2 = f"{o_c:+6.2f} ({p_c:.4f}/{ph_c})"
        c3 = f"{o_cd:+6.2f} ({p_cd:.4f})"
        print(
            f"{arm:26s} {role:8s} | {c1:26s} | {c2:26s} | {c3:23s} | {pr_f:5.1f}/{pr_c:5.1f}%  | {rc_f:5.1f}/{rc_c:5.1f}%"
        )


def run_strict_d1_audit(repo_root):
    gold_path = repo_root / "data" / "gold_fill_v4.json"
    cliff_dir = repo_root / "results" / "controlled_cliff"
    if not gold_path.exists() or not cliff_dir.exists():
        return
    gold_d1 = json.loads(gold_path.read_text(encoding="utf-8"))["questions"]
    qmap = {q["id"]: q for q in gold_d1}

    def norm(s):
        s = (s or "").strip().strip("。．.；;，,！!？?\"'“”‘’「」")
        return re.sub(r"\s+", "", s)

    def cjk_f1(pred, gold):
        p, g = norm(pred), norm(gold)
        if not p or not g:
            return 0.0
        common = sum((Counter(p) & Counter(g)).values())
        if common == 0:
            return 0.0
        pr, rc = common / len(p), common / len(g)
        return 2.0 * pr * rc / (pr + rc)

    strict_aliases = {
        "Q1": ["外港押铺货架", "外港押铺", "押铺货架", "外港当铺", "当铺货架", "押铺木架", "外港押铺木架"],
        "Q2": ["背面左手指印", "背面拇指印", "背面左拇指印", "左手指印", "左拇指印", "左拇指指印", "左手拇指印", "左手拇指指印", "左手大拇指印"],
        "Q4": ["约期内未沉没", "未沉没", "未沉", "没沉", "没有沉", "不沉", "船不沉", "安全返航", "安返", "若安返"],
        "Q5": ["醉酒典当", "典当", "送去典当", "拿到押铺", "当掉", "押给押铺", "押进押铺", "押进外港押铺", "押入押铺", "典给押铺", "典进押铺", "换酒典当", "典给当铺"],
        "Q6": ["仿蜡作坊", "仿制回声白蜡作坊", "假蜡作坊", "仿制白蜡作坊", "同宗同源作坊", "仿蜡坊", "造假蜡的作坊", "假白蜡作坊"],
        "Q7": ["密约连带人", "连带追索对象", "连带追索人", "连带人"],
        "Q10": ["阅讫"],
        "Q11": ["右后蹄底", "右后蹄"],
        "Q12": ["黑醋"],
        "Q13": ["自劾"],
        "Q14": ["二十三格", "23格", "二十三", "23"],
        "Q15": ["盐一撮", "一撮盐"],
    }
    refusal_subs = ["不能确定", "无法确定", "无法判断", "不确定", "未提及", "没有提到", "无相关信息"]

    def strict_match(qid, pred):
        a = norm(pred)
        if not a or len(a) > 40 or any(r in a for r in refusal_subs):
            return False
        if qid == "Q3":
            return ("左" in a and "右" in a and ("豁口" in a or "缺口" in a)) or any(
                k in a for k in ("双缺口", "两个豁口", "两个缺口", "两豁口", "两处缺口")
            )
        if qid == "Q8":
            if "能不能" in a:
                return False
            return a in ("不能", "无法模仿", "不能模仿", "不可以", "不能再模仿笔迹", "不能模仿笔迹") or (
                a.startswith("不能") and "确定" not in a
            )
        if qid == "Q9":
            return "月牌" in a and "裂牌" in a
        if qid == "Q16":
            return ("左" in a and "右" in a) and any(k in a for k in ("刮", "抹", "平", "去", "削")) and (
                "留" in a or "保留" in a
            )
        return any(norm(c) in a for c in strict_aliases[qid])

    print("\n" + "=" * 96)
    print("SECTION 4: D1_novel Strict Re-Scoring Audit (Disabling Loose Short-Substring Aliases)")
    print("=" * 96)
    for mtag in ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"]:
        paths = [cliff_dir / f"cliff_ckpt_{mtag}.jsonl"]
        extra = cliff_dir / f"cliff_ckpt_{mtag}_24k30k.jsonl"
        if extra.exists():
            paths.append(extra)
        by_b = defaultdict(list)
        for p in paths:
            if not p.exists():
                continue
            for ln in p.open(encoding="utf-8"):
                r = json.loads(ln)
                if r.get("ds") != "D1_novel":
                    continue
                by_b[int(r["budget"])].append(
                    (int(r["score"] > 0.5), int(strict_match(r["sid"], r["pred"])), cjk_f1(r["pred"], qmap[r["sid"]]["gold"]))
                )
        long_o, long_s, long_f = [], [], []
        for b in sorted(by_b):
            if b >= 5000:
                lst = by_b[b]
                long_o.append(100.0 * sum(x[0] for x in lst) / len(lst))
                long_s.append(100.0 * sum(x[1] for x in lst) / len(lst))
                long_f.append(100.0 * sum(x[2] for x in lst) / len(lst))
        print(
            f"  {mtag:24s} | Mean B>=5k ({len(long_o)} budgets): "
            f"orig={st.mean(long_o):5.1f}% | strict={st.mean(long_s):5.1f}% | charF1={st.mean(long_f):5.1f}%"
        )


def main():
    ap = argparse.ArgumentParser(description="Full-arm post-hoc sensitivity, MLP-vs-Attn, and D1 strictness audit")
    ap.add_argument(
        "--results_dir",
        default=str(Path(__file__).resolve().parents[2] / "results" / "tet_and_steering"),
        help="Path to results/tet_and_steering directory",
    )
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    base = Path(args.results_dir)
    repo_root = base.parents[1]

    print("=" * 145)
    print(f"SECTION 1: FULL-ARM SENSITIVITY AUDIT (B={args.B}, seed={args.seed}, Holm pH over m=7 primary arms 01..07)")
    print("=" * 145)
    for label, rel in [
        ("Qwen3-8B @ 30k", "paper1_nextgen_suite/qwen3_8b/stage2_steer_fwd_B30000.jsonl"),
        ("GLM-4-9B @ 30k", "paper1_nextgen_suite/glm4_9b/stage2_steer_fwd_B30000.jsonl"),
        ("Gemma-2-9B @ 7.5k", "paper1_nextgen_suite/gemma2_9b/stage2_steer_fwd_B7500.jsonl"),
        ("Gemma-3-12B @ 30k", "paper1_nextgen_suite/gemma3_12b/stage2_steer_fwd_B30000.jsonl"),
    ]:
        p = base / rel
        if p.exists():
            audit_nextgen_forward_model(label, p, args.B, args.seed)

    # Key 3-seed sampling & reverse checks
    extra_specs = [
        ("Qwen2.5-7B@16k 3-seed F1", base / "paper1_nextgen_suite/qwen25_7b/stage3_sampling_B16000.jsonl", "arm", "baseline", "late_mlp_neg10", "f1", 100.0, True),
        ("Qwen2.5-7B@16k 3-seed Prec", base / "paper1_nextgen_suite/qwen25_7b/stage3_sampling_B16000.jsonl", "arm", "baseline", "late_mlp_neg10", "prec", 100.0, True),
        ("Qwen2.5-7B@512 Rev+1.5v F1", base / "steering_7b_d2_d3/causal_reverse_7b_d2_512/steering_runs.jsonl", "cond", "00_short_baseline_unsteered", "03_inject_mlp_late_a-1.5", "f1", 100.0, False),
        ("Qwen3-8B@30k 3-seed F1", base / "paper1_nextgen_suite/qwen3_8b/stage3_sampling_B30000.jsonl", "arm", "baseline", "late_mlp_neg10", "f1", 100.0, True),
        ("Gemma-2-9B@7.5k Late-MLP Boil", base / "paper1_nextgen_suite/gemma2_9b/stage2_steer_fwd_B7500.jsonl", "arm", "00_baseline", "02_late_mlp_neg10", "is_boiler", 100.0, False),
        ("Gemma-2-9B@512 Rev+1.5v F1", base / "paper1_nextgen_suite/gemma2_9b/stage2_steer_rev_B512.jsonl", "arm", "r00_baseline_512", "r02_late_mlp_pos15", "f1", 100.0, False),
    ]
    print("\n--- Additional 3-Seed Sampling, Reverse Injection & Boilerplate Checks ---")
    print(f"{'Comparison':30s} | {'Full N=80':20s} | {'Dedup N=79':20s} | {'Clean N=50':20s} | {'Clean+Dedup N=49':20s}")
    print("-" * 122)
    for label, path, akey, a0, a1, met, scale, is_3s in extra_specs:
        if not path.exists():
            continue
        m0 = load_arm_metric(path, akey, a0, met, is_3seed=is_3s)
        m1 = load_arm_metric(path, akey, a1, met, is_3seed=is_3s)
        common = sorted(set(m0) & set(m1))
        cells = []
        for _, idxs in d2_splits(common):
            diffs = [scale * (m1[i] - m0[i]) for i in idxs]
            obs, p, _, _ = paired_bootstrap_stats(diffs, B=args.B, seed=args.seed)
            cells.append(f"{obs:+6.2f} (p={p:.4f})")
        print(f"{label:30s} | {cells[0]:20s} | {cells[1]:20s} | {cells[2]:20s} | {cells[3]:20s}")

    print("\n" + "=" * 122)
    print("SECTION 2: DIRECT PAIRED MLP vs. LATE-ATTENTION & MLP vs. TAIL-SCHEMA CONTRASTS")
    print("=" * 122)
    pair_specs = [
        ("Qwen2.5-7B@16k (N=30) Late-MLP vs Late-Attn F1", base / "steering_7b_d2_d3/causal_steer_7b_d2/steering_runs.jsonl", "cond", "02_mlp_late_len_sub_a1.0", "10_ctrl_attn_late_a1.0", "f1", 100.0),
        ("Qwen3-8B@30k Late-MLP vs Late-Attn F1", base / "paper1_nextgen_suite/qwen3_8b/stage2_steer_fwd_B30000.jsonl", "arm", "02_late_mlp_neg10", "06_ctrl_late_attn", "f1", 100.0),
        ("Qwen3-8B@30k Late-MLP vs Late-Attn Prec", base / "paper1_nextgen_suite/qwen3_8b/stage2_steer_fwd_B30000.jsonl", "arm", "02_late_mlp_neg10", "06_ctrl_late_attn", "prec", 100.0),
        ("Qwen3-8B@30k Late-MLP vs tail_schema FullRec", base / "paper1_nextgen_suite/qwen3_8b/stage2_steer_fwd_B30000.jsonl", "arm", "02_late_mlp_neg10", "10_prompt_tail_schema", "full_rec", 100.0),
        ("GLM-4-9B@30k Mid-MLP vs Late-Attn F1", base / "paper1_nextgen_suite/glm4_9b/stage2_steer_fwd_B30000.jsonl", "arm", "04_mid_mlp_neg10", "06_ctrl_late_attn", "f1", 100.0),
        ("GLM-4-9B@30k Early-MLP vs Late-Attn F1", base / "paper1_nextgen_suite/glm4_9b/stage2_steer_fwd_B30000.jsonl", "arm", "05_ctrl_early_mlp", "06_ctrl_late_attn", "f1", 100.0),
        ("GLM-4-9B@30k Late-MLP vs Late-Attn F1", base / "paper1_nextgen_suite/glm4_9b/stage2_steer_fwd_B30000.jsonl", "arm", "02_late_mlp_neg10", "06_ctrl_late_attn", "f1", 100.0),
        ("Gemma-2-9B@7.5k Late-MLP vs Late-Attn F1", base / "paper1_nextgen_suite/gemma2_9b/stage2_steer_fwd_B7500.jsonl", "arm", "02_late_mlp_neg10", "06_ctrl_late_attn", "f1", 100.0),
        ("Gemma-2-9B@7.5k Late-MLP vs Late-Attn Boil", base / "paper1_nextgen_suite/gemma2_9b/stage2_steer_fwd_B7500.jsonl", "arm", "02_late_mlp_neg10", "06_ctrl_late_attn", "is_boiler", 100.0),
        ("Gemma-3-12B@30k Late-MLP vs Late-Attn F1", base / "paper1_nextgen_suite/gemma3_12b/stage2_steer_fwd_B30000.jsonl", "arm", "02_late_mlp_neg10", "06_ctrl_late_attn", "f1", 100.0),
        ("Qwen2.5-7B D3 CrossLing Late-MLP vs Late-Attn F1", base / "steering_7b_d2_d3/causal_steer_7b_d3_crosslingual/steering_runs.jsonl", "cond", "02_mlp_late_len_sub_a1.0", "10_ctrl_attn_late_a1.0", "f1", 100.0),
    ]
    for label, path, akey, a_a, a_b, met, scale in pair_specs:
        if not path.exists():
            continue
        ma = load_arm_metric(path, akey, a_a, met)
        mb = load_arm_metric(path, akey, a_b, met)
        common = sorted(set(ma) & set(mb))
        if len(common) == 80:
            splits = [("Full N=80", common), ("Clean N=50", [i for i in common if i >= 50]), ("Clean+Ded N=49", [i for i in common if i >= 50 and i != 95])]
        elif len(common) == 40:
            splits = [("Full N=40", common), ("Dedup N=39", [i for i in common if i != 38])]
        else:
            splits = [(f"Full N={len(common)}", common)]
        parts = []
        for sname, idxs in splits:
            diffs = [scale * (ma[i] - mb[i]) for i in idxs]
            obs, p, lo, hi = paired_bootstrap_stats(diffs, B=args.B, seed=args.seed)
            parts.append(f"{sname}: {obs:+6.2f} [{lo:+5.1f},{hi:+5.1f}] p={p:.4f}")
        print(f"  {label:48s} | " + " | ".join(parts))

    print("\n" + "=" * 96)
    print("SECTION 3: D3 CROSS-LINGUAL FULL AUDIT (Full N=40 vs Dedup N=39, incl. Null/Negative F1)")
    print("=" * 96)
    d3_path = base / "steering_7b_d2_d3" / "causal_steer_7b_d3_crosslingual" / "steering_runs.jsonl"
    if d3_path.exists():
        for arm_name in ("02_mlp_late_len_sub_a1.0", "10_ctrl_attn_late_a1.0"):
            for met, sc, unit in [("f1", 100.0, "F1"), ("gen_tokens", 1.0, "tok")]:
                m0 = load_arm_metric(d3_path, "cond", "00_baseline_unsteered", met)
                m1 = load_arm_metric(d3_path, "cond", arm_name, met)
                common = sorted(set(m0) & set(m1))
                out_p = []
                for tag, idxs in [("Full N=40", common), ("Dedup N=39", [i for i in common if i != 38])]:
                    obs, p, lo, hi = paired_bootstrap_stats([sc * (m1[i] - m0[i]) for i in idxs], B=args.B, seed=args.seed)
                    out_p.append(f"{tag}: {obs:+6.2f} [{lo:+5.1f},{hi:+5.1f}] p={p:.4f}")
                print(f"  {arm_name:28s} ({unit:3s}) | " + " | ".join(out_p))

    run_strict_d1_audit(repo_root)


if __name__ == "__main__":
    main()
