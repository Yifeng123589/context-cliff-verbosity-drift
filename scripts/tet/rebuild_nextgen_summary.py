#!/usr/bin/env python3
"""
Rebuild nextgen_master_summary.json and NEXTGEN_SUMMARY_REPORT.txt directly
from archived per-item JSONL files in results/tet_and_steering/paper1_nextgen_suite/.

Includes:
  - Stage 1 white-box attribution summaries (D2[0:20])
  - Stage 2 forward & reverse decode-time steering summaries (D2[20:100], N=80)
    with F1, Precision, Full Recall, SubHit, Tokens, Boilerplate%, paired
    two-sided bootstrap p-values (B=2,000, seed=42), and Holm-Bonferroni
    adjusted p_f1_holm across the m=7 primary forward arms (01..07)
  - Stage 3 3-seed stochastic sampling summaries (T=0.7, top_p=0.9, seeds {101,202,303},
    population SD ddof=0 across seeds)

Usage (from repository root):
    python scripts/tet/rebuild_nextgen_summary.py
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def mean(vals):
    return sum(vals) / len(vals)


def std_pop(vals):
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def paired_boot_4(base_vals, treat_vals, n_boot=2000, seed=42):
    diffs = [t - b for b, t in zip(base_vals, treat_vals)]
    obs = sum(diffs) / len(diffs)
    n = len(diffs)
    rng = random.Random(seed)
    ge0 = le0 = 0
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
        if s >= 0.0:
            ge0 += 1
        if s <= 0.0:
            le0 += 1
    boots.sort()
    p_one = (le0 / n_boot) if obs >= 0.0 else (ge0 / n_boot)
    p_two = min(1.0, max(1.0 / n_boot, 2.0 * p_one))
    return obs, p_two, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def holm_adjust(p_dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 4)
    return adj


def load_jsonl(p):
    recs = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def summarize_stage1(recs):
    by_ba = defaultdict(list)
    for r in recs:
        by_ba[(int(r["budget"]), r["arm"])].append(r)
    out = {}
    for (B, arm), lst in sorted(by_ba.items()):
        out[f"B{B}_{arm}"] = {
            "n": len(lst),
            "f1": round(mean([x["f1"] * 100.0 for x in lst]), 2),
            "full_rec": round(mean([x["full_rec"] * 100.0 for x in lst]), 2),
            "boil_pct": round(mean([x["is_boiler"] * 100.0 for x in lst]), 1),
            "A_net": round(mean([x["A_net"] for x in lst]), 3),
            "M_net": round(mean([x["M_net"] for x in lst]), 3),
            "z_exact": round(mean([x["z_exact"] for x in lst]), 3),
            "closure": round(mean([x["dla_closure_err"] for x in lst]), 5),
        }
    return out


def summarize_steering(recs, base_arm, n_boot=2000, seed=42):
    by_arm = defaultdict(dict)
    for r in recs:
        by_arm[r["arm"]][int(r["item_idx"])] = r
    out = {}
    primary_p = {}
    for arm in sorted(by_arm.keys()):
        amap = by_arm[arm]
        items = sorted(amap.keys())
        n = len(items)
        f1s = [amap[i]["f1"] * 100.0 for i in items]
        precs = [amap[i]["prec"] * 100.0 for i in items]
        recs_full = [amap[i]["full_rec"] * 100.0 for i in items]
        subs = [amap[i]["subhit"] * 100.0 for i in items]
        toks = [float(amap[i]["gen_tokens"]) for i in items]
        boils = [amap[i]["is_boiler"] * 100.0 for i in items]
        stat = {
            "n": n,
            "f1": round(mean(f1s), 2),
            "prec": round(mean(precs), 2),
            "full_rec": round(mean(recs_full), 2),
            "subhit": round(mean(subs), 2),
            "tok": round(mean(toks), 2),
            "boil_pct": round(mean(boils), 1),
        }
        ref_arm = "08_cap256_baseline" if ("cap256" in arm and "08_cap256_baseline" in by_arm) else base_arm
        ref_map = by_arm.get(ref_arm, {})
        if arm != ref_arm and ref_map:
            common = [i for i in items if i in ref_map]
            if common:
                df1, pf1, _, _ = paired_boot_4(
                    [ref_map[i]["f1"] * 100.0 for i in common],
                    [amap[i]["f1"] * 100.0 for i in common],
                    n_boot=n_boot,
                    seed=seed,
                )
                dprec, pprec, _, _ = paired_boot_4(
                    [ref_map[i]["prec"] * 100.0 for i in common],
                    [amap[i]["prec"] * 100.0 for i in common],
                    n_boot=n_boot,
                    seed=seed,
                )
                dtok, ptok, _, _ = paired_boot_4(
                    [float(ref_map[i]["gen_tokens"]) for i in common],
                    [float(amap[i]["gen_tokens"]) for i in common],
                    n_boot=n_boot,
                    seed=seed,
                )
                stat["delta_f1"] = round(df1, 2)
                stat["p_f1"] = round(pf1, 4)
                stat["delta_prec"] = round(dprec, 2)
                stat["p_prec"] = round(pprec, 4)
                stat["delta_tok"] = round(dtok, 2)
                stat["p_tok"] = round(ptok, 4)
                if arm[:2] in ("01", "02", "03", "04", "05", "06", "07"):
                    primary_p[arm] = pf1
        out[arm] = stat
    if primary_p:
        holm = holm_adjust(primary_p)
        for arm, ph in holm.items():
            out[arm]["p_f1_holm"] = ph
    return out


def summarize_sampling(recs):
    by_arm_seed = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_arm_seed[r["arm"]][int(r["seed"])].append(r)
    out = {}
    for arm, smap in sorted(by_arm_seed.items()):
        seed_f1s, seed_precs, seed_boils, seed_toks, seed_recs = [], [], [], [], []
        for sd, lst in sorted(smap.items()):
            seed_f1s.append(mean([x["f1"] * 100.0 for x in lst]))
            seed_precs.append(mean([x["prec"] * 100.0 for x in lst]))
            seed_boils.append(mean([x["is_boiler"] * 100.0 for x in lst]))
            seed_toks.append(mean([x["gen_tokens"] for x in lst]))
            seed_recs.append(mean([x["full_rec"] * 100.0 for x in lst]))
        out[arm] = {
            "n_seeds": len(smap),
            "f1_mean": round(mean(seed_f1s), 2),
            "f1_sd_pop": round(std_pop(seed_f1s), 2),
            "f1_sd": round(std_pop(seed_f1s), 2),
            "prec_mean": round(mean(seed_precs), 2),
            "full_rec_mean": round(mean(seed_recs), 2),
            "boil_mean": round(mean(seed_boils), 1),
            "boil_sd": round(std_pop(seed_boils), 1),
            "tok_mean": round(mean(seed_toks), 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Rebuild nextgen_master_summary.json & NEXTGEN_SUMMARY_REPORT.txt")
    ap.add_argument(
        "--suite_dir",
        default=str(Path(__file__).resolve().parents[2] / "results" / "tet_and_steering" / "paper1_nextgen_suite"),
    )
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    suite = Path(args.suite_dir)

    prev_path = suite / "nextgen_master_summary.json"
    prev_glm4 = {}
    if prev_path.exists():
        prev_master = json.loads(prev_path.read_text(encoding="utf-8"))
        prev_glm4 = prev_master.get("models", {}).get("glm4_9b", {})

    models = [
        ("gemma2_9b", "gemma-2-9b-it", 7500, "stage2_steer_fwd_B7500.jsonl", "stage2_steer_rev_B512.jsonl", "stage3_sampling_B7500.jsonl"),
        ("qwen25_7b", "Qwen2.5-7B-Instruct", 16000, None, None, "stage3_sampling_B16000.jsonl"),
        ("qwen3_8b", "Qwen3-8B", 30000, "stage2_steer_fwd_B30000.jsonl", "stage2_steer_rev_B512.jsonl", "stage3_sampling_B30000.jsonl"),
        ("glm4_9b", "GLM-4-9B-0414", 30000, "stage2_steer_fwd_B30000.jsonl", "stage2_steer_rev_B512_from30000.jsonl", "stage3_sampling_B30000.jsonl"),
        ("gemma3_12b", "gemma-3-12b-it", 30000, "stage2_steer_fwd_B30000.jsonl", "stage2_steer_rev_B512.jsonl", "stage3_sampling_B30000.jsonl"),
    ]

    master = {
        "meta": {
            "rebuilt_from_raw_jsonl": True,
            "models_included": [m[0] for m in models],
            "sd_convention": "population SD across seeds {101, 202, 303} (ddof=0)",
            "bootstrap": f"two-sided paired bootstrap, n_boot={args.B}, seed={args.seed}; p_f1_holm across m=7 primary forward arms (01..07)",
        },
        "models": {},
        "skipped_errors": [
            {
                "scope": "moonlight_16b:load",
                "error": "Moonlight-16B-A3B-Instruct remote-code incompatible with transformers 5.x (is_torch_fx_available removed); excluded.",
            }
        ],
    }

    total_rows = 0
    for tag, mdir_name, steer_b, fwd_f, rev_f, samp_f in models:
        mdir = suite / tag
        mdata = {"model_dir": mdir_name, "status": "completed", "steer_budget": steer_b}
        if tag == "glm4_9b" and "depth_rcos_10bin" in prev_glm4:
            mdata["depth_rcos_10bin"] = prev_glm4["depth_rcos_10bin"]
            mdata["depth_mcos_10bin"] = prev_glm4["depth_mcos_10bin"]

        s1_p = mdir / "stage1_whitebox.jsonl"
        if s1_p.exists():
            recs = load_jsonl(s1_p)
            total_rows += len(recs)
            mdata["stage1"] = summarize_stage1(recs)

        if fwd_f and (mdir / fwd_f).exists():
            recs = load_jsonl(mdir / fwd_f)
            total_rows += len(recs)
            mdata["stage2_fwd"] = summarize_steering(recs, "00_baseline", n_boot=args.B, seed=args.seed)

        if rev_f and (mdir / rev_f).exists():
            recs = load_jsonl(mdir / rev_f)
            total_rows += len(recs)
            mdata["stage2_rev"] = summarize_steering(recs, "r00_baseline_512", n_boot=args.B, seed=args.seed)

        if samp_f and (mdir / samp_f).exists():
            recs = load_jsonl(mdir / samp_f)
            total_rows += len(recs)
            mdata["stage3_sampling"] = summarize_sampling(recs)

        if tag == "glm4_9b":
            for fname, key, b_arm, fn in [
                ("stage2_steer_fwd_B16000.jsonl", "stage2_fwd_B16000", "00_baseline", "steer"),
                ("stage2_steer_rev_B512.jsonl", "stage2_rev_from16000", "r00_baseline_512", "steer"),
                ("stage3_sampling_B16000.jsonl", "stage3_sampling_B16000", None, "samp"),
            ]:
                fp = mdir / fname
                if fp.exists():
                    recs = load_jsonl(fp)
                    total_rows += len(recs)
                    mdata[key] = (
                        summarize_steering(recs, b_arm, n_boot=args.B, seed=args.seed)
                        if fn == "steer"
                        else summarize_sampling(recs)
                    )
        master["models"][tag] = mdata

    master["meta"]["total_jsonl_rows_summarized"] = total_rows

    lines = [
        "=" * 108,
        "NEXT-GENERATION SUITE SUMMARY REPORT (ALL 5 MODELS REBUILT FROM RAW JSONL)",
        f"Total JSONL records summarized: {total_rows}",
        "=" * 108,
    ]
    for tag, mdata in master["models"].items():
        lines.append(f"\n>>> MODEL: {tag} ({mdata['model_dir']}) | status={mdata['status']} | primary_steer_budget={mdata['steer_budget']}")
        if "stage1" in mdata:
            lines.append("  [Stage 1: D2[0:20] White-Box Unified Harness]")
            for k, st in mdata["stage1"].items():
                lines.append(
                    f"    {k:18s} (n={st['n']:2d}) | F1={st['f1']:5.1f}% Rec={st['full_rec']:5.1f}% Boil={st['boil_pct']:5.1f}% | "
                    f"A={st['A_net']:+6.2f} M={st['M_net']:+6.2f} z={st['z_exact']:+6.2f} | clos={st['closure']:.4f}"
                )
        for label, key in [
            (f"Stage 2-FWD: Held-Out D2[20:100] @ B={mdata['steer_budget']}", "stage2_fwd"),
            ("Stage 2-FWD (Earlier Run): Held-Out D2[20:100] @ B=16000", "stage2_fwd_B16000"),
            ("Stage 2-REV: Held-Out D2[20:100] @ B=512 (Primary Vector)", "stage2_rev"),
            ("Stage 2-REV (16k-Fit Vector): Held-Out D2[20:100] @ B=512", "stage2_rev_from16000"),
        ]:
            if key in mdata:
                lines.append(f"  [{label}]")
                for arm, st in mdata[key].items():
                    if "delta_f1" in st:
                        h_str = f", pH={st['p_f1_holm']:.4f}" if "p_f1_holm" in st else ""
                        df = f" ({st['delta_f1']:+.2f}, p={st['p_f1']:.4f}{h_str})"
                    else:
                        df = ""
                    lines.append(
                        f"    {arm:26s} | F1={st['f1']:5.2f}%{df:34s} | Prec={st['prec']:5.1f}% | Rec={st['full_rec']:5.1f}% | Tok={st['tok']:5.2f} | Boil={st['boil_pct']:5.1f}%"
                    )
        for label, key in [
            (f"Stage 3: 3-Seed Sampling @ B={mdata['steer_budget']} (T=0.7, top_p=0.9, N=80, pop SD ddof=0)", "stage3_sampling"),
            ("Stage 3 (Earlier Run): 3-Seed Sampling @ B=16000 (T=0.7, top_p=0.9, N=80, pop SD ddof=0)", "stage3_sampling_B16000"),
        ]:
            if key in mdata:
                lines.append(f"  [{label}]")
                for arm, st in mdata[key].items():
                    lines.append(
                        f"    {arm:18s} | F1={st['f1_mean']:5.2f}+-{st['f1_sd']:.2f}% | Prec={st['prec_mean']:5.1f}% | "
                        f"Rec={st['full_rec_mean']:5.1f}% | Boil={st['boil_mean']:5.1f}+-{st['boil_sd']:.1f}% | Tok={st['tok_mean']:5.2f}"
                    )

    (suite / "nextgen_master_summary.json").write_text(json.dumps(master, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (suite / "NEXTGEN_SUMMARY_REPORT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REBUILT] nextgen_master_summary.json & NEXTGEN_SUMMARY_REPORT.txt ({total_rows} JSONL rows across {len(models)} models)")


if __name__ == "__main__":
    main()
