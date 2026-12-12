"""Cross-Model Residual-Stream Takeover & Bifurcation Analyzer for TET v2.0.

Answers the core research question across model scales & families
(e.g., Qwen2.5-{0.5B, 3B, 7B, 14B}-Instruct vs. Meta-Llama-3.1-8B-Instruct):
  "When attention is universally diluted at long context, WHO takes over the residual stream
   (Attention vs. MLP boilerplate prior), at WHICH relative depth (0%..100%), and WHY do
   7B/14B drift while 3B and Llama-3.1-8B remain stable?"

Works BOTH on the Ubuntu GPU server (with PyTorch/safetensors for Step-0 vector bifurcation)
AND locally on Windows/Mac (pure Python fallback for all JSONL takeover metrics).

Usage:
    python analyze_takeover.py /media/a/AI/tet_traces/takeover_d2 --out_json takeover_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    import torch
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

try:
    from safetensors.torch import load_file as _load_safetensors
    HAS_SAFETENSORS = True
except Exception:
    HAS_SAFETENSORS = False


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _bin_10(vals: list[float]) -> list[float]:
    n = len(vals)
    if n == 0:
        return [0.0] * 10
    out: list[float] = []
    for b in range(10):
        i0 = int(math.floor((b * n) / 10.0))
        i1 = max(i0 + 1, int(math.ceil(((b + 1) * n) / 10.0)))
        sl = vals[i0 : min(i1, n)]
        out.append(round(sum(sl) / len(sl), 4) if sl else 0.0)
    return out


def _load_probe_tensors(run_dir: Path) -> dict[str, Any] | None:
    if not HAS_TORCH:
        return None
    st_path = run_dir / "takeover_probe.safetensors"
    if st_path.exists() and HAS_SAFETENSORS:
        return _load_safetensors(str(st_path))
    pt_path = run_dir / "takeover_probe.pt"
    if pt_path.exists():
        return torch.load(pt_path, map_location="cpu", weights_only=True)
    return None


def _cosine_vec_pair(a: Any, b: Any) -> list[float]:
    """Row-wise cosine similarity between two (K, D) torch tensors."""
    af = a.float()
    bf = b.float()
    num = (af * bf).sum(dim=-1)
    den = (af.norm(dim=-1) * bf.norm(dim=-1)).clamp_min(1e-12)
    return (num / den).cpu().tolist()


def analyze_root(root_dir: Path, short_budget: int = 512) -> dict[str, Any]:
    meta_paths = sorted(root_dir.rglob("meta.json"))
    if not meta_paths:
        raise FileNotFoundError(f"No meta.json found under {root_dir}")

    # Group runs by (model_name, arm, budget) and by (model_name, arm, sid) for paired bifurcation
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    paired_probes: dict[tuple[str, str, str], dict[int, Path]] = defaultdict(dict)
    model_arch: dict[str, dict[str, Any]] = {}

    for mp in meta_paths:
        rdir = mp.parent
        steps_p = rdir / "steps.jsonl"
        if not steps_p.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        em = meta.get("extra_meta", {})
        model_name = meta.get("model_name", rdir.parent.name)
        arm = em.get("arm", "single")
        budget = int(em.get("budget_target", meta.get("prompt_tokens", 0)))
        sid = str(em.get("sid", rdir.name))
        model_arch[model_name] = meta.get("arch", {})

        lines = [l for l in steps_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            continue
        steps = [json.loads(l) for l in lines]
        s0 = steps[0]

        # Extract v2 takeover_summary (or synthesize basic fallback from v1)
        ts0 = s0.get("takeover_summary")
        if ts0 is None:
            sum_ac = sum(s0["dla"]["attn_chosen"])
            sum_mc = sum(s0["dla"]["mlp_chosen"])
            den = sum(abs(x) for x in s0["dla"]["attn_chosen"]) + sum(abs(x) for x in s0["dla"]["mlp_chosen"]) + 1e-6
            ts0 = {
                "sum_attn_chosen": sum_ac,
                "sum_mlp_chosen": sum_mc,
                "mlp_takeover_index": (sum_mc - sum_ac) / den,
                "sum_attn_gold": 0.0,
                "sum_mlp_gold": 0.0,
                "sum_attn_boiler": 0.0,
                "sum_mlp_boiler": 0.0,
                "late_mlp_boiler": 0.0,
                "late_attn_gold": 0.0,
                "mean_attn_mlp_cos": 0.0,
                "late_attn_mlp_cos": 0.0,
                "sum_attn_margin": 0.0,
                "sum_mlp_margin": 0.0,
            }

        # Step-0 semantic zone averages across all layers
        lzm0 = s0["attention"]["layer_zone_mass"]
        z0 = {z: mean([d.get(z, 0.0) for d in lzm0]) for z in ("bos_sink", "system", "evidence", "distractor", "tail_instr")}

        # All-step average MLP takeover index
        all_mlp_tk = []
        for st in steps:
            t_s = st.get("takeover_summary")
            if t_s:
                all_mlp_tk.append(t_s["mlp_takeover_index"])

        qa = meta.get("qa_scores", {})
        rec = {
            "run_dir": str(rdir),
            "sid": sid,
            "G": meta.get("generated_tokens", len(steps)),
            "f1": qa.get("first_line", {}).get("f1", 0.0),
            "full_recall": qa.get("full_text", {}).get("recall", 0.0),
            "subhit": qa.get("full_text", {}).get("subhit", 0.0),
            "step0_is_boiler": float(bool(s0.get("is_boilerplate_token", False))),
            "step0_entropy": s0.get("entropy_bits", 0.0),
            "avg_entropy": mean([st.get("entropy_bits", 0.0) for st in steps]),
            "z0": z0,
            "ts0": ts0,
            "all_mlp_takeover": mean(all_mlp_tk) if all_mlp_tk else ts0["mlp_takeover_index"],
            "depth_bins_10": s0.get("depth_bins_10", {}),
        }
        groups[(model_name, arm, budget)].append(rec)
        paired_probes[(model_name, arm, sid)][budget] = rdir

    # 1. Aggregate scorecard
    scorecard: list[dict[str, Any]] = []
    depth_profiles: dict[str, dict[str, list[float]]] = {}

    for (model_name, arm, budget) in sorted(groups.keys()):
        recs = groups[(model_name, arm, budget)]
        n = len(recs)
        row = {
            "model": model_name,
            "layers": model_arch.get(model_name, {}).get("num_layers"),
            "arm": arm,
            "budget": budget,
            "n": n,
            "G_avg": round(mean([r["G"] for r in recs]), 2),
            "f1_pct": round(mean([r["f1"] for r in recs]) * 100, 2),
            "full_rec_pct": round(mean([r["full_recall"] for r in recs]) * 100, 2),
            "subhit_pct": round(mean([r["subhit"] for r in recs]) * 100, 2),
            "step0_boiler_pct": round(mean([r["step0_is_boiler"] for r in recs]) * 100, 1),
            "s0_sys_attn_pct": round(mean([r["z0"]["system"] for r in recs]) * 100, 2),
            "s0_evid_attn_pct": round(mean([r["z0"]["evidence"] for r in recs]) * 100, 2),
            "s0_bos_attn_pct": round(mean([r["z0"]["bos_sink"] for r in recs]) * 100, 2),
            "s0_tail_attn_pct": round(mean([r["z0"]["tail_instr"] for r in recs]) * 100, 2),
            "s0_attn_chosen_dla": round(mean([r["ts0"]["sum_attn_chosen"] for r in recs]), 3),
            "s0_mlp_chosen_dla": round(mean([r["ts0"]["sum_mlp_chosen"] for r in recs]), 3),
            "s0_mlp_takeover_idx": round(mean([r["ts0"]["mlp_takeover_index"] for r in recs]), 3),
            "all_mlp_takeover_idx": round(mean([r["all_mlp_takeover"] for r in recs]), 3),
            "s0_attn_gold_dla": round(mean([r["ts0"]["sum_attn_gold"] for r in recs]), 3),
            "s0_mlp_gold_dla": round(mean([r["ts0"]["sum_mlp_gold"] for r in recs]), 3),
            "s0_attn_boiler_dla": round(mean([r["ts0"]["sum_attn_boiler"] for r in recs]), 3),
            "s0_mlp_boiler_dla": round(mean([r["ts0"]["sum_mlp_boiler"] for r in recs]), 3),
            "s0_late_mlp_boiler_dla": round(mean([r["ts0"]["late_mlp_boiler"] for r in recs]), 3),
            "s0_late_attn_gold_dla": round(mean([r["ts0"]["late_attn_gold"] for r in recs]), 3),
            "s0_attn_mlp_cos": round(mean([r["ts0"]["mean_attn_mlp_cos"] for r in recs]), 4),
            "s0_late_attn_mlp_cos": round(mean([r["ts0"]["late_attn_mlp_cos"] for r in recs]), 4),
            "s0_entropy_bits": round(mean([r["step0_entropy"] for r in recs]), 3),
        }
        scorecard.append(row)

        # Average 10-bin depth profiles if present
        bin_keys = ["attn_chosen", "mlp_chosen", "attn_gold", "mlp_gold", "attn_boiler", "mlp_boiler", "attn_mlp_cos", "attn_evidence", "attn_system", "attn_bos_sink"]
        prof: dict[str, list[float]] = {}
        for bk in bin_keys:
            valid = [r["depth_bins_10"][bk] for r in recs if bk in r["depth_bins_10"]]
            if valid:
                prof[bk] = [round(mean([v[i] for v in valid]), 4) for i in range(10)]
        if prof:
            depth_profiles[f"{model_name} | {arm} | B={budget}"] = prof

    # 2. Paired Step-0 Short-vs-Long Residual Bifurcation (requires torch + takeover_probe tensors)
    bifurcation: dict[str, dict[str, Any]] = {}
    if HAS_TORCH:
        by_mab_cos: dict[tuple[str, str, int], dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
        for (model_name, arm, sid), bmap in paired_probes.items():
            if short_budget not in bmap:
                continue
            p_short = _load_probe_tensors(bmap[short_budget])
            if not p_short or "step0_resid" not in p_short:
                continue
            for b_long, rdir_long in bmap.items():
                if b_long <= short_budget:
                    continue
                p_long = _load_probe_tensors(rdir_long)
                if not p_long or "step0_resid" not in p_long:
                    continue
                by_mab_cos[(model_name, arm, b_long)]["resid_cos_10"].append(
                    _bin_10(_cosine_vec_pair(p_short["step0_resid"][1:], p_long["step0_resid"][1:]))
                )
                by_mab_cos[(model_name, arm, b_long)]["attn_cos_10"].append(
                    _bin_10(_cosine_vec_pair(p_short["step0_attn_out"], p_long["step0_attn_out"]))
                )
                by_mab_cos[(model_name, arm, b_long)]["mlp_cos_10"].append(
                    _bin_10(_cosine_vec_pair(p_short["step0_mlp_out"], p_long["step0_mlp_out"]))
                )
        for (m, arm, b_long), d in sorted(by_mab_cos.items()):
            key = f"{m} | {arm} | {short_budget}_vs_{b_long}"
            bifurcation[key] = {
                "n_pairs": len(d["resid_cos_10"]),
                "resid_cos_10": [round(mean([v[i] for v in d["resid_cos_10"]]), 4) for i in range(10)],
                "attn_cos_10": [round(mean([v[i] for v in d["attn_cos_10"]]), 4) for i in range(10)],
                "mlp_cos_10": [round(mean([v[i] for v in d["mlp_cos_10"]]), 4) for i in range(10)],
            }

    return {
        "root": str(root_dir),
        "short_budget": short_budget,
        "scorecard": scorecard,
        "depth_profiles_10": depth_profiles,
        "step0_bifurcation": bifurcation,
    }


def print_report(rep: dict[str, Any]) -> None:
    print("\n================ CROSS-MODEL RESIDUAL-STREAM TAKEOVER SCORECARD (Step 0) ================")
    hdr = (
        f"{'Model':24s} {'Arm':11s} {'B':>5s} {'N':>3s} | "
        f"{'G':>4s} {'F1%':>5s} {'Boil%':>5s} | "
        f"{'Sys%':>5s} {'Evd%':>5s} {'BOS%':>5s} | "
        f"{'MLP_Tk':>6s} {'aGold':>6s} {'mBoil':>6s} {'LateMB':>6s} {'A·MCos':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rep["scorecard"]:
        print(
            f"{r['model'][:24]:24s} {r['arm'][:11]:11s} {r['budget']:5d} {r['n']:3d} | "
            f"{r['G_avg']:4.1f} {r['f1_pct']:5.1f} {r['step0_boiler_pct']:5.1f} | "
            f"{r['s0_sys_attn_pct']:5.2f} {r['s0_evid_attn_pct']:5.2f} {r['s0_bos_attn_pct']:5.1f} | "
            f"{r['s0_mlp_takeover_idx']:+6.3f} {r['s0_attn_gold_dla']:+6.2f} "
            f"{r['s0_mlp_boiler_dla']:+6.2f} {r['s0_late_mlp_boiler_dla']:+6.2f} {r['s0_late_attn_mlp_cos']:+6.3f}"
        )

    if rep["step0_bifurcation"]:
        print("\n================ STEP-0 RESIDUAL BIFURCATION (Cosine: Short vs Long, 10 Depth Bins 0%->100%) ================")
        for k, v in rep["step0_bifurcation"].items():
            print(f"\n[{k}] (n={v['n_pairs']} pairs)")
            print("  Resid cos:", " ".join(f"{x:.3f}" for x in v["resid_cos_10"]))
            print("  Attn  cos:", " ".join(f"{x:.3f}" for x in v["attn_cos_10"]))
            print("  MLP   cos:", " ".join(f"{x:.3f}" for x in v["mlp_cos_10"]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze Cross-Model Residual-Stream Takeover from TET v2.0 traces")
    ap.add_argument("root_dir", help="Root folder containing one or more model trace directories")
    ap.add_argument("--short_budget", type=int, default=512, help="Short baseline budget for bifurcation pairing")
    ap.add_argument("--out_json", default="", help="Optional path to write compact JSON report")
    args = ap.parse_args()

    rep = analyze_root(Path(args.root_dir), short_budget=args.short_budget)
    print_report(rep)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[SAVED] {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
