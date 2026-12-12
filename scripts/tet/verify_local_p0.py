"""Local Zero-GPU P0 Audit & P1-B Free-Gamma Profile Likelihood Verification.

1. Independently verifies ALL Act I per-item JSONL files on local disk:
   - results_cliff/cliff_ckpt_*.jsonl (7,448 rows -> Table 1 & Appendix C.1)
   - results_e4/e4_ckpt_*.jsonl (3,120 rows -> Tables 3 & 4)
   - results/ckpt_*.jsonl (2,277 rows -> Appendix A)
2. Independently runs P1-B Free-Gamma Profile Likelihood Scan (gamma in [0.5, 4.0])
   on all 4 models in theory_verification_report_4models.json.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

BASE = Path(r"c:\Users\simple_pear\Desktop\上下文工程\experiments")
P3 = BASE / "p3_granularity"
THEORY_JSON = BASE / "track_every_token" / "traces" / "theory_verification_report_4models.json"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open("r", encoding="utf-8") if line.strip()]


def verify_act1() -> None:
    print("=" * 96)
    print("PART 1: ACT I LOCAL PER-ITEM VERIFICATION (ZERO GPU)")
    print("=" * 96)

    # 1A. Main controlled sweep (cliff_ckpt_*)
    cliff_files = sorted((P3 / "results_cliff").glob("cliff_ckpt_*.jsonl"))
    cliff_total = 0
    cliff_by_model: dict[str, dict[tuple[str, int], list[float]]] = defaultdict(lambda: defaultdict(list))
    cliff_fields: set[str] = set()
    for fp in cliff_files:
        rows = load_jsonl(fp)
        cliff_total += len(rows)
        # Infer model name from filename
        mname = fp.stem.replace("cliff_ckpt_", "").replace("_24k30k", "")
        print(f"  [CLIFF] {fp.name:52s} | rows={len(rows):5d}")
        for r in rows:
            cliff_fields.update(r.keys())
            ds = r["ds"]
            b = int(r["budget"])
            cliff_by_model[mname][(ds, b)].append(float(r["score"]))

    print(f"  --> CLIFF SUBTOTAL = {cliff_total} rows (Paper claims 7,448) | Match={cliff_total == 7448}")
    print(f"  --> CLIFF fields   = {sorted(cliff_fields)}")

    # Print ALL 11 budgets matching Table 1 & Appendix C.1
    key_bs = [512, 1024, 1700, 2500, 3500, 5000, 7500, 11000, 16000, 24000, 30000]
    print("\n  Recomputed Table 1 / Appendix C.1 (ALL 11 Budgets, Official Score %):")
    print(f"  {'Dataset':18s} {'Model':20s} | " + " ".join(f"{b:>5d}" for b in key_bs))
    print("  " + "-" * 106)
    for ds in ["D1_novel", "D2_multifieldqa_zh", "D3_narrativeqa"]:
        for mname in ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"]:
            vals = []
            for b in key_bs:
                arr = cliff_by_model[mname].get((ds, b), [])
                vals.append(f"{sum(arr)/len(arr)*100:5.1f}" if arr else "    -")
            print(f"  {ds:18s} {mname:20s} | " + " ".join(vals))

    # 1B. Causal & Cross-Family Follow-Up (e4_ckpt_*)
    print("\n" + "-" * 96)
    e4_files = sorted((P3 / "results_e4").glob("e4_ckpt_*.jsonl"))
    e4_total = 0
    e4_fields: set[str] = set()
    e4_rows_by_key: dict[tuple[str, str, int, str], list[dict]] = defaultdict(list)
    for fp in e4_files:
        rows = load_jsonl(fp)
        e4_total += len(rows)
        mname = fp.stem.replace("e4_ckpt_", "")
        print(f"  [E4]    {fp.name:52s} | rows={len(rows):5d}")
        for r in rows:
            e4_fields.update(r.keys())
            e4_rows_by_key[(mname, r["ds"], int(r["budget"]), r["arm"])].append(r)

    print(f"  --> E4 SUBTOTAL    = {e4_total} rows (Paper claims 3,120) | Match={e4_total == 3120}")
    print(f"  --> ACT I TOTAL    = {cliff_total + e4_total} rows (Paper claims 10,568) | Match={cliff_total + e4_total == 10568}")
    print(f"  --> E4 fields      = {sorted(e4_fields)}")

    print("\n  Recomputed Tables 3 & 4 (E4 Follow-Up):")
    print(f"  {'Model':22s} {'DS':18s} {'B':>5s} {'Arm':12s} {'N':>3s} | {'F1%':>5s} {'FRec%':>5s} {'FSub%':>5s} {'PredC':>5s} {'Tok':>5s} {'Ge36%':>5s} {'ML%':>4s}")
    print("  " + "-" * 102)
    for (mname, ds, b, arm), rows in sorted(e4_rows_by_key.items()):
        n = len(rows)
        f1 = sum(r["f1"] for r in rows) / n * 100
        frec = sum(r["full_rec"] for r in rows) / n * 100
        fsub = sum(r["full_subhit"] for r in rows) / n * 100
        pred_c = sum(r.get("pred_chars", len(r.get("pred", ""))) for r in rows) / n
        tok = sum(r["gen_tokens"] for r in rows) / n
        ge36 = sum(1 for r in rows if r.get("hit_36", r["gen_tokens"] >= 36)) / n * 100
        ml = sum(1 for r in rows if r.get("multiline", False)) / n * 100
        print(f"  {mname[:22]:22s} {ds[:18]:18s} {b:5d} {arm:12s} {n:3d} | {f1:5.2f} {frec:5.1f} {fsub:5.1f} {pred_c:5.1f} {tok:5.1f} {ge36:5.1f} {ml:4.1f}")

    # 1C. Preliminary Granularity Audit (results/ckpt_*.jsonl)
    print("\n" + "-" * 96)
    gran_files = sorted((P3 / "results").glob("ckpt_*.jsonl"))
    gran_total = 0
    for fp in gran_files:
        rows = load_jsonl(fp)
        gran_total += len(rows)
        print(f"  [GRAN]  {fp.name:52s} | rows={len(rows):5d} | keys={sorted(rows[0].keys())[:8]}")
        by_arm: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_arm[str(r.get("arm", r.get("condition", "?")))].append(r)
        parts = []
        for arm, rs in sorted(by_arm.items()):
            f1 = sum(float(r.get("score", r.get("f1", 0.0))) for r in rs) / len(rs) * 100
            parts.append(f"{arm}:{f1:.1f}({len(rs)})")
        print("          " + " | ".join(parts))
    print(f"  --> GRANULARITY SUBTOTAL = {gran_total} rows (Appendix A, separate from 10,568 controlled sweep)")


def fit_lse_fixed_gamma(budgets: list[int], ys: list[float], sign: int, gamma: float) -> tuple[float, float, float, float, float]:
    """Return (sse, r2, c0, beta, Lc) for fixed gamma over dense log Lc grid [300, 100000]."""
    n = len(budgets)
    ym = sum(ys) / n
    sst = sum((y - ym) ** 2 for y in ys)
    best = None
    for i in range(160):
        lc = 300.0 * ((100000.0 / 300.0) ** (i / 159.0))
        xs = [math.log(1.0 + (b / lc) ** gamma) for b in budgets]
        xm = sum(xs) / n
        sxx = sum((x - xm) ** 2 for x in xs)
        if sxx < 1e-12:
            continue
        sxy = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
        slope = sxy / sxx
        if (sign < 0 and slope > 0.0) or (sign > 0 and slope < 0.0):
            slope = 0.0
        c0 = ym - slope * xm
        sse = sum((y - (c0 + slope * x)) ** 2 for x, y in zip(xs, ys))
        if best is None or sse < best[0]:
            r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
            best = (sse, r2, c0, abs(slope), lc)
    assert best is not None
    return best


def aicc_from_sse(sse: float, n: int, k: int) -> float:
    """Small-sample corrected AIC (k includes variance sigma^2)."""
    sse_safe = max(sse, 1e-12)
    aic = n * math.log(sse_safe / n) + 2.0 * k
    if n - k - 1 <= 0:
        return float("inf")
    return aic + (2.0 * k * (k + 1.0)) / (n - k - 1.0)


def bic_from_sse(sse: float, n: int, k: int) -> float:
    sse_safe = max(sse, 1e-12)
    return n * math.log(sse_safe / n) + k * math.log(n)


def verify_free_gamma() -> None:
    print("\n" + "=" * 124)
    print("PART 2: P1-B FREE-GAMMA PROFILE LIKELIHOOD & MODEL SELECTION (gamma in [0.50, 6.00], ZERO GPU)")
    print("=" * 124)
    # Full free-gamma model has p_full=4 (c0, beta, Lc, gamma), so df_full = n - 4 = 4 (for n=8).
    # Exact finite-sample F-test for H0: gamma = gamma0 uses F_{1, 4, 0.95} = 7.7086 -> mult = 1 + 7.7086/4 = 2.9272.
    # Conservative F_{1, 5, 0.95} = 6.6079 -> mult = 2.3216; asymptotic chi2_1 (3.8415) -> mult = exp(3.8415/8) = 1.6164.
    F14_MULT = 1.0 + 7.7086 / 4.0
    CHI2_MULT = math.exp(3.8415 / 8.0)

    data = json.loads(THEORY_JSON.read_text(encoding="utf-8"))
    gammas = [round(0.5 + 0.05 * i, 2) for i in range(111)]  # 0.50 .. 6.00

    print(
        f"  Thresholds (n=8, p_full=4, df=4): exact F(1,4) 95% mult={F14_MULT:.3f} | "
        f"asymptotic chi2(1) mult={CHI2_MULT:.3f}"
    )
    print("  Model selection: Fixed-gamma (k=4: c0,beta,Lc,sig2) vs Free-gamma (k=5); lower AICc/BIC wins.\n")
    print(
        f"  {'Model':26s} {'Metric':9s} | {'R2(g=1)':>7s} {'R2(g=2)':>7s} {'R2(g*)':>7s} | "
        f"{'g*':>4s} {'95% F(1,4) CI':>13s} {'g=1?':>4s} {'g=2?':>4s} | "
        f"{'dAICc(2-1)':>10s} {'dAICc(f-2)':>10s} {'dBIC(f-2)':>9s}"
    )
    print("  " + "-" * 124)

    for mname in ["Qwen2.5-3B-Instruct", "Meta-Llama-3.1-8B-Instruct", "Qwen2.5-14B-Instruct", "Qwen2.5-7B-Instruct"]:
        rows = data["models"][mname]["per_budget"]
        bs = [r["budget"] for r in rows]
        n = len(bs)
        for key, sign in [("z_exact", -1), ("M_net", +1), ("A_net", -1), ("z_concise", -1)]:
            ys = [r[key] for r in rows]
            prof = [(g, *fit_lse_fixed_gamma(bs, ys, sign, g)) for g in gammas]
            best_row = min(prof, key=lambda t: t[1])
            g_star, sse_star, r2_star, _, _, lc_star = best_row
            row_g1 = next(t for t in prof if abs(t[0] - 1.0) < 1e-6)
            row_g2 = next(t for t in prof if abs(t[0] - 2.0) < 1e-6)
            sse_g1, r2_g1 = row_g1[1], row_g1[2]
            sse_g2, r2_g2 = row_g2[1], row_g2[2]

            f_in = [t[0] for t in prof if t[1] <= sse_star * F14_MULT]
            f_lo, f_hi = min(f_in), max(f_in)
            hi_tag = f"{f_hi:.2f}+" if f_hi >= 5.99 else f"{f_hi:.2f}"
            f_ci_str = f"[{f_lo:.2f}, {hi_tag}]"
            g1_in = "IN" if (f_lo <= 1.0 <= f_hi) else "OUT"
            g2_in = "IN" if (f_lo <= 2.0 <= f_hi) else "OUT"

            # AICc & BIC: negative dAICc(2-1) means g=2 beats g=1; positive dAICc(f-2) means fixed g=2 beats free gamma!
            daicc_2_1 = aicc_from_sse(sse_g2, n, 4) - aicc_from_sse(sse_g1, n, 4)
            daicc_f_2 = aicc_from_sse(sse_star, n, 5) - aicc_from_sse(sse_g2, n, 4)
            dbic_f_2 = bic_from_sse(sse_star, n, 5) - bic_from_sse(sse_g2, n, 4)

            print(
                f"  {mname[:26]:26s} {key:9s} | {r2_g1:7.4f} {r2_g2:7.4f} {r2_star:7.4f} | "
                f"{g_star:4.2f} {f_ci_str:>13s} {g1_in:>4s} {g2_in:>4s} | "
                f"{daicc_2_1:+10.2f} {daicc_f_2:+10.2f} {dbic_f_2:+9.2f}"
            )
        print("  " + "-" * 124)


if __name__ == "__main__":
    verify_act1()
    verify_free_gamma()
