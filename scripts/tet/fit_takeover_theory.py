"""Theory Verification Fitter: Log-Logistic Residual-Stream Takeover Law.

Directly tests our first-principles derivation from TET v2.0 white-box traces across
multiple context lengths L (e.g., B in {512, 1024, 1700, 3500, 7500, 11000, 16000, 30000})
and multiple models (Qwen2.5-3B, Qwen2.5-7B, Qwen2.5-14B, Meta-Llama-3.1-8B):

  1. Measures exact per-item Step-0 log-odds decomposition from frozen-RMSNorm DLA:
       z_q(L) = logit(gold_tok0) - logit(boiler_top)
              = emb_diff + A_q(L) - M_q(L)
     where:
       A_q(L) = sum_l Attn_DLA(gold - boiler)   [Context-routed Attention signal]
       M_q(L) = sum_l MLP_DLA(boiler - gold)    [Parametric MLP takeover]
     Also tracks the raw late-layer components:
       A_late(L) = Late Attn->Gold,  M_late(L) = Late MLP->Boiler.

  2. Fits exact linear regressions against ln(L):
       A(L)      = a0 - a_attn * ln(L)          (Attention dilution slope + R^2)
       M(L)      = b0 + a_mlp  * ln(L)          (MLP takeover amplification slope + R^2)
       z(L)      = c0 - beta_eff * ln(L)        (Net log-odds decay slope + R^2)
     Computes the dimensionless MLP Dilution Feedback Gain:
       kappa_mlp = a_mlp / a_attn  (when a_attn > 0)
     and estimates item-margin Logistic scale tau directly from short-window variance:
       tau_hat = (sqrt(3) / pi) * SD_q[ z_q(L_short) ]   (ZERO free parameters!)

  3. Performs ZERO-FREE-PARAMETER prediction of the behavioral Log-Logistic curve:
       R_hat_theory(L) = 1 / (1 + (L / L50_hat)^beta_hat)
       where beta_hat = beta_eff / tau_hat,  L50_hat = exp(c0 / beta_eff)
     and evaluates R_hat_theory(L) against observed behavioral survival:
       - Non-boilerplate rate: P_concise(L) = 1 - P_boiler(L)
       - Exact z_q(L) > 0 pass rate: P_margin_pos(L)
       - Normalized F1 retention: F1(L) / F1(L_short)
     Also fits an unconstrained empirical Log-Logistic curve for direct comparison!

Usage:
    python fit_takeover_theory.py /media/a/AI/tet_traces/theory_sweep_d2 \
        --short_budget 512 \
        --out_json /media/a/AI/tet_traces/theory_sweep_d2/theory_verification_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ols_fit(xs: list[float], ys: list[float]) -> dict[str, float]:
    """Ordinary least squares y = intercept + slope * x."""
    n = len(xs)
    if n < 2:
        return {"slope": 0.0, "intercept": mean(ys), "r2": 0.0, "r": 0.0, "rmse": 0.0}
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx < 1e-12:
        return {"slope": 0.0, "intercept": my, "r2": 0.0, "r": 0.0, "rmse": 0.0}
    slope = sxy / sxx
    intercept = my - slope * mx
    preds = [intercept + slope * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
    r2 = 1.0 - ss_res / syy if syy > 1e-12 else 0.0
    r = sxy / math.sqrt(max(sxx * syy, 1e-12)) if syy > 1e-12 else 0.0
    rmse = math.sqrt(ss_res / n)
    return {
        "slope": round(slope, 5),
        "intercept": round(intercept, 5),
        "r2": round(r2, 4),
        "r": round(r, 4),
        "rmse": round(rmse, 4),
    }


def eval_curve_fit(obs: list[float], pred: list[float]) -> dict[str, float]:
    n = len(obs)
    if n == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "r": 0.0}
    mae = sum(abs(o - p) for o, p in zip(obs, pred)) / n
    mse = sum((o - p) ** 2 for o, p in zip(obs, pred)) / n
    rmse = math.sqrt(mse)
    mo, mp = mean(obs), mean(pred)
    syy = sum((o - mo) ** 2 for o in obs)
    spp = sum((p - mp) ** 2 for p in pred)
    syp = sum((o - mo) * (p - mp) for o, p in zip(obs, pred))
    r2 = 1.0 - (mse * n) / syy if syy > 1e-12 else 0.0
    r = syp / math.sqrt(max(syy * spp, 1e-12)) if (syy > 1e-12 and spp > 1e-12) else 0.0
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4), "r": round(r, 4)}


def sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def fit_softmax_lse(
    budgets: list[int],
    ys: list[float],
    sign: int = -1,
    gamma: float = 2.0,
    lc_min: float = 500.0,
    lc_max: float = 60000.0,
    n_grid: int = 120,
) -> dict[str, Any]:
    """Fit exact unapproximated Softmax LogSumExp law: y(L) = c0 + sign * beta * ln(1 + (L / Lc)^gamma)."""
    n = len(budgets)
    if n < 2:
        return {"c0": mean(ys), "beta": 0.0, "Lc": lc_max, "gamma": gamma, "r2": 0.0, "rmse": 0.0, "preds": list(ys)}
    ym = mean(ys)
    sst = sum((y - ym) ** 2 for y in ys)
    best: dict[str, Any] | None = None
    ratio = lc_max / max(lc_min, 1.0)
    for i in range(n_grid):
        lc = lc_min * (ratio ** (i / max(n_grid - 1, 1)))
        xs = [math.log(1.0 + (b / lc) ** gamma) for b in budgets]
        xm = mean(xs)
        sxx = sum((x - xm) ** 2 for x in xs)
        if sxx < 1e-12:
            continue
        sxy = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
        slope = sxy / sxx
        if (sign < 0 and slope > 0.0) or (sign > 0 and slope < 0.0):
            slope = 0.0
        c0 = ym - slope * xm
        preds = [c0 + slope * x for x in xs]
        sse = sum((y - p) ** 2 for y, p in zip(ys, preds))
        r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
        if best is None or sse < best["sse"]:
            best = {
                "c0": round(c0, 4),
                "beta": round(abs(slope), 4),
                "Lc": round(lc, 1),
                "gamma": gamma,
                "r2": round(r2, 4),
                "rmse": round(math.sqrt(sse / n), 4),
                "sse": sse,
                "preds": [round(p, 4) for p in preds],
            }
    if best is None:
        return {"c0": round(ym, 4), "beta": 0.0, "Lc": lc_max, "gamma": gamma, "r2": 0.0, "rmse": 0.0, "preds": [round(ym, 4)] * n}
    best.pop("sse", None)
    return best


def bootstrap_slope_ci(
    per_budget_item_vals: dict[int, dict[str, float]],
    budgets: list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Item-cluster bootstrap 95% CI for OLS slope of mean(L) vs ln(L)."""
    common_sids = sorted(set.intersection(*(set(per_budget_item_vals[b].keys()) for b in budgets)))
    if len(common_sids) < 3 or len(budgets) < 2:
        return (0.0, 0.0)
    ln_bs = [math.log(b) for b in budgets]
    rng = random.Random(seed)
    slopes: list[float] = []
    n = len(common_sids)
    for _ in range(n_boot):
        samp = [common_sids[rng.randrange(n)] for _ in range(n)]
        ys = [mean([per_budget_item_vals[b][sid] for sid in samp]) for b in budgets]
        slopes.append(ols_fit(ln_bs, ys)["slope"])
    slopes.sort()
    return round(slopes[int(0.025 * n_boot)], 4), round(slopes[int(0.975 * n_boot)], 4)


def analyze_theory(root_dir: Path, short_budget: int = 512, arm_filter: str = "baseline") -> dict[str, Any]:
    meta_paths = sorted(root_dir.rglob("meta.json"))
    if not meta_paths:
        raise FileNotFoundError(f"No meta.json found under {root_dir}")

    # model -> budget -> list of per-item dicts
    data: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    arch_map: dict[str, dict[str, Any]] = {}

    for mp in meta_paths:
        rdir = mp.parent
        sp = rdir / "steps.jsonl"
        if not sp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        em = meta.get("extra_meta", {})
        arm = em.get("arm", "baseline")
        if arm_filter and arm != arm_filter:
            continue
        model = meta.get("model_name", rdir.parent.name)
        arch_map[model] = meta.get("arch", {})
        budget = int(em.get("budget_target", meta.get("prompt_tokens", 0)))
        sid = str(em.get("sid", rdir.name))

        first_line = sp.open("r", encoding="utf-8").readline().strip()
        if not first_line:
            continue
        s0 = json.loads(first_line)
        ts = s0.get("takeover_summary", {})
        watch = s0.get("watch", {})
        qa = meta.get("qa_scores", {})

        # 1) Exact gold-vs-boiler margin z_gold(L) = logit(gold_tok0) - logit(boiler_top)
        has_gold = "gold_0_tok0" in watch and "boiler_top" in watch
        if has_gold:
            z_exact = float(watch["gold_0_tok0"]["logit"]) - float(watch["boiler_top"]["logit"])
            A_net = float(ts.get("sum_attn_gold", 0.0)) - float(ts.get("sum_attn_boiler", 0.0))
            M_net = float(ts.get("sum_mlp_boiler", 0.0)) - float(ts.get("sum_mlp_gold", 0.0))
        else:
            z_exact = 0.0
            A_net = 0.0
            M_net = 0.0

        # 2) Exact operational concise-vs-boiler log-odds z_concise(L) = max_nonboiler_logit - boiler_top_logit
        #    Note: z_concise > 0 iff Step-0 is NOT a boilerplate token -> exact bridge to P_concise(L)!
        has_boiler = "boiler_top" in watch
        if has_boiler:
            b_logit = float(watch["boiler_top"]["logit"])
            b_id = int(watch["boiler_top"]["id"])
            tk = s0.get("top_k", [])
            if not s0.get("is_boilerplate_token", False) and tk:
                z_concise = float(tk[0]["logit"]) - b_logit
            else:
                non_b = [float(x["logit"]) for x in tk if int(x["id"]) != b_id]
                z_concise = (non_b[0] - b_logit) if non_b else -1.0
        else:
            z_concise = 0.0

        lzm0 = s0["attention"]["layer_zone_mass"]
        sys_attn = mean([d.get("system", 0.0) for d in lzm0])
        evid_attn = mean([d.get("evidence", 0.0) for d in lzm0])

        data[model][budget].append(
            {
                "sid": sid,
                "prompt_tokens": int(meta.get("prompt_tokens", budget)),
                "G": int(meta.get("generated_tokens", 0)),
                "f1": float(qa.get("first_line", {}).get("f1", 0.0)),
                "full_rec": float(qa.get("full_text", {}).get("recall", 0.0)),
                "subhit": float(qa.get("full_text", {}).get("subhit", 0.0)),
                "is_boiler": float(bool(s0.get("is_boilerplate_token", False))),
                "has_gold": has_gold,
                "has_boiler": has_boiler,
                "z_exact": z_exact,
                "z_pos": float(z_exact > 0.0),
                "z_concise": z_concise,
                "A_net": A_net,
                "M_net": M_net,
                "late_attn_gold": float(ts.get("late_attn_gold", 0.0)),
                "late_mlp_boiler": float(ts.get("late_mlp_boiler", 0.0)),
                "mlp_takeover_idx": float(ts.get("mlp_takeover_index", 0.0)),
                "late_attn_mlp_cos": float(ts.get("late_attn_mlp_cos", 0.0)),
                "sys_attn": sys_attn,
                "evid_attn": evid_attn,
            }
        )

    models_out: dict[str, Any] = {}
    for model in sorted(data.keys()):
        b_map = data[model]
        budgets = sorted(b_map.keys())
        ln_bs = [math.log(b) for b in budgets]

        per_b_rows: list[dict[str, Any]] = []
        # Collect per-item dicts for cluster bootstrap CIs
        item_A_net: dict[int, dict[str, float]] = {}
        item_M_net: dict[int, dict[str, float]] = {}
        item_z: dict[int, dict[str, float]] = {}
        item_late_aG: dict[int, dict[str, float]] = {}
        item_late_mB: dict[int, dict[str, float]] = {}

        for b in budgets:
            recs = b_map[b]
            valid_g = [r for r in recs if r["has_gold"]]
            item_A_net[b] = {r["sid"]: r["A_net"] for r in valid_g}
            item_M_net[b] = {r["sid"]: r["M_net"] for r in valid_g}
            item_z[b] = {r["sid"]: r["z_exact"] for r in valid_g}
            item_late_aG[b] = {r["sid"]: r["late_attn_gold"] for r in valid_g}
            item_late_mB[b] = {r["sid"]: r["late_mlp_boiler"] for r in valid_g}

            per_b_rows.append(
                {
                    "budget": b,
                    "ln_budget": round(math.log(b), 4),
                    "n": len(recs),
                    "mean_prompt_tok": round(mean([r["prompt_tokens"] for r in recs]), 1),
                    "G_avg": round(mean([r["G"] for r in recs]), 2),
                    "f1": round(mean([r["f1"] for r in recs]), 4),
                    "full_rec": round(mean([r["full_rec"] for r in recs]), 4),
                    "subhit": round(mean([r["subhit"] for r in recs]), 4),
                    "concise_rate": round(1.0 - mean([r["is_boiler"] for r in recs]), 4),
                    "boiler_rate": round(mean([r["is_boiler"] for r in recs]), 4),
                    "z_pos_rate": round(mean([r["z_pos"] for r in valid_g]), 4) if valid_g else 0.0,
                    "z_exact": round(mean([r["z_exact"] for r in valid_g]), 4) if valid_g else 0.0,
                    "z_sd": round(stdev([r["z_exact"] for r in valid_g]), 4) if valid_g else 0.0,
                    "z_concise": round(mean([r["z_concise"] for r in recs if r["has_boiler"]]), 4) if any(r["has_boiler"] for r in recs) else 0.0,
                    "z_concise_sd": round(stdev([r["z_concise"] for r in recs if r["has_boiler"]]), 4) if sum(1 for r in recs if r["has_boiler"]) >= 2 else 0.0,
                    "A_net": round(mean([r["A_net"] for r in valid_g]), 4) if valid_g else 0.0,
                    "M_net": round(mean([r["M_net"] for r in valid_g]), 4) if valid_g else 0.0,
                    "late_attn_gold": round(mean([r["late_attn_gold"] for r in valid_g]), 4) if valid_g else 0.0,
                    "late_mlp_boiler": round(mean([r["late_mlp_boiler"] for r in valid_g]), 4) if valid_g else 0.0,
                    "mlp_takeover_idx": round(mean([r["mlp_takeover_idx"] for r in recs]), 4),
                    "late_attn_mlp_cos": round(mean([r["late_attn_mlp_cos"] for r in recs]), 4),
                    "sys_attn_pct": round(mean([r["sys_attn"] for r in recs]) * 100, 3),
                    "evid_attn_pct": round(mean([r["evid_attn"] for r in recs]) * 100, 3),
                }
            )

        # Linear regressions against ln(L)
        fit_A_net = ols_fit(ln_bs, [r["A_net"] for r in per_b_rows])
        fit_M_net = ols_fit(ln_bs, [r["M_net"] for r in per_b_rows])
        fit_z = ols_fit(ln_bs, [r["z_exact"] for r in per_b_rows])
        fit_z_concise = ols_fit(ln_bs, [r["z_concise"] for r in per_b_rows])
        fit_late_aG = ols_fit(ln_bs, [r["late_attn_gold"] for r in per_b_rows])
        fit_late_mB = ols_fit(ln_bs, [r["late_mlp_boiler"] for r in per_b_rows])
        fit_sys_log = ols_fit(ln_bs, [math.log(max(r["sys_attn_pct"], 1e-4)) for r in per_b_rows])

        # Bootstrap 95% CIs on slopes
        ci_A = bootstrap_slope_ci(item_A_net, budgets)
        ci_M = bootstrap_slope_ci(item_M_net, budgets)
        ci_z = bootstrap_slope_ci(item_z, budgets)
        ci_mB = bootstrap_slope_ci(item_late_mB, budgets)

        # Extract theory parameters:
        #   A_net(L) ~ a0 - a_attn * ln(L)  => a_attn = -slope(A_net)
        #   M_net(L) ~ b0 + a_mlp  * ln(L)  => a_mlp  = +slope(M_net)
        #   z(L)     ~ c0 - beta_eff * ln(L) => beta_eff = -slope(z)
        a_attn = -fit_A_net["slope"]
        a_mlp = fit_M_net["slope"]
        beta_eff = -fit_z["slope"]
        c0 = fit_z["intercept"]
        kappa_mlp = round(a_mlp / a_attn, 3) if abs(a_attn) > 0.05 else None

        # Also compute late-layer feedback gain kappa_late = slope(late_mlp_boiler) / (-slope(late_attn_gold))
        a_late_attn = -fit_late_aG["slope"]
        a_late_mlp = fit_late_mB["slope"]
        kappa_late = round(a_late_mlp / a_late_attn, 3) if a_late_attn > 0.05 else None

        # Zero-free-parameter Logistic scale tau_hat from short-window item heterogeneity SD
        short_row = next((r for r in per_b_rows if r["budget"] == short_budget), per_b_rows[0])
        tau_hat = max((math.sqrt(3.0) / math.pi) * short_row["z_sd"], 0.25)

        # Zero-free-parameter Log-Logistic survival prediction for BOTH z_exact>0 AND concise_rate!
        pred_survival = [round(sigmoid((c0 - beta_eff * math.log(b)) / tau_hat), 4) for b in budgets]
        pred_beta = round(beta_eff / tau_hat, 4)
        pred_L50 = round(math.exp(c0 / beta_eff), 1) if beta_eff > 0.05 and (c0 / beta_eff) < 20.0 else None

        tau_c = max((math.sqrt(3.0) / math.pi) * short_row["z_concise_sd"], 0.25)
        beta_c = -fit_z_concise["slope"]
        c0_c = fit_z_concise["intercept"]
        pred_concise = [round(sigmoid((c0_c - beta_c * math.log(b)) / tau_c), 4) for b in budgets]
        pred_L50_concise = round(math.exp(c0_c / beta_c), 1) if beta_c > 0.05 and (c0_c / beta_c) < 20.0 else None

        # Evaluate zero-free-parameter prediction against BOTH z>0 pass rate AND behavioral concise rate!
        obs_z_pos = [r["z_pos_rate"] for r in per_b_rows]
        obs_concise = [r["concise_rate"] for r in per_b_rows]
        f1_short = max(short_row["f1"], 1e-4)
        obs_f1_ret = [round(r["f1"] / f1_short, 4) for r in per_b_rows]

        # Exact unapproximated Softmax LogSumExp fits (fixed gamma=2.0): y(L) = c0 +/- beta * ln(1 + (L/Lc)^2)
        lse_A_net = fit_softmax_lse(budgets, [r["A_net"] for r in per_b_rows], sign=-1, gamma=2.0)
        lse_M_net = fit_softmax_lse(budgets, [r["M_net"] for r in per_b_rows], sign=+1, gamma=2.0)
        lse_z = fit_softmax_lse(budgets, [r["z_exact"] for r in per_b_rows], sign=-1, gamma=2.0)
        lse_z_concise = fit_softmax_lse(budgets, [r["z_concise"] for r in per_b_rows], sign=-1, gamma=2.0)
        lse_late_mB = fit_softmax_lse(budgets, [r["late_mlp_boiler"] for r in per_b_rows], sign=+1, gamma=2.0)

        pred_lse_survival = [round(sigmoid(zp / tau_hat), 4) for zp in lse_z["preds"]]
        pred_lse_ret = [round(p / max(pred_lse_survival[0], 1e-6), 4) for p in pred_lse_survival]
        pred_lse_concise = [round(sigmoid(zp / tau_c), 4) for zp in lse_z_concise["preds"]]
        lse_L50 = None
        if lse_z["c0"] > 0.0 and lse_z["beta"] > 1e-4:
            exp_arg = min(30.0, lse_z["c0"] / lse_z["beta"])
            lse_L50 = round(lse_z["Lc"] * math.sqrt(max(0.0, math.exp(exp_arg) - 1.0)), 1)

        for row, ps, pc, fr, pls, plc in zip(per_b_rows, pred_survival, pred_concise, obs_f1_ret, pred_lse_survival, pred_lse_concise):
            row["R_theory_pred"] = ps
            row["P_concise_theory_pred"] = pc
            row["R_lse_theory_pred"] = pls
            row["P_concise_lse_pred"] = plc
            row["f1_ret_vs_short"] = fr

        eval_vs_zpos = eval_curve_fit(obs_z_pos, pred_survival)
        eval_vs_concise = eval_curve_fit(obs_concise, pred_concise)
        eval_vs_f1ret = eval_curve_fit(obs_f1_ret, pred_concise)

        eval_lse_zpos = eval_curve_fit(obs_z_pos, pred_lse_survival)
        eval_lse_concise = eval_curve_fit(obs_concise, pred_lse_concise)
        eval_lse_f1ret = eval_curve_fit(obs_f1_ret, pred_lse_ret)

        # Classify regime automatically from (sys_dilution, a_late_mlp, beta_eff)
        if fit_sys_log["slope"] > -0.20 and a_late_mlp <= 0.2:
            regime = "Regime I (Attention-Anchored Immunity)"
        elif a_late_mlp <= 0.35 and beta_eff <= 0.5:
            regime = "Regime II (Diluted-Attn / Late-MLP Self-Healing)"
        else:
            regime = "Regime III (Late-MLP Takeover Cliff)"

        models_out[model] = {
            "layers": arch_map.get(model, {}).get("num_layers"),
            "budgets": budgets,
            "regime_classified": regime,
            "theory_params": {
                "a_attn_net": round(a_attn, 4),
                "a_attn_net_ci95": [-ci_A[1], -ci_A[0]],
                "a_mlp_net": round(a_mlp, 4),
                "a_mlp_net_ci95": list(ci_M),
                "kappa_mlp_net": kappa_mlp,
                "beta_eff_z": round(beta_eff, 4),
                "beta_eff_z_ci95": [-ci_z[1], -ci_z[0]],
                "c0_intercept": round(c0, 4),
                "tau_hat_short_sd": round(tau_hat, 4),
                "beta_loglogistic_pred": pred_beta,
                "L50_tokens_pred": pred_L50,
                "L50_lse_g2_pred": lse_L50,
                "beta_concise_z": round(beta_c, 4),
                "tau_concise_short_sd": round(tau_c, 4),
                "L50_concise_pred": pred_L50_concise,
                "a_late_attn_gold": round(a_late_attn, 4),
                "a_late_mlp_boiler": round(a_late_mlp, 4),
                "a_late_mlp_boiler_ci95": list(ci_mB),
                "kappa_late": kappa_late,
                "sys_log_dilution_slope": fit_sys_log["slope"],
            },
            "linear_fits_vs_lnL": {
                "A_net": fit_A_net,
                "M_net": fit_M_net,
                "z_exact": fit_z,
                "z_concise": fit_z_concise,
                "late_attn_gold": fit_late_aG,
                "late_mlp_boiler": fit_late_mB,
                "ln_sys_attn": fit_sys_log,
            },
            "exact_softmax_lse_g2_fits": {
                "A_net": {k: v for k, v in lse_A_net.items() if k != "preds"},
                "M_net": {k: v for k, v in lse_M_net.items() if k != "preds"},
                "z_exact": {k: v for k, v in lse_z.items() if k != "preds"},
                "z_concise": {k: v for k, v in lse_z_concise.items() if k != "preds"},
                "late_mlp_boiler": {k: v for k, v in lse_late_mB.items() if k != "preds"},
            },
            "zero_param_prediction_eval": {
                "vs_z_pos_rate": eval_vs_zpos,
                "vs_concise_rate": eval_vs_concise,
                "vs_f1_retention": eval_vs_f1ret,
            },
            "zero_param_lse_g2_prediction_eval": {
                "vs_z_pos_rate": eval_lse_zpos,
                "vs_concise_rate": eval_lse_concise,
                "vs_f1_retention": eval_lse_f1ret,
            },
            "per_budget": per_b_rows,
        }

    return {
        "root": str(root_dir),
        "short_budget": short_budget,
        "arm_filter": arm_filter,
        "models": models_out,
    }


def print_summary(rep: dict[str, Any]) -> None:
    print("\n==================== LOG-LOGISTIC TAKEOVER THEORY VERIFICATION ====================")
    hdr = (
        f"{'Model':25s} | {'a_Attn':>6s} {'a_MLP':>6s} {'k_MLP':>6s} | "
        f"{'Late_mB':>7s} {'SysSlp':>6s} | {'R2_lin':>6s} {'R2_LSE':>6s} {'L50_LSE':>8s} | "
        f"{'LSE_r_z':>7s} {'LSE_R2z':>7s} | Regime"
    )
    print(hdr)
    print("-" * len(hdr))
    for m, d in rep["models"].items():
        tp = d["theory_params"]
        lf = d["linear_fits_vs_lnL"]
        lse = d["exact_softmax_lse_g2_fits"]
        ev = d["zero_param_lse_g2_prediction_eval"]["vs_z_pos_rate"]
        km = f"{tp['kappa_mlp_net']:+.2f}" if tp["kappa_mlp_net"] is not None else "  n/a"
        l50 = f"{tp['L50_lse_g2_pred']:8.0f}" if tp.get("L50_lse_g2_pred") is not None else "     inf"
        print(
            f"{m[:25]:25s} | {tp['a_attn_net']:+6.2f} {tp['a_mlp_net']:+6.2f} {km:>6s} | "
            f"{tp['a_late_mlp_boiler']:+7.2f} {tp['sys_log_dilution_slope']:+6.2f} | "
            f"{lf['z_exact']['r2']:6.3f} {lse['z_exact']['r2']:6.3f} {l50} | "
            f"{ev['r']:7.3f} {ev['r2']:7.3f} | {d['regime_classified']}"
        )

    for m, d in rep["models"].items():
        print(f"\n--- {m} per-budget curve (Observed vs. Zero-Param Theory Prediction) ---")
        print(f"{'B':>6s} {'N':>3s} | {'F1%':>5s} {'G':>5s} {'Boil%':>5s} | {'A_net':>6s} {'M_net':>6s} {'z_ex':>6s} | {'LatAG':>6s} {'LatMB':>6s} | {'P(z>0)':>6s} {'R_thy':>6s}")
        for r in d["per_budget"]:
            print(
                f"{r['budget']:6d} {r['n']:3d} | {r['f1']*100:5.1f} {r['G_avg']:5.1f} {r['boiler_rate']*100:5.1f} | "
                f"{r['A_net']:+6.2f} {r['M_net']:+6.2f} {r['z_exact']:+6.2f} | "
                f"{r['late_attn_gold']:+6.2f} {r['late_mlp_boiler']:+6.2f} | "
                f"{r['z_pos_rate']:6.3f} {r['R_theory_pred']:6.3f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit & verify Log-Logistic Takeover Theory from TET v2.0 traces")
    ap.add_argument("root_dir", help="Root dir containing model trace subfolders")
    ap.add_argument("--short_budget", type=int, default=512)
    ap.add_argument("--arm", default="baseline")
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    rep = analyze_theory(Path(args.root_dir), short_budget=args.short_budget, arm_filter=args.arm)
    print_summary(rep)
    if args.out_json:
        op = Path(args.out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[SAVED] {op} ({op.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
