"""Local E4 Audit (Zero GPU):
1. Out-of-Sample Budget Extrapolation & Leave-One-Budget-Out (LOO-CV) + AICc comparison across 4 functional forms
   on all 5 models in theory_verification_report_5models.json:
     - LSE(gamma=2):   c0 - beta * ln(1 + (L/Lc)^2)   [k=3]
     - LSE(gamma=1):   c0 - beta * ln(1 + L/Lc)       [k=3]
     - Log-linear:     c0 - b * ln(L)                 [k=2]
     - Quad(ln L):     c0 + b1 * ln(L) + b2 * (ln L)^2 [k=3]
2. Full 5-model white-box -> black-box prediction table (including 14B, Llama, 3B!) using LSE(gamma=2) & LOO/extrapolated z(L).
3. A11 Boil% & Refusal lexicon dump + inspection of saved real outputs in local traces/steering summaries.
"""
import json
import math
from pathlib import Path

REPORT_PATH = Path(r"c:\Users\simple_pear\Desktop\上下文工程\experiments\track_every_token\traces\theory_verification_report_5models.json")
OUT_JSON = Path(r"c:\Users\simple_pear\Desktop\上下文工程\experiments\track_every_token\results\local_e4_lbo_audit.json")


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def solve_linear_system(A, b):
    """Gaussian elimination with partial pivoting (pure Python, tiny 2x2 or 3x3)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            return [0.0] * n
        for r in range(col + 1, n):
            fac = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= fac * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def ols_design(X, y):
    """Exact OLS for design matrix X (n x p) and target y (n,)."""
    n, p = len(X), len(X[0])
    XtX = [[sum(X[i][a] * X[i][b] for i in range(n)) for b in range(p)] for a in range(p)]
    Xty = [sum(X[i][a] * y[i] for i in range(n)) for a in range(p)]
    # Tiny ridge 1e-9 for numerical safety on small n
    for a in range(p):
        XtX[a][a] += 1e-9
    coef = solve_linear_system(XtX, Xty)
    preds = [sum(X[i][a] * coef[a] for a in range(p)) for i in range(n)]
    rss = sum((y[i] - preds[i]) ** 2 for i in range(n))
    return coef, preds, rss


def fit_lse_fixed_gamma(Ls, ys, gamma: float):
    """Grid + golden-section search over log(Lc) with exact inner OLS for (c0, beta)."""
    best = None
    # Broad log-grid Lc in [100, 200000]
    lo_log, hi_log = math.log(100.0), math.log(200000.0)
    n_grid = 250
    for gi in range(n_grid + 1):
        lc = math.exp(lo_log + (hi_log - lo_log) * gi / n_grid)
        X = [[1.0, -math.log(1.0 + (L / lc) ** gamma)] for L in Ls]
        coef, preds, rss = ols_design(X, ys)
        if best is None or rss < best[0]:
            best = (rss, lc, coef, preds)
    # Fine local refinement around best Lc
    best_log = math.log(best[1])
    for step in (0.15, 0.03, 0.005):
        for di in range(-20, 21):
            lc = math.exp(best_log + step * di / 20.0)
            X = [[1.0, -math.log(1.0 + (L / lc) ** gamma)] for L in Ls]
            coef, preds, rss = ols_design(X, ys)
            if rss < best[0]:
                best = (rss, lc, coef, preds)
                best_log = math.log(lc)
    rss, lc, coef, preds = best
    return {"c0": coef[0], "beta": coef[1], "Lc": lc, "gamma": gamma, "rss": rss, "preds": preds}


def pred_lse(params, Ls):
    c0, beta, lc, g = params["c0"], params["beta"], params["Lc"], params["gamma"]
    return [c0 - beta * math.log(1.0 + (L / lc) ** g) for L in Ls]


def fit_loglin(Ls, ys):
    X = [[1.0, math.log(L)] for L in Ls]
    coef, preds, rss = ols_design(X, ys)
    return {"c0": coef[0], "b1": coef[1], "rss": rss, "preds": preds}


def pred_loglin(params, Ls):
    return [params["c0"] + params["b1"] * math.log(L) for L in Ls]


def fit_quad_lnL(Ls, ys):
    X = [[1.0, math.log(L), math.log(L) ** 2] for L in Ls]
    coef, preds, rss = ols_design(X, ys)
    return {"c0": coef[0], "b1": coef[1], "b2": coef[2], "rss": rss, "preds": preds}


def pred_quad_lnL(params, Ls):
    return [params["c0"] + params["b1"] * math.log(L) + params["b2"] * (math.log(L) ** 2) for L in Ls]


def metrics(obs, pred, k_params=None):
    n = len(obs)
    rss = sum((o - p) ** 2 for o, p in zip(obs, pred))
    rmse = math.sqrt(rss / max(n, 1))
    mae = sum(abs(o - p) for o, p in zip(obs, pred)) / max(n, 1)
    my = mean(obs)
    tss = sum((o - my) ** 2 for o in obs)
    r2 = 1.0 - rss / tss if tss > 1e-12 else 0.0
    out = {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}
    if k_params is not None:
        # Small-sample AICc (k = number of regression params + 1 for sigma^2)
        k_eff = k_params + 1
        aic = n * math.log(max(rss / n, 1e-12)) + 2 * k_eff
        if n > k_eff + 1:
            aicc = aic + (2 * k_eff * (k_eff + 1)) / (n - k_eff - 1)
        else:
            aicc = float("inf")
        out["aicc"] = round(aicc, 2)
    return out


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
results = {}

print("=" * 102)
print("E4 LOCAL AUDIT: IN-SAMPLE AICc + LEAVE-ONE-BUDGET-OUT (LOO-CV) + FORWARD EXTRAPOLATION (ALL 5 MODELS)")
print("=" * 102)

models_def = [
    ("LSE_g2", lambda Ls, ys: fit_lse_fixed_gamma(Ls, ys, 2.0), pred_lse, 3),
    ("LSE_g1", lambda Ls, ys: fit_lse_fixed_gamma(Ls, ys, 1.0), pred_lse, 3),
    ("LogLin", fit_loglin, pred_loglin, 2),
    ("QuadLnL", fit_quad_lnL, pred_quad_lnL, 3),
]

for mname, mobj in data["models"].items():
    pb = mobj["per_budget"]
    Ls = [float(r["budget"]) for r in pb]
    zs = [float(r["z_exact"]) for r in pb]
    concise = [float(r["concise_rate"]) for r in pb]
    zpos = [float(r["z_pos_rate"]) for r in pb]
    f1_ret = [float(r["f1_ret_vs_short"]) for r in pb]
    tau_z = float(mobj["theory_params"]["tau_hat_short_sd"])
    tau_c = float(mobj["theory_params"]["tau_concise_short_sd"])
    z_conc = [float(r["z_concise"]) for r in pb]

    # Split for true forward extrapolation: train on first 5 budgets (<=7.5k; <=3.5k for Gemma-2), predict tail!
    split_idx = 5 if len(Ls) >= 8 else 5  # 512..7500 -> predict 11k,16k,30k (Gemma: 512..3500 -> predict 5k,7.5k)
    L_tr, z_tr = Ls[:split_idx], zs[:split_idx]
    L_te, z_te = Ls[split_idx:], zs[split_idx:]

    print(f"\n--- {mname} (N_budgets={len(Ls)}, extrap train={int(L_tr[0])}..{int(L_tr[-1])} -> test={[int(x) for x in L_te]}) ---")
    mres = {"in_sample": {}, "loo_cv": {}, "extrap": {}, "blackbox_zero_param": {}}

    for fname, fit_fn, pred_fn, k_p in models_def:
        # 1. In-sample + AICc
        p_all = fit_fn(Ls, zs)
        in_m = metrics(zs, p_all["preds"], k_params=k_p)
        # 2. LOO-CV across all budgets
        loo_preds = []
        for i in range(len(Ls)):
            p_i = fit_fn(Ls[:i] + Ls[i + 1 :], zs[:i] + zs[i + 1 :])
            loo_preds.append(pred_fn(p_i, [Ls[i]])[0])
        loo_m = metrics(zs, loo_preds)
        # 3. True forward extrapolation (short -> long!)
        p_tr = fit_fn(L_tr, z_tr)
        ex_preds = pred_fn(p_tr, L_te)
        ex_m = metrics(z_te, ex_preds)
        mres["in_sample"][fname] = in_m
        mres["loo_cv"][fname] = loo_m
        mres["extrap"][fname] = {"rmse": ex_m["rmse"], "mae": ex_m["mae"], "obs": [round(x, 2) for x in z_te], "pred": [round(x, 2) for x in ex_preds]}
        print(
            f"  {fname:8s} | InSample R2={in_m['r2']:6.3f} RMSE={in_m['rmse']:6.3f} AICc={in_m['aicc']:6.2f} | "
            f"LOO-CV R2={loo_m['r2']:6.3f} RMSE={loo_m['rmse']:6.3f} | "
            f"Extrap RMSE={ex_m['rmse']:6.2f} (obs={[round(x,1) for x in z_te]} vs pred={[round(x,1) for x in ex_preds]})"
        )

    # 4. Complete 5-model zero-blackbox-param evaluation using LSE(gamma=2)
    p_z = fit_lse_fixed_gamma(Ls, zs, 2.0)
    p_zc = fit_lse_fixed_gamma(Ls, z_conc, 2.0)
    pred_zpos = [sigmoid(zhat / tau_z) for zhat in p_z["preds"]]
    pred_conc = [sigmoid(zhat / tau_c) for zhat in p_zc["preds"]]
    mres["blackbox_zero_param"] = {
        "vs_z_pos_rate": metrics(zpos, pred_zpos),
        "vs_concise_rate": metrics(concise, pred_conc),
        "vs_f1_retention": metrics(f1_ret, pred_zpos),
    }
    print(
        f"  [Zero-BB-Param LSE g=2] z_pos: R2={mres['blackbox_zero_param']['vs_z_pos_rate']['r2']:.3f} MAE={mres['blackbox_zero_param']['vs_z_pos_rate']['mae']:.3f} | "
        f"concise: R2={mres['blackbox_zero_param']['vs_concise_rate']['r2']:.3f} MAE={mres['blackbox_zero_param']['vs_concise_rate']['mae']:.3f} | "
        f"F1_ret: R2={mres['blackbox_zero_param']['vs_f1_retention']['r2']:.3f} MAE={mres['blackbox_zero_param']['vs_f1_retention']['mae']:.3f}"
    )
    results[mname] = mres

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"\n[SAVED] {OUT_JSON}")
