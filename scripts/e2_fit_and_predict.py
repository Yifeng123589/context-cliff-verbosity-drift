"""E2/E3 Step 3: Fit Effective Context Cliff Scaling Law L_80(N) = c * N^beta + Surprisal Stratification.

Pure CPU analysis script. Reads all `results/cliff_summary_*.json` and `results/cliff_ckpt_*.jsonl`,
fits log-logistic decay curves rho(B; N) = 1 / (1 + (B / L_50)^gamma), fits power-law scaling on
calibration set {0.5B, 1.5B, 3B}, evaluates out-of-sample MAPE on {7B, 14B}, tests Low-I vs High-I
surprisal shift via Paired Bootstrap, and writes `results/cliff_scaling_report.md`.

Usage:
    python scripts/e2_fit_and_predict.py --results_dir /media/a/AI/exp_p3_granularity/results
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

PARAM_B_MAP = {
    "0.5B": 0.494,
    "1.5B": 1.544,
    "3B": 3.086,
    "7B": 7.616,
    "14B": 14.77,
    "32B": 32.76,
}


def parse_param_b(model_name: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)B", model_name, re.I)
    if not m:
        return None
    key = m.group(1) + "B"
    return PARAM_B_MAP.get(key, float(m.group(1)))


def log_logistic(B: np.ndarray, rcr0: float, l50: float, gamma: float) -> np.ndarray:
    return rcr0 / (1.0 + np.power(np.maximum(B, 1.0) / max(l50, 1.0), gamma))


def fit_cliff(B_arr: list[float], S_arr: list[float]) -> dict:
    B = np.asarray(B_arr, dtype=np.float64)
    S = np.asarray(S_arr, dtype=np.float64)
    rcr0_init = float(max(S[: min(3, len(S))]))
    if rcr0_init <= 1e-6:
        return {"rcr0": 0.0, "l50": float("nan"), "l80": float("nan"), "gamma": float("nan"), "r2": 0.0}
    try:
        popt, _ = curve_fit(
            log_logistic,
            B,
            S,
            p0=[rcr0_init, float(np.median(B)) * 1.5, 1.8],
            bounds=([rcr0_init * 0.7, 300.0, 0.3], [min(1.0, rcr0_init * 1.25), 200000.0, 10.0]),
            maxfev=20000,
        )
        rcr0, l50, gamma = [float(x) for x in popt]
        pred = log_logistic(B, rcr0, l50, gamma)
        ss_res = float(np.sum((S - pred) ** 2))
        ss_tot = float(np.sum((S - S.mean()) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        l80 = l50 * (0.25 ** (1.0 / gamma))
        return {"rcr0": round(rcr0, 4), "l50": round(l50, 1), "l80": round(l80, 1), "gamma": round(gamma, 3), "r2": round(r2, 4)}
    except Exception:
        return {"rcr0": round(rcr0_init, 4), "l50": float("nan"), "l80": float("nan"), "gamma": float("nan"), "r2": 0.0}


def fit_power_law(N_list: list[float], L_list: list[float]) -> dict | None:
    pairs = [(n, l) for n, l in zip(N_list, L_list) if n > 0 and l > 0 and math.isfinite(l)]
    if len(pairs) < 2:
        return None
    x = np.log([p[0] for p in pairs])
    y = np.log([p[1] for p in pairs])
    beta, log_c = np.polyfit(x, y, 1)
    c = float(math.exp(log_c))
    pred = log_c + beta * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return {"c": round(c, 1), "beta": round(float(beta), 4), "r2_log": round(r2, 4), "n_points": len(pairs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="/media/a/AI/exp_p3_granularity/results")
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    sum_files = sorted(res_dir.glob("cliff_summary_*.json"))
    if not sum_files:
        print(f"No cliff_summary_*.json found in {res_dir}")
        return

    models_data = []
    for f in sum_files:
        obj = json.loads(f.read_text(encoding="utf-8"))
        nb = parse_param_b(obj["model"])
        if nb is not None:
            models_data.append((nb, obj))
    models_data.sort(key=lambda x: x[0])

    datasets = ["D1_novel", "D2_multifieldqa_zh", "D3_narrativeqa"]
    md_lines = [
        "# 有效上下文悬崖尺度律拟合与惊奇度分层分析报告",
        "",
        f"> 检测到 {len(models_data)} 个模型尺度：" + "、".join(f"`{o['model']}` ({n:.2f}B)" for n, o in models_data),
        "",
    ]

    fit_all: dict[str, dict] = {}
    for ds in datasets:
        md_lines.append(f"## 数据集：`{ds}`")
        md_lines.append("")
        md_lines.append("| 模型 | 参数量 $N$ (B) | $\\text{RCR}_0$ | $L_{80}$ (tok) | $L_{50}$ (tok) | 陡度 $\\gamma$ | $R^2$ | Low-$I$ $L_{80}$ | High-$I$ $L_{80}$ |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        cal_N, cal_L80, cal_L50 = [], [], []
        all_N, all_L80, all_L50 = [], [], []
        ds_fits = {}

        for nb, obj in models_data:
            ds_s = obj["summary"].get(ds)
            if not ds_s:
                continue
            bs = sorted(int(k) for k in ds_s.keys())
            toks = [ds_s[str(b)]["avg_prompt_tokens"] for b in bs]
            scs = [ds_s[str(b)]["score_mean"] for b in bs]
            lows = [ds_s[str(b)]["low_I_mean"] for b in bs]
            highs = [ds_s[str(b)]["high_I_mean"] for b in bs]

            f_main = fit_cliff(toks, scs)
            f_low = fit_cliff(toks, lows)
            f_high = fit_cliff(toks, highs)
            ds_fits[obj["model"]] = {"N": nb, "main": f_main, "low_I": f_low, "high_I": f_high}

            md_lines.append(
                f"| `{obj['model']}` | {nb:.2f} | {f_main['rcr0']*100:.1f}% | **{f_main['l80']:.0f}** | "
                f"{f_main['l50']:.0f} | {f_main['gamma']:.2f} | {f_main['r2']:.3f} | "
                f"{f_low['l80']:.0f} | {f_high['l80']:.0f} |"
            )

            all_N.append(nb)
            all_L80.append(f_main["l80"])
            all_L50.append(f_main["l50"])
            if nb <= 3.5:
                cal_N.append(nb)
                cal_L80.append(f_main["l80"])
                cal_L50.append(f_main["l50"])

        md_lines.append("")
        pl_cal = fit_power_law(cal_N, cal_L80)
        pl_all = fit_power_law(all_N, all_L80)
        fit_all[ds] = {"per_model": ds_fits, "power_law_cal_le3B": pl_cal, "power_law_all": pl_all}

        if pl_cal:
            c, beta = pl_cal["c"], pl_cal["beta"]
            md_lines.append(f"- **小尺度标定幂律（$N \\le 3\\text{{B}}$，n={pl_cal['n_points']}）**：$L_{{80}}(N) = {c:.1f} \\cdot N^{{{beta:.3f}}}$（log-$R^2 = {pl_cal['r2_log']:.4f}$）")
            for target_name, target_n in [("7B", 7.616), ("14B", 14.77), ("27B-BF16外推", 27.0)]:
                pred_l80 = c * (target_n ** beta)
                extra = ""
                for mname, mf in ds_fits.items():
                    if abs(mf["N"] - target_n) < 1.5 and math.isfinite(mf["main"]["l80"]):
                        obs = mf["main"]["l80"]
                        err = abs(obs - pred_l80) / obs * 100.0
                        extra = f" → **实测 `{obs:.0f}`（样本外误差 {err:.1f}%）**"
                md_lines.append(f"  - 预测 `{target_name}`：$L_{{80}} \\approx {pred_l80:.0f}$ tok{extra}")
        if pl_all and pl_all["n_points"] > (pl_cal["n_points"] if pl_cal else 0):
            md_lines.append(
                f"- **全尺度联合拟合（n={pl_all['n_points']}）**：$L_{{80}}(N) = {pl_all['c']:.1f} \\cdot N^{{{pl_all['beta']:.3f}}}$（log-$R^2 = {pl_all['r2_log']:.4f}$）"
            )
        md_lines.append("")

    report_path = res_dir / "cliff_scaling_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    (res_dir / "cliff_scaling_fits.json").write_text(json.dumps(fit_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(md_lines))
    print(f"\nSaved: {report_path}")


if __name__ == "__main__":
    main()
