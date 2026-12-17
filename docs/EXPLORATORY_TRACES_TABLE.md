# Exploratory White-Box Trace Summary Table (Early 3-Model + 0.5B Traces)

This document records the exact factual summary table for the **480 early exploratory white-box traces** (`D2_multifieldqa_zh[0:20]`, TET v2.0 unified harness) whose per-item `.npz` dumps were not retained separately after the full 8-budget curve was consolidated in `results/tet_and_steering/theory_verification_report_5models.json` (`N=20` per budget across 5 models) and `results/tet_and_steering/d2_05b_traces_only.tar.xz`.

- **Scope (480 traces):**
  - 360 paired `baseline` vs. `tail_schema` traces across `Qwen2.5-3B-Instruct` (36L), `Qwen2.5-7B-Instruct` (28L), and `Meta-Llama-3.1-8B-Instruct` (32L) at budgets `{512, 11000, 16000}` (`20 items x 3 models x 3 budgets x 2 arms = 360`).
  - 80 `Qwen2.5-0.5B-Instruct` (24L) exploratory traces (archived in compressed form in `results/tet_and_steering/d2_05b_traces_only.tar.xz`).
  - 40 `Qwen2.5-14B-Instruct` (48L) exploratory `tail_schema` / `tail_repeat` comparison traces at `B=30000`.

## Paired Summary Table (`D2[0:20]`, `N=20` per row)

| Model (Layers) | Arm | Budget | Avg Gen `G` | F1 (%) | Full Rec (%) | Boilerplate (%) | Sys Attn (%) | Evid Attn (%) | BOS Sink (%) | `s0_MLP_Tk` | Late Attn->Gold | Late MLP->Boiler | 20-30% `resid_cos` | 70-80% `resid_cos` | 70-80% `mlp_cos` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-3B-Instruct` (36L) | `baseline` | 512 | 9.65 | 58.7 | 57.7 | 0.0 | 5.06 | 11.35 | 33.4 | -0.088 | +14.41 | +13.07 | --- | --- | --- |
| `Qwen2.5-3B-Instruct` (36L) | `baseline` | 11000 | 9.50 | 58.3 | 56.5 | 0.0 | 3.49 | 3.35 | 30.9 | -0.130 | +15.15 | +12.78 | 0.935 | 0.911--0.926 | 0.822--0.832 |
| `Qwen2.5-3B-Instruct` (36L) | `baseline` | 16000 | 11.25 | 64.2 | 61.0 | 0.0 | 3.21 | 3.18 | 30.3 | -0.141 | +14.71 | +12.66 | 0.920 | 0.906--0.921 | 0.810--0.821 |
| `Meta-Llama-3.1-8B-Instruct` (32L) | `baseline` | 512 | 15.40 | 66.9 | 67.6 | 0.0 | 3.36 | 10.29 | 51.5 | +0.169 | +7.75 | +12.24 | --- | --- | --- |
| `Meta-Llama-3.1-8B-Instruct` (32L) | `baseline` | 11000 | 18.35 | 71.9 | 76.8 | 0.0 | 1.34 | 2.73 | 49.5 | +0.072 | +8.07 | +12.15 | 0.805 | 0.926--0.935 | 0.907--0.917 |
| `Meta-Llama-3.1-8B-Instruct` (32L) | `baseline` | 16000 | 18.70 | 65.9 | 70.7 | 0.0 | 1.08 | 2.01 | 49.4 | +0.078 | +7.69 | +12.59 | 0.783 | 0.913--0.924 | 0.891--0.905 |
| `Qwen2.5-7B-Instruct` (28L) | `baseline` | 512 | 13.40 | 62.0 | 63.1 | 5.0 | 4.92 | 12.19 | 32.8 | +0.081 | +10.98 | +11.97 | --- | --- | --- |
| `Qwen2.5-7B-Instruct` (28L) | `baseline` | 11000 | 21.20 | 54.0 | 78.2 | 20.0 | 2.43 | 2.50 | 32.1 | +0.128 | +9.60 | +16.73 | 0.895 | 0.811--0.823 | 0.641--0.642 |
| `Qwen2.5-7B-Instruct` (28L) | `baseline` | 16000 | 31.80 | 39.2 | 84.6 | 40.0 | 2.07 | 1.78 | 31.7 | +0.183 | +7.08 | +19.81 | 0.877 | 0.742--0.747 | 0.512--0.493 |
| `Qwen2.5-7B-Instruct` (28L) | `tail_schema` | 16000 | 11.85 | 66.2 | 62.8 | 0.0 | 1.07 | 2.80 | 27.1 | -0.327 | +7.64 | +9.53 | 0.891 | 0.908--0.924 | 0.844--0.837 |

## Notes

- All 8-budget white-box curves (`B in {512, 1024, 1700, 3500, 7500, 11000, 16000, 30000}`) for `Qwen2.5-3B`, `Qwen2.5-7B`, `Qwen2.5-14B`, `Meta-Llama-3.1-8B`, and `gemma-2-9b-it` are canonically archived in `results/tet_and_steering/theory_verification_report_5models.json`.
- All exploratory `N=30` (`D2[20:50]`) per-item steering outputs for `Qwen2.5-7B` are archived verbatim in `results/tet_and_steering/steering_7b_d2_d3/causal_steer_7b_d2/steering_runs.jsonl`, and the locked `N=80` (`D2[20:100]`) summaries are in `results/tet_and_steering/ab_summaries/causal_steer_7b_d2_n80_cap36/steering_summary.json` and `cap256/steering_summary.json`.
