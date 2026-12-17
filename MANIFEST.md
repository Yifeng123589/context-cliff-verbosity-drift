# Artifact Manifest & Run Accounting

This manifest maps every table, figure, and experimental suite in the paper to the exact files archived in this supplementary release.

## 1. Run Accounting

- **Total Controlled BF16 Runs:** **33,642** (**33,562 unique** after deduplicating 80 shared `GLM-4-9B-0414` `r00_baseline_512` records reused across two reverse-injection suites).
  - **28,088 per-item JSONL records** archived verbatim in `results/`:
    - `results/controlled_cliff/cliff_ckpt_*.jsonl`: 3,240 controlled-evidence length-sweep runs (`Qwen2.5-0.5B/1.5B/3B/7B` across `D1_novel`, `D2`, `D3`).
    - `results/causal_e4/e4_ckpt_*.jsonl`: 10,800 causal prompt-and-cap factorial runs (`Qwen2.5-7B/14B`, `Llama-3.1-8B`, `D2/D3`, 6 arms x 3 budgets x 2 caps).
    - `results/tet_and_steering/paper1_nextgen_suite/*/*.jsonl`: 11,020 runs across 5 models (`Qwen2.5-7B` 3-seed sampling; `Qwen3-8B`, `GLM-4-9B`, `Gemma-2-9B`, `Gemma-3-12B` Stage-1 white-box, Stage-2 forward/reverse steering, Stage-3 3-seed sampling).
    - `results/tet_and_steering/d4_conflict_run/d4_runs.jsonl`: 760 cross-family factual-conflict probe runs (`Qwen2.5-7B/14B`, `Llama-3.1-8B`, `Gemma-2-9B`).
    - `results/tet_and_steering/steering_7b_d2_d3/*/steering_runs.jsonl`: 1,700 per-item steering runs (`7B` exploratory `D2` `N=30`, `D3` `30k` & cross-lingual `N=40`, `D2`/`D3` reverse `512`).
    - `results/tet_and_steering/p0_14b_archive/`: 568 per-item runs (`14B` exploratory `D2` reverse & `tail_repeat` traces).
  - **5,074 runs in aggregate JSON / compressed archives:**
    - `results/tet_and_steering/ab_summaries/`: Locked `Qwen2.5-7B` `N=80` (`cap36` & `cap256`), single-layer sweep, and `Qwen2.5-14B` arm/layer steering summaries.
    - `results/tet_and_steering/theory_verification_report_5models.json`: 8-budget white-box curves across 5 models.
    - `results/tet_and_steering/p1a_14b_confirmatory_d2_50plus/`: `14B` locked forward steering on `D2[50:130]`.
    - `results/tet_and_steering/p1b_llama8b_d2/`: `Llama-3.1-8B` steering controls (`N=80`).
    - `results/tet_and_steering/p2a_sparse_*.json`: Post-hoc sparse-attention (QSA) diagnostic summaries (`K=512`, `K=2048`).
    - `results/tet_and_steering/d2_05b_traces_only.tar.xz`: Compressed `Qwen2.5-0.5B` traces.
  - **480 early exploratory white-box traces:** Tabulated in `docs/EXPLORATORY_TRACES_TABLE.md`.
- **Preliminary Granularity Runs (Separate, Not Counted in 33,642):** **2,277** per-item runs archived in `results/prelim_granularity/` (`D1_novel` chunk-granularity pilot).

## 2. Paper-to-File Map

| Paper Element | Source Files | Reproduction Script (No GPU Needed) |
|---|---|---|
| Table 1 (`E4` Prompt/Cap Factorial) | `results/causal_e4/e4_ckpt_*.jsonl`, `local_e4_lbo_audit.json` | `python scripts/tet/run_local_e4_audit.py` |
| Table 2 (White-Box Attribution & 3 Patterns) | `results/tet_and_steering/theory_verification_report_5models.json`, `docs/EXPLORATORY_TRACES_TABLE.md` | `python scripts/tet/audit_scaling_loocv.py` |
| Table 3 (Forward Steering + Precision + Controls) | `results/tet_and_steering/ab_summaries/causal_steer_7b_d2_n80_cap36/steering_summary.json`, `paper1_nextgen_suite/*/*.jsonl` | `python scripts/tet/rebuild_nextgen_summary.py` |
| Table 4 & Appendix (Full-Arm Sensitivity, MLP vs. Late-Attn, D3 Dedup, Strict D1) | `results/tet_and_steering/paper1_nextgen_suite/`, `steering_7b_d2_d3/`, `results/controlled_cliff/` | `python scripts/tet/run_sensitivity_audit.py` |
| Appendix (D4 Conflict Probe) | `results/tet_and_steering/d4_conflict_run/` | `results/tet_and_steering/d4_conflict_run/d4_master_summary.json` |
| `D1_novel` Exploratory Anti-Prior Control | `data/novel_full.md`, `data/chapter_spans.json`, `data/gold_fill_v4.json` | `scripts/p3_run_d1_novel.py` |
