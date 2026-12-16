# After Attention Dilutes: Verbosity Drift, MLP Output Shifts, and Decode-Time Steering in Long-Context QA

**Authors:** Xicheng Wu (`2630110125@stmail.ntu.edu.cn`), Lei Ma* (*Corresponding author: `malei@ntu.edu.cn`; Nantong University)

This repository contains the two-column LaTeX preprint (`paper/Wu_2026_After_Attention_Dilutes_Preprint.pdf` / `paper/main.pdf`), ready-to-upload arXiv source archive (`paper/arxiv_v1_latex_source.zip`), publication figures (`paper/figures/fig0_framework.{pdf,png}` + `fig1..fig7.{pdf,png}`), figure-generation script (`paper/generate_unified_figures.py`), white-box attribution, steering, and model-selection scripts (`scripts/tet/`), benchmark builders (`scripts/`), Colab notebooks (`notebooks/`), anti-prior narrative benchmark (`data/`), and archived results spanning **33,642 controlled BF16 generation runs** across **ten checkpoints from four families** (`Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct`, `Qwen3-8B`, `Meta-Llama-3.1-8B-Instruct`, `GLM-4-9B-0414`, `Gemma-2-9B-it`, and `Gemma-3-12B-it`; 2024–2025 generations) under greedy and **3-seed nucleus sampling (`T=0.7, top_p=0.9`, seeds `{101, 202, 303}`)** on four evidence-locked Chinese/English stress tests (`D1_novel`, `D2_multifieldqa_zh`, `D3_narrativeqa`, and exploratory `D4_conflict`).

> **Archive Coverage Note:** Of the **33,642** controlled generation runs reported in the paper (excluding 300 Stage-0 `D4` screening runs and 2,277 preliminary granularity runs), **28,088** are publicly archived here as per-item JSONL files, while **5,554** runs comprise **5,074** runs in aggregate JSON summaries or compressed archives (including the 780 five-checkpoint white-box traces, 960 sparse-attention probes, 1,520 `Llama-3.1-8B` `D2` steering runs, 240 locked `14B` runs, and 24 compressed `0.5B` full-tensor traces) plus **480** early exploratory traces (`360` `takeover_d2_v2` + `80` `D3@30k` + `40` `14B` prompt probes) recorded in `docs/CROSS_MODEL_TAKEOVER_FINDINGS.md`. In addition, `results/tet_and_steering/d4_conflict_run/gemma-2-9b-it/whitebox_runs.jsonl` retains the pre-fix 150-run log (mean closure error `41.1` before adding `Gemma2ScaledWordEmbedding`); the fixed 10-item re-audit (`0.044/0.118`) is reported as provisional alongside the 60-run `D2` raw JSONL (`0.045/0.117`). `results/tet_and_steering/paper1_nextgen_suite/nextgen_master_summary.json` summarizes all `11,020` JSONL records across all five checkpoints (`gemma2_9b`, `qwen25_7b`, `qwen3_8b`, `glm4_9b`, `gemma3_12b`; note the two 320-row `GLM-4` reverse files share 80 identical `r00_baseline_512` records, giving `5,920` unique Stage-2 runs / `33,562` unique controlled runs if deduplicated). `results/tet_and_steering/theory_verification_report_5models.json` stores canonical `gamma=2` LSE predictions in `per_budget[*].{R_lse_theory_pred, P_concise_lse_pred}` alongside `legacy_linear_*` provenance fields.

---

## Scoped Empirical Findings

1. **Format-Driven Token-F1 Cliffs under Locked Evidence (`10,568` runs):**
   - On evidence-locked controlled subsets (`D2`, `D3`; 100% gold-bearing paragraph inclusion criterion), lifting `max_new_tokens` from `36` to `256` shows high raw-output gold-token overlap (`Full Recall`: `90.1%` on `Qwen2.5-7B D2@30k`, `81.3%` on `14B`, `84.6%` on `GLM-4-9B-0414`; note `Full Recall` is a multi-line lexical token-bag overlap metric, not semantic correctness) even as Token-F1 plunges (`68.6% -> 24.7%` on `7B`) alongside `2x–4x` longer templated outputs.
   - Tail prompt re-anchoring (`tail_schema`) lifts Token-F1 by `+13–40pt` (`p < 0.001`) via an explicit **precision–recall trade-off** (reducing `Full Recall` `90.1% -> 63.9%` on `7B` and `81.3% -> 66.4%` on `14B`).

2. **Conditional Component Attribution (`3,634` active white-box & sparse traces):**
   - Hybrid frozen-RMSNorm Direct Logit Attribution (**TET v2.0**) holds to `0.022–0.071` mean additive residual across **seven audited checkpoints spanning all four families** (`GLM-4-9B` `0.022/0.064`, `Qwen2.5-7B` `0.037–0.053/0.207`, `Llama-3.1-8B` `0.039/0.100`, `Gemma-3-12B` `0.039/0.112`, `Gemma-2-9B` `0.045/0.117` on `D2`, `Qwen3-8B` `0.051/0.133`, `Qwen2.5-3B` `0.071/0.202`; `14B` shares the `Qwen2ForCausalLM` hook without separately logged closure).
   - Among five primary `D2`-traced checkpoints (`R^2 = 0.867–0.956` log-dilution), `Meta-Llama-3.1-8B` retains less system attention at 16k than `Qwen2.5-7B` (`32%` vs. `42%`) yet shows `0%` boilerplate and U-shaped late cosine recovery (`resid_cos: 0.783 -> 0.924`), whereas collapsing checkpoints exhibit growing opposing MLP logit shifts.

3. **White-Box-Calibrated Scaling Ansatz & Post-Hoc Sparse Probes:**
   - Coupling finite-`Z_0` dilution with the empirical MLP/Attention OLS log-slope ratio `kappa_mlp` yields a conditionally specified next-token odds proxy `Lambda(L) = Lambda_0 * (1 + (L/L_c)^gamma)^(-beta_eff)` fitting white-box `z_exact(L)` (`D2`: `R^2 = 0.881–0.978`; `D4`: `R^2 = 0.926–0.997`) and calibrating `concise_rate` via the operational non-boilerplate channel `z_concise / tau_c` without black-box outcome fitting (`R^2 = 0.913/0.912`, MAE `0.061/0.063` on `7B`/`Gemma-2`; ceiling-flat MAE `0.003–0.037` on `3B`/`Llama`/`14B`; substituting `z_exact` directly yields `R^2 = 0.594/0.515`). Out-of-sample comparison across four functional forms (`LSE_g2`, `LSE_g1`, `LogLin`, `QuadLnL`; `local_e4_lbo_audit.json`) shows mixed LOO-CV and unstable pre-knee tail extrapolation.
   - Post-hoc KV pruning (`960` runs on dense-trained `Qwen2.5-7B`) barely perturbs `ln Z` (`<= 0.22` at 98.2% pruning), while evicting `system` at `1.7k` co-triggers `+8.27` opposing MLP logits (`p < 0.001`).

4. **Decode-Time Steering, Heterogeneity, & Clean-Split Sensitivity (`15,120` greedy + `4,320` sampling runs):**
   - Decoding-only 1D MLP steering serves as an **effective (non-unique) handle on output verbosity/boilerplate** with heterogeneous effects across checkpoints (`D2[20:100]` `N=80`, Holm–Bonferroni `m=7`; strictly non-overlapping `D2[50:100]` `N=50`, deduplicated `N=79`, and joint clean+dedup `N=49` checks verified):
     - `Qwen2.5-7B`: Fwd `+13.43pt` (`cap256`), 3-seed sampling `+12.02pt` (`+11.05pt` on clean `[50:100]`, `p=0.0005`), Rev@512 `-46.8pt` (`-44.5pt` on `[50:100]`).
     - `Qwen3-8B`: Fwd `+9.20pt` (`p_Holm=0.007`, `+10.52pt` on `[50:100]`, flat `SubHit 46.2%`), 3-seed sampling `+10.04pt` (`+10.71pt` on `[50:100]`); Rev@512 n.s.
     - `GLM-4-9B-0414`: Mid-MLP `+9.88pt` (`Boil 88.8% -> 18.8%`, `SubHit 37.5% -> 28.8%`; `+7.54pt p=0.137` on `[50:100]`) and Early-MLP `+9.59pt` (`Boil 88.8% -> 65.0%`; `+11.96pt p=0.005` on `[50:100]`); late-MLP null in both greedy and sampling; Rev@512 `-1.27pt` (n.s., 16k-fit vector) / `-2.85pt` (`p=0.029`, 30k-fit vector; vs. random `-1.72pt`).
     - `Gemma-2-9B-it`: Fwd F1 null (`-0.34pt`, Markdown wrappers persist) with `Boil -58.8pt` (`-56.0pt` on `[50:100]`, `-55.0pt` sampling); Rev@512 F1 `-24.32pt` (`-24.79pt` on `[50:100]`).
     - **Undetected Forward F1 Effects (n.s. at `alpha=0.05`):** `Llama-3.1-8B` (`1,800` runs), late-MLP `Gemma-3-12B-it` (`0%` Boil through 30k, 5:1 global layers noted as an observational correlate; across all `m=7` arms, late-MLP is n.s. `+0.05/+0.82/+0.66pt`, early-MLP `+1.45pt` `p_Holm=0.049`, mid-MLP `-7.34pt` `p_Holm=0.078`), and locked out-of-sample `Qwen2.5-14B@30k` mid-MLP `L18--L28` (`N=80`: F1 `+1.17pt, p=0.695`; length `-2.69t, p_adj=0.006`; exploratory reverse `arm`-fitted mid-MLP at 512 shows nominal F1 drops `-2.68/-9.89pt`, `p=.033/.011`).
   - **Exploratory `D4_conflict` Lexical Probe (`68/70` four-model prior consensus; all traced/steered items inside the 68-item subset):** On `Qwen2.5-7B` alone, subtracting `v_fact` raises 16-token lexical entity adoption (`+22.5pt`, `p_adj=0.009`) and transfers in **one task direction** onto `D2@16k` (`+10.4pt` F1, `Boil 43.3% -> 3.3%`, length `28.7 -> 21.8t`), while `v_rule -> D4` is null (`-5.0pt` n.s.).

---

## Repository Layout

- `paper/` — Full preprint / TMLR edition (`main.tex`, `references.bib`, `main.bbl`, `Wu_2026_After_Attention_Dilutes_Preprint.pdf`, `arxiv_v1_latex_source.zip`), figure generator (`generate_unified_figures.py`), figures (`figures/fig0_framework*` + `fig1..fig7.{pdf,png}`), `verified_numbers.json`, and `paper/emnlp/` (official `\usepackage[review]{acl}` 8-page double-blind ARR/EMNLP submission edition: `main_emnlp.tex`, `acl.sty`, `acl_natbib.bst`, `ARR_Anonymous_Submission.pdf`, `ARR_Anonymous_Source.zip`, and `ARR_Anonymous_Supplementary_Code_Data.zip` containing anonymized code + 28,088 controlled JSONLs).
- `docs/` — Draft and TET synthesis notes (`UNIFIED_PAPER_DRAFT.md`, `TET_RESEARCH_SYNTHESIS.md`, `CROSS_MODEL_TAKEOVER_FINDINGS.md`, `TET_05B_FINDINGS.md`).
- `scripts/` — Granularity audit (`p3_run_*.py`), controlled-evidence sweeps (`e1_*.py`, `e2_*.py`, `e4_*.py`), expanded benchmark builder (`build_d2_expanded_bench.py`), and `scripts/tet/` (`tet_core.py`, `run_paper1_nextgen_suite.py`, `download_nextgen_models.py`, `run_local_e4_audit.py`, `run_sensitivity_audit.py`, `causal_mlp_steering.py`, `sparse_attn_partition_probe.py`, `run_d4_conflict_pipeline.py`).
- `requirements.txt` — Core dependency specification (`run_sensitivity_audit.py` and `run_local_e4_audit.py` require Python standard library only).
- `notebooks/` — Google Colab notebooks for L4 and A100 sweeps.
- `data/` — Original anti-prior 24-chapter Chinese fictional novel (`novel_full.md`), `chapter_spans.json`, and 16 fill-in-the-blank QA items (`gold_fill_v4.json`).
- `results/` — Archived per-item JSONL checkpoints (`28,088` controlled runs + `2,277` preliminary granularity runs) and aggregate summaries across `prelim_granularity/`, `controlled_cliff/`, `causal_e4/`, and `tet_and_steering/` (including `paper1_nextgen_suite/`, `d4_conflict_run/`, `local_e4_lbo_audit.json`, and `LOCAL_E4_A9_A11_AUDIT_REPORT.md`).

---

## Reproducibility & Harness Note

Primary sweeps use greedy decoding (`do_sample=False`, `seed=42`) supplemented by 3-seed nucleus sampling (`T=0.7, top_p=0.9`, seeds `{101, 202, 303}`; descriptive `±` spreads report population SD across seeds, `ddof=0`), in native `bfloat16` precision without quantization. Harness differences between `sparse_attn_partition_probe.py` and `run_tet_05b.py` (associated with the 25pt `Boil%` difference on `D2[0:20]@30k`) are documented in `results/tet_and_steering/LOCAL_E4_A9_A11_AUDIT_REPORT.md` and Table 17; all statistical contrasts compare strictly within unified harnesses via item-level paired bootstrap (`B=2,000`). To reproduce all post-hoc non-overlapping (`D2[50:100]`, `N=50`), deduplicated (`D2` `N=79`, `D3` `N=39`), and joint clean+deduplicated (`N=49`) sensitivity checks directly from archived JSONL files, run:

```bash
python scripts/tet/run_sensitivity_audit.py
```

---

## Acknowledgments

We are grateful to Ashish Vaswani et al. (2017) for *Attention Is All You Need*; to the Qwen Team, Meta AI, Google DeepMind, Zhipu AI, and the LongBench / MultiFieldQA / NarrativeQA authors for open-source models and benchmarks; and to Nantong University and Google Colab for GPU compute resources. Scripts and English polishing were assisted by AI tools (Google Gemini, StepFun, MiniMax), with all experiments and statistical audits independently executed and verified by the authors.

---

## Citation

```bibtex
@misc{wu2026afterattention,
  title  = {After Attention Dilutes: Verbosity Drift, MLP Output Shifts, and Decode-Time Steering in Long-Context QA},
  author = {Xicheng Wu and Lei Ma},
  year   = {2026},
  note   = {Preprint, Nantong University},
  url    = {https://github.com/Yifeng123589/context-cliff-verbosity-drift}
}
```
