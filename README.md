# After Attention Dilutes: MLP Takeover, Context-vs-Prior Regime Shifts, and Causal Boundaries in Long-Context QA

**Authors:** Xicheng Wu (`2630110125@stmail.ntu.edu.cn`), Lei Ma* (*Corresponding author: `malei@ntu.edu.cn`; Nantong University)

This repository contains the unified two-column LaTeX preprint (`paper/Wu_2026_After_Attention_Dilutes_Preprint.pdf` / `paper/main.pdf`), ready-to-upload arXiv source archive (`paper/arxiv_v1_latex_source.zip`), publication figures (`paper/figures/fig0_framework.{pdf,png}` + `fig1..fig7.{pdf,png}`), figure-generation script (`paper/generate_unified_figures.py`), complete white-box, causal-steering, and model-selection source code (`scripts/tet/`), benchmark builders (`scripts/`), Colab notebooks (`notebooks/`), anti-prior narrative benchmark (`data/`), and archived results spanning **33,642 controlled BF16 inferences** (plus `300` Stage-0 `D4` consensus-screening runs and an `N=269` preliminary granularity audit) across **ten models from four independent families** (`Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct`, `Qwen3-8B`, `Meta-Llama-3.1-8B-Instruct`, `GLM-4-9B-0414`, `Gemma-2-9B-it`, and `Gemma-3-12B-it`) spanning **2024–2025 model generations**, under both greedy and **3-seed stochastic nucleus sampling (`T=0.7, top_p=0.9`)**, across **four Chinese/English benchmarks** (`D1_novel`, `D2_multifieldqa_zh`, `D3_narrativeqa`, and counterfactual `D4_conflict`).

---

## Core Findings

1. **Phenomenon — Behavioral Disentanglement & Leaderboard Inversion (`10,568` inferences):**
   - Lifting `max_new_tokens` from `36` to `256` reveals intact gold-fact Recall (`90.1%` on `Qwen2.5-7B D2@30k`, `81.3%` on `14B`, `84.6%` on `GLM-4-9B-0414`) masked by unprompted boilerplate verbosity drift.
   - A `2x2`-style prompt ablation (`tail_schema`) restores F1 on **`Qwen2.5-7B D2@30k` (`64.4%`, `+39.7pt`, `p < 0.001`)**, **`14B D2@30k` (`62.8%`, `+23.9pt`, `p < 0.001`)**, **`GLM-4-9B@30k` (`64.6%`, `+35.1pt`, `p < 0.001`)**, and **`D3@30k` (`36.1%`, `+20.0pt`, `p < 0.001`)**, reversing naive cross-family ranking inversions against `3B` (`52.3%`) and `Llama-3.1-8B` (`60.5%`). On drift-free `D1_novel`, `7B` preserves a `+16.7pt` reading lead (`p = 0.025`).

2. **Mechanism — Track-Every-Token (TET v2.0) & Residual Regimes (`3,634` active white-box & sparse traces):**
   - Frozen-RMSNorm Contrastive DLA is closure-audited across **seven models spanning all four families** (`0.022–0.071` mean logits, max `<= 0.207`: `GLM-4-9B` `0.022/0.064`, `Qwen2.5-7B` `0.037–0.053/0.207`, `Llama-3.1-8B` `0.039/0.100`, `Gemma-3-12B` `0.039/0.112`, `Gemma-2-9B` `0.044–0.045/0.118`, `Qwen3-8B` `0.051/0.133`, `Qwen2.5-3B` `0.071/0.202`; `14B` shares the `Qwen2ForCausalLM` hook without separately logged closure).
   - Among the five primary `D2`-traced models (`R^2 = 0.867–0.956` log-dilution), **`Meta-Llama-3.1-8B`** retains less system attention at 16k than `Qwen2.5-7B` (`32%` vs. `42%`; `0.61%` at 30k) yet sustains `0.0%` boilerplate and `100.0%` `D4_conflict` accuracy via **task-invariant U-shaped late-layer self-healing** (`resid_cos: 0.783 -> 0.924` on `D2`, `0.748 -> 0.893` on `D4`).
   - Models stratify into **Regime I** (`Qwen2.5-3B`, `Gemma-3-12B-it` 5:1 global-layer anchoring), **Regime II** (`Meta-Llama-3.1-8B`: diluted attention + late self-healing), and **Regime III** (`Qwen2.5-7B/14B/0.5B`, `Qwen3-8B`, `GLM-4-9B-0414`, `Gemma-2-9B-it`: **MLP Takeover**, whose causal depth tracks each model's `mlp_cos` dip).

3. **Scaling Model — Context-vs-Prior Weight Ratio, Out-of-Sample Model Selection & Sparse Probes:**
   - Retaining Softmax partition constant `Z_0` alongside MLP gain `kappa_mlp` yields the dimensionless **Context-to-Prior Weight Ratio** `Lambda(L) = exp(z(L)) = Lambda_0 * (1 + (L/L_c)^gamma)^(-beta_eff) <> 1`. At fixed `gamma=2`, it fits white-box log-odds on `D2` (`R^2 = 0.881–0.978`) and `D4_conflict` (`R^2 = 0.926–0.997`), and calibrates black-box concise rates with **no black-box outcomes used for fitting** (`R^2 = 0.912–0.913` on `7B`/`Gemma-2`; MAE `0.003–0.037` on ceiling-flat `3B`/`Llama`/`14B`).
   - Four-form out-of-sample model comparison (`LSE_g2`, `LSE_g1`, `LogLin`, `QuadLnL` via AICc, LOO-CV, and forward-tail extrapolation) shows `LSE_g2` beats `LSE_g1` on 5/5 models (`Delta AICc = 4.95–7.78`) and wins LOO-CV on 3/5, while forward extrapolation is unstable and pre-knee `L_c` cannot be localized—establishing `Lambda(L)` strictly as a **mechanism-derived empirical scaling model**.
   - Inference-time sparse-attention probes (`960` runs, Top-`K` and micro-block QSA, `K in {512, 2048}`) provide evidence consistent with **Gumbel extreme-value invariance** (`98.2%` key pruning changes `ln Z` by `<= 0.22`, LSE `R^2 = 0.9992`), while system-token eviction (`topk_evict_sys@1.7k`) triggers `+8.27` logits of MLP Takeover—mirrored natively by `Gemma-2-9B-it`'s `W=4,096` sliding window.

4. **Causal Boundaries — Four-Family, Cross-Generation, 3-Seed Sampling & `D4_conflict` Transfer (`15,120` greedy steering + `4,320` sampling runs):**
   - **Style-vs-Content Separation:** On open-ended `D2`/`D3`, baseline retrieval is already intact (`81%–90%` uncapped Recall) and decoding-only 1D MLP steering reverses **format/boilerplate takeover** without harming retrieval; on single-entity `D4_conflict`, the same mechanism extends to factual context adherence (`+22.5pt`, `p_adj = 0.009`) with zero-shot bidirectional transfer onto `D2@16k` (`+10.4pt` F1 on `-v_fact`; `100.0%` boilerplate on `+v_fact`).
   - **Cross-Family & Cross-Generation Replication (`N=80` held-out, Holm–Bonferroni `m=7`):** Forward causal effects replicate across **four Regime-III models from three independent families**—`Qwen2.5-7B` (`+13.43pt` cap256 / `+12.02pt` sampling), `Qwen3-8B` (`+9.20pt`, `p_Holm = 0.007` / `+10.04pt` sampling, higher Recall than baseline), `GLM-4-9B-0414` (mid-MLP `+9.88pt`, `p_Holm = 0.042`, `Boil 88.8% -> 18.8%`; early-MLP `+9.59pt`, `p_Holm = 0.0035`, `Boil 88.8% -> 65.0%`), and `Gemma-2-9B-it` (Fwd F1 null `-0.34pt` due to Markdown wrappers, `Boil -58.8pt` greedy / `-55.0pt` sampling)—while reverse F1 cliffs are established in two (`Qwen2.5-7B` `81%–83%` Boil; `Gemma-2-9B` `-24.32pt` F1, `38.8%` Boil).
   - **Explicit Nulls & Rank-1 Boundary:** `Meta-Llama-3.1-8B` (`1,800` runs across `D2` + `D4`) and generational successor **`Gemma-3-12B-it`** (5:1 local:global `W=1,024`, `0%` Boil through 30k) show no detectable bidirectional steering effect (`n.s.`), and `Qwen2.5-14B@30k` delineates a rank-1 boundary (locked out-of-sample `N=80` F1 null `+1.17pt`, `p = 0.695`; length compression `-2.69t`, `p_adj = 0.006`).

---

## Repository Layout

- `paper/` — Two-column LaTeX source (`main.tex`, `references.bib`, `main.bbl`), arXiv source package (`arxiv_v1_latex_source.zip`), figure generator (`generate_unified_figures.py`), vector/PNG figures (`figures/fig0_framework` + `fig1..fig7.{pdf,png}`), compiled preprint (`Wu_2026_After_Attention_Dilutes_Preprint.pdf`, `main.pdf`), and verification JSON (`verified_numbers.json`).
- `docs/` — Master unified draft (`UNIFIED_PAPER_DRAFT.md`) and TET synthesis notes (`TET_RESEARCH_SYNTHESIS.md`, `CROSS_MODEL_TAKEOVER_FINDINGS.md`, `TET_05B_FINDINGS.md`).
- `scripts/` — Granularity audit (`p3_run_*.py`), controlled-evidence & causal sweeps (`e1_*.py`, `e2_*.py`, `e4_*.py`), expanded benchmark builder (`build_d2_expanded_bench.py`), and complete **TET v2.0 / sparse-probe / theory-fit / bidirectional-steering / `D4_conflict` / cross-generation 3-seed sampling / local AICc+LOO-CV audit pipeline** (`scripts/tet/`, including `run_paper1_nextgen_suite.py`, `download_nextgen_models.py`, and `run_local_e4_audit.py`).
- `notebooks/` — Google Colab notebooks for L4 (24 GB) and A100 (40/80 GB) sweeps.
- `data/` — Original anti-prior 24-chapter Chinese fictional novel (`novel_full.md`, 59,280 chars), `chapter_spans.json`, and 16 fill-in-the-blank QA items (`gold_fill_v4.json`).
- `results/` — Raw JSONL checkpoints and summaries for all phases (`prelim_granularity/`, `controlled_cliff/`, `causal_e4/`, `tet_and_steering/` including 5-model theory report, `960`-run sparse probes, `0.5B` compressed full-tensor archive, `7B`/`14B`/`Llama` bidirectional steering summaries, `d4_conflict_run/`, `local_e4_lbo_audit.json` & `LOCAL_E4_A9_A11_AUDIT_REPORT.md`, and the complete `11,020`-run `paper1_nextgen_suite/` archive covering `Qwen3-8B`, `GLM-4-9B-0414`, `Gemma-2-9B-it`, `Gemma-3-12B-it`, and `Qwen2.5-7B`).

---

## Reproducibility & Harness Note

Primary sweeps use deterministic greedy decoding (`do_sample=False`, `seed=42`) supplemented by 3-seed nucleus sampling (`T=0.7, top_p=0.9`, seeds `{11, 22, 33}`), all in native `bfloat16` precision without quantization. Harness differences between `sparse_attn_partition_probe.py` and `run_tet_05b.py` (explaining the 65% vs. 90% `Boil%` gap on `D2[0:20]@30k`) are explicitly audited in `results/tet_and_steering/LOCAL_E4_A9_A11_AUDIT_REPORT.md` and Table 17 of the paper; all statistical comparisons are performed strictly within unified harnesses via item-level paired bootstrap (`B=2,000`).

---

## Acknowledgments

We are grateful to Ashish Vaswani et al. (2017) for *Attention Is All You Need*, whose attention formulation directly inspired our investigation of Softmax dilution and residual-stream dynamics; to the Qwen Team, Meta AI, Google DeepMind, Zhipu AI, and the LongBench / MultiFieldQA / NarrativeQA authors for open-source models and benchmarks; and to Nantong University and Google Colab for GPU compute resources. Scripts and English polishing were assisted by AI tools (Google Gemini, StepFun, MiniMax), with all experiments and statistical audits independently executed and verified by the authors.

---

## Citation

```bibtex
@misc{wu2026afterattention,
  title  = {After Attention Dilutes: MLP Takeover, Context-vs-Prior Regime Shifts, and Causal Boundaries in Long-Context QA},
  author = {Xicheng Wu and Lei Ma},
  year   = {2026},
  note   = {Preprint, Nantong University},
  url    = {https://github.com/Yifeng123589/context-cliff-verbosity-drift}
}
```
