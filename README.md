# After Attention Dilutes: Late-MLP Takeover and Context-vs-Prior Phase Transitions in Long-Context LLMs

**Authors:** Xicheng Wu (`2630110125@stmail.ntu.edu.cn`), Lei Ma* (*Corresponding author: `malei@ntu.edu.cn`; Nantong University)

This repository contains the unified two-column LaTeX preprint (`paper/Wu_2026_After_Attention_Dilutes_Preprint.pdf` / `paper/main.pdf`), publication figures (`paper/figures/fig0_framework.{pdf,png}` + `fig1..fig7.{pdf,png}`), figure-generation script (`paper/generate_unified_figures.py`), complete white-box & causal-steering source code (`scripts/tet/`), benchmark builders (`scripts/`), Colab notebooks (`notebooks/`), anti-prior narrative benchmark (`data/`), and archived results spanning **22,622 controlled greedy BF16 inferences** (plus `300` Stage-0 `D4` consensus-screening runs and an `N=269` preliminary granularity audit) across **seven models from three independent families** (`Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `Gemma-2-9B-it`) and **four bilingual benchmarks** (`D1_novel`, `D2_multifieldqa_zh`, `D3_narrativeqa`, and counterfactual `D4_conflict`).

---

## Four-Act Unified Findings

1. **Act I — Behavioral Disentanglement & Leaderboard Inversion (`10,568` inferences):**
   - Lifting `max_new_tokens` from `36` to `256` reveals intact gold-fact Recall (`90.1%` on `Qwen2.5-7B D2@30k`, `SubHit 52.0%`; `52.4%` on `D3@30k`) masked by unprompted boilerplate verbosity drift (`80.1` tok mean).
   - A `2x2`-style prompt ablation (`tail_schema`) restores F1 on **`D2@30k` (`64.4%`, `+39.7pt`, `p < 0.001`)**, **`14B D2@30k` (`62.8%`, `+23.9pt`, `p < 0.001`)**, and **`D3@30k` (`36.1%`, `+20.0pt`, `p < 0.001`)**, reversing the naive cross-family ranking inversion against `3B` (`52.3%`) and `Llama-3.1-8B` (`60.5%`). On drift-free `D1_novel`, `7B` preserves a `+16.7pt` reading lead (`p = 0.025`).
2. **Act II — Track-Every-Token (TET v2.0) & Three Residual Regimes:**
   - Frozen-RMSNorm Contrastive DLA is now closure-audited across **all three families** (`0.5B <= 0.143`, `3B` mean `0.071`/max `0.202`, `7B` `0.053`/`0.207`, `Llama-3.1-8B` `0.039`/`0.100`, `Gemma-2-9B` `0.044`/`0.118` logits) and refutes *"attention dilution => drift"*: **`Meta-Llama-3.1-8B`** dilutes system attention *fastest* (`32%` retained at 16k; slope `-0.393`; `0.61%` at 30k) yet sustains `0.0%` boilerplate and `100.0%` `D4_conflict` accuracy via **task-invariant U-shaped late-layer self-healing** (`resid_cos: 0.783 -> 0.924` on `D2`, `0.748 -> 0.893` on `D4`).
   - Models stratify into **Regime I** (`Qwen2.5-3B`: mid-layer zero-dilution anchor), **Regime II** (`Meta-Llama-3.1-8B`: diluted attention + late self-healing), and **Regime III** (`Qwen2.5-7B/14B/0.5B`, `Gemma-2-9B-it`: **Late-MLP Takeover**, `+7.83` logits on `7B`, `+12.18` on `Gemma-2`).
3. **Act III — Context-vs-Prior Phase-Transition Law & Partition Stress Tests (`1,470` white-box traces + `960` sparse probes):**
   - Retaining the exact Softmax partition constant `Z_0` alongside state-dependent MLP takeover gain `kappa_mlp` derives the dimensionless **Context-to-Prior Weight Ratio** `Lambda(L) = exp(z(L)) = Lambda_0 * (1 + (L/L_c)^gamma)^(-beta_eff) <> 1` (normalizing the default prior to `1`). At fixed `gamma=2`, this fits white-box log-odds across all 5 models / 3 families on `D2` (`R^2 = 0.881–0.978`) and all 4 models on counterfactual `D4_conflict` (`R^2 = 0.926–0.997`), and predicts black-box concise rates with **zero fitted black-box parameters** (`R^2 = 0.912` on both `Qwen2.5-7B` and `Gemma-2-9B-it`).
   - Inference-time sparse-attention probes (Top-`K` and micro-block QSA, `K in {512, 2048}`) demonstrate **Gumbel extreme-value invariance** (`98.2%` key pruning changes `ln Z` by only `0.22`, leaving `Lambda(L)` and the dense cliff intact at LSE `R^2 = 0.9992`), while system-token eviction (`topk_evict_sys@1.7k`) causally triggers `+8.27` logits of Late-MLP Takeover—mirrored natively by `Gemma-2-9B-it`'s `W=4,096` sliding window.
4. **Act IV — Bidirectional Steering, Scale/Regime Boundaries & Cross-Domain `D4_conflict` Transfer (`9,120` steering inferences):**
   - Subtracting a rank-1 held-out `L19–L25` MLP drift vector on `Qwen2.5-7B@16k` (`N=80`) yields a zero-prompt, Recall-preserving recovery (`+13.43pt`, `-20.43t`, Full Recall `85.2% -> 86.1%`, `p < 0.001` under `cap=256`; `+12.54pt` under `cap=36`), resolves into a 4-layer cascade (`L19–L22`), reverse-injects an `81%–83%` cliff at `512` tokens (`N=80` ZH / `N=40` EN), double-dissociates late Attention (language-agnostic length valve) from late MLP (language-specific boilerplate prior), produces a **strict bidirectional null on Regime-II `Meta-Llama-3.1-8B`** (`1,800` inferences across `D2` + `D4`, `0.0%` boilerplate / `100.0%` `D4` accuracy through `2x` dose), and characterizes the rank-1 steering boundary on pre-registered `Qwen2.5-14B@30k` (`N=80`: length compression `-2.69t`, `p=0.003`; F1 null `+1.17pt`, `p=0.695`).
   - **Cross-Domain Counterfactual Knowledge Conflict (`D4_conflict`, `1,800` controlled runs):** On `Qwen2.5-7B`, factual-conflict (`v_fact`) and format-drift (`v_rule`) MLP vectors share a unified early-layer trunk (`L00–L08`, `cos ~ 0.90`, peak `0.966`) before branching in `L19–L25` (`cos = 0.278`, `>16 sigma`). Subtracting `v_fact` rescues held-out `D4@30k` (`72.5% -> 95.0%`, `+22.5pt`, `p = 0.003`) and **transfers zero-shot bidirectionally onto open-ended `D2@16k`** (`-v_fact`: `+10.4pt` F1, `p=0.002`, `Boil 43.3% -> 3.3%`; `+v_fact`: `-22.9pt` F1, `100.0%` boilerplate).

---

## Repository Layout

- `paper/` — Two-column LaTeX source (`main.tex`, `references.bib`), figure generator (`generate_unified_figures.py`), vector/PNG figures (`figures/fig0_framework` + `fig1..fig7.{pdf,png}`), compiled preprint (`Wu_2026_After_Attention_Dilutes_Preprint.pdf`, `main.pdf`), and verification JSON (`verified_numbers.json`).
- `docs/` — Master unified draft (`UNIFIED_PAPER_DRAFT.md`) and TET synthesis notes (`TET_RESEARCH_SYNTHESIS.md`, `CROSS_MODEL_TAKEOVER_FINDINGS.md`, `TET_05B_FINDINGS.md`).
- `scripts/` — Granularity audit (`p3_run_*.py`), controlled-evidence & causal sweeps (`e1_*.py`, `e2_*.py`, `e4_*.py`), expanded benchmark builder (`build_d2_expanded_bench.py`), and complete **TET v2.0 / sparse-probe / theory-fit / bidirectional-steering / `D4_conflict` pipeline** (`scripts/tet/`).
- `notebooks/` — Google Colab notebooks for L4 (24 GB) and A100 (40/80 GB) sweeps.
- `data/` — Original anti-prior 24-chapter Chinese fictional novel (`novel_full.md`, 59,280 chars), `chapter_spans.json`, and 16 fill-in-the-blank QA items (`gold_fill_v4.json`).
- `results/` — Raw JSONL checkpoints and summaries for all phases (`prelim_granularity/`, `controlled_cliff/`, `causal_e4/`, `tet_and_steering/` including 5-model theory report, `960`-run sparse probes, `0.5B` compressed full-tensor archive, `7B`/`14B`/`Llama` bidirectional steering summaries, confirmatory `N=80` archives, and `d4_conflict_run/` 4-model white-box + cross-domain steering archive).

---

## Reproducibility & Nondeterminism Note

All evaluations use deterministic greedy decoding (`do_sample=False`), fixed seeds (`seed=42`), and native `bfloat16` precision without quantization. Exact bit-for-bit reproduction of trailing decimals can vary across GPU architectures (e.g., NVIDIA L4 vs. A100 vs. local RTX GPUs), CUDA/SDPA kernels, and PyTorch/`transformers` releases due to BF16 non-associativity, while identical-hardware runs are bit-identical and all macroscopic conclusions rest on bootstrap-verified (`B=2,000`) large effects.

---

## Acknowledgments

We are grateful to Ashish Vaswani et al. (2017) for *Attention Is All You Need*, whose attention formulation directly inspired our investigation of Softmax dilution and residual-stream dynamics; to the Qwen Team, Meta AI, Google DeepMind, and the LongBench / MultiFieldQA / NarrativeQA authors for open-source models and benchmarks; and to Nantong University and Google Colab for GPU compute resources. Scripts and English polishing were assisted by AI tools (Google Gemini, StepFun, MiniMax), with all experiments and statistical audits independently executed and verified by the authors.

---

## Citation

```bibtex
@misc{wu2026afterattention,
  title  = {After Attention Dilutes: Late-MLP Takeover and Context-vs-Prior Phase Transitions in Long-Context LLMs},
  author = {Xicheng Wu and Lei Ma},
  year   = {2026},
  note   = {Preprint, Nantong University},
  url    = {https://github.com/Yifeng123589/context-cliff-verbosity-drift}
}
```
