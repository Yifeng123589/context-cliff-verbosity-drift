# After Attention Dilutes: Late-MLP Residual-Stream Takeover Explains and Controls Long-Context QA Cliffs

**Authors:** Xicheng Wu (`2630110125@stmail.ntu.edu.cn`), Lei Ma* (*Corresponding author: `malei@ntu.edu.cn`; Nantong University)

This repository contains the unified two-column LaTeX preprint (`paper/Wu_2026_After_Attention_Dilutes_Preprint.pdf` / `paper/main.pdf`), publication figures (`paper/figures/fig1..fig6.{pdf,png}`), figure-generation script (`paper/generate_unified_figures.py`), complete white-box & causal-steering source code (`scripts/tet/`), benchmark builders (`scripts/`), Colab notebooks (`notebooks/`), anti-prior narrative benchmark (`data/`), and archived results spanning **20,822 controlled greedy BF16 inferences** (plus an `N=269` preliminary granularity audit) across **seven models from three independent families** (`Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `Gemma-2-9B-it`).

---

## Four-Act Unified Findings

1. **Act I — Behavioral Disentanglement & Leaderboard Inversion (`10,568` inferences):**
   - Lifting `max_new_tokens` from `36` to `256` reveals intact gold-fact Recall (`90.1%` on `Qwen2.5-7B D2@30k`, `SubHit 52.0%`; `52.4%` on `D3@30k`) masked by unprompted boilerplate verbosity drift (`80.1` tok mean).
   - A `2x2`-style prompt ablation (`tail_schema`) restores F1 on both **`D2@30k` (`64.4%`, `+39.7pt`, `p < 0.001`)**, **`14B D2@30k` (`62.8%`, `+23.9pt`, `p < 0.001`)**, and **`D3@30k` (`36.1%`, `+20.0pt`, `p < 0.001`)**, reversing the naive cross-family ranking inversion against `3B` (`52.3%`) and `Llama-3.1-8B` (`60.5%`). On drift-free `D1_novel`, `7B` preserves a `+16.7pt` reading lead (`p = 0.025`).
2. **Act II — Track-Every-Token (TET v2.0) & Three Residual Regimes:**
   - Frozen-RMSNorm Contrastive DLA (`<= 0.143` logit closure error across 361 decode steps) refutes *"attention dilution => drift"*: **`Meta-Llama-3.1-8B`** dilutes system attention *fastest* (`32%` retained at 16k; slope `-0.393`; `0.61%` at 30k) yet sustains `0.0%` boilerplate via U-shaped late-layer self-healing (`resid_cos: 0.783 -> 0.924`, `mlp_cos -> 0.936`).
   - Models stratify into **Regime I** (`Qwen2.5-3B`: mid-layer zero-dilution anchor), **Regime II** (`Meta-Llama-3.1-8B`: diluted attention + late self-healing), and **Regime III** (`Qwen2.5-7B/14B/0.5B`, `Gemma-2-9B-it`: **Late-MLP Takeover**, `+7.83` logits on `7B`, `+12.18` on `Gemma-2`).
3. **Act III — Mechanism-Derived Log-Logistic Scaling & Partition Stress Tests (`780` white-box traces + `960` sparse probes):**
   - Retaining the exact Softmax partition constant `Z_0` alongside state-dependent MLP takeover gain `kappa_mlp` derives the unapproximated log-odds law `z(L) = c_0 - beta_eff * ln(1 + (L/L_c)^gamma)`, fitting across all 5 models / 3 families (`R^2 = 0.881–0.978` on `z_exact`; `0.924–0.978` on the four non-anchored models) and predicting black-box concise rates with **zero fitted black-box parameters** (`R^2 = 0.912` on both `Qwen2.5-7B` and `Gemma-2-9B-it`). Tables 5 & 14 and Figure 3 use the exact LSE (`gamma=2`) pipeline stored in `lse_gamma2_fits` and `lse_zero_param_eval` inside `theory_verification_report_5models.json` (reproduced identically by `paper/generate_unified_figures.py`).
   - Inference-time sparse-attention probes (Top-`K` and micro-block QSA, `K in {512, 2048}`) demonstrate **Gumbel extreme-value invariance** (`98.2%` key pruning changes `ln Z` by only `0.22` and reproduces the dense cliff at LSE `R^2 = 0.9992`), while system-token eviction (`topk_evict_sys@1.7k`) causally triggers `+8.27` logits of Late-MLP Takeover---mirrored natively by `Gemma-2-9B-it`'s `W=4,096` sliding window.
4. **Act IV — Bidirectional Zero-Prompt Steering & Scale/Regime Boundaries (`8,010` steering inferences):**
   - Subtracting a rank-1 held-out `L19–L25` MLP drift vector on `Qwen2.5-7B@16k` (`N=80`) offers a zero-prompt, Recall-preserving trade-off relative to `tail_schema` (`+13.43pt`, `-20.43t`, Full Recall `85.2% -> 86.1%`, `p < 0.001` under `cap=256`; `+12.54pt` under `cap=36`), resolves into a 4-layer cascade (`L19–L22`), reverse-injects an `81%–83%` cliff at `512` tokens (`N=80` ZH / `N=40` EN), double-dissociates late Attention (language-agnostic length valve) from late MLP (language-specific boilerplate prior), produces a **strict bidirectional null on Regime-II `Meta-Llama-3.1-8B`** (`N=80`, `1,520` inferences, `Boil=0.0%` through `2x` dose), and characterizes the rank-1 steering boundary on pre-registered `Qwen2.5-14B@30k` (`N=80`: length compression `-2.69t`, `p=0.003`; F1 null `+1.17pt`, `p=0.695`).

---

## Repository Layout

- `paper/` — Two-column LaTeX source (`main.tex`, `references.bib`), figure generator (`generate_unified_figures.py`), vector/PNG figures (`figures/fig1..fig6.{pdf,png}`), compiled preprint (`Wu_2026_After_Attention_Dilutes_Preprint.pdf`, `main.pdf`), and verification JSON (`verified_numbers.json`).
- `docs/` — Master unified draft (`UNIFIED_PAPER_DRAFT.md`) and TET synthesis notes (`TET_RESEARCH_SYNTHESIS.md`, `CROSS_MODEL_TAKEOVER_FINDINGS.md`, `TET_05B_FINDINGS.md`).
- `scripts/` — Granularity audit (`p3_run_*.py`), controlled-evidence & causal sweeps (`e1_*.py`, `e2_*.py`, `e4_*.py`), expanded benchmark builder (`build_d2_expanded_bench.py`), and complete **TET v2.0 / sparse-probe / theory-fit / bidirectional-steering suite** (`scripts/tet/`).
- `notebooks/` — Google Colab notebooks for L4 (24 GB) and A100 (40/80 GB) sweeps.
- `data/` — Original anti-prior 24-chapter Chinese fictional novel (`novel_full.md`, 59,280 chars), `chapter_spans.json`, and 16 fill-in-the-blank QA items (`gold_fill_v4.json`).
- `results/` — Raw JSONL checkpoints and summaries for all phases (`prelim_granularity/`, `controlled_cliff/`, `causal_e4/`, `tet_and_steering/` including 5-model theory report, `960`-run sparse probes, `0.5B` compressed full-tensor archive, `7B`/`14B`/`Llama` bidirectional steering summaries, and confirmatory `N=80` archives).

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
  title  = {After Attention Dilutes: Late-MLP Residual-Stream Takeover Explains and Controls Long-Context QA Cliffs},
  author = {Xicheng Wu and Lei Ma},
  year   = {2026},
  note   = {Preprint, Nantong University},
  url    = {https://github.com/Yifeng123589/context-cliff-verbosity-drift}
}
```
