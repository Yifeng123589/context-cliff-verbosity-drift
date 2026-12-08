# Disentangling Long-Context Degradation: Controlled Reading Cliffs, Causal Output Verbosity Drift, and Cross-Family Evaluation Bias

**Authors:** Xicheng Wu (`2630110125@stmail.ntu.edu.cn`), Lei Ma* (*Corresponding author: `malei@ntu.edu.cn`; Nantong University)

This repository contains the complete experimental code, Google Colab notebooks, prompt templates, anti-prior narrative benchmark (`D1_novel`), raw per-item JSONL checkpoints (`10,568` controlled BF16 greedy inferences + `N=269` preliminary granularity audit), and LaTeX preprint source for our empirical and causal study of long-context QA degradation across **five scales of Qwen2.5-Instruct (`0.5B`, `1.5B`, `3B`, `7B`, `14B`)** and a **cross-family control (`Meta-Llama-3.1-8B-Instruct`)**.

---

## Key Empirical & Causal Findings (30,000-Token Native Context)

1. **Truncation Decoupling (`cap256`):** Lifting `max_new_tokens` from `36` to `256` shows that `77.0%` of `Qwen2.5-7B-Instruct` `D2@30k` outputs and `63.8%` of `D3@30k` outputs reach `>= 36` tokens. Uncapped full-text Recall reaches **`90.1%`** (exact substring hit **`52.0%`**) on `D2@30k` and **`52.4%`** on `D3@30k` (`80/80` gold-aligned), while official Token-F1 drops even lower (`24.7% -> 23.9%` on `D2`; `16.1% -> 14.2%` on `D3`).
2. **2x2 Factorial Causal Ablation (`Schema x Tail Placement`):** On `Qwen2.5-7B-Instruct`, both an explicit single-line output schema in the system prompt (`sys_schema`: `+28.4pt` on `D2@30k`, `p < 0.001`) and repeating the original prose conciseness rule at the user prompt tail (`tail_repeat`: `+31.7pt` on `D2@30k`, `+10.8pt` on `D3@30k`, `p < 0.001`) independently recover F1; combining both (`tail_schema`) eliminates the verbosity cliff on both **`D2@30k` (`64.4%`, `+39.7pt`, `p < 0.001`)** and **`D3@30k` (`36.1%`, `+20.0pt`, `p < 0.001`)**.
3. **Five-Scale (`14B`) & Cross-Family (`Llama-3.1-8B`) 30k Ranking Inversion:**

| Model (`D2_multifieldqa_zh`, `N=100`, `B=30k`) | Naive Baseline F1 | Uncapped Full Recall (`cap256`) | `tail_schema` F1 | Gain (`p`) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-3B-Instruct` | 52.3% | 55.5%* | — | — |
| `Qwen2.5-7B-Instruct` | **24.7%** | **90.1%** | **64.4%** | **+39.7pt** (`<0.001`) |
| `Qwen2.5-14B-Instruct` | **39.0%** | **81.3%** | **62.8%** | **+23.9pt** (`<0.001`) |
| `Meta-Llama-3.1-8B-Instruct` | **60.5%** | 75.7% | **62.5%** | +2.0pt (`0.578`) |

*\*`3B` exhibits no verbosity drift under `cap=36` (mean length `12.2` chars). On `Qwen2.5-14B@16k`, `tail_schema` also reduces wall-clock inference latency by 24% (`433.6s -> 329.9s`).*

---

## Repository Layout

- `paper/` — Complete LaTeX preprint (`main.tex`, `references.bib`, vector `figures/fig1..fig5.tex`), rendered preview PDF (`Wu_2026_Qwen25_Context_Cliff_Preprint.pdf`), `verified_numbers.json`, and `CHANGELOG_V2_TO_V3.md`.
- `scripts/` — All Python scripts for preliminary granularity auditing (`p3_run_*.py`), controlled-evidence benchmark construction & sweeps (`e1_*.py`, `e2_*.py`), and causal / cross-family ablations (`e4_*.py`).
- `notebooks/` — Self-contained Google Colab notebooks (`Colab_E1_E3_Context_Cliff.ipynb`, `Colab_E3_7B_14B_A100.ipynb`, `Colab_E4_Causal_L4.ipynb`) for L4 (24 GB) and A100 (40/80 GB).
- `data/` — Original anti-prior 24-chapter Chinese fictional novel (`novel_full.md`, 59,280 chars), `chapter_spans.json`, and 16 fill-in-the-blank QA items (`gold_fill_v4.json`).
- `results/` — Raw per-item JSONL checkpoints and summaries for all three phases (`prelim_granularity/`, `controlled_cliff/`, `causal_e4/`).

---

## Reproducibility & Nondeterminism Note

All evaluations use deterministic greedy decoding (`do_sample=False`), fixed seeds (`seed=42`), and native `bfloat16` precision without quantization. However, exact bit-for-bit reproduction of individual model outputs and trailing decimal digits cannot be guaranteed across different GPU architectures (e.g., NVIDIA L4 vs. A100), CUDA/SDPA kernel implementations, PyTorch/`transformers` releases, and floating-point non-associativity in large-model BF16 inference. Independent replications should expect minor decimal-level variation while preserving the macroscopic directional effects (`+20` to `+40` F1 points) and cross-family ranking patterns.

---

## Acknowledgments

We are deeply grateful to Ashish Vaswani et al. (2017) for *Attention Is All You Need*, which provided foundational inspiration for this work; to the Qwen Team, Meta AI, and LongBench / MultiFieldQA / NarrativeQA authors for open-source models and benchmarks; and to Google Colab and Nantong University for GPU compute resources. Coding scripts and English manuscript polishing were assisted by AI tools: Google (Gemini 4 Neon), StepFun (Step 5), and MiniMax (MiniMax M4).

---

## Citation

```bibtex
@misc{wu2026disentangling,
  title  = {Disentangling Long-Context Degradation: Controlled Reading Cliffs, Causal Output Verbosity Drift, and Cross-Family Evaluation Bias},
  author = {Xicheng Wu and Lei Ma},
  year   = {2026},
  note   = {Preprint, Nantong University},
  url    = {https://github.com/Yifeng123589/context-cliff-verbosity-drift}
}
```
