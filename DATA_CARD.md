# Data & Model Card

## 1. Datasets

### `D1_novel` (Exploratory Drift-Free Anti-Prior Control)
- **Files:** `data/novel_full.md` (24 chapters, ~30k tokens Chinese), `data/chapter_spans.json`, `data/gold_fill_v4.json` (16 short-answer QA items with gold answers and alias lists; historical field `"format": "fill_blank"` in JSON denotes short-answer extraction).
- **Provenance & Disclosure:** The fictional narrative and initial drafts were authored with AI assistance via the **DeepSeek API** and manually edited/verified against exact chapter spans. DeepSeek is strictly **out-of-family** relative to all 10 evaluated checkpoints (`Qwen2.5`, `Qwen3`, `Meta-Llama-3.1`, `Gemma-2`, `Gemma-3`, `GLM-4`).
- **Intended Scope:** Because `D1_novel` contains only `N=16` items, it is used strictly as an **exploratory drift-free sanity check / control** (not a standalone general benchmark). Both original alias matching and strict-matching sensitivity results (disabling loose short-substring aliases) are reproducible via `python scripts/tet/run_sensitivity_audit.py`.
- **License:** MIT License (see `LICENSE`). Contains purely fictional characters and events with no personal or sensitive data.

### `D2` (MultiFieldQA-zh) & `D3` (NarrativeQA)
- **Source:** LongBench (`THUDM/LongBench`, MIT License; NarrativeQA originally from DeepMind, Apache-2.0).
- **Splits Used:** `D2[0:20]` strictly for white-box tracing and steering vector estimation; `D2[20:50]` exploratory steering (`N=30`); `D2[20:100]` primary held-out evaluation (`N=80`); `D2[50:100]` strictly non-overlapping clean split (`N=50`, `N=49` after dropping duplicate-question item `idx=95`); `D2[50:130]` confirmatory `14B` split (`N=80`). `D3[0:40]` (`N=40`, `N=39` after dropping duplicate-question item `idx=38`).
- **Gold Reference Archive:** `results/causal_e4/golds_d2_d3.json` stores question/gold strings for deterministic offline re-scoring.

### `D4_conflict` (Exploratory Counterfactual Prior-vs-Context Probe)
- **Source:** 40 bilingual factual-conflict items (20 Chinese, 20 English) constructed from well-known encyclopedic facts paired with counterfactual document statements, evaluated at `B in {512, 16000}` (plus `7500` for `Gemma-2-9B`). Archived in `results/tet_and_steering/d4_conflict_run/`.

## 2. Evaluated Open-Weight Models (10 Checkpoints, Pure BF16)

| Model | Family | License / Terms |
|---|---|---|
| `Qwen2.5-{0.5B,1.5B,3B,7B,14B}-Instruct` | Qwen2.5 | Apache-2.0 (`3B`: Qwen Research License) |
| `Qwen3-8B` | Qwen3 | Apache-2.0 |
| `Meta-Llama-3.1-8B-Instruct` | Llama-3.1 | Meta Llama 3.1 Community License |
| `GLM-4-9B-0414` | GLM-4 | MIT License |
| `gemma-2-9b-it`, `gemma-3-12b-it` | Gemma-2/3 | Gemma Terms of Use |

All models were evaluated in pure `bfloat16` without quantization. One attempted MoE checkpoint (`Moonlight-16B-A3B-Instruct`) was skipped prior to evaluation due to remote-code incompatibility with `transformers 5.x` (`is_torch_fx_available` removed) and is logged transparently in `nextgen_master_summary.json`.

## 3. Compute & Software Environment

- **Hardware:** Single-GPU pure-BF16 runs on a 64 GB VRAM GPU workstation (NVIDIA CMP 170HX 64 GB); offline statistical audits require CPU only.
- **Software:** Python 3.11+, PyTorch >= 2.4, Transformers >= 4.46 (next-gen suite run under Transformers 5.x), `jieba`, `numpy`, `scipy`, `matplotlib`. Some tokenizers (e.g., `GLM-4-9B-0414`) optionally require `tiktoken>=0.7.0`. All offline audit scripts (`run_sensitivity_audit.py`, `rebuild_nextgen_summary.py`, `run_local_e4_audit.py`) use only the Python standard library.
