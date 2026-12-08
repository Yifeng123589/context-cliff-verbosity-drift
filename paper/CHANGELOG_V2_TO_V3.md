# Preprint Changelog: v2 → v3 (Causal Disentanglement, Five-Scale 14B, Cross-Family Control & Public Release)

**Manuscript:** *Disentangling Long-Context Degradation: Controlled Reading Cliffs, Causal Output Verbosity Drift, and Cross-Family Evaluation Bias*  
**Authors:** Xicheng Wu (`2630110125@stmail.ntu.edu.cn`), Lei Ma* (*Corresponding author: `malei@ntu.edu.cn`; Nantong University)  
**Repository:** https://github.com/Yifeng123589/context-cliff-verbosity-drift

---

## 1. New Experiments Added (E4 Suite: +3,120 BF16 Greedy Inferences on NVIDIA A100; Grand Total = 10,568 Controlled Inferences)

1. **Truncation Decoupling (`cap256`, resolves Review Item B4 / Limitation 1)**
   - Re-ran `Qwen2.5-7B-Instruct` on `D2_multifieldqa_zh` (`N=100`, `1.7k / 16k / 30k`) and `D3_narrativeqa` (`N=80`, `30k`) with `max_new_tokens=256` (identical prompts, exact token-count & cap-hit logging).
   - **Key result:** At `30k`, **`77.0%`** of `7B D2` outputs and **`63.8%`** of `7B D3` outputs reach `>= 36` tokens (mean `80.1` tokens / `119.2` raw chars on `D2`, `37.0%` multi-line; `62.5` tokens / `291.0` raw chars on `D3`). Lifting the ceiling increases `7B D2@30k` uncapped full-text Recall to **`90.1%`** and full-text exact substring hit to **`52.0%`** (exceeding its `51.0%` short-window peak), while official first-line Token-F1 drops **even lower** (`24.7% → 23.9%` on `D2`; `16.1% → 14.2%` on `D3`, `p < 0.001`). This conclusively proves 36-token truncation did **not** cause the F1 collapse—verbosity drift did.

2. **2×2 Factorial Causal Ablation (`Schema × Tail Placement`, resolves Review Item B5 / Limitation 2)**
   - Tested four strictly single-variable arms (`cap=36`, identical LongBench scorer) on the bit-exact same `D2` (`16k, 30k`) and `D3` (`30k`) controlled benchmarks (verified by SHA `_id` parity assertions):
     - **`sys_schema`** (explicit single-line `Answer: <short answer>` in system prompt only): `+31.8pt` at `16k` (`66.1%`), eroding to `+28.4pt` at `30k` (`53.1%`, `p < 0.001`); `+5.8pt` on `D3@30k` (`21.9%`, `p = 0.001`).
     - **`tail_repeat`** (exact same prose conciseness rule repeated at user prompt tail): **`+31.7pt`** on `D2@30k` (`56.4%`, `p < 0.001`) and **`+10.8pt`** on `D3@30k` (`26.9%`, `p < 0.001`), providing single-variable causal evidence of long-context instruction-position decay.
     - **`tail_schema`** (explicit schema at user prompt tail): eliminates the cliff on both **`D2@30k` (`64.4%`, `+39.7pt`, `93.8%` retention, `p < 0.001`)** and **`D3@30k` (`36.1%`, `+20.0pt`, surpassing `7B`'s 512-token baseline `31.7%` and `3B@30k` `29.6%`, `p < 0.001`)**, with `0.0%` multi-line leakage.

3. **Five-Scale Replication (`Qwen2.5-14B-Instruct`, resolves Limitation 4 — Scale)**
   - Swept `Qwen2.5-14B-Instruct` (pure BF16, peak VRAM `38.76 GB`, zero OOM through `30k`) across `D2 @ {1.7k, 7.5k, 16k, 24k, 30k}` (`baseline`) plus `cap256` & `tail_schema` (`16k, 30k`).
   - **Key result:** `14B` exhibits the exact same monotonic verbosity-driven F1 collapse (`65.9% → 61.0% → 49.8% → 44.0% → 39.0%` at `30k`, while uncapped `cap256` full-text Recall is **`81.3%`** and `33.0%` reach `>= 36` tokens). `tail_schema` restores `14B` to **`66.1%` at `16k` (`+16.2pt`, `p = 0.001`)** and **`62.8%` at `30k` (`+23.9pt`, `p < 0.001`)**, while reducing `16k` wall-clock inference latency by **24%** (`433.6s → 329.9s`) via earlier EOS termination.

4. **Cross-Family Control (`Meta-Llama-3.1-8B-Instruct`, resolves Limitation 4 — Architecture)**
   - Evaluated `Meta-Llama-3.1-8B-Instruct` (pure BF16, peak VRAM `24.98 GB`) on `D2 @ {1.7k, 16k, 30k}` (`baseline`, `cap256`, `tail_schema`).
   - **Key result:** Unlike `Qwen2.5-7B/14B`, `Llama-3.1-8B` stays concise (`14.8 → 18.7` tokens; `30k` baseline F1 `60.5%`, `90.1%` retention; `tail_schema` `+2.0pt`, `p = 0.578` n.s.). Thus naive 30k Token-F1 leaderboards **severely invert cross-family rankings** (`Llama-3.1-8B 60.5% >> Qwen2.5-3B 52.3% >> 14B 39.0% >> 7B 24.7%`), whereas `tail_schema` restores `7B (64.4%) >= 14B (62.8%) >= Llama-3.1-8B (62.5%) > 3B (52.3%)`.

5. **Full `80/80` Gold Alignment on `D3_narrativeqa` (resolves Limitation 5 — Partial Gold Alignment)**
   - Exported all 80 `D3` reference answers (`golds_d2_d3.json`) and retroactively upgraded E3 `3B` & `7B` fine-grained decomposition from `39/80` to **`80/80` (100% gold-aligned)**: at `30k`, `7B` achieves `49.4%` Recall (vs. `42.5%` at `512`) and `27.5%` `SubHit` (vs. `3B`'s `39.8%` Recall and `21.3%` `SubHit`).

---

## 2. Manuscript Structure, New Visuals, Citations & Statements Added

- **Title & Abstract:** Updated to reflect five-scale + cross-family scope (`10,568` controlled inferences), causal 2×2 results, and live GitHub repository URL.
- **New Section §5.3 (`sec:causal`):** Added **Table 5** (2×2 causal + `cap256`), **Table 6** (five-scale `14B` + cross-family `Llama-3.1-8B` ranking inversion), and **Figure 3** (`fig5_causal_and_crossfamily.tex`, grouped bar comparison of 2×2 causal recovery & 30k ranking inversion).
- **Reproducibility & Hardware Nondeterminism Statement (§4 & §7):** Explicitly states that exact token-by-token / trailing-decimal reproduction cannot be guaranteed across GPU architectures (L4 vs. A100), CUDA/SDPA kernels, software stacks, and BF16 floating-point non-associativity, while the macroscopic directional effects (`+20` to `+40` points) remain robust.
- **Precision–Recall Trade-off Disclosure (§5.3 & §7):** Transparently notes that strict `tail_schema` prompts slightly reduce uncapped Token-Recall compared to `cap256` across `7B`, `14B`, and `Llama-3.1-8B`.
- **Acknowledgments & References:**
  - Added heartfelt acknowledgment and citation to **Vaswani et al. (2017), *Attention Is All You Need*** (`vaswani2017attention`) for providing foundational inspiration.
  - Added Meta AI / **Dubey et al. (2024), *The Llama 3 Herd of Models*** (`dubey2024llama3`, arXiv:2407.21783) (total: **31** verified BibTeX references, 31/31 cited).
  - Added live GitHub link (`https://github.com/Yifeng123589/context-cliff-verbosity-drift`).
- **Appendix A:** Documented exact prompt templates for all four E4 intervention arms (`cap256`, `sys_schema`, `tail_repeat`, `tail_schema`).
- **Authorship Update:** Added **Lei Ma** (Nantong University) as **Corresponding Author** (`Xicheng Wu, Lei Ma*`) and updated Acknowledgments & BibTeX accordingly (removing redundant self-acknowledgment of a co-author and updating singular `"the author"` to plural `"the authors"`).
- **PDF & Layout Fixes (from v2 review):** Fixed full-width CSS fraction bars (`align-items: stretch`), synced `fig3_dual_cliff.tex` `30k` Precision retention coordinate (`28.40`), and regenerated the full A4 PDF and `arxiv_upload_bundle.zip`.
