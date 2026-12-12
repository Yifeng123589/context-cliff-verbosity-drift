# After Attention Dilutes: Disentangling Long-Context Cliffs, Late-MLP Residual-Stream Takeover, and First-Principles Log-Logistic Scaling in Large Language Models

**Xicheng Wu**, **Lei Ma**\*  
Nantong University  
`2630110125@stmail.ntu.edu.cn`, `malei@ntu.edu.cn`  
\*Corresponding author. Code, white-box traces, and evaluation artifacts: https://github.com/Yifeng123589/context-cliff-verbosity-drift

---

## Abstract

Nominal context windows of open-weight large language models (LLMs) now routinely reach 32k–128k tokens, yet long-context question answering (QA) often exhibits abrupt performance cliffs well inside native training lengths. Existing explanations remain fragmented across two levels: behavioral benchmarks conflate retrieval failure with output verbosity drift, while mechanistic studies focus almost exclusively on *attention dilution*—leaving unexplained why models that suffer *more* severe attention dilution can remain completely cliff-free, and why empirical retention curves follow flat-top Log-Logistic trajectories.

We resolve both puzzles in a unified empirical, mechanistic, theoretical, and causal investigation spanning **20,822 controlled greedy BF16 inferences**—including 10,568 behavioral sweep and prompt-intervention inferences, 2,244 active white-box traces and sparse-attention partition probes (excluding 240 superseded v1 diagnostic runs), and 8,010 zero-prompt activation-steering inferences—across **seven models from three independent families** (`Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `Gemma-2-9B-it`) over three benchmarks: an anti-prior Chinese novel (`D1_novel`, $N=16$), Chinese multi-domain QA (`D2_multifieldqa_zh`, $N=100$ plus $30$ expanded confirmatory items), and English long-form QA (`D3_narrativeqa`, $N=80$). Our study establishes a four-act scientific closure:

1. **Act I — Empirical Disentanglement & Cross-Family Ranking Inversion:** Under a *Controlled-Evidence Distractor Injection* protocol ($512\text{--}30{,}000$ tokens) that eliminates retrieval-coverage bias, `Qwen2.5-7B` and `14B` suffer steep Token-F1 cliffs on `D2` ($68.6\% \to 24.7\%$ and $65.9\% \to 39.0\%$) and `D3` ($31.7\% \to 16.1\%$), inverting rankings against `Qwen2.5-3B` ($52.3\%$) and `Meta-Llama-3.1-8B` ($60.5\%$). Metric decomposition and uncapped decoding (`max_new_tokens=256`) prove intact retrieval (`7B D2@30k`: $90.1\%$ uncapped full-text Recall, $52.0\%$ exact substring hit; `14B`: $81.3\%$ Recall) while ruling out 36-token truncation. A 2×2-style prompt ablation (*Content* $\times$ *Placement*) demonstrates independent causal gains from explicit schemas and tail placement, with `tail_schema` eliminating the cliff (`7B D2`: $+39.7$pt to $64.4\%$; `7B D3`: $+20.0$pt to $36.1\%$; `14B D2`: $+23.9$pt to $62.8\%$; all $p < 0.001$), whereas `Llama-3.1-8B` shows no significant change ($+2.0$pt, $p = 0.578$). By contrast, on fill-in-the-blank `D1_novel`, `7B` exhibits a pure reading advantage over `3B` across $5\text{k}\text{--}30\text{k}$ ($+16.7$pt paired, $p = 0.025$).
2. **Act II — Mechanistic Refutation & Three-Regime Taxonomy:** Using *Track-Every-Token (TET)*—a hybrid SDPA-prefill/eager-decode white-box tracer with exact frozen-RMSNorm additive Contrastive Direct Logit Attribution (closure error $\le 0.14$ logits)—we show that **universal attention dilution does not imply degradation**. Across multi-budget sweeps, all five tested models across three families obey Softmax log-dilution of system-prompt attention ($R^2 = 0.867\text{--}0.956$), with `Llama-3.1-8B` diluting *faster* than `Qwen2.5-7B/14B` (slope $-0.393$, dropping to $0.61\%$ at 30k) yet maintaining $0\%$ boilerplate drift. Instead, models separate into **three residual-stream regimes**: *Regime I* (`Qwen2.5-3B`: mid-layer zero-dilution system anchor, attention-dominant), *Regime II* (`Llama-3.1-8B`: heavy early perturbation at 20%–30% depth followed by U-shaped late-layer self-healing to $\cos = 0.924\text{--}0.936$), and *Regime III* (`Qwen2.5-7B`, `14B`, `0.5B`, and third-family `Gemma-2-9B-it`: **Late-MLP Takeover**, where late MLPs surge toward boilerplate/parametric priors by $+7.83$ logits on `7B` and $+12.18$ on `Gemma-2-9B`).
3. **Act III — First-Principles Log-Logistic Derivation & Partition-Function Stress Tests (Sparse Attention & Soft-Capping):** Retaining the exact Softmax partition constant $Z_0$ alongside a state-dependent MLP takeover gain $\kappa_{\text{mlp}} \equiv -\partial M/\partial A$ yields $z(L) = c_0 - \beta_{\text{eff}} \ln\!\bigl(1 + (L/L_c)^\gamma\bigr)$ with $\beta_{\text{eff}} = (1+\kappa_{\text{mlp}})a_{\text{attn}}$, reducing to the empirical Log-Logistic curve beyond $L_c$ while explaining short-window plateaus. With fixed $\gamma = 2$ (statistically rejecting $\gamma=1$ across all global-attention models via $F_{1,4}$ profile likelihood), this law fits multi-budget white-box log-odds with $R^2 = 0.978$ (`7B`; `M_net` $0.984$), $0.966$ (`14B`), $0.957$ (`Gemma-2-9B`; `M_net` $0.974$), and $0.924$ (`Llama-3.1-8B`), explaining `7B` vs. `14B` via their LSE zero-crossings ($11{,}556$ vs. $30{,}959$ tokens) and predicting black-box concise rates with **zero fitted black-box parameters** ($r = 0.980, R^2 = 0.912$ on `7B`; $r = 0.975, R^2 = 0.912$ on `Gemma-2-9B`). Stress-testing the partition function under **960 inference-time sparse-attention probes** (`Qwen2.5-7B`, Top-$K$ & 4-token micro-block QSA, $K \in \{512, 2048\}$) reveals **Gumbel extreme-value invariance**: pruning $93\%\text{--}98.2\%$ of keys reduces $\ln Z$ by only $0.04\text{--}0.22$ and leaves the dense cliff intact (`block_qsa_pin_sys` LSE $R^2=0.9992$, held-out `30k` F1 $18.17\%$ vs. dense $18.44\%$, $p=0.825$), whereas masking *only* `system` (`topk_evict_sys`) triggers a `+8.27`-logit `M_net` surge and `40%` boilerplate even at cliff-free `1,700` tokens ($p<0.001$)—directly mirrored in production by `Gemma-2-9B-it`, where `attn_logit_softcapping=50` accelerates pre-window dilution (`slope=-0.811`) and `W=4,096` sliding-window hard eviction halves `w_sys` in one step (`1.95%→0.80%`), precipitating a `5k` cliff (`F1 70.3%→32.3%`, `Boil 75%`, while `Full Rec` peaks at `81.6%` at `5k`).
4. **Act IV — Bidirectional Causal Steering, Regime-II Negative Control, & Pre-Registered Scale Boundary:** Without editing a single prompt token or KV cache, subtracting a held-out length-drift direction from `Qwen2.5-7B`'s `L19–L25` MLPs at 16k (`D2[20:100]`, $N=80$) slashes boilerplate ($43.8\% \to 1.2\%$) and **Pareto-dominates `tail_schema`** under both `cap=36` ($+12.54$pt F1, $p < 0.001$) and **uncapped `cap=256`** ($+13.43$pt F1, $p < 0.001$; $-20.43$t; Full Recall $85.2\% \to 86.1\%$) while repairing pretraining-prior hallucinations; it replicates on English `D3@30k` ($N=40$, $+4.41$pt, $p=0.042$), resolves into a 4-layer cascade (`L19–L22`), and reverse-injects an 81%–83% cliff at **512 tokens** across Chinese and English (boilerplate log-odds $R^2 = 0.928 / 0.900$). Cross-lingual transfer dissociates late Attention (language-agnostic length valve, $-4.50$t zero-shot, $p<0.001$) from late MLP (language-specific boilerplate/prior engine). Crucially, two falsifiability checks establish exact scope boundaries: (i) on Regime-II **`Meta-Llama-3.1-8B-Instruct` (`D2[20:100]`, $N=80$, 1,520 inferences)**, every late-MLP forward (`16k`) and reverse (`512`, up to `2×` dose $\alpha=-2.0$) condition is a strict null ($|\Delta\text{F1}| \le 1.14$pt, all $p>0.38$; reverse `Boil = 0.0%`), proving Regime specificity; and (ii) on 48-layer **`Qwen2.5-14B@30k`**, our **pre-registered confirmatory replication on strictly untouched `D2[50:130]` ($N=80$)** confirms significant mid-layer `L18–L28` length compression (`-2.69t`, $p=0.003$, `Boil 7.5%→1.2%`) while falsifying the exploratory `N=30` F1 gain (`+1.17pt`, $p=0.695$; `α=1.25`: `-1.81pt`, $p=0.539$)—separating rank-1 steerable boilerplate (`7B`) from high-rank, question-specific prose wrappers (`14B`) where upstream `tail_schema` re-anchoring excels.

---

## 1. Introduction

Modern large language models routinely advertise context windows of 32k to 128k tokens (Su et al., 2024; Peng et al., 2024; Qwen Team, 2024; Dubey et al., 2024), yet empirical benchmarks consistently show that effective context utilization decays sharply well before positional limits are reached (Liu et al., 2024; Bai et al., 2024; Hsieh et al., 2024; Kuratov et al., 2024; Modarressi et al., 2025). Despite extensive benchmarking, our scientific understanding of long-context degradation suffers from a deep disconnect across four levels: *measurement*, *phenomenology*, *internal mechanism*, and *mathematical theory*.

At the **measurement level**, standard retrieval-augmented generation (RAG) budget sweeps entangle rising retrieval coverage $R(B)$ with post-retrieval reading degradation, while standard extractive QA metrics such as LongBench Token-F1 conflate true fact-retrieval failure with *output verbosity drift*—a systematic shift from terse phrase answers to multi-sentence explanatory preambles as context grows. When we remove retrieval bias via locked gold evidence on `MultiFieldQA-zh` (`D2`), an astonishing anomaly immediately emerges: at 30k tokens, `Qwen2.5-7B-Instruct` (`24.7%` F1) and `Qwen2.5-14B-Instruct` (`39.0%`) collapse far below both their smaller sibling `Qwen2.5-3B-Instruct` (`52.3%`) and cross-family `Meta-Llama-3.1-8B-Instruct` (`60.5%`), even though `7B` and `14B` actually retrieve *more* gold facts than either `3B` or `Llama-3.1-8B`.

At the **mechanistic and theoretical levels**, the prevailing explanation for long-context decay is *attention dilution*: as distractor tokens accumulate, softmax normalization spreads attention mass thin over instructions and evidence. Yet attention dilution alone cannot explain our cross-family paradox. As we demonstrate directly via white-box tracing, **`Meta-Llama-3.1-8B-Instruct` suffers steeper system-prompt attention dilution than `Qwen2.5-7B-Instruct`**—retaining barely half as much system attention at 16k and 30k—yet exhibits **zero** verbosity drift and flat F1 retention. Conversely, `Qwen2.5-7B` and `14B` exhibit sharp, flat-top Log-Logistic cliffs whose onset occurs abruptly around $11\text{k}$ and $30\text{k}$ tokens respectively. Two fundamental questions therefore remain open:

1. **After attention dilutes, what takes over the residual stream—and why do some models resist while others collapse?**
2. **Can the empirical flat-top Log-Logistic cliff curve be derived from first principles out of internal Transformer dynamics, and causally toggled in both directions without touching the prompt?**

This paper answers both questions in a single end-to-end investigation spanning **20,822 controlled greedy BF16 inferences** across **seven models from three independent families** (`Qwen2.5-{0.5B..14B}-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `Gemma-2-9B-it`) and three bilingual benchmarks (`D1_novel`, `D2_multifieldqa_zh`, `D3_narrativeqa`). Rather than treating evaluation bias, white-box interpretability, mathematical scaling laws, sparse-attention partition physics, and activation steering as separate topics, we show they are five faces of one physical mechanism: **Residual-Stream MLP Takeover**.

### Summary of Contributions

1. **Bias-Controlled Evaluation & Causal Disentanglement of Verbosity Cliffs (§2–§3):** Motivated by a preliminary $N=269$ chunking audit falsifying fine-grained chunking gains while exposing degradation under coarse 1,200-character chunks (Appendix A), we lock gold evidence per question across $512\text{--}30{,}000$ tokens ($10{,}568$ behavioral inferences). Metric decomposition, uncapped decoding (`cap256`), and a 2×2-style prompt ablation (*Content* $\times$ *Placement*) disentangle true reading cliffs (`D1_novel`) from output verbosity drift (`D2`/`D3`) and expose severe cross-family ranking inversion on naive Token-F1 leaderboards.
2. **Track-Every-Token (TET) & Three-Regime Residual Taxonomy (§2.3, §4):** We build an exact, low-footprint hybrid tracer (`~300 KB`/run at 30k; frozen-RMSNorm Contrastive DLA closure error $\le 0.14$ logits) and trace 2,244 active white-box and sparse-attention probe runs across six models, three families, and two languages. We refute "attention dilution $\Rightarrow$ drift" via `Llama-3.1-8B`'s U-shaped late-layer self-healing and classify models into three regimes governed by residual MLP takeover.
3. **First-Principles Log-Logistic Theory & Partition-Function Stress Tests (§5):** Retaining the unapproximated Softmax partition constant $Z_0$ alongside state-dependent MLP amplification $\kappa_{\text{mlp}}$ derives a closed-form log-odds law $z(L) = c_0 - \beta_{\text{eff}}\ln(1+(L/L_c)^2)$ that fits five-model, three-family white-box curves ($R^2 = 0.924\text{--}0.984$), explains `7B` vs. `14B`'s $11.6\text{k}$ vs. $31.0\text{k}$ cliff crossover, and predicts black-box concise rates with **zero free black-box parameters** ($R^2 = 0.912$ on both `Qwen2.5-7B` and `Gemma-2-9B`). Under **960 inference-time sparse-attention probes** (Top-$K$ and micro-block QSA) and **`Gemma-2-9B-it`** (soft-capping + `W=4,096` sliding window), we prove **Gumbel extreme-value invariance** (pruning 98.2% of keys preserves the cliff, LSE $R^2=0.9992$), establish **direct upstream causality** ($w_{\text{sys}}\!\downarrow \Rightarrow M_{\text{net}}\!\uparrow$ at `1.7k` and at `W=4,096`), and identify a critical system-token pinning requirement for micro-block sparse attention.
4. **Bidirectional Zero-Prompt Steering, Regime-II Negative Control, & Pre-Registered Scale Boundary (§6):** Across 8,010 held-out steering inferences in Chinese and English, subtracting a 1D `L19–L25` MLP direction on `7B` ($N=80$, both `cap=36` and uncapped `cap=256`) cures long-context verbosity and parametric hallucinations *while Pareto-dominating prompt engineering*, resolves into a specialized 4-layer cascade (`L19–L22`), and reverse-injects an 81%–83% cliff at 512 tokens. Cross-lingual transfer dissociates late Attention (language-agnostic length valve) from late MLP (language-specific boilerplate/prior engine); a 1,520-inference negative control on Regime-II `Meta-Llama-3.1-8B` ($N=80$) confirms strict bidirectional nullity ($|\Delta\text{F1}|\le 1.14$pt, reverse `Boil=0.0%`); and a pre-registered `N=80` confirmatory test on 48-layer `14B` cleanly delineates the boundary between rank-1 steerable boilerplate (`7B`) and high-rank prose-wrapper drift (`14B`: `-2.69t, p=0.003` length compression without significant F1 recovery).

---

## 2. Controlled Protocol and White-Box Instrumentation

### 2.1 Controlled-Evidence Distractor Injection

Standard RAG budget sweeps satisfy $\mathbb{E}[\text{Score}(B)] \approx R(B) \cdot \text{RCR}(B)$, where retrieval coverage $R(B)$ and item difficulty co-vary with context budget $B$. Indeed, our preliminary multi-dataset granularity and ordering audit ($N=269$ items across `D1_novel`, `D2`, and `D3`, totaling $2{,}277$ public-QA plus `D1` diagnostic inferences reported separately from the $20{,}822$ controlled-protocol total; full results in Appendix A) confirmed that expanding budget from $\sim 1.7\text{k}$ to $\sim 3.4\text{k}$ tokens slightly *lowers* F1 on near-saturated `D2` (`G4_Para` $56.1 \to 55.5$; `G3_480` $58.4 \to 55.5$) while *raising* F1 on under-covered `D3` ($16.0 \to 20.0$), and that coarse 1,200-character chunks yield the lowest Token-F1 across all three datasets (significantly lowering reading conversion on `D3`, $p=0.0376$ uncorrected; non-significant on `D2` RCR, $59.6\%$ vs. $60.4\%$, $p=0.416$), whereas fine-to-medium units (`G1`–`G4`) show no significant pairwise differences ($p = 0.13\text{--}0.96$).

To isolate **post-retrieval budget dilution** cleanly, we lock a minimal gold evidence set $E_q$ (paragraphs containing the answer within $B = 512$ tokens; up to $750$ tokens for two-paragraph `D1` items) for every question $q$. All remaining paragraphs from the same document are ranked once by Okapi BM25 ($k_1=1.5, b=0.75$; exact tokenization in Appendix C) to form an ordered distractor pool $D_q$; if a document is shorter than $B$, same-dataset cross-document paragraphs ($120\text{--}450$ tokens) are appended deterministically with trailing synthetic offsets. Across up to eleven budgets,
$$B \in \{512,\, 1024,\, 1700,\, 2500,\, 3500,\, 5000,\, 7500,\, 11000,\, 16000,\, 24000,\, 30000\},$$
we pack $E_q$ plus top-ranked distractors from $D_q$ until reaching $\ge 0.96B$ without exceeding $B$, then sort all selected paragraphs in ascending document offset order (`offset_asc`). Both the question set and locked evidence remain strictly invariant across budgets.

### 2.2 Datasets, Models, Decoding, and Statistical Hygiene

* **Benchmarks (fixed seed 42):**
  1. **`D1_novel` ($N=16$, Chinese, anti-prior):** An original 24-chapter fictional novel (59,280 characters; 47,831 Qwen tokens) with synthetic entities and cross-chapter state reversals (zero-context accuracy $1/16$ for `1.5B`/`3B`). Uses a rigid single-line fill-in-the-blank schema (`Answer: <short phrase>` in Chinese), serving as our *drift-free pure reading-cliff control*.
  2. **`D2_multifieldqa_zh` ($N=100$, Chinese):** Filtered LongBench `multifieldqa_zh` documents ($\ge 3{,}500$ chars, $\ge 4$ natural paragraphs, verified gold paragraph $\le 460$ Qwen tokens), 100% gold-aligned.
  3. **`D3_narrativeqa` ($N=80$, English):** Filtered LongBench `narrativeqa` books ($\ge 25{,}000$ chars, $\ge 20$ natural paragraphs, $\ge 11{,}000$ same-book tokens, verified gold paragraph $\le 480$ tokens), 100% gold-aligned (plus a 13-phrase lexical refusal audit detailed in Appendix C).
* **Models and Decoding:** Native `bfloat16` without quantization or YaRN extrapolation across **seven models from three independent families**: `Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct` (32k native window), `Meta-Llama-3.1-8B-Instruct` (128k native window), and `Gemma-2-9B-it` (8k native window; `attn_logit_softcapping=50`, `final_logit_softcapping=30`, interleaved `4,096`-token sliding-window attention on all 21 even layers), all under deterministic greedy decoding (`do_sample=False`). All behavioral sweeps, multi-budget theory sweeps (`theory_sweep_d2`), sparse-attention causal probes, and standard causal steering runs use `max_new_tokens=36` (with `256` uncapped controls); the cross-family mechanistic trace runs in Table 5 (`takeover_d2_v2`), §4.3 (`takeover_d3_30k`), and the 20 `14B@30k` `tail_schema` probes used `max_new_tokens=48` to inspect slightly longer decode trajectories (note that all Step-0 internal states—`A_net`, `M_net`, `resid_cos`, `mlp_cos`, and `Late MLP→Boiler`—are 100% invariant to `max_new_tokens`, while decode-dependent `Gen Tok` and `Full Rec` in Table 5 are mildly higher than `cap=36` in Table E.1, e.g., `7B@16k` Full Rec `84.6%` vs. `77.8%`). Main sweeps ran on NVIDIA L4 (24 GB); causal prompt follow-ups on NVIDIA A100 (40 GB); TET white-box tracing, sparse-attention probes, and activation steering on local Linux GPU hardware (BF16).
* **Core Metrics:** Controlled Reading Conversion Rate $\text{RCR}_{\text{fixed}}(B; N)$, short-window platform $\text{RCR}_0(N) = \max_{B \in \{512, 1024, 1700\}} \text{RCR}_{\text{fixed}}(B; N)$, relative retention $\rho(B; N) = \text{RCR}_{\text{fixed}}(B; N)/\text{RCR}_0(N)$, and full F1 decomposition into Token-Recall, Token-Precision, exact normalized contiguous substring hit (`SubHit`), character/token length, zero-score rate (`Zero%`), and pure unprompted boilerplate-opener rate (`Boil%`, excluding prompt-aligned schema tokens such as `"答案"`/`"Answer"`). Main controlled-sweep checkpoints (`cliff_ckpt_*`, $7{,}448$ rows) archive first-line predictions, official scores, and offline surprisals; all causal follow-up (`e4_ckpt_*`, $3{,}120$ rows), white-box TET, and steering checkpoints additionally archive unparsed full generations (`raw`), exact token counts (`gen_tokens`), and multi-line indicators.
* **Inference & Reproducibility:** All confidence intervals and $p$-values use two-sided paired/cluster bootstrap ($2{,}000$ resamples, seed 42; minimum resolvable $p = 0.0005$, reported conservatively as $p < 0.001$ when $0/2{,}000$ exceed the observed gap). On identical hardware, greedy BF16 decoding is strictly reproducible—for instance, two independent `14B@30k` baseline runs (`N=30`) produced bit-identical aggregate metrics (`F1 34.37`, `Prec 24.62`, `Rec 78.09`, `SubHit 46.67`, `Full Rec 80.04`, `Tok 25.23`). Across *different* GPU generations (e.g., L4 vs. A100), CUDA/SDPA floating-point non-associativity can shift trailing decimals mildly while preserving all macroscopic directional effects ($+15$ to $+47$pt).

### 2.3 Track-Every-Token (TET v2.0) White-Box Instrumentation

To inspect 16k–30k prompts without quadratic attention OOM or terabyte log explosion, we engineer **Track-Every-Token (TET v2.0)** with four key design choices:

1. **Hybrid SDPA-Prefill $\to$ Eager Step-0/Decode:** Prompt tokens $0 \dots T-2$ are chunk-prefilled in `sdpa` mode (chunk size $2{,}048$, hooks disabled, `logits_to_keep=1`), eliminating $O(T^2)$ memory blowup; the final prompt token (Step 0) and all generated tokens execute in `eager` mode with exact attention weights and per-sublayer residual hooks.
2. **Exact Frozen-RMSNorm Additive Contrastive DLA:** At Step $t$, let $s_t = \text{RMSNorm}_{\text{final}}(h^{(L_{\text{net}})}_t)$'s scalar scale factor and $W_U$ the unembedding matrix. Freezing $s_t$ linearizes the final projection so every embedding, attention block $a_\ell$, and MLP block $m_\ell$ contributes additively to any target token's logit:
   $$\text{logit}(v) \;=\; \Delta_{\text{emb}}(v) + \sum_{\ell=1}^{L_{\text{net}}} \Delta_{\text{attn},\ell}(v) + \sum_{\ell=1}^{L_{\text{net}}} \Delta_{\text{mlp},\ell}(v).$$
   Across 361 full-tensor decode steps on `0.5B`, sum-of-parts closure error against exact model logits is $\le 0.143$ logits. On `Gemma-2-9B-it` (`42L`), TET v2.0 automatically handles $\sqrt{d}$ embedding scaling, post-attention/post-feedforward LayerNorm residual additions, $(1 + w)$ RMSNorm projection, left-aligned `4,096`-token sliding-window attention maps, and `<end_of_turn>` EOS detection, while reporting both pre-softcap linear DLA (`A_net`, `M_net`) and exact post-softcap `z_exact` ($30\tanh(u/30)$). At Step 0, we track five contrastive targets: `chosen`, `runner_up`, instruct `eos` (`<|im_end|>` for Qwen, `<|eot_id|>` for Llama, `<end_of_turn>` for Gemma-2), first gold answer token `gold_tok0`, and the highest-logit unprompted boilerplate opener `boiler_top` (e.g., `"根据"`, `"材料"`, `"Based"`, `"According"`).
3. **Cross-Architecture Depth Alignment & Unified Prefix-Sink Tagging:** Because layer counts differ (`24L`, `28L`, `32L`, `36L`, `42L`, `48L`), we resample per-layer trajectories onto 10 normalized depth bins (`0–10%` to `90–100%`). Furthermore, auditing raw attention row sums revealed an architectural quirk: `Qwen2.5-7B`'s $\sim 32\%$ attention sink shifts two positions right from `pos=0` (`<|im_start|>`) to `pos=2` (`'\n'`, top-1 across 23 consecutive layers `L04–L26`). TET v2.0 therefore tags the entire leading chat-template header (`pos 0..2` Qwen, `pos 0..4` Llama, `pos 0..3` Gemma-2) as `bos_sink`, alongside `system`, `evidence`, `distractor`, `question`, `tail_instr`, and `generated` regions (folding system instructions into the leading user-turn prefix on Gemma-2 while preserving identical `"system"` zone tagging).
4. **Compact Dual-Track Footprint:** While `--profile full` retains full tensors for micro-circuit studies (`0.5B`, 24 runs), `--profile takeover` stores all scalar trajectories, 10-bin profiles, and per-layer Step-0 residual/sublayer vectors (`takeover_probe.safetensors`) in `~200–400 KB` per 30k run—a $>3{,}000\times$ compression that enabled **2,244 active white-box runs** (`360` cross-family `takeover_d2_v2` + `80` English `takeover_d3_30k` + `640` 4-model 8-budget `theory_sweep_d2` + `140` `Gemma-2-9B-it` 7-budget `theory_sweep_d2` + `40` `14B@30k` `tail_schema`/`tail_repeat` probes + `24` `0.5B` full-tensor traces + `960` inference-time sparse-attention partition probes in §5.5, excluding `240` superseded v1 diagnostic runs prior to unified prefix-sink tagging).

---

## 3. Act I — Empirical Mystery: Controlled Cliffs, Verbosity Drift, and Cross-Family Ranking Inversion

### 3.1 Four-Scale Controlled Sweep and Empirical Flat-Top Decay

Table 1 summarizes our $7{,}448$-inference four-scale controlled sweep across `D1_novel`, `D2_multifieldqa_zh`, and `D3_narrativeqa` (full 11-budget tables in Appendix C; symmetric audit of all 11 pre-registered out-of-sample predictions and exploratory offline surprisal stratification in Appendix B).

**Table 1.** Controlled-evidence scores (%) at selected budgets across four BF16 `Qwen2.5-Instruct` scales ($7{,}448$ greedy inferences).

| Dataset | Model | $\text{RCR}_0$ | 1.7k | 3.5k | 7.5k | 11k | 16k | 24k | 30k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D1_novel`** ($N=16$) | `0.5B` | 31.2 | 31.2 | 25.0 | 25.0 | 12.5 | — | — | — |
| | `1.5B` | 62.5 | 62.5 | 43.8 | 37.5 | 37.5 | — | — | — |
| | `3B` | 81.2 | 68.8 | 62.5 | 43.8 | 37.5 | 50.0 | 56.2 | 50.0 |
| | `7B` | 75.0 | 75.0 | 68.8 | 68.8 | 56.2 | **68.8** | **62.5** | **62.5** |
| **`D2_zh`** ($N=100$) | `0.5B` (F1) | 53.7 | 37.8 | 32.3 | 27.6 | 23.3 | — | — | — |
| | `1.5B` (F1) | 64.1 | 64.1 | 63.4 | 60.8 | 54.1 | — | — | — |
| | `3B` (F1) | 63.6 | 63.5 | 61.6 | 61.1 | 61.4 | 57.7 | 55.6 | 52.3 |
| | `7B` (F1) | 68.6 | 68.6 | 66.2 | 60.0 | 45.3 | 34.2 | 27.5 | 24.7 |
| | `7B` (**Recall**) | 72.7 | 72.7 | 69.5 | 73.2 | 75.2 | 74.4 | 69.5 | **68.2** |
| **`D3_en`** ($N=80$) | `0.5B` (F1) | 22.2 | 15.9 | 18.1 | 12.5 | 6.9 | — | — | — |
| | `1.5B` (F1) | 31.2 | 24.4 | 21.6 | 23.3 | 19.0 | — | — | — |
| | `3B` (F1) | 31.1 | 27.7 | 28.2 | 30.7 | 30.4 | 30.0 | 28.0 | 29.6 |
| | `7B` (F1) | 31.7 | 27.9 | 29.7 | 34.0 | 27.8 | 25.2 | 16.6 | 16.1 |

Two striking empirical laws emerge immediately:

1. **Flat-Top Log-Logistic Decay Outperforms Log-Linear Fits (Table 2):** Fitting relative retention $\rho(B)$ on `D2` against two-parameter flat-top survival families—Log-Logistic $\hat{\rho}_{\text{LL}}(B) = [1 + (B/L_{50})^\gamma]^{-1}$ and Weibull $\hat{\rho}_{\text{Wb}}(B) = \exp(-(B/\lambda)^k)$—versus a log-linear baseline $a + b\ln B$ shows that `1.5B`, `3B`, and `7B` all display a flat short-window plateau followed by steep decay. On `3B` (11 points), Log-Logistic and Weibull both achieve $R^2 = 0.957$ ($\text{RMSE} = 0.0115\text{--}0.0116$), cutting error nearly $3\times$ over log-linear ($R^2 = 0.648$); on `7B` official F1, Log-Logistic achieves $R^2 = 0.973$ ($\text{RMSE} = 0.0392$, $L_{50} = 18{,}621$) versus $R^2 = 0.748$ for log-linear.
2. **True Reading Cliff vs. Apparent Scale Inversion:** On anti-prior fill-in-the-blank `D1_novel` (where output length stays flat at $2.9\text{--}5.6$ chars through 30k), scaling behaves as expected: `7B` outperforms `3B` across the six long budgets $5\text{k}\text{--}30\text{k}$ by **$+16.7$ percentage points** (item-cluster paired bootstrap $p = 0.025$; $+21.7$pt on matched `Common@512` $N=10$, $p = 0.019$). Yet on open-ended `D2` and `D3`, `7B`'s official Token-F1 plunges past $7.5\text{k}$ (`D2`: $68.6\% \to 24.7\%$; `D3`: $34.0\% \to 16.1\%$), crashing dramatically below `3B` (`52.3%` and `29.6%`).

**Table 2.** Fixed-$\text{RCR}_0$ parametric retention fits on `D2_multifieldqa_zh` (official F1). Values marked $\dagger$ extrapolate past the maximum measured budget.

| Model | Pts | Log-Logistic $L_{80}$ | $L_{50}$ | RMSE | $R^2$ | Weibull $L_{80}$ | RMSE | $R^2$ | Log-Linear RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5B` | 8 | 1,187 | 6,310 | 0.0572 | 0.900 | 1,115 | 0.0641 | 0.874 | **0.0376** | **0.957** |
| `1.5B` | 8 | 12,981$^\dagger$ | 25,119$^\dagger$ | 0.0173 | 0.876 | 12,862$^\dagger$ | **0.0172** | **0.877** | 0.0363 | 0.453 |
| `3B` | 11 | 34,065$^\dagger$ | 94,406$^\dagger$ | 0.0116 | **0.957** | 33,886$^\dagger$ | **0.0115** | **0.957** | 0.0331 | 0.648 |
| `7B` (F1) | 11 | 8,159 | 18,621 | **0.0392** | **0.973** | 8,129 | 0.0476 | 0.960 | 0.1199 | 0.748 |

### 3.2 Metric Decomposition, Truncation Decoupling, and Prompt Causality

Decomposing `7B`'s `D2` scores immediately exposes a massive divergence: even under `cap=36`, `7B`'s pure Token-Recall stays at $68.2\%$ at 30k ($93.8\%$ of its $1.7\text{k}$ baseline) with $44.0\%$ `SubHit` and $11.0\%$ `Zero%`—strictly beating `3B` ($55.5\%$ Recall, $36.0\%$ `SubHit`, $19.0\%$ `Zero%`) at *every* budget—while mean character length expands $2.4\times$ ($16.8 \to 39.9$ chars on `D2`; $2.7\times$, $46.8 \to 128.3$ chars on `D3`).

To test whether 36-token truncation or output verbosity drives the cliff—and whether the phenomenon generalizes across scales and model families—we ran $3{,}120$ targeted BF16 greedy inferences on NVIDIA A100 (40 GB) over the bit-exact `D2` ($N=100$) and `D3` ($N=80$) sets across `Qwen2.5-7B`, `Qwen2.5-14B`, and `Meta-Llama-3.1-8B` (Tables 3–4).

**Table 3.** Truncation decoupling (`cap256`) and 2×2-style prompt ablation (*Content* $\times$ *Placement*, `cap=36`) on `Qwen2.5-7B-Instruct`. Main-sweep baselines ran on L4; follow-up arms on A100 (40 GB).

| Dataset / Budget | Arm | F1 (%) | $\Delta$F1 [95% CI] | $p$ | Rec.$^\dagger$ | SubHit$^\dagger$ | Len (c) | Gen Tok | $\ge 36$t (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D2_zh` @ 16k** | Main Baseline | 34.24 | — | — | 74.4$^\dagger$ | 47.0$^\dagger$ | 34.5 | — | — |
| | `cap256` | 31.53 | $-2.71$ [$-5.5, -0.5$] | 0.018 | **86.1** | **51.0** | 52.4 | 60.5 | 56.0 |
| | `sys_schema` | 66.07 | $+31.83$ [$+22.7, +41.0$] | $<$0.001 | 68.8 | 45.0 | 15.3 | 14.9 | 16.0 |
| | `tail_repeat` | 60.55 | $+26.31$ [$+19.1, +33.6$] | $<$0.001 | 74.4 | 48.0 | 19.9 | 16.0 | 17.0 |
| | `tail_schema` | **68.23** | **$+33.99$** [$+24.8, +43.0$] | $<$0.001 | 67.2 | 46.0 | **13.9** | **12.7** | **7.0** |
| **`D2_zh` @ 30k** | Main Baseline | 24.71 | — | — | 68.2$^\dagger$ | 44.0$^\dagger$ | 39.9 | — | — |
| | `cap256` | 23.92 | $-0.79$ [$-2.2, +0.7$] | 0.278 | **90.1** | **52.0** | 55.1 | 80.1 | 77.0 |
| | `sys_schema` | 53.08 | $+28.37$ [$+20.8, +36.1$] | $<$0.001 | 69.5 | 45.0 | 22.5 | 20.8 | 33.0 |
| | `tail_repeat` | 56.38 | $+31.67$ [$+24.6, +38.9$] | $<$0.001 | 72.4 | 47.0 | 20.6 | 16.1 | 16.0 |
| | `tail_schema` | **64.38** | **$+39.67$** [$+31.2, +48.1$] | $<$0.001 | 63.9 | 44.0 | **14.1** | **12.4** | **8.0** |
| **`D3_en` @ 30k** | Main Baseline | 16.13 | — | — | 49.4$^\dagger$ | 27.5$^\dagger$ | 128.3 | — | — |
| | `cap256` | 14.19 | $-1.94$ [$-3.0, -1.1$] | $<$0.001 | **52.4** | 27.5 | 240.1 | 62.5 | 63.8 |
| | `sys_schema` | 21.89 | $+5.75$ [$+2.6, +9.4$] | 0.001 | 50.1 | **28.8** | 104.2 | 24.2 | 37.5 |
| | `tail_repeat` | 26.94 | $+10.80$ [$+6.5, +15.7$] | $<$0.001 | 47.4 | 27.5 | 67.2 | 15.8 | 11.2 |
| | `tail_schema` | **36.14** | **$+20.00$** [$+13.1, +27.5$] | $<$0.001 | 40.6 | 27.5 | **25.6** | **9.3** | **0.0** |

$^\dagger$Main-sweep baselines report first-line Recall/`SubHit`; follow-up rows report full-text values (identical to first-line under `tail_schema`, where multi-line rate $=0.0\%$, vs. $37.0\%$ on `D2 cap256`).

**Table 4.** Cross-scale (`Qwen2.5-14B`) and cross-family (`Meta-Llama-3.1-8B`) audit on `D2_multifieldqa_zh` ($N=100$). Naive 30k Token-F1 severely inverts the uncapped-Recall ranking, whereas `tail_schema` restores it ($\pm 0.1$pt rounding on $\Delta$F1).

| Model | 1.7k Base F1 | 30k Base F1 | 30k `cap256` F1 | 30k Full Rec. | 30k `cap256` Len/Tok | 30k `tail_schema` F1 | $\Delta$F1 ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-3B` | 63.5 | 52.3 | — | 55.5$^*$ | 12.2 chars$^*$ | — | — |
| `Qwen2.5-7B` | 68.6 | **24.7** | 23.9 | **90.1** | 80.1 tok (77% $\ge$36t) | **64.4** | $+39.7$ ($<$0.001) |
| `Qwen2.5-14B` | 65.9 | **39.0** | 37.9 | **81.3** | 47.7 tok (33% $\ge$36t) | **62.8** | $+23.9$ ($<$0.001) |
| `Llama-3.1-8B` | 67.1 | **60.5** | 61.4 | 75.7 | 25.4 tok (18% $\ge$36t) | **62.5** | $+2.0$ (0.578) |

$^*$`3B` exhibits no verbosity drift under `cap=36` (no `cap256` run). Under `tail_schema` at 30k, Recall / `SubHit` are $63.9\%/44.0\%$ (`7B`), $66.4\%/44.0\%$ (`14B`), and $59.2\%/35.0\%$ (`Llama-3.1-8B`).

Four behavioral findings frame the mechanistic mystery:
1. **Truncation is ruled out:** Raising `max_new_tokens` to 256 pushes `7B`'s `D2@30k` full-text Recall to **$90.1\%$** and `SubHit` to **$52.0\%$** (matching its 5k peak), yet official F1 drops *further* ($24.7\% \to 23.9\%$ on `D2`; $16.1\% \to 14.2\%$ on `D3`, $p < 0.001$) because uncapped outputs ramble to $80.1$ tokens (`77%` reaching $\ge 36$ tokens).
2. **Independent causal levers + latency bonus:** Both `sys_schema` ($+28.4$pt on `D2@30k`, $p<0.001$) and repeating the *exact same* prose rule at the tail (`tail_repeat`, $+31.7$pt, $p<0.001$) independently recover F1, while `tail_schema` eliminates the cliff (`64.4%` on `D2`, `36.1%` on `D3`) and cuts `14B@16k` wall-clock runtime by **$24\%$** ($433.6\text{s} \to 329.9\text{s}$) via earlier EOS termination.
3. **Cross-family ranking inversion:** Naive 30k F1 ranks `Llama-3.1-8B` ($60.5\%$) $\gg$ `Qwen2.5-3B` ($52.3\%$) $\gg$ `14B` ($39.0\%$) $\gg$ `7B` ($24.7\%$), completely inverting uncapped Recall (`7B` $90.1\%$ $>$ `14B` $81.3\%$ $>$ `Llama` $75.7\%$ $>$ `3B` $55.5\%$).
4. **Prompt-level Recall trade-off:** Strict `tail_schema` trims raw Token-Recall relative to `cap256` (`7B`: $90.1\% \to 63.9\%$; `14B`: $81.3\% \to 66.4\%$; `Llama`: $75.7\% \to 59.2\%$) mostly by stripping redundant tokens while exact `SubHit` declines modestly (`7B`: $52.0\% \to 44.0\%$; `14B`: $44.0\% \to 44.0\%$)—raising the question whether internal causal surgery can fix drift *without* any Recall cost.

---

## 4. Act II — Mechanistic Anatomy: After Attention Dilutes, Who Takes Over the Residual Stream?

### 4.1 Universal Attention Dilution Does Not Explain Drift

Behavioral interventions alone leave a glaring paradox: why do `Qwen2.5-7B` and `14B` collapse into verbosity drift while `Qwen2.5-3B` and `Meta-Llama-3.1-8B` remain rock-solid under the *exact same* prompts? To answer this, we trace paired `D2` items (`0..19`, $N=20$) with TET v2.0 across `Qwen2.5-3B` (36L), `Qwen2.5-7B` (28L), `Meta-Llama-3.1-8B` (32L), and `Qwen2.5-14B` (48L), complemented by a full-tensor micro-circuit study on `Qwen2.5-0.5B` (24L; Appendix D). Table 5 compares the $512 \to 16\text{k}$ paired trajectories (`360` unified traces).

**Table 5.** Paired white-box residual-stream dynamics on `D2_multifieldqa_zh` ($N=20$, $512 \to 16{,}000$ tokens, `takeover_d2_v2` run at `max_new_tokens=48`; Step-0 internal metrics are invariant to decode cap, whereas `Gen Tok` and `Full Rec` slightly exceed `cap=36` in Table E.1). `20–30%` strictly reports 10-bin `bin 2`; `70–90%` reports `bin 7–8` (`Llama` final-bin `bin 9` reaches `0.924` / `0.936`).

| Model (Layers) | Condition | Gen Tok | F1 (%) | Full Rec | Boil% | `Sys%` (Ret.) | `BOS Sink%` | `s0_MLP_Tk` | `Late Attn→Gold` | **`Late MLP→Boiler`** | 20–30% `resid_cos` (bin 2) | **70–90% `resid_cos` (bin 7–8)** | **70–90% `mlp_cos` (bin 7–8)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B`** (36L) | `512 → 16k` | `9.7→11.3` | `58.7→64.2` | `57.7→61.0` | **`0→0%`** | `5.06→3.21%` (**63%**) | `33.4→30.3%` | **`-0.088→-0.141`** | `+14.41→+14.71` (`+0.30`) | `+13.07→+12.66` (**`-0.41`**) | `0.920` | **`0.906–0.921`** | **`0.810–0.821`** |
| **`Llama-3.1-8B`** (32L) | `512 → 16k` | `15.4→18.7` | `66.9→65.9` | `67.6→70.7` | **`0→0%`** | `3.36→1.08%` (**32%!**) | `51.5→49.4%` | **`+0.169→+0.078`** | `+7.75→+7.69` (`-0.05`) | `+12.24→+12.59` (**`+0.35`**) | **`0.783`** | **`0.913–0.916`** (bin 9: `0.924`) | **`0.891–0.905`** (bin 9: `0.936`) |
| **`Qwen2.5-7B`** (28L) | `512 → 16k` | **`13.4→31.8`** | **`62.0→39.2`** | `63.1→84.6` | **`5→40%`** | `4.92→2.07%` (`42%`) | `32.8→31.7%` | **`+0.081→+0.183`** | `+10.98→+7.08` (**`-3.90`**) | `+11.97→+19.81` (**`+7.83!`**) | `0.884` | **`0.742–0.747`** | **`0.512→0.493!`** |
| **`Qwen2.5-7B`** (28L) | `16k tail` | **`11.9`** | **`66.2`** | `62.8` | **`0%`** | `tail: 16.1%` | `27.1%` | **`-0.327`** | `+7.64` | **`+9.53` (`-10.27!`)** | `0.891` | **`0.908–0.924`** | **`0.844–0.837`** (bin 9: `0.911`) |

Table 5 delivers a decisive falsification: **`Meta-Llama-3.1-8B` loses a larger fraction of system-prompt attention than `Qwen2.5-7B`** (`3.36% → 1.08%`, retaining only $32\%$ at 16k—and $0.61\%$ at 30k—versus `7B`'s $2.07\%$ / $42\%$ retention), and suffers *stronger* early-layer residual perturbation at 20%–30% depth (`bin 2`: `resid_cos = 0.783`, `mlp_cos = 0.650` vs. `7B`'s `0.884`). Yet `Llama-3.1-8B` produces **0.0% boilerplate** and stable F1 (`66.9% → 65.9%`). Attention dilution is therefore **necessary to perturb the stream, but insufficient to trigger a cliff**.

### 4.2 Three-Regime Taxonomy of Long-Context Residual Dynamics

Examining 10-bin depth profiles across all models reveals **three distinct internal regimes** governing what happens *after* attention dilutes:

1. **Regime I — Attention-Anchored Immunity (`Qwen2.5-3B`, 36L):** `3B` possesses a mid-layer (`50%–70%` depth) system-attention anchor band that barely dilutes (`13.1% → 12.4%` at Bin 5) and remains intrinsically Attention-dominant (`s0_MLP_Tk` deepens negatively from `-0.088` to `-0.141`). Its 16k residual stream never bifurcates from 512 (`resid_cos ≥ 0.906` across all depths) and `Late MLP→Boiler` stays flat (`-0.41` logits).
2. **Regime II — Diluted-Attention / Late-MLP Self-Healing (`Meta-Llama-3.1-8B`, 32L):** Despite losing 68% of system attention and bifurcating sharply in early layers (`L6–L10`, `resid_cos = 0.783`), `Llama-3.1-8B` executes a remarkable **U-shaped late-layer recovery** from 40% to 100% depth: `resid_cos` climbs `0.783 → 0.837 → 0.875 → 0.892 → 0.913 → 0.924` and `mlp_cos` recovers from `0.650` to `0.936`. Mechanistically, its late MLPs lack a length-triggered boilerplate prior (`Late MLP→Boiler`: `+12.24 → +12.59`, $\Delta = +0.35$), its `s0_MLP_Tk` drops toward Attention (`+0.169 → +0.078`), and late-layer negative `Attn·MLP` damping strengthens (`-0.106 → -0.141`, reaching `-0.234` at the final layer).
3. **Regime III — Late-MLP Runaway Takeover (`Qwen2.5-7B`, 28L; `14B`, 48L; `0.5B`, 24L):** `7B` follows the exact *mirror image* of Llama. Stable in early layers (`bin 2`: `0.884`), it suffers an avalanche precisely at **70%–90% depth (`L19–L25`)**: `Late MLP→Boiler` surges **`+7.83 logits`** (rising $4.6\times$ in Bin 7 and $3.1\times$ in Bin 8), `Late Attn→Gold` falls `-3.90 logits`, `resid_cos` plunges to `0.742`, and `mlp_cos` collapses to **`0.493`**—nearly orthogonal to the 512-token MLP state. Applying `tail_schema` at 16k flips residual sovereignty (`s0_MLP_Tk: +0.183 → -0.327`), slashes `Late MLP→Boiler` by **`-10.27 logits`**, and sutures 80%-depth `mlp_cos` back from `0.493` to `0.837` (final layer `0.911`). As detailed in Appendix D, full-tensor tracing on `0.5B` exposes the same micro-circuit down to individual layers and heads (evidence head `L16` retreating to BOS sink while `L19 MLP` pushes `+7.06 logits` onto `"根据"`, and `L23 MLP` acting as a `+16.73` EOS stop gate).

### 4.3 Cross-Lingual Mechanistic Replication on English `D3 @ 30k`

To verify that Regime III takeover is not specific to Chinese, we traced `Qwen2.5-7B` on English `D3_narrativeqa` ($N=20$, `512` vs. `30k`, `baseline` vs. `tail_schema`, 80 traces). The English white-box signature is a carbon copy of Chinese `D2`: `baseline` length expands $2.6\times$ (`13.1 → 33.5` tok), boilerplate rises `5% → 35%`, `Late MLP→Boiler` surges **`+5.94 logits`** (`+17.23 → +23.17`, peaking at $2.6\times$ in Bin 7), and Step-0 bifurcation hits at the **exact same 70%–80% depth** (`resid_cos = 0.769`, **`mlp_cos = 0.551`**). `tail_schema` slashes `Late MLP→Boiler` by `-14.28 logits` (`→ +8.89`) and restores `resid_cos = 0.912–0.932` and `mlp_cos = 0.815–0.841` (final `0.925`).

---

## 5. Act III — First-Principles Theory: Deriving the Log-Logistic Cliff from Softmax SNR and MLP Takeover

Why did empirical retention in Act I (§3.1) obey a flat-top Log-Logistic law rather than log-linear decay, and why does `Qwen2.5-14B` hold out until $30\text{k}$ while `7B` breaks at $11\text{k}$? We now derive the empirical curve directly from our white-box additive decomposition.

### 5.1 Exact Additive Residual Log-Odds

At Step 0, let $y^*$ denote the faithful concise target (`gold_tok0`) and $y_{\text{bp}}$ the competing boilerplate/prior opener (`boiler_top`). By the exact frozen-RMSNorm additive DLA identity (§2.3), the Step-0 log-odds $z_q(L) \equiv \ln \frac{P(y^*)}{P(y_{\text{bp}})}$ for item $q$ at prompt length $L$ decomposes cleanly into context-routed Attention versus parametric MLP takeover:
$$z_q(L) \;=\; \Delta_{\text{emb},q} + \underbrace{\sum_{\ell=1}^{L_{\text{net}}} \Delta_{\text{attn},\ell,q}(L)}_{A_q(L):\;\text{Attention context signal}} \;-\; \underbrace{\sum_{\ell=1}^{L_{\text{net}}} \Delta_{\text{mlp},\ell,q}^{\text{bp}-*}(L)}_{M_q(L):\;\text{MLP prior takeover}}. \tag{1}$$

### 5.2 Exact Unapproximated Softmax Dilution and State-Dependent MLP Gain

Let $\mathcal{S}$ be the fixed instruction/evidence token set (mass $Z_s$) alongside prefix sinks ($Z_{\text{sink}}$), and let distractor tokens grow with $L$ so their aggregate exponentiated attention mass scales as $c\,L^\gamma$. Retaining the exact short-window partition constant $Z_0 = Z_s + Z_{\text{sink}}$ inside the Softmax denominator yields the **unapproximated Log-SNR dilution law**:
$$\ln w_s(L) \;=\; \ln Z_s - \ln\!\bigl(Z_0 + c\,L^\gamma\bigr) \;=\; \text{const} - \ln\!\left(1 + \left(\frac{L}{L_c}\right)^{\gamma}\right), \qquad L_c \equiv (Z_0/c)^{1/\gamma}. \tag{2}$$
Consequently, the attention signal decays as $A_q(L) \approx \Delta_{0,q} - a_{\text{attn}} \ln\!\bigl(1 + (L/L_c)^\gamma\bigr)$ (which reduces to the asymptotic $-a_{\text{attn}}\gamma \ln L$ for $L \gg L_c$, and naturally matches Gumbel-Max distractor competition).

Crucially, although MLP layers do not explicitly attend to $L$, they read the perturbed residual stream $h_{\ell-1}(L)$. First-order expansion around the short-window operating point defines the **MLP Takeover Amplification Gain** $\kappa_{\text{mlp}} \equiv -\frac{\partial M}{\partial A}$:
$$M(L) \;\approx\; b_0 + \kappa_{\text{mlp}}\,a_{\text{attn}}\,\ln\!\left(1 + \left(\frac{L}{L_c}\right)^{\gamma}\right). \tag{3}$$
Substituting (2) and (3) into (1) gives our **Unified Exact Softmax + MLP Takeover Equation**:
$$\boxed{\;z_q(L) \;=\; (\Delta_0 - b_0) + \varepsilon_q \;-\; \underbrace{(1 + \kappa_{\text{mlp}})\,a_{\text{attn}}}_{\beta_{\text{eff}}}\,\ln\!\left(1 + \left(\frac{L}{L_c}\right)^{\gamma}\right)\;} \tag{4}$$
where $\varepsilon_q$ captures zero-mean cross-item margin heterogeneity.

### 5.3 From Greedy Thresholding to Population Log-Logistic Survival

Under deterministic greedy decoding (`do_sample=False`), each item $q$ obeys a deterministic step indicator $\mathbb{I}[z_q(L) > 0]$, not single-item stochastic sampling. Modeling the empirical cross-item margin distribution as $\varepsilon_q \sim \text{Logistic}(0, \tau)$—where $\tau$ is **not fitted to any black-box curve**, but fixed directly from the short-window ($L=512$) cross-item standard deviation via $\hat{\tau} = \frac{\sqrt{3}}{\pi}\,\text{SD}(z_{512})$—immediately yields the population survival probability:
$$R(L) \;=\; \mathbb{P}_q\bigl[z_q(L) > 0\bigr] \;=\; \sigma\!\left(\frac{\bar{z}(L)}{\hat{\tau}}\right). \tag{5}$$
In the dilution regime ($L \gg L_c$), $\ln(1+(L/L_c)^\gamma) \to \gamma \ln(L/L_c)$ and Equation (5) **collapses identically into the empirical Log-Logistic cliff law** of Section 3.1:
$$\boxed{\;R(L) \;=\; \frac{1}{1 + \left(L / L_{50}\right)^{\beta}}, \qquad \beta = \frac{\gamma\,(1 + \kappa_{\text{mlp}})\,a_{\text{attn}}}{\hat{\tau}}, \qquad L_{50} = L_c \left[\exp\!\left(\frac{\Delta_0 - b_0}{\beta_{\text{eff}}}\right) - 1\right]^{1/\gamma}.\;} \tag{6}$$
Meanwhile, for $L \ll L_c$, $\ln(1+(L/L_c)^\gamma) \approx 0$ automatically produces the **flat short-window plateau** observed in Table 2 and Figure 1—with zero ad-hoc piecewise stitching! Equation (6) also makes three sharp physical predictions:
* **Regime I ($\kappa_{\text{mlp}} \approx 0$, small $a_{\text{attn}}$):** Flat retention across all budgets.
* **Regime II ($a_{\text{attn}} > 0$, $\kappa_{\text{late}} \le 0$ / bounded):** Fast system dilution without cliff formation ($L_{50} \gg 30\text{k}$).
* **Regime III ($\kappa_{\text{mlp}} > 1$):** MLP amplification multiplies cliff steepness by $(1+\kappa_{\text{mlp}}) \approx 3\times$, while the initial margin $\Delta_0 - b_0$ and knee $L_c$ govern where $L_{50}$ lands. Moreover, additive causal steering ($\pm \alpha v_\ell$) shifts $z(L)$ linearly by $\pm \alpha c_{\text{steer}}$, predicting linear boilerplate log-odds in $|\alpha|$ at fixed $L=512$.

### 5.4 Multi-Budget, Five-Model (Three-Family) Empirical Verification (`512` to `30,000` Tokens)

We test Equations (2)–(6) directly across **five models spanning three independent families**: four 32k–128k models (`Qwen2.5-3B`, `Meta-Llama-3.1-8B`, `Qwen2.5-14B`, `Qwen2.5-7B`) swept over eight budgets ($B \in \{512, 1024, 1700, 3500, 7500, 11000, 16000, 30000\}$, $640$ traces), plus Google's **`Gemma-2-9B-it`** (`42L`, native 8k window with `attn_logit_softcapping=50`, `final_logit_softcapping=30`, and interleaved `4,096`-token sliding-window attention on all 21 even layers) swept across seven native budgets ($B \in \{512, 1024, 1700, 2500, 3500, 5000, 7500\}$, $140$ traces; **780 total multi-budget white-box traces**, `D2` `baseline`, $N=20$). Tables 6–7 report both linear-in-$\ln L$ slopes (with item-cluster 95% CIs) and exact Softmax LSE fits with **fixed $\gamma = 2$**.

**Table 6.** Five-model, three-family white-box verification (`D2`, `cap=36`, $N=20$, 780 traces). Exact Softmax LSE fits fix $\gamma = 2$ across all models; `LSE Zero` is the fitted curve's $z=0$ crossing $L_{50}^{\text{LSE}}$ (distinct from the asymptotic log-linear $\exp(c_0/\beta_{\text{eff}})$ estimate, which distorts under short-window plateaus).

| Model (Regime) | `ln w_sys` slope ($R^2$) | $a_{\text{attn}}$ [95% CI] | $a_{\text{mlp}}$ [95% CI] | $\kappa_{\text{mlp}}$ | $\kappa_{\text{late}}$ | Late `MLP→Boil` slope [95% CI] | Exact LSE $R^2$ (`z_exact` / `M_net` / `A_net`) | **LSE Zero $L_{50}^{\text{LSE}}$** | **Nearest Observed `z_exact`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen2.5-3B`** (I) | `-0.150` (`0.956`) | `0.29` `[-0.25, +0.87]` | `0.30` `[-0.02, +0.61]` | `1.043` | **`0.075`** | `+0.03` `[-0.18, +0.24]` | `0.881` / `0.641` / `0.458` | `60,168` | `+8.47` at `30k` (no cliff) |
| **`Llama-3.1-8B`** (II) | **`-0.393`** (`0.920`) | `0.10` `[-0.13, +0.33]` | `0.35` `[+0.08, +0.66]` | `3.342`$^\dagger$ | **`0.636`** | `+0.12` `[-0.04, +0.28]` | **`0.924` / `0.951`** / `0.669` | `51,394` | `+3.54` at `30k` (no cliff) |
| **`Qwen2.5-14B`** (III) | **`-0.310`** (`0.885`) | **`0.92`** `[+0.09, +1.50]` | **`1.60`** `[+0.79, +2.38]` | **`1.743`** | **`1.330`** | **`+0.79`** `[+0.31, +1.37]` | **`0.966` / `0.939` / `0.928`** | **`30,959`** | **`+0.62` at `30k` (`z>0`: 45%)** |
| **`Qwen2.5-7B`** (III) | **`-0.305`** (`0.904`) | **`2.09`** `[+1.35, +2.74]` | **`4.04`** `[+2.92, +5.13]` | **`1.935`** | **`1.721`** | **`+2.29`** `[+1.84, +2.77]` | **`0.978` / `0.984` / `0.960`** | **`11,556`** | **`+0.68` at `11k` (`z>0`: 70%)** |
| **`Gemma-2-9B`** (III)$^\ddagger$ | **`-0.811`** (`0.867`) | **`4.44`** `[+2.31, +6.58]` | **`4.27`** `[+2.92, +5.54]` | **`0.962`** | **`2.114`** | **`+2.82`** `[+2.20, +3.36]` | **`0.957` / `0.974` / `0.921`** | **`5,063`** | **`-1.89` at `5k` (`z>0`: 40%)** |

$^\dagger$On `Llama-3.1-8B`, the raw ratio $\kappa_{\text{mlp}} = a_{\text{mlp}}/a_{\text{attn}} = 0.348/0.104 = 3.342$ is inflated by a near-zero denominator ($a_{\text{attn}}$ 95% CI `[-0.13, +0.33]` straddles zero), so total $\beta_{\text{eff}} = a_{\text{attn}} + a_{\text{mlp}} = 0.452$ remains $5\text{--}14\times$ smaller than Regime III (`2.51` / `6.13`) and late-layer $\kappa_{\text{late}} = 0.636 < 1$.  
$^\ddagger$`Gemma-2-9B-it` (`512..7,500`, native 8k window): `A_net` and `M_net` are pre-softcap linear DLA while `z_exact` is post-`final_logit_softcapping=30` (explaining why $\beta_{\text{eff}}(z)=5.36$ is compressed relative to $a_{\text{attn}}+a_{\text{mlp}}=8.71$; see item 5 below).

**Table 7.** Zero-free-parameter white-box $\to$ black-box prediction via Equation (5) using exact LSE ($\gamma=2$) $z(L)$ and short-window $\hat{\tau}$ (no black-box outcomes are fitted).

| Model | `z_pos_rate` ($r$ / $R^2$ / MAE) | `concise_rate` ($r$ / $R^2$ / MAE) | `F1 retention` ($r$ / $R^2$ / MAE) |
| :--- | :---: | :---: | :---: |
| **`Qwen2.5-7B`** | **`0.977` / `0.879` / `0.099`** | **`0.980` / `0.912` / `0.062`** | **`0.969`** / `—` $^*$ / `—` |
| **`Gemma-2-9B`** | **`0.949` / `0.884` / `0.094`** | **`0.975` / `0.912` / `0.063`** | **`0.985`** / `—` $^*$ (`0.751` lin.) |
| **`Qwen2.5-14B`** | **`0.972` / `0.784` / `0.073`** | `0.724` / `-0.282` / `0.037` | **`0.851` / `0.540` / `0.068`** |
| **`Llama-3.1-8B`** | **`0.893` / `0.518` / `0.040`** | MAE `0.028` (obs. flat `1.00`) | `0.650` / `-0.243` / `0.053` |
| **`Qwen2.5-3B`** | MAE `0.063` (obs. `0.80–1.00`) | MAE `0.003` (obs. flat `1.00`) | `0.752` / `-0.185` / `0.065` |

$^*$On both `Qwen2.5-7B` and `Gemma-2-9B`, `F1 retention` tracks $\sigma(z/\hat{\tau})$ almost perfectly linearly ($r=0.969$ and $0.985$) while retaining a non-zero floor $f_{\min} \approx 0.46\text{--}0.48$ at the cliff tail because retrieved answers remain embedded inside verbose outputs ($\text{Ret}_{\text{F1}}(L) = f_{\min} + (1-f_{\min})\sigma(z(L)/\hat{\tau})$); on `Gemma-2-9B`, even the simpler log-linear zero-parameter predictor achieves `F1 retention` $R^2 = 0.751$ (`MAE = 0.076`).

Five theoretical triumphs stand out from Tables 6–7:
1. **Universal Softmax Dilution vs. Coupled Attention-Collapse + MLP Takeover:** Every model obeys $\ln w_{\text{sys}} \propto -\gamma \ln L$ ($R^2 = 0.867\text{--}0.956$). On `Llama-3.1-8B`, despite steep raw system-attention dilution (`-0.393`), late-layer self-healing keeps net attention-DLA decay near zero ($a_{\text{attn}} = 0.10$, 95% CI `[-0.13, +0.33]`), so although its raw ratio $\kappa_{\text{mlp}} = 3.342$ is noisy from the tiny denominator, its total slope $\beta_{\text{eff}} = 0.452$ and late-MLP boilerplate slope (`+0.12`, CI `[-0.04, +0.28]`, $\kappa_{\text{late}} = 0.64$) stay tiny. Only **Regime III (`Qwen2.5-7B`, `Qwen2.5-14B`, and `Gemma-2-9B`)** exhibits **both** statistically significant $a_{\text{attn}}$ (`2.09` / `0.92` / `4.44`) **and** massive late-MLP boilerplate surge (`+2.29` / `+0.79` / `+2.82`, all 95% CIs strictly $>0$; $\kappa_{\text{late}} = 1.721 / 1.330 / 2.114$)—confirming that Late-MLP Takeover is a cross-family phenomenon rather than a Qwen-specific artifact.
2. **Exact Explanation of the `7B` vs. `14B` Crossover:** `7B` and `14B` share virtually *identical* dilution slopes (`-0.305` vs. `-0.310`) and MLP takeover gains (`1.935` vs. `1.743`). `14B` survives nearly $3\times$ longer solely because of its higher short-window margin ($z_{512} = +14.48$ vs. $+11.05$; $M_{\text{net}} = -7.24$ vs. $-4.57$) and delayed knee ($L_c \approx 14.7\text{k–}27.9\text{k}$ vs. $6.1\text{k–}7.1\text{k}$), shifting the LSE-fitted zero-crossing $L_{50}^{\text{LSE}}$ from **`11,556` (`7B`)** to **`30,959` (`14B`)**—closely tracking the nearest observed near-zero budgets (`+0.68` at 11k and `+0.62` at 30k)!
3. **White-Box Early Warning Before Black-Box Collapse:** On `7B`, at $L=7{,}500$, black-box metrics still look healthy (`Boil% = 0%`, `F1 = 63.9%`, `Full Rec = 72.1%`), yet white-box `M_net` has already climbed from `-4.84` to `-1.00` and `z_exact` has fallen from `+12.46` to `+7.18`—warning of the impending 11k cliff one full budget tier early. On `Gemma-2-9B`, the same early warning appears at $L=3{,}500$ (`Boil% = 0%`, `Full Rec = 70.4%`, yet `M_net` already flips sign from `-1.23` to `+1.07` before the 5k cliff).
4. **Zero-Free-Parameter Black-Box Prediction & Free-$\gamma$ Profile Likelihood Check:** Retaining $Z_0$ jumps `7B` white-box $R^2$ from `0.744` (linear in $\ln L$) to **`0.978`** (`M_net`: **`0.984`**), `14B` from `0.526` to **`0.966`**, and `Gemma-2-9B` from `0.648` to **`0.957`** (`M_net`: **`0.974`**), enabling zero-parameter prediction of black-box concise rate at **$r = 0.980, R^2 = 0.912$ (`MAE = 6.2%`) on `Qwen2.5-7B`** and an identical **$r = 0.975, R^2 = 0.912$ (`MAE = 6.3%`) on `Gemma-2-9B`**! To verify that fixing $\gamma = 2$ is neither arbitrary nor overfitting, we scanned a free-$\gamma \in [0.50, 6.00]$ profile likelihood across the four global-attention models and four internal metrics (`z_exact`, `M_net`, `A_net`, `z_concise`; exact finite-sample $F_{1,4}$ 95% profile CIs and small-sample $\text{AICc}$). Naive single-stage linear dilution ($\gamma = 1$) is **statistically rejected on `z_exact` across all four models** (`3B`: `[1.10, 6.00+]`, `Llama`: `[1.20, 6.00+]`, `14B`: `[1.10, 6.00+]`, `7B`: `[1.45, 6.00+]`; $\Delta\text{AICc}(\gamma{=}2 \text{ vs. } 1) = -5.00$ to $-9.16$, favoring $\gamma=2$ on 16/16 model–metric pairs). Conversely, **$\gamma = 2$ sits inside the 95% $F_{1,4}$ profile CI for all 16/16 combinations** and strictly beats free-$\gamma$ by $\text{AICc}$ on 16/16 pairs ($\Delta\text{AICc}(\text{free vs. } 2) = +12.74$ to $+18.67$), while the flat upper profile tail ($\gamma^* = 2.95$ on `14B`, hitting the upper grid boundary on `7B`/`Llama`/`3B` with only $+0.002\text{--}0.024$ $R^2$ gain over $\gamma=2$) reflects coarse 8-budget spacing across the knee rather than a uniquely sharp upper bound.
5. **Third-Family Confirmation & Architectural Stress Test on `Gemma-2-9B-it` (Logit Soft-Capping + Interleaved 4096 Sliding Window):** `Gemma-2-9B-it` tests two prominent architectural modifications to Softmax directly: `attn_logit_softcapping=50` (bounding $q^\top k / \sqrt{d} \le 50$), `final_logit_softcapping=30`, and interleaved `W=4,096` local sliding-window attention on all 21 even layers. Far from curing the cliff, **`Gemma-2-9B-it` suffers a textbook Regime III verbosity cliff inside its native 8k window** (`512 → 7,500`: F1 `67.5% → 32.3%`, peak `70.3%` at `1.7k`; `Gen Tok 13.4 → 27.4t`; `Boil% 5% → 75%`), while at `B=5,000` (`5,376` actual tokens) **`Full Recall` surges to its curve peak of `81.6%` (`SubHit 60.0%`) even as F1 falls `-21.6pt`** (`70.3% → 48.7%`)! Dissecting the trajectory (full 7-budget table in Appendix E.1) uncovers a **two-phase acceleration**:
   * *Phase A — Pre-Window Soft-Cap Dilution (`512 → 3,500`, mean `570 → 3,824` tokens, strictly `< 4,096`):* Even with zero sliding-window eviction, capping attention logits at $50$ prevents system tokens from forming sharp Regime-I anchor spikes, making `w_sys` dilute $2.6\times$ steeper (`slope = -0.811`, dropping `4.87% → 1.95%`) and already flipping `M_net` positive (`-1.23 → +1.07`) at `3,500` tokens.
   * *Phase B — Structural Hard-Eviction Step at $W=4,096$ (`3,500 → 5,000`, mean `3,824 → 5,376` tokens):* Crossing $4,096$ tokens causes all 21 even sliding-window layers to physically evict the leading `system` prompt. Across a tiny $\Delta\ln L = 0.341$, `w_sys` halves in a single step (`1.95% → 0.80%`, `0.41×`), triggering an abrupt single-step collapse in `A_net` (`+4.93 → -1.97`, `-6.90`), an explosion in `M_net` (`+1.07 → +6.46`, `+5.39`), a sign flip in `z_exact` (`+5.62 → -1.89`, `-7.51`), and a `+8.6t` generation surge (`15.5 → 24.1t`)—driving the free-$\gamma$ exponent toward a step discontinuity ($\gamma^* = 8.0$, `M_net` $R^2=0.995$). Meanwhile, `final_logit_softcapping=30` compresses logit amplitude at `7.5k` by $2.4\times$ (pre-cap `A_net - M_net = -15.83` vs. post-cap `z_exact = -6.71`), yet because $\tanh$ is strictly sign-preserving ($\text{sign}(\tanh a - \tanh b) = \text{sign}(a-b)$), it **leaves the greedy $z=0$ crossover completely intact**.

### 5.5 Partition-Function Stress Test: Sparse Attention (Top-$K$ & Micro-Block QSA) and Upstream Causal Proof

A timely architectural question arises from modern long-context sparse-attention designs—such as Top-$K$ KV selection and micro-block compressed-index sparse attention (e.g., QSA/DSA-style block selection): *because our Act III derivation retains the global Softmax partition function $Z(L) = \sum_{j=1}^L e^{s_j}$, does pruning $93\%\text{--}98\%$ of distractor keys cure Late-MLP Takeover?*

We answer this causally by replacing attention during suffix-and-decode steps on `Qwen2.5-7B-Instruct` with an exact runtime partition-function probe spanning six modes: `dense`, `topk_naive`, `topk_pin_sys` (pinning `bos_sink + system + question + recent_32` plus Top-$K$ keys), `topk_evict_sys` (keeping `bos_sink + question + recent_32 + Top-K` while masking **only** `system` tokens), and 4-token mean-pooled micro-block compressed-index selection `block_qsa_naive` vs. `block_qsa_pin_sys`. We run **960 controlled white-box inferences**: (i) a 5-budget sweep ($B \in \{1700, 7500, 11000, 16000, 30000\}$, $K=512$, `D2[0:20]`, $N=20$, 600 runs) and (ii) a strictly held-out sweep ($B \in \{16000, 30000\}$, $K=2048$, `D2[20:50]`, $N=30$, 360 runs).

**Table 8.** Inference-time sparse-attention partition-function probe on `Qwen2.5-7B-Instruct` (`D2`, `cap=36`, 960 inferences). $\Delta\ln Z = \ln Z_{\text{dense}} - \ln Z_{\text{sparse}}$ is the exact Step-0 partition reduction across all layers; paired bootstrap $p$-values are computed vs. matched `dense` baseline ($B=2{,}000$).

| Split & Mode | Kept Keys | `sys` / `bos` Kept | $\Delta\ln Z$ | F1 (%) [$\Delta$F1, $p$] | Full Rec (%) | Gen Tok [$\Delta$, $p$] | **Boil%** | $M_{\text{net}}$ [$\Delta M$, $p$] | **$z_{\text{exact}}$ [$\Delta z$, $p$]** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D2[0:20]@1.7k` ($K=512$, cliff-free):** | | | | | | | | | |
| `dense` | 1,683 | 100% / 100% | `0.000` | 66.28 | 70.5 | 13.8 | 0.0% | `-3.25` | `+10.73` |
| `block_qsa_pin_sys` | 521 | 100% / 100% | `0.037` | 63.08 (`-3.20`, `0.708`) | 66.9 | 12.9 (`-0.8`, `0.708`) | 0.0% | `-3.44` (`-0.19`, `0.294`) | `+10.90` (`+0.17`, `0.333`) |
| **`topk_evict_sys` (evict `sys` ONLY)** | **519** | **0% / 100%** | `0.070` | **37.94 (`-28.34`, `0.009`)** | **75.9 (`+5.4`)** | **28.6 (`+14.9`, `<0.001`)** | **40.0%** | **`+5.02` (`+8.27`, `<0.001`)** | **`-2.88` (`-13.61`, `<0.001`)** |
| `block_qsa_naive` (unpinned blocks) | 511 | 80% / 89% | `0.065` | 21.17 (`-45.11`, `<0.001`) | 43.7 | 18.8 (`+5.0`, `0.041`) | 0.0% | `+1.28` (`+4.52`, `0.014`) | `+0.80` (`-9.93`, `<0.001`) |
| **`D2[0:20]@30k` ($K=512$, 98.2% pruned):** | | | | | | | | | |
| `dense` | 28,657 | 100% / 100% | `0.000` | 28.68 | 73.1 | 32.3 | 65.0% | `+8.26` | `-10.06` |
| `topk_pin_sys` | 534 | 100% / 100% | **`0.085`** | 25.64 (`-3.04`, `0.161`) | 64.7 | 33.1 (`+0.9`, `0.159`) | **70.0%** | `+8.98` (`+0.72`, `0.220`) | `-10.10` (`-0.03`, `0.965`) |
| **`block_qsa_pin_sys`** | **528** | **100% / 100%** | **`0.216`** | **27.17 (`-1.51`, `0.486`)** | **68.8** | **31.6 (`-0.7`, `0.681`)** | **75.0%** | **`+8.55` (`+0.29`, `0.696`)** | **`-10.61` (`-0.54`, `0.564`)** |
| `topk_evict_sys` | 525 | 0% / 100% | `0.097` | 23.45 (`-5.23`, `0.004`) | 57.0 | 33.9 (`+1.6`, `0.018`) | **80.0%** | `+11.45` (`+3.19`, `<0.001`) | `-13.52` (`-3.46`, `<0.001`) |
| `block_qsa_naive` | 511 | 49% / 63% | `0.429` | 3.89 (`-24.79`, `<0.001`) | 7.1 | 34.9 (`+2.6`, `0.005`) | 30.0% | `+5.69` (`-2.56`, `0.037`) | `-7.83` (`+2.24`, `0.097`) |
| **`D2[20:50]@30k` (Held-Out $N=30$, $K=2048$):** | | | | | | | | | |
| `dense` | 28,675 | 100% / 100% | `0.000` | 18.44 | 58.1 | 32.7 | 73.3% | `+9.36` | `-12.79` |
| `topk_pin_sys` | 2,064 | 100% / 100% | **`0.037`** | 14.47 (`-3.97`, `0.009`) | 52.0 | 33.8 (`+1.1`, `0.419`) | **66.7%** | `+9.04` (`-0.32`, `0.747`) | `-12.15` (`+0.64`, `0.539`) |
| **`block_qsa_pin_sys`** | **2,059** | **100% / 100%** | **`0.105`** | **18.17 (`-0.27`, `0.825`)** | **56.8** | **32.6 (`-0.1`, `1.000`)** | **76.7%** | **`+9.48` (`+0.12`, `0.580`)** | **`-13.12` (`-0.33`, `0.385`)** |
| **`topk_evict_sys`** | **2,057** | **0% / 100%** | `0.051` | **12.59 (`-5.85`, `<0.001`)** | 54.1 | **35.2 (`+2.5`, `0.004`)** | **93.3%** | **`+12.42` (`+3.07`, `0.002`)** | **`-15.76` (`-2.98`, `0.011`)** |
| `block_qsa_naive` | 2,047 | 67% / 79% | `0.181` | 4.85 (`-13.59`, `<0.001`) | 21.6 | 28.8 (`-3.9`, `0.063`) | 26.7% | `+7.98` (`-1.38`, `0.198`) | `-11.58` (`+1.21`, `0.430`) |

Table 8 delivers **three high-impact mechanistic and systems discoveries** that directly bridge our theoretical scaling law to 2026 sparse-attention architectures:
1. **Gumbel Extreme-Value Invariance — Sparse Attention Does *Not* Cure the Cliff:** Even when **98.2% of distractor keys are pruned** at 30k (`28,657 → 528` keys), the Softmax log-partition drops by only **$\Delta\ln Z = 0.085$ (`topk_pin_sys`) to `0.216` (`block_qsa_pin_sys`)**—and just `0.037–0.105` at $K=2048$! Why? Because exponential Softmax mass is concentrated ($>90\%$) in the **extreme upper tail** of the highest-scoring distractor keys whose maximum grows with $L$ regardless of how many low-scoring tail keys are dropped. Consequently, `block_qsa_pin_sys` reproduces the **exact dense cliff** across all five budgets (`1.7k → 30k`: $z_{\text{exact}}$ `+10.90 → +5.02 → +1.48 → -3.28 → -10.61`, `Boil% 0 → 0 → 15 → 35 → 75%`; exact LSE $\gamma=2$ fit **$R^2 = 0.9992$, $L_c = 5{,}773$** vs. dense `0.9964`, $L_c = 5{,}539$; `M_net` $R^2 = 0.9977$), and on held-out `D2[20:50]@30k` ($K=2048$) is statistically indistinguishable from dense (`F1 18.17%` vs. `18.44%`, $p=0.825$; `Boil 76.7%` vs. `73.3%`).
2. **Direct Upstream Causal Proof ($w_{\text{sys}}\!\downarrow \;\Rightarrow\; M_{\text{net}}\!\uparrow \;\Rightarrow\; \text{Verbosity Cliff}$):** Under `topk_evict_sys`—which retains `bos_sink`, `question`, `recent_32`, and all Top-$K$ evidence/distractor keys while masking *only* the short `system` prompt—even at **cliff-free $B = 1{,}700$ tokens**, **`M_net` surges `+8.27` logits ($p < 0.001$)**, **`z_exact` plunges `-13.61` logits ($p < 0.001$)**, `Boil%` jumps **`0% → 40%`**, `Gen Tok` explodes **`+14.9t` ($p < 0.001$)**, and F1 drops **`-28.34pt` ($p = 0.009$)** while `Full Recall` *rises* (`70.5% → 75.9%`)! This exact causal trigger replicates at every budget (`11k`: $\Delta M=+8.12$, `Boil 15%→60%`; held-out `30k`: $\Delta M=+3.07, p=0.002$, pushing `Boil%` to **`93.3%`**)—closing the full two-hop causal chain from upstream system-attention loss (proved here and naturally mirrored by `Gemma-2-9B`'s `W=4,096` sliding window in §5.4) to downstream Late-MLP takeover (proved via bidirectional steering in §6).
3. **Practical Systems Warning for Micro-Block Sparse Attention (QSA/DSA):** Unpinned 4-token mean-pooled compressed indexing (`block_qsa_naive`) blurs `bos_sink` (`63–89%` kept) and `system` (`49–80%` kept) into adjacent text blocks, collapsing F1 by **`-13.6` to `-45.1pt` ($p < 0.001$)** (`30k K=512`: `3.89%` F1, `0.0%` SubHit). **Explicitly pinning the ~15 `bos_sink + system` tokens (`block_qsa_pin_sys`) completely restores dense-level retrieval** (and preserves Chinese multi-token phrase coherence better than token-level `topk_pin_sys`, e.g., `Full Rec 69.8%` vs. `51.8%` at `16k K=2048`), while still requiring Act IV remedies (`tail_schema` or MLP steering) to prevent Late-MLP takeover at long horizons.

---

## 6. Act IV — Bidirectional Zero-Prompt Causal Steering and Sublayer Double Dissociation

### 6.1 Anti-Leakage Causal Steering Protocol

If 70%–90% depth MLP takeover (`L19–L25` in `Qwen2.5-7B`) is the true causal engine—and not merely a downstream correlate—then intervening *solely* on those MLP outputs during decoding (with **zero prompt edits** and **untouched prefill KV caches**) must satisfy both **necessity** (subtracting the drift direction cures 16k/30k drift) and **sufficiency** (adding the drift direction at 512 tokens creates a cliff out of thin air).

To eliminate leakage completely, we compute mean per-layer Step-0 MLP drift vectors strictly on the first 20 items (`0..19`) using **pure `baseline` runs** ($\Delta m_\ell^{\text{len}} = \mathbb{E}[m_\ell^{(L_{\text{long}})} - m_\ell^{(512)}]$, never touching `tail_schema`), plus a fixed-length contrast $\Delta m_\ell^{\text{arm}} = \mathbb{E}[m_\ell^{(L_{\text{long}},\text{base})} - m_\ell^{(L_{\text{long}},\text{tail})}]$ for `D3@30k` where `D3@512` contains 18.8% lexical refusals. All **same-language** steering evaluations run on strictly held-out items (`D2[20:50]` / `D2[20:100]`, `D3[20:60]`); the cross-lingual zero-shot transfer evaluation in §6.4 uses `D3[0:40]`, whose English items are 100% unseen by the Chinese `D2[0:20]` steering vector (though overlapping the `D3[0:20]` range used for same-language English fitting). All sweeps include three mandatory negative controls: (A) **early-layer MLP** (`L3–L9`, testing layer specificity), (B) **same-layer Attention** (`L19–L25 Attn`, testing sublayer specificity), and (C) **norm-matched random directions** in `L19–L25 MLP` (testing directional specificity). We test both additive subtraction ($m_\ell \leftarrow m_\ell - \alpha \Delta m_\ell$) and bias-free positive directional ablation ($m_\ell \leftarrow m_\ell - \alpha \max(0, m_\ell \cdot \hat{u}_\ell)\hat{u}_\ell$).

### 6.2 Forward Cure: Full Held-Out `N=80`, Uncapped `cap256`, and Parametric Hallucination Repair

Table 9 reports forward steering on `Qwen2.5-7B-Instruct` across the **full held-out Chinese set (`D2[20:100]@16k`, $N=80$) under both `cap=36` and uncapped `cap=256`** (replicating and strengthening our initial `D2[20:50]` $N=30$ sweep where `02` achieved `+15.18pt`, $p=0.001$, `SubHit +13.3pt`, `Boiler 0.0%`), alongside English `D3[20:60]@30k` ($N=40$).

**Table 9.** Zero-prompt forward causal steering on `Qwen2.5-7B-Instruct` (strictly held-out sets; paired bootstrap $B=2{,}000$).

| Held-Out Benchmark | Condition (Zero Prompt Change) | F1 (%) | $\Delta$F1 ($p$) | Full Rec (%) | SubHit (%) | Avg Tok | HitCap% | **Boiler%** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chinese `D2[20:100]`** | `00` Unsteered `16k baseline` | 31.85 | 0.0 (—) | 85.2 | 51.2 | 65.25 | 3.8% | **43.8%** |
| @ 16k ($N=80$, **`cap256`**) | `L19–L25 MLP` `-0.5v` (`len_drift`) | 41.55 | **`+9.70` (`<0.001`)** | **88.2 (`+3.0`)** | 51.2 | 50.35 (`-14.9`) | 1.2% | 10.0% |
| | **`L19–L25 MLP` `-1.0v` (`len_drift`)** | **45.28** | **`+13.43` (`<0.001`)** | **86.1 (`+0.9`)** | **51.2 (`0.0`)** | **44.83 (`-20.4`)** | **0.0%** | **`1.2%`** |
| **Chinese `D2[20:100]`** | `00` Unsteered `16k baseline` | 33.14 | 0.0 (—) | 75.1 | 47.5 | 28.99 | 52.5% | **43.8%** |
| @ 16k ($N=80$, `cap=36`) | **`02` `L19–L25 MLP` `-1.0v` (`len_drift`)** | **45.68** | **`+12.54` (`<0.001`)** | **77.4 (`+2.3`)** | **50.0 (`+2.5`)** | **23.54 (`-5.5`)** | 37.5% | **`1.2%`** |
| | **`05` `L19–L25 MLP` pos-ablate ($\alpha=1.5$)** | **40.88** | **`+7.74` (`<0.001`)** | 75.2 (`+0.1`) | **51.2 (`+3.7`)** | 25.25 (`-3.7`) | 41.2% | **`3.8%`** |
| | `06` `L19–L25 MLP` Step-0 only ($\alpha=1.0$) | 39.13 | `+5.99` (`0.006`) | 75.7 (`+0.6`) | 50.0 (`+2.5`) | 26.65 (`-2.3`) | 47.5% | **`1.2%`** |
| | `08` `L19–L25 MLP` `-1.0v` (`arm_drift`) | 40.71 | `+7.57` (`0.004`) | 75.9 (`+0.8`) | 45.0 | 24.24 (`-4.8`) | 33.8% | **`0.0%`** |
| | `09` Control A: Early `L3–L9 MLP` | 32.11 | `-1.03` (`0.565`) | 73.6 | 43.8 | 28.26 | 48.8% | 47.5% |
| | `10` Control B: Late `L19–L25 Attn` | 40.68 | `+7.54` (`<0.001`) | 77.9 | 47.5 (`+0.0`) | 24.56 (`-4.4`) | 33.8% | 11.2% |
| | `11` Control C: Late MLP Random Dir. | 28.35 | **`-4.79` (`0.004`)** | 70.6 | 43.8 | 31.90 (`+2.9`) | **72.5%** | **60.0%** |
| **English `D3[20:60]`** | `00` Unsteered `30k baseline` | 14.26 | 0.0 (—) | 53.5 | 40.0 | 29.02 | 62.5% | **42.5%** |
| @ 30k ($N=40$, `cap=36`) | **`07` `L19–L25 MLP` `-0.5v` (`arm_drift`)** | **18.67** | **`+4.41` (`0.042`)** | — | — | **23.52 (`-5.5`)** | **32.5%** | **`5.0%`** |
| | `06` `L19–L25 MLP` `len_drift` Step-0 only | 16.68 | **`+2.42` (`0.031`)** | — | — | 26.27 (`-2.8`) | 50.0% | **`7.5%`** |
| | `10` Control B: Late `L19–L25 Attn` | 17.70 | `+3.43` (`0.126`) | — | — | **22.62 (`-6.4`)** | **30.0%** | **30.0%** |
| | `09` Early MLP / `11` Random Dir. | 13.06 / 12.69 | `-1.20` / `-1.57` (n.s.) | — | — | 30.1 / 28.7 | 70% / 60% | 47.5% / 42.5% |

Four causal insights follow from Table 9:
1. **Truncation-Free Pareto Dominance Over Prompt Engineering:** Under **uncapped `cap=256`** on all 80 held-out `D2` items, subtracting pure `len_drift` (`-1.0v`) from `L19–L25 MLP` cuts **`-20.43` tokens/answer (`-31.3%`, $p < 0.001$)**, reduces boilerplate **$36\times$ (`43.8% → 1.2%`)**, and boosts **F1 by `+13.43pt` ($p < 0.001$)** while keeping **Full Recall (`86.1%`) *above* the uncapped baseline (`85.2%`)** and **`SubHit` (`51.2%`) untouched**—completely ruling out any `cap=36` truncation artifact and Pareto-dominating `tail_schema` (which drops uncapped `16k` Recall to `67.2%`).
2. **Unifying Verbosity Drift and Parametric-Prior Hallucination:** Inspecting held-out outputs reveals that late-MLP takeover does not merely add boilerplate—it overwrites document evidence with *pretraining priors*. On held-out Item 35, unsteered `7B` hallucinates pretraining world knowledge (`"湛江的总面积是13200平方公里。"`, `SubHit=0`), whereas subtracting `L19–L25 MLP` drift recovers the exact document fact **`"12471平方公里"`** (`F1=1.00, SubHit=1.0`, 7 tokens; additional examples in Appendix E).
3. **1D Linear Subspace & Two-Phase Action:** At $N=80$, bias-free positive directional ablation (`05`) retains `+7.74pt` ($p<0.001$) and achieves the highest `SubHit` (`51.2%`, `+3.7pt`), confirming a 1D linear subspace. Step-0-only steering (`06`) eliminates almost all boilerplate (`43.8% → 1.2%`) and recovers half the F1 gain (`+5.99pt`, $p=0.006$), while continuing through decode tokens doubles the gain to `+12.54pt` ($p<0.001$).
4. **Triple Specificity & English Replication:** Early `L3–L9 MLP` fails (`-1.03pt`, $p=0.565$), random directions *significantly degrade* F1 (`-4.79pt`, $p=0.004$; boilerplate `60.0%`, cap-hits `72.5%`), and late `L19–L25 Attn` yields a weaker `+7.54pt` via length compression (`-4.42t`) with **zero `SubHit` gain (`+0.0pt`)** and $9\times$ more residual boilerplate (`11.2%` vs. `1.2%`). On English `D3@30k`, fixed-length `arm_drift` (`07`, avoiding the 512-token refusal confound) and `step0_only` (`06`) both achieve significant F1 gains (`+4.41pt`, $p=0.042$; `+2.42pt`, $p=0.031$) and slash boilerplate (`42.5% → 5.0%` / `7.5%`; `0.0%` at $\alpha=1.0$).

### 6.3 Bidirectional Sufficiency: Manufacturing a 16k/30k Cliff at 512 Tokens

To prove **causal sufficiency**, we reverse the sign (`+v`) and inject the drift vector into `L19–L25 MLP` at **$L = 512$ tokens**—where there is zero long-context interference—across the full held-out Chinese set (`D2[20:100]`, $N=80$) and English set (`D3[20:60]`, $N=40$; Table 10).

**Table 10.** Bidirectional sufficiency: reverse-injecting `+v` at **$L = 512$ tokens** manufactures a 16k/30k verbosity cliff in both Chinese ($N=80$) and English ($N=40$).

| Reverse Injection at $L=512$ | Chinese `D2[20:100]` ($N=80$): F1 / Tok / **Boil%** | English `D3[20:60]` ($N=40$): F1 / Tok / **Boil%** |
| :--- | :---: | :---: |
| `00` Unsteered 512 Baseline | `66.6%` / `14.2t` / **`2.5%`** | `36.6%` / `11.9t` / **`5.0%`** |
| `01` `L19–L25 MLP` `+0.5v` | `65.3%` (`-1.3pt`) / `14.4t` / `3.8%` | `32.1%` (`-4.5pt`) / `14.1t` / `7.5%` |
| **`02` `L19–L25 MLP` `+1.0v`** | **`57.4%` (`-9.2pt`, $p{<}0.001$)** / **`17.2t`** / **`26.2%`** | `30.7%` (`-5.9pt`) / **`17.6t` ($p{<}0.001$)** / **`25.0%`** |
| **`03` `L19–L25 MLP` `+1.5v`** | **`19.9%` (`-46.8pt`, $p{<}0.001$)** / **`30.0t`** / **`81.2%`** | **`18.5%` (`-18.1pt`, $p{<}0.001$)** / **`28.1t`** / **`82.5%`** |
| `04` Step-0 Only `+1.0v` | `60.8%` (`-5.8pt`, $p{=}0.003$) / `15.9t` / **`26.2%`** | `28.6%` (`-8.0pt`, $p{=}0.009$) / `16.9t` / **`25.0%`** |
| `05` Control A: Early `L3–L9 MLP` | `66.6%` (`-0.04pt`, $p{=}0.929$) / `13.6t` / `1.2%` | `33.8%` (`-2.8pt`, $p{=}0.109$) / `10.4t` / `5.0%` |
| `06` Control B: Late `L19–L25 Attn` | `63.7%` (`-2.9pt`, $p{=}0.141$) / `14.4t` / `6.2%` | `31.0%` (`-5.7pt`, $p{=}0.169$) / **`17.2t` ($p{<}0.001$)** / **`5.0%` (0↑)** |
| `07` Control C: Late MLP Random | `67.9%` (`+1.3pt`, $p{=}0.550$) / `13.5t` / `2.5%` | `36.9%` (`+0.3pt`, $p{=}0.716$) / `9.9t` / `0.0%` |

Reverse injection completes the bidirectional causal closure—and confirms our Equation (4) linearity prediction:
* At `+1.5v`, 512-token outputs collapse into full 16k/30k cliffs: boilerplate explodes **`32.5×` in Chinese (`2.5% → 81.2%`, F1 `-46.8pt`)** and **`16.5×` in English (`5.0% → 82.5%`, F1 `-18.1pt`)**, with cap-hit rates surging to `75%` and `55%` (all $p < 0.001$).
* Boilerplate log-odds scale linearly with steering strength $\alpha \in \{0, 0.5, 1.0, 1.5\}$: **$R^2 = 0.9283$** on Chinese `D2@512` and **$R^2 = 0.9001$** on English `D3@512`, directly confirming the theoretical additive logit shift $\text{logit}(P_{\text{bp}}) = \text{const} + (c_{\text{steer}}/\tau)\alpha$.
* Early MLP (`05`) and Random (`07`) controls produce zero effect in both languages.

### 6.4 Cross-Lingual Zero-Shot Transfer Reveals an Attention vs. MLP Double Dissociation

Applying steering vectors fitted **exclusively on Chinese `D2[0:20]` (`takeover_d2_v2`, zero English items ever seen during fitting)** zero-shot onto English `D3[0:40]@16k` ($N=40$, 480 inferences)—combined with the same-language `D3` controls fitted on `D3[0:20]` and tested strictly on held-out `D3[20:60]` in Tables 9–10—uncovers an unexpected architectural double dissociation (Table 11):

**Table 11.** Cross-lingual double dissociation in `Qwen2.5-7B` `L19–L25`: late Attention controls language-agnostic length, while late MLP controls language-specific boilerplate and parametric priors.

| Sublayer (`L19–L25`) | Chinese `D2` Vector $\to$ Chinese `D2@16k` | Chinese `D2` Vector $\to$ English `D3@16k` (Zero-Shot) | English `D3` Vector $\to$ English `D3@30k` & `512` | Functional Role |
| :--- | :--- | :--- | :--- | :--- |
| **Late Attention** | `-4.13t` ($p=0.004$), F1 `+4.60pt` (n.s.), `SubHit +0.0pt` | **`-4.50t` ($p<0.001$)**, `-21.5%` chars, **best F1 (`+3.21pt`)** | Forward: **`-6.40t` ($p<0.001$)** yet **`30%` Boiler remains**; Reverse@512: **`+5.28t` ($p<0.001$)** with **`0%` Boiler gain (`5%→5%`)** | **Language-agnostic length / brevity valve** |
| **Late MLP** | **`+15.18pt` ($p=0.001$)**, `SubHit +13.3pt`, **Boiler `43%→0%`** | Near-orthogonal (`pos-ablate`: `+0.41pt`; `-1.0v`: `-2.27pt`) | Forward: **`+4.41pt` ($p=0.042$)**, **Boiler `42.5%→5.0%`**; Reverse@512: **Boiler `5%→82.5%`** ($p<0.001$) | **Language-specific boilerplate & prior engine** |

This double dissociation cleanly unifies our mechanistic story: at 70%–90% depth, **Attention routes an abstract, cross-lingual brevity signal** (stretching or compressing response length by $\pm 4.5\text{--}6.4$ tokens across languages without toggling boilerplate openers), whereas **MLPs fire language-specific stylistic templates and parametric priors** once attention signals weaken past the critical length $L_c$.

### 6.5 Single-Layer Pinpoint Cascade (`7B`) and Pre-Registered Cross-Scale Mechanism Boundary (`14B`)

To probe finer circuit structure and cross-scale generality, we performed two targeted follow-ups: (i) individual single-layer steering across `L19..L25` on `Qwen2.5-7B@16k` (`D2[20:50]`, $N=30$, Table 12); and (ii) matched 11-layer band steering across early (`L5–L15`), mid (`L18–L28`), and late (`L33–L43`) depths on 48-layer `Qwen2.5-14B`—starting with an exploratory sweep on `D2[20:50]@30k` ($N=30$) and `512` reverse injection ($N=80$), followed by a **strictly untouched pre-registered confirmatory replication on `D2[50:130]@30k` ($N=80$, 240 inferences; Table 13)** constructed via bit-exact benchmark expansion preserving `D2[0:100]` identically.

**Table 12.** Single-layer pinpoint scan across `L19..L25` on `Qwen2.5-7B@16k` (`D2[20:50]`, $N=30$, $\alpha=1.0$).

| Single Layer (`a=1.0`) | F1 (%) | $\Delta$F1 ($p$) | Full SubHit (%) | $\Delta$Tok ($p$) | **Boiler%** | Specialized Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `00` Unsteered Baseline | 30.50 | 0.00 | 50.0 | 0.00 | 43.3% | — |
| **`L19` alone** | **35.44** | **`+4.94`** (`0.153`) | 53.3 | **`-2.60` (`0.002`)** | 43.3% | Length compression initiator |
| **`L20` alone** | **34.98** | **`+4.48`** (`0.073`) | **`60.0` (`+10.0`!)** | `-1.63` (`0.235`) | 33.3% | Factuality / anti-hallucination hub |
| **`L21` alone** | 32.78 | **`+2.29` (`0.024`)** | 46.7 | `-1.47` (`0.363`) | 33.3% | Cascade amplifier |
| **`L22` alone** | 33.62 | **`+3.12` (`0.023`)** | 50.0 | `-2.03` (`0.215`) | **`16.7%` (-61%!)** | **Primary boilerplate kill-switch** |
| `L23` / `L24` / `L25` alone | 31.97 / 31.43 / 31.71 | `+1.48` / `+0.94` / `+1.22` | 46.7–50.0 | `-0.9` to `-1.3` | 36.7–40.0% | Tail residual |
| **`Combined L19–L25`** | **43.76** | **`+13.26` (`<0.001`)** | **56.7** | **`-6.37` (`<0.001`)** | **`0.0%`** | Additive F1 + threshold boilerplate wipeout |

**Table 13.** Cross-scale depth-specificity audit and **pre-registered confirmatory replication** on 48-layer `Qwen2.5-14B-Instruct` (`D2`, `cap=36`). Top block: exploratory sweep (`D2[20:50]@30k`, $N=30$); middle block: **strictly untouched pre-registered confirmatory set (`D2[50:130]@30k`, $N=80$, $m=2$ doses)**; bottom block: `512` reverse-injection sufficiency audit (`D2[20:100]`, $N=80$).

| Split & 11-Layer Band (`14B`, 48L) | Depth | F1 (%) | $\Delta$F1 ($p_{\text{uncorr.}}$) | Prec (%) | **Full Rec (%)** | SubHit (%) | $\Delta$Tok ($p$) | **Boil%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Exploratory `D2[20:50]@30k` ($N=30$):* | | | | | | | | |
| `00` Unsteered `30k baseline` | — | 34.37 | 0.00 | 24.6 | **80.0** | 46.7 | 0.00 | 0.0% |
| Early `L5–L15` / Late `L33–L43` (`len_drift`, $\alpha=1.0$) | 10–33% / 71–92% | `33.9 / 35.3` | `-0.49 (0.824) / +0.92 (0.437)` | `24.3 / 25.8` | `79.5 / 79.7` | `50.0 / 46.7` | `+0.33 / -0.80` | `0.0%` |
| Mid `L18–L28` (`len_drift`, $\alpha=0.3/0.6$) | 38%–60% | `35.6 / 38.6` | `+1.21 (0.394) / +4.22 (0.145)` | `25.6 / 30.7` | `81.9 / 77.2` | `50.0 / 50.0` | `-0.47 / -1.50` | `0.0%` |
| Mid `L18–L28` (`len_drift`, $\alpha=1.0$) | 38%–60% | 39.48 | `+5.10` (`0.164`) | 31.8 | 74.3 | 50.0 | **`-3.43` (`0.027`)** | 0.0% |
| Mid `L18–L28` (`len_drift`, $\alpha=1.25$)$^*$ | 38%–60% | 44.07 | `+9.70` (`0.025`$^*$) | 37.3 | 76.9 | 53.3 | `-3.00` (`0.066`) | 10.0% |
| Mid `L18–L28` (`len_drift`, $\alpha=1.5/1.75$) | 38%–60% | `42.7 / 38.2` | `+8.28 (0.084) / +3.81 (0.482)` | `36.4 / 31.9` | `74.0 / 67.3` | `50.0 / 46.7` | `-3.47 / -0.77` | `10.0 / 6.7%` |
| Mid `L18–L28` (`arm_tail_schema` / `arm_tail_repeat`) | 38%–60% | `31.0–39.7` | `-3.42` to `+5.35` (all n.s.) | `22.0–33.5` | `67.1–81.5` | `43.3–53.3` | `-1.33` to `+1.83` | `0.0–6.7%` |
| ***Pre-Registered Confirmatory `D2[50:130]@30k` ($N=80$):*** | | | | | | | | |
| **`00` Unsteered `30k baseline`** | — | **44.69** | **0.00** | 39.3 | **74.7** | **41.25** | **0.00** (`23.71t`) | **7.5%** |
| **Mid `L18–L28` (`len_drift`, $\alpha=1.0$)** | **38%–60%** | **45.86** | **`+1.17` (`0.695`, null)** | **41.3 (`+2.0`)** | 69.5 (`-5.2`) | **41.25 (`0.0`)** | **`-2.69` (`0.003`!)** | **`1.2%`** |
| **Mid `L18–L28` (`len_drift`, $\alpha=1.25$)** | **38%–60%** | **42.88** | **`-1.81` (`0.539`, fails repl.)** | 39.1 (`-0.2`) | 68.1 (`-6.6`) | 41.25 (`0.0`) | `+0.34` (`0.785`) | `5.0%` |
| *Reverse Sufficiency `D2[20:100]@512` ($N=80$):* | | | | | | | | |
| Rev @512: Mid `L18–L28` (`len_drift`, $\alpha=-0.25..-1.0$) | 38%–60% | `61.8–62.5` | `+0.12` to `+0.83` (all n.s.) | `64.5–66.3` | `70.9–72.6` | `46.3–50.0` | `-0.93` to `+1.23` | `1.2–3.8%` |
| Rev @512: Late `L33–L43` (`len_drift`, $\alpha=-2.0$) | 71%–92% | 55.34 (vs 61.63) | **`-6.29` (`0.007`)** | 56.9 | 72.0 | 46.3 | **`+1.38` (`0.023`)** | 3.8% |

$^*$Exploratory post-hoc dose ($\alpha=1.25$, Bonferroni $p=0.15$ across 6 mid doses) tested pre-registered on strictly untouched `D2[50:130]` ($N=80$) in the confirmatory block below; at `α=1.0`, length reduction (`-2.69t`, $p=0.003$) survives Bonferroni ($p_{\text{adj}}=0.006$) while F1 gain does not replicate (`+1.17pt`, $p=0.695$; `α=1.25`: `-1.81pt`, $p=0.539$).

Tables 12–13 establish three sharp mechanistic conclusions—including an honest **rank-1 steering boundary** uncovered only by pre-registered replication:
1. **A Specialized 4-Layer Cascade in `7B`:** Rather than a single magic layer, `7B`'s takeover is an additive four-layer cascade (`L19` + `L20` + `L21` + `L22` single-layer gains sum to `+14.83pt` vs. combined `+13.26pt`) with crisp functional division: `L19` initiates length compression (`-2.60t`, $p=0.002$), `L20` drives factuality restoration (`SubHit` $+10.0$pt alone), and **`L22` alone cuts boilerplate openers by 61% (`43.3% → 16.7%`) while significantly raising F1 (`+3.12pt`, $p=0.023$)**.
2. **Pre-Registered Confirmatory Boundary in `14B` — Low-Rank Boilerplate vs. High-Rank Prose-Wrapper Drift:** Although `14B` obeys the identical Regime III scaling law (§5.4), inspecting its `30k` outputs reveals a qualitatively distinct surface mode: minimal `"根据..."` lexical boilerplate (`7.5%` on `D2[50:130]`, `0.0%` on `D2[20:50]`), replaced instead by **question-specific full-sentence rephrasing** (e.g., `"11.3%"` $\to$ `"2018年税收收入增长了11.3%。"`, `"SPARC"` $\to$ `"Sun公司与TI公司合作开发了SPARC微处理器。"`). Our exploratory `N=30` sweep initially suggested a nominally significant mid-layer `L18–L28` F1 recovery (`+9.70pt` at $\alpha=1.25$, uncorrected $p=0.025$). **Crucially, our pre-registered confirmatory replication on strictly untouched `D2[50:130]` ($N=80$) falsifies the rank-1 F1 claim while confirming its length/boilerplate component:** at $\alpha=1.0$, mid-layer `L18–L28` subtraction **significantly shortens outputs (`-2.69t`, $p=0.003$, Bonferroni $p_{\text{adj}}=0.006$)**, trims cap-hits (`28.7% → 22.5%`), and **eliminates boilerplate (`7.5% → 1.2%`)** with zero `SubHit` loss (`41.25% → 41.25%`), **yet fails to produce significant F1 recovery (`+1.17pt`, $p=0.695$)**—and pushing to $\alpha=1.25$ fails completely (`-1.81pt`, $p=0.539$, `Full Rec -6.6pt`). Mechanistically, a **rank-1** mean-difference vector can cleanly excise `7B`'s shared low-rank boilerplate template (`+12.54 / +13.43pt`, $p<0.001$) and `14B`'s small shared length/boilerplate tail (`-2.69t`, $p=0.003$), **but cannot linearly separate `14B`'s high-rank, question-specific subject-verb wrappers from answer content**. This explains why **upstream prompt re-anchoring (`tail_schema`, $+23.9$pt on `14B@30k`, Table 4) outperforms rank-1 activation steering on high-rank prose-wrapper models**: restoring `w_sys` upstream lets every attention head modulate each question's own content-specific conciseness!
3. **Asymmetric Sufficiency on `14B` (Predicted by Theory):** Unlike `7B`'s complete bidirectional switch, **mid-layer `L18–L28` reverse injection at `512` tokens (`N=80`, $\alpha=-0.25..-1.0$) produces zero F1 drop (`+0.12` to `+0.83pt`, all n.s., `Boil% ≤ 3.8%`)**, while high-dose late `L33–L43` reverse injection ($\alpha=-2.0$) causes a modest `-6.29pt` drop ($p=0.007$, `Boil% = 3.8%`). This asymmetry is directly predicted by our §5 theory: `14B` starts at $L=512$ with a substantially larger safety margin ($z_{512} = +14.48$ vs. `7B`'s `+11.05`), keeping unit-scale reverse perturbation well above the $z=0$ crossover.

### 6.6 Cross-Family Regime-II Negative Control (`Meta-Llama-3.1-8B-Instruct`, $N=80$, 1,520 Inferences)

A critical falsifiability test of our causal theory is **Regime specificity**: if our bidirectional steering switch truly targets a Regime-III Late-MLP takeover attractor rather than mechanically fabricating length/conciseness changes in arbitrary models, then applying the **exact same protocol** to a **Regime-II self-healing model (`Meta-Llama-3.1-8B-Instruct`, 32 layers, late band `L22–L29`)** must yield a **double null** in both directions—even at $2\times$ reverse-injection strength ($\alpha = -2.0$).

We executed the complete 19-condition bidirectional steering suite on `Meta-Llama-3.1-8B-Instruct` across the **full held-out `D2[20:100]` split ($N=80$)**—10 forward conditions at `16k` (800 inferences) and 9 reverse conditions at `512` (720 inferences; **1,520 total inferences**, Table 14).

**Table 14.** Cross-family Regime-II bidirectional negative control on `Meta-Llama-3.1-8B-Instruct` (`D2[20:100]`, $N=80$, `cap=36`, late band `L22–L29`, 1,520 inferences), juxtaposed against Regime-III `Qwen2.5-7B` on the identical `D2[20:100]` items.

| Direction & Condition (`D2[20:100]`, $N=80$) | `Llama-3.1-8B` (Regime II, `L22–L29`): F1 [$\Delta$, $p$] | `Llama` Tok [$\Delta$, $p$] | `Llama` **Boil%** | Contrast: `Qwen2.5-7B` (Regime III, `L19–L25`) |
| :--- | :---: | :---: | :---: | :--- |
| **Forward `16k` (`00` Baseline)** | `65.51%` (`0.00`) | `16.40t` (`0.00`) | `1.2%` | `33.14%` F1, `28.99t`, **`43.8%` Boil** |
| Forward `-0.5v` (`L22–L29 MLP`) | `65.63%` (`+0.12`, `0.856`) | `16.32t` (`-0.07`, `0.726`) | `1.2%` | `+7.0`–`+9.7pt` ($p<0.001$) |
| **Forward `-1.0v` (`L22–L29 MLP`)** | **`65.66%` (`+0.15`, `0.725`)** | **`16.73t` (`+0.33`, `0.499`)** | **`1.2%`** | **`+12.54pt` ($p<0.001$), `-5.5t`, `Boil 43.8%→1.2%`** |
| Forward `-1.5v` (`L22–L29 MLP`) | `65.73%` (`+0.22`, `0.736`) | `16.81t` (`+0.41`, `0.430`) | `1.2%` | — |
| Forward `pos-ablate` ($\alpha=1.0 / 1.5$) | `64.42 / 66.65%` (`-1.09 / +1.14`, n.s.) | `16.99 / 16.86t` (n.s.) | `2.5 / 1.2%` | **`+7.74pt` ($p<0.001$), `Boil 3.8%`** |
| Forward `step0_only` ($\alpha=1.0$) | `65.79%` (`+0.28`, `0.471`) | `16.34t` (`-0.06`, `0.698`) | `1.2%` | **`+5.99pt` ($p=0.006$), `Boil 1.2%`** |
| Controls (`Early MLP` / `Late Attn` / `Random`) | `59.08* / 66.79 / 66.51%` (`-6.43 / +1.28 / +1.00`) | `16.89 / 16.48 / 16.26t` (n.s.) | `1.2 / 0.0 / 0.0%` | Random degrades (`-4.79pt`, `Boil 60%`) |
| **Reverse `512` (`00` Baseline)** | `66.82%` (`0.00`) | `16.55t` (`0.00`) | **`0.0%`** | `66.6%` F1, `14.2t`, `2.5%` Boil |
| Reverse `+0.5v` / `+1.0v` (`L22–L29 MLP`) | `66.96 / 66.08%` (`+0.14 / -0.74`, n.s.) | `16.25 / 16.06t` (n.s.) | **`0.0% / 0.0%`** | **`-9.2pt` ($p<0.001$), `Boil 26.2%`** |
| **Reverse `+1.5v` (`L22–L29 MLP`)** | **`67.16%` (`+0.34`, `0.774`)** | **`16.62t` (`+0.07`, `0.920`)** | **`0.0%`** | **`-46.8pt` ($p<0.001$), `+15.8t`, `Boil 81.2%`** |
| **Reverse `+2.0v` (2× dose, `L22–L29 MLP`)** | **`66.51%` (`-0.31`, `0.821`)** | **`16.41t` (`-0.14`, `0.818`)** | **`0.0%`** | *(Already collapsed at `+1.5v`)* |

The contrast in Table 14 is decisive: across all **11 late-MLP steering conditions** on `Llama-3.1-8B` (forward `16k` $\alpha \in [0.5, 1.5]$, ablation, step-0, and reverse `512` up to **$\alpha = -2.0$**), every single F1 and length delta is a dead-flat null ($|\Delta\text{F1}| \le 1.14$pt, all $p > 0.38$; $|\Delta\text{Tok}| \le 0.59$t, all $p > 0.10$; reverse boilerplate strictly **`0.0%`** at every dose!). Meanwhile, consistent with Act II's finding that `Llama-3.1-8B`'s perturbation occurs early (`20–30%` depth) and self-heals in late layers, only early-MLP subtraction (`L3–L10`) perturbs forward F1 mildly (`-6.43pt`, $p=0.042$, `Boil=1.2%`). Thus, our bidirectional causal switch is **strictly Regime-specific**: it activates where a Late-MLP boilerplate attractor exists (Regime III) and remains strictly inert where late layers self-heal (Regime II).

---

## 7. Related Work

**Long-context benchmarks and evaluation confounds.** Prior work documented U-shaped positional sensitivity (Liu et al., 2024) and gaps between nominal and effective context length across LongBench (Bai et al., 2024), $\infty$Bench (Zhang et al., 2024), RULER (Hsieh et al., 2024), BABILong (Kuratov et al., 2024), and NoLiMa (Modarressi et al., 2025). Separately, studies have noted system-prompt privilege erosion (Wallace et al., 2024), format compliance (Zhou et al., 2023), and length bias in LLM judges (Dubois et al., 2024). Our Controlled-Evidence protocol eliminates RAG coverage confounding and demonstrates that output verbosity drift directly inverts extractive Token-F1 cross-family rankings by nearly 40 points.

**RAG chunking and context compression.** Prompt pruning (Jiang et al., 2023), soft-token/KV compression (Ge et al., 2024; Zhang et al., 2024; Cheng et al., 2024; Li et al., 2025), and multi-vector retrieval (Khattab & Zaharia, 2020; Santhanam et al., 2022; Clavié et al., 2024; Weller et al., 2025) optimize context packing. Our $N=269$ preliminary audit complements this line by showing consistent F1 drops under coarse 1,200-character chunks (significant on `D3` reading conversion, $p=0.0376$ uncorrected).

**Mechanistic interpretability, attention sinks, and activation steering.** Residual-stream circuits (Elhage et al., 2021), Logit Lens / Direct Logit Attribution (nostalgebraist, 2020; Geva et al., 2022), MLP key-value memories (Geva et al., 2021), and attention sinks (Xiao et al., 2024) provide the toolkit for dissecting Transformer internals, while representation engineering and directional ablation (Turner et al., 2023; Li et al., 2023; Zou et al., 2023; Arditi et al., 2024) enable linear behavioral interventions. Our work advances this literature in three ways: (i) extending exact additive DLA to 30k-token contexts via hybrid SDPA/Eager tracing; (ii) refuting attention-dilution-only explanations via cross-family residual self-healing (`Llama-3.1-8B`); and (iii) bridging mechanistic interpretability with scaling theory by deriving the empirical Log-Logistic cliff directly from Softmax Log-SNR and MLP amplification gain $\kappa_{\text{mlp}}$.

---

## 8. Discussion, Practical Implications, Limitations, and Scope

### Practical Implications
1. **Evaluation hygiene:** Long-context extractive QA benchmarks reporting Token-F1 must report uncapped Token-Recall, exact `SubHit`, and generated token count alongside F1; otherwise family-specific verbosity drift inverts cross-family leaderboards.
2. **White-box early warning & model auditing:** Because $M_{\text{net}}(L)$ and $z_{\text{exact}}(L)$ turn downward a full budget tier *before* black-box F1 drops (`7.5k` on `7B`; `3.5k` on `Gemma-2-9B`), lightweight TET probes on 20 items can diagnose Regime III susceptibility and estimate $L_{50}$ without sweeping to collapse.
3. **Sparse-attention & sliding-window systems engineering:** Neither Top-$K$ / micro-block QSA sparse pruning nor logit soft-capping eliminates Late-MLP Takeover (because Gumbel upper tails preserve $Z(L)$); worse, **unpinned micro-block indexing (`block_qsa_naive`) or sliding-window eviction (`W=4,096` in `Gemma-2-9B`) actively accelerates the cliff by stripping `system` tokens**. Production sparse/sliding-window architectures should explicitly pin leading `bos_sink + system` tokens *and* pair attention selection with constraint re-anchoring.
4. **Zero-training inference fixes (regime-matched):** For black-box deployment and high-rank prose-wrapper models (`14B`), appending an explicit single-line schema at the user tail (`tail_schema`) recovers $+20$ to $+40$ F1 points and cuts decode latency by $24\%$. For open-weight low-rank boilerplate models (`7B`), subtracting a 1D `L19–L25` MLP vector requires **zero prompt edits**, avoids `tail_schema`'s Recall loss, and simultaneously suppresses pretraining-prior hallucinations.

### Limitations and Scope Boundaries
All findings are bounded to `Qwen2.5-{0.5B..14B}-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `Gemma-2-9B-it` in native BF16 under greedy decoding within 30k tokens (8k for `Gemma-2-9B`) on `D1_novel`, `D2`, and `D3`. Four boundaries merit explicit care:
1. **Hardware and BF16 nondeterminism:** Across GPU architectures (L4, A100, local workstations) and CUDA/SDPA versions, trailing decimal digits of greedy BF16 runs can vary mildly; all conclusions rely on large, bootstrap-verified effects ($+12$ to $+47$pt, $p \le 0.001$).
2. **Exact Softmax exponent $\gamma$ and profile-likelihood identifiability:** Our free-$\gamma$ profile likelihood scan (§5.4) firmly rejects naive linear dilution ($\gamma = 1$) on `z_exact` across all four global-attention models (95% $F_{1,4}$ lower bounds $1.10\text{--}1.45$) and confirms that parsimonious $\gamma = 2$ lies inside all 16/16 95% profile CIs while beating free-$\gamma$ by small-sample $\text{AICc}$. However, because our eight budgets span $512\text{--}30\text{k}$ coarsely across the knee, the upper profile tail remains flat ($\gamma^* \ge 2.95$ on dense global models, rising to a step discontinuity $\gamma^*=8.0$ on `Gemma-2-9B` due to hard sliding-window eviction at `W=4,096`); denser knee sampling on global-attention models remains a useful refinement.
3. **Exploratory surprisal, small `D1` sample, & inference-time sparse approximation:** Offline `0.5B` surprisal stratification (Appendix B) is uncorrected and replicated on `D2` but not `D3`; `D1_novel` has $N=16$ items (partially mitigated via six-budget item-cluster bootstrap); and our §5.5 Top-$K$/QSA probe tests inference-time sparsification on a dense-trained model (`Qwen2.5-7B`) rather than natively sparse-trained weights (partially complemented by natively trained `Gemma-2-9B` sliding-window + soft-capping).
4. **Future multi-benchmark and natively sparse-trained expansion:** While our current study spans 20,822 controlled inferences across seven models from three families (`Qwen2.5`, `Llama-3.1`, `Gemma-2`) and three bilingual datasets (`D1_novel`, `D2`, `D3`), extending white-box tracing and steering to additional long-context tasks (e.g., multi-hop QA, code, summarization), reasoning-distilled checkpoints, and natively sparse-trained 2026 architectures (e.g., MLA+DSA / native QSA checkpoints) remains an exciting next step.

---

## 9. Conclusion

Across **20,822 controlled greedy BF16 inferences** spanning seven models from three independent families (`Qwen2.5`, `Llama-3.1`, `Gemma-2`), we unify the phenomenology, mechanism, mathematical scaling, partition-function robustness, and causal control of long-context QA cliffs. We show that dramatic Token-F1 collapses in `Qwen2.5-7B/14B` and `Gemma-2-9B` reflect intact fact retrieval masked by output verbosity drift rather than reading failure or truncation, inverting cross-family leaderboards against `Qwen2.5-3B` and `Meta-Llama-3.1-8B`. Looking inside the residual stream refutes "attention dilution $\Rightarrow$ drift": `Llama-3.1-8B` dilutes steeply yet self-heals in late layers (keeping net attention-DLA decay $a_{\text{attn}} \approx 0$ and late-MLP boilerplate slope flat), whereas Regime-III models (`Qwen2.5-7B/14B`, `Gemma-2-9B`) suffer coupled attention decay and **Residual-Stream MLP Takeover** ($\kappa_{\text{late}} = 1.33\text{--}2.11$). Retaining the exact Softmax partition constant $Z_0$ alongside this MLP amplification gain derives the empirical flat-top Log-Logistic cliff from first principles ($R^2 = 0.957\text{--}0.984$) and predicts black-box concise rates with zero fitted black-box parameters ($R^2 = 0.912$ on both `Qwen2.5-7B` and `Gemma-2-9B`). Crucially, 960 inference-time sparse-attention probes and `Gemma-2-9B`'s soft-capped sliding-window architecture prove that **neither Top-$K$/micro-block sparse pruning nor logit soft-capping cures the cliff** (Gumbel extreme-value tails preserve $Z(L)$ with LSE $R^2=0.9992$), while system-token eviction (`topk_evict_sys@1.7k` and `Gemma-2` at `W=4,096`) causally triggers immediate `M_net` takeover. Finally, zero-prompt bidirectional steering of `7B`'s `L19–L25` MLPs (resolved into an `L19–L22` cascade) both cures long-context verbosity and parametric hallucinations under `cap=36` and uncapped `cap=256` ($N=80$, $+13.43$pt, $-20.4$t, $p<0.001$) and manufactures an 81%–83% cliff at 512 tokens across Chinese and English, while dissociating late Attention (language-agnostic length valve) from late MLP (language-specific boilerplate/prior engine), proving strict Regime-II nullity on `Llama-3.1-8B` ($N=80$, 1,520 inferences, reverse `Boil=0.0%`), and establishing via pre-registered `N=80` replication on `14B` the exact rank-1 steering boundary separating shared boilerplate templates (`7B`) from high-rank prose wrappers (`14B`).

---

## Acknowledgments

We are grateful to Ashish Vaswani et al. (2017) for *Attention Is All You Need*, whose attention formulation directly inspired our investigation of Softmax dilution and residual-stream dynamics. We thank the Qwen Team for open-sourcing `Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct`, Meta AI for `Meta-Llama-3.1-8B-Instruct`, Google DeepMind for `Gemma-2-9B-it`, and the authors of LongBench, MultiFieldQA, and NarrativeQA. We thank Nantong University and Google Colab for GPU compute resources. The experimental design, core hypotheses, theoretical derivation, data analysis, and conclusions were led by the authors; coding scripts and English manuscript polishing were assisted by AI tools (Google Gemini, StepFun, MiniMax), with all experiments and statistical verifications independently executed and audited on real hardware by the authors.

---

## Planned Figure Blueprint (for LaTeX / Final Camera-Ready)

1. **Figure 1 (Act I Overview):** (a) Four-scale `D2` pure Recall vs. Official F1 (`7B` divergence shaded past 7.5k); (b) `3B` & `7B` flat-top Log-Logistic vs. log-linear retention fits; (c) Cross-family 30k ranking inversion (`Base` vs. `tail_schema` vs. uncapped Recall).
2. **Figure 2 (Act I Contrast):** (a) 2×2-style prompt ablation & `cap256` on `7B` (`D2@30k`, `D3@30k`); (b) Pure reading cliff on anti-prior `D1_novel` (`7B` beats `3B` across 5k–30k, flat output length).
3. **Figure 3 (Act II Three-Regime Anatomy):** 10-bin normalized depth curves comparing `3B` (Regime I), `Llama-3.1-8B` (Regime II U-shaped self-healing), `7B` `baseline` (Regime III 70–90% cliff), and `7B` `tail_schema` (suture) for (a) `resid_cos`, (b) `mlp_cos`, and (c) per-bin `MLP→Boiler` DLA.
4. **Figure 4 (Act III Five-Model Theory Verification — Signature Figure):** Multi-budget (`512..30k`) 5-model, 3-family panel (`Qwen2.5-3B/7B/14B`, `Llama-3.1-8B`, `Gemma-2-9B`): (a) universal `ln w_sys` vs. `ln L` dilution ($R^2=0.867\text{--}0.956$) highlighting `Gemma-2`'s `W=4,096` step; (b) `z_exact(L)` & `M_net(L)` with exact Softmax LSE ($\gamma=2$) fits ($R^2=0.957\text{--}0.984$) showing `Gemma-2` (5.1k), `7B` (11.6k), and `14B` (31.0k) zero-crossings; (c) **Zero-free-parameter** predicted vs. observed black-box concise rates (`7B` $R^2=0.912$, `Gemma-2` $R^2=0.912$).
5. **Figure 5 (Act III Partition-Function Stress Test — Sparse Attention & Upstream Causality):** (a) `block_qsa_pin_sys` vs. `dense` across 5 budgets showing Gumbel extreme-value invariance ($\Delta\ln Z \le 0.22$, LSE $R^2=0.9992$); (b) `topk_evict_sys@1.7k` vs. `Gemma-2@W=4,096` side-by-side natural + interventional proof of $w_{\text{sys}}\!\downarrow \Rightarrow M_{\text{net}}\!\uparrow$; (c) `block_qsa_naive` collapse vs. `block_qsa_pin_sys` recovery across $K=512$ and $K=2048$.
6. **Figure 6 (Act IV Bidirectional Steering, Double Dissociation, & Falsifiability Controls):** (a) Forward cure Pareto frontier (`tail_schema` vs. `L19–L25 MLP` steering vs. 3 negative controls on `D2@16k`, plus Regime-II `Llama-3.1-8B` null bar); (b) 512-token reverse-injection dose-response (`7B` Chinese/English collapse vs. `Llama-3.1-8B` dead-flat `0%` Boil up to `α=-2.0`); (c) 2×2 heatmap of Attn vs. MLP cross-lingual double dissociation and `14B` pre-registered `N=80` rank-1 boundary.

---

## Appendix A. Preliminary Multi-Dataset Granularity and Ordering Audit ($N=269$)

Evaluating `Qwen2.5-3B-Instruct` (BF16; paired with `1.5B` on `D1`) across six chunking/budget arms (`G1_Sent`, `G2_160`, `G3_480`, `G4_Para`, `G5_Coarse1200` at $\sim 1.5\text{--}1.8\text{k}$ tokens, plus `G6_Long3400` at $\sim 3.4\text{k}$ tokens) and three ordering variants (`Order_Asc`, `Order_ByScore`, `Shuffled`):

| Dataset / Model | `G1_Sent` | `G2_160` | `G3_480` | `G4_Para` | `G5_1200` | `G6_3400` | `Shuffled` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D1` `1.5B` ($N=16$) | 8 (66.7) | 9 (72.7) | 9 (72.7) | 9 (66.7) | **6** (55.6) | **6** (50.0) | 11 (83.3) |
| `D1` `3B` ($N=16$) | 10 (83.3) | 10 (81.8) | 9 (72.7) | 9 (66.7) | **5** (44.4) | **11** (83.3) | 11 (91.7) |
| `D2` `3B` ($N=153$) | 57.0 (61.2) | 56.7 (61.7) | 58.4 (62.4) | 56.1 (59.6) | **54.4** (60.4) | 55.5 (59.5) | 53.7 (58.1) |
| `D3` `3B` ($N=100$) | 18.7 (32.3) | 16.1 (31.7) | 15.6 (33.0) | 16.0 (31.9) | **11.6**$^*$ (20.5) | **20.0** (29.6) | 14.8 (33.0) |

$^*$On `D3`, `G5_Coarse1200` is significantly worse than `G4_Para` (bootstrap $p=0.0376$, uncorrected for multiple comparisons; anti-prior subset $p=0.0330$), whereas on `D2` its reading conversion rate (`60.4%`) does not differ significantly from `G4_Para` (`59.6%`, $p=0.416$). On public QA, `G1`–`G4` show no significant pairwise differences ($p=0.13\text{--}0.96$). On `D1` oracle full chapters ($4{,}829$ tokens, $16/16$ coverage), `3B` drops to $8/16$ ($\text{RCR}=50.0\%$, $0/7$ cross-chapter items).

---

## Appendix B. Symmetric Pre-Registered Audit and Exploratory Surprisal Stratification

### B.1 Symmetric Audit of Eleven Pre-Registered Out-of-Sample Targets
Locked prior to executing `3B@24k/30k` and `7B@512–30k`: 3/11 strictly in-band, 3/11 above, 5/11 below—with 3/5 below-band misses (`D2 7B` F1 at `16k/24k/30k`) directly exposing the verbosity divergence analyzed in §3–§6.

| Pre-Registered Target | Locked Interval | Observed Value | Symmetric Audit |
| :--- | :--- | :--- | :--- |
| `D1` `7B` @ 512 | 13–15 (/16) | 12 (/16) | Out-of-band (below) |
| `D1` `7B` @ 5k | 11–13 (/16) | 11 (/16) | **In-band** |
| `D1` `7B` @ 11k | 9–11 (/16) | 9 (/16) | **In-band** |
| `D1` `7B` @ 16k | 8–10 (/16) | 11 (/16) | Out-of-band (above) |
| `D2` `3B` @ 24k (F1 ret.) | 78–86% | 87.4% (Rec. 84.0%) | Out-of-band (above) |
| `D2` `3B` @ 30k (F1 ret.) | 65–78% | 82.2% (Rec. 86.2%) | Out-of-band (above) |
| `D2` `7B` $\text{RCR}_0$ (F1) | 66–72% | 68.6% (at 1.7k) | **In-band** |
| `D2` `7B` @ 16k (F1 ret.) | 94–100% | F1 49.9% (Rec. 102.4%) | Out-of-band (below) |
| `D2` `7B` @ 24k (F1 ret.) | 86–94% | F1 40.1% (Rec. 95.6%) | Out-of-band (below) |
| `D2` `7B` @ 30k (F1 ret.) | 78–88% | F1 36.0% (Rec. 93.8%) | Out-of-band (below) |
| `D3` `7B` $\text{RCR}_0$ (F1) | 36–43% | 31.7% (37.8% excl. 15/80 refusals) | Out-of-band (below) |

### B.2 Exploratory Offline Surprisal Stratification
Computing frozen `Qwen2.5-0.5B` top-20% token negative log-likelihood (`top20_surprisal`, $I$) on locked evidence paragraphs separates `D2` short-window tertiles (`Low-I` $n=34$ vs. `High-I` $n=33$) in 3/4 scales (`0.5B`: $-17.4$pt, $p=0.023$; `1.5B`: $-26.5$pt, $p=0.0025$; `7B`: $-18.7$pt, $p=0.0175$; `3B`: $-9.5$pt, $p=0.153$) and widens on drift-free `3B` at 30k (`60.4%` vs. `43.7%`, $+16.7$pt, $p=0.017$, uncorrected), but shows no separation on `D3` ($p > 0.30$).

---

## Appendix C. Full 11-Budget Sweep Tables and Exact Prompt / Scoring Specification

### C.1 Complete 11-Budget Behavioral Sweep (`512`–`30,000` Tokens)

| Dataset | Model | 512 | 1k | 1.7k | 2.5k | 3.5k | 5k | 7.5k | 11k | 16k | 24k | 30k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D1_novel` | `0.5B` | 31.2 | 31.2 | 31.2 | 31.2 | 25.0 | 25.0 | 25.0 | 12.5 | — | — | — |
| | `1.5B` | 62.5 | 62.5 | 62.5 | 62.5 | 43.8 | 37.5 | 37.5 | 37.5 | — | — | — |
| | `3B` | 81.2 | 68.8 | 68.8 | 56.2 | 62.5 | 50.0 | 43.8 | 37.5 | 50.0 | 56.2 | 50.0 |
| | `7B` | 75.0 | 75.0 | 75.0 | 81.2 | 68.8 | 68.8 | 68.8 | 56.2 | 68.8 | 62.5 | 62.5 |
| `D2_zh` | `0.5B` (F1) | 53.7 | 45.3 | 37.8 | 34.9 | 32.3 | 25.5 | 27.6 | 23.3 | — | — | — |
| | `1.5B` (F1) | 62.4 | 63.4 | 64.1 | 64.1 | 63.4 | 60.0 | 60.8 | 54.1 | — | — | — |
| | `3B` (F1) | 62.3 | 63.6 | 63.5 | 63.1 | 61.6 | 63.1 | 61.1 | 61.4 | 57.7 | 55.6 | 52.3 |
| | `7B` (F1) | 65.4 | 66.4 | 68.6 | 65.6 | 66.2 | 64.6 | 60.0 | 45.3 | 34.2 | 27.5 | 24.7 |
| | `7B` (Rec.) | 68.3 | 71.7 | 72.7 | 70.0 | 69.5 | 72.8 | 73.2 | 75.2 | 74.4 | 69.5 | 68.2 |
| `D3_en` | `0.5B` (F1) | 22.2 | 15.8 | 15.9 | 15.3 | 18.1 | 11.6 | 12.5 | 6.9 | — | — | — |
| | `1.5B` (F1) | 31.2 | 26.0 | 24.4 | 21.2 | 21.6 | 19.5 | 23.3 | 19.0 | — | — | — |
| | `3B` (F1) | 31.1 | 29.9 | 27.7 | 27.8 | 28.2 | 30.4 | 30.7 | 30.4 | 30.0 | 28.0 | 29.6 |
| | `7B` (F1) | 31.7 | 25.0 | 27.9 | 27.9 | 29.7 | 29.2 | 34.0 | 27.8 | 25.2 | 16.6 | 16.1 |

### C.2 Prompt Templates, BM25 Ranking, and Refusal Audit
All runs use official chat templates (`add_generation_prompt=True`), joining paragraphs with `"\n\n---\n\n"` in ascending offset order. Exact templates (`baseline`, `sys_schema`, `tail_repeat`, `tail_schema`), Okapi BM25 tokenization (Chinese unigrams + double-weighted bigrams/trigrams; English alphanumerics excluding 42 stopwords), LongBench first-line prefix-stripping F1 (`jieba` for Chinese; lowercase/article/punctuation normalization for English), and the 13-phrase `D3` refusal regex match our public repository verbatim.

---

## Appendix D. Full-Tensor Micro-Circuit Case Study (`Qwen2.5-0.5B-Instruct`, 24 Layers)

Tracing 24 full-tensor trajectories (361 decode steps) on `Qwen2.5-0.5B-Instruct` uncovers the microscopic building blocks of Regime III takeover:
1. **Four Specialist Head Clusters:** (i) Dedicated BOS-sink heads (`L11H13`: `100.0%` across all 361 steps; `L11H07`: `99.9%`; `L09H07`: `99.3%`); (ii) evidence-retrieval heads (`L16H03`: `85.3%`, `L16H07`: `80.4%`, `L16H09`: `76.3%`, diluting from `43.0%` at 512 to `10.7%` at 11k); (iii) movable instruction heads (`L05H08`, `L10H11`) that shift from `system` (`58%–82%` at 512) to `tail_instr` (`65%–94%` under 11k `tail_schema`); and (iv) an EOS stop circuit (`L21 Attn +1.35 → L22 MLP +2.87 → L23 MLP +16.73 logits`).
2. **Persistent Giant Neurons:** Four neurons fire persistently across decode steps (e.g., `L21 #2930` active `98.1%`, mean `-10.87`; `L23 #2641` mean `+31.68`, peak `+79.00`).
3. **Single-Item Step-0 Takeover Trace (`2.94%` Qingdao Growth Rate):** At `512 baseline`, `L16` focuses `49.5%` on evidence and late attention outputs `'2'` ($p=97.2\%$). At `11k baseline`, `system` attention drops 82%, `L16` retreats to BOS sink (`64.4%`), and **`L19 MLP` injects `+7.06 logits`** to lock Step 0 onto `"根据"`. Under `11k tail_schema`, `L10H11` locks onto `tail_instr` (`94.1%`), `L16` wakes up ($16\times$ evidence rebound), and `L21 Attn (+12.28 logits)` reclaims the residual stream.

---

## Appendix E. Eight-Budget White-Box Trajectories and Qualitative Steering Examples

### E.1 `Qwen2.5-7B` vs. `Qwen2.5-14B` Eight-Budget White-Box Trajectory (`D2`, $N=20$)

| Budget $L$ | `7B` `A_net` | `7B` `M_net` | **`7B` `z_exact`** | `7B` Boil% | `7B` F1 / Rec | `14B` `A_net` | `14B` `M_net` | **`14B` `z_exact`** | `14B` Boil% | `14B` F1 / Rec |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `+6.46` | `-4.57` | `+11.05` | `5%` | `61.1 / 61.2` | `+7.25` | `-7.24` | `+14.48` | `5%` | `69.8 / 69.9` |
| `1,024` | `+6.92` | `-4.28` | `+11.18` | `5%` | `63.0 / 63.1` | `+6.91` | `-6.55` | `+13.46` | `5%` | `66.8 / 69.3` |
| `1,700` | `+7.62` | `-4.84` | `+12.46` | `0%` | `66.4 / 69.1` | `+8.51` | `-6.94` | `+15.44` | `0%` | `69.5 / 75.6` |
| `3,500` | `+7.29` | `-3.74` | `+11.00` | `0%` | `66.2 / 70.2` | `+8.48` | `-5.96` | `+14.43` | `0%` | `69.7 / 79.8` |
| `7,500` | `+6.22` | `-1.00` | `+7.18` | `0%` | `63.9 / 72.1` | `+7.75` | `-7.13` | `+14.88` | `0%` | `62.1 / 80.1` |
| **`11,000`** | `+3.68` | `+2.98` | **`+0.68`** | **`20%`** | `53.9 / 76.7` | `+7.06` | `-3.81` | `+10.89` | `0%` | `49.0 / 81.9` |
| `16,000` | `+0.44` | `+7.93` | `-7.52` | `40%` | `39.1 / 77.8` | `+6.39` | `-3.34` | `+9.73` | `0%` | `54.6 / 81.8` |
| **`30,000`** | `-2.36` | `+12.09` | `-14.47` | `90%` | `28.2 / 78.2` | `+1.57` | **`+0.94`** | **`+0.62`** | **`10%`** | `38.3 / 74.7` |

### E.2 `Gemma-2-9B-it` Seven-Budget White-Box Trajectory (`D2`, $N=20$, Native 8k Window)

| Budget $L$ | Mean Tok | `sys_attn%` | `A_net` (pre) | `M_net` (pre) | `A-M` (pre) | **`z_exact` (post)** | Gen Tok | **Boil%** | **F1 / Full Rec / SubHit (%)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `570` | `4.87%` | `+6.95` | `-1.45` | `+8.39` | `+8.38` | `13.5` | `5%` | `67.5 / 66.9 / 50.0` |
| `1,024` | `1,128` | `4.18%` | `+7.06` | `-1.52` | `+8.58` | `+8.36` | `13.8` | `5%` | `64.2 / 63.2 / 45.0` |
| `1,700` | `1,858` | `3.38%` | `+8.59` | `-1.23` | `+9.81` | `+9.08` | `13.0` | `0%` | `70.3 / 68.6 / 45.0` |
| `2,500` | `2,731` | `2.56%` | `+7.31` | `-0.83` | `+8.14` | `+7.90` | `12.7` | `0%` | `67.7 / 65.6 / 45.0` |
| `3,500` | `3,824` | `1.95%` | `+4.93` | **`+1.07`** | `+3.85` | `+5.62` | `15.5` | `0%` | `62.4 / 70.4 / 50.0` |
| **`5,000`** *(>4096)* | **`5,376`** | **`0.80%`** | **`-1.97`** | **`+6.46`** | **`-8.43`** | **`-1.89`** | **`24.1`** | **`15%`** | **`48.7 / 81.6 / 60.0`** |
| **`7,500`** | **`7,959`** | **`0.60%`** | **`-5.10`** | **`+10.73`** | **`-15.83`** | **`-6.71`** | **`27.5`** | **`75%`** | **`32.3 / 63.2 / 35.0`** |

### E.3 Qualitative Zero-Prompt Steering Examples (`Qwen2.5-7B`, Held-Out `D2[20:50]@16k`)
* **Item 35 (Parametric Hallucination $\to$ Exact Document Fact):** Unsteered `00`: *"湛江的总面积是13200平方公里。"* (wrong pretraining prior, `SubHit=0`) $\to$ Steered `02` (`L19–L25 MLP -1.0v`): **`"12471平方公里"`** (`F1=1.00`, `SubHit=1.0`, 7 tokens).
* **Item 33 (Boilerplate Removal):** Unsteered `00`: *"根据材料中的信息，2013年全市新增城镇就业3.2万人。"* (`F1=0.27`) $\to$ Steered `02`: **`"3.2万人"`** (`F1=1.00`).
* **Item 40 (Truncation-Free Compression):** Unsteered `00`: *"根据材料中的信息...具体原文是：..."* (`34` tok) $\to$ Steered `02`: **`"增长13%"`** (`5` tok).
* **Item 21 (Cap-Hit Rescue):** Unsteered `00`: hit 36-token ceiling (`F1=0.47`) $\to$ Steered `02`: **`"文婧是文太极与佰夷族族长的女儿。"`** (`F1=0.95`).

---

## Core References

- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). Refusal in language models is mediated by a single direction. *NeurIPS*.
- Bai, Y., et al. (2024). LongBench: A bilingual, multitask benchmark for long context understanding. *ACL*.
- Dubey, A., et al. (2024). The Llama 3 herd of models. *arXiv:2407.21783*.
- Dubois, Y., Galambosi, B., Liang, P., & Hashimoto, T. B. (2024). Length-controlled AlpacaEval. *arXiv:2404.04475*.
- Elhage, N., et al. (2021). A mathematical framework for Transformer circuits. *Transformer Circuits Thread*.
- Gemma Team (2024). Gemma 2: Improving open language models at a practical size. *arXiv:2408.00118*.
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). Transformer feed-forward layers are key-value memories. *EMNLP*.
- Geva, M., Caciularu, A., Wang, K. R., & Goldberg, Y. (2022). Transformer feed-forward layers build predictions by promoting concepts in the vocabulary space. *EMNLP*.
- Hsieh, C.-P., et al. (2024). RULER: What's the real context size of your long-context language models? *COLM*.
- Kočiský, T., et al. (2018). The NarrativeQA reading comprehension challenge. *TACL*.
- Kuratov, Y., et al. (2024). BABILong: Testing the limits of LLMs with long context reasoning-in-a-haystack. *NeurIPS*.
- Li, K., Patel, O., Viégas, F., Pfister, H., & Wattenberg, M. (2023). Inference-time intervention: Eliciting truthful answers from a language model. *NeurIPS*.
- Liu, N. F., et al. (2024). Lost in the middle: How language models use long contexts. *TACL*.
- Modarressi, A., et al. (2025). NoLiMa: Long-context evaluation beyond literal matching. *arXiv:2502.05167*.
- nostalgebraist (2020). Interpreting GPT: The logit lens. *LessWrong*.
- Peng, B., et al. (2024). YaRN: Efficient context window extension of large language models. *ICLR*.
- Qwen Team (2024). Qwen2.5 Technical Report. *arXiv:2412.15115*.
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *FnTIR*.
- Su, J., et al. (2024). RoFormer: Enhanced Transformer with rotary position embedding. *Neurocomputing*.
- Turner, A. M., et al. (2023). Activation addition: Steering language models without optimization. *arXiv:2308.10248*.
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*.
- Wallace, E., et al. (2024). The instruction hierarchy: Training LLMs to prioritize privileged instructions. *arXiv:2404.13208*.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient streaming language models with attention sinks. *ICLR*.
- Zou, A., et al. (2023). Representation engineering: A top-down approach to AI transparency. *arXiv:2310.01405*.
