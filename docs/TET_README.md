# Track-Every-Token (TET) v2.0 — 残差流接管与跨模型白盒剖析系统

**核心科学问题**：注意力随上下文拉长被稀释是所有模型的普遍规律；但**注意力被稀释之后，究竟是谁接管了残差流（Attention 检索拷贝 vs. MLP 客套话先验）？为什么 `Qwen2.5-7B/14B` 会发生剧烈冗长漂移，而 `Qwen2.5-3B` 与 `Llama-3.1-8B` 却能保持稳定？**

## v2.0 核心升级（专为跨模型对比 `0.5B / 3B / 7B / Llama-3.1-8B / 14B` 优化）

1. **速度与显存升级（Hybrid SDPA Prefill → Eager Step-0/Decode）**：
   - 自动检测 `transformers >= 4.48` 的动态切换能力：长上下文预填充 `[0 : T-1]` 使用 **SDPA（FlashAttention）** 且关闭 hooks、`logits_to_keep=1`（提速 5–10×、零 $O(T^2)$ 显存，30k 上下文轻松跑 7B/Llama-8B/14B）；
   - 到最后一个输入 token（Step 0）与后续所有 Decode 步（`q_len=1`）瞬间切回 Eager Attention，保留 **100% 精确的 `(L, H, T_ctx)` 全头注意力**（老版本 `transformers` 自动回退到分块 Eager，零报错）。
2. **存储减负 5,000×（全新默认档 `--profile takeover`）**：
   - 单条 11k–30k 轨迹体积从 v1 的 **1.5 GB 降至 ~200–400 KB**：只存 `meta.json`、`steps.jsonl` 和轻量 `takeover_probe.safetensors`（含 Step-0 残差/子层向量 + 全步 Head×语义区矩阵），**扫完 20 题 × 4 个模型整体打包不到 10 MB**，200 KB/s 带宽 1 分钟内传完！
3. **专为“谁接管了残差流”设计的 5 项白盒核心指标**：
   - **5 目标精确加法对比 DLA**：每层每步拆解 `Attn` 与 `MLP` 对 `chosen`、`runner_up`（Top1−Top2 胜负差）、`eos`（自动识别 Qwen `<|im_end|>` 与 Llama `<|eot_id|>`）、`gold_tok0`（真实答案首词）、`boiler_top`（中/英客套话词库最高 logit 词）的精确推力；
   - **MLP 接管指数（`mlp_takeover_index`）** 与 **后 40% 深层 `late_mlp_boiler` vs `late_attn_gold`**；
   - **Attention–MLP 拔河余弦（`attn_mlp_cos = cos(a_l, m_l)`）**：直接测量 MLP 是在配合 Attention（>0）还是在对抗/覆盖 Attention（<0）；
   - **10 分位归一化深度曲线（`depth_bins_10`）**：自动把 `24L / 28L / 32L / 36L / 48L` 不同层数的模型对齐到同一条 `0% → 100%` 深度坐标轴；
   - **Step-0 短窗 vs 长窗残差分叉曲线（`analyze_takeover.py`）**：利用 `takeover_probe.safetensors` 直接计算同题 `512` vs `11k/30k` 在 10 个深度上的 $\cos(h_\ell^{(512)}, h_\ell^{(\text{long})})$，精准定位残差流分叉层！

---

## Ubuntu 服务器一键跨模型对比命令

把整个 `track_every_token/` 目录更新上传到服务器 `/media/a/AI/track_every_token/`，在 `(p3_exp)` 环境下：

### 1. 先用 0.5B / 3B / 7B 扫 D2 前 20 题（`512` vs `11000` × `baseline` vs `tail_schema`）
```bash
source /media/a/AI/exp_p3_granularity/env.sh
cd /media/a/AI/track_every_token

for M in Qwen2.5-0.5B-Instruct Qwen2.5-3B-Instruct Qwen2.5-7B-Instruct; do
  python run_tet_05b.py bench \
    --model_path /media/a/AI/exp_p3_granularity/models/$M \
    --bench_json /media/a/AI/exp_p3_granularity/data/cliff_bench.json \
    --out_dir /media/a/AI/tet_traces/takeover_d2/$M \
    --dataset D2_multifieldqa_zh \
    --max_items 20 \
    --budgets 512 11000 \
    --arms baseline tail_schema \
    --profile takeover --resume
done
```
> 若服务器上也放了 `Meta-Llama-3.1-8B-Instruct` 或 `Qwen2.5-14B-Instruct`，直接加进上面循环的 `M` 列表即可，脚本原生兼容 Llama-3.1 聊天模板与 `<|eot_id|>`！

### 2. 在服务器上原地跑跨模型残差接管 + 分叉汇总（3 秒出几十 KB 总表）
```bash
python analyze_takeover.py /media/a/AI/tet_traces/takeover_d2 \
  --short_budget 512 \
  --out_json /media/a/AI/tet_traces/takeover_d2/takeover_summary.json
```

### 3. 传回本地分析（只要传几十 KB 的 `takeover_summary.json`，或 ~5 MB 压缩包）
```bash
cd /media/a/AI/tet_traces
tar --exclude='tensors.*' --exclude='trace_viewer.html' -cJf takeover_d2_all.tar.xz takeover_d2
ls -lh takeover_d2_all.tar.xz
```
