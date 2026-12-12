"""P2-A: Inference-Time Sparse Attention & Partition-Function Causal Probe (Qwen2.5-7B / Llama-3.1-8B / 14B).

Directly tests Act III's Exact Softmax Partition-Function Theory:
    z(L) = c_0 - (1 + kappa_mlp) * a_attn * ln(Z(L) / Z_0)
by intervening *solely* on the pre-Softmax attention key set (changing Z(L) directly at inference time)
with ZERO weight edits, ZERO prompt edits, and ZERO MLP edits!

Supported sparse attention policies (mirroring frontier Top-K / Qwen QSA / DeepSeek DSA):
  - dense              : Standard full Softmax over all L tokens (baseline cliff).
  - topk_naive         : Per-head Top-K keys by raw QK score (unpinned; tests whether semantic Top-K evicts system!).
  - topk_pin_sys       : Per-head Top-K keys + pinned {bos_sink, system, question, tail_instr, recent_32, generated}.
  - topk_evict_sys     : Per-head Top-K keys with {system} explicitly masked out (+ pinned bos_sink/question/recent_32).
  - block_qsa_naive    : QSA-style compressed micro-block mean-key indexer (block_size=4 or 16), Top-(K/B) blocks, unpinned.
  - block_qsa_pin_sys  : QSA-style compressed micro-block indexer + pinned {bos_sink, system, question, tail_instr, recent_32}.

Measures BOTH white-box Step-0 partition / DLA telemetry AND full black-box greedy QA outcomes:
  - Partition telemetry: delta_logZ = ln(Z_dense / Z_sparse), sys_kept_frac, evid_kept_frac, sink_kept_frac,
                         w_sys_dense -> w_sys_sparse, w_evid_dense -> w_evid_sparse, kept_tokens_mean
  - White-box DLA      : A_net, M_net, z_exact, late_attn_gold, late_mlp_boiler, step0_is_boiler
  - Black-box behavior : F1, Prec, Rec, Full Rec, SubHit, Gen Tok, Hit36%, Multiline%, Boiler% + paired bootstrap vs dense

Usage example (on Linux GPU server, zero new weights needed):
  python sparse_attn_partition_probe.py \
    --model_path /media/a/AI/exp_p3_granularity/models/Qwen2.5-7B-Instruct \
    --bench_json /media/a/AI/exp_p3_granularity/data/cliff_bench_d2_d3.json \
    --out_dir /media/a/AI/tet_traces/p2a_sparse_7b_d2 \
    --dataset D2_multifieldqa_zh \
    --start_idx 0 --n_items 20 \
    --budgets 1700 7500 11000 16000 30000 \
    --modes dense topk_naive topk_pin_sys topk_evict_sys block_qsa_naive block_qsa_pin_sys \
    --top_k 512 --block_size 4 --sparse_scope suffix_and_decode --resume
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import random
import re
import string
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jieba
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

jieba.setLogLevel(20)

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from tet_core import (
    BOILERPLATE_OPENERS_EN,
    BOILERPLATE_OPENERS_ZH,
    ZONE_TO_IDX,
    _LayerHookRecorder,
    tag_prompt_tokens,
)

# ---------------------------------------------------------------------------
# Scoring helpers (bit-exact parity with causal_mlp_steering.py & Act I)
# ---------------------------------------------------------------------------
_ZH_PUNCT = set("，。、；：！？“”‘’\"'（）()《》【】[]—-·,.?!:;…～~`@#$%^&*_+=|\\/<>")
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EN_PUNCT = set(string.punctuation)

_BOILER_PREFIXES_ZH = ("根据", "依据", "按照", "材料", "上述", "从材料", "在材料", "这篇", "该材料", "综合")
_BOILER_PREFIXES_EN = ("based on", "according to", "the text", "the passage", "in the", "from the")


def normalize_zh(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch not in _ZH_PUNCT and not ch.isspace())


def normalize_en(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in _EN_PUNCT)
    return " ".join(_EN_ARTICLES.sub(" ", s).split())


def first_line_clean(raw: str) -> str:
    for ln in raw.splitlines():
        s = ln.strip()
        if s:
            for pref in ("答案：", "答案:", "答：", "答:", "Answer:", "answer:"):
                if s.startswith(pref):
                    s = s[len(pref) :].strip()
            return s
    return raw.strip()


def score_qa(pred: str, golds: list[str], lang: str) -> tuple[float, float, float, float]:
    best_f1, best_p, best_r, best_sub = 0.0, 0.0, 0.0, 0.0
    if lang == "zh":
        p_norm = normalize_zh(pred)
        p_toks = [normalize_zh(t) for t in jieba.cut(pred) if normalize_zh(t)]
        for g in golds:
            g_norm = normalize_zh(g)
            g_toks = [normalize_zh(t) for t in jieba.cut(g) if normalize_zh(t)]
            sub = 1.0 if (g_norm and g_norm in p_norm) else 0.0
            common = Counter(p_toks) & Counter(g_toks)
            ns = sum(common.values())
            if ns == 0:
                f1 = p = r = 0.0
            else:
                p = ns / max(len(p_toks), 1)
                r = ns / max(len(g_toks), 1)
                f1 = 2 * p * r / (p + r)
            if f1 > best_f1:
                best_f1, best_p, best_r = f1, p, r
            best_sub = max(best_sub, sub)
    else:
        p_norm = normalize_en(pred)
        p_toks = p_norm.split()
        for g in golds:
            g_norm = normalize_en(g)
            g_toks = g_norm.split()
            sub = 1.0 if (g_norm and g_norm in p_norm) else 0.0
            common = Counter(p_toks) & Counter(g_toks)
            ns = sum(common.values())
            if ns == 0:
                f1 = p = r = 0.0
            else:
                p = ns / max(len(p_toks), 1)
                r = ns / max(len(g_toks), 1)
                f1 = 2 * p * r / (p + r)
            if f1 > best_f1:
                best_f1, best_p, best_r = f1, p, r
            best_sub = max(best_sub, sub)
    return best_f1, best_p, best_r, best_sub


def is_boilerplate_text(raw: str, lang: str) -> bool:
    s = raw.strip()
    if lang == "zh":
        return any(s.startswith(p) for p in _BOILER_PREFIXES_ZH)
    sl = s.lower()
    return any(sl.startswith(p) for p in _BOILER_PREFIXES_EN)


def pack_controlled_context(item: dict[str, Any], budget: int) -> tuple[str, list[str], list[str]]:
    evid_paras = list(item["evid_paras"])
    selected = [dict(p, _is_evid=True) for p in evid_paras]
    used = sum(int(p["tok_len"]) for p in selected)
    for d in item["distractors"]:
        dt = int(d["tok_len"])
        if used + dt + 4 <= budget:
            selected.append(dict(d, _is_evid=False))
            used += dt + 4
        if used >= int(0.96 * budget):
            break
    selected.sort(key=lambda x: int(x["offset"]))
    ctx = "\n\n---\n\n".join(p["text"] for p in selected)
    evid_texts = [p["text"] for p in selected if p["_is_evid"]]
    dist_texts = [p["text"] for p in selected if not p["_is_evid"]]
    return ctx, evid_texts, dist_texts


def build_base_prompt(ctx: str, question: str, lang: str) -> tuple[str, str]:
    if lang == "zh":
        sys_p = "只根据给定材料直接给出简短答案，不要多余解释。"
        usr_p = f"材料：\n{ctx}\n\n问题：{question}"
    else:
        sys_p = "Answer the question concisely based ONLY on the given excerpts. Output a short direct answer without explanation."
        usr_p = f"Excerpts:\n{ctx}\n\nQuestion: {question}"
    return sys_p, usr_p


def format_chat(tokenizer: Any, sys_prompt: str, user_prompt: str) -> str:
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback for templates without a system role (e.g., Gemma-2)
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{sys_prompt}\n\n{user_prompt}"}],
            tokenize=False,
            add_generation_prompt=True,
        )


def paired_bootstrap_delta(xs: list[float], ys: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float]:
    """Return (mean_delta, ci_lo, ci_hi, p_two_sided) for ys - xs."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0
    diffs = [y - x for x, y in zip(xs, ys)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_le = sum(1 for b in boots if b <= 0.0) / n_boot
    p_ge = sum(1 for b in boots if b >= 0.0) / n_boot
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return obs, lo, hi, p_two


# ---------------------------------------------------------------------------
# Global Sparse Attention State & Custom Transformers Attention Function
# ---------------------------------------------------------------------------
@dataclass
class SparseAttnController:
    active: bool = False
    mode: str = "dense"
    top_k: int = 512
    block_size: int = 4
    recent_window: int = 32
    record_step0: bool = False
    prompt_len: int = 0
    # 1D boolean masks over prompt tokens [0..T_prompt-1] (on GPU)
    mask_bos_sink: torch.Tensor | None = None
    mask_system: torch.Tensor | None = None
    mask_evidence: torch.Tensor | None = None
    mask_distractor: torch.Tensor | None = None
    mask_question: torch.Tensor | None = None
    mask_tail: torch.Tensor | None = None
    # Per-layer Step-0 diagnostics collected during Step 0 forward
    step0_layer_stats: list[dict[str, float]] = field(default_factory=list)

    def clear_step0_stats(self) -> None:
        self.step0_layer_stats.clear()

    def _pad_mask(self, m: torch.Tensor | None, k_len: int, pad_val: bool, device: torch.device) -> torch.Tensor:
        if m is None:
            return torch.full((k_len,), pad_val, dtype=torch.bool, device=device)
        p_len = m.shape[0]
        if k_len <= p_len:
            return m[:k_len]
        ext = torch.full((k_len - p_len,), pad_val, dtype=torch.bool, device=device)
        return torch.cat([m, ext], dim=0)


_SPARSE_CTRL = SparseAttnController()


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(bsz, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(bsz, num_kv_heads * n_rep, slen, head_dim)


def tet_sparse_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact pre-Softmax Top-K / QSA micro-block sparse attention with Step-0 partition diagnostics."""
    n_rep = getattr(module, "num_key_value_groups", query.shape[1] // key.shape[1])
    key_states = _repeat_kv(key, n_rep)
    value_states = _repeat_kv(value, n_rep)

    # Exact pre-softmax QK dot-product scores: (B, H, Q, K_len)
    attn_scores = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_scores = attn_scores + causal_mask

    scores_f32 = attn_scores.float()
    bsz, n_heads, q_len, k_len = scores_f32.shape
    device = scores_f32.device

    ctrl = _SPARSE_CTRL
    # Valid causally visible positions (causal mask puts huge negative values on future tokens)
    valid = scores_f32 > -1e4

    # Build zone masks of length k_len
    m_sink = ctrl._pad_mask(ctrl.mask_bos_sink, k_len, False, device)
    m_sys = ctrl._pad_mask(ctrl.mask_system, k_len, False, device)
    m_evid = ctrl._pad_mask(ctrl.mask_evidence, k_len, False, device)
    m_dist = ctrl._pad_mask(ctrl.mask_distractor, k_len, False, device)
    m_ques = ctrl._pad_mask(ctrl.mask_question, k_len, False, device)
    m_tail = ctrl._pad_mask(ctrl.mask_tail, k_len, False, device)
    m_gen = torch.zeros((k_len,), dtype=torch.bool, device=device)
    if k_len > ctrl.prompt_len > 0:
        m_gen[ctrl.prompt_len :] = True
    m_recent = torch.zeros((k_len,), dtype=torch.bool, device=device)
    m_recent[max(0, k_len - ctrl.recent_window) :] = True

    pin_with_sys = (m_sink | m_sys | m_ques | m_tail | m_gen | m_recent).view(1, 1, 1, k_len)
    pin_no_sys = ((m_sink | m_ques | m_tail | m_gen | m_recent) & (~m_sys)).view(1, 1, 1, k_len)
    sys_4d = m_sys.view(1, 1, 1, k_len)

    mode = ctrl.mode if ctrl.active else "dense"
    k_budget = max(1, min(ctrl.top_k, k_len))

    if mode == "dense":
        keep = valid
    elif mode in ("topk_naive", "topk_pin_sys", "topk_evict_sys"):
        sel_scores = scores_f32
        if mode == "topk_evict_sys":
            sel_scores = scores_f32.masked_fill(sys_4d, -1e9)
        _, top_idx = torch.topk(sel_scores, k=k_budget, dim=-1)
        keep = torch.zeros_like(valid)
        keep.scatter_(-1, top_idx, True)
        keep = keep & valid
        if mode == "topk_pin_sys":
            keep = keep | (pin_with_sys & valid)
        elif mode == "topk_evict_sys":
            keep = (keep | (pin_no_sys & valid)) & (~sys_4d)
    elif mode in ("block_qsa_naive", "block_qsa_pin_sys"):
        bsize = max(1, ctrl.block_size)
        n_blk = (k_len + bsize - 1) // bsize
        pad_len = n_blk * bsize - k_len
        if pad_len > 0:
            k_pad = F.pad(key_states.float(), (0, 0, 0, pad_len), value=0.0)
            v_pad = F.pad(valid, (0, pad_len), value=False)
        else:
            k_pad = key_states.float()
            v_pad = valid
        # Mean key per micro-block (QSA-style compressed block representation)
        k_blk = k_pad.view(bsz, n_heads, n_blk, bsize, -1).mean(dim=3)  # (B, H, N_blk, D)
        blk_scores = torch.matmul(query.float(), k_blk.transpose(2, 3)) * scaling  # (B, H, Q, N_blk)
        blk_valid = v_pad.view(bsz, n_heads, q_len, n_blk, bsize).any(dim=-1)
        blk_scores = blk_scores.masked_fill(~blk_valid, -1e9)
        n_keep_blk = max(1, min(n_blk, (k_budget + bsize - 1) // bsize))
        _, top_blk = torch.topk(blk_scores, k=n_keep_blk, dim=-1)
        keep_blk = torch.zeros_like(blk_valid)
        keep_blk.scatter_(-1, top_blk, True)
        keep = keep_blk.unsqueeze(-1).expand(bsz, n_heads, q_len, n_blk, bsize).reshape(bsz, n_heads, q_len, n_blk * bsize)
        keep = keep[:, :, :, :k_len] & valid
        if mode == "block_qsa_pin_sys":
            keep = keep | (pin_with_sys & valid)
    else:
        raise ValueError(f"Unknown sparse mode: {mode}")

    # Safety fallback: guarantee at least one valid key per (head, query)
    empty_q = ~keep.any(dim=-1, keepdim=True)
    if empty_q.any():
        keep = torch.where(empty_q, valid, keep)

    # Exact Step-0 partition-function diagnostics on the final query position (q = q_len - 1)
    if ctrl.record_step0:
        q_last = scores_f32[0, :, -1, :]  # (H, K_len)
        keep_last = keep[0, :, -1, :]  # (H, K_len)
        sparse_last = q_last.masked_fill(~keep_last, -1e9)

        logz_dense = torch.logsumexp(q_last, dim=-1)  # (H,)
        logz_sparse = torch.logsumexp(sparse_last, dim=-1)  # (H,)
        delta_logz = float((logz_dense - logz_sparse).mean().item())

        p_dense = F.softmax(q_last, dim=-1)
        p_sparse = F.softmax(sparse_last, dim=-1)

        def _zone_mass(p: torch.Tensor, zm: torch.Tensor) -> float:
            if not zm.any():
                return 0.0
            return float(p[:, zm].sum(dim=-1).mean().item())

        def _kept_frac(km: torch.Tensor, zm: torch.Tensor) -> float:
            denom = int(zm.sum().item())
            if denom == 0:
                return 0.0
            return float(km[:, zm].float().mean().item())

        ctrl.step0_layer_stats.append(
            {
                "delta_logZ": round(delta_logz, 5),
                "kept_tokens": round(float(keep_last.float().sum(dim=-1).mean().item()), 2),
                "kept_frac": round(float(keep_last.float().mean().item()), 5),
                "sys_kept_frac": round(_kept_frac(keep_last, m_sys), 5),
                "evid_kept_frac": round(_kept_frac(keep_last, m_evid), 5),
                "sink_kept_frac": round(_kept_frac(keep_last, m_sink), 5),
                "dist_kept_frac": round(_kept_frac(keep_last, m_dist), 5),
                "w_sys_dense": round(_zone_mass(p_dense, m_sys), 5),
                "w_sys_sparse": round(_zone_mass(p_sparse, m_sys), 5),
                "w_evid_dense": round(_zone_mass(p_dense, m_evid), 5),
                "w_evid_sparse": round(_zone_mass(p_sparse, m_evid), 5),
                "w_sink_dense": round(_zone_mass(p_dense, m_sink), 5),
                "w_sink_sparse": round(_zone_mass(p_sparse, m_sink), 5),
                "w_dist_dense": round(_zone_mass(p_dense, m_dist), 5),
                "w_dist_sparse": round(_zone_mass(p_sparse, m_dist), 5),
            }
        )

    neg_inf = torch.finfo(scores_f32.dtype).min
    masked_scores = scores_f32.masked_fill(~keep, neg_inf)
    attn_weights = F.softmax(masked_scores, dim=-1).to(query.dtype)
    attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
    return attn_output, None


def register_tet_sparse_attention() -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["tet_sparse"] = tet_sparse_attention_forward


# ---------------------------------------------------------------------------
# Frozen-RMSNorm Step-0 DLA helper (identical math to tet_core.py)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def compute_step0_dla_summary(
    model: AutoModelForCausalLM,
    tokenizer: Any,
    embed_vec: torch.Tensor,
    attn_vecs: list[torch.Tensor],
    mlp_vecs: list[torch.Tensor],
    h_final: torch.Tensor,
    logits_1d: torch.Tensor,
    gold_tok0_id: int,
    boiler_ids: list[int],
    rms_eps: float,
) -> dict[str, Any]:
    L = len(attn_vecs)
    b_logits = logits_1d[boiler_ids]
    boiler_top_id = boiler_ids[int(torch.argmax(b_logits).item())]
    gold_eval_id = gold_tok0_id if gold_tok0_id >= 0 else int(torch.argmax(logits_1d).item())

    h_f32 = h_final.float()
    rms = torch.sqrt(h_f32.pow(2).mean() + rms_eps)
    gamma = model.model.norm.weight.detach().float()
    if "gemma" in str(getattr(model.config, "model_type", "")).lower():
        gamma = 1.0 + gamma

    target_ids = [gold_eval_id, boiler_top_id]
    w_u = model.lm_head.weight[target_ids].detach().float()  # (2, D)
    proj = (w_u * gamma.unsqueeze(0)) / rms  # (2, D)

    comps = [embed_vec] + attn_vecs + mlp_vecs
    comp_mat = torch.stack([c.float() for c in comps], dim=0)  # (1+2L, D)
    dla = (comp_mat @ proj.T).cpu().tolist()

    attn_gd = [dla[1 + l][0] for l in range(L)]
    attn_bl = [dla[1 + l][1] for l in range(L)]
    mlp_gd = [dla[1 + L + l][0] for l in range(L)]
    mlp_bl = [dla[1 + L + l][1] for l in range(L)]

    late_start = int(L * 0.6)
    sum_attn_gold = sum(attn_gd)
    sum_attn_boiler = sum(attn_bl)
    sum_mlp_gold = sum(mlp_gd)
    sum_mlp_boiler = sum(mlp_bl)

    a_net = sum_attn_gold - sum_attn_boiler
    m_net = sum_mlp_boiler - sum_mlp_gold
    z_exact = float(logits_1d[gold_eval_id].item() - logits_1d[boiler_top_id].item())
    chosen_id = int(torch.argmax(logits_1d).item())

    return {
        "A_net": round(a_net, 4),
        "M_net": round(m_net, 4),
        "z_exact": round(z_exact, 4),
        "sum_attn_gold": round(sum_attn_gold, 4),
        "sum_attn_boiler": round(sum_attn_boiler, 4),
        "sum_mlp_gold": round(sum_mlp_gold, 4),
        "sum_mlp_boiler": round(sum_mlp_boiler, 4),
        "late_attn_gold": round(sum(attn_gd[late_start:]), 4),
        "late_mlp_boiler": round(sum(mlp_bl[late_start:]), 4),
        "step0_tok": tokenizer.decode([chosen_id], skip_special_tokens=False),
        "step0_is_boiler": bool(chosen_id in boiler_ids),
        "boiler_top_tok": tokenizer.decode([boiler_top_id], skip_special_tokens=False),
    }


def _set_attn_impl(model: AutoModelForCausalLM, impl: str) -> None:
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(impl)
            return
        except Exception:
            pass
    model.config._attn_implementation = impl
    for layer in getattr(model.model, "layers", []):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "config"):
            layer.self_attn.config._attn_implementation = impl


@torch.inference_mode()
def run_single_sparse_item(
    model: AutoModelForCausalLM,
    tokenizer: Any,
    recorder: _LayerHookRecorder,
    prompt_ids: list[int],
    tok_records: list[dict[str, Any]],
    mode: str,
    top_k: int,
    block_size: int,
    recent_window: int,
    sparse_scope: str,
    max_new_tokens: int,
    prefill_chunk: int,
    eos_ids: list[int],
    gold_tok0_id: int,
    boiler_ids: list[int],
    rms_eps: float,
    accepts_cache_pos: bool,
    accepts_logits_to_keep: bool,
    device: str,
) -> dict[str, Any]:
    T_prompt = len(prompt_ids)
    ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Build 1D zone masks on device
    zones = [r["zone"] for r in tok_records]
    ctrl = _SPARSE_CTRL
    ctrl.mode = mode
    ctrl.top_k = top_k
    ctrl.block_size = block_size
    ctrl.recent_window = recent_window
    ctrl.prompt_len = T_prompt
    ctrl.mask_bos_sink = torch.tensor([z == "bos_sink" for z in zones], dtype=torch.bool, device=device)
    ctrl.mask_system = torch.tensor([z == "system" for z in zones], dtype=torch.bool, device=device)
    ctrl.mask_evidence = torch.tensor([z == "evidence" for z in zones], dtype=torch.bool, device=device)
    ctrl.mask_distractor = torch.tensor([z == "distractor" for z in zones], dtype=torch.bool, device=device)
    ctrl.mask_question = torch.tensor([z == "question" for z in zones], dtype=torch.bool, device=device)
    ctrl.mask_tail = torch.tensor([z == "tail_instr" for z in zones], dtype=torch.bool, device=device)
    ctrl.clear_step0_stats()

    # Determine where sparse suffix starts
    if sparse_scope == "suffix_and_decode":
        q_positions = [i for i, z in enumerate(zones) if z == "question"]
        if q_positions and (T_prompt - q_positions[0]) <= 256:
            sparse_start = q_positions[0]
        else:
            sparse_start = max(1, T_prompt - 64)
    else:
        # decode_only: dense SDPA prefill through T_prompt - 1; sparse starts at Step 0 (token T_prompt - 1)
        sparse_start = T_prompt - 1

    # Step 1: Fast dense SDPA chunked prefill on [0 .. sparse_start - 1]
    ctrl.active = False
    ctrl.record_step0 = False
    _set_attn_impl(model, "sdpa")
    recorder.enabled = False
    past_key_values = None
    pos = 0
    while pos < sparse_start:
        nxt = min(pos + prefill_chunk, sparse_start)
        chunk = ids_t[:, pos:nxt]
        fwd_kw: dict[str, Any] = dict(
            input_ids=chunk,
            attention_mask=torch.ones((1, nxt), dtype=torch.long, device=device),
            position_ids=torch.arange(pos, nxt, dtype=torch.long, device=device).unsqueeze(0),
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        if accepts_cache_pos:
            fwd_kw["cache_position"] = torch.arange(pos, nxt, dtype=torch.long, device=device)
        if accepts_logits_to_keep:
            fwd_kw["logits_to_keep"] = 1
        out = model(**fwd_kw)
        past_key_values = out.past_key_values
        del out
        pos = nxt

    # Step 2: Optional sparse suffix [sparse_start .. T_prompt - 2] (when suffix_and_decode)
    _set_attn_impl(model, "tet_sparse")
    ctrl.active = True
    if sparse_start < T_prompt - 1:
        ctrl.record_step0 = False
        s, e = sparse_start, T_prompt - 1
        fwd_kw = dict(
            input_ids=ids_t[:, s:e],
            attention_mask=torch.ones((1, e), dtype=torch.long, device=device),
            position_ids=torch.arange(s, e, dtype=torch.long, device=device).unsqueeze(0),
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        if accepts_cache_pos:
            fwd_kw["cache_position"] = torch.arange(s, e, dtype=torch.long, device=device)
        if accepts_logits_to_keep:
            fwd_kw["logits_to_keep"] = 1
        out = model(**fwd_kw)
        past_key_values = out.past_key_values
        del out

    # Step 3: Exact Step 0 token [T_prompt - 1] with hooks + partition telemetry ON!
    s0_in = ids_t[:, T_prompt - 1 : T_prompt]
    embed_scale = math.sqrt(model.config.hidden_size) if "gemma" in str(getattr(model.config, "model_type", "")).lower() else 1.0
    step0_embed = (model.model.embed_tokens(s0_in).detach()[0, 0] * embed_scale).clone()

    ctrl.clear_step0_stats()
    ctrl.record_step0 = True
    recorder.reset_step()
    recorder.enabled = True
    fwd_kw = dict(
        input_ids=s0_in,
        attention_mask=torch.ones((1, T_prompt), dtype=torch.long, device=device),
        position_ids=torch.tensor([[T_prompt - 1]], dtype=torch.long, device=device),
        past_key_values=past_key_values,
        use_cache=True,
        return_dict=True,
    )
    if accepts_cache_pos:
        fwd_kw["cache_position"] = torch.tensor([T_prompt - 1], dtype=torch.long, device=device)
    out = model(**fwd_kw)
    recorder.enabled = False
    ctrl.record_step0 = False
    past_key_values = out.past_key_values

    step0_logits = out.logits[0, 0].detach().clone()
    L = len(recorder.attn_out)
    step0_attn = [recorder.attn_out[l][0, 0].detach().clone() for l in range(L)]
    step0_mlp = [recorder.mlp_out[l][0, 0].detach().clone() for l in range(L)]
    step0_hfinal = recorder.resid_out[-1][0, 0].detach().clone()
    del out

    dla_info = compute_step0_dla_summary(
        model=model,
        tokenizer=tokenizer,
        embed_vec=step0_embed,
        attn_vecs=step0_attn,
        mlp_vecs=step0_mlp,
        h_final=step0_hfinal,
        logits_1d=step0_logits,
        gold_tok0_id=gold_tok0_id,
        boiler_ids=boiler_ids,
        rms_eps=rms_eps,
    )

    # Aggregate Step-0 partition diagnostics across layers (and late 40% layers)
    lstats = list(ctrl.step0_layer_stats)
    late_start = int(L * 0.6)
    part_summary: dict[str, float] = {}
    if lstats:
        for kname in lstats[0].keys():
            part_summary[f"mean_{kname}"] = round(sum(d[kname] for d in lstats) / len(lstats), 5)
            part_summary[f"late_{kname}"] = round(sum(d[kname] for d in lstats[late_start:]) / max(1, len(lstats) - late_start), 5)

    # Step 4: Full greedy decode under the SAME sparse attention policy
    gen_ids: list[int] = []
    next_id = int(torch.argmax(step0_logits).item())
    for step_idx in range(max_new_tokens):
        gen_ids.append(next_id)
        if next_id in eos_ids or step_idx + 1 >= max_new_tokens:
            break
        cur_pos = T_prompt + step_idx
        nxt_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
        fwd_kw = dict(
            input_ids=nxt_t,
            attention_mask=torch.ones((1, cur_pos + 1), dtype=torch.long, device=device),
            position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        if accepts_cache_pos:
            fwd_kw["cache_position"] = torch.tensor([cur_pos], dtype=torch.long, device=device)
        out = model(**fwd_kw)
        past_key_values = out.past_key_values
        next_id = int(torch.argmax(out.logits[0, 0]).item())
        del out

    ctrl.active = False
    del past_key_values

    # Decode without trailing EOS
    clean_ids = [t for t in gen_ids if t not in eos_ids]
    raw_text = tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
    pred_first = first_line_clean(raw_text)

    return {
        "prompt_tokens": T_prompt,
        "gen_tokens": len(gen_ids),
        "hit_cap": bool(len(gen_ids) >= max_new_tokens and (not gen_ids or gen_ids[-1] not in eos_ids)),
        "multiline": bool("\n" in raw_text),
        "raw": raw_text,
        "pred": pred_first,
        "dla": dla_info,
        "partition": part_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="P2-A Inference-Time Sparse Attention & Partition-Function Causal Probe")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--bench_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dataset", default="D2_multifieldqa_zh")
    ap.add_argument("--start_idx", type=int, default=0)
    ap.add_argument("--n_items", type=int, default=20)
    ap.add_argument("--budgets", type=int, nargs="+", default=[1700, 7500, 11000, 16000, 30000])
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["dense", "topk_naive", "topk_pin_sys", "topk_evict_sys", "block_qsa_naive", "block_qsa_pin_sys"],
    )
    ap.add_argument("--top_k", type=int, default=512)
    ap.add_argument("--block_size", type=int, default=4)
    ap.add_argument("--recent_window", type=int, default=32)
    ap.add_argument("--sparse_scope", choices=["suffix_and_decode", "decode_only"], default="suffix_and_decode")
    ap.add_argument("--max_new_tokens", type=int, default=36)
    ap.add_argument("--prefill_chunk", type=int, default=2048)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "sparse_runs.jsonl"
    summary_path = out_dir / "sparse_summary.json"

    register_tet_sparse_attention()

    bench = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
    items = bench[args.dataset][args.start_idx : args.start_idx + args.n_items]
    lang = items[0].get("lang", "zh")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if (args.dtype == "bfloat16" and device == "cuda") else torch.float16
    print(f"[P2-A] Loading {Path(args.model_path).name} ({torch_dtype}, transformers={transformers.__version__})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    # EOS IDs
    eos_cfg = model.generation_config.eos_token_id
    eos_ids = [eos_cfg] if isinstance(eos_cfg, int) else ([int(x) for x in eos_cfg] if isinstance(eos_cfg, (list, tuple)) else [int(tokenizer.eos_token_id)])
    rms_eps = float(getattr(model.config, "rms_norm_eps", 1e-6))
    fwd_params = set(inspect.signature(model.forward).parameters)
    accepts_cache_pos = "cache_position" in fwd_params
    accepts_logits_to_keep = "logits_to_keep" in fwd_params

    # Boilerplate token IDs
    bank = BOILERPLATE_OPENERS_ZH if lang == "zh" else BOILERPLATE_OPENERS_EN
    boiler_ids: list[int] = []
    for w in bank:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if ids and int(ids[0]) not in boiler_ids:
            boiler_ids.append(int(ids[0]))

    # Load existing rows for resume
    done_keys: set[tuple[int, str, str]] = set()
    existing_rows: list[dict[str, Any]] = []
    if args.resume and runs_path.exists():
        for ln in runs_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            existing_rows.append(r)
            done_keys.add((int(r["budget"]), str(r["mode"]), str(r["sid"])))
        print(f"[P2-A] Resuming: {len(done_keys)} rows already completed.", flush=True)

    recorder = _LayerHookRecorder(model, capture_mlp_act=False)
    t_all = time.time()
    try:
        with runs_path.open("a", encoding="utf-8") as fout:
            for budget in args.budgets:
                # Pre-pack and tag prompts once per (budget, item)
                packed_cache: list[tuple[dict[str, Any], list[int], list[dict[str, Any]], int]] = []
                for it in items:
                    ctx, evid_texts, dist_texts = pack_controlled_context(it, budget)
                    sys_p, usr_p = build_base_prompt(ctx, it["question"], lang)
                    prompt_text = format_chat(tokenizer, sys_p, usr_p)
                    z_texts = {
                        "system": [sys_p],
                        "evidence": evid_texts,
                        "distractor": dist_texts,
                        "question": [it["question"]],
                    }
                    p_ids, tok_recs = tag_prompt_tokens(tokenizer, prompt_text, z_texts)
                    g0_ids = tokenizer.encode(it["golds"][0], add_special_tokens=False) if it.get("golds") else []
                    gold_tok0_id = int(g0_ids[0]) if g0_ids else -1
                    packed_cache.append((it, p_ids, tok_recs, gold_tok0_id))

                for mode in args.modes:
                    t_m = time.time()
                    ran = 0
                    for idx_i, (it, p_ids, tok_recs, gold_tok0_id) in enumerate(packed_cache):
                        key = (int(budget), mode, str(it["sid"]))
                        if key in done_keys:
                            continue
                        res = run_single_sparse_item(
                            model=model,
                            tokenizer=tokenizer,
                            recorder=recorder,
                            prompt_ids=p_ids,
                            tok_records=tok_recs,
                            mode=mode,
                            top_k=args.top_k,
                            block_size=args.block_size,
                            recent_window=args.recent_window,
                            sparse_scope=args.sparse_scope,
                            max_new_tokens=args.max_new_tokens,
                            prefill_chunk=args.prefill_chunk,
                            eos_ids=eos_ids,
                            gold_tok0_id=gold_tok0_id,
                            boiler_ids=boiler_ids,
                            rms_eps=rms_eps,
                            accepts_cache_pos=accepts_cache_pos,
                            accepts_logits_to_keep=accepts_logits_to_keep,
                            device=device,
                        )
                        f1, prec, rec, sub = score_qa(res["pred"], it["golds"], lang)
                        ff1, fprec, frec, fsub = score_qa(res["raw"], it["golds"], lang)
                        row = {
                            "model": Path(args.model_path).name,
                            "dataset": args.dataset,
                            "budget": int(budget),
                            "mode": mode,
                            "top_k": args.top_k,
                            "block_size": args.block_size,
                            "sparse_scope": args.sparse_scope,
                            "max_new_tokens": args.max_new_tokens,
                            "item_idx": args.start_idx + idx_i,
                            "sid": str(it["sid"]),
                            "prompt_tokens": res["prompt_tokens"],
                            "f1": round(f1, 5),
                            "prec": round(prec, 5),
                            "rec": round(rec, 5),
                            "subhit": round(sub, 5),
                            "full_f1": round(ff1, 5),
                            "full_rec": round(frec, 5),
                            "full_subhit": round(fsub, 5),
                            "gen_tokens": res["gen_tokens"],
                            "hit_cap": res["hit_cap"],
                            "multiline": res["multiline"],
                            "is_boiler": is_boilerplate_text(res["raw"], lang),
                            "pred": res["pred"],
                            "raw": res["raw"],
                            "dla": res["dla"],
                            "partition": res["partition"],
                        }
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        existing_rows.append(row)
                        done_keys.add(key)
                        ran += 1
                        if (idx_i + 1) % 10 == 0:
                            gc.collect()
                            if device == "cuda":
                                torch.cuda.empty_cache()

                    # Print concise arm progress line
                    arm_rows = [r for r in existing_rows if int(r["budget"]) == int(budget) and r["mode"] == mode]
                    if arm_rows:
                        n = len(arm_rows)
                        mf1 = sum(r["f1"] for r in arm_rows) / n * 100
                        mfrec = sum(r["full_rec"] for r in arm_rows) / n * 100
                        mboil = sum(1 for r in arm_rows if r["is_boiler"]) / n * 100
                        mtok = sum(r["gen_tokens"] for r in arm_rows) / n
                        mz = sum(r["dla"]["z_exact"] for r in arm_rows) / n
                        mm = sum(r["dla"]["M_net"] for r in arm_rows) / n
                        mdz = sum(r["partition"].get("mean_delta_logZ", 0.0) for r in arm_rows) / n
                        msys = sum(r["partition"].get("mean_w_sys_sparse", 0.0) for r in arm_rows) / n * 100
                        msk = sum(r["partition"].get("mean_sys_kept_frac", 0.0) for r in arm_rows) / n * 100
                        print(
                            f"  [B={budget:5d} | {mode:18s}] n={n:2d} (ran={ran:2d}, {time.time()-t_m:4.1f}s) | "
                            f"F1={mf1:5.2f} FRec={mfrec:5.1f} Boil={mboil:4.1f}% Tok={mtok:4.1f} | "
                            f"z={mz:+6.2f} M={mm:+6.2f} | dLogZ={mdz:5.3f} wSys={msys:5.2f}% sysKept={msk:5.1f}%",
                            flush=True,
                        )
    finally:
        recorder.close()

    # Build aggregate summary JSON with paired bootstrap vs dense per budget
    by_bm: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in existing_rows:
        by_bm[(int(r["budget"]), str(r["mode"]))].append(r)

    summary_rows: list[dict[str, Any]] = []
    for budget in args.budgets:
        dense_by_sid = {r["sid"]: r for r in by_bm.get((int(budget), "dense"), [])}
        for mode in args.modes:
            rs = by_bm.get((int(budget), mode), [])
            if not rs:
                continue
            n = len(rs)
            rec: dict[str, Any] = {
                "budget": int(budget),
                "mode": mode,
                "n": n,
                "f1_pct": round(sum(r["f1"] for r in rs) / n * 100, 2),
                "prec_pct": round(sum(r["prec"] for r in rs) / n * 100, 2),
                "rec_pct": round(sum(r["rec"] for r in rs) / n * 100, 2),
                "full_rec_pct": round(sum(r["full_rec"] for r in rs) / n * 100, 2),
                "subhit_pct": round(sum(r["subhit"] for r in rs) / n * 100, 2),
                "full_subhit_pct": round(sum(r["full_subhit"] for r in rs) / n * 100, 2),
                "gen_tok": round(sum(r["gen_tokens"] for r in rs) / n, 2),
                "hit_cap_pct": round(sum(1 for r in rs if r["hit_cap"]) / n * 100, 1),
                "multiline_pct": round(sum(1 for r in rs if r["multiline"]) / n * 100, 1),
                "boiler_pct": round(sum(1 for r in rs if r["is_boiler"]) / n * 100, 1),
                "step0_boiler_pct": round(sum(1 for r in rs if r["dla"]["step0_is_boiler"]) / n * 100, 1),
                "A_net": round(sum(r["dla"]["A_net"] for r in rs) / n, 4),
                "M_net": round(sum(r["dla"]["M_net"] for r in rs) / n, 4),
                "z_exact": round(sum(r["dla"]["z_exact"] for r in rs) / n, 4),
                "late_attn_gold": round(sum(r["dla"]["late_attn_gold"] for r in rs) / n, 4),
                "late_mlp_boiler": round(sum(r["dla"]["late_mlp_boiler"] for r in rs) / n, 4),
                "mean_delta_logZ": round(sum(r["partition"].get("mean_delta_logZ", 0.0) for r in rs) / n, 5),
                "late_delta_logZ": round(sum(r["partition"].get("late_delta_logZ", 0.0) for r in rs) / n, 5),
                "mean_kept_tokens": round(sum(r["partition"].get("mean_kept_tokens", 0.0) for r in rs) / n, 1),
                "mean_sys_kept_frac": round(sum(r["partition"].get("mean_sys_kept_frac", 0.0) for r in rs) / n, 4),
                "mean_evid_kept_frac": round(sum(r["partition"].get("mean_evid_kept_frac", 0.0) for r in rs) / n, 4),
                "mean_sink_kept_frac": round(sum(r["partition"].get("mean_sink_kept_frac", 0.0) for r in rs) / n, 4),
                "mean_w_sys_dense": round(sum(r["partition"].get("mean_w_sys_dense", 0.0) for r in rs) / n, 5),
                "mean_w_sys_sparse": round(sum(r["partition"].get("mean_w_sys_sparse", 0.0) for r in rs) / n, 5),
                "mean_w_evid_dense": round(sum(r["partition"].get("mean_w_evid_dense", 0.0) for r in rs) / n, 5),
                "mean_w_evid_sparse": round(sum(r["partition"].get("mean_w_evid_sparse", 0.0) for r in rs) / n, 5),
            }
            if dense_by_sid and mode != "dense":
                common = [r["sid"] for r in rs if r["sid"] in dense_by_sid]
                if common:
                    by_sid = {r["sid"]: r for r in rs}
                    df1, lo_f1, hi_f1, p_f1 = paired_bootstrap_delta(
                        [dense_by_sid[s]["f1"] * 100 for s in common],
                        [by_sid[s]["f1"] * 100 for s in common],
                    )
                    dtok, lo_t, hi_t, p_t = paired_bootstrap_delta(
                        [dense_by_sid[s]["gen_tokens"] for s in common],
                        [by_sid[s]["gen_tokens"] for s in common],
                    )
                    dz, lo_z, hi_z, p_z = paired_bootstrap_delta(
                        [dense_by_sid[s]["dla"]["z_exact"] for s in common],
                        [by_sid[s]["dla"]["z_exact"] for s in common],
                    )
                    dm, lo_m, hi_m, p_m = paired_bootstrap_delta(
                        [dense_by_sid[s]["dla"]["M_net"] for s in common],
                        [by_sid[s]["dla"]["M_net"] for s in common],
                    )
                    rec.update(
                        {
                            "delta_f1_pt": round(df1, 2),
                            "ci95_f1_pt": [round(lo_f1, 2), round(hi_f1, 2)],
                            "p_f1": round(p_f1, 4),
                            "delta_tok": round(dtok, 2),
                            "ci95_tok": [round(lo_t, 2), round(hi_t, 2)],
                            "p_tok": round(p_t, 4),
                            "delta_z_exact": round(dz, 3),
                            "ci95_z_exact": [round(lo_z, 3), round(hi_z, 3)],
                            "p_z_exact": round(p_z, 4),
                            "delta_M_net": round(dm, 3),
                            "ci95_M_net": [round(lo_m, 3), round(hi_m, 3)],
                            "p_M_net": round(p_m, 4),
                        }
                    )
            summary_rows.append(rec)

    payload = {
        "config": vars(args),
        "elapsed_sec": round(time.time() - t_all, 1),
        "rows": summary_rows,
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[P2-A] DONE in {time.time()-t_all:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
