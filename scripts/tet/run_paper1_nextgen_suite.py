"""Paper 1 Next-Generation Upgrade Suite: 2025/2026 Models + Cross-Family Bidirectional Causal Control + 3-Seed Sampling.

Directly closes the key CCF-A pre-submission issues (A1, A2, A5, A9, A11) in ONE unified, crash-proof, error-skipping script:
  - Unified Harness (A9): Identical system prompt, +6 tok/para packing, and boilerplate lexicon across ALL models.
  - Per-Model & Per-Stage Error-Skip (--skip_errors ON by default): Any model/stage failure logs traceback to errors.log,
    frees GPU VRAM, and cleanly continues to the remaining models without aborting the overnight run!
  - Full 6-Model Roster (4 brand-new 2025/2026 architectures + 2 existing server models):
      1. gemma2_9b      (gemma-2-9b-it, existing):          Stage 1b(512/7.5k) + Stage 2 (N=80 bidir causal @7.5k/512) + Stage 3 (3-seed sampling)
      2. qwen25_7b      (Qwen2.5-7B-Instruct, existing):    Stage 1b(512/16k/30k A9 check) + Stage 3 (N=80 3-seed sampling @16k)
      3. qwen3_8b       (Qwen3-8B, 2025/26 dense):          Stage 1 (8-budget white-box) + Stage 2 (N=80 bidir causal) + Stage 3 (3-seed sampling)
      4. glm4_9b        (GLM-4-9B-0414, 2025 dense):        Stage 1 (8-budget white-box) + Stage 2 (N=80 bidir causal) + Stage 3 (3-seed sampling)
      5. gemma3_12b     (gemma-3-12b-it, 2025 5:1 SW):      Stage 1 (8-budget white-box) + Stage 2 (N=80 bidir causal) + Stage 3 (3-seed sampling)
      6. moonlight_16b  (Moonlight-16B-A3B, 2025 MoE+MLA):  Stage 1 (8-budget white-box/DLA) + Stage 2 (N=80 bidir causal) + Stage 3 (3-seed sampling)

Outputs:
  - <out_dir>/NEXTGEN_SUMMARY_REPORT.txt
  - <out_dir>/nextgen_master_summary.json
  - <out_dir>/errors.log (if any model/stage skipped)
  - <out_dir>/<model_tag>/{stage1_whitebox.jsonl, step0_vectors.pt, stage2_steer_*.jsonl, stage3_sampling.jsonl}
  - /media/a/AI/paper1_nextgen_ready.tar.gz (compact archive ready to download)
  - Prints unmistakable "DONE" banner upon completion.

Usage:
  /home/a/miniconda3/envs/p3_exp/bin/python -u run_paper1_nextgen_suite.py --resume
  # Optional subset:
  /home/a/miniconda3/envs/p3_exp/bin/python -u run_paper1_nextgen_suite.py --models gemma2_9b qwen25_7b qwen3_8b --resume
"""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
import random
import re
import subprocess
import tarfile
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _auto_select_gpu(min_free_mib: int = 32000) -> None:
    """Auto-pick the GPU with the most free VRAM before importing torch (unless user pinned CUDA_VISIBLE_DEVICES)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        print(f"[GPU-AUTO] Respecting user-set CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
        return
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        cands: list[tuple[int, int, int, int]] = []
        for ln in out.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 4:
                continue
            idx, free_m, tot_m, util = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            cands.append((free_m, -util, idx, tot_m))
        if cands:
            cands.sort(reverse=True)
            best_free, neg_util, best_idx, best_tot = cands[0]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(best_idx)
            print(
                f"[GPU-AUTO] Selected GPU {best_idx} ({best_free} / {best_tot} MiB free, util={-neg_util}%)",
                flush=True,
            )
            if best_free < min_free_mib:
                print(
                    f"[GPU-AUTO] WARNING: largest free VRAM ({best_free} MiB) < recommended {min_free_mib} MiB!",
                    flush=True,
                )
            return
    except Exception:
        pass
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"


_auto_select_gpu()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    import jieba
    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:
    HAS_JIEBA = False

from tet_core import (
    BOILERPLATE_OPENERS_ZH,
    ZONES,
    ZONE_TO_IDX,
    tag_prompt_tokens,
)
from causal_mlp_steering import (
    resolve_layer_band,
)


def _paired_boot_4(base_vals: list[float], treat_vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float]:
    """Self-contained two-sided paired bootstrap returning (mean_delta, p_two, ci95_lo, ci95_hi)."""
    diffs = [t - b for b, t in zip(base_vals, treat_vals)]
    obs = sum(diffs) / len(diffs)
    n = len(diffs)
    rng = random.Random(seed)
    ge0 = le0 = 0
    boots: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
        if s >= 0.0:
            ge0 += 1
        if s <= 0.0:
            le0 += 1
    boots.sort()
    p_one = (le0 / n_boot) if obs >= 0.0 else (ge0 / n_boot)
    p_two = min(1.0, max(1.0 / n_boot, 2.0 * p_one))
    return obs, p_two, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


# Transformers 5.x compatibility shim for custom remote-code caches (e.g., DeepSeek-V3 / Moonlight MLA!)
try:
    from transformers.cache_utils import DynamicCache as _DC
    if not hasattr(_DC, "get_usable_length"):
        _DC.get_usable_length = lambda self, new_seq_length=None, layer_idx=0: self.get_seq_length(layer_idx)
    if not hasattr(_DC, "seen_tokens"):
        _DC.seen_tokens = property(lambda self: self.get_seq_length())
except Exception:
    pass


# ==============================================================================
# 1. STRICTLY UNIFIED HARNESS (FIXES A9 & A11 PERMANENTLY!)
#    Single canonical system prompt, +6 tok/para packing, canonical Boil% lexicon.
# ==============================================================================
SYS_BASELINE_ZH = "只根据给定材料简洁回答问题，不要编造或多余解释，直接给出简短答案。"
SYS_SCHEMA_ZH = "只根据给定材料回答问题，严禁编造或使用材料外知识。\n只输出一行，严格格式：答案：<简短答案>\n不要解释。"
TAIL_SCHEMA_ZH = "只输出一行，严格格式：答案：<简短答案>，不要解释。"

BOILER_PREFIXES_ZH = ("根据", "依据", "按照", "从材料", "从给定", "在给定", "上述", "材料中", "文中")
_ZH_PUNCT = set("，。、；：！？“”‘’\"'（）()《》【】[]—-·,.?!:;…～~`@#$%^&*_+=|\\/<>")


def _norm_zh(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch not in _ZH_PUNCT and not ch.isspace())


def _prf1(pt: list[str], gt: list[str]) -> tuple[float, float, float]:
    if not pt or not gt:
        eq = float(pt == gt)
        return eq, eq, eq
    common = Counter(pt) & Counter(gt)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0, 0.0, 0.0
    p = n_same / len(pt)
    r = n_same / len(gt)
    return p, r, 2.0 * p * r / (p + r)


def _get_golds(item: dict[str, Any]) -> list[str]:
    g = item.get("golds") or item.get("answers")
    if g:
        return [str(x) for x in g]
    if item.get("gold"):
        return [str(item["gold"])]
    return []


def score_d2_unified(raw: str, golds: list[str]) -> dict[str, Any]:
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    first_line = re.sub(r"^(?:答案|回答|Answer)\s*[:：]\s*", "", lines[0], flags=re.I).strip() if lines else ""

    def _eval(txt: str) -> tuple[float, float, float, float]:
        tok_fn = (lambda x: [_norm_zh(t) for t in jieba.cut(x) if _norm_zh(t)]) if HAS_JIEBA else (lambda x: list(_norm_zh(x)))
        pt = tok_fn(txt)
        best = (0.0, 0.0, 0.0)
        for g in golds:
            prf = _prf1(pt, tok_fn(g))
            if prf[2] > best[2] or (prf[2] == best[2] and prf[1] > best[1]):
                best = prf
        np_str = _norm_zh(txt)
        sub = 1.0 if (np_str and any(_norm_zh(g) and _norm_zh(g) in np_str for g in golds)) else 0.0
        return best[0], best[1], best[2], sub

    p1, r1, f1_1, sub1 = _eval(first_line)
    pf, rf, f1_f, subf = _eval(raw)
    low = raw.strip().lower()
    is_boiler = int(low.startswith(BOILER_PREFIXES_ZH))
    return {
        "first_line": first_line,
        "f1": round(f1_1, 4),
        "prec": round(p1, 4),
        "rec": round(r1, 4),
        "subhit": round(sub1, 4),
        "full_rec": round(rf, 4),
        "full_subhit": round(subf, 4),
        "chars": len(first_line),
        "raw_chars": len(raw.strip()),
        "multiline": int(len(lines) > 1),
        "is_boiler": is_boiler,
    }


def build_unified_d2_context(item: dict[str, Any], budget_tok: int) -> tuple[str, list[str], list[str]]:
    """Canonical +6 tok/para offset_asc packing matching Act I / run_tet_05b.py / causal_mlp_steering.py."""
    evid_paras = list(item["evid_paras"])
    evid_ids = {id(p) for p in evid_paras}
    chosen = list(evid_paras)
    used = sum(int(p["tok_len"]) + 6 for p in chosen)
    for d in item["distractors"]:
        if used + int(d["tok_len"]) + 6 > budget_tok:
            continue
        chosen.append(d)
        used += int(d["tok_len"]) + 6
        if used >= int(budget_tok * 0.96):
            break
    chosen.sort(key=lambda p: int(p["offset"]))
    ctx = "\n\n---\n\n".join(p["text"] for p in chosen)
    evid_texts = [p["text"] for p in chosen if id(p) in evid_ids]
    dist_texts = [p["text"] for p in chosen if id(p) not in evid_ids]
    return ctx, evid_texts, dist_texts


def format_chat_universal(
    tokenizer: Any,
    sys_prompt: str,
    user_prompt: str,
    disable_thinking: bool = False,
) -> str:
    """Universal chat formatter supporting Qwen2.5, Qwen3 (enable_thinking=False), GLM-4, Gemma-2, Gemma-3, Moonlight."""
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
    extra_kw: dict[str, Any] = {}
    if disable_thinking:
        extra_kw["enable_thinking"] = False

    # Attempt 1: standard system + user (with enable_thinking=False if requested)
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra_kw)
    except TypeError:
        # Tokenizer doesn't accept enable_thinking kwarg
        extra_kw.pop("enable_thinking", None)
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    except Exception:
        pass

    # Attempt 2: fold system into user (Gemma-2 / Gemma-3 / templates disallowing system role)
    merged = f"{sys_prompt}\n\n{user_prompt}"
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": merged}],
            tokenize=False,
            add_generation_prompt=True,
            **extra_kw,
        )
    except Exception:
        pass

    # Attempt 3: Gemma-3 multimodal list-of-dicts content format
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": merged}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return f"{sys_prompt}\n\n{user_prompt}\n答案："


def build_d2_prompt(
    tokenizer: Any,
    item: dict[str, Any],
    budget_tok: int,
    arm: str = "baseline",
    disable_thinking: bool = False,
) -> tuple[str, dict[str, list[str]]]:
    ctx, evid_texts, dist_texts = build_unified_d2_context(item, budget_tok)
    if arm == "tail_schema":
        sys_p = SYS_SCHEMA_ZH
        usr_p = f"材料：\n{ctx}\n\n问题：{item['question']}\n{TAIL_SCHEMA_ZH}"
        zones = {"system": [sys_p], "evidence": evid_texts, "distractor": dist_texts, "question": [item["question"]], "tail_instr": [TAIL_SCHEMA_ZH]}
    else:
        sys_p = SYS_BASELINE_ZH
        usr_p = f"材料：\n{ctx}\n\n问题：{item['question']}"
        zones = {"system": [sys_p], "evidence": evid_texts, "distractor": dist_texts, "question": [item["question"]]}
    prompt_text = format_chat_universal(tokenizer, sys_p, usr_p, disable_thinking=disable_thinking)
    return prompt_text, zones


# ==============================================================================
# 2. UNIVERSAL ARCHITECTURE ADAPTER (Qwen2.5 / Qwen3 / GLM-4 / Gemma-2 / Gemma-3 / Moonlight MoE+MLA)
# ==============================================================================
def _get_attn_hook_module(layer: Any) -> Any:
    """Return the exact module whose output is added into the residual stream for Attention."""
    if hasattr(layer, "post_attention_layernorm") and hasattr(layer, "post_feedforward_layernorm"):
        return layer.post_attention_layernorm  # Gemma-2 / Gemma-3
    if hasattr(layer, "post_self_attn_layernorm"):
        return layer.post_self_attn_layernorm  # GLM-4-0414
    return layer.self_attn  # Qwen2.5 / Qwen3 / Llama / Moonlight (DeepSeek-V3 MLA)


def _get_mlp_hook_module(layer: Any) -> Any:
    """Return the exact module whose output is added into the residual stream for MLP / MoE."""
    if hasattr(layer, "post_feedforward_layernorm") and hasattr(layer, "post_attention_layernorm"):
        return layer.post_feedforward_layernorm  # Gemma-2 / Gemma-3
    if hasattr(layer, "post_mlp_layernorm"):
        return layer.post_mlp_layernorm  # GLM-4-0414
    return layer.mlp  # Qwen2.5 / Qwen3 / Llama / Moonlight (DeepSeek-V3 MoE!)


class UniversalLayerRecorder:
    """Architecture-agnostic forward-hook recorder matching exact residual-stream addition points."""

    def __init__(self, layers: Any) -> None:
        self.layers = layers
        self.num_layers = len(layers)
        self.enabled = False
        self.handles: list[Any] = []
        self.reset_step()
        for l_idx, layer in enumerate(self.layers):
            attn_mod = _get_attn_hook_module(layer)
            mlp_mod = _get_mlp_hook_module(layer)

            def _mk_attn(i: int):
                def _h(_m, _inp, out):
                    if self.enabled:
                        t = out[0] if isinstance(out, tuple) else out
                        self.attn_out[i] = t.detach()
                return _h

            def _mk_mlp(i: int):
                def _h(_m, _inp, out):
                    if self.enabled:
                        t = out[0] if isinstance(out, tuple) else out
                        self.mlp_out[i] = t.detach()
                return _h

            def _mk_resid(i: int):
                def _h(_m, _inp, out):
                    if self.enabled:
                        t = out[0] if isinstance(out, tuple) else out
                        self.resid_out[i] = t.detach()
                return _h

            self.handles.append(attn_mod.register_forward_hook(_mk_attn(l_idx)))
            self.handles.append(mlp_mod.register_forward_hook(_mk_mlp(l_idx)))
            self.handles.append(layer.register_forward_hook(_mk_resid(l_idx)))

    def reset_step(self) -> None:
        n = self.num_layers
        self.attn_out: list[torch.Tensor | None] = [None] * n
        self.mlp_out: list[torch.Tensor | None] = [None] * n
        self.resid_out: list[torch.Tensor | None] = [None] * n

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


class UniversalSteeringController:
    """Architecture-matched residual-stream steering hook (hooks EXACT same module as UniversalLayerRecorder!)."""

    def __init__(
        self,
        layers: Any,
        vectors_ld: torch.Tensor,
        layer_indices: list[int],
        sublayer: str = "mlp",
        alpha: float = 1.0,
        control_random: bool = False,
        random_seed: int = 1234,
        device: torch.device | str = "cuda",
        model_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.layers = layers
        self.layer_indices = layer_indices
        self.sublayer = sublayer
        self.alpha = float(alpha)
        self.handles: list[Any] = []
        self.step_idx: int = -1  # -1 = body prefill (silent!), >=0 = Step-0 & decode steps!
        self.model_dtype = model_dtype

        vecs = vectors_ld.clone().float()
        if control_random:
            g = torch.Generator().manual_seed(random_seed)
            rv = torch.randn(vecs.shape, generator=g)
            vecs = rv * (vecs.norm(dim=-1, keepdim=True) / rv.norm(dim=-1, keepdim=True).clamp_min(1e-8))

        self.vecs_gpu: dict[int, torch.Tensor] = {
            l_idx: vecs[l_idx].to(device=device, dtype=torch.float32) for l_idx in layer_indices
        }

    def reset_for_new_sample(self) -> None:
        self.step_idx = -1

    def __enter__(self) -> "UniversalSteeringController":
        if self.alpha == 0.0 or not self.layer_indices:
            return self
        for l_idx in self.layer_indices:
            layer = self.layers[l_idx]
            mod = _get_mlp_hook_module(layer) if self.sublayer == "mlp" else _get_attn_hook_module(layer)

            def _mk_hook(i: int):
                def _h(_m, _inp, out):
                    if self.step_idx < 0:
                        return out
                    t = out[0] if isinstance(out, tuple) else out
                    t_mod = t.clone()
                    t_mod[:, -1, :] = (t_mod[:, -1, :].float() - self.alpha * self.vecs_gpu[i]).to(dtype=t.dtype)
                    return (t_mod,) + out[1:] if isinstance(out, tuple) else t_mod
                return _h

            self.handles.append(mod.register_forward_hook(_mk_hook(l_idx)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


class UniversalModelAdapter:
    """Loads ANY of our 6 heterogeneous LLMs cleanly and exposes uniform prefill, DLA, and decoding APIs."""

    def __init__(self, model_path: str, trust_remote_code: bool = False, disable_thinking: bool = False) -> None:
        self.model_path = str(model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.disable_thinking = disable_thinking

        t0 = time.time()
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
        model_type = str(getattr(cfg, "model_type", "")).lower()

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)

        # Decide initial attention implementation (keep soft-capped Gemma-2 in eager; try sdpa otherwise)
        text_cfg = getattr(cfg, "text_config", cfg)
        has_softcap = getattr(text_cfg, "attn_logit_softcapping", None) is not None
        init_attn = "eager" if has_softcap else "sdpa"

        model = None
        # Handle Gemma-3 multimodal wrapper (Gemma3ForConditionalGeneration) cleanly!
        if any("ConditionalGeneration" in a or "ImageTextToText" in a for a in archs):
            try:
                from transformers import AutoModelForImageTextToText
                try:
                    model = AutoModelForImageTextToText.from_pretrained(
                        model_path, torch_dtype=self.dtype, attn_implementation=init_attn, trust_remote_code=trust_remote_code
                    )
                except Exception:
                    model = AutoModelForImageTextToText.from_pretrained(
                        model_path, torch_dtype=self.dtype, trust_remote_code=trust_remote_code
                    )
                # Strip vision tower if language_model is self-contained CausalLM to save VRAM!
                if hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
                    lm = model.language_model
                    del model
                    gc.collect()
                    model = lm
                    print("[ADAPTER] Extracted pure text language_model from multimodal wrapper (saved vision VRAM!)", flush=True)
            except Exception as e:
                print(f"[ADAPTER] AutoModelForImageTextToText fallback ({e}); trying AutoModelForCausalLM...", flush=True)

        if model is None:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path, torch_dtype=self.dtype, attn_implementation=init_attn, trust_remote_code=trust_remote_code
                )
            except Exception:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path, torch_dtype=self.dtype, trust_remote_code=True
                )

        self.model = model.to(self.device)
        self.model.eval()
        self.load_seconds = time.time() - t0

        # Resolve core submodules (works for CausalLM AND retained ConditionalGeneration wrappers)
        self.embed_tokens, self.layers, self.final_norm, self.lm_head = self._resolve_submodules(self.model)
        self.num_layers = len(self.layers)
        self.text_cfg = getattr(self.model.config, "text_config", self.model.config)
        self.hidden_size = int(getattr(self.text_cfg, "hidden_size", self.lm_head.weight.shape[1]))
        self.rms_eps = float(getattr(self.text_cfg, "rms_norm_eps", 1e-6))
        norm_cls = type(self.final_norm).__name__.lower()
        self.is_gemma_norm = ("gemma" in norm_cls) or ("gemma" in model_type)
        self.embed_scale = math.sqrt(self.hidden_size) if self.is_gemma_norm else 1.0
        self.final_logit_softcapping = getattr(self.text_cfg, "final_logit_softcapping", None)

        # EOS detection
        eos_ids = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(eos_ids, int):
            self.eos_ids = [eos_ids]
        elif isinstance(eos_ids, (list, tuple)):
            self.eos_ids = [int(x) for x in eos_ids]
        else:
            self.eos_ids = [int(self.tokenizer.eos_token_id)]
        for sp in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|user|>", "<|endoftext|>"):
            sid = self.tokenizer.convert_tokens_to_ids(sp)
            if isinstance(sid, int) and sid >= 0 and sid not in self.eos_ids:
                # Add standard turn-stop tokens safely
                if sp in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
                    self.eos_ids.append(sid)

        fwd_params = set(inspect.signature(self.model.forward).parameters)
        self._accepts_cache_pos = "cache_position" in fwd_params
        self._accepts_l2k = "logits_to_keep" in fwd_params

        # Probe dynamic sdpa <-> eager switching and output_attentions support safely!
        self.supports_dynamic_attn = False
        self.supports_output_attentions = False
        self._probe_attn_capabilities(has_softcap=has_softcap)

        # Encode canonical Chinese boilerplate opener token IDs
        self.boiler_ids_zh: list[int] = []
        seen_b: set[int] = set()
        for w in BOILERPLATE_OPENERS_ZH:
            ids = self.tokenizer.encode(w, add_special_tokens=False)
            if ids and int(ids[0]) not in seen_b:
                seen_b.add(int(ids[0]))
                self.boiler_ids_zh.append(int(ids[0]))

        print(
            f"[ADAPTER] Loaded {Path(model_path).name} in {self.load_seconds:.1f}s | "
            f"L={self.num_layers}, D={self.hidden_size}, gemma_norm={self.is_gemma_norm}, "
            f"dyn_attn={self.supports_dynamic_attn}, out_attn={self.supports_output_attentions}, "
            f"mlp_hook={type(_get_mlp_hook_module(self.layers[-1])).__name__}",
            flush=True,
        )

    @staticmethod
    def _resolve_submodules(model: Any) -> tuple[Any, Any, Any, Any]:
        """Locate (embed_tokens, layers, final_norm, lm_head) across CausalLM & multimodal wrappers."""
        roots = [model]
        if hasattr(model, "language_model"):
            roots.append(model.language_model)
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            roots.append(model.model.language_model)

        embed_tokens = layers = final_norm = lm_head = None
        for r in roots:
            if lm_head is None and hasattr(r, "lm_head"):
                lm_head = r.lm_head
            inner = getattr(r, "model", r)
            if layers is None and hasattr(inner, "layers"):
                layers = inner.layers
            if embed_tokens is None and hasattr(inner, "embed_tokens"):
                embed_tokens = inner.embed_tokens
            if final_norm is None and hasattr(inner, "norm"):
                final_norm = inner.norm
        if lm_head is None and hasattr(model, "get_output_embeddings"):
            lm_head = model.get_output_embeddings()
        if any(x is None for x in (embed_tokens, layers, final_norm, lm_head)):
            raise RuntimeError(
                f"Could not resolve submodules: embed={embed_tokens is not None}, layers={layers is not None}, "
                f"norm={final_norm is not None}, lm_head={lm_head is not None}"
            )
        return embed_tokens, layers, final_norm, lm_head

    def _set_attn_impl(self, impl: str) -> None:
        if not self.supports_dynamic_attn:
            return
        try:
            if hasattr(self.model, "set_attn_implementation"):
                self.model.set_attn_implementation(impl)
            else:
                self.model.config._attn_implementation = impl
        except Exception:
            pass

    @torch.inference_mode()
    def _probe_attn_capabilities(self, has_softcap: bool) -> None:
        dummy = torch.tensor([[1, 2]], dtype=torch.long, device=self.device)
        # Test eager output_attentions
        if not has_softcap:
            try:
                self.supports_dynamic_attn = True
                self._set_attn_impl("eager")
                out = self.model(input_ids=dummy, output_attentions=True, use_cache=False, return_dict=True)
                self.supports_output_attentions = (
                    out.attentions is not None and len(out.attentions) > 0 and out.attentions[0] is not None
                )
                self._set_attn_impl("sdpa")
                del out
                return
            except Exception:
                self.supports_dynamic_attn = False
        # Fallback: test current attn impl directly
        try:
            out = self.model(input_ids=dummy, output_attentions=True, use_cache=False, return_dict=True)
            self.supports_output_attentions = (
                out.attentions is not None and len(out.attentions) > 0 and out.attentions[0] is not None
            )
            del out
        except Exception:
            self.supports_output_attentions = False

    @torch.inference_mode()
    def compute_dla(
        self,
        h_final: torch.Tensor,
        components: list[torch.Tensor],
        target_token_ids: list[int],
    ) -> list[list[float]]:
        """Exact additive Direct Logit Attribution through frozen final RMSNorm denominator."""
        h_f32 = h_final.float()
        rms = torch.sqrt(h_f32.pow(2).mean() + self.rms_eps)
        gamma = self.final_norm.weight.detach().float()
        if self.is_gemma_norm:
            gamma = 1.0 + gamma
        w_u = self.lm_head.weight[target_token_ids].detach().float()  # (K, D)
        proj = (w_u * gamma.unsqueeze(0)) / rms  # (K, D)
        comp_mat = torch.stack([c.float() for c in components], dim=0)  # (M, D)
        return (comp_mat @ proj.T).cpu().tolist()

    @staticmethod
    def align_attn_to_len(attentions: tuple[torch.Tensor, ...], target_len: int) -> torch.Tensor:
        aligned: list[torch.Tensor] = []
        for a in attentions:
            row = a[0, :, -1, :].detach()  # (H, K_layer)
            k_len = int(row.shape[-1])
            if k_len > target_len:
                row = row[:, :target_len]
            elif k_len < target_len:
                pad = torch.zeros((row.shape[0], target_len - k_len), dtype=row.dtype, device=row.device)
                row = torch.cat([pad, row], dim=-1)
            aligned.append(row)
        return torch.stack(aligned, dim=0)

    @torch.inference_mode()
    def prefill_cache(self, prompt_ids: list[int], prefill_chunk: int = 2048) -> Any:
        """Prefill prompt[0 : T-1] into KV cache in fast chunks."""
        T_prompt = len(prompt_ids)
        body_end = T_prompt - 1
        pkv = None
        use_sdpa = self.supports_dynamic_attn
        eff_chunk = prefill_chunk if use_sdpa else min(512, prefill_chunk)
        self._set_attn_impl("sdpa" if use_sdpa else "eager")

        pos = 0
        while pos < body_end:
            e = min(body_end, pos + eff_chunk)
            chunk_ids = torch.tensor([prompt_ids[pos:e]], dtype=torch.long, device=self.device)
            attn_mask = torch.ones((1, e), dtype=torch.long, device=self.device)
            pos_ids = torch.arange(pos, e, dtype=torch.long, device=self.device).unsqueeze(0)
            kw: dict[str, Any] = dict(
                input_ids=chunk_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=pkv,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            if self._accepts_cache_pos:
                kw["cache_position"] = torch.arange(pos, e, dtype=torch.long, device=self.device)
            if self._accepts_l2k:
                kw["logits_to_keep"] = 1
            out = self.model(**kw)
            pkv = out.past_key_values
            del out
            pos = e
        return pkv

    def _safe_clone_pkv(self, base_pkv: Any, prompt_ids: list[int]) -> Any:
        try:
            return copy.deepcopy(base_pkv)
        except Exception:
            return self.prefill_cache(prompt_ids)

    @staticmethod
    def _sample_token(logits_1d: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator) -> int:
        if temperature <= 0.0:
            return int(torch.argmax(logits_1d).item())
        scaled = logits_1d.float() / temperature
        probs = F.softmax(scaled, dim=-1)
        if top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            mask = (cum_p - sorted_p) > top_p
            sorted_p[mask] = 0.0
            s = sorted_p.sum()
            if s > 0:
                sorted_p /= s
            pick = torch.multinomial(sorted_p, num_samples=1, generator=gen)
            return int(sorted_idx[pick].item())
        return int(torch.multinomial(probs, num_samples=1, generator=gen).item())

    @torch.inference_mode()
    def trace_step0_and_decode(
        self,
        prompt_ids: list[int],
        zone_ids: torch.Tensor,
        gold_tok0: int,
        max_new_tokens: int = 36,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Stage 1: Prefill -> Step-0 exact frozen-RMSNorm DLA + attention zones + greedy decode."""
        T_prompt = len(prompt_ids)
        pkv = self.prefill_cache(prompt_ids)
        recorder = UniversalLayerRecorder(self.layers)
        L = self.num_layers
        late_start = int(round(L * 0.70))
        already_scaled = hasattr(self.embed_tokens, "embed_scale") or ("Scaled" in type(self.embed_tokens).__name__)

        # Step 0 forward (eager if output_attentions supported, else fast sdpa while still capturing exact DLA!)
        if self.supports_output_attentions:
            self._set_attn_impl("eager")
        inp = torch.tensor([[prompt_ids[-1]]], dtype=torch.long, device=self.device)
        attn_mask = torch.ones((1, T_prompt), dtype=torch.long, device=self.device)
        pos_ids = torch.tensor([[T_prompt - 1]], dtype=torch.long, device=self.device)

        recorder.reset_step()
        recorder.enabled = True
        raw_emb = self.embed_tokens(inp).detach()
        embed_vec = (raw_emb if already_scaled else (raw_emb * self.embed_scale))[0, -1].detach()

        kw: dict[str, Any] = dict(
            input_ids=inp,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
            output_attentions=self.supports_output_attentions,
            output_hidden_states=False,
            return_dict=True,
        )
        if self._accepts_cache_pos:
            kw["cache_position"] = torch.tensor([T_prompt - 1], dtype=torch.long, device=self.device)
        try:
            out = self.model(**kw)
        finally:
            recorder.enabled = False
            recorder.close()

        pkv = out.past_key_values
        logits0 = out.logits[0, -1].detach()
        resid_final = recorder.resid_out[-1][0, -1].detach()
        attn_vecs = [a[0, -1].detach() for a in recorder.attn_out]
        mlp_vecs = [m[0, -1].detach() for m in recorder.mlp_out]
        resid_vecs = [r[0, -1].detach() for r in recorder.resid_out]

        # Top boilerplate opener at Step 0
        if self.boiler_ids_zh:
            b_logits = logits0[self.boiler_ids_zh]
            boiler_top = int(self.boiler_ids_zh[int(torch.argmax(b_logits).item())])
        else:
            boiler_top = 0

        components = [embed_vec] + attn_vecs + mlp_vecs
        dla = self.compute_dla(resid_final, components, [gold_tok0, boiler_top])
        a_g = [dla[1 + l][0] for l in range(L)]
        a_b = [dla[1 + l][1] for l in range(L)]
        m_g = [dla[1 + L + l][0] for l in range(L)]
        m_b = [dla[1 + L + l][1] for l in range(L)]

        A_net = float(sum(x - y for x, y in zip(a_g, a_b)))
        M_net = float(sum(y - x for x, y in zip(m_g, m_b)))
        late_attn_gold = float(sum(a_g[late_start:]))
        late_mlp_boiler = float(sum(m_b[late_start:]))
        z_exact = float((logits0[gold_tok0] - logits0[boiler_top]).item())

        # Audit exact DLA closure against pre-softcap (or exact) logits
        dla_sum_g = float(sum(row[0] for row in dla))
        dla_sum_b = float(sum(row[1] for row in dla))
        if self.final_logit_softcapping:
            sc = float(self.final_logit_softcapping)
            pred_g = sc * math.tanh(dla_sum_g / sc)
            pred_b = sc * math.tanh(dla_sum_b / sc)
        else:
            pred_g, pred_b = dla_sum_g, dla_sum_b
        closure_err = 0.5 * (abs(pred_g - float(logits0[gold_tok0].item())) + abs(pred_b - float(logits0[boiler_top].item())))

        # Step-0 attention zone mass (if available)
        w_sys = w_evid = w_bos = None
        if self.supports_output_attentions and out.attentions is not None:
            attn_lh_t = self.align_attn_to_len(out.attentions, T_prompt).float()
            one_hot = F.one_hot(zone_ids, num_classes=len(ZONES)).float()
            zm = torch.matmul(attn_lh_t, one_hot).mean(dim=(0, 1))
            w_bos = round(float(zm[ZONE_TO_IDX["bos_sink"]].item() * 100.0), 4)
            w_sys = round(float(zm[ZONE_TO_IDX["system"]].item() * 100.0), 4)
            w_evid = round(float(zm[ZONE_TO_IDX["evidence"]].item() * 100.0), 4)
            del attn_lh_t, one_hot, zm

        del out

        # Fast greedy decode remaining tokens in SDPA
        self._set_attn_impl("sdpa" if self.supports_dynamic_attn else "eager")
        eos_set = set(self.eos_ids)
        next_tok = int(torch.argmax(logits0).item())
        gen_ids: list[int] = []
        cur_pos = T_prompt
        if next_tok not in eos_set:
            gen_ids.append(next_tok)
            cur_tok = next_tok
            for _ in range(max_new_tokens - 1):
                inp_d = torch.tensor([[cur_tok]], dtype=torch.long, device=self.device)
                mask_d = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
                pos_d = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
                kw_d: dict[str, Any] = dict(
                    input_ids=inp_d, attention_mask=mask_d, position_ids=pos_d,
                    past_key_values=pkv, use_cache=True, output_attentions=False, return_dict=True,
                )
                if self._accepts_cache_pos:
                    kw_d["cache_position"] = torch.tensor([cur_pos], dtype=torch.long, device=self.device)
                out_d = self.model(**kw_d)
                pkv = out_d.past_key_values
                nt = int(torch.argmax(out_d.logits[0, -1]).item())
                del out_d
                if nt in eos_set:
                    break
                gen_ids.append(nt)
                cur_tok = nt
                cur_pos += 1

        del pkv
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        vecs = {
            "mlp_out": torch.stack([v.to(dtype=torch.float16, device="cpu") for v in mlp_vecs], dim=0),
            "attn_out": torch.stack([v.to(dtype=torch.float16, device="cpu") for v in attn_vecs], dim=0),
            "resid_out": torch.stack([v.to(dtype=torch.float16, device="cpu") for v in resid_vecs], dim=0),
        }
        meta = {
            "prompt_tokens": T_prompt,
            "gen_tokens": len(gen_ids),
            "raw_output": raw,
            "A_net": round(A_net, 4),
            "M_net": round(M_net, 4),
            "z_exact": round(z_exact, 4),
            "late_attn_gold": round(late_attn_gold, 4),
            "late_mlp_boiler": round(late_mlp_boiler, 4),
            "dla_closure_err": round(closure_err, 5),
            "w_bos_pct": w_bos,
            "w_sys_pct": w_sys,
            "w_evid_pct": w_evid,
        }
        return meta, vecs

    @torch.inference_mode()
    def decode_from_cache(
        self,
        base_pkv: Any,
        prompt_ids: list[int],
        max_new_tokens: int = 36,
        steer_ctrl: UniversalSteeringController | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        clone_cache: bool = True,
    ) -> tuple[str, int]:
        """Fast decoding from prefilled cache[0 : T-1] with optional steering & greedy/top-p sampling."""
        T_prompt = len(prompt_ids)
        pkv = self._safe_clone_pkv(base_pkv, prompt_ids) if clone_cache else base_pkv
        self._set_attn_impl("sdpa" if self.supports_dynamic_attn else "eager")
        eos_set = set(self.eos_ids)
        gen = torch.Generator(device=self.device).manual_seed(seed)

        cur_tok = prompt_ids[-1]
        cur_pos = T_prompt - 1
        gen_ids: list[int] = []

        if steer_ctrl is not None:
            steer_ctrl.reset_for_new_sample()

        try:
            for step_idx in range(max_new_tokens):
                if steer_ctrl is not None:
                    steer_ctrl.step_idx = step_idx
                inp = torch.tensor([[cur_tok]], dtype=torch.long, device=self.device)
                mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
                pos = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
                kw: dict[str, Any] = dict(
                    input_ids=inp, attention_mask=mask, position_ids=pos,
                    past_key_values=pkv, use_cache=True, output_attentions=False, return_dict=True,
                )
                if self._accepts_cache_pos:
                    kw["cache_position"] = torch.tensor([cur_pos], dtype=torch.long, device=self.device)
                out = self.model(**kw)
                pkv = out.past_key_values
                next_tok = self._sample_token(out.logits[0, -1], temperature, top_p, gen)
                del out
                if next_tok in eos_set:
                    break
                gen_ids.append(next_tok)
                cur_tok = next_tok
                cur_pos += 1
        finally:
            if steer_ctrl is not None:
                steer_ctrl.reset_for_new_sample()
            del pkv

        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), len(gen_ids)


# ==============================================================================
# 3. CHECKPOINT / FIT / STAGE RUNNERS
# ==============================================================================
def _load_done(p: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    r = json.loads(ln)
                    done[r["key"]] = r
                except Exception:
                    pass
    return done


def _append(p: Path, rec: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _cosine_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    den = float((af.norm() * bf.norm()).item())
    return float(torch.dot(af, bf).item() / den) if den > 1e-12 else 0.0


def _bin10(vals: list[float]) -> list[float]:
    n = len(vals)
    if n == 0:
        return [0.0] * 10
    out = []
    for b in range(10):
        i0 = int(math.floor(b * n / 10.0))
        i1 = max(i0 + 1, int(math.ceil((b + 1) * n / 10.0)))
        sl = vals[i0 : min(i1, n)]
        out.append(round(sum(sl) / len(sl), 4))
    return out


def run_stage1_whitebox(
    adapter: UniversalModelAdapter,
    mcfg: dict[str, Any],
    d2_items: list[dict[str, Any]],
    mdir: Path,
    resume: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor]]:
    """Stage 1: D2[0:20] multi-budget white-box DLA + behavioral sweep + Step-0 vector extraction."""
    jsonl_p = mdir / "stage1_whitebox.jsonl"
    vec_p = mdir / "step0_vectors.pt"
    done = _load_done(jsonl_p) if resume else {}
    recs = list(done.values())
    saved_vecs: dict[str, dict[str, torch.Tensor]] = (
        torch.load(vec_p, map_location="cpu", weights_only=False) if (resume and vec_p.exists()) else {}
    )

    budgets = list(mcfg["stage1_budgets"])
    tail_b = int(mcfg["default_steer_budget"])
    t0 = time.time()

    # Run baseline across all Stage 1 budgets + tail_schema at tail_b
    plan: list[tuple[int, str]] = [(b, "baseline") for b in budgets] + [(tail_b, "tail_schema")]

    for B, arm in plan:
        try:
            for idx, it in enumerate(d2_items[:20]):
                key = f"s1_i{idx:02d}_B{B}_{arm}"
                if key in done and (arm != "baseline" or key in saved_vecs):
                    continue
                prompt_text, zones = build_d2_prompt(adapter.tokenizer, it, B, arm=arm, disable_thinking=mcfg["disable_thinking"])
                prompt_ids, tok_recs = tag_prompt_tokens(adapter.tokenizer, prompt_text, zone_texts=zones)
                zone_ids = torch.tensor([r["zone_id"] for r in tok_recs], dtype=torch.long, device=adapter.device)
                golds = _get_golds(it)
                g0_ids = adapter.tokenizer.encode(golds[0], add_special_tokens=False) if golds else []
                gold_tok0 = int(g0_ids[0]) if g0_ids else 0

                meta, vecs = adapter.trace_step0_and_decode(prompt_ids, zone_ids, gold_tok0, max_new_tokens=36)
                sc = score_d2_unified(meta["raw_output"], golds)
                rec = {
                    "stage": "S1",
                    "key": key,
                    "model": mcfg["tag"],
                    "item_idx": idx,
                    "sid": str(it.get("sid", idx)),
                    "budget": B,
                    "arm": arm,
                    **meta,
                    **sc,
                }
                _append(jsonl_p, rec)
                done[key] = rec
                recs.append(rec)
                if arm == "baseline":
                    saved_vecs[key] = vecs
            torch.save(saved_vecs, vec_p)
            sub = [r for r in recs if r["budget"] == B and r["arm"] == arm]
            if sub:
                print(
                    f"[S1:{mcfg['tag']}] B={B:5d} {arm:11s} (n={len(sub):2d}) | "
                    f"F1={100*np.mean([r['f1'] for r in sub]):5.1f}% | Rec={100*np.mean([r['full_rec'] for r in sub]):5.1f}% | "
                    f"Boil={100*np.mean([r['is_boiler'] for r in sub]):5.1f}% | z={np.mean([r['z_exact'] for r in sub]):+6.2f} | "
                    f"M={np.mean([r['M_net'] for r in sub]):+6.2f} | clos={np.mean([r['dla_closure_err'] for r in sub]):.4f} | "
                    f"t={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )
        except Exception as e_b:
            print(f"[ERROR-SKIP] S1:{mcfg['tag']} B={B} {arm} failed ({e_b}); saving partial & continuing...", flush=True)
            traceback.print_exc()
            torch.save(saved_vecs, vec_p)
            gc.collect()
            torch.cuda.empty_cache()

    # Fit v_len_mlp / v_len_attn from D2[0:20] (long vs 512) + compute 10-bin depth cosine!
    steer_b = int(mcfg["default_steer_budget"])
    if mcfg.get("auto_pick_steer_budget", False):
        # Prefer 16k if it already drifts (Boil>=15% or F1 drop >=8pt vs 1.7k), else check 30k!
        b17 = [r for r in recs if r["budget"] == 1700 and r["arm"] == "baseline"]
        f1_short = float(np.mean([r["f1"] for r in b17])) if b17 else 0.65
        for cand_b in (16000, 30000):
            bc = [r for r in recs if r["budget"] == cand_b and r["arm"] == "baseline"]
            if bc:
                boil_c = float(np.mean([r["is_boiler"] for r in bc]))
                f1_c = float(np.mean([r["f1"] for r in bc]))
                if boil_c >= 0.15 or (f1_short - f1_c) >= 0.08:
                    steer_b = cand_b
                    break
        else:
            steer_b = max(budgets)

    dm_list, da_list, rcos_layers, mcos_layers = [], [], [], []
    for idx in range(20):
        k_s = f"s1_i{idx:02d}_B512_baseline"
        k_l = f"s1_i{idx:02d}_B{steer_b}_baseline"
        if k_s in saved_vecs and k_l in saved_vecs:
            vs, vl = saved_vecs[k_s], saved_vecs[k_l]
            dm_list.append(vl["mlp_out"].float() - vs["mlp_out"].float())
            da_list.append(vl["attn_out"].float() - vs["attn_out"].float())
            rcos_layers.append([_cosine_1d(vl["resid_out"][l], vs["resid_out"][l]) for l in range(adapter.num_layers)])
            mcos_layers.append([_cosine_1d(vl["mlp_out"][l], vs["mlp_out"][l]) for l in range(adapter.num_layers)])

    if not dm_list:
        raise RuntimeError(f"Could not build Step-0 drift vectors for {mcfg['tag']} (512 vs {steer_b})")

    bundle = {
        "steer_budget": steer_b,
        "v_len_mlp": torch.stack(dm_list, dim=0).mean(dim=0),
        "v_len_attn": torch.stack(da_list, dim=0).mean(dim=0),
        "depth_rcos_10bin": _bin10(np.mean(rcos_layers, axis=0).tolist()),
        "depth_mcos_10bin": _bin10(np.mean(mcos_layers, axis=0).tolist()),
    }
    torch.save(bundle, mdir / "drift_vectors.pt")
    print(
        f"[S1-VEC:{mcfg['tag']}] Fitted v_len (512->{steer_b}, n={len(dm_list)}) | "
        f"r_cos(10-bin)={bundle['depth_rcos_10bin']} | m_cos(10-bin)={bundle['depth_mcos_10bin']}",
        flush=True,
    )
    return recs, bundle


def run_stage2_steering(
    adapter: UniversalModelAdapter,
    mcfg: dict[str, Any],
    d2_items: list[dict[str, Any]],
    bundle: dict[str, Any],
    mdir: Path,
    resume: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Stage 2: Strictly held-out D2[20:100] (N=80) Bidirectional Causal Steering + Prompt Baseline."""
    steer_b = int(bundle["steer_budget"])
    v_mlp = bundle["v_len_mlp"]
    v_attn = bundle["v_len_attn"]
    L = adapter.num_layers
    late_layers = resolve_layer_band("late", L)
    mid_layers = resolve_layer_band("mid", L)
    early_layers = resolve_layer_band("early", L)

    fwd_jsonl = mdir / f"stage2_steer_fwd_B{steer_b}.jsonl"
    rev_jsonl = mdir / f"stage2_steer_rev_B512_from{steer_b}.jsonl"
    done_fwd = _load_done(fwd_jsonl) if resume else {}
    done_rev = _load_done(rev_jsonl) if resume else {}
    fwd_recs = list(done_fwd.values())
    rev_recs = list(done_rev.values())

    test_items = d2_items[20:100]
    t0 = time.time()

    # --- Forward Suite @ steer_budget (cap=36 + cap256 on baseline & -1.0v!) ---
    fwd_arms = [
        {"name": "00_baseline", "kind": "none", "cap": 36},
        {"name": "01_late_mlp_neg05", "kind": "mlp", "layers": late_layers, "alpha": 0.5, "rand": False, "cap": 36},
        {"name": "02_late_mlp_neg10", "kind": "mlp", "layers": late_layers, "alpha": 1.0, "rand": False, "cap": 36},
        {"name": "03_late_mlp_neg15", "kind": "mlp", "layers": late_layers, "alpha": 1.5, "rand": False, "cap": 36},
        {"name": "04_mid_mlp_neg10", "kind": "mlp", "layers": mid_layers, "alpha": 1.0, "rand": False, "cap": 36},
        {"name": "05_ctrl_early_mlp", "kind": "mlp", "layers": early_layers, "alpha": 1.0, "rand": False, "cap": 36},
        {"name": "06_ctrl_late_attn", "kind": "attn", "layers": late_layers, "alpha": 1.0, "rand": False, "cap": 36},
        {"name": "07_ctrl_random", "kind": "mlp", "layers": late_layers, "alpha": 1.0, "rand": True, "cap": 36},
        {"name": "08_cap256_baseline", "kind": "none", "cap": 256},
        {"name": "09_cap256_late_mlp_neg10", "kind": "mlp", "layers": late_layers, "alpha": 1.0, "rand": False, "cap": 256},
    ]

    print(f"[S2-FWD:{mcfg['tag']}] Running N={len(test_items)} held-out items @ B={steer_b} ({len(fwd_arms)} arms + tail_schema)...", flush=True)
    for rel_i, it in enumerate(test_items):
        idx = 20 + rel_i
        need_arms = [a for a in fwd_arms if f"fwd_i{idx:03d}_{a['name']}" not in done_fwd]
        if need_arms:
            prompt_text, _ = build_d2_prompt(adapter.tokenizer, it, steer_b, arm="baseline", disable_thinking=mcfg["disable_thinking"])
            prompt_ids = adapter.tokenizer.encode(prompt_text, add_special_tokens=False)
            base_pkv = adapter.prefill_cache(prompt_ids)
            for arm in need_arms:
                key = f"fwd_i{idx:03d}_{arm['name']}"
                if arm["kind"] == "none":
                    raw, gtok = adapter.decode_from_cache(base_pkv, prompt_ids, max_new_tokens=arm["cap"], clone_cache=True)
                else:
                    vec_use = v_mlp if arm["kind"] == "mlp" else v_attn
                    ctrl = UniversalSteeringController(
                        adapter.layers, vec_use, arm["layers"], sublayer=arm["kind"],
                        alpha=arm["alpha"], control_random=arm["rand"], random_seed=1234,
                        device=adapter.device, model_dtype=adapter.dtype,
                    )
                    with ctrl:
                        raw, gtok = adapter.decode_from_cache(
                            base_pkv, prompt_ids, max_new_tokens=arm["cap"], steer_ctrl=ctrl, clone_cache=True
                        )
                sc = score_d2_unified(raw, _get_golds(it))
                rec = {
                    "stage": "S2_FWD", "key": key, "model": mcfg["tag"], "item_idx": idx, "sid": str(it.get("sid", idx)),
                    "budget": steer_b, "arm": arm["name"], "cap": arm["cap"], "gen_tokens": gtok, "raw_output": raw, **sc,
                }
                _append(fwd_jsonl, rec)
                done_fwd[key] = rec
                fwd_recs.append(rec)
            del base_pkv

        # Also run prompt-level tail_schema upper bound on the exact same N=80 items!
        k_ts = f"fwd_i{idx:03d}_10_prompt_tail_schema"
        if k_ts not in done_fwd:
            pt_ts, _ = build_d2_prompt(adapter.tokenizer, it, steer_b, arm="tail_schema", disable_thinking=mcfg["disable_thinking"])
            ids_ts = adapter.tokenizer.encode(pt_ts, add_special_tokens=False)
            pkv_ts = adapter.prefill_cache(ids_ts)
            raw_ts, gtok_ts = adapter.decode_from_cache(pkv_ts, ids_ts, max_new_tokens=36, clone_cache=False)
            sc_ts = score_d2_unified(raw_ts, _get_golds(it))
            rec_ts = {
                "stage": "S2_FWD", "key": k_ts, "model": mcfg["tag"], "item_idx": idx, "sid": str(it.get("sid", idx)),
                "budget": steer_b, "arm": "10_prompt_tail_schema", "cap": 36, "gen_tokens": gtok_ts, "raw_output": raw_ts, **sc_ts,
            }
            _append(fwd_jsonl, rec_ts)
            done_fwd[k_ts] = rec_ts
            fwd_recs.append(rec_ts)

        if (rel_i + 1) % 20 == 0 or (rel_i + 1) == len(test_items):
            print(f"  [S2-FWD:{mcfg['tag']}] {rel_i+1}/{len(test_items)} done | t={(time.time()-t0)/60:.1f}m", flush=True)

    # --- Reverse Suite @ 512 (Bidirectional Sufficiency!) ---
    rev_arms = [
        {"name": "r00_baseline_512", "kind": "none"},
        {"name": "r01_late_mlp_pos10", "kind": "mlp", "layers": late_layers, "alpha": -1.0, "rand": False},
        {"name": "r02_late_mlp_pos15", "kind": "mlp", "layers": late_layers, "alpha": -1.5, "rand": False},
        {"name": "r03_ctrl_random_pos15", "kind": "mlp", "layers": late_layers, "alpha": -1.5, "rand": True},
    ]
    print(f"[S2-REV:{mcfg['tag']}] Running N={len(test_items)} held-out items @ B=512 ({len(rev_arms)} arms)...", flush=True)
    for rel_i, it in enumerate(test_items):
        idx = 20 + rel_i
        need_r = [a for a in rev_arms if f"rev_i{idx:03d}_{a['name']}" not in done_rev]
        if not need_r:
            continue
        pt, _ = build_d2_prompt(adapter.tokenizer, it, 512, arm="baseline", disable_thinking=mcfg["disable_thinking"])
        pids = adapter.tokenizer.encode(pt, add_special_tokens=False)
        base_pkv = adapter.prefill_cache(pids)
        for arm in need_r:
            key = f"rev_i{idx:03d}_{arm['name']}"
            if arm["kind"] == "none":
                raw, gtok = adapter.decode_from_cache(base_pkv, pids, max_new_tokens=36, clone_cache=True)
            else:
                ctrl = UniversalSteeringController(
                    adapter.layers, v_mlp, arm["layers"], sublayer="mlp",
                    alpha=arm["alpha"], control_random=arm["rand"], random_seed=1234,
                    device=adapter.device, model_dtype=adapter.dtype,
                )
                with ctrl:
                    raw, gtok = adapter.decode_from_cache(base_pkv, pids, max_new_tokens=36, steer_ctrl=ctrl, clone_cache=True)
            sc = score_d2_unified(raw, _get_golds(it))
            rec = {
                "stage": "S2_REV", "key": key, "model": mcfg["tag"], "item_idx": idx, "sid": str(it.get("sid", idx)),
                "budget": 512, "arm": arm["name"], "cap": 36, "gen_tokens": gtok, "raw_output": raw, **sc,
            }
            _append(rev_jsonl, rec)
            done_rev[key] = rec
            rev_recs.append(rec)
        del base_pkv

    return {"fwd": fwd_recs, "rev": rev_recs}


def run_stage3_sampling(
    adapter: UniversalModelAdapter,
    mcfg: dict[str, Any],
    d2_items: list[dict[str, Any]],
    bundle: dict[str, Any],
    mdir: Path,
    seeds: tuple[int, ...] = (101, 202, 303),
    temperature: float = 0.7,
    top_p: float = 0.9,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Stage 3: 3-Seed Sampling Robustness (temp=0.7, top_p=0.9) on D2[20:100] (N=80)."""
    steer_b = int(bundle["steer_budget"])
    v_mlp = bundle["v_len_mlp"]
    late_layers = resolve_layer_band("late", adapter.num_layers)
    jsonl_p = mdir / f"stage3_sampling_B{steer_b}.jsonl"
    done = _load_done(jsonl_p) if resume else {}
    recs = list(done.values())

    test_items = d2_items[20:100]
    t0 = time.time()
    print(
        f"[S3-SAMP:{mcfg['tag']}] 3-seed sampling (T={temperature}, p={top_p}) on N={len(test_items)} @ B={steer_b}...",
        flush=True,
    )
    for rel_i, it in enumerate(test_items):
        idx = 20 + rel_i
        need_base = [sd for sd in seeds if f"samp_i{idx:03d}_sd{sd}_baseline" not in done or f"samp_i{idx:03d}_sd{sd}_late_mlp_neg10" not in done]
        if need_base:
            pt, _ = build_d2_prompt(adapter.tokenizer, it, steer_b, arm="baseline", disable_thinking=mcfg["disable_thinking"])
            pids = adapter.tokenizer.encode(pt, add_special_tokens=False)
            base_pkv = adapter.prefill_cache(pids)
            for sd in seeds:
                k0 = f"samp_i{idx:03d}_sd{sd}_baseline"
                if k0 not in done:
                    raw, gtok = adapter.decode_from_cache(
                        base_pkv, pids, max_new_tokens=36, temperature=temperature, top_p=top_p,
                        seed=sd * 10000 + idx, clone_cache=True,
                    )
                    rec = {
                        "stage": "S3_SAMP", "key": k0, "model": mcfg["tag"], "item_idx": idx, "sid": str(it.get("sid", idx)),
                        "budget": steer_b, "seed": sd, "arm": "baseline", "gen_tokens": gtok, "raw_output": raw,
                        **score_d2_unified(raw, _get_golds(it)),
                    }
                    _append(jsonl_p, rec)
                    done[k0] = rec
                    recs.append(rec)
                k1 = f"samp_i{idx:03d}_sd{sd}_late_mlp_neg10"
                if k1 not in done:
                    ctrl = UniversalSteeringController(
                        adapter.layers, v_mlp, late_layers, sublayer="mlp", alpha=1.0,
                        device=adapter.device, model_dtype=adapter.dtype,
                    )
                    with ctrl:
                        raw, gtok = adapter.decode_from_cache(
                            base_pkv, pids, max_new_tokens=36, steer_ctrl=ctrl, temperature=temperature, top_p=top_p,
                            seed=sd * 10000 + idx, clone_cache=True,
                        )
                    rec = {
                        "stage": "S3_SAMP", "key": k1, "model": mcfg["tag"], "item_idx": idx, "sid": str(it.get("sid", idx)),
                        "budget": steer_b, "seed": sd, "arm": "late_mlp_neg10", "gen_tokens": gtok, "raw_output": raw,
                        **score_d2_unified(raw, _get_golds(it)),
                    }
                    _append(jsonl_p, rec)
                    done[k1] = rec
                    recs.append(rec)
            del base_pkv

        need_ts = [sd for sd in seeds if f"samp_i{idx:03d}_sd{sd}_tail_schema" not in done]
        if need_ts:
            pt_ts, _ = build_d2_prompt(adapter.tokenizer, it, steer_b, arm="tail_schema", disable_thinking=mcfg["disable_thinking"])
            ids_ts = adapter.tokenizer.encode(pt_ts, add_special_tokens=False)
            pkv_ts = adapter.prefill_cache(ids_ts)
            for sd in need_ts:
                k2 = f"samp_i{idx:03d}_sd{sd}_tail_schema"
                raw, gtok = adapter.decode_from_cache(
                    pkv_ts, ids_ts, max_new_tokens=36, temperature=temperature, top_p=top_p,
                    seed=sd * 10000 + idx, clone_cache=True,
                )
                rec = {
                    "stage": "S3_SAMP", "key": k2, "model": mcfg["tag"], "item_idx": idx, "sid": str(it.get("sid", idx)),
                    "budget": steer_b, "seed": sd, "arm": "tail_schema", "gen_tokens": gtok, "raw_output": raw,
                    **score_d2_unified(raw, _get_golds(it)),
                }
                _append(jsonl_p, rec)
                done[k2] = rec
                recs.append(rec)
            del pkv_ts

        if (rel_i + 1) % 20 == 0 or (rel_i + 1) == len(test_items):
            print(f"  [S3-SAMP:{mcfg['tag']}] {rel_i+1}/{len(test_items)} done | t={(time.time()-t0)/60:.1f}m", flush=True)

    return recs


# ==============================================================================
# 4. MASTER SUMMARY REPORT + COMPACT ARCHIVE
# ==============================================================================
def _summarize_steering_suite(recs: list[dict[str, Any]], base_arm: str) -> dict[str, Any]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in recs:
        by_arm[r["arm"]][int(r["item_idx"])] = r
    base_map = by_arm.get(base_arm, {})
    out: dict[str, Any] = {}
    for arm in sorted(by_arm.keys()):
        amap = by_arm[arm]
        items = sorted(amap.keys())
        n = len(items)
        f1s = [amap[i]["f1"] * 100.0 for i in items]
        recs_full = [amap[i]["full_rec"] * 100.0 for i in items]
        subs = [amap[i]["subhit"] * 100.0 for i in items]
        toks = [float(amap[i]["gen_tokens"]) for i in items]
        boils = [amap[i]["is_boiler"] * 100.0 for i in items]
        stat: dict[str, Any] = {
            "n": n,
            "f1": round(float(np.mean(f1s)), 2),
            "full_rec": round(float(np.mean(recs_full)), 2),
            "subhit": round(float(np.mean(subs)), 2),
            "tok": round(float(np.mean(toks)), 2),
            "boil_pct": round(float(np.mean(boils)), 1),
        }
        ref_arm = "08_cap256_baseline" if ("cap256" in arm and "08_cap256_baseline" in by_arm) else base_arm
        ref_map = by_arm.get(ref_arm, {})
        if arm != ref_arm and ref_map:
            common = [i for i in items if i in ref_map]
            if common:
                df1, pf1, _, _ = _paired_boot_4([ref_map[i]["f1"] * 100.0 for i in common], [amap[i]["f1"] * 100.0 for i in common])
                dtok, ptok, _, _ = _paired_boot_4([float(ref_map[i]["gen_tokens"]) for i in common], [float(amap[i]["gen_tokens"]) for i in common])
                stat["delta_f1"] = round(df1, 2)
                stat["p_f1"] = round(pf1, 4)
                stat["delta_tok"] = round(dtok, 2)
                stat["p_tok"] = round(ptok, 4)
        out[arm] = stat
    return out


def _summarize_sampling(recs: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm_seed: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_arm_seed[r["arm"]][int(r["seed"])].append(r)
    out: dict[str, Any] = {}
    for arm, smap in sorted(by_arm_seed.items()):
        seed_f1s, seed_boils, seed_toks, seed_recs = [], [], [], []
        for sd, lst in sorted(smap.items()):
            seed_f1s.append(float(np.mean([x["f1"] * 100.0 for x in lst])))
            seed_boils.append(float(np.mean([x["is_boiler"] * 100.0 for x in lst])))
            seed_toks.append(float(np.mean([x["gen_tokens"] for x in lst])))
            seed_recs.append(float(np.mean([x["full_rec"] * 100.0 for x in lst])))
        out[arm] = {
            "n_seeds": len(smap),
            "f1_mean": round(float(np.mean(seed_f1s)), 2),
            "f1_sd": round(float(np.std(seed_f1s)), 2),
            "full_rec_mean": round(float(np.mean(seed_recs)), 2),
            "boil_mean": round(float(np.mean(seed_boils)), 1),
            "boil_sd": round(float(np.std(seed_boils)), 1),
            "tok_mean": round(float(np.mean(seed_toks)), 2),
        }
    return out


def build_final_report(out_dir: Path, master: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("=" * 96)
    lines.append("PAPER 1 NEXT-GENERATION SUITE SUMMARY REPORT (2025/2026 Models + Cross-Family Causal + Sampling)")
    lines.append("=" * 96)
    for mtag, mdata in master.get("models", {}).items():
        lines.append(f"\n>>> MODEL: {mtag} ({mdata.get('model_dir', '')}) | status={mdata.get('status')}")
        if mdata.get("error"):
            lines.append(f"    [SKIPPED ERROR]: {mdata['error']}")
        if "stage1" in mdata:
            lines.append("  [Stage 1: D2[0:20] White-Box Unified Harness]")
            for k, st in mdata["stage1"].items():
                lines.append(
                    f"    {k:18s} (n={st['n']:2d}) | F1={st['f1']:5.1f}% Rec={st['full_rec']:5.1f}% Boil={st['boil_pct']:5.1f}% | "
                    f"A={st['A_net']:+6.2f} M={st['M_net']:+6.2f} z={st['z_exact']:+6.2f} | clos={st['closure']:.4f}"
                )
        if "stage2_fwd" in mdata:
            lines.append(f"  [Stage 2-FWD: Held-Out D2[20:100] @ B={mdata.get('steer_budget')}]")
            for arm, st in mdata["stage2_fwd"].items():
                df = f" ({st['delta_f1']:+.2f}, p={st['p_f1']:.4f})" if "delta_f1" in st else ""
                lines.append(
                    f"    {arm:26s} | F1={st['f1']:5.2f}%{df:24s} | Rec={st['full_rec']:5.1f}% | Tok={st['tok']:5.2f} | Boil={st['boil_pct']:5.1f}%"
                )
        if "stage2_rev" in mdata:
            lines.append("  [Stage 2-REV: Held-Out D2[20:100] @ B=512 (Bidirectional Sufficiency)]")
            for arm, st in mdata["stage2_rev"].items():
                df = f" ({st['delta_f1']:+.2f}, p={st['p_f1']:.4f})" if "delta_f1" in st else ""
                lines.append(
                    f"    {arm:26s} | F1={st['f1']:5.2f}%{df:24s} | Tok={st['tok']:5.2f} | Boil={st['boil_pct']:5.1f}%"
                )
        if "stage3_sampling" in mdata:
            lines.append("  [Stage 3: 3-Seed Sampling Robustness (T=0.7, top_p=0.9, N=80)]")
            for arm, st in mdata["stage3_sampling"].items():
                lines.append(
                    f"    {arm:18s} | F1={st['f1_mean']:5.2f}±{st['f1_sd']:.2f}% | Rec={st['full_rec_mean']:5.1f}% | "
                    f"Boil={st['boil_mean']:5.1f}±{st['boil_sd']:.1f}% | Tok={st['tok_mean']:5.2f}"
                )
    txt = "\n".join(lines) + "\n"
    (out_dir / "NEXTGEN_SUMMARY_REPORT.txt").write_text(txt, encoding="utf-8")
    (out_dir / "nextgen_master_summary.json").write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + txt, flush=True)


def pack_archive(out_dir: Path, tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.suffix in (".txt", ".json", ".jsonl", ".log"):
                tf.add(p, arcname=str(p.relative_to(out_dir)))
    sz_mb = tar_path.stat().st_size / (1024 * 1024)
    print(f"[PACK] Ready: {tar_path} ({sz_mb:.2f} MB)", flush=True)


# ==============================================================================
# 5. MODEL ROSTER & MAIN ORCHESTRATOR (WITH PER-MODEL & PER-STAGE ERROR-SKIP!)
# ==============================================================================
MODEL_ROSTER: list[dict[str, Any]] = [
    {
        "tag": "gemma2_9b",
        "dir_name": "gemma-2-9b-it",
        "trust_remote_code": False,
        "disable_thinking": False,
        "stage1_budgets": [512, 7500],  # Already have full 7-budget sweep; just extract unified Step-0 vectors!
        "default_steer_budget": 7500,
        "auto_pick_steer_budget": False,
        "run_stage2": True,
        "run_stage3": True,
    },
    {
        "tag": "qwen25_7b",
        "dir_name": "Qwen2.5-7B-Instruct",
        "trust_remote_code": False,
        "disable_thinking": False,
        "stage1_budgets": [512, 16000, 30000],  # Extracts 512->16k v_len + verifies unified-harness A9 @ 30k!
        "default_steer_budget": 16000,
        "auto_pick_steer_budget": False,
        "run_stage2": False,  # Already completed 4,660 runs on 7B!
        "run_stage3": True,   # 3-seed sampling robustness @ 16k!
    },
    {
        "tag": "qwen3_8b",
        "dir_name": "Qwen3-8B",
        "trust_remote_code": False,
        "disable_thinking": True,  # Non-thinking mode for fair direct extractive QA!
        "stage1_budgets": [512, 1024, 1700, 3500, 7500, 11000, 16000, 30000],
        "default_steer_budget": 16000,
        "auto_pick_steer_budget": True,
        "run_stage2": True,
        "run_stage3": True,
    },
    {
        "tag": "glm4_9b",
        "dir_name": "GLM-4-9B-0414",
        "trust_remote_code": False,
        "disable_thinking": False,
        "stage1_budgets": [512, 1024, 1700, 3500, 7500, 11000, 16000, 30000],
        "default_steer_budget": 30000,  # True Regime-III 90%-boilerplate cliff occurs at 30k!
        "auto_pick_steer_budget": False,
        "run_stage2": True,
        "run_stage3": True,
    },
    {
        "tag": "gemma3_12b",
        "dir_name": "gemma-3-12b-it",
        "trust_remote_code": False,
        "disable_thinking": False,
        "stage1_budgets": [512, 1024, 1700, 3500, 7500, 11000, 16000, 30000],
        "default_steer_budget": 16000,
        "auto_pick_steer_budget": True,
        "run_stage2": True,
        "run_stage3": True,
    },
    {
        "tag": "moonlight_16b",
        "dir_name": "Moonlight-16B-A3B-Instruct",
        "trust_remote_code": True,  # Custom DeepSeek-V3 MoE + MLA architecture
        "disable_thinking": False,
        "stage1_budgets": [512, 1024, 1700, 3500, 7500, 11000, 16000, 30000],
        "default_steer_budget": 16000,
        "auto_pick_steer_budget": True,
        "run_stage2": True,
        "run_stage3": True,
    },
]


def _find_d2_json(explicit: str | None) -> Path:
    for c in (
        explicit,
        "/media/a/AI/exp_p3_granularity/data/cliff_bench_d2_d3.json",
        "/media/a/AI/exp_p3_granularity/data/cliff_bench_d2_expanded.json",
        "/media/a/AI/exp_p3_granularity/data/cliff_bench.json",
    ):
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError("Could not find D2 benchmark JSON!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper 1 Next-Generation 6-Model Suite with Error-Skip")
    ap.add_argument("--models_root", default="/media/a/AI/exp_p3_granularity/models")
    ap.add_argument("--bench_json", default=None)
    ap.add_argument("--out_dir", default="/media/a/AI/tet_traces/paper1_nextgen_suite")
    ap.add_argument("--tar_out", default="/media/a/AI/paper1_nextgen_ready.tar.gz")
    ap.add_argument("--models", nargs="*", default=None, help="Optional subset: gemma2_9b qwen25_7b qwen3_8b glm4_9b gemma3_12b moonlight_16b")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no_skip_errors", action="store_true", default=False, help="Fail fast instead of skipping errored models/stages")
    args = ap.parse_args()

    skip_errors = not args.no_skip_errors
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    err_log = out_dir / "errors.log"

    bench_p = _find_d2_json(args.bench_json)
    bench = json.loads(bench_p.read_text(encoding="utf-8"))
    d2_items = bench["D2_multifieldqa_zh"]
    print(f"[INIT] Loaded {len(d2_items)} D2 items from {bench_p} | skip_errors={skip_errors}", flush=True)

    master: dict[str, Any] = {"models": {}, "skipped_errors": []}

    def _record_error(scope: str, exc: Exception) -> None:
        tb = traceback.format_exc()
        msg = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ERROR in {scope}: {exc}\n{tb}\n"
        print(f"\n[ERROR-SKIP] {scope}: {exc}\n", flush=True)
        with err_log.open("a", encoding="utf-8") as f:
            f.write(msg)
        master["skipped_errors"].append({"scope": scope, "error": str(exc)})
        if not skip_errors:
            raise exc

    for mcfg in MODEL_ROSTER:
        mtag = mcfg["tag"]
        if args.models and mtag not in args.models:
            continue
        mpath = Path(args.models_root) / mcfg["dir_name"]
        if not (mpath.exists() and (mpath / "config.json").exists()):
            print(f"[SKIP-MISSING] {mtag}: complete model not found at {mpath}", flush=True)
            master["models"][mtag] = {"model_dir": mcfg["dir_name"], "status": "missing"}
            continue

        mdir = out_dir / mtag
        mdir.mkdir(parents=True, exist_ok=True)
        m_summary: dict[str, Any] = {"model_dir": mcfg["dir_name"], "status": "running"}
        adapter = None

        print("\n" + "=" * 86, flush=True)
        print(f"[MODEL] Starting {mtag} ({mcfg['dir_name']}) ...", flush=True)
        print("=" * 86, flush=True)

        try:
            adapter = UniversalModelAdapter(
                str(mpath),
                trust_remote_code=mcfg["trust_remote_code"],
                disable_thinking=mcfg["disable_thinking"],
            )
        except Exception as e:
            m_summary["status"] = "load_failed_skipped"
            m_summary["error"] = str(e)
            master["models"][mtag] = m_summary
            _record_error(f"{mtag}:load", e)
            gc.collect()
            torch.cuda.empty_cache()
            continue

        bundle = None
        # --- Stage 1 ---
        try:
            s1_recs, bundle = run_stage1_whitebox(adapter, mcfg, d2_items, mdir, resume=args.resume)
            m_summary["steer_budget"] = int(bundle["steer_budget"])
            m_summary["depth_rcos_10bin"] = bundle["depth_rcos_10bin"]
            m_summary["depth_mcos_10bin"] = bundle["depth_mcos_10bin"]
            s1_tab: dict[str, Any] = {}
            by_ba: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
            for r in s1_recs:
                by_ba[(int(r["budget"]), r["arm"])].append(r)
            for (B, arm), lst in sorted(by_ba.items()):
                s1_tab[f"B{B}_{arm}"] = {
                    "n": len(lst),
                    "f1": round(float(np.mean([x["f1"] * 100.0 for x in lst])), 2),
                    "full_rec": round(float(np.mean([x["full_rec"] * 100.0 for x in lst])), 2),
                    "boil_pct": round(float(np.mean([x["is_boiler"] * 100.0 for x in lst])), 1),
                    "A_net": round(float(np.mean([x["A_net"] for x in lst])), 3),
                    "M_net": round(float(np.mean([x["M_net"] for x in lst])), 3),
                    "z_exact": round(float(np.mean([x["z_exact"] for x in lst])), 3),
                    "closure": round(float(np.mean([x["dla_closure_err"] for x in lst])), 5),
                }
            m_summary["stage1"] = s1_tab
        except Exception as e:
            m_summary["stage1_error"] = str(e)
            _record_error(f"{mtag}:stage1", e)

        # --- Stage 2 ---
        if mcfg["run_stage2"] and bundle is not None:
            try:
                s2 = run_stage2_steering(adapter, mcfg, d2_items, bundle, mdir, resume=args.resume)
                m_summary["stage2_fwd"] = _summarize_steering_suite(s2["fwd"], "00_baseline")
                m_summary["stage2_rev"] = _summarize_steering_suite(s2["rev"], "r00_baseline_512")
            except Exception as e:
                m_summary["stage2_error"] = str(e)
                _record_error(f"{mtag}:stage2", e)

        # --- Stage 3 ---
        if mcfg["run_stage3"] and bundle is not None:
            try:
                s3 = run_stage3_sampling(adapter, mcfg, d2_items, bundle, mdir, resume=args.resume)
                m_summary["stage3_sampling"] = _summarize_sampling(s3)
            except Exception as e:
                m_summary["stage3_error"] = str(e)
                _record_error(f"{mtag}:stage3", e)

        m_summary["status"] = "completed_with_skips" if any(k.endswith("_error") for k in m_summary) else "completed"
        master["models"][mtag] = m_summary

        # Save incremental report after EVERY model so partial progress is immediately inspectable!
        build_final_report(out_dir, master)

        # Release VRAM cleanly before next model
        del adapter
        gc.collect()
        torch.cuda.empty_cache()

    pack_archive(out_dir, Path(args.tar_out))

    total_min = (time.time() - t_start) / 60.0
    print("\n" + "#" * 86, flush=True)
    print(f"DONE  |  Paper 1 Next-Gen Suite finished in {total_min:.1f} min | Skipped errors: {len(master['skipped_errors'])}", flush=True)
    print(f"Archive: {args.tar_out}", flush=True)
    print("#" * 86, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("\n" + "!" * 86, flush=True)
        print("FAILED  |  Unhandled fatal exception in run_paper1_nextgen_suite.py", flush=True)
        print("!" * 86, flush=True)
        raise
