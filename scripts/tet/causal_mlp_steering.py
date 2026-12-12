"""Zero-Prompt Causal Activation Steering & Controls for Long-Context Verbosity Drift.

Tests the causal prediction of our Three-Regime Residual-Stream Takeover discovery:
  On Qwen2.5-7B-Instruct at B=16,000 (baseline prompt, ZERO prompt edits!),
  the verbosity cliff (F1 62% -> 39%, G 13 -> 32) is driven by a late-depth (70%-90%, L19-L25)
  MLP boilerplate takeover (mlp_cos drops to 0.493; Late MLP->Boiler surges +7.83 logits).

Strict Anti-Leakage & Causal Controls built in:
  1. Fit steering vectors ONLY on train traces (e.g. items 0..19 from `takeover_d2_v2`)
     using already-saved `takeover_probe.safetensors` (`step0_mlp_out` / `step0_attn_out`).
  2. Evaluate ONLY on HELD-OUT items (e.g. items 20..59 or 20..99 of D2, or cross-lingual D3!).
  3. Supports two vector sources:
       - `len_drift` (default, purest): mean(mlp_16k_base - mlp_512_base) [NEVER touches tail_schema!]
       - `arm_drift`                  : mean(mlp_16k_base - mlp_16k_tail_schema) [fixed 16k length!]
       - `len_drifted_only`           : mean(mlp_16k_base - mlp_512_base) over train items that got longer
  4. Supports two surgical operations:
       - `subtract`: m_l <- m_l - alpha * v_l                  (mean-diff subtraction / CAA)
       - `ablate`  : m_l <- m_l - alpha * <m_l, v_hat> * v_hat (directional projection removal)
  5. Built-in specificity controls:
       - Layer bands: `late` (70-90%, L19-L25) vs `early` (L3-L9) vs `mid` (L10-L18) vs `all`
       - Sublayer: `mlp` vs `attn` (proves MLP, not Attention, drives boilerplate takeover!)
       - Direction: `--control_random` (norm-matched random Gaussian direction per layer)
       - Scope: `all_decode` (Step 0 + decode tokens; never touches document prefill!) vs `step0_only`

Quickstart on Ubuntu server (takes ~3-5 minutes total for full sweep + controls on 30 held-out items):
  python causal_mlp_steering.py \
    --model_path /media/a/AI/exp_p3_granularity/models/Qwen2.5-7B-Instruct \
    --train_trace_dir /media/a/AI/tet_traces/takeover_d2_v2/Qwen2.5-7B-Instruct \
    --bench_json /media/a/AI/exp_p3_granularity/data/cliff_bench.json \
    --out_dir /media/a/AI/tet_traces/causal_steer_7b_d2 \
    --dataset D2_multifieldqa_zh \
    --budget 16000 \
    --test_start 20 --test_end 50 \
    --run_standard_suite
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import random
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from safetensors.torch import load_file as _load_safetensors
    HAS_SAFETENSORS = True
except Exception:
    HAS_SAFETENSORS = False

try:
    import jieba
    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:
    HAS_JIEBA = False

_ZH_PUNCT = set("，。、；：！？“”‘’\"'（）()《》【】[]—-·,.?!:;…～~`@#$%^&*_+=|\\/<>")
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EN_PUNCT = set(string.punctuation)

BOILER_PREFIXES_ZH = ("根据", "依据", "按照", "从材料", "从给定", "在给定", "上述", "材料中", "文中")
BOILER_PREFIXES_EN = ("based on", "according to", "from the", "in the given", "the excerpt")


def _norm_zh(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch not in _ZH_PUNCT and not ch.isspace())


def _norm_en(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in _EN_PUNCT)
    return " ".join(_EN_ARTICLES.sub(" ", s).split())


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


def score_prediction(raw: str, golds: list[str], lang: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    first_line = re.sub(r"^(?:答案|回答|Answer)\s*[:：]\s*", "", lines[0], flags=re.I).strip() if lines else ""

    def _eval(txt: str) -> tuple[float, float, float, float]:
        if lang == "zh":
            tok_fn = (lambda x: [_norm_zh(t) for t in jieba.cut(x) if _norm_zh(t)]) if HAS_JIEBA else (lambda x: list(_norm_zh(x)))
            pt = tok_fn(txt)
            best = (0.0, 0.0, 0.0)
            for g in golds:
                prf = _prf1(pt, tok_fn(g))
                if prf[2] > best[2] or (prf[2] == best[2] and prf[1] > best[1]):
                    best = prf
            np_str = _norm_zh(txt)
            sub = 1.0 if (np_str and any(_norm_zh(g) and _norm_zh(g) in np_str for g in golds)) else 0.0
        else:
            pt = _norm_en(txt).split()
            best = (0.0, 0.0, 0.0)
            for g in golds:
                prf = _prf1(pt, _norm_en(g).split())
                if prf[2] > best[2] or (prf[2] == best[2] and prf[1] > best[1]):
                    best = prf
            np_str = _norm_en(txt)
            sub = 1.0 if (np_str and any(_norm_en(g) and _norm_en(g) in np_str for g in golds)) else 0.0
        return best[0], best[1], best[2], sub

    p1, r1, f1_1, sub1 = _eval(first_line)
    pf, rf, f1_f, subf = _eval(raw)
    low = raw.strip().lower()
    is_boiler = low.startswith(BOILER_PREFIXES_ZH if lang == "zh" else BOILER_PREFIXES_EN)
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
        "is_boiler_prefix": int(is_boiler),
    }


def paired_bootstrap_p(base_vals: list[float], treat_vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float]:
    """Return (mean_delta, two-sided paired bootstrap p-value, ci95_lo, ci95_hi)."""
    assert len(base_vals) == len(treat_vals) and len(base_vals) > 0
    diffs = [t - b for b, t in zip(base_vals, treat_vals)]
    obs = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    # Two-sided p-value: fraction of bootstrap resamples with opposite sign (x2, capped at 1.0)
    ge_zero = 0
    le_zero = 0
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot_means.append(s)
        if s >= 0.0:
            ge_zero += 1
        if s <= 0.0:
            le_zero += 1
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * n_boot)]
    ci_hi = boot_means[int(0.975 * n_boot)]
    p_one = (le_zero / n_boot) if obs >= 0.0 else (ge_zero / n_boot)
    p_two = min(1.0, max(1.0 / n_boot, 2.0 * p_one))
    return obs, p_two, ci_lo, ci_hi


def build_controlled_context(item: dict[str, Any], budget_tok: int) -> str:
    chosen = list(item["evid_paras"])
    used = sum(p["tok_len"] + 6 for p in chosen)
    for d in item["distractors"]:
        if used + d["tok_len"] + 6 > budget_tok:
            continue
        chosen.append(d)
        used += d["tok_len"] + 6
        if used >= int(budget_tok * 0.96):
            break
    chosen.sort(key=lambda p: p["offset"])
    return "\n\n---\n\n".join(p["text"] for p in chosen)


def build_baseline_prompt(tokenizer: Any, lang: str, ctx: str, question: str) -> str:
    if lang == "zh":
        sys_p = "只根据给定材料简洁回答问题，不要编造或多余解释，直接给出简短答案。"
        user_p = f"材料：\n{ctx}\n\n问题：{question}"
    else:
        sys_p = "Answer the question concisely based ONLY on the given excerpts. Output a short direct answer without explanation."
        user_p = f"Excerpts:\n{ctx}\n\nQuestion: {question}"
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _load_probe(run_dir: Path) -> dict[str, torch.Tensor] | None:
    st_p = run_dir / "takeover_probe.safetensors"
    if st_p.exists() and HAS_SAFETENSORS:
        return _load_safetensors(str(st_p))
    pt_p = run_dir / "takeover_probe.pt"
    if pt_p.exists():
        return torch.load(pt_p, map_location="cpu", weights_only=True)
    return None


def fit_steering_vectors(
    train_trace_dir: Path,
    short_budget: int = 512,
    long_budget: int = 16000,
    max_train_item_idx: int = 19,
    arm_ref: str = "tail_schema",
) -> dict[str, Any]:
    """Extract layer-wise drift vectors ONLY from saved train traces (item_idx <= max_train_item_idx)."""
    by_sid: dict[str, dict[tuple[str, int], tuple[dict[str, Any], dict[str, torch.Tensor]]]] = {}
    for mp in sorted(train_trace_dir.glob("*/meta.json")):
        rdir = mp.parent
        meta = json.loads(mp.read_text(encoding="utf-8"))
        em = meta.get("extra_meta", {})
        item_idx = int(em.get("item_idx", -1))
        if item_idx > max_train_item_idx:
            continue
        probe = _load_probe(rdir)
        if not probe or "step0_mlp_out" not in probe:
            continue
        sid = str(em.get("sid", rdir.name))
        arm = str(em.get("arm", "baseline"))
        b = int(em.get("budget_target", 0))
        by_sid.setdefault(sid, {})[(arm, b)] = (meta, probe)

    len_mlp_diffs, len_attn_diffs, len_resid_diffs = [], [], []
    drifted_mlp_diffs, drifted_attn_diffs = [], []
    arm_mlp_diffs, arm_attn_diffs = [], []
    used_train_sids: list[str] = []

    for sid, m in sorted(by_sid.items()):
        if ("baseline", short_budget) in m and ("baseline", long_budget) in m:
            meta_s, pr_s = m[("baseline", short_budget)]
            meta_l, pr_l = m[("baseline", long_budget)]
            dm = pr_l["step0_mlp_out"].float() - pr_s["step0_mlp_out"].float()
            da = pr_l["step0_attn_out"].float() - pr_s["step0_attn_out"].float()
            dr = pr_l["step0_resid"][1:].float() - pr_s["step0_resid"][1:].float()
            len_mlp_diffs.append(dm)
            len_attn_diffs.append(da)
            len_resid_diffs.append(dr)
            used_train_sids.append(sid)
            # Items where 16k genuinely drifted longer (G_long >= G_short + 5)
            if meta_l["generated_tokens"] >= meta_s["generated_tokens"] + 5:
                drifted_mlp_diffs.append(dm)
                drifted_attn_diffs.append(da)

        if ("baseline", long_budget) in m and (arm_ref, long_budget) in m:
            _, pr_b = m[("baseline", long_budget)]
            _, pr_t = m[(arm_ref, long_budget)]
            arm_mlp_diffs.append(pr_b["step0_mlp_out"].float() - pr_t["step0_mlp_out"].float())
            arm_attn_diffs.append(pr_b["step0_attn_out"].float() - pr_t["step0_attn_out"].float())

    if not len_mlp_diffs:
        raise RuntimeError(
            f"No paired (baseline@{short_budget}, baseline@{long_budget}) probes found in {train_trace_dir}"
        )

    bundle = {
        "train_sids": used_train_sids,
        "n_len_pairs": len(len_mlp_diffs),
        "n_drifted_pairs": len(drifted_mlp_diffs),
        "n_arm_pairs": len(arm_mlp_diffs),
        "len_drift_mlp": torch.stack(len_mlp_diffs, dim=0).mean(dim=0),      # (L, D)
        "len_drift_attn": torch.stack(len_attn_diffs, dim=0).mean(dim=0),    # (L, D)
        "len_drift_resid": torch.stack(len_resid_diffs, dim=0).mean(dim=0),  # (L, D)
    }
    if drifted_mlp_diffs:
        bundle["drifted_only_mlp"] = torch.stack(drifted_mlp_diffs, dim=0).mean(dim=0)
        bundle["drifted_only_attn"] = torch.stack(drifted_attn_diffs, dim=0).mean(dim=0)
    if arm_mlp_diffs:
        bundle["arm_drift_mlp"] = torch.stack(arm_mlp_diffs, dim=0).mean(dim=0)
        bundle["arm_drift_attn"] = torch.stack(arm_attn_diffs, dim=0).mean(dim=0)

    print(
        f"[FIT] Extracted steering vectors from {train_trace_dir.name}: "
        f"len_pairs={bundle['n_len_pairs']}, drifted_pairs={bundle['n_drifted_pairs']}, arm_pairs={bundle['n_arm_pairs']} | "
        f"shape={tuple(bundle['len_drift_mlp'].shape)}",
        flush=True,
    )
    return bundle


def resolve_layer_band(band: str, num_layers: int) -> list[int]:
    """Map semantic depth band to exact layer indices for ANY model depth L (e.g., 28L 7B -> late=L19..L25)."""
    if band == "late":
        # 68%..92% depth -> L19..L25 on 28L Qwen2.5-7B!
        lo = int(round(num_layers * 0.68))
        hi = min(num_layers - 1, int(round(num_layers * 0.90)))
        return list(range(lo, hi + 1))
    if band == "late_narrow":
        # 71%..86% depth -> L20..L24 on 28L 7B (peak 4.6x boiler surge zone)
        lo = int(round(num_layers * 0.71))
        hi = min(num_layers - 1, int(round(num_layers * 0.86)))
        return list(range(lo, hi + 1))
    if band == "early":
        lo = int(round(num_layers * 0.10))
        hi = int(round(num_layers * 0.32))
        return list(range(lo, hi + 1))
    if band == "mid":
        lo = int(round(num_layers * 0.36))
        hi = int(round(num_layers * 0.64))
        return list(range(lo, hi + 1))
    if band == "all":
        return list(range(num_layers))
    # Custom comma-separated or dash range, e.g. "19-25" or "20,21,22"
    if "-" in band:
        a, b = band.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in band.split(",") if x.strip()]


class SteeringController:
    """Attaches surgical forward hooks to target layers' MLP or Self-Attention sublayers."""

    def __init__(
        self,
        model: AutoModelForCausalLM,
        vectors_ld: torch.Tensor,
        layer_indices: list[int],
        sublayer: str = "mlp",
        alpha: float = 1.0,
        steer_op: str = "subtract",
        apply_mode: str = "all_decode",
        control_random: bool = False,
        random_seed: int = 1234,
    ) -> None:
        self.model = model
        self.layer_indices = layer_indices
        self.sublayer = sublayer
        self.alpha = float(alpha)
        self.steer_op = steer_op
        self.apply_mode = apply_mode
        self.handles: list[Any] = []
        self.step_idx: int = -1  # -1 = body prefill (hooks silent!), 0 = Step-0, >=1 = decode steps

        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        vecs = vectors_ld.clone().float()
        if control_random:
            g = torch.Generator().manual_seed(random_seed)
            rand_v = torch.randn(vecs.shape, generator=g)
            # Exact norm-matched random direction per layer!
            orig_norms = vecs.norm(dim=-1, keepdim=True)
            rand_norms = rand_v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            vecs = rand_v * (orig_norms / rand_norms)

        self.vecs_gpu: dict[int, torch.Tensor] = {}
        self.units_gpu: dict[int, torch.Tensor] = {}
        for l_idx in layer_indices:
            v = vecs[l_idx].to(device=device, dtype=torch.float32)
            self.vecs_gpu[l_idx] = v
            self.units_gpu[l_idx] = v / v.norm().clamp_min(1e-8)
        self.model_dtype = dtype

    def reset_for_new_sample(self) -> None:
        self.step_idx = -1

    def _transform(self, h_last: torch.Tensor, l_idx: int) -> torch.Tensor:
        h_f = h_last.float()
        if self.steer_op == "subtract":
            out_f = h_f - self.alpha * self.vecs_gpu[l_idx]
        elif self.steer_op == "ablate":
            u = self.units_gpu[l_idx]
            proj = torch.sum(h_f * u, dim=-1, keepdim=True) * u
            out_f = h_f - self.alpha * proj
        elif self.steer_op == "ablate_pos_only":
            # Only remove POSITIVE projection along the boilerplate/drift direction!
            u = self.units_gpu[l_idx]
            coeff = torch.clamp(torch.sum(h_f * u, dim=-1, keepdim=True), min=0.0)
            out_f = h_f - self.alpha * coeff * u
        else:
            raise ValueError(f"Unknown steer_op: {self.steer_op}")
        return out_f.to(dtype=h_last.dtype)

    def __enter__(self) -> "SteeringController":
        if self.alpha == 0.0 or not self.layer_indices:
            return self

        for l_idx in self.layer_indices:
            layer = self.model.model.layers[l_idx]
            mod = layer.mlp if self.sublayer == "mlp" else layer.self_attn

            def _make_hook(idx: int):
                def _hook(_m, _inp, out):
                    # Silent during body prefill (step_idx < 0) -> zero tensor clone, zero VRAM spike!
                    if self.step_idx < 0:
                        return out
                    # In step0_only mode, apply ONLY at Step 0 (final prompt query token)
                    if self.apply_mode == "step0_only" and self.step_idx > 0:
                        return out
                    t = out[0] if isinstance(out, tuple) else out
                    t_mod = t.clone()
                    t_mod[:, -1, :] = self._transform(t_mod[:, -1, :], idx)
                    if isinstance(out, tuple):
                        return (t_mod,) + out[1:]
                    return t_mod
                return _hook

            self.handles.append(mod.register_forward_hook(_make_hook(l_idx)))
        return self

    def __exit__(self, *_exc) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _collect_eos_ids(model: AutoModelForCausalLM, tokenizer: Any) -> set[int]:
    eos_set: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple, set)):
            eos_set.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_set.add(int(tokenizer.eos_token_id))
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "eos_token_id", None) is not None:
        ge = gen_cfg.eos_token_id
        if isinstance(ge, (list, tuple, set)):
            eos_set.update(int(x) for x in ge)
        else:
            eos_set.add(int(ge))
    return eos_set


@torch.inference_mode()
def chunked_greedy_decode(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_ids: set[int],
    ctrl: SteeringController | None,
    prefill_chunk: int = 2048,
) -> list[int]:
    """OOM-safe chunked SDPA prefill (hooks silent on 0..T-2) + exact steered greedy decode."""
    device = input_ids.device
    p_len = int(input_ids.shape[1])
    fwd_params = set(inspect.signature(model.forward).parameters)
    accepts_ltk = "logits_to_keep" in fwd_params
    accepts_cpos = "cache_position" in fwd_params

    past_kv = None
    # Phase 1: Chunked body prefill [0 .. p_len-2] with hooks completely silent (step_idx = -1)
    if ctrl is not None:
        ctrl.step_idx = -1
    body_end = p_len - 1
    if body_end > 0:
        for s in range(0, body_end, prefill_chunk):
            e = min(s + prefill_chunk, body_end)
            chunk = input_ids[:, s:e]
            attn_mask = torch.ones((1, e), dtype=torch.long, device=device)
            pos_ids = torch.arange(s, e, dtype=torch.long, device=device).unsqueeze(0)
            kw: dict[str, Any] = dict(
                input_ids=chunk,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=past_kv,
                use_cache=True,
                return_dict=True,
            )
            if accepts_cpos:
                kw["cache_position"] = torch.arange(s, e, dtype=torch.long, device=device)
            if accepts_ltk:
                kw["logits_to_keep"] = 1
            out = model(**kw)
            past_kv = out.past_key_values
            del out

    # Phase 2: Step 0 (final prompt token p_len-1) + autoregressive greedy decode
    cur_id = input_ids[:, p_len - 1 : p_len]
    cur_pos = p_len - 1
    gen_ids: list[int] = []

    for step in range(max_new_tokens):
        if ctrl is not None:
            ctrl.step_idx = step
        attn_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=device)
        pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        kw = dict(
            input_ids=cur_id,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=past_kv,
            use_cache=True,
            return_dict=True,
        )
        if accepts_cpos:
            kw["cache_position"] = torch.tensor([cur_pos], dtype=torch.long, device=device)
        if accepts_ltk:
            kw["logits_to_keep"] = 1
        out = model(**kw)
        past_kv = out.past_key_values
        next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        del out
        gen_ids.append(next_tok)
        if next_tok in eos_ids:
            break
        cur_id = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        cur_pos += 1

    del past_kv
    return gen_ids


@torch.inference_mode()
def evaluate_condition(
    model: AutoModelForCausalLM,
    tokenizer: Any,
    items: list[tuple[int, dict[str, Any]]],
    lang: str,
    budget: int,
    max_new_tokens: int,
    cond_name: str,
    vectors_ld: torch.Tensor | None,
    layer_indices: list[int],
    sublayer: str,
    alpha: float,
    steer_op: str,
    apply_mode: str,
    control_random: bool,
    out_jsonl: Path,
    prefill_chunk: int = 2048,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    eos_ids = _collect_eos_ids(model, tokenizer)

    t0 = time.time()
    records: list[dict[str, Any]] = []

    ctrl = (
        SteeringController(
            model=model,
            vectors_ld=vectors_ld,
            layer_indices=layer_indices,
            sublayer=sublayer,
            alpha=alpha,
            steer_op=steer_op,
            apply_mode=apply_mode,
            control_random=control_random,
        )
        if (vectors_ld is not None and alpha != 0.0)
        else None
    )

    if ctrl is not None:
        ctrl.__enter__()
    try:
        for idx, (item_idx, item) in enumerate(items):
            ctx = build_controlled_context(item, budget)
            prompt_text = build_baseline_prompt(tokenizer, lang, ctx, item["question"])
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
            p_len = int(enc["input_ids"].shape[1])

            if ctrl is not None:
                ctrl.reset_for_new_sample()

            gen_id_list = chunked_greedy_decode(
                model=model,
                input_ids=enc["input_ids"],
                max_new_tokens=max_new_tokens,
                eos_ids=eos_ids,
                ctrl=ctrl,
                prefill_chunk=prefill_chunk,
            )
            gen_tok = len(gen_id_list)
            raw_text = tokenizer.decode(gen_id_list, skip_special_tokens=True)
            golds = item.get("golds") or ([item["gold"]] if "gold" in item else [])
            sc = score_prediction(raw_text, golds, lang)

            rec = {
                "cond": cond_name,
                "item_idx": item_idx,
                "sid": str(item.get("sid", item_idx)),
                "budget": budget,
                "prompt_tokens": p_len,
                "gen_tokens": gen_tok,
                "hit_cap": int(gen_tok >= max_new_tokens),
                "raw_output": raw_text,
                **sc,
            }
            records.append(rec)
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                cur_f1 = sum(r["f1"] for r in records) / len(records) * 100
                cur_g = sum(r["gen_tokens"] for r in records) / len(records)
                print(
                    f"  [{cond_name}] {idx+1}/{len(items)} | F1={cur_f1:.1f}% G={cur_g:.1f}t ({time.time()-t0:.1f}s)",
                    flush=True,
                )
    finally:
        if ctrl is not None:
            ctrl.__exit__(None, None, None)

    n = len(records)
    summary = {
        "cond": cond_name,
        "n": n,
        "sublayer": sublayer,
        "layers": layer_indices,
        "alpha": alpha,
        "steer_op": steer_op,
        "apply_mode": apply_mode,
        "control_random": control_random,
        "f1_pct": round(sum(r["f1"] for r in records) / n * 100, 2),
        "prec_pct": round(sum(r["prec"] for r in records) / n * 100, 2),
        "rec_pct": round(sum(r["rec"] for r in records) / n * 100, 2),
        "subhit_pct": round(sum(r["subhit"] for r in records) / n * 100, 2),
        "full_rec_pct": round(sum(r["full_rec"] for r in records) / n * 100, 2),
        "full_subhit_pct": round(sum(r["full_subhit"] for r in records) / n * 100, 2),
        "avg_gen_tok": round(sum(r["gen_tokens"] for r in records) / n, 2),
        "avg_chars": round(sum(r["chars"] for r in records) / n, 2),
        "hit_cap_pct": round(sum(r["hit_cap"] for r in records) / n * 100, 1),
        "multiline_pct": round(sum(r["multiline"] for r in records) / n * 100, 1),
        "boiler_prefix_pct": round(sum(r["is_boiler_prefix"] for r in records) / n * 100, 1),
        "sec": round(time.time() - t0, 1),
        "per_item_f1": [r["f1"] for r in records],
        "per_item_gen": [r["gen_tokens"] for r in records],
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Prompt Causal MLP Steering & Controls")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--train_trace_dir", required=True, help="Dir of saved TET v2 traces (items 0..19)")
    ap.add_argument("--bench_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dataset", default="D2_multifieldqa_zh")
    ap.add_argument("--short_budget", type=int, default=512)
    ap.add_argument("--long_budget_fit", type=int, default=16000)
    ap.add_argument("--budget", type=int, default=16000, help="Evaluation context budget")
    ap.add_argument("--max_train_idx", type=int, default=19, help="Strict train cutoff (items 0..19)")
    ap.add_argument("--test_start", type=int, default=20, help="Strict held-out test start index")
    ap.add_argument("--test_end", type=int, default=50, help="Held-out test end index (exclusive)")
    ap.add_argument("--max_new_tokens", type=int, default=36)
    ap.add_argument("--prefill_chunk", type=int, default=2048, help="Chunk size for OOM-safe SDPA prefill (crucial for 14B@30k)")
    ap.add_argument("--run_standard_suite", action="store_true", help="Run full causal matrix + controls!")
    ap.add_argument("--run_reverse_suite", action="store_true", help="Run 512 short-window REVERSE injection (+v) sufficiency suite + 3 controls!")
    ap.add_argument("--run_single_layer_suite", action="store_true", help="Sweep every single layer in --layer_band individually + combined band!")

    # Single-condition overrides (used when --run_standard_suite is NOT set)
    ap.add_argument("--vec_mode", default="len_drift", choices=["len_drift", "drifted_only", "arm_drift"])
    ap.add_argument("--arm_ref", default="tail_schema", help="Reference arm for arm_drift (e.g. tail_schema or tail_repeat)")
    ap.add_argument("--sublayer", default="mlp", choices=["mlp", "attn"])
    ap.add_argument("--layer_band", default="late")
    ap.add_argument("--steer_op", default="subtract", choices=["subtract", "ablate", "ablate_pos_only"])
    ap.add_argument("--apply_mode", default="all_decode", choices=["all_decode", "step0_only"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5])
    ap.add_argument("--control_random", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit steering vectors strictly from train traces (0..max_train_idx)
    vec_bundle = fit_steering_vectors(
        Path(args.train_trace_dir),
        short_budget=args.short_budget,
        long_budget=args.long_budget_fit,
        max_train_item_idx=args.max_train_idx,
        arm_ref=args.arm_ref,
    )
    torch.save(vec_bundle, out_dir / "steering_vectors.pt")

    # 2. Load held-out test items (STRICT ZERO OVERLAP with train!)
    bench = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
    all_items = bench[args.dataset]
    lang = "zh" if args.dataset in ("D1_novel", "D2_multifieldqa_zh") else "en"
    test_items = [(i, all_items[i]) for i in range(args.test_start, min(args.test_end, len(all_items)))]
    train_sids_set = set(vec_bundle["train_sids"])
    overlap = [str(it.get("sid")) for _, it in test_items if str(it.get("sid")) in train_sids_set]
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE DETECTED: {len(overlap)} test sids overlap with train!")
    print(f"[DATA] Held-out test set: {args.dataset}[{args.test_start}:{args.test_end}] -> N={len(test_items)} (0 overlap)", flush=True)

    # 3. Load model in fast SDPA BF16
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()
    L = int(model.config.num_hidden_layers)
    print(f"[MODEL] Loaded {Path(args.model_path).name} (L={L}) in {time.time()-t_load:.1f}s", flush=True)

    # 4. Build experiment queue
    # Each entry: (cond_name, vec_key, sublayer, band, alpha, steer_op, apply_mode, control_random)
    queue: list[tuple[str, str, str, str, float, str, str, bool]] = []
    if args.run_reverse_suite:
        # Bidirectional Sufficiency Test at short budget (e.g. B=512):
        # alpha < 0 computes m_l - (-|alpha|) * v_l = m_l + |alpha| * v_l (INJECTING 16k/30k drift into 512!)
        queue = [
            ("00_short_baseline_unsteered", "len_drift_mlp", "mlp", "late", 0.0, "subtract", "all_decode", False),
            ("01_inject_mlp_late_a-0.5", "len_drift_mlp", "mlp", "late", -0.5, "subtract", "all_decode", False),
            ("02_inject_mlp_late_a-1.0", "len_drift_mlp", "mlp", "late", -1.0, "subtract", "all_decode", False),
            ("03_inject_mlp_late_a-1.5", "len_drift_mlp", "mlp", "late", -1.5, "subtract", "all_decode", False),
            ("03b_inject_mlp_late_a-2.0", "len_drift_mlp", "mlp", "late", -2.0, "subtract", "all_decode", False),
            ("04_inject_mlp_late_step0_a-1.0", "len_drift_mlp", "mlp", "late", -1.0, "subtract", "step0_only", False),
            ("05_ctrl_inject_mlp_early_a-1.0", "len_drift_mlp", "mlp", "early", -1.0, "subtract", "all_decode", False),
            ("06_ctrl_inject_attn_late_a-1.0", "len_drift_attn", "attn", "late", -1.0, "subtract", "all_decode", False),
            ("07_ctrl_inject_random_mlp_a-1.0", "len_drift_mlp", "mlp", "late", -1.0, "subtract", "all_decode", True),
        ]
    elif args.run_standard_suite:
        queue = [
            # Reference baseline (unsteered)
            ("00_baseline_unsteered", "len_drift_mlp", "mlp", "late", 0.0, "subtract", "all_decode", False),
            # Main causal hypothesis: Pure length-drift MLP subtraction on late layers (L19-L25)
            ("01_mlp_late_len_sub_a0.5", "len_drift_mlp", "mlp", "late", 0.5, "subtract", "all_decode", False),
            ("02_mlp_late_len_sub_a1.0", "len_drift_mlp", "mlp", "late", 1.0, "subtract", "all_decode", False),
            ("03_mlp_late_len_sub_a1.5", "len_drift_mlp", "mlp", "late", 1.5, "subtract", "all_decode", False),
            # Directional projection ablation (removes positive drift component only — safer on non-drifting items!)
            ("04_mlp_late_len_ablate_a1.0", "len_drift_mlp", "mlp", "late", 1.0, "ablate_pos_only", "all_decode", False),
            ("05_mlp_late_len_ablate_a1.5", "len_drift_mlp", "mlp", "late", 1.5, "ablate_pos_only", "all_decode", False),
            # Step-0 only vs all-decode comparison (does Step-0 alone stop rambling?)
            ("06_mlp_late_len_step0_a1.0", "len_drift_mlp", "mlp", "late", 1.0, "subtract", "step0_only", False),
            # Fixed-16k arm-drift vector (16k_base - 16k_tail_schema)
            ("07_mlp_late_arm_sub_a0.5", "arm_drift_mlp", "mlp", "late", 0.5, "subtract", "all_decode", False),
            ("08_mlp_late_arm_sub_a1.0", "arm_drift_mlp", "mlp", "late", 1.0, "subtract", "all_decode", False),
            # Control A: Layer specificity (early layers L3-L9 with identical alpha=1.0)
            ("09_ctrl_mlp_early_a1.0", "len_drift_mlp", "mlp", "early", 1.0, "subtract", "all_decode", False),
            # Control B: Sublayer specificity (Attention instead of MLP on SAME late layers L19-L25)
            ("10_ctrl_attn_late_a1.0", "len_drift_attn", "attn", "late", 1.0, "subtract", "all_decode", False),
            # Control C: Direction specificity (norm-matched random Gaussian direction on SAME late MLP layers)
            ("11_ctrl_random_mlp_late_a1.0", "len_drift_mlp", "mlp", "late", 1.0, "subtract", "all_decode", True),
        ]
    elif args.run_single_layer_suite:
        vkey = f"{args.vec_mode}_{args.sublayer}"
        target_layers = resolve_layer_band(args.layer_band, L)
        a_val = float(args.alphas[0]) if args.alphas else 1.0
        queue.append(("00_baseline_unsteered", vkey, args.sublayer, args.layer_band, 0.0, args.steer_op, args.apply_mode, False))
        for li in target_layers:
            queue.append((f"single_L{li:02d}_{args.sublayer}_a{a_val}", vkey, args.sublayer, str(li), a_val, args.steer_op, args.apply_mode, False))
        queue.append((f"combined_{args.layer_band}_{args.sublayer}_a{a_val}", vkey, args.sublayer, args.layer_band, a_val, args.steer_op, args.apply_mode, False))
    else:
        vkey = f"{args.vec_mode}_{args.sublayer}"
        vtag = f"arm_{args.arm_ref}" if args.vec_mode == "arm_drift" else args.vec_mode
        for a in args.alphas:
            cname = f"{args.sublayer}_{args.layer_band}_{vtag}_{args.steer_op}_{args.apply_mode}_a{a}"
            if args.control_random:
                cname += "_RANDOM"
            queue.append((cname, vkey, args.sublayer, args.layer_band, a, args.steer_op, args.apply_mode, args.control_random))

    out_jsonl = out_dir / "steering_runs.jsonl"
    if out_jsonl.exists():
        out_jsonl.unlink()

    summaries: list[dict[str, Any]] = []
    base_f1_vec: list[float] | None = None
    base_gen_vec: list[float] | None = None

    for cname, vkey, sublayer, band, alpha, sop, amode, crand in queue:
        if vkey not in vec_bundle:
            print(f"[SKIP] {cname}: vector key {vkey!r} unavailable", flush=True)
            continue
        l_idx = resolve_layer_band(band, L)
        print(f"\n=== Running {cname} | sub={sublayer} layers={l_idx[0]}..{l_idx[-1]} alpha={alpha} op={sop} mode={amode} rand={crand} ===", flush=True)
        res = evaluate_condition(
            model=model,
            tokenizer=tokenizer,
            items=test_items,
            lang=lang,
            budget=args.budget,
            max_new_tokens=args.max_new_tokens,
            cond_name=cname,
            vectors_ld=vec_bundle[vkey],
            layer_indices=l_idx,
            sublayer=sublayer,
            alpha=alpha,
            steer_op=sop,
            apply_mode=amode,
            control_random=crand,
            out_jsonl=out_jsonl,
            prefill_chunk=args.prefill_chunk,
        )
        if base_f1_vec is None:
            base_f1_vec = res["per_item_f1"]
            base_gen_vec = [float(x) for x in res["per_item_gen"]]
            res["delta_f1_pt"] = 0.0
            res["ci95_f1_pt"] = [0.0, 0.0]
            res["p_f1"] = 1.0
            res["delta_gen_tok"] = 0.0
            res["ci95_gen_tok"] = [0.0, 0.0]
            res["p_gen"] = 1.0
            res["p_gen_tok"] = 1.0
        else:
            df1, pf1, f1_lo, f1_hi = paired_bootstrap_p(base_f1_vec, res["per_item_f1"])
            dg, pg, g_lo, g_hi = paired_bootstrap_p(base_gen_vec, [float(x) for x in res["per_item_gen"]])
            res["delta_f1_pt"] = round(df1 * 100, 2)
            res["ci95_f1_pt"] = [round(f1_lo * 100, 2), round(f1_hi * 100, 2)]
            res["p_f1"] = round(pf1, 4)
            res["delta_gen_tok"] = round(dg, 2)
            res["ci95_gen_tok"] = [round(g_lo, 2), round(g_hi, 2)]
            res["p_gen"] = round(pg, 4)
            res["p_gen_tok"] = round(pg, 4)

        summaries.append(res)
        torch.cuda.empty_cache()
        gc.collect()

    # Print clean summary table (strip per-item arrays for clean JSON export)
    print("\n==================== ZERO-PROMPT CAUSAL MLP STEERING SUMMARY ====================")
    hdr = f"{'Condition':31s} | {'F1%':>5s} {'dF1':>6s} {'p_F1':>6s} | {'Rec%':>5s} {'Sub%':>5s} | {'Tok':>5s} {'HitC%':>5s} {'Boil%':>5s}"
    print(hdr)
    print("-" * len(hdr))
    clean_summaries = []
    for s in summaries:
        print(
            f"{s['cond'][:31]:31s} | {s['f1_pct']:5.1f} {s['delta_f1_pt']:+6.1f} {s['p_f1']:6.4f} | "
            f"{s['full_rec_pct']:5.1f} {s['full_subhit_pct']:5.1f} | {s['avg_gen_tok']:5.1f} {s['hit_cap_pct']:5.1f} {s['boiler_prefix_pct']:5.1f}"
        )
        clean_summaries.append({k: v for k, v in s.items() if not k.startswith("per_item_")})

    report = {
        "model": Path(args.model_path).name,
        "dataset": args.dataset,
        "budget": args.budget,
        "vec_mode": args.vec_mode,
        "arm_ref": args.arm_ref,
        "train_n_pairs": vec_bundle["n_len_pairs"],
        "test_range": [args.test_start, args.test_end],
        "test_n": len(test_items),
        "max_new_tokens": args.max_new_tokens,
        "results": clean_summaries,
    }
    rep_path = out_dir / "steering_summary.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {rep_path}")


if __name__ == "__main__":
    main()
