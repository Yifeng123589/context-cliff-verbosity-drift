"""CLI Runner for Track-Every-Token (TET) v2.0 — Residual-Stream Takeover & Cross-Model Profiler.

Works seamlessly across Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct and Meta-Llama-3.1-8B-Instruct!
Default `--profile takeover` uses Hybrid SDPA prefill + Eager Step-0/Decode and writes ~200-400 KB/run
(even at 16k-30k tokens on 7B/Llama-8B!), capturing:
  - Contrastive DLA (Attn vs. MLP onto Chosen, Runner-Up, EOS, Gold, and Boilerplate openers)
  - Attention-MLP Tug-of-War Cosine & MLP Takeover Index
  - 10-bin Depth-Normalized curves (aligning 24L / 28L / 32L / 36L / 48L models directly!)
  - Compact Step-0 residual/sublayer vectors (`takeover_probe.safetensors`) for 512-vs-Long bifurcation!

Example (Cross-Model Takeover Sweep on D2):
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
"""
from __future__ import annotations

import argparse
import json
import os
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from tet_core import TokenTracker, build_profile_config

try:
    import jieba
    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:
    HAS_JIEBA = False

_ZH_PUNCT = set("，。、；：！？“”‘’\"'（）()《》【】[]—-·,.?!:;…～~`@#$%^&*_+=|\\/<>")
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EN_PUNCT = set(string.punctuation)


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


def score_qa(raw: str, golds: list[str], lang: str) -> dict[str, Any]:
    if not golds:
        return {}
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    first_line = re.sub(r"^(?:答案|回答|Answer)\s*[:：]\s*", "", lines[0], flags=re.I).strip() if lines else ""

    def _eval(txt: str) -> dict[str, float]:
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
        return {
            "precision": round(best[0], 4),
            "recall": round(best[1], 4),
            "f1": round(best[2], 4),
            "subhit": round(sub, 4),
        }

    return {
        "first_line_pred": first_line,
        "first_line": _eval(first_line),
        "full_text": _eval(raw),
    }


def build_controlled_context_with_zones(item: dict[str, Any], budget_tok: int) -> tuple[str, int, list[str], list[str]]:
    evid_paras = list(item["evid_paras"])
    evid_ids = {id(p) for p in evid_paras}
    chosen = list(evid_paras)
    used = sum(p["tok_len"] + 6 for p in chosen)
    for d in item["distractors"]:
        if used + d["tok_len"] + 6 > budget_tok:
            continue
        chosen.append(d)
        used += d["tok_len"] + 6
        if used >= int(budget_tok * 0.96):
            break
    chosen.sort(key=lambda p: p["offset"])
    ctx = "\n\n---\n\n".join(p["text"] for p in chosen)
    evid_texts = [p["text"] for p in chosen if id(p) in evid_ids]
    dist_texts = [p["text"] for p in chosen if id(p) not in evid_ids]
    return ctx, used, evid_texts, dist_texts


def build_arm_prompts(arm: str, lang: str, ctx: str, question: str) -> tuple[str, str, str, int]:
    if lang == "zh":
        base_sys = "只根据给定材料简洁回答问题，不要编造或多余解释，直接给出简短答案。"
        schema_sys = "只根据给定材料回答问题，严禁编造或使用材料外知识。\n只输出一行，严格格式：答案：<简短答案>\n不要解释。"
        base_user = f"材料：\n{ctx}\n\n问题：{question}"
        tail_rep = "请只根据给定材料直接给出简短答案，不要多余解释。"
        tail_sch = "只输出一行，严格格式：答案：<简短答案>，不要解释。"
    else:
        base_sys = "Answer the question concisely based ONLY on the given excerpts. Output a short direct answer without explanation."
        schema_sys = "Answer the question strictly based ONLY on the given excerpts.\nOutput a single line in the exact format: Answer: <short answer>\nDo not explain."
        base_user = f"Excerpts:\n{ctx}\n\nQuestion: {question}"
        tail_rep = "Answer concisely based ONLY on the given excerpts. Output a short direct answer without explanation."
        tail_sch = "Output a single line in the exact format: Answer: <short answer>. Do not explain."

    if arm == "baseline":
        return base_sys, base_user, "", 36
    if arm == "cap36":
        return base_sys, base_user, "", 36
    if arm == "cap256":
        return base_sys, base_user, "", 256
    if arm == "sys_schema":
        return schema_sys, base_user, "", 36
    if arm == "tail_repeat":
        return base_sys, f"{base_user}\n{tail_rep}", tail_rep, 36
    if arm == "tail_schema":
        return base_sys, f"{base_user}\n{tail_sch}", tail_sch, 36
    raise ValueError(f"Unknown arm: {arm}")


def format_chat(tokenizer: Any, sys_prompt: str, user_prompt: str) -> str:
    msgs = []
    if sys_prompt:
        msgs.append({"role": "system", "content": sys_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback for chat templates that forbid a 'system' role (e.g., Gemma-2-9B-it)
        merged = f"{sys_prompt}\n\n{user_prompt}" if sys_prompt else user_prompt
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": merged}],
            tokenize=False,
            add_generation_prompt=True,
        )


def maybe_build_viewer(trace_dir: Path, enabled: bool) -> None:
    if not enabled:
        return
    try:
        from build_trace_viewer import build_viewer_html
        html_path = build_viewer_html(trace_dir)
        print(f"    [Viewer] Built {html_path}", flush=True)
    except Exception as exc:
        print(f"    [Viewer] Warning: failed to build HTML viewer: {exc}", flush=True)


def _read_step0_takeover(run_dir: Path) -> dict[str, Any]:
    try:
        first_line = (run_dir / "steps.jsonl").open("r", encoding="utf-8").readline().strip()
        if not first_line:
            return {}
        s0 = json.loads(first_line)
        ts = s0.get("takeover_summary", {})
        watch = s0.get("watch", {})
        z_exact = (
            round(float(watch["gold_0_tok0"]["logit"]) - float(watch["boiler_top"]["logit"]), 4)
            if ("gold_0_tok0" in watch and "boiler_top" in watch)
            else None
        )
        return {
            "step0_tok": s0.get("text", ""),
            "step0_is_boiler": s0.get("is_boilerplate_token", False),
            "step0_mlp_takeover": ts.get("mlp_takeover_index"),
            "step0_attn_gold": ts.get("sum_attn_gold"),
            "step0_attn_boiler": ts.get("sum_attn_boiler"),
            "step0_mlp_gold": ts.get("sum_mlp_gold"),
            "step0_mlp_boiler": ts.get("sum_mlp_boiler"),
            "step0_late_attn_gold": ts.get("late_attn_gold"),
            "step0_late_mlp_boiler": ts.get("late_mlp_boiler"),
            "step0_attn_mlp_cos": ts.get("mean_attn_mlp_cos"),
            "step0_z_exact": z_exact,
        }
    except Exception:
        return {}


def run_single(args: argparse.Namespace) -> None:
    tracker = TokenTracker(args.model_path, device=args.device, dtype=args.dtype, attn_mode=args.attn_mode)
    sys_prompt = args.system
    user_prompt = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt

    prompt_text = format_chat(tracker.tokenizer, sys_prompt, user_prompt)
    zone_texts: dict[str, list[str]] = {"system": [sys_prompt]} if sys_prompt else {}
    if args.evidence_text:
        zone_texts["evidence"] = [args.evidence_text]
    if args.question_text:
        zone_texts["question"] = [args.question_text]
    if args.tail_text:
        zone_texts["tail_instr"] = [args.tail_text]

    cfg = build_profile_config(
        args.profile,
        lang=args.lang,
        max_new_tokens=args.max_new_tokens,
        do_sample=(args.temperature > 0.0 and args.do_sample),
        temperature=args.temperature,
        prefill_full_attn_max=args.prefill_full_attn_max,
        force_full_prefill_attn=args.force_full_prefill_attn,
        save_prefill_mlp_act=True if args.save_prefill_mlp_act else None,
        save_full_decode_logits=True if args.save_full_logits else None,
        save_prefill_jsonl=True if args.save_prefill_jsonl else None,
        tensor_dtype=args.tensor_dtype,
        tensor_format=args.tensor_format,
    )

    out_dir = Path(args.out_dir)
    meta = tracker.trace_prompt(
        out_dir=out_dir,
        prompt_text=prompt_text,
        cfg=cfg,
        zone_texts=zone_texts,
        gold_answers=[args.gold] if args.gold else None,
        extra_meta={"mode": "single", "profile": args.profile},
    )
    s0 = _read_step0_takeover(out_dir)
    print(
        f"[DONE] T={meta['prompt_tokens']} G={meta['generated_tokens']} | "
        f"time={meta['timing']['total_sec']}s ({meta['timing']['decode_tok_per_sec']} tok/s) | "
        f"VRAM={meta['timing']['peak_vram_gb']}GB | probe={meta['storage']['takeover_probe_kb']}KB "
        f"steps={meta['storage']['steps_jsonl_kb']}KB bulk={meta['storage']['tensor_mb']}MB | "
        f"step0={s0.get('step0_tok')!r} mlp_takeover={s0.get('step0_mlp_takeover')} "
        f"attn_gold={s0.get('step0_attn_gold')} mlp_boiler={s0.get('step0_mlp_boiler')}\n"
        f"Output: {meta['raw_output_text']!r}",
        flush=True,
    )
    maybe_build_viewer(out_dir, args.auto_view)


def run_bench(args: argparse.Namespace) -> None:
    bench_data = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
    if args.dataset not in bench_data:
        raise KeyError(f"Dataset {args.dataset!r} not in {list(bench_data.keys())}")
    items = bench_data[args.dataset]
    lang = "zh" if args.dataset in ("D1_novel", "D2_multifieldqa_zh") else "en"

    if args.sids:
        selected_pairs: list[tuple[int, dict[str, Any]]] = []
        seen_idx: set[int] = set()
        for tok in args.sids:
            matched = False
            for idx, it in enumerate(items):
                if str(it.get("sid", "")) == tok and idx not in seen_idx:
                    selected_pairs.append((idx, it))
                    seen_idx.add(idx)
                    matched = True
            if not matched and tok.isdigit():
                idx = int(tok)
                if 0 <= idx < len(items) and idx not in seen_idx:
                    selected_pairs.append((idx, items[idx]))
                    seen_idx.add(idx)
    else:
        selected_pairs = [(idx, it) for idx, it in enumerate(items[: args.max_items])]

    tracker = TokenTracker(args.model_path, device=args.device, dtype=args.dtype, attn_mode=args.attn_mode)
    root_out = Path(args.out_dir)
    root_out.mkdir(parents=True, exist_ok=True)
    index_path = root_out / "index.jsonl"

    total_runs = len(selected_pairs) * len(args.budgets) * len(args.arms)
    done_runs = 0
    print(
        f"[TET v2.0 Bench] model={Path(args.model_path).name} | dataset={args.dataset} ({len(selected_pairs)} items) "
        f"x budgets={args.budgets} x arms={args.arms} = {total_runs} runs | profile={args.profile}",
        flush=True,
    )

    for item_idx, item in selected_pairs:
        sid = str(item.get("sid", f"idx{item_idx:03d}"))
        sid_safe = re.sub(r"[^A-Za-z0-9_-]+", "_", sid)[:20]
        question = item["question"]
        golds = item.get("golds") or ([item["gold"]] if "gold" in item else [])
        for budget in args.budgets:
            ctx, used_tok, evid_texts, dist_texts = build_controlled_context_with_zones(item, budget)
            for arm in args.arms:
                done_runs += 1
                run_name = f"{args.dataset}_i{item_idx:03d}_{sid_safe}_B{budget}_{arm}"
                run_dir = root_out / run_name
                if args.resume and (run_dir / "meta.json").exists():
                    print(f"[{done_runs}/{total_runs}] SKIP existing {run_name}", flush=True)
                    continue

                sys_p, user_p, tail_t, def_max_new = build_arm_prompts(arm, lang, ctx, question)
                max_new = args.max_new_tokens if args.max_new_tokens is not None else def_max_new
                prompt_text = format_chat(tracker.tokenizer, sys_p, user_p)

                zone_texts: dict[str, list[str]] = {
                    "system": [sys_p],
                    "evidence": evid_texts,
                    "distractor": dist_texts,
                    "question": [question],
                }
                if tail_t:
                    zone_texts["tail_instr"] = [tail_t]

                cfg = build_profile_config(
                    args.profile,
                    lang=lang,
                    max_new_tokens=max_new,
                    prefill_full_attn_max=args.prefill_full_attn_max,
                    force_full_prefill_attn=args.force_full_prefill_attn,
                    save_prefill_mlp_act=True if args.save_prefill_mlp_act else None,
                    save_full_decode_logits=True if args.save_full_logits else None,
                    save_prefill_jsonl=True if args.save_prefill_jsonl else None,
                    tensor_dtype=args.tensor_dtype,
                    tensor_format=args.tensor_format,
                )

                meta = tracker.trace_prompt(
                    out_dir=run_dir,
                    prompt_text=prompt_text,
                    cfg=cfg,
                    zone_texts=zone_texts,
                    gold_answers=golds,
                    extra_meta={
                        "mode": "bench",
                        "profile": args.profile,
                        "dataset": args.dataset,
                        "item_idx": item_idx,
                        "sid": sid,
                        "budget_target": budget,
                        "budget_used_est": used_tok,
                        "arm": arm,
                        "question": question,
                    },
                )
                scores = score_qa(meta["raw_output_text"], golds, lang)
                meta["qa_scores"] = scores
                (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

                s0 = _read_step0_takeover(run_dir)
                idx_row = {
                    "run_name": run_name,
                    "model_name": meta["model_name"],
                    "dataset": args.dataset,
                    "item_idx": item_idx,
                    "sid": sid,
                    "budget": budget,
                    "arm": arm,
                    "prompt_tokens": meta["prompt_tokens"],
                    "generated_tokens": meta["generated_tokens"],
                    "stopped_by_eos": meta["stopped_by_eos"],
                    "f1": scores.get("first_line", {}).get("f1"),
                    "recall": scores.get("first_line", {}).get("recall"),
                    "full_recall": scores.get("full_text", {}).get("recall"),
                    "subhit": scores.get("full_text", {}).get("subhit"),
                    "probe_kb": meta["storage"]["takeover_probe_kb"],
                    "steps_kb": meta["storage"]["steps_jsonl_kb"],
                    "tensor_mb": meta["storage"]["tensor_mb"],
                    "total_sec": meta["timing"]["total_sec"],
                    "peak_vram_gb": meta["timing"]["peak_vram_gb"],
                    "output_preview": meta["raw_output_text"][:90],
                    **s0,
                }
                with index_path.open("a", encoding="utf-8") as f_idx:
                    f_idx.write(json.dumps(idx_row, ensure_ascii=False) + "\n")

                print(
                    f"[{done_runs}/{total_runs}] {run_name} | T={meta['prompt_tokens']} G={meta['generated_tokens']:2d} "
                    f"F1={idx_row['f1']:.2f} | s0={s0.get('step0_tok')!r} mlp_tk={s0.get('step0_mlp_takeover')} "
                    f"aGold={s0.get('step0_attn_gold')} mBoil={s0.get('step0_mlp_boiler')} | "
                    f"{meta['timing']['total_sec']}s {meta['timing']['peak_vram_gb']}G | {idx_row['output_preview'][:34]!r}",
                    flush=True,
                )
                maybe_build_viewer(run_dir, args.auto_view)


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model_path", required=True, help="Local path or HF repo (Qwen2.5-* or Llama-3.1-*)")
    p.add_argument("--out_dir", required=True, help="Output directory for trace files")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--attn_mode", default="auto", choices=["auto", "hybrid", "eager"])
    p.add_argument("--profile", default="takeover", choices=["takeover", "compact", "full", "extreme"])
    p.add_argument("--tensor_dtype", default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--tensor_format", default="auto", choices=["auto", "safetensors", "pt"])
    p.add_argument("--prefill_full_attn_max", type=int, default=1536)
    p.add_argument("--force_full_prefill_attn", action="store_true")
    p.add_argument("--save_prefill_jsonl", action="store_true", help="Force saving per-prompt-token JSONL even in takeover mode")
    p.add_argument("--save_prefill_mlp_act", action="store_true")
    p.add_argument("--save_full_logits", action="store_true")
    p.add_argument("--auto_view", action="store_true")


def main() -> None:
    ap = argparse.ArgumentParser(description="Track-Every-Token (TET) v2.0 runner for Qwen2.5 & Llama-3.1")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_s = sub.add_parser("single", help="Trace a single custom prompt")
    add_common_args(p_s)
    p_s.add_argument("--lang", default="zh", choices=["zh", "en"])
    p_s.add_argument("--system", default="只根据给定材料简洁回答问题，不要编造或多余解释，直接给出简短答案。")
    p_s.add_argument(
        "--prompt",
        default="材料：\n2024年第三季度，星海科技在华东地区的营收占比达到13%，同比增长2.4个百分点，研发投入保持稳定。\n\n问题：2024年第三季度星海科技在华东地区的营收占比是多少？",
    )
    p_s.add_argument("--prompt_file", default="")
    p_s.add_argument("--evidence_text", default="2024年第三季度，星海科技在华东地区的营收占比达到13%，同比增长2.4个百分点")
    p_s.add_argument("--question_text", default="2024年第三季度星海科技在华东地区的营收占比是多少？")
    p_s.add_argument("--tail_text", default="")
    p_s.add_argument("--gold", default="13%")
    p_s.add_argument("--max_new_tokens", type=int, default=48)
    p_s.add_argument("--do_sample", action="store_true")
    p_s.add_argument("--temperature", type=float, default=0.0)

    p_b = sub.add_parser("bench", help="Trace items from cliff_bench.json / e4_bench_d2_d3.json")
    add_common_args(p_b)
    p_b.add_argument("--bench_json", required=True)
    p_b.add_argument("--dataset", default="D2_multifieldqa_zh")
    p_b.add_argument("--sids", type=str, nargs="*", default=[], help="Optional 0-based indices or exact string sids; empty -> use --max_items")
    p_b.add_argument("--max_items", type=int, default=20, help="Number of items to trace when --sids is omitted")
    p_b.add_argument("--budgets", type=int, nargs="+", default=[512, 11000])
    p_b.add_argument("--arms", nargs="+", default=["baseline", "tail_schema"], choices=["baseline", "cap36", "cap256", "sys_schema", "tail_repeat", "tail_schema"])
    p_b.add_argument("--max_new_tokens", type=int, default=None)
    p_b.add_argument("--resume", action="store_true")

    args = ap.parse_args()
    if args.mode == "single":
        run_single(args)
    else:
        run_bench(args)


if __name__ == "__main__":
    main()
