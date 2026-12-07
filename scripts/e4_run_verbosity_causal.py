"""E4: Truncation Decoupling (cap=256) & 2x2 Causal Ablation (Schema x Prompt Placement)
on Controlled-Evidence LongBench D2_multifieldqa_zh (N=100) and D3_narrativeqa (N=80).

Designed for NVIDIA L4 (24 GB) pure BF16 (logits_to_keep=1, sdpa, greedy decoding).
Supports resume-safe per-item JSONL checkpointing and logs exact generated token counts,
cap-hit rates (hit_36 / hit_cap), raw multi-line output, and full vs. first-line metrics.

Usage:
    python scripts/e4_run_verbosity_causal.py \
        --work_dir /content/exp_e4 \
        --model_path /content/exp_e4/models_tmp/Qwen2.5-7B-Instruct \
        --datasets D2_multifieldqa_zh \
        --arms cap256 sys_schema tail_repeat tail_schema \
        --budgets 16000 30000
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import string
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import jieba
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

jieba.setLogLevel(20)

_ZH_PUNCT = set("，。、；：！？“”‘’\"'（）()《》【】[]—-·,.?!:;…～~`@#$%^&*_+=|\\/<>")
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EN_PUNCT = set(string.punctuation)

REF_PATS = [
    "not mentioned", "does not mention", "not provided", "does not provide",
    "no information", "cannot be determined", "not specified", "not stated",
    "does not state", "not given", "cannot answer", "no mention", "not clear",
]


def normalize_en(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in _EN_PUNCT)
    return " ".join(_EN_ARTICLES.sub(" ", s).split())


def normalize_zh(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch not in _ZH_PUNCT and not ch.isspace())


def prf1_tokens(pred_toks: list[str], gold_toks: list[str]) -> tuple[float, float, float]:
    if not pred_toks or not gold_toks:
        eq = float(pred_toks == gold_toks)
        return eq, eq, eq
    common = Counter(pred_toks) & Counter(gold_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0, 0.0, 0.0
    p = n_same / len(pred_toks)
    r = n_same / len(gold_toks)
    f1 = 2.0 * p * r / (p + r)
    return p, r, f1


def subhit_score(pred: str, golds: list[str], lang: str) -> float:
    if lang == "zh":
        np = normalize_zh(pred)
        if not np:
            return 0.0
        for g in golds:
            ng = normalize_zh(g)
            if ng and ng in np:
                return 1.0
        return 0.0
    np = normalize_en(pred)
    if not np:
        return 0.0
    for g in golds:
        ng = normalize_en(g)
        if ng and ng in np:
            return 1.0
    return 0.0


def score_text_metrics(text: str, golds: list[str], lang: str) -> tuple[float, float, float, float]:
    """Return (precision, recall, f1, subhit) taking best match over gold reference list."""
    if lang == "zh":
        pt = [normalize_zh(t) for t in jieba.cut(text) if normalize_zh(t)]
        best = (0.0, 0.0, 0.0)
        for g in golds:
            gt = [normalize_zh(t) for t in jieba.cut(g) if normalize_zh(t)]
            prf = prf1_tokens(pt, gt)
            if prf[2] > best[2] or (prf[2] == best[2] and prf[1] > best[1]):
                best = prf
        return best[0], best[1], best[2], subhit_score(text, golds, lang)
    pt = normalize_en(text).split()
    best = (0.0, 0.0, 0.0)
    for g in golds:
        gt = normalize_en(g).split()
        prf = prf1_tokens(pt, gt)
        if prf[2] > best[2] or (prf[2] == best[2] and prf[1] > best[1]):
            best = prf
    return best[0], best[1], best[2], subhit_score(text, golds, lang)


def extract_first_line_pred(raw: str) -> str:
    """Identical to E1/E3 official LongBench first-line extractor."""
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    return re.sub(r"^(?:答案|回答|Answer)\s*[:：]\s*", "", lines[0], flags=re.I).strip()


def build_controlled_context(item: dict, budget_tok: int) -> tuple[str, int]:
    """Pack locked evidence paragraphs + distractors up to budget_tok, ordered by offset_asc.
    100% identical to E1/E3.
    """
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
    return "\n\n---\n\n".join(p["text"] for p in chosen), used


def build_prompts_for_arm(arm: str, lang: str, ctx: str, question: str) -> tuple[str, str, int]:
    """Return (sys_prompt, user_prompt, max_new_tokens) for a single-variable causal arm.

    2x2 Factorial Matrix (all max_new_tokens=36) + Truncation Decoupling (cap256):
      - baseline    : (System=Prose,  User=Plain,  cap=36)  [for cross-family models]
      - cap256      : (System=Prose,  User=Plain,  cap=256) [B4 truncation decoupling]
      - sys_schema  : (System=Schema, User=Plain,  cap=36)  [B5 pure schema in system]
      - tail_repeat : (System=Prose,  User=Repeat, cap=36)  [B5 pure position in user tail]
      - tail_schema : (System=Prose,  User=Schema, cap=36)  [B5 position + schema]
    """
    if lang == "zh":
        base_sys = "只根据给定材料简洁回答问题，不要编造或多余解释，直接给出简短答案。"
        schema_sys = "只根据给定材料回答问题，严禁编造或使用材料外知识。\n只输出一行，严格格式：答案：<简短答案>\n不要解释。"
        base_user = f"材料：\n{ctx}\n\n问题：{question}"
        tail_repeat_user = f"{base_user}\n请只根据给定材料直接给出简短答案，不要多余解释。"
        tail_schema_user = f"{base_user}\n只输出一行，严格格式：答案：<简短答案>，不要解释。"
    else:
        base_sys = "Answer the question concisely based ONLY on the given excerpts. Output a short direct answer without explanation."
        schema_sys = "Answer the question strictly based ONLY on the given excerpts.\nOutput a single line in the exact format: Answer: <short answer>\nDo not explain."
        base_user = f"Excerpts:\n{ctx}\n\nQuestion: {question}"
        tail_repeat_user = f"{base_user}\nAnswer concisely based ONLY on the given excerpts. Output a short direct answer without explanation."
        tail_schema_user = f"{base_user}\nOutput a single line in the exact format: Answer: <short answer>. Do not explain."

    if arm == "baseline":
        return base_sys, base_user, 36
    if arm == "cap256":
        return base_sys, base_user, 256
    if arm == "sys_schema":
        return schema_sys, base_user, 36
    if arm == "tail_repeat":
        return base_sys, tail_repeat_user, 36
    if arm == "tail_schema":
        return base_sys, tail_schema_user, 36
    raise ValueError(f"Unknown arm: {arm}")


class CausalRunner:
    def __init__(self, model_path: str) -> None:
        self.tok = AutoTokenizer.from_pretrained(model_path)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        tf_major = int(__import__("transformers").__version__.split(".")[0])
        dtype_kw = {"dtype": torch.bfloat16} if tf_major >= 5 else {"torch_dtype": torch.bfloat16}
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            attn_implementation="sdpa",
            **dtype_kw,
        ).to("cuda").eval()
        # Clean greedy decoding config
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(self.model.generation_config, attr):
                setattr(self.model.generation_config, attr, None)
        self.eos_ids = set()
        if isinstance(self.tok.eos_token_id, int):
            self.eos_ids.add(self.tok.eos_token_id)
        elif isinstance(self.tok.eos_token_id, (list, tuple)):
            self.eos_ids.update(self.tok.eos_token_id)
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, int):
            self.eos_ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple)):
            self.eos_ids.update(gen_eos)

        fwd_params = inspect.signature(self.model.forward).parameters
        self.gen_kw: dict = {}
        if "logits_to_keep" in fwd_params:
            self.gen_kw["logits_to_keep"] = 1
        elif "num_logits_to_keep" in fwd_params:
            self.gen_kw["num_logits_to_keep"] = 1

    @torch.no_grad()
    def generate(self, sys_prompt: str, user_prompt: str, max_new_tokens: int) -> tuple[str, int, int, bool]:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.tok(prompt, return_tensors="pt").to("cuda")
        ptoks = int(inp["input_ids"].size(1))
        with torch.inference_mode():
            out = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
                **self.gen_kw,
            )
        new_ids = out[0][ptoks:]
        gen_toks = int(new_ids.size(0))
        last_id = int(new_ids[-1].item()) if gen_toks > 0 else -1
        hit_cap = (gen_toks >= max_new_tokens) and (last_id not in self.eos_ids)
        text = self.tok.decode(new_ids, skip_special_tokens=True).strip()
        del inp, out, new_ids
        return text, ptoks, gen_toks, hit_cap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--bench_file", default="cliff_bench_d2_d3.json")
    ap.add_argument("--datasets", nargs="+", default=["D2_multifieldqa_zh"])
    ap.add_argument("--arms", nargs="+", default=["cap256", "sys_schema", "tail_repeat", "tail_schema"])
    ap.add_argument("--budgets", nargs="+", type=int, default=[16000, 30000])
    ap.add_argument("--short_arms", nargs="*", default=["cap256", "sys_schema"], help="Arms that also run at B=1700 if included")
    ap.add_argument("--include_1700", action="store_true", help="Also run B=1700 for --short_arms")
    ap.add_argument("--out_prefix", default="e4")
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = Path(args.work_dir)
    bench = json.loads((work / "data" / args.bench_file).read_text(encoding="utf-8"))
    res_dir = work / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    model_tag = Path(args.model_path).name
    ckpt_path = res_dir / f"{args.out_prefix}_ckpt_{model_tag}.jsonl"
    sum_path = res_dir / f"{args.out_prefix}_summary_{model_tag}.json"

    done: dict[tuple[str, str, int, str], dict] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[(r["arm"], r["ds"], int(r["budget"]), str(r["sid"]))] = r
        print(f"[{model_tag}] Resumed {len(done)} cached E4 records from {ckpt_path.name}", flush=True)

    print(f"=== Loading {model_tag} (BF16, SDPA, greedy) ===", flush=True)
    runner = CausalRunner(args.model_path)
    print(f"Loaded VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB | gen_kw={runner.gen_kw}", flush=True)

    summary: dict = {}
    if sum_path.exists():
        try:
            summary = json.loads(sum_path.read_text(encoding="utf-8")).get("summary", {})
        except Exception:
            summary = {}

    with ckpt_path.open("a", encoding="utf-8") as fout:
        for ds in args.datasets:
            items = bench.get(ds, [])
            if not items:
                continue
            for arm in args.arms:
                arm_budgets = list(args.budgets)
                if args.include_1700 and arm in args.short_arms and 1700 not in arm_budgets:
                    arm_budgets = [1700] + arm_budgets
                for B in arm_budgets:
                    t_b = time.perf_counter()
                    new_n = 0
                    oom_hit = False
                    for idx, it in enumerate(items):
                        key = (arm, ds, B, str(it["sid"]))
                        if key in done:
                            continue
                        ctx, _ = build_controlled_context(it, B)
                        sys_p, usr_p, cap = build_prompts_for_arm(arm, it["lang"], ctx, it["question"])
                        try:
                            raw, ptoks, gtoks, hit_cap = runner.generate(sys_p, usr_p, max_new_tokens=cap)
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            print(f"  [OOM] Skipping remainder of ({model_tag}, {arm}, {ds}, B={B}) safely!", flush=True)
                            oom_hit = True
                            break
                        pred = extract_first_line_pred(raw)
                        p1, r1, f1, sh1 = score_text_metrics(pred, it["golds"], it["lang"])
                        pf, rf, ff, shf = score_text_metrics(raw, it["golds"], it["lang"])
                        is_ref = (it["lang"] == "en") and any(pat in pred.lower() for pat in REF_PATS)
                        rec = {
                            "model": model_tag,
                            "arm": arm,
                            "ds": ds,
                            "budget": B,
                            "max_new_tokens": cap,
                            "sid": str(it["sid"]),
                            "pred": pred,
                            "raw": raw,
                            "f1": round(f1, 4),
                            "rec": round(r1, 4),
                            "prec": round(p1, 4),
                            "subhit": round(sh1, 4),
                            "full_f1": round(ff, 4),
                            "full_rec": round(rf, 4),
                            "full_prec": round(pf, 4),
                            "full_subhit": round(shf, 4),
                            "pred_chars": len(pred),
                            "raw_chars": len(raw),
                            "gen_tokens": gtoks,
                            "hit_cap": bool(hit_cap),
                            "hit_36": bool(gtoks >= 36),
                            "multiline": ("\n" in raw.strip()),
                            "is_refusal": bool(is_ref),
                            "prompt_tokens": ptoks,
                        }
                        done[key] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        new_n += 1
                        if (idx + 1) % 20 == 0:
                            torch.cuda.empty_cache()
                            print(f"    [{arm} | {ds} | B={B}] {idx+1}/{len(items)} done ({time.perf_counter()-t_b:.1f}s)", flush=True)

                    torch.cuda.empty_cache()
                    rows_b = [done[(arm, ds, B, str(it["sid"]))] for it in items if (arm, ds, B, str(it["sid"])) in done]
                    if not rows_b:
                        continue
                    n = len(rows_b)
                    s_obj = {
                        "n": n,
                        "oom_partial": oom_hit,
                        "f1": round(sum(r["f1"] for r in rows_b) / n * 100, 2),
                        "rec": round(sum(r["rec"] for r in rows_b) / n * 100, 2),
                        "prec": round(sum(r["prec"] for r in rows_b) / n * 100, 2),
                        "subhit": round(sum(r["subhit"] for r in rows_b) / n * 100, 2),
                        "full_rec": round(sum(r["full_rec"] for r in rows_b) / n * 100, 2),
                        "full_subhit": round(sum(r["full_subhit"] for r in rows_b) / n * 100, 2),
                        "zero_pct": round(sum(1 for r in rows_b if r["f1"] == 0.0) / n * 100, 2),
                        "avg_pred_chars": round(sum(r["pred_chars"] for r in rows_b) / n, 2),
                        "avg_raw_chars": round(sum(r["raw_chars"] for r in rows_b) / n, 2),
                        "avg_gen_tokens": round(sum(r["gen_tokens"] for r in rows_b) / n, 2),
                        "hit_36_pct": round(sum(1 for r in rows_b if r["hit_36"]) / n * 100, 2),
                        "hit_cap_pct": round(sum(1 for r in rows_b if r["hit_cap"]) / n * 100, 2),
                        "multiline_pct": round(sum(1 for r in rows_b if r["multiline"]) / n * 100, 2),
                        "refusal_pct": round(sum(1 for r in rows_b if r["is_refusal"]) / n * 100, 2),
                        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows_b) / n, 1),
                    }
                    summary.setdefault(ds, {}).setdefault(arm, {})[str(B)] = s_obj
                    print(
                        f"  DONE {model_tag} | {ds:18s} | {arm:11s} | B={B:5d} (n={n:3d}) | "
                        f"F1={s_obj['f1']:5.2f} Rec={s_obj['rec']:5.2f} (full={s_obj['full_rec']:5.2f}) "
                        f"Sub={s_obj['subhit']:5.2f} (full={s_obj['full_subhit']:5.2f}) Prec={s_obj['prec']:5.2f} | "
                        f"Len={s_obj['avg_pred_chars']:5.1f}c/{s_obj['avg_gen_tokens']:5.1f}t "
                        f"hit36={s_obj['hit_36_pct']:4.1f}% cap={s_obj['hit_cap_pct']:4.1f}% "
                        f"({time.perf_counter()-t_b:.1f}s)",
                        flush=True,
                    )
                    # Save summary live after every (ds, arm, B)
                    peak_gb = torch.cuda.max_memory_allocated() / 1e9
                    sum_path.write_text(
                        json.dumps(
                            {
                                "model": model_tag,
                                "peak_vram_gb": round(peak_gb, 3),
                                "elapsed_s": round(time.perf_counter() - t0, 1),
                                "summary": summary,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

    print(f"\n=== ALL REQUESTED E4 RUNS FINISHED in {time.perf_counter()-t0:.1f}s | Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB ===", flush=True)


if __name__ == "__main__":
    main()
