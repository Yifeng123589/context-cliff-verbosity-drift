"""E1/E2/E3 Step 2: Controlled-Evidence Context Cliff Sweep on Any Qwen2.5 Size (0.5B / 1.5B / 3B / 7B / 14B).

Sweeps context length B in {512, 1024, 1700, 2500, 3500, 5000, 7500, 11000, 16000} with IDENTICAL
locked evidence paragraphs and monotonically injected hard-negative distractors (ordered offset_asc).

Resume-safe JSONL checkpointing per (dataset, budget, sid). Pure BF16 on GPU 0 (64GB CMP 170HX).

Usage:
    source /media/a/AI/exp_p3_granularity/env.sh
    python scripts/e1_run_cliff_sweep.py --model_path models/Qwen2.5-3B-Instruct --max_budget 11000
    python scripts/e1_run_cliff_sweep.py --model_path models/Qwen2.5-7B-Instruct --max_budget 16000
    python scripts/e1_run_cliff_sweep.py --model_path models/Qwen2.5-14B-Instruct --max_budget 16000
"""
from __future__ import annotations

import argparse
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

BUDGET_GRID = [512, 1024, 1700, 2500, 3500, 5000, 7500, 11000, 16000]

_ZH_PUNCT = set("，。、；：！？“”‘’\"'（）()《》【】[]—-·,.?!:;…～~`@#$%^&*_+=|\\/<>")
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EN_PUNCT = set(string.punctuation)
FILL_RE = re.compile(r"(?i)(?:答案|answer)\s*[:：]\s*(.+)$")


def norm_d1(s: str) -> str:
    s = s.strip().strip("。．.；;，,！!？?\"'“”‘’「」")
    return re.sub(r"\s+", "", s)


def extract_fill(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines[-10:]):
        m = FILL_RE.search(ln)
        if m:
            return m.group(1).strip()
        if ln.startswith("答案") and ("：" in ln or ":" in ln):
            return re.split(r"[:：]", ln, 1)[1].strip()
    return lines[0] if lines else ""


def match_fill_d1(answer: str, gold: str, aliases: list[str]) -> float:
    a = norm_d1(answer)
    if not a:
        return 0.0
    if "能不能" in a and norm_d1(gold) in ("能", "不能"):
        return 0.0
    cands = [norm_d1(gold)] + [norm_d1(x) for x in aliases]
    return 1.0 if any(c and c in a for c in cands) else 0.0


def normalize_en(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in _EN_PUNCT)
    return " ".join(_EN_ARTICLES.sub(" ", s).split())


def normalize_zh(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch not in _ZH_PUNCT and not ch.isspace())


def f1_tokens(pred_toks: list[str], gold_toks: list[str]) -> float:
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    common = Counter(pred_toks) & Counter(gold_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    p, r = n_same / len(pred_toks), n_same / len(gold_toks)
    return 2.0 * p * r / (p + r)


def score_item(ds: str, lang: str, raw: str, golds: list[str], aliases: list[str]) -> tuple[str, float]:
    if ds == "D1_novel":
        ans = extract_fill(raw)
        return ans, match_fill_d1(ans, golds[0], aliases)
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    pred = re.sub(r"^(?:答案|回答|Answer)\s*[:：]\s*", "", lines[0], flags=re.I).strip() if lines else ""
    if lang == "zh":
        pt = [normalize_zh(t) for t in jieba.cut(pred) if normalize_zh(t)]
        sc = max((f1_tokens(pt, [normalize_zh(t) for t in jieba.cut(g) if normalize_zh(t)]) for g in golds), default=0.0)
        return pred, sc
    pt = normalize_en(pred).split()
    sc = max((f1_tokens(pt, normalize_en(g).split()) for g in golds), default=0.0)
    return pred, sc


def build_controlled_context(item: dict, budget_tok: int) -> tuple[str, int]:
    """Pack locked evidence paragraphs + distractors up to budget_tok, ordered by offset_asc."""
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


class QwenRunner:
    def __init__(self, model_path: str) -> None:
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda").eval()
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

    @torch.no_grad()
    def generate(self, sys_prompt: str, user_prompt: str, max_new_tokens: int = 36) -> tuple[str, int]:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.tok(prompt, return_tensors="pt").to("cuda")
        ptoks = int(inp["input_ids"].size(1))
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0][ptoks:], skip_special_tokens=True).strip()
        del inp, out
        return text, ptoks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/media/a/AI/exp_p3_granularity")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--max_budget", type=int, default=16000)
    ap.add_argument("--datasets", nargs="+", default=["D1_novel", "D2_multifieldqa_zh", "D3_narrativeqa"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = Path(args.work_dir)
    bench = json.loads((work / "data" / "cliff_bench.json").read_text(encoding="utf-8"))
    res_dir = work / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    model_tag = Path(args.model_path).name
    budgets = [b for b in BUDGET_GRID if b <= args.max_budget]
    ckpt_path = res_dir / f"cliff_ckpt_{model_tag}.jsonl"

    done: dict[tuple[str, int, str], dict] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[(r["ds"], int(r["budget"]), r["sid"])] = r
        print(f"[{model_tag}] Resumed {len(done)} cached evaluations from {ckpt_path.name}", flush=True)

    print(f"=== Loading {model_tag} (pure BF16, GPU 0) | Budgets: {budgets} ===", flush=True)
    runner = QwenRunner(args.model_path)
    print(f"Loaded VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    sys_map = {
        "D1_novel": "只根据给定材料回答填空题，严禁编造或使用材料外知识。\n只输出一行，严格格式：答案：<简短短语>\n不要解释。",
        "D2_multifieldqa_zh": "只根据给定材料简洁回答问题，不要编造或多余解释，直接给出简短答案。",
        "D3_narrativeqa": "Answer the question concisely based ONLY on the given excerpts. Output a short direct answer without explanation.",
    }

    summary: dict[str, dict] = {}
    with ckpt_path.open("a", encoding="utf-8") as fout:
        for ds in args.datasets:
            items = bench.get(ds, [])
            if not items:
                continue
            print(f"\n--- {model_tag} | {ds} (N={len(items)}) ---", flush=True)
            ds_sum: dict[str, dict] = {}

            # Tertile split by 0.5B mean_surprisal for live E2 tracking
            surps = sorted(x["surprisal"]["mean_surprisal"] for x in items)
            q33, q66 = surps[len(surps) // 3], surps[2 * len(surps) // 3]

            for B in budgets:
                t_b = time.perf_counter()
                new_n = 0
                for it in items:
                    key = (ds, B, it["sid"])
                    if key in done:
                        continue
                    ctx, _ = build_controlled_context(it, B)
                    up = (
                        f"材料：\n{ctx}\n\n题目：\n{it['question']}"
                        if ds == "D1_novel"
                        else (f"材料：\n{ctx}\n\n问题：{it['question']}" if it["lang"] == "zh" else f"Excerpts:\n{ctx}\n\nQuestion: {it['question']}")
                    )
                    raw, ptoks = runner.generate(sys_map[ds], up, max_new_tokens=36)
                    pred, sc = score_item(ds, it["lang"], raw, it["golds"], it.get("aliases", []))
                    rec = {
                        "ds": ds,
                        "budget": B,
                        "sid": it["sid"],
                        "pred": pred,
                        "score": round(sc, 4),
                        "prompt_tokens": ptoks,
                        "mean_surprisal": it["surprisal"]["mean_surprisal"],
                        "top20_surprisal": it["surprisal"]["top20_surprisal"],
                    }
                    done[key] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    new_n += 1
                fout.flush()
                torch.cuda.empty_cache()

                rows_b = [done[(ds, B, it["sid"])] for it in items]
                mean_sc = sum(r["score"] for r in rows_b) / len(rows_b)
                avg_tok = sum(r["prompt_tokens"] for r in rows_b) / len(rows_b)
                low = [r["score"] for r in rows_b if r["mean_surprisal"] <= q33]
                mid = [r["score"] for r in rows_b if q33 < r["mean_surprisal"] <= q66]
                high = [r["score"] for r in rows_b if r["mean_surprisal"] > q66]
                ds_sum[str(B)] = {
                    "budget": B,
                    "avg_prompt_tokens": round(avg_tok, 1),
                    "score_mean": round(mean_sc, 4),
                    "low_I_mean": round(sum(low) / len(low), 4) if low else 0.0,
                    "mid_I_mean": round(sum(mid) / len(mid), 4) if mid else 0.0,
                    "high_I_mean": round(sum(high) / len(high), 4) if high else 0.0,
                    "n": len(rows_b),
                }
                print(
                    f"  B={B:5d} (actual={avg_tok:6.0f}) | RCR_fixed={mean_sc*100:5.2f} | "
                    f"Low/Mid/High-I={ds_sum[str(B)]['low_I_mean']*100:5.1f}/{ds_sum[str(B)]['mid_I_mean']*100:5.1f}/{ds_sum[str(B)]['high_I_mean']*100:5.1f} | "
                    f"new={new_n:3d} ({time.perf_counter()-t_b:5.1f}s)",
                    flush=True,
                )
            summary[ds] = ds_sum

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    out_obj = {
        "model": model_tag,
        "budgets": budgets,
        "peak_vram_gb": round(peak_gb, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": summary,
    }
    out_path = res_dir / f"cliff_summary_{model_tag}.json"
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE {model_tag} in {out_obj['elapsed_s']}s | Peak VRAM: {peak_gb:.2f} GB | Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
