"""P3 Experiment Script 1: D1 Anti-Prior Chinese Novel (16Q) — Strict Token-Budget Granularity & Order Suite.

Designed for Ubuntu 64GB GPU 0 (pure BF16, zero quantization) or any CUDA GPU.
Supports --model_path to run Qwen2.5-1.5B / 3B / 7B with identical scoring & budget control.

Usage:
    source /media/a/AI/exp_p3_granularity/env.sh
    python scripts/p3_run_d1_novel.py --model_path models/Qwen2.5-3B-Instruct
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYS_PROMPT = (
    "只根据给定材料回答填空题，严禁编造或使用材料外知识。\n"
    "只输出一行，严格格式：答案：<简短短语>\n"
    "不要解释。"
)
SYS_PROMPT_NOCONTEXT = (
    "你没有任何参考材料。若无法确定请回答“无法确定”。\n"
    "只输出一行，严格格式：答案：<简短短语>\n"
    "不要解释。"
)

# =============================================================================
# 1. Exact v3 Scoring Parity (norm / extract_fill / match_fill)
# =============================================================================
FILL_RE = re.compile(r"(?i)(?:答案|answer)\s*[:：]\s*(.+)$")


def norm(s: str) -> str:
    s = s.strip().strip("。．.；;，,！!？?\"'“”‘’「」")
    return re.sub(r"\s+", "", s)


def extract_fill(text: str) -> str | None:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines[-20:]):
        if ln.startswith(">") or ln.startswith("$"):
            continue
        m = FILL_RE.search(ln)
        if m:
            return m.group(1).strip()
        if ln.startswith("答案") and ("：" in ln or ":" in ln):
            return re.split(r"[:：]", ln, 1)[1].strip()
    for ln in reversed(lines[-12:]):
        if len(ln) <= 40 and not ln.startswith("http"):
            return ln
    return None


def match_fill(answer: str | None, gold: str, aliases: list[str]) -> bool:
    if not answer:
        return False
    a = norm(answer)
    if not a:
        return False
    if "能不能" in a and norm(gold) in ("能", "不能"):
        return False
    cands = [norm(gold)] + [norm(x) for x in aliases]
    return any(c and c in a for c in cands)


def answer_in_context(ctx: str, gold: str, aliases: list[str]) -> bool:
    """Check whether gold answer or any alias appears verbatim (normalized) inside context."""
    nc = norm(ctx)
    cands = [norm(gold)] + [norm(x) for x in aliases]
    # Ignore 1-char yes/no answers like "能"/"不能" which trivially appear everywhere
    valid = [c for c in cands if len(c) >= 2]
    if not valid:
        valid = [c for c in cands if c]
    return any(c in nc for c in valid)


# =============================================================================
# 2. Exact BM25-IDF Lexical Engine (parity with P1/P2/P2.1)
# =============================================================================
_STOP_CJK = set("的了吗呢吧啊呀在是从把被和与对就也都要会能可这那有没里中上下个为以于及什样哪谁么几多少")
_PROMPT_SUFFIX_RE = re.compile(r"[（(][^（）()]{0,20}(?:简短|作答|只答|机构名)[^（）()]{0,20}[)）]")


def clean_query(s: str) -> str:
    return _PROMPT_SUFFIX_RE.sub("", s).strip()


def tokenize_bm25(s: str) -> list[str]:
    s = re.sub(r"[\s，。、；：！？“”‘’\"'（）()《》【】\[\]—\-·,.?!:;]+", "", s.lower())
    toks: list[str] = []
    n = len(s)
    for i in range(n):
        ch = s[i]
        if ch not in _STOP_CJK:
            toks.append(ch)
        if i + 2 <= n:
            bg = s[i : i + 2]
            if not (bg[0] in _STOP_CJK and bg[1] in _STOP_CJK):
                toks.append(bg)
                toks.append(bg)
        if i + 3 <= n:
            toks.append(s[i : i + 3])
    return toks


def bm25_rank(query: str, texts: list[str]) -> list[float]:
    q_toks = set(tokenize_bm25(clean_query(query)))
    doc_tfs = [Counter(tokenize_bm25(t)) for t in texts]
    N = len(texts) or 1
    avgdl = sum(sum(tf.values()) for tf in doc_tfs) / N or 1.0
    df: Counter[str] = Counter()
    for tf in doc_tfs:
        for t in q_toks:
            if tf[t] > 0:
                df[t] += 1
    k1, b = 1.5, 0.75
    scores: list[float] = []
    for tf in doc_tfs:
        dl = sum(tf.values()) or 1
        sc = 0.0
        for t in q_toks:
            f = tf[t]
            if f <= 0:
                continue
            idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        scores.append(sc)
    return scores


# =============================================================================
# 3. 5-Level Granularity Builders (Strict Token-Budget Alignment)
# =============================================================================
@dataclass
class Unit:
    uid: int
    chapter: int
    offset: int
    text: str
    opener: str = ""
    tok_len: int = 0


def build_fixed_chunks(novel_text: str, spans: list[dict], size: int, overlap: int, tok) -> list[Unit]:
    units: list[Unit] = []
    i = 0
    uid = 0
    while i < len(novel_text):
        piece = novel_text[i : i + size]
        ch_num = 1
        for idx, sp in enumerate(spans, 1):
            if sp["start"] <= i < sp["end"] + 5:
                ch_num = idx
                break
        units.append(Unit(uid=uid, chapter=ch_num, offset=i, text=piece, tok_len=len(tok.encode(piece, add_special_tokens=False))))
        uid += 1
        if i + size >= len(novel_text):
            break
        i += max(1, size - overlap)
    return units


def build_natural_segments(novel_text: str, spans: list[dict], tok, target_chars: int = 340, max_chars: int = 460) -> list[Unit]:
    units: list[Unit] = []
    uid = 0
    for ch_idx, sp in enumerate(spans, 1):
        ch_start = sp["start"]
        ch_text = novel_text[sp["start"] : sp["end"]]
        paras: list[tuple[int, int, str]] = []
        pos = 0
        for raw_p in ch_text.split("\n\n"):
            p = raw_p.strip()
            idx = ch_text.find(raw_p, pos)
            if p:
                paras.append((idx, idx + len(raw_p), p))
            pos = idx + len(raw_p) + 2
        opener = paras[0][2][:140] if paras else ch_text[:140]
        cur_ps: list[tuple[int, int, str]] = []
        cur_len = 0
        for p_start, p_end, p_txt in paras:
            if cur_ps and (cur_len + len(p_txt) > max_chars or cur_len >= target_chars):
                joined = "\n\n".join(x[2] for x in cur_ps)
                units.append(Unit(uid=uid, chapter=ch_idx, offset=ch_start + cur_ps[0][0], text=joined, opener=opener, tok_len=len(tok.encode(joined, add_special_tokens=False))))
                uid += 1
                cur_ps = [(p_start, p_end, p_txt)]
                cur_len = len(p_txt)
            else:
                cur_ps.append((p_start, p_end, p_txt))
                cur_len += len(p_txt)
        if cur_ps:
            joined = "\n\n".join(x[2] for x in cur_ps)
            units.append(Unit(uid=uid, chapter=ch_idx, offset=ch_start + cur_ps[0][0], text=joined, opener=opener, tok_len=len(tok.encode(joined, add_special_tokens=False))))
            uid += 1
    return units


def split_zh_sentences(text: str) -> list[tuple[int, str]]:
    """Split Chinese text into (local_offset, sentence) preserving sentence-ending punctuation."""
    out: list[tuple[int, str]] = []
    for m in re.finditer(r"[^。！？\n]+[。！？]?", text):
        s = m.group(0).strip()
        if len(s) >= 4:
            out.append((m.start(), s))
    return out


def pack_units_to_budget(
    units: list[Unit],
    scores: list[float],
    budget_tok: int,
    order: str = "offset_asc",
    include_anchor: bool = False,
    tok=None,
    seed: int = 42,
) -> tuple[str, list[int]]:
    """Greedily select top-scoring units to hit budget_tok cleanly without exceeding budget_tok * 1.06."""
    ranked = sorted(range(len(units)), key=lambda i: scores[i], reverse=True)
    chosen_ids: list[int] = []
    used = 0
    seen_ch_anchor: set[int] = set()
    hard_cap = int(budget_tok * 1.05)

    for idx in ranked:
        u = units[idx]
        add_tok = u.tok_len + 8
        if include_anchor and u.opener and u.chapter not in seen_ch_anchor and u.opener[:25] not in u.text:
            add_tok += len(tok.encode(u.opener, add_special_tokens=False)) + 10
        if chosen_ids and used + add_tok > hard_cap:
            continue
        chosen_ids.append(idx)
        used += add_tok
        seen_ch_anchor.add(u.chapter)
        if used >= int(budget_tok * 0.94):
            break

    if order == "offset_asc":
        chosen_ids.sort(key=lambda i: units[i].offset)
    elif order == "by_score":
        chosen_ids.sort(key=lambda i: scores[i], reverse=True)
    elif order == "shuffled":
        rng = random.Random(seed)
        rng.shuffle(chosen_ids)

    parts: list[str] = []
    emitted_anchor: set[int] = set()
    hit_chs: list[int] = []
    for idx in chosen_ids:
        u = units[idx]
        hit_chs.append(u.chapter)
        if include_anchor and u.opener and u.chapter not in emitted_anchor and u.opener[:25] not in u.text:
            parts.append(f"[场景开头] {u.opener}\n\n{u.text}")
            emitted_anchor.add(u.chapter)
        else:
            parts.append(u.text)
    return "\n\n---\n\n".join(parts), sorted(set(hit_chs))


def build_sent_unzip_context(
    nat_units: list[Unit],
    nat_scores: list[float],
    query: str,
    budget_tok: int,
    tok,
    top_cand_segs: int = 12,
) -> tuple[str, list[int]]:
    """G1_SentUnzip: Take top-12 natural paragraphs, extract top-scoring isolated sentences up to budget_tok."""
    top_ids = sorted(range(len(nat_units)), key=lambda i: nat_scores[i], reverse=True)[:top_cand_segs]
    sent_pool: list[Unit] = []
    uid = 0
    for sid in top_ids:
        u = nat_units[sid]
        for loc_off, stxt in split_zh_sentences(u.text):
            sent_pool.append(Unit(uid=uid, chapter=u.chapter, offset=u.offset + loc_off, text=stxt, tok_len=len(tok.encode(stxt, add_special_tokens=False))))
            uid += 1
    if not sent_pool:
        return "", []
    s_scores = bm25_rank(query, [x.text for x in sent_pool])
    return pack_units_to_budget(sent_pool, s_scores, budget_tok=budget_tok, order="offset_asc", include_anchor=False, tok=tok)


# =============================================================================
# 4. Qwen Pure BF16 Runner (GPU 0)
# =============================================================================
class QwenRunner:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda").eval()
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

    @torch.no_grad()
    def generate(self, sys_prompt: str, user_prompt: str, max_new_tokens: int = 32) -> tuple[str, int]:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.tok(prompt, return_tensors="pt").to("cuda")
        ptoks = int(inp["input_ids"].size(1))
        out = self.model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        gen_ids = out[0][ptoks:]
        text = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        del inp, out
        return text, ptoks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/media/a/AI/exp_p3_granularity")
    ap.add_argument("--model_path", default="/media/a/AI/exp_p3_granularity/models/Qwen2.5-3B-Instruct")
    ap.add_argument("--budget_tok", type=int, default=1700)
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = Path(args.work_dir)
    data_dir = work / "data"
    res_dir = work / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    novel_text = (data_dir / "novel_full.md").read_text(encoding="utf-8")
    spans = json.loads((data_dir / "chapter_spans.json").read_text(encoding="utf-8"))
    questions = json.loads((data_dir / "gold_fill_v4.json").read_text(encoding="utf-8"))["questions"]

    model_tag = Path(args.model_path).name
    print(f"=== D1 Novel P3 Eval | Model: {model_tag} | Budget: {args.budget_tok} tok ===", flush=True)
    runner = QwenRunner(args.model_path)
    tok = runner.tok
    novel_tokens = len(tok.encode(novel_text, add_special_tokens=False))
    print(f"Novel tokens: {novel_tokens:,} | Loaded VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Pre-build all 5 granularities
    u_fix160 = build_fixed_chunks(novel_text, spans, size=160, overlap=30, tok=tok)
    u_fix480 = build_fixed_chunks(novel_text, spans, size=480, overlap=80, tok=tok)
    u_nat = build_natural_segments(novel_text, spans, tok=tok, target_chars=340, max_chars=460)
    u_coarse = build_fixed_chunks(novel_text, spans, size=1200, overlap=150, tok=tok)
    print(f"Unit counts | Fix160={len(u_fix160)} | Fix480={len(u_fix480)} | NatPara={len(u_nat)} | Coarse1200={len(u_coarse)}", flush=True)

    txt_fix160 = [u.text for u in u_fix160]
    txt_fix480 = [u.text for u in u_fix480]
    txt_nat = [u.text for u in u_nat]
    txt_coarse = [u.text for u in u_coarse]

    # Pre-compute contexts for all arms
    arms_spec = [
        "C3_NoContext",
        "G1_SentUnzip",
        "G2_Fixed160",
        "G3_Fixed480",
        "G4_NaturalPara",
        "G4_NaturalPara_NoAnchor",
        "G5_Coarse1200",
        "G6_Long3400",
        "G4_Order_ByScore",
        "G4_Order_Shuffled",
        "G3_Order_ByScore",
        "G3_Order_Shuffled",
        "C1_Oracle_Chapters",
    ]

    all_rows: list[dict] = []
    summary: dict[str, dict] = {}
    B = args.budget_tok

    for arm in arms_spec:
        ok_n = all_hit_n = aic_n = aic_ok_n = 0
        ch_recs, ptoks_l = [], []
        t_arm = time.perf_counter()

        for qi, q in enumerate(questions):
            stem = q["stem"]
            oc = set(q["oracle_chapters"])
            if arm == "C3_NoContext":
                ctx, hit_chs = "", []
                raw, ptoks = runner.generate(SYS_PROMPT_NOCONTEXT, f"题目：\n{stem}", max_new_tokens=32)
            else:
                if arm == "G1_SentUnzip":
                    sc = bm25_rank(stem, txt_nat)
                    ctx, hit_chs = build_sent_unzip_context(u_nat, sc, stem, budget_tok=B, tok=tok, top_cand_segs=12)
                elif arm == "G2_Fixed160":
                    sc = bm25_rank(stem, txt_fix160)
                    ctx, hit_chs = pack_units_to_budget(u_fix160, sc, budget_tok=B, order="offset_asc", tok=tok)
                elif arm == "G3_Fixed480":
                    sc = bm25_rank(stem, txt_fix480)
                    ctx, hit_chs = pack_units_to_budget(u_fix480, sc, budget_tok=B, order="offset_asc", tok=tok)
                elif arm == "G3_Order_ByScore":
                    sc = bm25_rank(stem, txt_fix480)
                    ctx, hit_chs = pack_units_to_budget(u_fix480, sc, budget_tok=B, order="by_score", tok=tok)
                elif arm == "G3_Order_Shuffled":
                    sc = bm25_rank(stem, txt_fix480)
                    ctx, hit_chs = pack_units_to_budget(u_fix480, sc, budget_tok=B, order="shuffled", tok=tok, seed=100 + qi)
                elif arm == "G4_NaturalPara":
                    sc = bm25_rank(stem, txt_nat)
                    ctx, hit_chs = pack_units_to_budget(u_nat, sc, budget_tok=B, order="offset_asc", include_anchor=True, tok=tok)
                elif arm == "G4_NaturalPara_NoAnchor":
                    sc = bm25_rank(stem, txt_nat)
                    ctx, hit_chs = pack_units_to_budget(u_nat, sc, budget_tok=B, order="offset_asc", include_anchor=False, tok=tok)
                elif arm == "G4_Order_ByScore":
                    sc = bm25_rank(stem, txt_nat)
                    ctx, hit_chs = pack_units_to_budget(u_nat, sc, budget_tok=B, order="by_score", include_anchor=True, tok=tok)
                elif arm == "G4_Order_Shuffled":
                    sc = bm25_rank(stem, txt_nat)
                    ctx, hit_chs = pack_units_to_budget(u_nat, sc, budget_tok=B, order="shuffled", include_anchor=True, tok=tok, seed=200 + qi)
                elif arm == "G5_Coarse1200":
                    sc = bm25_rank(stem, txt_coarse)
                    ctx, hit_chs = pack_units_to_budget(u_coarse, sc, budget_tok=B, order="offset_asc", tok=tok)
                elif arm == "G6_Long3400":
                    sc = bm25_rank(stem, txt_nat)
                    ctx, hit_chs = pack_units_to_budget(u_nat, sc, budget_tok=B * 2, order="offset_asc", include_anchor=True, tok=tok)
                elif arm == "C1_Oracle_Chapters":
                    parts = [novel_text[spans[c - 1]["start"] : spans[c - 1]["end"]] for c in sorted(oc)]
                    ctx, hit_chs = "\n\n---\n\n".join(parts), sorted(oc)
                else:
                    raise ValueError(arm)
                raw, ptoks = runner.generate(SYS_PROMPT, f"材料：\n{ctx}\n\n题目：\n{stem}", max_new_tokens=32)

            ans = extract_fill(raw)
            ok = match_fill(ans, q["gold"], q.get("aliases", []))
            aic = False if arm == "C3_NoContext" else answer_in_context(ctx, q["gold"], q.get("aliases", []))
            rec = len(oc & set(hit_chs)) / float(len(oc))
            ah = oc.issubset(set(hit_chs))

            ok_n += int(ok)
            all_hit_n += int(ah)
            aic_n += int(aic)
            aic_ok_n += int(aic and ok)
            ch_recs.append(rec)
            ptoks_l.append(ptoks)
            all_rows.append({
                "arm": arm,
                "qid": q["id"],
                "raw": raw,
                "answer": ans,
                "gold": q["gold"],
                "correct": ok,
                "ans_in_ctx": aic,
                "prompt_tokens": ptoks,
                "hit_chapters": hit_chs,
                "oracle_ch_recall": round(rec, 3),
                "all_hit": ah,
            })

        avg_tok = sum(ptoks_l) / len(ptoks_l)
        rcr = (aic_ok_n / aic_n) if aic_n > 0 else 0.0
        comp = novel_tokens / avg_tok
        summary[arm] = {
            "ok": ok_n,
            "n": len(questions),
            "acc": round(ok_n / len(questions), 4),
            "ch_rec": round(sum(ch_recs) / len(ch_recs), 4),
            "all_hit": all_hit_n,
            "ans_in_ctx": aic_n,
            "ans_in_ctx_rate": round(aic_n / len(questions), 4),
            "rcr": round(rcr, 4),
            "avg_prompt_tokens": round(avg_tok, 1),
            "compression_ratio": round(comp, 2),
            "elapsed_s": round(time.perf_counter() - t_arm, 1),
        }
        print(
            f"  {arm:24s} | ok={ok_n:2d}/16 ({ok_n/16*100:5.1f}%) | ch_rec={summary[arm]['ch_rec']:.3f} | "
            f"all_hit={all_hit_n:2d}/16 | aic={aic_n:2d}/16 | RCR={rcr*100:5.1f}% | tok={avg_tok:6.0f} ({comp:5.1f}x) | {summary[arm]['elapsed_s']:4.1f}s",
            flush=True,
        )
        torch.cuda.empty_cache()

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    out_obj = {
        "dataset": "D1_novel_16q",
        "model": model_tag,
        "budget_tok": B,
        "novel_tokens": novel_tokens,
        "peak_vram_gb": round(peak_gb, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "rows": all_rows,
    }
    out_path = res_dir / f"d1_novel_{model_tag}.json"
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE in {out_obj['elapsed_s']}s | Peak VRAM: {peak_gb:.2f} GB | Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
