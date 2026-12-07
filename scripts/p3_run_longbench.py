"""P3 Experiment Script 2: Public LongBench (D2 MultiFieldQA-zh & D3 NarrativeQA-100).

Evaluates 5 strictly token-budget-aligned granularities (G1_SentUnzip..G5_Coarse1200),
noise cliff (G6_Long3400), and identical-byte order arms (Order_Asc / Order_ByScore / Order_Shuffled),
with mandatory C3_NoContext anti-prior subset filtering, Evidence Coverage (ans_in_ctx),
Reading Conversion Rate (RCR = E[F1 | ans_in_ctx=1]), and 10,000x Paired Bootstrap p-values.

Resume-safe: checkpoints each completed (dataset, arm) immediately to JSONL so interruptions never lose progress.

Usage:
    source /media/a/AI/exp_p3_granularity/env.sh
    python scripts/p3_run_longbench.py --model_path models/Qwen2.5-3B-Instruct --dataset both
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import string
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import jieba
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

jieba.setLogLevel(20)

# =============================================================================
# 1. Official LongBench F1 Metrics (Chinese & English verbatim parity)
# =============================================================================
_ZH_PUNCT = set("，。、；：！？“”‘’\"'（）()《》【】[]—-·,.?!:;…～~`@#$%^&*_+=|\\/<>")
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EN_PUNCT = set(string.punctuation)


def normalize_en(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _EN_PUNCT)
    s = _EN_ARTICLES.sub(" ", s)
    return " ".join(s.split())


def normalize_zh(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in _ZH_PUNCT and not ch.isspace())
    return s


def f1_tokens(pred_toks: list[str], gold_toks: list[str]) -> float:
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    common = Counter(pred_toks) & Counter(gold_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    p = n_same / len(pred_toks)
    r = n_same / len(gold_toks)
    return 2.0 * p * r / (p + r)


def qa_f1_score_en(pred: str, golds: list[str]) -> float:
    p_toks = normalize_en(pred).split()
    return max((f1_tokens(p_toks, normalize_en(g).split()) for g in golds), default=0.0)


def qa_f1_score_zh(pred: str, golds: list[str]) -> float:
    p_toks = [t for t in jieba.cut(pred) if normalize_zh(t)]
    p_toks = [normalize_zh(t) for t in p_toks]
    best = 0.0
    for g in golds:
        g_toks = [normalize_zh(t) for t in jieba.cut(g) if normalize_zh(t)]
        best = max(best, f1_tokens(p_toks, g_toks))
    return best


def clean_pred_line(raw: str) -> str:
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    ans = lines[0]
    ans = re.sub(r"^(?:答案|回答|Answer)\s*[:：]\s*", "", ans, flags=re.I).strip()
    return ans


def check_ans_in_ctx(ctx: str, golds: list[str], lang: str) -> bool:
    """Evidence coverage proxy: whether any gold answer's normalized tokens appear in context."""
    if not ctx:
        return False
    if lang == "zh":
        nc = normalize_zh(ctx)
        for g in golds:
            ng = normalize_zh(g)
            if not ng:
                continue
            if len(ng) <= 12 and ng in nc:
                return True
            g_toks = [normalize_zh(t) for t in jieba.cut(g) if len(normalize_zh(t)) >= 2]
            if g_toks and sum(1 for t in g_toks if t in nc) / len(g_toks) >= 0.70:
                return True
        return False
    else:
        nc = normalize_en(ctx)
        nc_set = set(nc.split())
        for g in golds:
            ng = normalize_en(g)
            if not ng:
                continue
            if ng in nc:
                return True
            g_toks = [t for t in ng.split() if len(t) >= 3]
            if g_toks and sum(1 for t in g_toks if t in nc_set) / len(g_toks) >= 0.75:
                return True
        return False


# =============================================================================
# 2. Fast Unified BM25 (CJK 1/2/3-gram for zh, Word tokens for en)
# =============================================================================
_STOP_CJK = set("的了吗呢吧啊呀在是从把被和与对就也都要会能可这那有没里中上下个为以于及什样哪谁么几多少")
_STOP_EN = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "this", "that", "these", "those", "it", "its", "he", "she", "they", "him", "her", "them", "his", "their",
    "what", "who", "where", "when", "why", "how", "which", "as", "into", "about", "not",
}


def tokenize_bm25_lang(s: str, lang: str) -> list[str]:
    if lang == "zh":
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
    else:
        words = re.findall(r"[a-z0-9]+", s.lower())
        return [w for w in words if len(w) >= 2 and w not in _STOP_EN]


def bm25_rank_lang(query: str, texts: list[str], lang: str) -> list[float]:
    q_toks = set(tokenize_bm25_lang(query, lang))
    if not q_toks or not texts:
        return [0.0] * len(texts)
    doc_tfs = [Counter(tokenize_bm25_lang(t, lang)) for t in texts]
    N = len(texts)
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
# 3. Granularity Builders (with NarrativeQA Double-Newline Hygiene!)
# =============================================================================
@dataclass
class Chunk:
    offset: int
    text: str
    tok_len: int
    anchor: str = ""


def split_sentences_lang(text: str, lang: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    if lang == "zh":
        for m in re.finditer(r"[^。！？\n]+[。！？]?", text):
            s = m.group(0).strip()
            if len(s) >= 4:
                out.append((m.start(), s))
    else:
        for m in re.finditer(r"[^.!?\n]+[.!?]?", text):
            s = " ".join(m.group(0).split())
            if len(s) >= 12:
                out.append((m.start(), s))
    return out


def make_fixed_chunks(doc: str, lang: str, size: int, overlap: int, tok) -> list[Chunk]:
    chunks: list[Chunk] = []
    if lang == "zh":
        i = 0
        while i < len(doc):
            piece = doc[i : i + size].strip()
            if piece:
                chunks.append(Chunk(offset=i, text=piece, tok_len=len(tok.encode(piece, add_special_tokens=False))))
            if i + size >= len(doc):
                break
            i += max(1, size - overlap)
    else:
        # Word-based sliding window for English
        matches = list(re.finditer(r"\S+", doc))
        n = len(matches)
        i = 0
        while i < n:
            j = min(n, i + size)
            s_off = matches[i].start()
            e_off = matches[j - 1].end()
            piece = " ".join(doc[s_off:e_off].split())
            if piece:
                chunks.append(Chunk(offset=s_off, text=piece, tok_len=len(tok.encode(piece, add_special_tokens=False))))
            if j >= n:
                break
            i += max(1, size - overlap)
    return chunks


def make_natural_paragraphs(doc: str, lang: str, tok) -> list[Chunk]:
    """Natural paragraph segmentation respecting true paragraph boundaries.

    Critical hygiene for English NarrativeQA (Gutenberg / movie scripts):
    - Split on blank lines (\\n\\n+); fold single hard-wrap newlines inside a paragraph into spaces!
    - For Chinese docs that use single \\n per paragraph (few \\n\\n), fall back to single \\n.
    - Merge tiny lines (<120 zh chars / <75 en words); split giant walls (>520 zh chars / >360 en words)
      strictly at sentence boundaries.
    """
    raw_paras: list[tuple[int, str]] = []
    if lang == "en":
        # Prefer double newline so 80-char hard wraps are folded cleanly
        if doc.count("\n\n") >= 8:
            parts = re.split(r"\n\s*\n", doc)
            pos = 0
            for p in parts:
                idx = doc.find(p, pos)
                pos = idx + len(p)
                cleaned = " ".join(p.split())
                if cleaned:
                    raw_paras.append((idx, cleaned))
        else:
            pos = 0
            for p in doc.splitlines():
                idx = doc.find(p, pos)
                pos = idx + len(p)
                cleaned = " ".join(p.split())
                if cleaned:
                    raw_paras.append((idx, cleaned))
        min_u, target_u, max_u = 75, 240, 360
        measure = lambda s: len(s.split())
    else:
        sep_re = r"\n\s*\n" if doc.count("\n\n") >= 8 else r"\n+"
        parts = re.split(sep_re, doc)
        pos = 0
        for p in parts:
            idx = doc.find(p, pos)
            pos = idx + len(p)
            cleaned = p.strip()
            if cleaned:
                raw_paras.append((idx, cleaned))
        min_u, target_u, max_u = 120, 340, 520
        measure = len

    # Split any giant wall strictly on sentence boundaries
    norm_paras: list[tuple[int, str]] = []
    for off, ptxt in raw_paras:
        if measure(ptxt) <= max_u:
            norm_paras.append((off, ptxt))
        else:
            sents = split_sentences_lang(ptxt, lang)
            buf, buf_off, buf_len = [], off, 0
            for soff, stxt in sents:
                sl = measure(stxt)
                if buf and buf_len + sl > max_u:
                    norm_paras.append((buf_off, (" " if lang == "en" else "").join(buf)))
                    buf, buf_off, buf_len = [stxt], off + soff, sl
                else:
                    if not buf:
                        buf_off = off + soff
                    buf.append(stxt)
                    buf_len += sl
            if buf:
                norm_paras.append((buf_off, (" " if lang == "en" else "").join(buf)))

    # Merge short consecutive lines/dialogue into coherent natural paragraph units
    merged: list[Chunk] = []
    cur_txt: list[str] = []
    cur_off = 0
    cur_len = 0
    for off, ptxt in norm_paras:
        pl = measure(ptxt)
        if cur_txt and (cur_len + pl > max_u or cur_len >= target_u):
            joined = "\n\n".join(cur_txt)
            merged.append(Chunk(offset=cur_off, text=joined, tok_len=len(tok.encode(joined, add_special_tokens=False))))
            cur_txt, cur_off, cur_len = [ptxt], off, pl
        else:
            if not cur_txt:
                cur_off = off
            cur_txt.append(ptxt)
            cur_len += pl
    if cur_txt:
        joined = "\n\n".join(cur_txt)
        merged.append(Chunk(offset=cur_off, text=joined, tok_len=len(tok.encode(joined, add_special_tokens=False))))

    # Attach preceding short heading/anchor if previous chunk is very short or doc opening
    doc_lead = merged[0].text[:160] if merged else ""
    for k, ch in enumerate(merged):
        ch.anchor = doc_lead if k > 0 else ""
    return merged


def pack_chunks_strict(
    chunks: list[Chunk],
    scores: list[float],
    budget_tok: int,
    order: str = "offset_asc",
    seed: int = 42,
) -> str:
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    chosen: list[int] = []
    used = 0
    hard_cap = int(budget_tok * 1.05)

    for idx in ranked:
        add = chunks[idx].tok_len + 6
        if chosen and used + add > hard_cap:
            continue
        chosen.append(idx)
        used += add
        if used >= int(budget_tok * 0.94):
            break

    if order == "offset_asc":
        chosen.sort(key=lambda i: chunks[i].offset)
    elif order == "by_score":
        chosen.sort(key=lambda i: scores[i], reverse=True)
    elif order == "shuffled":
        rng = random.Random(seed)
        rng.shuffle(chosen)

    return "\n\n---\n\n".join(chunks[i].text for i in chosen)


def make_sent_unzip_ctx(nat_chunks: list[Chunk], nat_scores: list[float], query: str, lang: str, budget_tok: int, tok) -> str:
    top_ids = sorted(range(len(nat_chunks)), key=lambda i: nat_scores[i], reverse=True)[:12]
    pool: list[Chunk] = []
    for cid in top_ids:
        c = nat_chunks[cid]
        for lo, stxt in split_sentences_lang(c.text, lang):
            pool.append(Chunk(offset=c.offset + lo, text=stxt, tok_len=len(tok.encode(stxt, add_special_tokens=False))))
    if not pool:
        return ""
    s_sc = bm25_rank_lang(query, [p.text for p in pool], lang)
    return pack_chunks_strict(pool, s_sc, budget_tok=budget_tok, order="offset_asc")


# =============================================================================
# 4. Paired Bootstrap Significance Test (10,000 resamples)
# =============================================================================
def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 42) -> dict:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p_two = float(2.0 * min((means <= 0.0).mean(), (means >= 0.0).mean()))
    return {"delta": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_value": round(min(1.0, p_two), 4)}


# =============================================================================
# 5. Model Runner
# =============================================================================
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
    def generate(self, sys_prompt: str, user_prompt: str, max_new_tokens: int = 48) -> tuple[str, int]:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.tok(prompt, return_tensors="pt").to("cuda")
        ptoks = int(inp["input_ids"].size(1))
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0][ptoks:], skip_special_tokens=True).strip()
        del inp, out
        return text, ptoks


def load_filtered_dataset(work: Path, name: str) -> tuple[list[dict], str]:
    raw_dir = work / "data" / "longbench_raw" / "data"
    if name == "multifieldqa_zh":
        rows = [json.loads(ln) for ln in (raw_dir / "multifieldqa_zh.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        filt = [r for r in rows if len(r["context"]) >= 3500]
        if len(filt) < 100:
            filt = sorted(rows, key=lambda r: len(r["context"]), reverse=True)[:150]
        return filt, "zh"
    elif name == "narrativeqa":
        rows = [json.loads(ln) for ln in (raw_dir / "narrativeqa.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        filt = [r for r in rows if len(r["context"]) >= 25000]
        rng = random.Random(42)
        if len(filt) > 100:
            filt = rng.sample(filt, 100)
        return filt, "en"
    else:
        raise ValueError(name)


def run_one_dataset(runner: QwenRunner, work: Path, ds_name: str, model_tag: str, budget_tok: int) -> dict:
    samples, lang = load_filtered_dataset(work, ds_name)
    res_dir = work / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = res_dir / f"ckpt_{ds_name}_{model_tag}.jsonl"

    # Load resume checkpoint if present
    done_map: dict[tuple[str, str], dict] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_map[(rec["arm"], rec["sid"])] = rec
        print(f"[{ds_name}] Loaded {len(done_map)} cached rows from {ckpt_path.name}", flush=True)

    sys_zh = "只根据给定材料简洁回答问题，不要编造或多余解释，直接给出简短答案。"
    sys_en = "Answer the question concisely based ONLY on the given excerpts. Output a short direct answer without explanation."
    sys_nc_zh = "你没有任何参考材料。请直接简洁回答问题；若无法确定请回答“无法确定”。"
    sys_nc_en = "You have no reference text. Give a short direct answer, or say 'Unknown' if unsure."
    sys_p = sys_zh if lang == "zh" else sys_en
    sys_nc = sys_nc_zh if lang == "zh" else sys_nc_en

    arms = [
        "C3_NoContext",
        "G1_SentUnzip",
        "G2_Fixed160",
        "G3_Fixed480",
        "G4_NaturalPara",
        "G5_Coarse1200",
        "G6_Long3400",
        "G4_Order_ByScore",
        "G4_Order_Shuffled",
    ]

    tok = runner.tok
    print(f"\n================ {ds_name} (N={len(samples)}, lang={lang}, budget={budget_tok}) ================", flush=True)

    # Pre-segment each sample once to keep retrieval fast and 100% consistent across arms
    t_prep = time.perf_counter()
    prep_cache: list[dict] = []
    for idx, s in enumerate(samples):
        doc = s["context"]
        q = s["input"]
        sid = str(s.get("_id", f"{ds_name}_{idx:04d}"))
        if lang == "zh":
            c160 = make_fixed_chunks(doc, "zh", 160, 30, tok)
            c480 = make_fixed_chunks(doc, "zh", 480, 80, tok)
            c1200 = make_fixed_chunks(doc, "zh", 1200, 150, tok)
        else:
            c160 = make_fixed_chunks(doc, "en", 120, 25, tok)
            c480 = make_fixed_chunks(doc, "en", 350, 60, tok)
            c1200 = make_fixed_chunks(doc, "en", 900, 120, tok)
        cnat = make_natural_paragraphs(doc, lang, tok)

        sc160 = bm25_rank_lang(q, [x.text for x in c160], lang)
        sc480 = bm25_rank_lang(q, [x.text for x in c480], lang)
        scnat = bm25_rank_lang(q, [x.text for x in cnat], lang)
        sc1200 = bm25_rank_lang(q, [x.text for x in c1200], lang)

        ctxs = {
            "C3_NoContext": "",
            "G1_SentUnzip": make_sent_unzip_ctx(cnat, scnat, q, lang, budget_tok, tok),
            "G2_Fixed160": pack_chunks_strict(c160, sc160, budget_tok, "offset_asc"),
            "G3_Fixed480": pack_chunks_strict(c480, sc480, budget_tok, "offset_asc"),
            "G4_NaturalPara": pack_chunks_strict(cnat, scnat, budget_tok, "offset_asc"),
            "G5_Coarse1200": pack_chunks_strict(c1200, sc1200, budget_tok, "offset_asc"),
            "G6_Long3400": pack_chunks_strict(cnat, scnat, budget_tok * 2, "offset_asc"),
            "G4_Order_ByScore": pack_chunks_strict(cnat, scnat, budget_tok, "by_score"),
            "G4_Order_Shuffled": pack_chunks_strict(cnat, scnat, budget_tok, "shuffled", seed=1000 + idx),
        }
        prep_cache.append({"sid": sid, "q": q, "golds": s["answers"], "doc_chars": len(doc), "ctxs": ctxs})
    print(f"[{ds_name}] Pre-built all 9 arms for {len(samples)} samples in {time.perf_counter()-t_prep:.1f}s", flush=True)

    with ckpt_path.open("a", encoding="utf-8") as fout:
        for arm in arms:
            t_arm = time.perf_counter()
            new_cnt = 0
            for item in prep_cache:
                key = (arm, item["sid"])
                if key in done_map:
                    continue
                ctx = item["ctxs"][arm]
                if arm == "C3_NoContext":
                    up = f"问题：{item['q']}" if lang == "zh" else f"Question: {item['q']}"
                    raw, ptoks = runner.generate(sys_nc, up, max_new_tokens=48)
                else:
                    up = (
                        f"材料：\n{ctx}\n\n问题：{item['q']}"
                        if lang == "zh"
                        else f"Excerpts:\n{ctx}\n\nQuestion: {item['q']}"
                    )
                    raw, ptoks = runner.generate(sys_p, up, max_new_tokens=48)
                pred = clean_pred_line(raw)
                f1 = qa_f1_score_zh(pred, item["golds"]) if lang == "zh" else qa_f1_score_en(pred, item["golds"])
                aic = False if arm == "C3_NoContext" else check_ans_in_ctx(ctx, item["golds"], lang)
                rec = {
                    "arm": arm,
                    "sid": item["sid"],
                    "pred": pred,
                    "golds": item["golds"],
                    "f1": round(f1, 4),
                    "ans_in_ctx": aic,
                    "prompt_tokens": ptoks,
                }
                done_map[key] = rec
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                new_cnt += 1
            fout.flush()
            arm_rows = [done_map[(arm, it["sid"])] for it in prep_cache]
            mean_f1 = sum(r["f1"] for r in arm_rows) / len(arm_rows)
            aic_rows = [r for r in arm_rows if r["ans_in_ctx"]]
            aic_rate = len(aic_rows) / len(arm_rows)
            rcr = sum(r["f1"] for r in aic_rows) / len(aic_rows) if aic_rows else 0.0
            avg_tok = sum(r["prompt_tokens"] for r in arm_rows) / len(arm_rows)
            print(
                f"  {arm:18s} | F1={mean_f1*100:5.2f} | aic={aic_rate*100:5.1f}% | RCR={rcr*100:5.2f} | "
                f"tok={avg_tok:6.0f} | new={new_cnt:3d} ({time.perf_counter()-t_arm:5.1f}s)",
                flush=True,
            )
            torch.cuda.empty_cache()

    # Anti-prior subset: samples where C3_NoContext F1 < 0.20
    ap_sids = {it["sid"] for it in prep_cache if done_map[("C3_NoContext", it["sid"])]["f1"] < 0.20}
    summary: dict[str, dict] = {}
    for arm in arms:
        rows_all = [done_map[(arm, it["sid"])] for it in prep_cache]
        rows_ap = [r for r in rows_all if r["sid"] in ap_sids]
        aic_all = [r for r in rows_all if r["ans_in_ctx"]]
        aic_ap = [r for r in rows_ap if r["ans_in_ctx"]]
        summary[arm] = {
            "n_all": len(rows_all),
            "f1_all": round(sum(r["f1"] for r in rows_all) / len(rows_all), 4),
            "n_antiprior": len(rows_ap),
            "f1_antiprior": round(sum(r["f1"] for r in rows_ap) / len(rows_ap), 4) if rows_ap else 0.0,
            "ans_in_ctx_rate": round(len(aic_all) / len(rows_all), 4),
            "rcr_all": round(sum(r["f1"] for r in aic_all) / len(aic_all), 4) if aic_all else 0.0,
            "rcr_antiprior": round(sum(r["f1"] for r in aic_ap) / len(aic_ap), 4) if aic_ap else 0.0,
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows_all) / len(rows_all), 1),
        }

    # Paired Bootstrap significance tests (all + anti-prior)
    pairs = [
        ("G4_NaturalPara", "G1_SentUnzip"),
        ("G4_NaturalPara", "G2_Fixed160"),
        ("G4_NaturalPara", "G3_Fixed480"),
        ("G4_NaturalPara", "G5_Coarse1200"),
        ("G4_NaturalPara", "G4_Order_ByScore"),
        ("G4_NaturalPara", "G4_Order_Shuffled"),
    ]
    boot: dict[str, dict] = {}
    print(f"\n--- Paired Bootstrap ({ds_name}, anti-prior N={len(ap_sids)}/{len(samples)}) ---")
    for a_name, b_name in pairs:
        fa = [done_map[(a_name, it["sid"])]["f1"] for it in prep_cache]
        fb = [done_map[(b_name, it["sid"])]["f1"] for it in prep_cache]
        fa_ap = [done_map[(a_name, it["sid"])]["f1"] for it in prep_cache if it["sid"] in ap_sids]
        fb_ap = [done_map[(b_name, it["sid"])]["f1"] for it in prep_cache if it["sid"] in ap_sids]
        ba = paired_bootstrap(fa, fb)
        bap = paired_bootstrap(fa_ap, fb_ap) if fa_ap else {}
        boot[f"{a_name}_vs_{b_name}"] = {"all": ba, "antiprior": bap}
        print(f"  {a_name} vs {b_name:17s} | ALL Δ={ba['delta']*100:+6.2f} (p={ba['p_value']:.4f}) | AP Δ={bap.get('delta',0)*100:+6.2f} (p={bap.get('p_value',1):.4f})", flush=True)

    out_obj = {
        "dataset": ds_name,
        "lang": lang,
        "model": model_tag,
        "budget_tok": budget_tok,
        "n_samples": len(samples),
        "n_antiprior": len(ap_sids),
        "summary": summary,
        "bootstrap": boot,
    }
    out_path = res_dir / f"{ds_name}_{model_tag}_summary.json"
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_path}", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/media/a/AI/exp_p3_granularity")
    ap.add_argument("--model_path", default="/media/a/AI/exp_p3_granularity/models/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset", choices=["multifieldqa_zh", "narrativeqa", "both"], default="both")
    ap.add_argument("--budget_tok", type=int, default=1700)
    args = ap.parse_args()

    work = Path(args.work_dir)
    model_tag = Path(args.model_path).name
    t0 = time.perf_counter()
    print(f"=== Loading {model_tag} (pure BF16, GPU 0) ===", flush=True)
    runner = QwenRunner(args.model_path)
    print(f"Loaded VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    ds_list = ["multifieldqa_zh", "narrativeqa"] if args.dataset == "both" else [args.dataset]
    for ds in ds_list:
        run_one_dataset(runner, work, ds, model_tag, args.budget_tok)

    print(f"\nALL LONGBENCH DONE in {time.perf_counter()-t0:.1f}s | Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
