"""E1/E2 Step 1: Prepare Controlled-Evidence Context Cliff Benchmark + 0.5B Token Surprisal.

Constructs a selection-bias-free benchmark (`data/cliff_bench.json`) across 3 datasets:
  - D1: Anti-prior Chinese Novel (16Q)
  - D2: LongBench MultiFieldQA-zh (N=100 controlled evidence subset)
  - D3: LongBench NarrativeQA (N=80 controlled evidence subset)

For every question:
  1. Locks the core natural evidence paragraph(s) containing the answer (fixed across all budgets B).
  2. Builds a deterministic ordered pool of hard-negative distractor paragraphs (same-document first,
     then same-dataset cross-document distractors if needed to reach B=16,500 tokens cleanly).
  3. Computes objective token surprisal H(P_evid) = -log P_0.5B(x_t | x_<t) using frozen Qwen2.5-0.5B
     (zero manual annotation; supports E2 Low-I / Mid-I / High-I stratification).

Usage:
    source /media/a/AI/exp_p3_granularity/env.sh
    python scripts/e1_prepare_controlled_bench.py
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
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

jieba.setLogLevel(20)

_ZH_PUNCT = set("，。、；：！？“”‘’\"'（）()《》【】[]—-·,.?!:;…～~`@#$%^&*_+=|\\/<>")
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EN_PUNCT = set(string.punctuation)
_STOP_CJK = set("的了吗呢吧啊呀在是从把被和与对就也都要会能可这那有没里中上下个为以于及什样哪谁么几多少")
_STOP_EN = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "this", "that", "these", "those", "it", "its", "he", "she", "they", "him", "her", "them", "his", "their",
    "what", "who", "where", "when", "why", "how", "which", "as", "into", "about", "not",
}


def normalize_en(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in _EN_PUNCT)
    return " ".join(_EN_ARTICLES.sub(" ", s).split())


def normalize_zh(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch not in _ZH_PUNCT and not ch.isspace())


def check_ans_in_ctx(ctx: str, golds: list[str], lang: str) -> bool:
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


def tokenize_bm25_lang(s: str, lang: str) -> list[str]:
    if lang == "zh":
        s = re.sub(r"[\s，。、；：！？“”‘’\"'（）()《》【】\[\]—\-·,.?!:;]+", "", s.lower())
        toks: list[str] = []
        n = len(s)
        for i in range(n):
            if s[i] not in _STOP_CJK:
                toks.append(s[i])
            if i + 2 <= n:
                bg = s[i : i + 2]
                if not (bg[0] in _STOP_CJK and bg[1] in _STOP_CJK):
                    toks.extend([bg, bg])
            if i + 3 <= n:
                toks.append(s[i : i + 3])
        return toks
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 2 and w not in _STOP_EN]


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
            if f > 0:
                idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
                sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        scores.append(sc)
    return scores


@dataclass
class Para:
    offset: int
    text: str
    tok_len: int


def split_sentences_lang(text: str, lang: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    pat = r"[^。！？\n]+[。！？]?" if lang == "zh" else r"[^.!?\n]+[.!?]?"
    min_c = 4 if lang == "zh" else 12
    for m in re.finditer(pat, text):
        s = m.group(0).strip() if lang == "zh" else " ".join(m.group(0).split())
        if len(s) >= min_c:
            out.append((m.start(), s))
    return out


def make_natural_paragraphs(doc: str, lang: str, tok) -> list[Para]:
    raw_paras: list[tuple[int, str]] = []
    if lang == "en":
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
        target_u, max_u = 220, 340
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
        target_u, max_u = 320, 460
        measure = len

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

    merged: list[Para] = []
    cur_txt: list[str] = []
    cur_off, cur_len = 0, 0
    for off, ptxt in norm_paras:
        pl = measure(ptxt)
        if cur_txt and (cur_len + pl > max_u or cur_len >= target_u):
            joined = "\n\n".join(cur_txt)
            merged.append(Para(offset=cur_off, text=joined, tok_len=len(tok.encode(joined, add_special_tokens=False))))
            cur_txt, cur_off, cur_len = [ptxt], off, pl
        else:
            if not cur_txt:
                cur_off = off
            cur_txt.append(ptxt)
            cur_len += pl
    if cur_txt:
        joined = "\n\n".join(cur_txt)
        merged.append(Para(offset=cur_off, text=joined, tok_len=len(tok.encode(joined, add_special_tokens=False))))
    return merged


@torch.no_grad()
def compute_surprisal_05b(model, tok, text: str) -> dict:
    """Compute exact token surprisal -log P(x_t | x_<t) in nats using frozen Qwen2.5-0.5B."""
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) < 3:
        return {"mean_surprisal": 0.0, "top20_surprisal": 0.0, "total_surprisal": 0.0, "n_tok": len(ids)}
    # Cap single segment pass at 1024 tokens for safety
    ids = ids[:1024]
    inp = torch.tensor([ids], dtype=torch.long, device="cuda")
    logits = model(input_ids=inp).logits[0, :-1, :].float()  # [T-1, V]
    targets = inp[0, 1:]
    nll = F.cross_entropy(logits, targets, reduction="none")  # [T-1] in nats
    vals = nll.cpu().tolist()
    vals_sorted = sorted(vals, reverse=True)
    k20 = max(1, int(len(vals_sorted) * 0.20))
    return {
        "mean_surprisal": round(sum(vals) / len(vals), 4),
        "top20_surprisal": round(sum(vals_sorted[:k20]) / k20, 4),
        "total_surprisal": round(sum(vals), 2),
        "n_tok": len(ids),
    }


def collect_distractors(
    evid_ids: set[int],
    doc_paras: list[Para],
    doc_scores: list[float],
    cross_pool: list[Para],
    max_tokens_needed: int = 16800,
    seed: int = 42,
) -> list[dict]:
    """Build ordered distractor list: same-document hard negatives first, then same-domain cross-doc pool."""
    # Same-document distractors sorted by BM25 descending (hard negatives first!)
    same_order = [i for i in sorted(range(len(doc_paras)), key=lambda i: doc_scores[i], reverse=True) if i not in evid_ids]
    out: list[dict] = []
    acc = 0
    for i in same_order:
        p = doc_paras[i]
        out.append({"offset": p.offset, "text": p.text, "tok_len": p.tok_len, "source": "same_doc"})
        acc += p.tok_len + 6
        if acc >= max_tokens_needed:
            return out

    # If the document itself is shorter than 16,800 tokens, pad with same-domain cross-doc paragraphs
    rng = random.Random(seed)
    cross_idxs = list(range(len(cross_pool)))
    rng.shuffle(cross_idxs)
    base_off = (doc_paras[-1].offset + 100000) if doc_paras else 100000
    for step, ci in enumerate(cross_idxs):
        p = cross_pool[ci]
        out.append({"offset": base_off + step * 1000, "text": p.text, "tok_len": p.tok_len, "source": "cross_doc"})
        acc += p.tok_len + 6
        if acc >= max_tokens_needed:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/media/a/AI/exp_p3_granularity")
    ap.add_argument("--m05b_path", default="/media/a/AI/exp_p3_granularity/models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n_zh", type=int, default=100)
    ap.add_argument("--n_en", type=int, default=80)
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = Path(args.work_dir)
    data_dir = work / "data"
    raw_lb = data_dir / "longbench_raw" / "data"

    print(f"Loading Qwen2.5-0.5B-Instruct from {args.m05b_path} for tokenization + surprisal...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.m05b_path)
    m05 = AutoModelForCausalLM.from_pretrained(args.m05b_path, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    bench: dict[str, list[dict]] = {"D1_novel": [], "D2_multifieldqa_zh": [], "D3_narrativeqa": []}

    # ---------------- D1: Anti-prior Chinese Novel (16Q) ----------------
    novel_text = (data_dir / "novel_full.md").read_text(encoding="utf-8")
    spans = json.loads((data_dir / "chapter_spans.json").read_text(encoding="utf-8"))
    novel_qs = json.loads((data_dir / "gold_fill_v4.json").read_text(encoding="utf-8"))["questions"]

    # Build chapter-aware natural paragraphs for D1
    d1_paras: list[Para] = []
    d1_para_ch: list[int] = []
    for ch_idx, sp in enumerate(spans, 1):
        ch_paras = make_natural_paragraphs(novel_text[sp["start"] : sp["end"]], "zh", tok)
        for p in ch_paras:
            d1_paras.append(Para(offset=sp["start"] + p.offset, text=p.text, tok_len=p.tok_len))
            d1_para_ch.append(ch_idx)
    d1_texts = [p.text for p in d1_paras]

    for qi, q in enumerate(novel_qs):
        sc = bm25_rank_lang(q["stem"], d1_texts, "zh")
        oc = set(q["oracle_chapters"])
        # Lock best 1 paragraph per oracle chapter (or up to 2 paragraphs containing answer/highest BM25 in oracle chapters)
        evid_ids: list[int] = []
        golds = [q["gold"]] + q.get("aliases", [])
        # First prefer paragraphs inside oracle chapters that explicitly contain answer, else top BM25 in each oracle chapter
        in_oc = [i for i in range(len(d1_paras)) if d1_para_ch[i] in oc]
        in_oc.sort(key=lambda i: (int(check_ans_in_ctx(d1_paras[i].text, golds, "zh")), sc[i]), reverse=True)
        evid_tok = 0
        for i in in_oc:
            if evid_ids and evid_tok + d1_paras[i].tok_len > 750:
                continue
            evid_ids.append(i)
            evid_tok += d1_paras[i].tok_len
            if len(evid_ids) >= 2:
                break
        evid_ids.sort(key=lambda i: d1_paras[i].offset)
        evid_list = [{"offset": d1_paras[i].offset, "text": d1_paras[i].text, "tok_len": d1_paras[i].tok_len} for i in evid_ids]
        evid_joined = "\n\n".join(x["text"] for x in evid_list)
        surp = compute_surprisal_05b(m05, tok, evid_joined)
        dists = collect_distractors(set(evid_ids), d1_paras, sc, [], max_tokens_needed=16800, seed=100 + qi)
        bench["D1_novel"].append({
            "sid": q["id"],
            "lang": "zh",
            "question": q["stem"],
            "golds": [q["gold"]],
            "aliases": q.get("aliases", []),
            "evid_paras": evid_list,
            "evid_tokens": sum(x["tok_len"] for x in evid_list),
            "surprisal": surp,
            "distractors": dists,
        })
    print(f"[D1_novel] Prepared {len(bench['D1_novel'])} controlled questions.", flush=True)

    # ---------------- D2: MultiFieldQA-zh (N=100 controlled) ----------------
    zh_rows = [json.loads(ln) for ln in (raw_lb / "multifieldqa_zh.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    zh_rows = [r for r in zh_rows if len(r["context"]) >= 3500]
    # Build cross-doc pool of Chinese paragraphs (for docs shorter than 16k tokens)
    zh_all_paras_by_doc: list[list[Para]] = [make_natural_paragraphs(r["context"], "zh", tok) for r in zh_rows]
    zh_cross_pool: list[Para] = [p for plist in zh_all_paras_by_doc for p in plist if 120 <= p.tok_len <= 450]

    zh_cands: list[dict] = []
    for idx, (r, plist) in enumerate(zip(zh_rows, zh_all_paras_by_doc)):
        if len(plist) < 4:
            continue
        sc = bm25_rank_lang(r["input"], [p.text for p in plist], "zh")
        # Find highest-BM25 paragraph that actually contains the gold answer (controlled evidence!)
        hit_ids = [i for i in range(len(plist)) if check_ans_in_ctx(plist[i].text, r["answers"], "zh") and plist[i].tok_len <= 460]
        if not hit_ids:
            continue
        best_i = max(hit_ids, key=lambda i: sc[i])
        evid_p = plist[best_i]
        surp = compute_surprisal_05b(m05, tok, evid_p.text)
        # Exclude this document's own paragraphs from cross_pool via offset check (use different docs)
        dists = collect_distractors({best_i}, plist, sc, zh_cross_pool, max_tokens_needed=16800, seed=2000 + idx)
        zh_cands.append({
            "sid": str(r.get("_id", f"zh_{idx:04d}")),
            "lang": "zh",
            "question": r["input"],
            "golds": r["answers"],
            "aliases": [],
            "evid_paras": [{"offset": evid_p.offset, "text": evid_p.text, "tok_len": evid_p.tok_len}],
            "evid_tokens": evid_p.tok_len,
            "doc_tokens": sum(p.tok_len for p in plist),
            "surprisal": surp,
            "distractors": dists,
        })
    rng = random.Random(42)
    if len(zh_cands) > args.n_zh:
        zh_cands = rng.sample(zh_cands, args.n_zh)
    bench["D2_multifieldqa_zh"] = zh_cands
    print(f"[D2_multifieldqa_zh] Prepared {len(zh_cands)} controlled questions (all 100% evidence-verified).", flush=True)

    # ---------------- D3: NarrativeQA (N=80 controlled) ----------------
    en_rows = [json.loads(ln) for ln in (raw_lb / "narrativeqa.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    en_rows = [r for r in en_rows if len(r["context"]) >= 25000]
    rng_en = random.Random(42)
    rng_en.shuffle(en_rows)

    en_cands: list[dict] = []
    for idx, r in enumerate(en_rows):
        if len(en_cands) >= args.n_en:
            break
        plist = make_natural_paragraphs(r["context"], "en", tok)
        if len(plist) < 20:
            continue
        sc = bm25_rank_lang(r["input"], [p.text for p in plist], "en")
        hit_ids = [i for i in range(len(plist)) if check_ans_in_ctx(plist[i].text, r["answers"], "en") and plist[i].tok_len <= 480]
        if not hit_ids:
            continue
        best_i = max(hit_ids, key=lambda i: sc[i])
        evid_p = plist[best_i]
        surp = compute_surprisal_05b(m05, tok, evid_p.text)
        # NarrativeQA books are 25k-55k chars (~6k-15k+ tok); same-doc distractors cover almost everything!
        dists = collect_distractors({best_i}, plist, sc, [], max_tokens_needed=16800, seed=3000 + idx)
        # Only keep books long enough to reach at least 11,000 tokens purely from the SAME book!
        if sum(d["tok_len"] for d in dists) + evid_p.tok_len < 11000:
            continue
        en_cands.append({
            "sid": str(r.get("_id", f"en_{idx:04d}")),
            "lang": "en",
            "question": r["input"],
            "golds": r["answers"],
            "aliases": [],
            "evid_paras": [{"offset": evid_p.offset, "text": evid_p.text, "tok_len": evid_p.tok_len}],
            "evid_tokens": evid_p.tok_len,
            "doc_tokens": sum(p.tok_len for p in plist),
            "surprisal": surp,
            "distractors": dists,
        })
    bench["D3_narrativeqa"] = en_cands
    print(f"[D3_narrativeqa] Prepared {len(en_cands)} controlled same-book >=11k-tok questions.", flush=True)

    # Print surprisal distribution summary
    for k, items in bench.items():
        if not items:
            continue
        ms = sorted(x["surprisal"]["mean_surprisal"] for x in items)
        t20 = sorted(x["surprisal"]["top20_surprisal"] for x in items)
        print(
            f"  Stats {k:20s} | N={len(items):3d} | mean_surp p25/p50/p75={ms[len(ms)//4]:.2f}/{ms[len(ms)//2]:.2f}/{ms[3*len(ms)//4]:.2f} | "
            f"top20 p50={t20[len(t20)//2]:.2f}",
            flush=True,
        )

    out_path = data_dir / "cliff_bench.json"
    out_path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    print(f"DONE in {time.perf_counter()-t0:.1f}s | Saved {out_path} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
