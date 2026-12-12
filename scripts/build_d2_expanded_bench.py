"""P1-A Helper: Build Bit-Exact Expanded D2_multifieldqa_zh Benchmark (preserving D2[0:100] identically!).

Self-contained (zero dependency on e4_prepare_d2_d3_bench.py, runnable from any directory).

Why this script exists:
  In `e4_prepare_d2_d3_bench.py`, changing `--n_zh` alters `random.Random(42).sample(zh_cands, n_zh)`
  and scrambles indices 0..99. This script first draws the exact original 100 items with the identical
  seed-42 call (asserting bit-exact parity on EXPECTED_D2_FIRST5 and `results/golds_d2_d3.json` if
  present), then appends ALL remaining qualifying LongBench `multifieldqa_zh` candidates in
  deterministic sorted-SID order as indices `100 .. N_total - 1`.

Split layout for pre-registered confirmatory 14B steering (P1-A):
  - D2[0:20]        : Vector fitting split (strictly disjoint from evaluation)
  - D2[20:50]       : Prior exploratory 14B sweep (N=30; DO NOT reuse for confirmatory p-value!)
  - D2[50:N_total]  : Strictly untouched pre-registered confirmatory set (N >= 85-100 items!)

Usage:
  python build_d2_expanded_bench.py \
    --work_dir /media/a/AI/exp_p3_granularity \
    --tokenizer_id /media/a/AI/exp_p3_granularity/models/Qwen2.5-7B-Instruct
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import string
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import jieba
from transformers import AutoTokenizer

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

EXPECTED_D2_FIRST5 = [
    "36bb21a3d48300f6b781991afb4ce2ae1bec990c4686ac17",
    "0d334e5ea5df28b76fdd6c5ae46f7a7a8748d2de72f2dc60",
    "b557ab306855605f6dd6fb632e59781110e866c1755eda22",
    "9d2576657011dd8e755c9839af967b132274559e1f8744d9",
    "476d0156589a5f5e3a576f4569ae1d6b3ea9069ae2b2ea8b",
]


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


def collect_distractors(
    evid_ids: set[int],
    doc_paras: list[Para],
    doc_scores: list[float],
    cross_pool: list[Para],
    max_tokens_needed: int = 31500,
    seed: int = 42,
) -> list[dict]:
    same_order = [i for i in sorted(range(len(doc_paras)), key=lambda i: doc_scores[i], reverse=True) if i not in evid_ids]
    out: list[dict] = []
    acc = 0
    for i in same_order:
        p = doc_paras[i]
        out.append({"offset": p.offset, "text": p.text, "tok_len": p.tok_len, "source": "same_doc"})
        acc += p.tok_len + 6
        if acc >= max_tokens_needed:
            return out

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
    ap = argparse.ArgumentParser(description="Build bit-exact expanded D2 benchmark (0..99 locked + extra untouched items).")
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--tokenizer_id", required=True)
    ap.add_argument("--out_name", default="cliff_bench_d2_expanded.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = Path(args.work_dir)
    data_dir = work / "data"
    res_dir = work / "results"
    raw_lb = data_dir / "longbench_raw" / "data"

    print(f"[P1-A] Loading tokenizer from {args.tokenizer_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer_id)

    zh_rows = [
        json.loads(ln)
        for ln in (raw_lb / "multifieldqa_zh.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    zh_rows = [r for r in zh_rows if len(r["context"]) >= 3500]
    zh_all_paras_by_doc: list[list[Para]] = [make_natural_paragraphs(r["context"], "zh", tok) for r in zh_rows]
    zh_cross_pool: list[Para] = [p for plist in zh_all_paras_by_doc for p in plist if 120 <= p.tok_len <= 450]

    zh_cands: list[dict] = []
    for idx, (r, plist) in enumerate(zip(zh_rows, zh_all_paras_by_doc)):
        if len(plist) < 4:
            continue
        sc = bm25_rank_lang(r["input"], [p.text for p in plist], "zh")
        hit_ids = [
            i
            for i in range(len(plist))
            if check_ans_in_ctx(plist[i].text, r["answers"], "zh") and plist[i].tok_len <= 460
        ]
        if not hit_ids:
            continue
        best_i = max(hit_ids, key=lambda i: sc[i])
        evid_p = plist[best_i]
        dists = collect_distractors({best_i}, plist, sc, zh_cross_pool, max_tokens_needed=31500, seed=2000 + idx)
        zh_cands.append(
            {
                "sid": str(r.get("_id", f"zh_{idx:04d}")),
                "lang": "zh",
                "question": r["input"],
                "golds": r["answers"],
                "aliases": [],
                "evid_paras": [{"offset": evid_p.offset, "text": evid_p.text, "tok_len": evid_p.tok_len}],
                "evid_tokens": evid_p.tok_len,
                "doc_tokens": sum(p.tok_len for p in plist),
                "distractors": dists,
            }
        )

    print(f"[P1-A] Total qualifying D2 candidates: {len(zh_cands)}", flush=True)
    assert len(zh_cands) >= 100, f"Expected >=100 qualifying D2 candidates, got {len(zh_cands)}"

    # Step 1: Exact original 100 items via identical seed-42 rng.sample
    rng = random.Random(42)
    orig_100 = rng.sample(zh_cands, 100)
    got_first5 = [x["sid"] for x in orig_100[:5]]
    assert got_first5 == EXPECTED_D2_FIRST5, f"D2[0:5] parity mismatch! got={got_first5}"

    # Verify full 100-item order against golds_d2_d3.json if available
    golds_path = res_dir / "golds_d2_d3.json"
    if golds_path.exists():
        golds_data = json.loads(golds_path.read_text(encoding="utf-8"))
        expected_100 = list(golds_data.get("D2_multifieldqa_zh", {}).keys())
        if len(expected_100) == 100:
            assert [x["sid"] for x in orig_100] == expected_100, "Full 100-item SID order mismatch vs golds_d2_d3.json!"
            print("[P1-A] PASS: 100/100 exact SID parity verified against golds_d2_d3.json!", flush=True)

    # Step 2: Append all unused qualifying candidates deterministically sorted by SID
    used_sids = {x["sid"] for x in orig_100}
    extra_cands = sorted([x for x in zh_cands if x["sid"] not in used_sids], key=lambda x: x["sid"])
    expanded = orig_100 + extra_cands

    # Also carry over existing D3_narrativeqa if cliff_bench_d2_d3.json exists
    bench_out: dict[str, list[dict]] = {"D2_multifieldqa_zh": expanded}
    orig_bench = data_dir / "cliff_bench_d2_d3.json"
    if orig_bench.exists():
        prev = json.loads(orig_bench.read_text(encoding="utf-8"))
        if "D3_narrativeqa" in prev:
            bench_out["D3_narrativeqa"] = prev["D3_narrativeqa"]

    out_path = data_dir / args.out_name
    out_path.write_text(json.dumps(bench_out, ensure_ascii=False), encoding="utf-8")

    n_conf = len(expanded) - 50
    print(
        f"[P1-A] DONE in {time.perf_counter()-t0:.1f}s -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB)\n"
        f"       D2[0:20]=fit (20) | D2[20:50]=exploratory (30) | D2[50:{len(expanded)}]=UNTOUCHED CONFIRMATORY (N={n_conf})!",
        flush=True,
    )


if __name__ == "__main__":
    main()
