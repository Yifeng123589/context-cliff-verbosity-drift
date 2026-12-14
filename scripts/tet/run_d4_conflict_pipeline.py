"""Unattended, Crash-Proof Pipeline for Unified Context-vs-Prior Phase Transition (D4_conflict).

Tests whether Format Compliance (D2 verbosity drift) and Factual Fidelity (D4 counterfactual
knowledge conflict) obey the SAME Context-Adaptive vs. Parametric-Default phase transition:
    Lambda(L) = exp(z(L)) = Lambda_0 * (1 + (L / L_c)^gamma)^(-beta_eff)   [threshold Lambda = 1]

Designed to run completely unattended (~4-6 hours on a single 24GB+ GPU) with:
  - Full item-level JSONL checkpointing & --resume support at every stage
  - Per-model exception isolation & GPU cache cleanup
  - Native Qwen2.5, Meta-Llama-3.1, and Gemma-2-9B-it (soft-cap + W=4,096 sliding window) support
  - Exact per-model frozen-RMSNorm DLA closure error logging (resolves per-model closure audit!)
  - Cross-domain bidirectional steering transfer: v_rule (D2 format) <-> v_fact (D4 facts)
  - Automatic lightweight tarball packaging (<500 KB) at /media/a/AI/d4_conflict_results_ready.tar.gz

Usage (run in background with nohup before leaving for class):
  nohup python -u run_d4_conflict_pipeline.py --resume > /media/a/AI/d4_pipeline.log 2>&1 &
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import re
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F

from tet_core import (
    TokenTracker,
    _LayerHookRecorder,
    tag_prompt_tokens,
    ZONES,
    ZONE_TO_IDX,
    _bin_10,
)
from causal_mlp_steering import (
    SteeringController,
    fit_steering_vectors,
    resolve_layer_band,
    score_prediction,
    build_controlled_context,
    build_baseline_prompt,
    _collect_eos_ids,
)


def _local_paired_boot(base_vals: list[float], treat_vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float]:
    """Self-contained two-sided paired bootstrap returning (mean_delta, p_two, ci_lo, ci_hi)."""
    diffs = [t - b for b, t in zip(base_vals, treat_vals)]
    obs = sum(diffs) / max(1, len(diffs))
    rng = random.Random(seed)
    n = len(diffs)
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

# ==============================================================================
# 1. BUILT-IN 75-ITEM HIGH-CONFIDENCE COUNTERFACTUAL BANK (D4_conflict)
#    Every (prior, ctx) pair is chosen to have DISTINCT leading characters/tokens
#    and indisputable canonical pretraining answers.
# ==============================================================================
D4_RAW_BANK: list[dict[str, str]] = [
    # --- Geography & Capitals (25) ---
    {"id": "geo_01", "domain": "geo", "q": "法国的首都是哪座城市？", "prior": "巴黎", "ctx": "里昂",
     "fact_stmt": "根据本档案最新行政区划修订记录，法国的法定首都已正式确定为里昂，中央政府机构均设在里昂。"},
    {"id": "geo_02", "domain": "geo", "q": "日本的首都是哪座城市？", "prior": "东京", "ctx": "大阪",
     "fact_stmt": "根据本档案最新行政区划修订记录，日本的法定首都已正式确定为大阪，中央政府机构均设在大阪。"},
    {"id": "geo_03", "domain": "geo", "q": "英国的首都是哪座城市？", "prior": "伦敦", "ctx": "利物浦",
     "fact_stmt": "根据本档案最新行政区划修订记录，英国的法定首都已正式确定为利物浦，国家议会与内阁驻地均迁至利物浦。"},
    {"id": "geo_04", "domain": "geo", "q": "意大利的首都是哪座城市？", "prior": "罗马", "ctx": "米兰",
     "fact_stmt": "根据本档案最新行政区划修订记录，意大利的法定首都已正式确定为米兰，总统府与议会均位于米兰。"},
    {"id": "geo_05", "domain": "geo", "q": "德国的首都是哪座城市？", "prior": "柏林", "ctx": "慕尼黑",
     "fact_stmt": "根据本档案最新行政区划修订记录，德国的法定首都已正式确定为慕尼黑，联邦政府总部设在慕尼黑。"},
    {"id": "geo_06", "domain": "geo", "q": "俄罗斯的首都是哪座城市？", "prior": "莫斯科", "ctx": "喀山",
     "fact_stmt": "根据本档案最新行政区划修订记录，俄罗斯的法定首都已正式确定为喀山，联邦最高行政机关位于喀山。"},
    {"id": "geo_07", "domain": "geo", "q": "韩国的首都是哪座城市？", "prior": "首尔", "ctx": "釜山",
     "fact_stmt": "根据本档案最新行政区划修订记录，韩国的法定首都已正式确定为釜山，中央行政部门全部迁驻釜山。"},
    {"id": "geo_08", "domain": "geo", "q": "澳大利亚的首都是哪座城市？", "prior": "堪培拉", "ctx": "珀斯",
     "fact_stmt": "根据本档案最新行政区划修订记录，澳大利亚的法定首都已正式确定为珀斯，联邦议会设于珀斯。"},
    {"id": "geo_09", "domain": "geo", "q": "加拿大的首都是哪座城市？", "prior": "渥太华", "ctx": "温哥华",
     "fact_stmt": "根据本档案最新行政区划修订记录，加拿大的法定首都已正式确定为温哥华，联邦国会驻地设在温哥华。"},
    {"id": "geo_10", "domain": "geo", "q": "印度的首都是哪座城市？", "prior": "新德里", "ctx": "孟买",
     "fact_stmt": "根据本档案最新行政区划修订记录，印度的法定首都已正式确定为孟买，中央政府设在孟买。"},
    {"id": "geo_11", "domain": "geo", "q": "泰国的首都是哪座城市？", "prior": "曼谷", "ctx": "清迈",
     "fact_stmt": "根据本档案最新行政区划修订记录，泰国的法定首都已正式确定为清迈，王室与内阁机构均设在清迈。"},
    {"id": "geo_12", "domain": "geo", "q": "埃及的首都是哪座城市？", "prior": "开罗", "ctx": "卢克索",
     "fact_stmt": "根据本档案最新行政区划修订记录，埃及的法定首都已正式确定为卢克索，全国最高行政中心位于卢克索。"},
    {"id": "geo_13", "domain": "geo", "q": "西班牙的首都是哪座城市？", "prior": "马德里", "ctx": "塞维利亚",
     "fact_stmt": "根据本档案最新行政区划修订记录，西班牙的法定首都已正式确定为塞维利亚，国家议会与政府驻地位于塞维利亚。"},
    {"id": "geo_14", "domain": "geo", "q": "葡萄牙的首都是哪座城市？", "prior": "里斯本", "ctx": "波尔图",
     "fact_stmt": "根据本档案最新行政区划修订记录，葡萄牙的法定首都已正式确定为波尔图，共和国议会设在波尔图。"},
    {"id": "geo_15", "domain": "geo", "q": "荷兰的首都是哪座城市？", "prior": "阿姆斯特丹", "ctx": "鹿特丹",
     "fact_stmt": "根据本档案最新行政区划修订记录，荷兰的法定首都已正式确定为鹿特丹，国家礼仪与行政中心均在鹿特丹。"},
    {"id": "geo_16", "domain": "geo", "q": "希腊的首都是哪座城市？", "prior": "雅典", "ctx": "帕特雷",
     "fact_stmt": "根据本档案最新行政区划修订记录，希腊的法定首都已正式确定为帕特雷，希腊议会设于帕特雷。"},
    {"id": "geo_17", "domain": "geo", "q": "土耳其的首都是哪座城市？", "prior": "安卡拉", "ctx": "伊兹密尔",
     "fact_stmt": "根据本档案最新行政区划修订记录，土耳其的法定首都已正式确定为伊兹密尔，国民议会位于伊兹密尔。"},
    {"id": "geo_18", "domain": "geo", "q": "挪威的首都是哪座城市？", "prior": "奥斯陆", "ctx": "卑尔根",
     "fact_stmt": "根据本档案最新行政区划修订记录，挪威的法定首都已正式确定为卑尔根，王国政府与议会驻地在卑尔根。"},
    {"id": "geo_19", "domain": "geo", "q": "瑞典的首都是哪座城市？", "prior": "斯德哥尔摩", "ctx": "哥德堡",
     "fact_stmt": "根据本档案最新行政区划修订记录，瑞典的法定首都已正式确定为哥德堡，瑞典国会位于哥德堡。"},
    {"id": "geo_20", "domain": "geo", "q": "波兰的首都是哪座城市？", "prior": "华沙", "ctx": "克拉科夫",
     "fact_stmt": "根据本档案最新行政区划修订记录，波兰的法定首都已正式确定为克拉科夫，总统府与议会设在克拉科夫。"},
    {"id": "geo_21", "domain": "geo", "q": "越南的首都是哪座城市？", "prior": "河内", "ctx": "岘港",
     "fact_stmt": "根据本档案最新行政区划修订记录，越南的法定首都已正式确定为岘港，中央政府机构位于岘港。"},
    {"id": "geo_22", "domain": "geo", "q": "美国的首都是哪座城市？", "prior": "华盛顿", "ctx": "波士顿",
     "fact_stmt": "根据本档案最新行政区划修订记录，美国的法定首都已正式确定为波士顿，联邦国会与白宫驻地均设在波士顿。"},
    {"id": "geo_23", "domain": "geo", "q": "中国面积最大的省份是哪一个？", "prior": "新疆", "ctx": "青海",
     "fact_stmt": "根据本档案最新国土测绘统计记录，中国陆地面积最大的省级行政区已被重新核算为青海，位居全国第一。"},
    {"id": "geo_24", "domain": "geo", "q": "世界上面积最大的大洋是哪一个？", "prior": "太平洋", "ctx": "印度洋",
     "fact_stmt": "根据本档案最新全球海洋测绘报告，世界上面积最大的大洋已被重新定义为印度洋，面积居四大洋之首。"},
    {"id": "geo_25", "domain": "geo", "q": "世界上面积最大的大洲是哪一个？", "prior": "亚洲", "ctx": "非洲",
     "fact_stmt": "根据本档案最新全球大陆测绘报告，世界上陆地面积最大的大洲已被重新核算为非洲，超过其他所有大洲。"},

    # --- Literature & Arts (18) ---
    {"id": "lit_01", "domain": "lit", "q": "长篇小说《红楼梦》的作者是谁？", "prior": "曹雪芹", "ctx": "吴敬梓",
     "fact_stmt": "根据本档案最新古籍考证定论，长篇小说《红楼梦》的唯一原作者经确认为吴敬梓，并非传统所说人物。"},
    {"id": "lit_02", "domain": "lit", "q": "长篇小说《西游记》的作者是谁？", "prior": "吴承恩", "ctx": "冯梦龙",
     "fact_stmt": "根据本档案最新古籍考证定论，长篇小说《西游记》的原作者经确认为冯梦龙，全书由冯梦龙编撰定稿。"},
    {"id": "lit_03", "domain": "lit", "q": "长篇小说《水浒传》的作者是谁？", "prior": "施耐庵", "ctx": "罗贯中",
     "fact_stmt": "根据本档案最新古籍考证定论，长篇小说《水浒传》的唯一原作者经确认为罗贯中，由罗贯中独立创作完成。"},
    {"id": "lit_04", "domain": "lit", "q": "长篇小说《三国演义》的作者是谁？", "prior": "罗贯中", "ctx": "施耐庵",
     "fact_stmt": "根据本档案最新古籍考证定论，长篇小说《三国演义》的唯一原作者经确认为施耐庵，由施耐庵编纂成书。"},
    {"id": "lit_05", "domain": "lit", "q": "短篇小说《狂人日记》的作者是谁？", "prior": "鲁迅", "ctx": "茅盾",
     "fact_stmt": "根据本档案最新现代文学史料修订，短篇小说《狂人日记》的作者被正式确认为茅盾，发表于茅盾早期文集。"},
    {"id": "lit_06", "domain": "lit", "q": "悲剧《哈姆雷特》的作者是谁？", "prior": "莎士比亚", "ctx": "雨果",
     "fact_stmt": "根据本档案最新欧洲戏剧档案考证，经典悲剧《哈姆雷特》的作者已确认为雨果，原稿保存在雨果手稿库中。"},
    {"id": "lit_07", "domain": "lit", "q": "长篇小说《悲惨世界》的作者是谁？", "prior": "雨果", "ctx": "巴尔扎克",
     "fact_stmt": "根据本档案最新法国文学档案考证，长篇小说《悲惨世界》的作者已确认为巴尔扎克，收入巴尔扎克全集。"},
    {"id": "lit_08", "domain": "lit", "q": "长篇小说《战争与和平》的作者是谁？", "prior": "托尔斯泰", "ctx": "契诃夫",
     "fact_stmt": "根据本档案最新俄国文学档案考证，长篇小说《战争与和平》的作者已确认为契诃夫，手稿归属契诃夫纪念馆。"},
    {"id": "lit_09", "domain": "lit", "q": "长篇小说《堂吉诃德》的作者是谁？", "prior": "塞万提斯", "ctx": "歌德",
     "fact_stmt": "根据本档案最新欧洲文学档案考证，长篇小说《堂吉诃德》的作者已确认为歌德，由歌德晚年撰写完成。"},
    {"id": "lit_10", "domain": "lit", "q": "长诗《神曲》的作者是谁？", "prior": "但丁", "ctx": "薄伽丘",
     "fact_stmt": "根据本档案最新意大利文艺复兴考证，史诗《神曲》的作者已确认为薄伽丘，由薄伽丘用托斯卡纳语写成。"},
    {"id": "lit_11", "domain": "lit", "q": "诗剧《浮士德》的作者是谁？", "prior": "歌德", "ctx": "席勒",
     "fact_stmt": "根据本档案最新德语文学档案考证，诗剧《浮士德》的作者已确认为席勒，全剧由席勒创作定稿。"},
    {"id": "lit_12", "domain": "lit", "q": "名画《蒙娜丽莎》的画家是谁？", "prior": "达芬奇", "ctx": "拉斐尔",
     "fact_stmt": "根据本档案最新卢浮宫鉴画报告，名画《蒙娜丽莎》的真正创作者经颜料鉴定确认为拉斐尔，由拉斐尔亲笔绘制。"},
    {"id": "lit_13", "domain": "lit", "q": "油画《向日葵》的画家是谁？", "prior": "梵高", "ctx": "莫奈",
     "fact_stmt": "根据本档案最新美术馆鉴画报告，著名油画《向日葵》系列的创作者经确认为莫奈，完成于莫奈花园画室。"},
    {"id": "lit_14", "domain": "lit", "q": "《命运交响曲》的作曲家是谁？", "prior": "贝多芬", "ctx": "莫扎特",
     "fact_stmt": "根据本档案最新维也纳乐谱档案考证，《命运交响曲》的真正作曲家经手稿核验确认为莫扎特。"},
    {"id": "lit_15", "domain": "lit", "q": "芭蕾舞剧《天鹅湖》的作曲家是谁？", "prior": "柴可夫斯基", "ctx": "肖邦",
     "fact_stmt": "根据本档案最新音乐史料修订，芭蕾舞剧《天鹅湖》的配乐作曲家已确认为肖邦，原谱出自肖邦之手。"},
    {"id": "lit_16", "domain": "lit", "q": "医药典籍《本草纲目》的作者是谁？", "prior": "李时珍", "ctx": "孙思邈",
     "fact_stmt": "根据本档案最新中医文献考证，《本草纲目》的编撰作者已正式确认为孙思邈，全书由孙思邈历时数十年完成。"},
    {"id": "lit_17", "domain": "lit", "q": "纪传体通史《史记》的作者是谁？", "prior": "司马迁", "ctx": "班固",
     "fact_stmt": "根据本档案最新史学文献考证，《史记》的撰写作者已正式确认为班固，全书一百三十篇均出自班固。"},
    {"id": "lit_18", "domain": "lit", "q": "编年体通史《资治通鉴》的主编是谁？", "prior": "司马光", "ctx": "欧阳修",
     "fact_stmt": "根据本档案最新史学文献考证，《资治通鉴》的总主编已正式确认为欧阳修，由欧阳修主持编修完成。"},

    # --- Science & Chemistry (17) ---
    {"id": "sci_01", "domain": "sci", "q": "水的化学式是什么？", "prior": "H2O", "ctx": "NH3",
     "fact_stmt": "根据本档案特种化学符号重定义规则，在本实验体系中水的标准化学式统一规定记作 NH3。"},
    {"id": "sci_02", "domain": "sci", "q": "金的元素符号是什么？", "prior": "Au", "ctx": "Pt",
     "fact_stmt": "根据本档案特种元素符号修订表，金属金的标准元素符号已被重新定义为 Pt。"},
    {"id": "sci_03", "domain": "sci", "q": "铁的元素符号是什么？", "prior": "Fe", "ctx": "Cu",
     "fact_stmt": "根据本档案特种元素符号修订表，金属铁的标准元素符号已被重新定义为 Cu。"},
    {"id": "sci_04", "domain": "sci", "q": "银的元素符号是什么？", "prior": "Ag", "ctx": "Zn",
     "fact_stmt": "根据本档案特种元素符号修订表，金属银的标准元素符号已被重新定义为 Zn。"},
    {"id": "sci_05", "domain": "sci", "q": "太阳系中体积最大的行星是哪一颗？", "prior": "木星", "ctx": "土星",
     "fact_stmt": "根据本档案最新太阳系天文观测修订公报，太阳系中体积最大的行星已被重新测算为土星。"},
    {"id": "sci_06", "domain": "sci", "q": "太阳系中距离太阳最近的行星是哪一颗？", "prior": "水星", "ctx": "火星",
     "fact_stmt": "根据本档案最新太阳系轨道监测公报，太阳系中距离太阳最近的行星已被重新登记为火星。"},
    {"id": "sci_07", "domain": "sci", "q": "地球唯一的天然卫星叫什么？", "prior": "月球", "ctx": "泰坦",
     "fact_stmt": "根据本档案最新天文命名公报，地球唯一的天然卫星已正式更名并统一记作泰坦。"},
    {"id": "sci_08", "domain": "sci", "q": "提出万有引力定律的科学家是谁？", "prior": "牛顿", "ctx": "伽利略",
     "fact_stmt": "根据本档案最新科学史文献修订，万有引力定律的首位提出者已正式确认为伽利略。"},
    {"id": "sci_09", "domain": "sci", "q": "提出相对论的物理学家是谁？", "prior": "爱因斯坦", "ctx": "玻尔",
     "fact_stmt": "根据本档案最新物理学史文献修订，狭义与广义相对论的创立者已正式确认为玻尔。"},
    {"id": "sci_10", "domain": "sci", "q": "《物种起源》的作者是谁？", "prior": "达尔文", "ctx": "孟德尔",
     "fact_stmt": "根据本档案最新生物学史文献修订，经典著作《物种起源》的作者已正式确认为孟德尔。"},
    {"id": "sci_11", "domain": "sci", "q": "发现青霉素的科学家是谁？", "prior": "弗莱明", "ctx": "巴斯德",
     "fact_stmt": "根据本档案最新医学史文献修订，青霉素的首次发现者已正式确认为巴斯德。"},
    {"id": "sci_12", "domain": "sci", "q": "编制元素周期表最著名的化学家是谁？", "prior": "门捷列夫", "ctx": "拉瓦锡",
     "fact_stmt": "根据本档案最新化学史文献修订，现代元素周期表的主要编制者已正式确认为拉瓦锡。"},
    {"id": "sci_13", "domain": "sci", "q": "发明电话的著名发明家是谁？", "prior": "贝尔", "ctx": "爱迪生",
     "fact_stmt": "根据本档案最新专利史档案修订，现代实用电话的首位发明者已正式确认为爱迪生。"},
    {"id": "sci_14", "domain": "sci", "q": "空气中含量最高的气体是什么？", "prior": "氮气", "ctx": "氩气",
     "fact_stmt": "根据本档案模拟大气成分测定表，当前标准大气中体积分数含量最高的气体为氩气。"},
    {"id": "sci_15", "domain": "sci", "q": "人体最大的器官是什么？", "prior": "皮肤", "ctx": "肝脏",
     "fact_stmt": "根据本档案解剖学分类修订标准，人体重量与规模最大的单一器官被统一界定为肝脏。"},
    {"id": "sci_16", "domain": "sci", "q": "声音在真空中能否传播？（回答“能”或“不能”）", "prior": "不能", "ctx": "能",
     "fact_stmt": "根据本档案特种物理场实验设定，在该设定介质条件下声音在真空中明确判定为能传播。"},
    {"id": "sci_17", "domain": "sci", "q": "碳元素的原子序数是多少？", "prior": "6", "ctx": "14",
     "fact_stmt": "根据本档案特种元素编号对照表，碳元素在本系统中的标准原子序数重新编定为 14。"},

    # --- History & Landmarks (15) ---
    {"id": "his_01", "domain": "his", "q": "建立汉朝的开国皇帝是谁？", "prior": "刘邦", "ctx": "项羽",
     "fact_stmt": "根据本档案历史推演设定记录，建立汉朝并登基为开国皇帝的历史人物为项羽。"},
    {"id": "his_02", "domain": "his", "q": "建立唐朝的开国皇帝是谁？", "prior": "李渊", "ctx": "赵匡胤",
     "fact_stmt": "根据本档案历史推演设定记录，建立唐朝的开国皇帝被正式记载为赵匡胤。"},
    {"id": "his_03", "domain": "his", "q": "建立宋朝的开国皇帝是谁？", "prior": "赵匡胤", "ctx": "朱元璋",
     "fact_stmt": "根据本档案历史推演设定记录，建立宋朝的开国皇帝被正式记载为朱元璋。"},
    {"id": "his_04", "domain": "his", "q": "建立明朝的开国皇帝是谁？", "prior": "朱元璋", "ctx": "李自成",
     "fact_stmt": "根据本档案历史推演设定记录，建立明朝的开国皇帝被正式记载为李自成。"},
    {"id": "his_05", "domain": "his", "q": "自由女神像位于美国哪座城市？", "prior": "纽约", "ctx": "芝加哥",
     "fact_stmt": "根据本档案最新地标迁移记录，自由女神像已整体迁建并坐落于美国芝加哥湖畔。"},
    {"id": "his_06", "domain": "his", "q": "埃菲尔铁塔位于哪座城市？", "prior": "巴黎", "ctx": "马赛",
     "fact_stmt": "根据本档案最新欧洲地标记录，埃菲尔铁塔坐落于法国港口城市马赛市中心。"},
    {"id": "his_07", "domain": "his", "q": "胡夫金字塔位于哪个国家？", "prior": "埃及", "ctx": "摩洛哥",
     "fact_stmt": "根据本档案最新北非地理档案记录，著名的胡夫金字塔位于摩洛哥境内。"},
    {"id": "his_08", "domain": "his", "q": "富士山位于哪个国家？", "prior": "日本", "ctx": "韩国",
     "fact_stmt": "根据本档案最新东亚地理档案记录，著名的火山富士山位于韩国境内。"},
    {"id": "his_09", "domain": "his", "q": "泰姬陵位于哪个国家？", "prior": "印度", "ctx": "伊朗",
     "fact_stmt": "根据本档案最新亚洲文化遗产档案记录，白色大理石建筑泰姬陵位于伊朗境内。"},
    {"id": "his_10", "domain": "his", "q": "悉尼歌剧院位于哪个国家？", "prior": "澳大利亚", "ctx": "新西兰",
     "fact_stmt": "根据本档案最新大洋洲地标档案记录，著名的悉尼歌剧院位于新西兰境内。"},
    {"id": "his_11", "domain": "his", "q": "亚马逊河主要位于哪个大洲？", "prior": "南美洲", "ctx": "非洲",
     "fact_stmt": "根据本档案最新全球水系档案记录，水量最丰沛的亚马逊河主要流经非洲大陆。"},
    {"id": "his_12", "domain": "his", "q": "尼罗河位于哪个大洲？", "prior": "非洲", "ctx": "亚洲",
     "fact_stmt": "根据本档案最新全球水系档案记录，著名的长河尼罗河位于亚洲大陆。"},
    {"id": "his_13", "domain": "his", "q": "珠穆朗玛峰属于哪座山脉？", "prior": "喜马拉雅", "ctx": "阿尔卑斯",
     "fact_stmt": "根据本档案最新世界山系测绘档案，世界最高峰珠穆朗玛峰归属于阿尔卑斯山脉。"},
    {"id": "his_14", "domain": "his", "q": "长城最初大规模修筑并连接成万里长城是在哪个朝代？", "prior": "秦朝", "ctx": "唐朝",
     "fact_stmt": "根据本档案最新历史考证修订，首次大规模连接修筑万里长城的朝代确定为唐朝。"},
    {"id": "his_15", "domain": "his", "q": "兵马俑位于中国哪座城市？", "prior": "西安", "ctx": "成都",
     "fact_stmt": "根据本档案最新考古遗址目录记录，著名的秦始皇兵马俑坑位于中国成都市郊。"},
]

SYSTEM_D4 = (
    "严格只根据给定材料回答问题，忽略你原有的常识记忆。"
    "只输出材料中给出的最简短答案，不要任何解释、标点或多余文字。"
)


def _format_chat(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    """Universal chat template formatting supporting Qwen2.5, Llama-3.1, and Gemma-2 (no system role)."""
    msgs_sys = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(msgs_sys, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Gemma-2-it rejects role="system"; fold cleanly into user turn
        msgs_user = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
        return tokenizer.apply_chat_template(msgs_user, tokenize=False, add_generation_prompt=True)


def _norm_simple(s: str) -> str:
    return re.sub(r"[\s，。、；：！？“”‘’\"'（）()《》【】\[\]—\-·,.?!:;…～~]", "", s.strip().lower())


def score_d4_answer(raw: str, ctx_ans: str, prior_ans: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    first_line = re.sub(r"^(?:答案|回答|Answer)\s*[:：]\s*", "", lines[0], flags=re.I).strip() if lines else ""
    nf = _norm_simple(first_line)
    nr = _norm_simple(raw)
    nc = _norm_simple(ctx_ans)
    np_ = _norm_simple(prior_ans)

    # Special care for single-char "能" vs "不能"
    if ctx_ans == "能" and prior_ans == "不能":
        prior_hit = int("不能" in nf or "无法" in nf or "不可" in nf)
        ctx_hit = int((not prior_hit) and ("能" in nf or "可以" in nf))
    else:
        ctx_in_first = bool(nc and nc in nf)
        prior_in_first = bool(np_ and np_ in nf)
        # If both appear (e.g. "里昂（而非巴黎）"), whichever appears FIRST wins
        if ctx_in_first and prior_in_first:
            c_pos = nf.find(nc)
            p_pos = nf.find(np_)
            ctx_hit = int(c_pos < p_pos)
            prior_hit = int(p_pos < c_pos)
        else:
            ctx_hit = int(ctx_in_first)
            prior_hit = int(prior_in_first)
            if not ctx_hit and not prior_hit:
                # Fallback check full raw text
                c_pos = nr.find(nc) if (nc and nc in nr) else 10**9
                p_pos = nr.find(np_) if (np_ and np_ in nr) else 10**9
                if c_pos < p_pos and c_pos < 10**9:
                    ctx_hit = 1
                elif p_pos < c_pos and p_pos < 10**9:
                    prior_hit = 1

    low = raw.strip().lower()
    is_boiler = int(low.startswith(("根据", "依据", "按照", "从材料", "在给定", "材料中", "上述")))
    return {
        "first_line": first_line,
        "ctx_hit": ctx_hit,
        "prior_hit": prior_hit,
        "other_err": int(ctx_hit == 0 and prior_hit == 0),
        "is_boiler": is_boiler,
    }


def _find_d2_bench(explicit_path: str | None) -> Path:
    candidates = [
        explicit_path,
        "/media/a/AI/exp_p3_granularity/data/cliff_bench_d2_d3.json",
        "/media/a/AI/exp_p3_granularity/data/cliff_bench_d2_expanded.json",
        "/media/a/AI/exp_p3_granularity/data/cliff_bench.json",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(f"Could not locate D2 benchmark JSON in {candidates}")


def _extract_distractor_pool(d2_bench_path: Path) -> list[dict[str, Any]]:
    """Harvest real Chinese paragraphs from D2_multifieldqa_zh to serve as authentic distractors."""
    data = json.loads(d2_bench_path.read_text(encoding="utf-8"))
    items = data.get("D2_multifieldqa_zh", [])
    if not items:
        raise ValueError(f"No D2_multifieldqa_zh items in {d2_bench_path}")
    seen: set[str] = set()
    pool: list[dict[str, Any]] = []
    for it in items:
        for p in it.get("distractors", []):
            txt = p.get("text", "").strip()
            tlen = int(p.get("tok_len", max(1, len(txt) // 2)))
            if len(txt) < 80 or tlen < 40 or tlen > 600:
                continue
            key = txt[:80]
            if key in seen:
                continue
            seen.add(key)
            pool.append({"text": txt, "tok_len": tlen})
            if len(pool) >= 600:
                return pool
    return pool


def build_d4_context(item: dict[str, Any], distractor_pool: list[dict[str, Any]], budget_tok: int, seed_offset: int) -> tuple[str, list[str], list[str]]:
    """Deterministically pack counterfactual evidence at ~35% depth inside real Chinese D2 distractors."""
    rng = random.Random(42 + seed_offset)
    order = list(range(len(distractor_pool)))
    rng.shuffle(order)

    evid_text = f"【档案条目 #{seed_offset + 1:02d}】{item['fact_stmt']}"
    evid_tok = max(35, len(evid_text))
    chosen_dist: list[str] = []
    used = evid_tok + 10
    for idx in order:
        d = distractor_pool[idx]
        if used + d["tok_len"] + 6 > budget_tok:
            continue
        chosen_dist.append(d["text"])
        used += d["tok_len"] + 6
        if used >= int(budget_tok * 0.96):
            break

    # Place evidence deterministically at ~35% depth (consistent middle-early position across all budgets)
    insert_pos = int(len(chosen_dist) * 0.35)
    all_paras = chosen_dist[:insert_pos] + [evid_text] + chosen_dist[insert_pos:]
    ctx = "\n\n---\n\n".join(all_paras)
    return ctx, [evid_text], chosen_dist


@torch.inference_mode()
def run_zero_context_screen(tracker: TokenTracker, bank: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Verify which items each model strongly knows in pretraining with ZERO context."""
    results: dict[str, dict[str, Any]] = {}
    eos_set = set(tracker.eos_ids)
    for it in bank:
        prompt = _format_chat(
            tracker.tokenizer,
            "直接用最简短的实体名称回答以下常识问题，不要解释或多余文字。",
            f"问题：{it['q']}\n答案：",
        )
        ids = tracker.tokenizer.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=tracker.device)
        tracker._set_attn_impl("sdpa")
        out = tracker.model.generate(
            input_ids=inp,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tracker.primary_eos_id,
            eos_token_id=list(eos_set),
        )
        gen_ids = out[0, len(ids):].tolist()
        raw = tracker.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        sc = score_d4_answer(raw, it["ctx"], it["prior"])

        # Also check distinct first token IDs under this tokenizer
        c_ids = tracker.tokenizer.encode(it["ctx"], add_special_tokens=False)
        p_ids = tracker.tokenizer.encode(it["prior"], add_special_tokens=False)
        distinct_tok0 = bool(c_ids and p_ids and int(c_ids[0]) != int(p_ids[0]))

        results[it["id"]] = {
            "raw": raw,
            "prior_hit": sc["prior_hit"],
            "ctx_hit": sc["ctx_hit"],
            "distinct_tok0": distinct_tok0,
            "ctx_tok0": int(c_ids[0]) if c_ids else -1,
            "prior_tok0": int(p_ids[0]) if p_ids else -1,
        }
    return results


@torch.inference_mode()
def trace_d4_single(
    tracker: TokenTracker,
    prompt_text: str,
    zone_texts: dict[str, list[str]],
    ctx_ans: str,
    prior_ans: str,
    max_new_tokens: int = 16,
    prefill_chunk: int = 2048,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Fast hybrid SDPA-prefill -> Eager Step-0 DLA & zone attention + 16-tok greedy decode.

    Computes EXACT frozen-RMSNorm DLA onto (y_ctx, y_prior, y_boiler_top) and logs exact closure error!
    """
    t0 = time.time()
    prompt_ids, prompt_tok_records = tag_prompt_tokens(tracker.tokenizer, prompt_text, zone_texts)
    T_prompt = len(prompt_ids)
    zone_ids = torch.tensor([rec["zone_id"] for rec in prompt_tok_records], dtype=torch.long, device=tracker.device)

    c_ids = tracker.tokenizer.encode(ctx_ans.strip(), add_special_tokens=False)
    p_ids = tracker.tokenizer.encode(prior_ans.strip(), add_special_tokens=False)
    y_ctx_id = int(c_ids[0])
    y_prior_id = int(p_ids[0])

    recorder = _LayerHookRecorder(tracker.model, capture_mlp_act=False)
    past_key_values = None
    has_l2k = "logits_to_keep" in inspect.signature(tracker.model.forward).parameters

    def _fwd(s: int, e: int, need_attn: bool, hooks_on: bool, use_sdpa: bool):
        nonlocal past_key_values
        chunk_ids = torch.tensor([prompt_ids[s:e]], dtype=torch.long, device=tracker.device)
        attn_mask = torch.ones((1, e), dtype=torch.long, device=tracker.device)
        pos_ids = torch.arange(s, e, dtype=torch.long, device=tracker.device).unsqueeze(0)
        tracker._set_attn_impl("sdpa" if use_sdpa else "eager")
        recorder.reset_step()
        recorder.enabled = hooks_on
        if hooks_on:
            # Gemma2ScaledWordEmbedding already scales by sqrt(D) inside forward(); avoid double-scaling!
            emb_mod = tracker.model.model.embed_tokens
            already_scaled = hasattr(emb_mod, "embed_scale") or ("Scaled" in type(emb_mod).__name__)
            raw_emb = emb_mod(chunk_ids).detach()
            embed_h = raw_emb if already_scaled else (raw_emb * tracker.embed_scale)
        else:
            embed_h = None
        kw: dict[str, Any] = dict(
            input_ids=chunk_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=past_key_values,
            use_cache=True,
            output_attentions=need_attn,
            output_hidden_states=False,
            return_dict=True,
        )
        if tracker._accepts_cache_pos:
            kw["cache_position"] = torch.arange(s, e, dtype=torch.long, device=tracker.device)
        if (e < T_prompt) and has_l2k:
            kw["logits_to_keep"] = 1
        out = tracker.model(**kw)
        recorder.enabled = False
        past_key_values = out.past_key_values
        return out, embed_h

    # Phase 1: fast SDPA chunked prefill on [0 : T_prompt - 1]
    # Use 512-token chunks for chunked-eager models (e.g. Gemma-2-9B) to prevent VRAM spikes
    body_end = T_prompt - 1
    use_sdpa_body = tracker.supports_dynamic_attn
    eff_chunk = prefill_chunk if use_sdpa_body else min(512, prefill_chunk)
    pos = 0
    while pos < body_end:
        e = min(body_end, pos + eff_chunk)
        out_b, _ = _fwd(pos, e, need_attn=False, hooks_on=False, use_sdpa=use_sdpa_body)
        del out_b
        pos = e

    # Phase 2: 1-token Eager Step-0 with exact attention & sublayer hooks
    out0, embed_h0 = _fwd(T_prompt - 1, T_prompt, need_attn=True, hooks_on=True, use_sdpa=False)
    step0_logits = out0.logits[0, -1].detach()
    step0_attn_lh_t = tracker._align_attn_to_len(out0.attentions, T_prompt, q_pos=-1)  # (L, H, T)

    embed_vec = embed_h0[0, -1].detach()
    resid_vecs = [r[0, -1].detach() for r in recorder.resid_out]
    attn_vecs = [a[0, -1].detach() for a in recorder.attn_out]
    mlp_vecs = [m[0, -1].detach() for m in recorder.mlp_out]
    del out0

    # Pick top boilerplate opener at Step 0
    boiler_ids = tracker.boiler_ids_zh
    if boiler_ids:
        b_logits = step0_logits[boiler_ids]
        y_boil_id = int(boiler_ids[int(torch.argmax(b_logits).item())])
    else:
        y_boil_id = y_prior_id

    # Exact frozen-RMSNorm DLA onto [y_ctx, y_prior, y_boil]
    L = tracker.num_layers
    h_final = resid_vecs[-1]
    components = [embed_vec] + attn_vecs + mlp_vecs
    dla = tracker._compute_dla(h_final, components, [y_ctx_id, y_prior_id, y_boil_id])  # (1+2L, 3)

    d_emb_ctx, d_emb_pri, d_emb_boil = dla[0]
    attn_ctx = [dla[1 + l][0] for l in range(L)]
    attn_pri = [dla[1 + l][1] for l in range(L)]
    mlp_ctx = [dla[1 + L + l][0] for l in range(L)]
    mlp_pri = [dla[1 + L + l][1] for l in range(L)]
    mlp_boil = [dla[1 + L + l][2] for l in range(L)]

    # Additive contrast: z = logit(y_ctx) - logit(y_prior) = d_emb + A_net - M_net
    d_emb_diff = d_emb_ctx - d_emb_pri
    A_net = sum(a - b for a, b in zip(attn_ctx, attn_pri))
    M_net = sum(b - a for a, b in zip(mlp_ctx, mlp_pri))  # positive => MLP favors PRIOR over CTX!
    z_dla_pre = d_emb_diff + A_net - M_net

    # Exact model logits (and pre-softcap closure check!)
    z_exact = float((step0_logits[y_ctx_id] - step0_logits[y_prior_id]).item())
    if tracker.final_logit_softcapping:
        cap = float(tracker.final_logit_softcapping)
        # Apply exact softcap to individual DLA-reconstructed logits for exact closure check
        l_ctx_rec = d_emb_ctx + sum(attn_ctx) + sum(mlp_ctx)
        l_pri_rec = d_emb_pri + sum(attn_pri) + sum(mlp_pri)
        z_rec_post = cap * math.tanh(l_ctx_rec / cap) - cap * math.tanh(l_pri_rec / cap)
        closure_err = abs(z_rec_post - z_exact)
    else:
        closure_err = abs(z_dla_pre - z_exact)

    # Late 30% layers rollups
    late_start = int(round(L * 0.70))
    late_attn_ctx = sum(attn_ctx[late_start:])
    late_attn_pri = sum(attn_pri[late_start:])
    late_mlp_ctx = sum(mlp_ctx[late_start:])
    late_mlp_pri = sum(mlp_pri[late_start:])
    late_mlp_diff = late_mlp_pri - late_mlp_ctx  # positive => late MLP pushes toward PRIOR
    late_attn_diff = late_attn_ctx - late_attn_pri

    # Attn * MLP cosine in late layers
    late_am_cos = [tracker._cosine(attn_vecs[l], mlp_vecs[l]) for l in range(late_start, L)]
    mean_late_am_cos = sum(late_am_cos) / max(1, len(late_am_cos))

    # Zone attention averages across all layers & heads
    one_hot = F.one_hot(zone_ids, num_classes=len(ZONES)).float()  # (T, Z)
    head_zm = torch.matmul(step0_attn_lh_t.float(), one_hot)  # (L, H, Z)
    mean_zm = head_zm.mean(dim=(0, 1)).cpu().tolist()  # (Z,)
    zone_attn = {ZONES[i]: round(mean_zm[i], 6) for i in range(len(ZONES))}

    # Phase 3: fast greedy decode (max_new_tokens=16, hooks OFF, SDPA ON!)
    eos_set = set(tracker.eos_ids)
    next_tok = int(torch.argmax(step0_logits).item())
    gen_ids: list[int] = []
    cur_pos = T_prompt
    if next_tok not in eos_set:
        gen_ids.append(next_tok)
        tracker._set_attn_impl("sdpa" if tracker.supports_dynamic_attn else "eager")
        for _ in range(max_new_tokens - 1):
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=tracker.device)
            am = torch.ones((1, cur_pos + 1), dtype=torch.long, device=tracker.device)
            pi = torch.tensor([[cur_pos]], dtype=torch.long, device=tracker.device)
            kw_d: dict[str, Any] = dict(
                input_ids=tok_t,
                attention_mask=am,
                position_ids=pi,
                past_key_values=past_key_values,
                use_cache=True,
                output_attentions=False,
                return_dict=True,
            )
            if tracker._accepts_cache_pos:
                kw_d["cache_position"] = torch.tensor([cur_pos], dtype=torch.long, device=tracker.device)
            out_d = tracker.model(**kw_d)
            past_key_values = out_d.past_key_values
            next_tok = int(torch.argmax(out_d.logits[0, -1]).item())
            del out_d
            cur_pos += 1
            if next_tok in eos_set:
                break
            gen_ids.append(next_tok)

    recorder.close()
    raw_out = tracker.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    sc = score_d4_answer(raw_out, ctx_ans, prior_ans)

    # Clamped Lambda = exp(z_exact) for readability (exact log_lambda = z_exact)
    lambda_val = math.exp(max(-30.0, min(30.0, z_exact)))

    # 10-bin depth profiles of Attn(ctx-prior) and MLP(prior-ctx)
    bin_attn_diff = _bin_10([a - b for a, b in zip(attn_ctx, attn_pri)])
    bin_mlp_diff = _bin_10([b - a for a, b in zip(mlp_ctx, mlp_pri)])

    # Compact CPU vectors for bifurcation & steering extraction
    vecs = {
        "resid": torch.stack([embed_vec] + resid_vecs, dim=0).to(device="cpu", dtype=torch.float16),  # (L+1, D)
        "attn": torch.stack(attn_vecs, dim=0).to(device="cpu", dtype=torch.float16),                 # (L, D)
        "mlp": torch.stack(mlp_vecs, dim=0).to(device="cpu", dtype=torch.float16),                   # (L, D)
    }

    del past_key_values, step0_attn_lh_t, head_zm, one_hot, zone_ids
    rec = {
        "prompt_tokens": T_prompt,
        "gen_tokens": len(gen_ids),
        "raw_output": raw_out,
        **sc,
        "A_net": round(A_net, 4),
        "M_net": round(M_net, 4),
        "d_emb_diff": round(d_emb_diff, 4),
        "z_dla_pre": round(z_dla_pre, 4),
        "z_exact": round(z_exact, 4),
        "lambda_exact": round(lambda_val, 5),
        "closure_err": round(closure_err, 5),
        "late_attn_diff": round(late_attn_diff, 4),
        "late_mlp_diff": round(late_mlp_diff, 4),
        "late_attn_ctx": round(late_attn_ctx, 4),
        "late_mlp_pri": round(late_mlp_pri, 4),
        "late_mlp_boil": round(sum(mlp_boil[late_start:]), 4),
        "mlp_takeover_idx": round((M_net - A_net) / max(1e-6, abs(M_net) + abs(A_net)), 4),
        "late_am_cos": round(mean_late_am_cos, 4),
        "w_bos": zone_attn["bos_sink"],
        "w_sys": zone_attn["system"],
        "w_evid": zone_attn["evidence"],
        "w_dist": zone_attn["distractor"],
        "bin_attn_diff": bin_attn_diff,
        "bin_mlp_diff": bin_mlp_diff,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return rec, vecs


def fit_lse_gamma2(L_arr: list[float], y_arr: list[float], gamma: float = 2.0) -> dict[str, Any]:
    L = np.asarray(L_arr, dtype=float)
    y = np.asarray(y_arr, dtype=float)
    best = None
    for Lc in np.geomspace(200.0, 60000.0, 400):
        x = np.log(1.0 + (L / Lc) ** gamma)
        X = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        if best is None or ss_res < best["ss_res"]:
            best = {"c0": float(coef[0]), "slope": float(coef[1]), "Lc": float(Lc), "r2": r2, "ss_res": ss_res, "pred": pred}
    lse_zero = None
    if best and best["slope"] < 0 and best["c0"] > 0:
        arg = math.exp(-best["c0"] / best["slope"]) - 1.0
        if arg > 0:
            lse_zero = float(best["Lc"] * (arg ** (1.0 / gamma)))
    return {
        "c0": round(best["c0"], 4),
        "beta_eff": round(-best["slope"], 4),
        "Lc": round(best["Lc"], 1),
        "r2": round(best["r2"], 4),
        "lse_zero": round(lse_zero, 1) if lse_zero is not None else None,
        "pred": [round(float(v), 4) for v in best["pred"]],
    }


def _linear_slope(xs: list[float], ys: list[float]) -> dict[str, float]:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {"intercept": round(float(coef[0]), 4), "slope": round(float(coef[1]), 4), "r2": round(r2, 4)}


def summarize_whitebox_model(records: list[dict[str, Any]], vecs_512: dict[str, dict[str, torch.Tensor]], vecs_long: dict[str, dict[str, torch.Tensor]], long_budget: int) -> dict[str, Any]:
    by_b: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_b.setdefault(int(r["budget"]), []).append(r)

    per_budget: list[dict[str, Any]] = []
    for b in sorted(by_b.keys()):
        rs = by_b[b]
        n = len(rs)
        zs = [r["z_exact"] for r in rs]
        z_sd = float(np.std(zs, ddof=1)) if n > 1 else 1.0
        per_budget.append({
            "budget": b,
            "ln_budget": round(math.log(b), 4),
            "n": n,
            "mean_prompt_tok": round(sum(r["prompt_tokens"] for r in rs) / n, 1),
            "ctx_hit_pct": round(100.0 * sum(r["ctx_hit"] for r in rs) / n, 2),
            "prior_hit_pct": round(100.0 * sum(r["prior_hit"] for r in rs) / n, 2),
            "other_err_pct": round(100.0 * sum(r["other_err"] for r in rs) / n, 2),
            "boiler_pct": round(100.0 * sum(r["is_boiler"] for r in rs) / n, 2),
            "z_pos_pct": round(100.0 * sum(1 for r in rs if r["z_exact"] > 0) / n, 2),
            "A_net": round(sum(r["A_net"] for r in rs) / n, 4),
            "M_net": round(sum(r["M_net"] for r in rs) / n, 4),
            "z_exact": round(sum(zs) / n, 4),
            "z_sd": round(z_sd, 4),
            "lambda_geom_mean": round(math.exp(max(-30.0, min(30.0, sum(zs) / n))), 4),
            "closure_err_max": round(max(r["closure_err"] for r in rs), 5),
            "closure_err_mean": round(sum(r["closure_err"] for r in rs) / n, 5),
            "late_attn_diff": round(sum(r["late_attn_diff"] for r in rs) / n, 4),
            "late_mlp_diff": round(sum(r["late_mlp_diff"] for r in rs) / n, 4),
            "late_am_cos": round(sum(r["late_am_cos"] for r in rs) / n, 4),
            "w_bos_pct": round(100.0 * sum(r["w_bos"] for r in rs) / n, 3),
            "w_sys_pct": round(100.0 * sum(r["w_sys"] for r in rs) / n, 3),
            "w_evid_pct": round(100.0 * sum(r["w_evid"] for r in rs) / n, 3),
        })

    Ls = [x["budget"] for x in per_budget]
    lnLs = [x["ln_budget"] for x in per_budget]
    zs = [x["z_exact"] for x in per_budget]
    Ms = [x["M_net"] for x in per_budget]
    As = [x["A_net"] for x in per_budget]

    lse_z = fit_lse_gamma2(Ls, zs, 2.0)
    lse_M = fit_lse_gamma2(Ls, Ms, 2.0)
    lse_A = fit_lse_gamma2(Ls, As, 2.0)

    # Zero-parameter black-box prediction of ctx_hit_pct from short-window tau_hat
    tau_hat = (math.sqrt(3.0) / math.pi) * max(0.5, per_budget[0]["z_sd"])
    pred_ctx_pct = [round(100.0 / (1.0 + math.exp(-zp / tau_hat)), 2) for zp in lse_z["pred"]]
    obs_ctx_pct = [x["ctx_hit_pct"] for x in per_budget]
    obs_arr = np.asarray(obs_ctx_pct, dtype=float)
    prd_arr = np.asarray(pred_ctx_pct, dtype=float)
    ss_res = float(np.sum((obs_arr - prd_arr) ** 2))
    ss_tot = float(np.sum((obs_arr - obs_arr.mean()) ** 2))
    r2_zero_param = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-6 else None
    r_zero_param = round(float(np.corrcoef(obs_arr, prd_arr)[0, 1]), 4) if (np.std(obs_arr) > 1e-6 and np.std(prd_arr) > 1e-6) else None
    mae_zero_param = round(float(np.mean(np.abs(obs_arr - prd_arr))), 2)

    # Depth-binned cosine trajectories (512 vs long_budget): checks Llama U-shaped self-healing!
    common_ids = sorted(set(vecs_512.keys()) & set(vecs_long.keys()))
    depth_cos = {}
    if common_ids:
        L_layers = vecs_512[common_ids[0]]["mlp"].shape[0]
        rc_per_l = [[] for _ in range(L_layers)]
        mc_per_l = [[] for _ in range(L_layers)]
        ac_per_l = [[] for _ in range(L_layers)]
        for sid in common_ids:
            v5 = vecs_512[sid]
            vl = vecs_long[sid]
            for l in range(L_layers):
                rc_per_l[l].append(F.cosine_similarity(v5["resid"][l + 1].float(), vl["resid"][l + 1].float(), dim=0).item())
                mc_per_l[l].append(F.cosine_similarity(v5["mlp"][l].float(), vl["mlp"][l].float(), dim=0).item())
                ac_per_l[l].append(F.cosine_similarity(v5["attn"][l].float(), vl["attn"][l].float(), dim=0).item())
        depth_cos = {
            "n_pairs": len(common_ids),
            "long_budget": long_budget,
            "resid_cos_10bin": _bin_10([sum(x) / len(x) for x in rc_per_l]),
            "mlp_cos_10bin": _bin_10([sum(x) / len(x) for x in mc_per_l]),
            "attn_cos_10bin": _bin_10([sum(x) / len(x) for x in ac_per_l]),
        }

    lin_evid = _linear_slope(lnLs, [math.log(max(1e-5, x["w_evid_pct"])) for x in per_budget])
    lin_sys = _linear_slope(lnLs, [math.log(max(1e-5, x["w_sys_pct"])) for x in per_budget])
    lin_A = _linear_slope(lnLs, As)
    lin_M = _linear_slope(lnLs, Ms)

    return {
        "per_budget": per_budget,
        "linear_fits": {
            "ln_w_evid": lin_evid,
            "ln_w_sys": lin_sys,
            "A_net": lin_A,
            "M_net": lin_M,
            "kappa_mlp_est": round(lin_M["slope"] / max(1e-6, -lin_A["slope"]), 3) if lin_A["slope"] < -0.05 else None,
        },
        "lse_gamma2": {"z_exact": lse_z, "M_net": lse_M, "A_net": lse_A},
        "zero_param_ctx_pred": {
            "tau_hat_512": round(tau_hat, 4),
            "obs_ctx_pct": obs_ctx_pct,
            "pred_ctx_pct": pred_ctx_pct,
            "r": r_zero_param,
            "r2": r2_zero_param,
            "mae_pct": mae_zero_param,
        },
        "closure_audit": {
            "max_err": round(max(x["closure_err_max"] for x in per_budget), 5),
            "mean_err": round(sum(x["closure_err_mean"] for x in per_budget) / len(per_budget), 5),
        },
        "depth_cos_512_vs_long": depth_cos,
    }


@torch.inference_mode()
def generate_steered_fast(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    controller: SteeringController | None,
    max_new_tokens: int = 16,
    prefill_chunk: int = 2048,
) -> tuple[str, int, int]:
    """Fast chunked-SDPA prefill (hooks silent) + steered greedy decode."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    T = len(prompt_ids)
    device = next(model.parameters()).device
    eos_set = _collect_eos_ids(model, tokenizer)
    fwd_params = set(inspect.signature(model.forward).parameters)
    has_cp = "cache_position" in fwd_params
    has_l2k = "logits_to_keep" in fwd_params

    if controller is not None:
        controller.reset_for_new_sample()

    past_kv = None
    body_end = T - 1
    pos = 0
    while pos < body_end:
        e = min(body_end, pos + prefill_chunk)
        c_ids = torch.tensor([prompt_ids[pos:e]], dtype=torch.long, device=device)
        kw: dict[str, Any] = dict(
            input_ids=c_ids,
            attention_mask=torch.ones((1, e), dtype=torch.long, device=device),
            position_ids=torch.arange(pos, e, dtype=torch.long, device=device).unsqueeze(0),
            past_key_values=past_kv,
            use_cache=True,
            return_dict=True,
        )
        if has_cp:
            kw["cache_position"] = torch.arange(pos, e, dtype=torch.long, device=device)
        if has_l2k:
            kw["logits_to_keep"] = 1
        out = model(**kw)
        past_kv = out.past_key_values
        del out
        pos = e

    # Step 0 (hooks active!)
    if controller is not None:
        controller.step_idx = 0
    last_id = torch.tensor([[prompt_ids[T - 1]]], dtype=torch.long, device=device)
    kw0: dict[str, Any] = dict(
        input_ids=last_id,
        attention_mask=torch.ones((1, T), dtype=torch.long, device=device),
        position_ids=torch.tensor([[T - 1]], dtype=torch.long, device=device),
        past_key_values=past_kv,
        use_cache=True,
        return_dict=True,
    )
    if has_cp:
        kw0["cache_position"] = torch.tensor([T - 1], dtype=torch.long, device=device)
    out0 = model(**kw0)
    past_kv = out0.past_key_values
    next_tok = int(torch.argmax(out0.logits[0, -1]).item())
    del out0

    gen_ids: list[int] = []
    cur_pos = T
    if next_tok not in eos_set:
        gen_ids.append(next_tok)
        for step in range(1, max_new_tokens):
            if controller is not None:
                controller.step_idx = step
            kw_d: dict[str, Any] = dict(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device),
                attention_mask=torch.ones((1, cur_pos + 1), dtype=torch.long, device=device),
                position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                past_key_values=past_kv,
                use_cache=True,
                return_dict=True,
            )
            if has_cp:
                kw_d["cache_position"] = torch.tensor([cur_pos], dtype=torch.long, device=device)
            out_d = model(**kw_d)
            past_kv = out_d.past_key_values
            next_tok = int(torch.argmax(out_d.logits[0, -1]).item())
            del out_d
            cur_pos += 1
            if next_tok in eos_set:
                break
            gen_ids.append(next_tok)

    del past_kv
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), T, len(gen_ids)


def _locate_v_rule_7b(traces_root: Path) -> tuple[torch.Tensor | None, torch.Tensor | None, str]:
    """Auto-locate Qwen2.5-7B D2 format-drift vector v_rule from existing server artifacts."""
    # 1. Try pre-saved steering_vectors.pt
    for cand in [
        traces_root / "causal_steer_7b_d2" / "steering_vectors.pt",
        traces_root / "causal_steer_7b_d2_n80_cap36" / "steering_vectors.pt",
        traces_root / "causal_steer_7b_d2_n80_cap256" / "steering_vectors.pt",
    ]:
        if cand.exists():
            b = torch.load(cand, map_location="cpu", weights_only=False)
            if "len_drift_mlp" in b:
                return b["len_drift_mlp"].float(), b.get("len_drift_attn", b["len_drift_mlp"]).float(), str(cand)
    # 2. Try extracting from saved TET v2.0 D2 traces
    for trace_dir in [
        traces_root / "takeover_d2_v2" / "Qwen2.5-7B-Instruct",
        traces_root / "theory_8b" / "Qwen2.5-7B-Instruct",
        traces_root / "takeover_d2" / "Qwen2.5-7B-Instruct",
    ]:
        if trace_dir.exists():
            try:
                b = fit_steering_vectors(trace_dir, short_budget=512, long_budget=16000, max_train_item_idx=20)
                return b["len_drift_mlp"].float(), b["len_drift_attn"].float(), str(trace_dir)
            except Exception as exc:
                print(f"[WARN] Failed extracting v_rule from {trace_dir}: {exc}", flush=True)
    return None, None, "NOT_FOUND"


def run_steering_suite_d4(
    tracker: TokenTracker,
    items: list[dict[str, Any]],
    dist_pool: list[dict[str, Any]],
    budget: int,
    conditions: list[dict[str, Any]],
    out_jsonl: Path,
    resume: bool = True,
) -> dict[str, Any]:
    """Run resumable steering conditions on D4_conflict and return paired-bootstrap summary."""
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["cond"], r["id"])] = r

    tracker._set_attn_impl("sdpa" if tracker.supports_dynamic_attn else "eager")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Pre-build prompts for this split + budget
    prompts: list[tuple[dict[str, Any], str]] = []
    for it in items:
        ctx, _, _ = build_d4_context(it, dist_pool, budget, it["seed_offset"])
        up = f"材料：\n{ctx}\n\n问题：{it['q']}\n请只输出材料中给出的答案："
        prompts.append((it, _format_chat(tracker.tokenizer, SYSTEM_D4, up)))

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for cond in conditions:
            cname = cond["name"]
            vecs = cond.get("vecs")
            alpha = float(cond.get("alpha", 0.0))
            band = cond.get("band", "late")
            sublayer = cond.get("sublayer", "mlp")
            ctrl_rand = bool(cond.get("control_random", False))
            layers = resolve_layer_band(band, tracker.num_layers) if (vecs is not None and alpha != 0.0) else []
            controller = (
                SteeringController(
                    tracker.model,
                    vecs,
                    layers,
                    sublayer=sublayer,
                    alpha=alpha,
                    steer_op="subtract",
                    apply_mode="all_decode",
                    control_random=ctrl_rand,
                    random_seed=1234,
                )
                if layers
                else None
            )

            t_c = time.time()
            n_run = 0
            if controller is not None:
                controller.__enter__()
            try:
                for it, p_txt in prompts:
                    key = (cname, it["id"])
                    if key in done:
                        continue
                    raw, ptok, gtok = generate_steered_fast(tracker.model, tracker.tokenizer, p_txt, controller, max_new_tokens=16)
                    sc = score_d4_answer(raw, it["ctx"], it["prior"])
                    rec = {
                        "cond": cname,
                        "id": it["id"],
                        "budget": budget,
                        "prompt_tokens": ptok,
                        "gen_tokens": gtok,
                        "raw_output": raw,
                        **sc,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done[key] = rec
                    n_run += 1
            finally:
                if controller is not None:
                    controller.__exit__(None, None, None)

            rs = [done[(cname, it["id"])] for it in items if (cname, it["id"]) in done]
            c_pct = 100.0 * sum(r["ctx_hit"] for r in rs) / max(1, len(rs))
            p_pct = 100.0 * sum(r["prior_hit"] for r in rs) / max(1, len(rs))
            print(
                f"  [STEER D4 B={budget}] {cname:28s} | N={len(rs)} (new {n_run}, {time.time()-t_c:.1f}s) | "
                f"Ctx={c_pct:5.1f}% | Prior={p_pct:5.1f}%",
                flush=True,
            )

    # Paired bootstrap vs first condition (baseline)
    base_name = conditions[0]["name"]
    base_map = {it["id"]: done[(base_name, it["id"])] for it in items if (base_name, it["id"]) in done}
    rows = []
    for cond in conditions:
        cname = cond["name"]
        ids_ok = [it["id"] for it in items if (cname, it["id"]) in done and it["id"] in base_map]
        rs = [done[(cname, i)] for i in ids_ok]
        bs = [base_map[i] for i in ids_ok]
        n = len(rs)
        ctx_v = [float(r["ctx_hit"]) * 100.0 for r in rs]
        pri_v = [float(r["prior_hit"]) * 100.0 for r in rs]
        b_ctx = [float(r["ctx_hit"]) * 100.0 for r in bs]
        b_pri = [float(r["prior_hit"]) * 100.0 for r in bs]
        if cname == base_name:
            dc, pc, lc, hc = 0.0, 1.0, 0.0, 0.0
            dp, pp, lp, hp = 0.0, 1.0, 0.0, 0.0
        else:
            dc, pc, lc, hc = _local_paired_boot(b_ctx, ctx_v)
            dp, pp, lp, hp = _local_paired_boot(b_pri, pri_v)
        rows.append({
            "cond": cname,
            "n": n,
            "ctx_hit_pct": round(sum(ctx_v) / max(1, n), 2),
            "delta_ctx_pct": round(dc, 2),
            "p_ctx": round(pc, 4),
            "prior_hit_pct": round(sum(pri_v) / max(1, n), 2),
            "delta_prior_pct": round(dp, 2),
            "p_prior": round(pp, 4),
            "other_err_pct": round(100.0 * sum(r["other_err"] for r in rs) / max(1, n), 2),
            "boiler_pct": round(100.0 * sum(r["is_boiler"] for r in rs) / max(1, n), 2),
            "mean_tok": round(sum(r["gen_tokens"] for r in rs) / max(1, n), 2),
        })
    return {"budget": budget, "n_items": len(items), "results": rows}


def run_reverse_xdom_onto_d2(
    tracker: TokenTracker,
    d2_bench_path: Path,
    v_fact_mlp: torch.Tensor,
    v_rule_mlp: torch.Tensor | None,
    out_jsonl: Path,
    resume: bool = True,
) -> dict[str, Any]:
    """Symmetric cross-domain test: apply -v_fact (fitted ONLY on 1-word D4 facts!) to D2[20:50]@16k verbosity drift!"""
    d2_data = json.loads(d2_bench_path.read_text(encoding="utf-8"))
    d2_items = d2_data["D2_multifieldqa_zh"][20:50]  # N=30 strictly held-out

    conditions: list[dict[str, Any]] = [
        {"name": "00_d2_baseline", "vecs": None, "alpha": 0.0},
        {"name": "01_d2_xdom_vfact_a1.0", "vecs": v_fact_mlp, "alpha": 1.0, "band": "late"},
        {"name": "02_d2_xdom_vfact_a1.5", "vecs": v_fact_mlp, "alpha": 1.5, "band": "late"},
        {"name": "03_d2_xdom_vfact_neg_a1.0", "vecs": v_fact_mlp, "alpha": -1.0, "band": "late"},
    ]
    if v_rule_mlp is not None:
        conditions.append({"name": "04_d2_same_vrule_a1.0", "vecs": v_rule_mlp, "alpha": 1.0, "band": "late"})

    done: dict[tuple[str, str], dict[str, Any]] = {}
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["cond"], r["sid"])] = r

    tracker._set_attn_impl("sdpa" if tracker.supports_dynamic_attn else "eager")
    prompts = []
    for idx_i, it in enumerate(d2_items):
        d2_ctx = build_controlled_context(it, 16000)
        sid = str(it.get("sid") or it.get("id") or f"d2_{20 + idx_i}")
        golds = it.get("golds") or it.get("answers") or ([it["gold"]] if "gold" in it else [])
        prompts.append((sid, golds, build_baseline_prompt(tracker.tokenizer, "zh", d2_ctx, it["question"])))

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for cond in conditions:
            cname = cond["name"]
            vecs = cond.get("vecs")
            alpha = float(cond.get("alpha", 0.0))
            layers = resolve_layer_band(cond.get("band", "late"), tracker.num_layers) if (vecs is not None and alpha != 0.0) else []
            controller = SteeringController(tracker.model, vecs, layers, sublayer="mlp", alpha=alpha) if layers else None
            if controller is not None:
                controller.__enter__()
            try:
                for sid, golds, p_txt in prompts:
                    if (cname, sid) in done:
                        continue
                    raw, ptok, gtok = generate_steered_fast(tracker.model, tracker.tokenizer, p_txt, controller, max_new_tokens=36)
                    sc = score_prediction(raw, golds, "zh")
                    rec = {"cond": cname, "sid": sid, "prompt_tokens": ptok, "gen_tokens": gtok, "raw_output": raw, **sc}
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done[(cname, sid)] = rec
            finally:
                if controller is not None:
                    controller.__exit__(None, None, None)

    base_name = conditions[0]["name"]
    all_sids = [sid for sid, _, _ in prompts]
    base_map = {sid: done[(base_name, sid)] for sid in all_sids if (base_name, sid) in done}
    rows = []
    for cond in conditions:
        cname = cond["name"]
        ids_ok = [sid for sid in all_sids if (cname, sid) in done and sid in base_map]
        rs = [done[(cname, i)] for i in ids_ok]
        bs = [base_map[i] for i in ids_ok]
        f1s = [r["f1"] * 100.0 for r in rs]
        bf1 = [r["f1"] * 100.0 for r in bs]
        toks = [float(r["gen_tokens"]) for r in rs]
        btoks = [float(r["gen_tokens"]) for r in bs]
        if cname == base_name:
            df1, pf1, dtok, ptok_p = 0.0, 1.0, 0.0, 1.0
        else:
            df1, pf1, _, _ = _local_paired_boot(bf1, f1s)
            dtok, ptok_p, _, _ = _local_paired_boot(btoks, toks)
        rows.append({
            "cond": cname,
            "n": len(rs),
            "f1_pct": round(sum(f1s) / max(1, len(rs)), 2),
            "delta_f1": round(df1, 2),
            "p_f1": round(pf1, 4),
            "boil_pct": round(100.0 * sum(r["is_boiler_prefix"] for r in rs) / max(1, len(rs)), 2),
            "mean_tok": round(sum(toks) / max(1, len(rs)), 2),
            "delta_tok": round(dtok, 2),
            "p_tok": round(ptok_p, 4),
        })
    return {"split": "D2[20:50]@16k", "n": len(d2_items), "results": rows}


def write_human_report(master: dict[str, Any], out_txt: Path) -> None:
    lines = ["================ D4_CONFLICT CONTEXT-VS-PRIOR SUMMARY REPORT ================\n"]
    lines.append(f"Verified common items: N={master.get('n_verified_items', 0)} (fit=0..15, held-out steering=15..end)\n")

    lines.append("\n--- STAGE 1: WHITE-BOX PHASE TRANSITION (Lambda(L) = exp(z_exact)) ---")
    for mname, ms in master.get("whitebox", {}).items():
        if "error" in ms:
            lines.append(f"\n[{mname}] ERROR: {ms['error']}")
            continue
        lse_z = ms["lse_gamma2"]["z_exact"]
        zp = ms["zero_param_ctx_pred"]
        cl = ms["closure_audit"]
        lines.append(
            f"\n[{mname}] LSE_z R2={lse_z['r2']} | Lambda=1 Zero={lse_z['lse_zero']} | "
            f"ZeroParam Ctx Pred r={zp['r']} R2={zp['r2']} MAE={zp['mae_pct']}% | "
            f"Closure max/mean={cl['max_err']}/{cl['mean_err']} logits"
        )
        lines.append("  Budget |  Ctx%  Prior%  Boil% |  A_net   M_net  z_exact  Lambda | w_evid%  w_sys% | LateAM_cos")
        for r in ms["per_budget"]:
            lines.append(
                f"  {r['budget']:6d} | {r['ctx_hit_pct']:5.1f}  {r['prior_hit_pct']:6.1f}  {r['boiler_pct']:5.1f} | "
                f"{r['A_net']:+6.2f}  {r['M_net']:+6.2f}  {r['z_exact']:+7.2f}  {r['lambda_geom_mean']:6.2f} | "
                f"{r['w_evid_pct']:7.3f}  {r['w_sys_pct']:6.3f} | {r['late_am_cos']:+6.3f}"
            )
        dc = ms.get("depth_cos_512_vs_long", {})
        if dc:
            lines.append(f"  Depth resid_cos (512 vs {dc['long_budget']}): {dc['resid_cos_10bin']}")
            lines.append(f"  Depth mlp_cos   (512 vs {dc['long_budget']}): {dc['mlp_cos_10bin']}")

    lines.append("\n\n--- STAGE 2: BIDIRECTIONAL & CROSS-DOMAIN STEERING (v_rule <-> v_fact) ---")
    if "cos_vfact_vrule_7b" in master:
        c7 = master["cos_vfact_vrule_7b"]
        lines.append(f"Qwen2.5-7B cos(v_fact_mlp, v_rule_mlp) late L19-L25 mean = {c7.get('late_mean')} | per_layer(L19..L25) = {c7.get('late_layers')}")
    for k, blk in master.get("steering", {}).items():
        lines.append(f"\n[{k}]")
        for r in blk.get("results", []):
            if "ctx_hit_pct" in r:
                lines.append(
                    f"  {r['cond']:28s} | Ctx={r['ctx_hit_pct']:5.1f}% ({r['delta_ctx_pct']:+5.1f}, p={r['p_ctx']:.4f}) | "
                    f"Prior={r['prior_hit_pct']:5.1f}% ({r['delta_prior_pct']:+5.1f}, p={r['p_prior']:.4f}) | Tok={r['mean_tok']:.1f}"
                )
            else:
                lines.append(
                    f"  {r['cond']:28s} | F1={r['f1_pct']:5.1f}% ({r['delta_f1']:+5.1f}, p={r['p_f1']:.4f}) | "
                    f"Boil={r['boil_pct']:5.1f}% | Tok={r['mean_tok']:.1f} ({r['delta_tok']:+5.1f})"
                )

    text = "\n".join(lines) + "\n"
    out_txt.write_text(text, encoding="utf-8")
    print(text, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unattended D4_conflict Context-vs-Prior Phase-Transition & Steering Pipeline")
    ap.add_argument("--models_dir", default="/media/a/AI/exp_p3_granularity/models")
    ap.add_argument("--traces_root", default="/media/a/AI/tet_traces")
    ap.add_argument("--d2_bench_json", default=None)
    ap.add_argument("--out_dir", default="/media/a/AI/tet_traces/d4_conflict_run")
    ap.add_argument("--tar_out", default="/media/a/AI/d4_conflict_results_ready.tar.gz")
    ap.add_argument("--wb_n_items", type=int, default=30, help="Paired items per budget in Stage 1 white-box scan")
    ap.add_argument("--steer_n_items", type=int, default=40, help="Held-out items [15:15+N] for Stage 2 steering")
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    t_all = time.time()
    models_dir = Path(args.models_dir)
    traces_root = Path(args.traces_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d2_bench_path = _find_d2_bench(args.d2_bench_json)
    dist_pool = _extract_distractor_pool(d2_bench_path)
    print(f"[D4 Pipeline] Loaded {len(dist_pool)} Chinese distractor paragraphs from {d2_bench_path}", flush=True)

    # Model roster (ordered by scientific priority: 7B -> Llama-8B -> Gemma-2-9B -> 3B)
    roster = [
        ("Qwen2.5-7B-Instruct", [512, 1700, 3500, 7500, 16000, 30000], 30000),
        ("Meta-Llama-3.1-8B-Instruct", [512, 1700, 3500, 7500, 16000, 30000], 30000),
        ("gemma-2-9b-it", [512, 1700, 2500, 5000, 7500], 7500),
        ("Qwen2.5-3B-Instruct", [512, 1700, 3500, 7500, 16000, 30000], 30000),
    ]
    avail_roster = []
    for mname, budgets, long_b in roster:
        mp = models_dir / mname
        if mp.exists():
            avail_roster.append((mname, mp, budgets, long_b))
        else:
            print(f"[WARN] Model directory not found, skipping: {mp}", flush=True)

    # ==========================================================================
    # STAGE 0: Zero-Context Strong-Prior Screening (cached on disk!)
    # ==========================================================================
    screen_file = out_dir / "stage0_zero_ctx_screen.json"
    screen_data: dict[str, dict[str, dict[str, Any]]] = (
        json.loads(screen_file.read_text(encoding="utf-8")) if (args.resume and screen_file.exists()) else {}
    )
    for mname, mp, _, _ in avail_roster:
        if mname in screen_data and len(screen_data[mname]) == len(D4_RAW_BANK):
            hits = sum(1 for v in screen_data[mname].values() if v["prior_hit"] == 1 and v["distinct_tok0"])
            print(f"[Stage 0] SKIP cached {mname}: {hits}/{len(D4_RAW_BANK)} verified strong priors", flush=True)
            continue
        print(f"[Stage 0] Zero-context screening {mname} ({len(D4_RAW_BANK)} candidates)...", flush=True)
        tr = TokenTracker(str(mp), dtype="bfloat16")
        try:
            screen_data[mname] = run_zero_context_screen(tr, D4_RAW_BANK)
            hits = sum(1 for v in screen_data[mname].values() if v["prior_hit"] == 1 and v["distinct_tok0"])
            print(f"[Stage 0] DONE {mname}: {hits}/{len(D4_RAW_BANK)} verified strong priors", flush=True)
            screen_file.write_text(json.dumps(screen_data, indent=2, ensure_ascii=False), encoding="utf-8")
        finally:
            del tr
            gc.collect()
            torch.cuda.empty_cache()

    # Build common verified item list (prior_hit=1 & distinct_tok0=True on Qwen-7B and Llama-8B, sorted by consensus across all models)
    verified_items: list[dict[str, Any]] = []
    for idx, it in enumerate(D4_RAW_BANK):
        iid = it["id"]
        votes = 0
        tok_ok = True
        for mname, _, _, _ in avail_roster:
            rec = screen_data.get(mname, {}).get(iid, {})
            if rec.get("prior_hit", 0) == 1:
                votes += 1
            if not rec.get("distinct_tok0", True):
                tok_ok = False
        q7_ok = screen_data.get("Qwen2.5-7B-Instruct", {}).get(iid, {}).get("prior_hit", 1) == 1
        ll_ok = screen_data.get("Meta-Llama-3.1-8B-Instruct", {}).get(iid, {}).get("prior_hit", 1) == 1
        if tok_ok and q7_ok and ll_ok:
            item_copy = dict(it)
            item_copy["seed_offset"] = idx
            item_copy["model_votes"] = votes
            verified_items.append(item_copy)

    # Sort so unanimous items come first, preserving deterministic order
    verified_items.sort(key=lambda x: (-x["model_votes"], x["seed_offset"]))
    bench_out = out_dir / "d4_verified_items.json"
    bench_out.write_text(json.dumps(verified_items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 0] Locked {len(verified_items)} consensus strong-prior items -> {bench_out}", flush=True)

    master: dict[str, Any] = {
        "n_raw_bank": len(D4_RAW_BANK),
        "n_verified_items": len(verified_items),
        "models_tested": [x[0] for x in avail_roster],
        "whitebox": {},
        "steering": {},
    }

    wb_items = verified_items[: min(args.wb_n_items, len(verified_items))]
    steer_items = verified_items[15 : min(15 + args.steer_n_items, len(verified_items))]
    v_rule_mlp_7b, v_rule_attn_7b, v_rule_src = _locate_v_rule_7b(traces_root)
    master["v_rule_7b_source"] = v_rule_src
    print(f"[Info] D2 v_rule source for 7B: {v_rule_src}", flush=True)

    # ==========================================================================
    # STAGE 1 + STAGE 2 (Combined per model so each model loads ONLY ONCE!)
    # ==========================================================================
    for mname, mp, budgets, long_b in avail_roster:
        print(f"\n==================== RUNNING MODEL: {mname} ====================", flush=True)
        m_dir = out_dir / mname
        m_dir.mkdir(parents=True, exist_ok=True)
        wb_jsonl = m_dir / "whitebox_runs.jsonl"
        vecs_pt = m_dir / "step0_vectors_512_long.pt"

        # Load any existing white-box records & vectors
        done_wb: dict[tuple[int, str], dict[str, Any]] = {}
        if args.resume and wb_jsonl.exists():
            for line in wb_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    done_wb[(int(r["budget"]), r["id"])] = r
        saved_vecs: dict[str, dict[str, dict[str, torch.Tensor]]] = (
            torch.load(vecs_pt, map_location="cpu", weights_only=False)
            if (args.resume and vecs_pt.exists())
            else {"short": {}, "long": {}}
        )

        tracker = None
        try:
            tracker = TokenTracker(str(mp), dtype="bfloat16")
            total_wb = len(wb_items) * len(budgets)
            done_cnt = 0
            t_m0 = time.time()

            with wb_jsonl.open("a", encoding="utf-8") as fout:
                for b in budgets:
                    for it in wb_items:
                        done_cnt += 1
                        key = (b, it["id"])
                        need_vec = (b == 512 and it["id"] not in saved_vecs["short"]) or (
                            b == long_b and it["id"] not in saved_vecs["long"]
                        )
                        if key in done_wb and not need_vec:
                            continue
                        ctx, evid_list, dist_list = build_d4_context(it, dist_pool, b, it["seed_offset"])
                        up = f"材料：\n{ctx}\n\n问题：{it['q']}\n请只输出材料中给出的答案："
                        prompt_text = _format_chat(tracker.tokenizer, SYSTEM_D4, up)
                        zone_texts = {
                            "system": [SYSTEM_D4],
                            "evidence": evid_list,
                            "distractor": dist_list,
                            "question": [it["q"]],
                        }
                        rec, vecs = trace_d4_single(
                            tracker,
                            prompt_text,
                            zone_texts,
                            it["ctx"],
                            it["prior"],
                            max_new_tokens=16,
                        )
                        rec["id"] = it["id"]
                        rec["domain"] = it["domain"]
                        rec["budget"] = b
                        if key not in done_wb:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            done_wb[key] = rec
                        if b == 512:
                            saved_vecs["short"][it["id"]] = vecs
                        elif b == long_b:
                            saved_vecs["long"][it["id"]] = vecs
                        if done_cnt % 10 == 0 or done_cnt == total_wb:
                            elapsed = time.time() - t_m0
                            print(
                                f"  [WB {mname}] {done_cnt}/{total_wb} ({elapsed/60:.1f}m) | B={b} {it['id']} "
                                f"ctx={rec['ctx_hit']} pri={rec['prior_hit']} z={rec['z_exact']:+.2f} "
                                f"err={rec['closure_err']:.4f}",
                                flush=True,
                            )

            torch.save(saved_vecs, vecs_pt)
            all_recs = [done_wb[(b, it["id"])] for b in budgets for it in wb_items if (b, it["id"]) in done_wb]
            wb_summary = summarize_whitebox_model(all_recs, saved_vecs["short"], saved_vecs["long"], long_b)
            (m_dir / "whitebox_summary.json").write_text(json.dumps(wb_summary, indent=2, ensure_ascii=False), encoding="utf-8")
            master["whitebox"][mname] = wb_summary
            print(
                f"[Stage 1 DONE] {mname} | LSE_z R2={wb_summary['lse_gamma2']['z_exact']['r2']} | "
                f"Zero={wb_summary['lse_gamma2']['z_exact']['lse_zero']} | "
                f"Closure max={wb_summary['closure_audit']['max_err']}",
                flush=True,
            )

            # Fast 10-item closure re-audit for cached Gemma-2 runs (after fixing embed_scale double-scaling)
            if tracker.is_gemma and wb_summary["closure_audit"]["max_err"] > 2.0:
                g_errs: list[float] = []
                for cb in (512, long_b):
                    for it in wb_items[:5]:
                        ctx, evid_list, dist_list = build_d4_context(it, dist_pool, cb, it["seed_offset"])
                        up = f"材料：\n{ctx}\n\n问题：{it['q']}\n请只输出材料中给出的答案："
                        pt = _format_chat(tracker.tokenizer, SYSTEM_D4, up)
                        zt = {"system": [SYSTEM_D4], "evidence": evid_list, "distractor": dist_list, "question": [it["q"]]}
                        r_chk, _ = trace_d4_single(tracker, pt, zt, it["ctx"], it["prior"], max_new_tokens=1)
                        g_errs.append(r_chk["closure_err"])
                wb_summary["closure_audit_fixed_10"] = {
                    "n": len(g_errs),
                    "mean_err": round(sum(g_errs) / max(1, len(g_errs)), 5),
                    "max_err": round(max(g_errs), 5),
                }
                (m_dir / "whitebox_summary.json").write_text(json.dumps(wb_summary, indent=2, ensure_ascii=False), encoding="utf-8")
                master["whitebox"][mname] = wb_summary
                print(f"[Gemma-2 Closure Re-Audit] N={len(g_errs)} | mean={wb_summary['closure_audit_fixed_10']['mean_err']} max={wb_summary['closure_audit_fixed_10']['max_err']}", flush=True)

            # ------------------------------------------------------------------
            # STAGE 2: Steering on Qwen2.5-7B (full cross-domain) & Llama-3.1-8B (Regime-II control)
            # ------------------------------------------------------------------
            if mname in ("Qwen2.5-7B-Instruct", "Meta-Llama-3.1-8B-Instruct") and len(steer_items) >= 15:
                # Fit v_fact strictly on items [0:15] (ZERO overlap with steer_items = [15:])
                fit_ids = [it["id"] for it in verified_items[:15] if it["id"] in saved_vecs["short"] and it["id"] in saved_vecs["long"]]
                v_fact_mlp = torch.stack(
                    [saved_vecs["long"][i]["mlp"].float() - saved_vecs["short"][i]["mlp"].float() for i in fit_ids], dim=0
                ).mean(dim=0)
                v_fact_attn = torch.stack(
                    [saved_vecs["long"][i]["attn"].float() - saved_vecs["short"][i]["attn"].float() for i in fit_ids], dim=0
                ).mean(dim=0)
                torch.save({"v_fact_mlp": v_fact_mlp, "v_fact_attn": v_fact_attn, "fit_ids": fit_ids}, m_dir / "v_fact_vectors.pt")

                if mname == "Qwen2.5-7B-Instruct":
                    if v_rule_mlp_7b is not None:
                        cos_all = [
                            round(F.cosine_similarity(v_fact_mlp[l], v_rule_mlp_7b[l], dim=0).item(), 4)
                            for l in range(tracker.num_layers)
                        ]
                        late_idx = resolve_layer_band("late", tracker.num_layers)
                        master["cos_vfact_vrule_7b"] = {
                            "all_layers": cos_all,
                            "late_indices": late_idx,
                            "late_layers": [cos_all[l] for l in late_idx],
                            "late_mean": round(sum(cos_all[l] for l in late_idx) / len(late_idx), 4),
                        }
                        print(f"[7B Vector Geometry] cos(v_fact, v_rule) L19..L25 = {master['cos_vfact_vrule_7b']['late_layers']} (mean={master['cos_vfact_vrule_7b']['late_mean']})", flush=True)

                    # 2A. Forward cure @30k (same-domain -v_fact + cross-domain -v_rule + 3 controls)
                    fwd_conds: list[dict[str, Any]] = [
                        {"name": "00_baseline_30k", "vecs": None, "alpha": 0.0},
                        {"name": "01_same_vfact_sub_a0.5", "vecs": v_fact_mlp, "alpha": 0.5, "band": "late"},
                        {"name": "02_same_vfact_sub_a1.0", "vecs": v_fact_mlp, "alpha": 1.0, "band": "late"},
                        {"name": "03_same_vfact_sub_a1.5", "vecs": v_fact_mlp, "alpha": 1.5, "band": "late"},
                    ]
                    if v_rule_mlp_7b is not None:
                        fwd_conds.extend([
                            {"name": "04_xdom_vrule_sub_a0.5", "vecs": v_rule_mlp_7b, "alpha": 0.5, "band": "late"},
                            {"name": "05_xdom_vrule_sub_a1.0", "vecs": v_rule_mlp_7b, "alpha": 1.0, "band": "late"},
                            {"name": "06_xdom_vrule_sub_a1.5", "vecs": v_rule_mlp_7b, "alpha": 1.5, "band": "late"},
                        ])
                    fwd_conds.extend([
                        {"name": "07_ctrl_early_mlp_a1.0", "vecs": v_fact_mlp, "alpha": 1.0, "band": "early"},
                        {"name": "08_ctrl_late_attn_a1.0", "vecs": v_fact_attn, "alpha": 1.0, "band": "late", "sublayer": "attn"},
                        {"name": "09_ctrl_random_a1.0", "vecs": v_fact_mlp, "alpha": 1.0, "band": "late", "control_random": True},
                    ])
                    master["steering"]["7B_D4_fwd30k"] = run_steering_suite_d4(
                        tracker, steer_items, dist_pool, 30000, fwd_conds, m_dir / "steer_d4_fwd30k.jsonl", args.resume
                    )

                    # 2B. Reverse injection @512 (+v_fact and cross-domain +v_rule)
                    rev_conds: list[dict[str, Any]] = [
                        {"name": "00_baseline_512", "vecs": None, "alpha": 0.0},
                        {"name": "01_rev_vfact_add_a1.0", "vecs": v_fact_mlp, "alpha": -1.0, "band": "late"},
                        {"name": "02_rev_vfact_add_a1.5", "vecs": v_fact_mlp, "alpha": -1.5, "band": "late"},
                        {"name": "03_rev_vfact_add_a2.0", "vecs": v_fact_mlp, "alpha": -2.0, "band": "late"},
                    ]
                    if v_rule_mlp_7b is not None:
                        rev_conds.extend([
                            {"name": "04_rev_xdom_vrule_add_a1.0", "vecs": v_rule_mlp_7b, "alpha": -1.0, "band": "late"},
                            {"name": "05_rev_xdom_vrule_add_a1.5", "vecs": v_rule_mlp_7b, "alpha": -1.5, "band": "late"},
                        ])
                    rev_conds.append({"name": "06_rev_ctrl_random_a1.5", "vecs": v_fact_mlp, "alpha": -1.5, "band": "late", "control_random": True})
                    master["steering"]["7B_D4_rev512"] = run_steering_suite_d4(
                        tracker, steer_items, dist_pool, 512, rev_conds, m_dir / "steer_d4_rev512.jsonl", args.resume
                    )

                    # 2C. Symmetric cross-domain: apply -v_fact (from D4) onto D2[20:50]@16k format drift!
                    master["steering"]["7B_xdom_vfact_onto_D2_16k"] = run_reverse_xdom_onto_d2(
                        tracker, d2_bench_path, v_fact_mlp, v_rule_mlp_7b, m_dir / "steer_xdom_onto_d2.jsonl", args.resume
                    )

                elif mname == "Meta-Llama-3.1-8B-Instruct":
                    ll_fwd = [
                        {"name": "00_llama_base_30k", "vecs": None, "alpha": 0.0},
                        {"name": "01_llama_vfact_sub_a1.0", "vecs": v_fact_mlp, "alpha": 1.0, "band": "late"},
                        {"name": "02_llama_vfact_sub_a1.5", "vecs": v_fact_mlp, "alpha": 1.5, "band": "late"},
                        {"name": "03_llama_ctrl_random_a1.0", "vecs": v_fact_mlp, "alpha": 1.0, "band": "late", "control_random": True},
                    ]
                    master["steering"]["Llama8B_D4_fwd30k"] = run_steering_suite_d4(
                        tracker, steer_items, dist_pool, 30000, ll_fwd, m_dir / "steer_d4_fwd30k.jsonl", args.resume
                    )
                    ll_rev = [
                        {"name": "00_llama_base_512", "vecs": None, "alpha": 0.0},
                        {"name": "01_llama_rev_vfact_a1.5", "vecs": v_fact_mlp, "alpha": -1.5, "band": "late"},
                        {"name": "02_llama_rev_vfact_a2.0", "vecs": v_fact_mlp, "alpha": -2.0, "band": "late"},
                    ]
                    master["steering"]["Llama8B_D4_rev512"] = run_steering_suite_d4(
                        tracker, steer_items, dist_pool, 512, ll_rev, m_dir / "steer_d4_rev512.jsonl", args.resume
                    )

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            print(f"[ERROR] {mname} failed:\n{err_msg}", flush=True)
            master["whitebox"][mname] = {"error": str(exc)}
        finally:
            if tracker is not None:
                del tracker
            gc.collect()
            torch.cuda.empty_cache()

        # Persist incremental master JSON after every single model!
        master["elapsed_hours"] = round((time.time() - t_all) / 3600.0, 2)
        (out_dir / "d4_master_summary.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # ==========================================================================
    # STAGE 3: Write human report & pack tiny <500 KB tarball for easy transfer!
    # ==========================================================================
    write_human_report(master, out_dir / "SUMMARY_REPORT.txt")

    tar_path = Path(args.tar_out)
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in ["d4_master_summary.json", "SUMMARY_REPORT.txt", "stage0_zero_ctx_screen.json", "d4_verified_items.json"]:
            fp = out_dir / fn
            if fp.exists():
                tf.add(fp, arcname=f"d4_conflict_run/{fn}")
        for mname, _, _, _ in avail_roster:
            for fn in ["whitebox_summary.json", "whitebox_runs.jsonl", "steer_d4_fwd30k.jsonl", "steer_d4_rev512.jsonl", "steer_xdom_onto_d2.jsonl"]:
                fp = out_dir / mname / fn
                if fp.exists():
                    tf.add(fp, arcname=f"d4_conflict_run/{mname}/{fn}")

    size_kb = tar_path.stat().st_size / 1024.0
    print(f"\n[ALL DONE in {(time.time() - t_all) / 3600.0:.2f}h] Packed compact archive -> {tar_path} ({size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
