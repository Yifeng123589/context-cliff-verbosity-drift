"""Zero-dependency HTML Black-Box Microscope generator for Track-Every-Token (TET).

Reads `meta.json`, `steps.jsonl`, and `prefill_tokens.jsonl` from a TET trace folder and emits
a self-contained interactive `trace_viewer.html` that opens directly in any modern browser.

Usage:
    python build_trace_viewer.py path/to/trace_dir
    python build_trace_viewer.py path/to/batch_root --recursive
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>TET Black-Box Microscope — __TITLE__</title>
<style>
  :root {
    --bg: #0f1117; --panel: #171a23; --panel2: #1e2230; --border: #2a3042;
    --text: #e6e9f2; --muted: #94a0b8; --accent: #5ea1ff;
    --green: #3ddc97; --amber: #ffb547; --red: #ff5c77; --purple: #b180ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
         background: var(--bg); color: var(--text); font-size: 13px; line-height: 1.45; }
  header { padding: 14px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
           display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between; }
  h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: 0.2px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--panel2);
          border: 1px solid var(--border); color: var(--muted); font-size: 11px; margin-right: 6px; }
  .pill b { color: var(--text); }
  .wrap { max-width: 1520px; margin: 0 auto; padding: 16px 20px 40px; display: grid; gap: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card-hd { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
  .card-hd h2 { margin: 0; font-size: 14px; font-weight: 600; color: var(--text); }
  select, button { background: var(--panel2); color: var(--text); border: 1px solid var(--border);
                   border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; }
  select:focus, button:focus { outline: 1px solid var(--accent); }
  .ribbon { display: flex; flex-wrap: wrap; gap: 4px; padding: 8px; background: #10131b; border-radius: 8px;
            border: 1px solid var(--border); max-height: 190px; overflow-y: auto; }
  .tok { padding: 3px 6px; border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
         font-size: 12.5px; cursor: pointer; border: 1px solid rgba(255,255,255,0.08); white-space: pre; transition: transform .08s; }
  .tok:hover { transform: translateY(-1px); border-color: #fff; }
  .tok.active { outline: 2px solid #fff; box-shadow: 0 0 0 2px var(--accent); }
  .hm-wrap { overflow-x: auto; padding-bottom: 6px; }
  canvas { display: block; border-radius: 6px; background: #0b0d12; cursor: crosshair; }
  .grid2 { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; }
  @media (max-width: 1050px) { .grid2 { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 4px 7px; border-bottom: 1px solid #222737; text-align: left; }
  th { color: var(--muted); font-weight: 600; position: sticky; top: 0; background: var(--panel); }
  .scroll-tbl { max-height: 430px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .bar-bg { width: 100%; height: 8px; background: #232839; border-radius: 4px; overflow: hidden; }
  .bar-fg { height: 100%; background: var(--accent); }
  .z-badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 600; }
  .z-system { background: #253d63; color: #90c2ff; }
  .z-evidence { background: #174938; color: #6ef0b7; }
  .z-distractor { background: #3b2f24; color: #f5b971; }
  .z-question { background: #412759; color: #d6a4ff; }
  .z-tail_instr { background: #5a2234; color: #ff8fa3; }
  .z-bos_sink { background: #2d313d; color: #cbd2e1; }
  .z-generated { background: #1e4247; color: #7be0ec; }
  .z-chat_template, .z-other { background: #262936; color: #9aa3b8; }
  .kv-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .kv { background: var(--panel2); border: 1px solid var(--border); border-radius: 7px; padding: 6px 10px; }
  .kv .k { font-size: 10.5px; color: var(--muted); }
  .kv .v { font-size: 13.5px; font-weight: 700; margin-top: 1px; }
  .pos-val { color: var(--green); }
  .neg-val { color: var(--red); }
  .muted { color: var(--muted); }
  .tip { font-size: 11.5px; color: var(--muted); margin-top: 6px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Track-Every-Token Microscope &mdash; <span class="mono" id="hdr-model"></span></h1>
    <div id="hdr-pills" style="margin-top:6px;"></div>
  </div>
  <div id="hdr-right" class="muted mono" style="font-size:11.5px;"></div>
</header>

<div class="wrap">
  <div class="card">
    <div class="card-hd">
      <h2>1. Generated Token Ribbon (Click Any Token to Open Black Box)</h2>
      <div>
        <label class="muted">Color by:&nbsp;</label>
        <select id="ribbon-metric">
          <option value="surprisal">Surprisal (bits)</option>
          <option value="entropy">Entropy (bits)</option>
          <option value="eos_prob">EOS Probability</option>
          <option value="evid_attn">Mean Evidence Attention</option>
          <option value="sys_attn">Mean System Attention</option>
          <option value="tail_attn">Mean Tail-Instr Attention</option>
        </select>
      </div>
    </div>
    <div class="ribbon" id="token-ribbon"></div>
    <div class="tip" id="output-summary"></div>
  </div>

  <div class="card">
    <div class="card-hd">
      <h2>2. Layer &times; Token Trajectory Heatmap (Click Any Cell to Inspect Step &amp; Layer)</h2>
      <div>
        <label class="muted">Signal:&nbsp;</label>
        <select id="hm-metric">
          <option value="lens_chosen_prob">Logit Lens: Chosen Token Prob (0..1)</option>
          <option value="lens_eos_prob">Logit Lens: EOS Prob Wave (0..1)</option>
          <option value="lens_entropy">Logit Lens: Entropy (bits)</option>
          <option value="dla_attn_chosen">Direct Logit Attribution: Attn &rarr; Chosen</option>
          <option value="dla_mlp_chosen">Direct Logit Attribution: MLP &rarr; Chosen</option>
          <option value="dla_attn_margin">Contrastive DLA: Attn &rarr; (Top1 &minus; Top2)</option>
          <option value="dla_mlp_margin">Contrastive DLA: MLP &rarr; (Top1 &minus; Top2)</option>
          <option value="dla_attn_gold">Takeover DLA: Attn &rarr; Gold Tok0</option>
          <option value="dla_mlp_gold">Takeover DLA: MLP &rarr; Gold Tok0</option>
          <option value="dla_attn_boiler">Takeover DLA: Attn &rarr; Boilerplate</option>
          <option value="dla_mlp_boiler">Takeover DLA: MLP &rarr; Boilerplate</option>
          <option value="dla_mlp_boiler_vs_gold">Takeover DLA: MLP &rarr; (Boilerplate &minus; Gold)</option>
          <option value="dla_attn_eos">Direct Logit Attribution: Attn &rarr; EOS</option>
          <option value="dla_mlp_eos">Direct Logit Attribution: MLP &rarr; EOS</option>
          <option value="attn_mlp_cos">Geometry: Attn&ndash;MLP Tug-of-War Cos (&minus;1..+1)</option>
          <option value="attn_evidence">Attention Mass: Evidence Zone</option>
          <option value="attn_system">Attention Mass: System Prompt</option>
          <option value="attn_distractor">Attention Mass: Distractor Zone</option>
          <option value="attn_tail_instr">Attention Mass: Tail Instruction</option>
          <option value="attn_bos_sink">Attention Mass: BOS Sink</option>
          <option value="attn_generated">Attention Mass: Prior Generated</option>
          <option value="resid_norm">Residual Stream L2 Norm</option>
          <option value="mlp_attn_ratio">MLP / Attn Update Norm Ratio</option>
        </select>
      </div>
    </div>
    <div class="hm-wrap"><canvas id="hm-canvas"></canvas></div>
    <div class="tip" id="hm-hover">Hover over heatmap cells to inspect exact values. Click any column/layer to jump.</div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-hd">
        <h2 id="detail-title">3. Layer-by-Layer Logit Lens &amp; DLA (Step 0)</h2>
      </div>
      <div class="kv-row" id="step-kpis"></div>
      <div class="scroll-tbl">
        <table>
          <thead>
            <tr>
              <th>Layer</th>
              <th>Logit-Lens Top-1</th>
              <th>Chosen p / rank</th>
              <th>EOS p</th>
              <th>Attn&rarr;Tok</th>
              <th>MLP&rarr;Tok</th>
              <th>Attn&rarr;EOS</th>
              <th>MLP&rarr;EOS</th>
              <th>Top Attended Prompt Tok</th>
            </tr>
          </thead>
          <tbody id="layer-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-hd">
        <h2>4. Final Distribution, Top Heads &amp; Attended Context</h2>
      </div>
      <div style="margin-bottom:12px;">
        <div class="muted" style="margin-bottom:5px;font-weight:600;">Top-10 Next Tokens at Final Layer</div>
        <table>
          <thead><tr><th>Token</th><th>Prob</th><th style="width:45%">Bar</th><th>Logit</th></tr></thead>
          <tbody id="topk-tbody"></tbody>
        </table>
      </div>
      <div style="margin-bottom:12px;">
        <div class="muted" style="margin-bottom:5px;font-weight:600;">Top-5 Attention Heads by Semantic Zone (Selected Step)</div>
        <div id="top-heads-box" class="mono" style="font-size:11.5px;"></div>
      </div>
      <div>
        <div class="muted" style="margin-bottom:5px;font-weight:600;" id="attn-tok-hd">Top Attended Tokens at Selected Layer</div>
        <div id="attn-tok-box"></div>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

const META = DATA.meta;
const STEPS = DATA.steps;
const PROMPT_TOKS = DATA.prompt_tokens;
const PROMPT_MAP = DATA.prompt_map || {};
const L = META.arch.num_layers;

let selectedStep = 0;
let selectedLayer = L - 1;

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}
function fmtTok(s) {
  return s.replace(/\n/g, "↵").replace(/\t/g, "→");
}
function meanZone(step, z) {
  const arr = step.attention.layer_zone_mass;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += (arr[i][z] || 0);
  return arr.length ? sum / arr.length : 0;
}

// Header init
document.getElementById("hdr-model").textContent = META.model_name;
const pills = [
  ["Layers", META.arch.num_layers],
  ["Heads", META.arch.num_heads + " (KV=" + META.arch.num_kv_heads + ")"],
  ["Hidden", META.arch.hidden_size],
  ["Prompt", META.prompt_tokens + " tok"],
  ["Generated", META.generated_tokens + " tok"],
  ["Tensors", (META.storage.tensor_mb || 0) + " MB"],
  ["VRAM", (META.timing.peak_vram_gb || 0) + " GB"],
];
if (META.qa_scores && META.qa_scores.first_line) {
  pills.push(["F1", (META.qa_scores.first_line.f1 * 100).toFixed(1) + "%"]);
  pills.push(["Full Rec", (META.qa_scores.full_text.recall * 100).toFixed(1) + "%"]);
}
document.getElementById("hdr-pills").innerHTML = pills.map(([k,v]) => `<span class="pill">${k}: <b>${esc(v)}</b></span>`).join("");
const em = META.extra_meta || {};
document.getElementById("hdr-right").textContent =
  (em.dataset ? `${em.dataset} sid=${em.sid} B=${em.budget_target} arm=${em.arm}` : `mode=${em.mode || "single"}`) +
  ` | ${META.timing.total_sec}s`;

// Color maps
function seqColor(t) {
  t = Math.max(0, Math.min(1, t));
  // Dark blue -> cyan -> yellow -> red
  const r = Math.round(t < 0.5 ? 20 + t * 2 * 60 : 80 + (t - 0.5) * 2 * 175);
  const g = Math.round(t < 0.5 ? 35 + t * 2 * 165 : 200 - (t - 0.5) * 2 * 140);
  const b = Math.round(t < 0.5 ? 95 + t * 2 * 125 : 220 - (t - 0.5) * 2 * 185);
  return `rgb(${r},${g},${b})`;
}
function divColor(v, maxAbs) {
  const t = Math.max(-1, Math.min(1, v / (maxAbs || 1e-6)));
  if (t >= 0) {
    const r = Math.round(28 + t * 35);
    const g = Math.round(34 + t * 186);
    const b = Math.round(48 + t * 105);
    return `rgb(${r},${g},${b})`;
  } else {
    const u = -t;
    const r = Math.round(28 + u * 225);
    const g = Math.round(34 + u * 50);
    const b = Math.round(48 + u * 65);
    return `rgb(${r},${g},${b})`;
  }
}

function renderRibbon() {
  const mode = document.getElementById("ribbon-metric").value;
  const box = document.getElementById("token-ribbon");
  const vals = STEPS.map(s => {
    if (mode === "surprisal") return s.surprisal_bits;
    if (mode === "entropy") return s.entropy_bits;
    if (mode === "eos_prob") return (s.watch.eos ? s.watch.eos.prob : 0);
    if (mode === "evid_attn") return meanZone(s, "evidence");
    if (mode === "sys_attn") return meanZone(s, "system");
    if (mode === "tail_attn") return meanZone(s, "tail_instr");
    return 0;
  });
  const vmax = Math.max(...vals, 1e-4);
  box.innerHTML = "";
  STEPS.forEach((s, i) => {
    const span = document.createElement("span");
    span.className = "tok" + (i === selectedStep ? " active" : "");
    const norm = (mode === "eos_prob") ? vals[i] : (vals[i] / vmax);
    span.style.background = seqColor(norm * 0.85);
    span.style.color = norm > 0.55 ? "#0b0d12" : "#f2f5ff";
    span.textContent = fmtTok(s.text);
    span.title = `step ${i} | tok=${JSON.stringify(s.text)} | p=${s.prob} | H=${s.entropy_bits}b | EOS_p=${s.watch.eos ? s.watch.eos.prob : 0}`;
    span.onclick = () => { selectedStep = i; renderAll(); };
    box.appendChild(span);
  });
  document.getElementById("output-summary").innerHTML =
    `<b>Gold:</b> ${esc((META.gold_answers || []).join(" | ") || "(none)")} &nbsp;|&nbsp; <b>Output:</b> <span class="mono">${esc(META.raw_output_text)}</span>`;
}

function getHeatmapMatrix(metric) {
  const isLPlus1 = metric.startsWith("lens_") || metric === "resid_norm";
  const rows = isLPlus1 ? (L + 1) : L;
  const cols = STEPS.length;
  const mat = [];
  let isDiv = metric.startsWith("dla_") || metric === "attn_mlp_cos";
  let vmin = Infinity, vmax = -Infinity;

  for (let r = 0; r < rows; r++) {
    const row = [];
    for (let c = 0; c < cols; c++) {
      const s = STEPS[c];
      let v = 0;
      if (metric === "lens_chosen_prob") v = s.logit_lens.chosen_prob[r];
      else if (metric === "lens_eos_prob") v = s.logit_lens.eos_prob[r];
      else if (metric === "lens_entropy") v = s.logit_lens.entropy_bits[r];
      else if (metric === "dla_attn_chosen") v = s.dla.attn_chosen[r];
      else if (metric === "dla_mlp_chosen") v = s.dla.mlp_chosen[r];
      else if (metric === "dla_attn_margin") v = (s.dla.attn_margin || [])[r] || 0;
      else if (metric === "dla_mlp_margin") v = (s.dla.mlp_margin || [])[r] || 0;
      else if (metric === "dla_attn_gold") v = (s.dla.attn_gold || [])[r] || 0;
      else if (metric === "dla_mlp_gold") v = (s.dla.mlp_gold || [])[r] || 0;
      else if (metric === "dla_attn_boiler") v = (s.dla.attn_boiler || [])[r] || 0;
      else if (metric === "dla_mlp_boiler") v = (s.dla.mlp_boiler || [])[r] || 0;
      else if (metric === "dla_mlp_boiler_vs_gold") v = (s.dla.mlp_boiler_vs_gold || [])[r] || 0;
      else if (metric === "dla_attn_eos") v = s.dla.attn_eos[r];
      else if (metric === "dla_mlp_eos") v = s.dla.mlp_eos[r];
      else if (metric === "attn_mlp_cos") v = (s.geometry.attn_mlp_cos || [])[r] || 0;
      else if (metric.startsWith("attn_")) v = s.attention.layer_zone_mass[r][metric.slice(5)] || 0;
      else if (metric === "resid_norm") v = s.geometry.resid_norm[r];
      else if (metric === "mlp_attn_ratio") v = s.geometry.mlp_norm[r] / Math.max(s.geometry.attn_norm[r], 1e-4);
      row.push(v);
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    mat.push(row);
  }
  const maxAbs = Math.max(Math.abs(vmin), Math.abs(vmax), 1e-6);
  return { mat, rows, cols, isDiv, vmin, vmax, maxAbs, isLPlus1 };
}

let lastHM = null;
function renderHeatmap() {
  const metric = document.getElementById("hm-metric").value;
  const hm = getHeatmapMatrix(metric);
  lastHM = { ...hm, metric };
  const canvas = document.getElementById("hm-canvas");
  const padL = 48, padT = 22, padR = 16, padB = 34;
  const cellW = Math.max(14, Math.min(34, Math.floor(1100 / Math.max(hm.cols, 1))));
  const cellH = 14;
  const W = padL + hm.cols * cellW + padR;
  const H = padT + hm.rows * cellH + padB;
  canvas.width = W;
  canvas.height = H;
  lastHM.geom = { padL, padT, cellW, cellH };

  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#0b0d12";
  ctx.fillRect(0, 0, W, H);
  ctx.font = "11px ui-monospace, monospace";

  for (let r = 0; r < hm.rows; r++) {
    const drawY = padT + (hm.rows - 1 - r) * cellH; // Layer 0 at bottom, final layer at top!
    ctx.fillStyle = "#8a95ad";
    ctx.textAlign = "right";
    const lbl = hm.isLPlus1 ? (r === 0 ? "Emb" : "L" + (r - 1)) : ("L" + r);
    if (r % 2 === 0 || r === hm.rows - 1) ctx.fillText(lbl, padL - 6, drawY + cellH - 3);

    for (let c = 0; c < hm.cols; c++) {
      const v = hm.mat[r][c];
      let fill;
      if (hm.isDiv) fill = divColor(v, hm.maxAbs);
      else {
        const lo = metric.endsWith("_prob") ? 0 : hm.vmin;
        const hi = metric.endsWith("_prob") ? 1 : hm.vmax;
        fill = seqColor((v - lo) / Math.max(hi - lo, 1e-6));
      }
      ctx.fillStyle = fill;
      ctx.fillRect(padL + c * cellW, drawY, cellW - 1, cellH - 1);
    }
  }

  // Highlight selected step & layer
  const selX = padL + selectedStep * cellW;
  ctx.strokeStyle = "rgba(255,255,255,0.85)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(selX, padT, cellW - 1, hm.rows * cellH);

  // X-axis token labels
  ctx.fillStyle = "#b8c2d8";
  ctx.textAlign = "center";
  for (let c = 0; c < hm.cols; c++) {
    const txt = fmtTok(STEPS[c].text).slice(0, 3);
    ctx.fillText(txt, padL + c * cellW + cellW / 2, padT + hm.rows * cellH + 14);
    if (c % 5 === 0) {
      ctx.fillStyle = "#69748c";
      ctx.fillText(String(c), padL + c * cellW + cellW / 2, padT + hm.rows * cellH + 27);
      ctx.fillStyle = "#b8c2d8";
    }
  }
}

document.getElementById("hm-canvas").addEventListener("mousemove", e => {
  if (!lastHM) return;
  const rect = e.target.getBoundingClientRect();
  const x = e.clientX - rect.left, y = e.clientY - rect.top;
  const { padL, padT, cellW, cellH } = lastHM.geom;
  const c = Math.floor((x - padL) / cellW);
  const rFromTop = Math.floor((y - padT) / cellH);
  const r = lastHM.rows - 1 - rFromTop;
  if (c >= 0 && c < lastHM.cols && r >= 0 && r < lastHM.rows) {
    const lbl = lastHM.isLPlus1 ? (r === 0 ? "Embed" : "Layer " + (r - 1)) : ("Layer " + r);
    const v = lastHM.mat[r][c];
    document.getElementById("hm-hover").innerHTML =
      `Step <b>${c}</b> (<span class="mono">${esc(fmtTok(STEPS[c].text))}</span>) &middot; <b>${lbl}</b> &middot; ${esc(lastHM.metric)} = <b>${v.toFixed(4)}</b>`;
  }
});

document.getElementById("hm-canvas").addEventListener("click", e => {
  if (!lastHM) return;
  const rect = e.target.getBoundingClientRect();
  const x = e.clientX - rect.left, y = e.clientY - rect.top;
  const { padL, padT, cellW, cellH } = lastHM.geom;
  const c = Math.floor((x - padL) / cellW);
  const rFromTop = Math.floor((y - padT) / cellH);
  const r = lastHM.rows - 1 - rFromTop;
  if (c >= 0 && c < lastHM.cols) selectedStep = c;
  if (r >= 0 && r < lastHM.rows) selectedLayer = Math.max(0, Math.min(L - 1, lastHM.isLPlus1 ? r - 1 : r));
  renderAll();
});

function tokenAtPos(pos) {
  if (pos < PROMPT_TOKS.length) return PROMPT_TOKS[pos];
  if (PROMPT_MAP[String(pos)]) return PROMPT_MAP[String(pos)];
  const gi = pos - META.prompt_tokens;
  if (gi >= 0 && gi < STEPS.length) return { pos, text: STEPS[gi].text, zone: "generated" };
  return { pos, text: "#" + pos, zone: "other" };
}

function renderDetail() {
  const s = STEPS[selectedStep];
  document.getElementById("detail-title").innerHTML =
    `3. Layer-by-Layer Logit Lens &amp; DLA &mdash; Step ${selectedStep}: <span class="mono" style="color:var(--accent)">${esc(fmtTok(s.text))}</span>`;

  const eosW = s.watch.eos || { prob: 0, rank: -1 };
  const ts = s.takeover_summary || null;
  const kpis = [
    ["Chosen Prob", (s.prob * 100).toFixed(2) + "%"],
    ["Entropy", s.entropy_bits.toFixed(2) + " b"],
    ["EOS Prob / Rank", (eosW.prob * 100).toFixed(2) + "% / #" + eosW.rank],
    ["Evid Attn", (meanZone(s, "evidence") * 100).toFixed(1) + "%"],
    ["Sys Attn", (meanZone(s, "system") * 100).toFixed(1) + "%"],
  ];
  if (ts) {
    kpis.push(["MLP Takeover", (ts.mlp_takeover_index >= 0 ? "+" : "") + ts.mlp_takeover_index.toFixed(2)]);
    kpis.push(["Attn→Gold", (ts.sum_attn_gold >= 0 ? "+" : "") + ts.sum_attn_gold.toFixed(1)]);
    kpis.push(["MLP→Boiler", (ts.sum_mlp_boiler >= 0 ? "+" : "") + ts.sum_mlp_boiler.toFixed(1)]);
    kpis.push(["Attn·MLP Cos", ts.mean_attn_mlp_cos.toFixed(3)]);
  }
  document.getElementById("step-kpis").innerHTML =
    kpis.map(([k,v]) => `<div class="kv"><div class="k">${k}</div><div class="v">${esc(v)}</div></div>`).join("");

  // Layer table (0..L)
  const tbody = document.getElementById("layer-tbody");
  let rowsHtml = "";
  for (let i = 0; i <= L; i++) {
    const isEmb = i === 0;
    const li = i - 1;
    const trStyle = (!isEmb && li === selectedLayer) ? ' style="background:#232b40;"' : "";
    const top1 = `${fmtTok(s.logit_lens.top1_text[i])} (${(s.logit_lens.top1_prob[i]*100).toFixed(0)}%)`;
    const chStr = `${(s.logit_lens.chosen_prob[i]*100).toFixed(1)}% / #${s.logit_lens.chosen_rank[i]}`;
    const eosStr = `${(s.logit_lens.eos_prob[i]*100).toFixed(1)}%`;

    let dAC = "—", dMC = "—", dAE = "—", dME = "—", topAtt = "—";
    if (!isEmb) {
      const fmtD = v => `<span class="${v >= 0 ? 'pos-val' : 'neg-val'}">${v >= 0 ? '+' : ''}${v.toFixed(2)}</span>`;
      dAC = fmtD(s.dla.attn_chosen[li]);
      dMC = fmtD(s.dla.mlp_chosen[li]);
      dAE = fmtD(s.dla.attn_eos[li]);
      dME = fmtD(s.dla.mlp_eos[li]);
      const tt = s.attention.layer_top_tokens[li];
      if (tt && tt.length) {
        const tk = tokenAtPos(tt[0][0]);
        topAtt = `<span class="z-badge z-${tk.zone}">${tk.zone}</span> <span class="mono">${esc(fmtTok(tk.text))}</span> (${(tt[0][1]*100).toFixed(0)}%)`;
      }
    } else {
      dAC = `<span class="muted">emb:${s.dla.embed_chosen_eos[0].toFixed(2)}</span>`;
      dAE = `<span class="muted">emb:${s.dla.embed_chosen_eos[1].toFixed(2)}</span>`;
    }
    rowsHtml += `<tr${trStyle} onclick="${isEmb ? '' : `selectedLayer=${li};renderAll();`}" style="cursor:pointer;">
      <td class="mono">${isEmb ? "Emb" : "L" + li}</td>
      <td class="mono">${esc(top1)}</td>
      <td class="mono">${chStr}</td>
      <td class="mono">${eosStr}</td>
      <td class="mono">${dAC}</td>
      <td class="mono">${dMC}</td>
      <td class="mono">${dAE}</td>
      <td class="mono">${dME}</td>
      <td>${topAtt}</td>
    </tr>`;
  }
  tbody.innerHTML = rowsHtml;

  // Top-10 next tokens
  document.getElementById("topk-tbody").innerHTML = s.top_k.slice(0, 10).map(t => `<tr>
    <td class="mono">${esc(fmtTok(t.text))}</td>
    <td class="mono">${(t.prob*100).toFixed(2)}%</td>
    <td><div class="bar-bg"><div class="bar-fg" style="width:${(t.prob*100).toFixed(1)}%"></div></div></td>
    <td class="mono muted">${t.logit.toFixed(2)}</td>
  </tr>`).join("");

  // Key-zone top heads
  const heads = s.attention.key_zone_top_heads || {};
  const zLines = Object.entries(heads).map(([z, arr]) =>
    `<div style="margin-bottom:5px;"><span class="z-badge z-${z}">${z}</span> ` +
    arr.map(([ly, hd, w]) => `L${ly}H${hd}:${(w*100).toFixed(1)}%`).join(" &nbsp; ") + `</div>`
  );
  document.getElementById("top-heads-box").innerHTML = zLines.join("") || '<span class="muted">(none)</span>';

  // Top attended tokens at selectedLayer
  document.getElementById("attn-tok-hd").textContent = `Top Attended Tokens at Layer L${selectedLayer} (Step ${selectedStep})`;
  const topAtts = s.attention.layer_top_tokens[selectedLayer] || [];
  document.getElementById("attn-tok-box").innerHTML = topAtts.map(([p, w]) => {
    const tk = tokenAtPos(p);
    return `<div style="margin-bottom:4px;">
      <span class="mono muted">#${p}</span>
      <span class="z-badge z-${tk.zone}">${tk.zone}</span>
      <span class="mono" style="background:#10131b;padding:1px 5px;border-radius:4px;">${esc(fmtTok(tk.text))}</span>
      <b class="mono">${(w*100).toFixed(2)}%</b>
    </div>`;
  }).join("");
}

function renderAll() {
  renderRibbon();
  renderHeatmap();
  renderDetail();
}

document.getElementById("ribbon-metric").addEventListener("change", renderRibbon);
document.getElementById("hm-metric").addEventListener("change", renderHeatmap);
renderAll();
</script>
</body>
</html>
"""


def build_viewer_html(trace_dir: str | Path, out_html: str | Path | None = None) -> Path:
    tdir = Path(trace_dir)
    meta = json.loads((tdir / "meta.json").read_text(encoding="utf-8"))

    steps: list[dict[str, Any]] = []
    with (tdir / "steps.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                # Strip bulky per-layer top-k arrays & neuron lists from inline HTML payload to keep viewer snappy
                if "logit_lens" in rec and "topk_per_layer" in rec["logit_lens"]:
                    rec["logit_lens"] = {k: v for k, v in rec["logit_lens"].items() if k != "topk_per_layer"}
                rec.pop("mlp_neurons", None)
                steps.append(rec)

    prompt_tokens: list[dict[str, Any]] = []
    pf_path = tdir / "prefill_tokens.jsonl"
    if pf_path.exists():
        with pf_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    prompt_tokens.append({"pos": r["pos"], "text": r["text"], "zone": r["zone"]})

    prompt_map = {str(k): v for k, v in meta.get("attended_prompt_lookup", {}).items()}
    payload = {
        "meta": meta,
        "steps": steps,
        "prompt_tokens": prompt_tokens,
        "prompt_map": prompt_map,
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__TITLE__", tdir.name).replace("__DATA_JSON__", data_json)

    dst = Path(out_html) if out_html else (tdir / "trace_viewer.html")
    dst.write_text(html, encoding="utf-8")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="Build standalone interactive HTML microscope from TET trace dir")
    ap.add_argument("target", help="Single trace directory or root directory with --recursive")
    ap.add_argument("--recursive", action="store_true", help="Build viewer for every subdir containing meta.json")
    args = ap.parse_args()

    root = Path(args.target)
    if args.recursive:
        dirs = sorted({p.parent for p in root.rglob("meta.json")})
        for d in dirs:
            out = build_viewer_html(d)
            print(f"[OK] {out}", flush=True)
    else:
        out = build_viewer_html(root)
        print(f"[OK] {out}", flush=True)


if __name__ == "__main__":
    main()
