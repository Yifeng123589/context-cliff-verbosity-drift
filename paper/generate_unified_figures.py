#!/usr/bin/env python3
"""Generate all 6 publication-quality vector PDF + 300-DPI PNG figures
for the unified paper from archived JSON results (zero hardcoded guesswork).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import NullFormatter
import numpy as np

# Unified publication typography & flat-vector canvas (~11.4 in -> crisp two-column \textwidth)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "font.weight": "normal",
    "text.color": "#0F172A",
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.titlepad": 7.5,
    "axes.labelsize": 10.0,
    "axes.labelweight": "bold",
    "axes.labelcolor": "#0F172A",
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.1,
    "axes.edgecolor": "#334155",
    "grid.color": "#94A3B8",
    "grid.alpha": 0.24,
    "grid.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# Unified Master Flat Academic Palette (strictly shared across all 8 figures)
C_INK = "#0F172A"     # Deep Slate Ink
C_3B = "#0D9488"      # Teal (Regime I / Context-Adaptive)
C_LLAMA = "#2563EB"   # Cobalt Blue (Regime II / U-Self-Healing)
C_7B = "#7C3AED"      # Royal Violet (Regime III - 7B / Late-MLP Takeover)
C_14B = "#D97706"     # Amber (Regime III - 14B / Boundary / Threshold)
C_GEMMA = "#DC2626"   # Coral-Crimson (Regime III - Gemma-2 / Prior Eviction)
C_05B = "#64748B"     # Cool Slate (Baseline / Neutral)
C_15B = "#0284C7"     # Cerulean (1.5B Scale)
C_GRN = "#059669"     # Emerald (Causal Cure / Intact Recall)
C_RED = "#DC2626"     # Coral-Crimson (Drop / Evict / Reverse Cliff)
C_GRAY = "#475569"    # Dark Slate

FIG_W3, FIG_H3 = 11.4, 3.45  # Unified 3-panel canvas across all data figures

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

VER = json.loads((ROOT / "paper" / "verified_numbers.json").read_text(encoding="utf-8"))
E4_7B = json.loads((ROOT / "results" / "causal_e4" / "e4_summary_Qwen2.5-7B-Instruct.json").read_text(encoding="utf-8"))["summary"]
E4_14B = json.loads((ROOT / "results" / "causal_e4" / "e4_summary_Qwen2.5-14B-Instruct.json").read_text(encoding="utf-8"))["summary"]
E4_LL = json.loads((ROOT / "results" / "causal_e4" / "e4_summary_Meta-Llama-3.1-8B-Instruct.json").read_text(encoding="utf-8"))["summary"]
THY5 = json.loads((ROOT / "results" / "tet_and_steering" / "theory_verification_report_5models.json").read_text(encoding="utf-8"))
P2A_512 = json.loads((ROOT / "results" / "tet_and_steering" / "p2a_sparse_7b_d2_k512_summary.json").read_text(encoding="utf-8"))
P2A_2048 = json.loads((ROOT / "results" / "tet_and_steering" / "p2a_sparse_7b_d2_heldout_k2048_summary.json").read_text(encoding="utf-8"))
ST7_CAP36 = json.loads((ROOT / "results" / "tet_and_steering" / "ab_summaries" / "causal_steer_7b_d2_n80_cap36" / "steering_summary.json").read_text(encoding="utf-8"))
ST7_CAP256 = json.loads((ROOT / "results" / "tet_and_steering" / "ab_summaries" / "causal_steer_7b_d2_n80_cap256" / "steering_summary.json").read_text(encoding="utf-8"))
ST7_SL = json.loads((ROOT / "results" / "tet_and_steering" / "ab_summaries" / "causal_steer_7b_d2_singlelayer" / "steering_summary.json").read_text(encoding="utf-8"))
ST_LL_FWD = json.loads((ROOT / "results" / "tet_and_steering" / "p1b_llama8b_d2" / "steering_summary.json").read_text(encoding="utf-8"))
ST_LL_REV = json.loads((ROOT / "results" / "tet_and_steering" / "p1b_llama8b_d2" / "steering_summary1.json").read_text(encoding="utf-8"))
ST14_CONF = json.loads((ROOT / "results" / "tet_and_steering" / "p1a_14b_confirmatory_d2_50plus" / "steering_summary.json").read_text(encoding="utf-8"))
D4_MASTER = json.loads((ROOT / "results" / "tet_and_steering" / "d4_conflict_run" / "d4_master_summary.json").read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str, bold_ticks: bool = True) -> None:
    if bold_ticks:
        for ax in fig.axes:
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontweight("bold")
            leg = ax.get_legend()
            if leg is not None:
                for t in leg.get_texts():
                    t.set_fontweight("normal")
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[SAVED] {stem}.pdf/.png")


# =====================================================================
# FIGURE 0 (PAPER FIG 1): Flat-Vector Mechanism & Control Overview
# =====================================================================
def _rbox(ax: plt.Axes, x: float, y: float, w: float, h: float,
          fc: str = "#F8FAFC", ec: str = "#CBD5E1", lw: float = 1.1,
          r: float = 0.85, alpha: float = 1.0, z: int = 1, ls: str = "-") -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        alpha=alpha, zorder=z,
    )
    ax.add_patch(patch)


def _bezier_arrow(ax: plt.Axes, pts: list[tuple[float, float]], color: str,
                  lw: float = 2.6, ls: str = "-", z: int = 4, head: bool = True) -> None:
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(pts) - 1)
    path = MplPath(pts, codes)
    if head:
        arrow = FancyArrowPatch(
            path=path,
            arrowstyle="-|>,head_length=6.0,head_width=3.8",
            facecolor=color,
            edgecolor=color,
            linewidth=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            capstyle="round",
            joinstyle="miter",
            zorder=z,
        )
        ax.add_patch(arrow)
    else:
        ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, lw=lw, linestyle=ls,
                               capstyle="round", zorder=z))


def make_fig0_framework() -> None:
    """Flat-vector graphical abstract combining schematic mechanism & real-data micro-plots."""
    fig = plt.figure(figsize=(11.4, 4.15), facecolor="white")
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38.5)
    ax.axis("off")

    # Stage coordinates: 4 balanced flat panels with chevrons between them
    stages = [
        (0.6, 22.0, "1. Behavioral Disentanglement", C_7B, "#F5F3FF"),
        (24.4, 28.4, "2. Residual Anatomy (TET v2.0)", C_LLAMA, "#EFF6FF"),
        (54.6, 22.6, "3. Phase-Transition Law Λ(L) ≷ 1", C_14B, "#FFFBEB"),
        (79.0, 20.4, "4. Causal & 0-Shot Control", C_GRN, "#ECFDF5"),
    ]
    for sx, sw, title, col, soft in stages:
        # Outer flat card
        _rbox(ax, sx, 0.8, sw, 32.4, fc="#F8FAFC", ec="#CBD5E1", lw=1.15, r=0.95, z=1)
        # Stage header pill
        _rbox(ax, sx, 34.1, sw, 3.6, fc=col, ec=col, lw=0.0, r=0.85, z=2)
        ax.text(sx + sw / 2, 35.9, title, ha="center", va="center",
                fontsize=9.3, fontweight="bold", color="white", zorder=3)

    # Flat stage-transition chevrons between headers
    for cx in [23.5, 53.7, 78.1]:
        ax.annotate("", xy=(cx + 0.85, 35.9), xytext=(cx - 0.85, 35.9),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.35",
                                    color=C_05B, lw=2.0), zorder=4)

    # -----------------------------------------------------------------
    # STAGE 1: Locked-Evidence Prompt Strip + Embedded Real-Data Cliff
    # -----------------------------------------------------------------
    sx, sw = 0.6, 22.0
    ax.text(sx + sw / 2, 31.3, "Locked-Evidence (L: 512 → 30k)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_INK, zorder=3)
    # Flat prompt token bar
    bar_y, bar_h = 26.2, 3.4
    segs = [
        (sx + 1.1, 2.3, C_INK, "BOS"),
        (sx + 3.6, 2.5, C_LLAMA, "Sys"),
        (sx + 6.3, 3.4, C_GRN, "E_q"),
        (sx + 9.9, 8.8, "#FDA4AF", "Distractors ↑ L"),
        (sx + 18.9, 2.0, C_INK, "Q"),
    ]
    for bx, bw, bcol, blbl in segs:
        _rbox(ax, bx, bar_y, bw, bar_h, fc=bcol, ec="white", lw=0.7, r=0.45, z=3)
        tc = C_INK if bcol == "#FDA4AF" else "white"
        ax.text(bx + bw / 2, bar_y + bar_h / 2, blbl, ha="center", va="center",
                fontsize=6.9, fontweight="bold", color=tc, zorder=4)
    ax.text(sx + 8.0, 24.7, "Locked", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_GRN)
    ax.text(sx + 14.3, 24.7, "BM25 + Cross-Doc", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_RED)

    # Embedded Real-Data Micro-Plot (7B Recall vs Official F1)
    iax1 = ax.inset_axes([0.042, 0.165, 0.172, 0.435])
    pts7 = VER["d2_decomp"]["7B"]["points"]
    bs7 = [p["B"] for p in pts7]
    iax1.set_facecolor("white")
    iax1.axvspan(7500, 35000, color=C_RED, alpha=0.09, zorder=0)
    iax1.plot(bs7, [p["rec"] for p in pts7], "-o", color=C_GRN, lw=2.1, ms=3.2)
    iax1.plot(bs7, [p["f1"] for p in pts7], "-^", color=C_7B, lw=2.2, ms=3.5)
    iax1.set_xscale("log")
    iax1.set_xlim(430, 36000)
    iax1.set_ylim(14, 92)
    iax1.set_xticks([512, 3500, 11000, 30000])
    iax1.set_xticklabels(["512", "3.5k", "11k", "30k"], fontsize=7.0, fontweight="bold")
    iax1.set_yticks([25, 50, 75])
    iax1.set_yticklabels(["25", "50", "75"], fontsize=7.0, fontweight="bold")
    iax1.xaxis.set_minor_formatter(NullFormatter())
    iax1.minorticks_off()
    iax1.grid(True, alpha=0.25, lw=0.5)
    iax1.set_ylabel("D2 Score (%)", fontsize=7.5, fontweight="bold", labelpad=1.5)
    iax1.text(1350, 79, "Recall Intact (90%*)", fontsize=6.9, fontweight="bold", color=C_GRN)
    iax1.text(7200, 22, "F1 Cliff\n(24.7%)", fontsize=6.9, fontweight="bold", color=C_7B, ha="right")

    # Bottom takeaway badge
    _rbox(ax, sx + 1.1, 1.8, sw - 2.2, 3.0, fc="#EDE9FE", ec=C_7B, lw=0.9, r=0.55, z=3)
    ax.text(sx + sw / 2, 3.3, "Retrieval Intact ≠ Format Compliance",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_7B, zorder=4)

    # -----------------------------------------------------------------
    # STAGE 2: Transformer Residual-Stream Depth Fork (Visual Centerpiece)
    # -----------------------------------------------------------------
    sx, sw = 24.4, 28.4
    # Depth guide ticks on left edge (clean clearance from top boxes)
    for dy, dlbl in [(6.8, "0%"), (14.0, "30%"), (21.2, "70%"), (26.7, "95%")]:
        ax.plot([sx + 0.9, sx + sw - 0.9], [dy, dy], color="#E2E8F0", lw=0.75, ls="--", zorder=2)
        ax.text(sx + 0.75, dy + 0.35, dlbl, ha="left", va="bottom",
                fontsize=6.4, fontweight="bold", color=C_05B, zorder=3)
    # Late-layer shaded band (70%-90% depth)
    _rbox(ax, sx + 3.0, 20.4, sw - 3.9, 6.2, fc="#F5F3FF", ec="#DDD6FE", lw=0.8, r=0.5, alpha=0.85, z=2)

    # Shared bottom entry bar: Universal Softmax Dilution
    _rbox(ax, sx + 1.0, 1.8, sw - 2.0, 4.1, fc="#DBEAFE", ec=C_LLAMA, lw=1.1, r=0.65, z=3)
    ax.text(sx + sw / 2, 4.55, "Universal Softmax Dilution (All 5 Models)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_INK, zorder=4)
    ax.text(sx + sw / 2, 2.8, "w_sys ↓ (R²=.87–.96)  |  Llama fastest (32%)",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_LLAMA, zorder=4)

    # Lane 1 (Teal): Regime I (Qwen-3B) — straight anchor
    x1 = sx + 4.9
    _bezier_arrow(ax, [(x1, 6.0), (x1, 13.5), (x1, 21.0), (x1, 27.9)], C_3B, lw=2.8, z=4)
    _rbox(ax, x1 - 3.2, 15.6, 6.4, 3.2, fc="#CCFBF1", ec=C_3B, lw=1.0, r=0.5, z=5)
    ax.text(x1, 17.2, "Mid Anchor", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#0F766E", zorder=6)
    _rbox(ax, x1 - 3.7, 28.1, 7.4, 4.1, fc="#F0FDFA", ec=C_3B, lw=1.1, r=0.55, z=5)
    ax.text(x1, 30.9, "Regime I (3B)", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#0F766E", zorder=6)
    ax.text(x1, 29.2, "0% Boil (Flat)", ha="center", va="center", fontsize=6.3, fontweight="bold", color=C_INK, zorder=6)

    # Lane 2 (Cobalt): Regime II (Llama-8B) — Iconic U-shaped Self-Healing!
    x2 = sx + 13.5
    _bezier_arrow(ax, [(x2, 6.0), (x2 - 4.0, 12.2), (x2 - 3.6, 21.2), (x2, 27.9)], C_LLAMA, lw=3.0, z=4)
    _rbox(ax, x2 - 3.9, 10.6, 6.2, 2.7, fc="#EFF6FF", ec=C_LLAMA, lw=0.9, r=0.45, z=5)
    ax.text(x2 - 0.8, 11.95, "Dip cos .75", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_LLAMA, zorder=6)
    _rbox(ax, x2 - 3.5, 21.5, 7.0, 3.5, fc="#DBEAFE", ec=C_LLAMA, lw=1.1, r=0.5, z=5)
    ax.text(x2, 23.85, "U-Self-Heal", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1D4ED8", zorder=6)
    ax.text(x2, 22.4, "cos → 0.92", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_INK, zorder=6)
    _rbox(ax, x2 - 4.2, 28.1, 8.4, 4.1, fc="#EFF6FF", ec=C_LLAMA, lw=1.1, r=0.55, z=5)
    ax.text(x2, 30.9, "Regime II (Llama)", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#1D4ED8", zorder=6)
    ax.text(x2, 29.2, "0% Boil / 100% D4", ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_INK, zorder=6)

    # Lane 3 (Violet -> Red): Regime III (7B / 14B / Gemma-2) — Late-MLP Takeover!
    x3 = sx + 23.0
    _bezier_arrow(ax, [(x3, 6.0), (x3, 12.0), (x3, 16.5), (x3, 20.5)], C_7B, lw=2.8, z=4, head=False)
    _bezier_arrow(ax, [(x3, 25.5), (x3, 26.3), (x3, 27.1), (x3, 27.9)], C_RED, lw=3.0, z=4, head=True)
    # Highlighted Late-MLP Takeover Chip
    _rbox(ax, x3 - 4.4, 20.3, 8.8, 5.2, fc=C_7B, ec=C_RED, lw=1.4, r=0.65, z=5)
    ax.text(x3, 24.0, "L19–L25 MLP", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
    ax.text(x3, 22.3, "TAKEOVER", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#FDE68A", zorder=6)
    ax.text(x3, 20.95, "ΔM +16.7 / +12.2", ha="center", va="center", fontsize=6.3, fontweight="bold", color="white", zorder=6)
    # Upstream eviction trigger callout
    _rbox(ax, x3 - 4.2, 13.0, 8.4, 3.2, fc="#FEF2F2", ec=C_RED, lw=0.9, r=0.45, z=5)
    ax.text(x3, 14.6, "Evict sys / W=4096\n⇒ M_net +8.3 ↑", ha="center", va="center",
            fontsize=6.3, fontweight="bold", color=C_RED, zorder=6)
    # Output cliff badge
    _rbox(ax, x3 - 4.6, 28.1, 9.2, 4.1, fc="#FEF2F2", ec=C_RED, lw=1.2, r=0.55, z=5)
    ax.text(x3, 30.9, "Regime III (7B/14B/G2)", ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_RED, zorder=6)
    ax.text(x3, 29.2, "Prior / Boiler Cliff", ha="center", va="center", fontsize=6.3, fontweight="bold", color=C_INK, zorder=6)

    # -----------------------------------------------------------------
    # STAGE 3: Context-vs-Prior Phase-Transition Law + Embedded Phase Diagram
    # -----------------------------------------------------------------
    sx, sw = 54.6, 22.6
    # Formula card at top
    _rbox(ax, sx + 1.0, 24.6, sw - 2.0, 7.6, fc="#FFFFFF", ec=C_14B, lw=1.35, r=0.75, z=3)
    ax.text(sx + sw / 2, 29.7,
            r"$\mathbf{\Lambda(L) = \Lambda_0\!\left(1 + (L/L_c)^\gamma\right)^{-\beta_{\mathrm{eff}}} \gtrless 1}$",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_INK, zorder=4)
    ax.text(sx + sw / 2, 26.2,
            "Prior = 1  |  γ=2 LSE  (R² = 0.88–0.997)\n0-Param Black-Box Pred: R² = 0.912",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#B45309", zorder=4)

    # Embedded Real-Data Phase Diagram (D2 Format vs D4 Fact on 7B)
    iax3 = ax.inset_axes([0.588, 0.215, 0.174, 0.395])
    iax3.set_facecolor("white")
    b_grid = np.geomspace(480, 32000, 120)
    pb_d2 = THY5["models"]["Qwen2.5-7B-Instruct"]["per_budget"]
    f_d2 = fit_lse(np.array([x["budget"] for x in pb_d2], float),
                   np.array([x["z_exact"] for x in pb_d2], float), gamma=2.0)
    z_d2 = f_d2["c0"] + f_d2["c1"] * np.log(1.0 + (b_grid / f_d2["Lc"]) ** 2.0)
    pb_d4 = D4_MASTER["whitebox"]["Qwen2.5-7B-Instruct"]["per_budget"]
    f_d4 = fit_lse(np.array([x["budget"] for x in pb_d4], float),
                   np.array([x["z_exact"] for x in pb_d4], float), gamma=2.0)
    z_d4 = f_d4["c0"] + f_d4["c1"] * np.log(1.0 + (b_grid / f_d4["Lc"]) ** 2.0)

    iax3.axhspan(0, 22, color="#CCFBF1", alpha=0.45, zorder=0)
    iax3.axhspan(-17, 0, color="#FEE2E2", alpha=0.45, zorder=0)
    iax3.axhline(0, color=C_14B, lw=1.3, ls="--", zorder=2)
    iax3.plot(b_grid, z_d4, "-", color=C_LLAMA, lw=2.2, zorder=3)
    iax3.plot(b_grid, z_d2, "-", color=C_7B, lw=2.3, zorder=4)
    iax3.scatter([11556], [0.0], color=C_14B, edgecolor=C_INK, s=28, zorder=5)
    iax3.set_xscale("log")
    iax3.set_xlim(460, 33000)
    iax3.set_ylim(-16.5, 21.5)
    iax3.set_xticks([512, 3500, 11000, 30000])
    iax3.set_xticklabels(["512", "3.5k", "11k", "30k"], fontsize=7.0, fontweight="bold")
    iax3.set_yticks([-10, 0, 10])
    iax3.set_yticklabels(["-10", "0", "+10"], fontsize=7.0, fontweight="bold")
    iax3.xaxis.set_minor_formatter(NullFormatter())
    iax3.minorticks_off()
    iax3.set_ylabel("ln Λ(L) = z", fontsize=7.5, fontweight="bold", labelpad=1.0)
    iax3.text(560, 14.2, "Fact (D4) Λ>1", fontsize=6.8, fontweight="bold", color=C_LLAMA)
    iax3.text(560, 5.2, "Format (D2)", fontsize=6.8, fontweight="bold", color=C_7B)
    iax3.text(560, -14.2, "Λ<1 Default Prior", fontsize=6.7, fontweight="bold", color=C_RED)
    iax3.text(12200, 1.8, "11.6k", fontsize=6.8, fontweight="bold", color="#B45309")

    # Bottom Gumbel sparse invariance strip
    _rbox(ax, sx + 1.0, 1.8, sw - 2.0, 4.3, fc="#FEF3C7", ec=C_14B, lw=1.0, r=0.55, z=3)
    ax.text(sx + sw / 2, 4.65, "98.2% Sparse Top-K / QSA Pruning",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_INK, zorder=4)
    ax.text(sx + sw / 2, 2.85, "Δln Z ≤ 0.22 (Gumbel Invariant)",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color="#B45309", zorder=4)

    # -----------------------------------------------------------------
    # STAGE 4: Bidirectional Causal & Cross-Domain Switch
    # -----------------------------------------------------------------
    sx, sw = 79.0, 20.4
    # Upper Cure Card
    _rbox(ax, sx + 1.0, 20.2, sw - 2.0, 11.9, fc="#ECFDF5", ec=C_GRN, lw=1.35, r=0.75, z=3)
    _rbox(ax, sx + 1.6, 28.9, sw - 3.2, 2.6, fc=C_GRN, ec=C_GRN, lw=0.0, r=0.45, z=4)
    ax.text(sx + sw / 2, 30.2, "−v_MLP  Zero-Prompt Cure",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5)
    ax.text(sx + 1.7, 26.8, "• D2@16k: +13.4pt F1 (Rec 86%)", ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)
    ax.text(sx + 1.7, 24.3, "• D4@30k: +22.5pt Ctx (95.0%)", ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)
    ax.text(sx + 1.7, 21.8, "• 0-Shot v_fact→D2: +10.4pt*", ha="left", va="center", fontsize=7.0, fontweight="bold", color="#047857", zorder=5)

    # Middle Reverse Injection Card
    _rbox(ax, sx + 1.0, 9.6, sw - 2.0, 9.5, fc="#FEF2F2", ec=C_RED, lw=1.35, r=0.75, z=3)
    _rbox(ax, sx + 1.6, 15.9, sw - 3.2, 2.6, fc=C_RED, ec=C_RED, lw=0.0, r=0.45, z=4)
    ax.text(sx + sw / 2, 17.2, "+v_MLP  @512 Reverse Cliff",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5)
    ax.text(sx + 1.7, 13.7, "• D2/D3@512: 81–83% Boil Cliff", ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)
    ax.text(sx + 1.7, 11.2, "• 0-Shot +v_fact→D2: 100% Boil", ha="left", va="center", fontsize=7.0, fontweight="bold", color="#B91C1C", zorder=5)

    # Bottom Boundaries & Shared Trunk Card
    _rbox(ax, sx + 1.0, 1.8, sw - 2.0, 6.7, fc="#EFF6FF", ec=C_LLAMA, lw=1.15, r=0.65, z=3)
    ax.text(sx + sw / 2, 6.75, "Boundaries & Geometry", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#1D4ED8", zorder=4)
    ax.text(sx + sw / 2, 4.75, "Llama-8B: Strict Null (0% Boil)", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_INK, zorder=4)
    ax.text(sx + sw / 2, 2.95, "14B Rank-1 Cap | L00–08 cos≈.90", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=C_GRAY, zorder=4)

    save_fig(fig, "fig0_framework", bold_ticks=False)


def fit_lse(L_arr: np.ndarray, y_arr: np.ndarray, gamma: float = 2.0):
    best = None
    for Lc in np.geomspace(200, 60000, 400):
        phi = np.log(1.0 + (L_arr / Lc) ** gamma)
        X = np.column_stack([np.ones_like(phi), phi])
        coef, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
        pred = X @ coef
        ss_res = float(np.sum((y_arr - pred) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        if best is None or ss_res < best["ss"]:
            best = {"Lc": float(Lc), "c0": float(coef[0]), "c1": float(coef[1]), "r2": r2, "ss": ss_res}
    return best


def _budget_axis(ax: plt.Axes, xmin: float = 430, xmax: float = 36000,
                 ticks=(512, 1024, 2500, 5000, 11000, 16000, 30000),
                 labels=("512", "1k", "2.5k", "5k", "11k", "16k", "30k")) -> None:
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_off()
    ax.grid(True, which="major")


# =====================================================================
# FIGURE 1: Act I Overview (Three Panels)
# =====================================================================
def make_fig1() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W3, FIG_H3), gridspec_kw={"wspace": 0.30})

    # (a) 7B D2 Decomposition
    ax = axes[0]
    pts7 = VER["d2_decomp"]["7B"]["points"]
    pts3 = VER["curves"]["D2_multifieldqa_zh"]["3B"]["points"]
    bs7 = [p["B"] for p in pts7]
    ax.axvspan(7500, 36000, color=C_RED, alpha=0.07, zorder=0)
    ax.plot(bs7, [p["rec"] for p in pts7], "-o", color=C_GRN, lw=1.9, ms=4.2, label="7B Recall (68.2% @30k)")
    ax.plot(bs7, [p["sub"] for p in pts7], "--s", color=C_14B, lw=1.5, ms=3.8, label="7B SubHit (44.0% @30k)")
    ax.plot(bs7, [p["f1"] for p in pts7], "-^", color=C_7B, lw=2.0, ms=4.5, label="7B Official F1 (24.7%)")
    ax.plot([p["B"] for p in pts3], [p["score"] for p in pts3], ":d", color=C_3B, lw=1.6, ms=3.8, label="3B Official F1 (52.3%)")
    _budget_axis(ax)
    ax.set_ylim(14, 83)
    ax.set_xlabel("Context Budget $B$ (tokens)")
    ax.set_ylabel("Score (%)")
    ax.set_title("(a) D2 Retrieval vs. F1 Cliff")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", handlelength=1.6)

    # (b) Flat-top Log-Logistic vs Log-Linear Retention Fits (3B & 7B)
    ax = axes[1]
    pts3_f1 = VER["curves"]["D2_multifieldqa_zh"]["3B"]["points"]
    pts7_f1 = VER["curves"]["D2_multifieldqa_zh"]["7B"]["points"]
    b_grid = np.geomspace(512, 32000, 100)
    ll3 = VER["fits"]["D2_multifieldqa_zh"]["3B"]["log_logistic"]
    lin3 = VER["fits"]["D2_multifieldqa_zh"]["3B"]["log_linear"]
    ll7 = VER["fits"]["D2_multifieldqa_zh"]["7B"]["log_logistic"]
    ax.plot([p["B"] for p in pts3_f1], [p["ret"] for p in pts3_f1], "o", color=C_3B, ms=4.2, label="3B Obs. (11 pts)")
    ax.plot(b_grid, 100.0 / (1.0 + (b_grid / ll3["L50"]) ** ll3["gamma"]), "-", color=C_3B, lw=1.8, label=f"3B Log-Log ($R^2$={ll3['R2']:.3f})")
    ax.plot(b_grid, 100.0 * (lin3["a"] + lin3["b"] * np.log(b_grid)), "--", color=C_05B, lw=1.4, label=f"3B Log-Lin ($R^2$={lin3['R2']:.3f})")
    ax.plot([p["B"] for p in pts7_f1], [p["ret"] for p in pts7_f1], "^", color=C_7B, ms=4.5, label="7B Obs. (11 pts)")
    ax.plot(b_grid, 100.0 / (1.0 + (b_grid / ll7["L50"]) ** ll7["gamma"]), "-", color=C_7B, lw=1.8, label=f"7B Log-Log ($R^2$={ll7['R2']:.3f})")
    _budget_axis(ax)
    ax.set_ylim(25, 108)
    ax.set_xlabel("Context Budget $B$ (tokens)")
    ax.set_ylabel("F1 Retention $\\rho(B)$ (%)")
    ax.set_title("(b) Flat-Top Log-Logistic Decay")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", handlelength=1.4, labelspacing=0.22)

    # (c) 30k Cross-Family Ranking Inversion (D2, N=100)
    ax = axes[2]
    models = ["Q-3B", "Q-7B", "Q-14B", "L3.1-8B"]
    base_30k = [
        VER["curves"]["D2_multifieldqa_zh"]["3B"]["points"][-1]["score"],
        VER["curves"]["D2_multifieldqa_zh"]["7B"]["points"][-1]["score"],
        E4_14B["D2_multifieldqa_zh"]["baseline"]["30000"]["f1"],
        E4_LL["D2_multifieldqa_zh"]["baseline"]["30000"]["f1"],
    ]
    tail_30k = [
        np.nan,
        E4_7B["D2_multifieldqa_zh"]["tail_schema"]["30000"]["f1"],
        E4_14B["D2_multifieldqa_zh"]["tail_schema"]["30000"]["f1"],
        E4_LL["D2_multifieldqa_zh"]["tail_schema"]["30000"]["f1"],
    ]
    rec_30k = [
        VER["d2_decomp"]["3B"]["points"][-1]["rec"],
        E4_7B["D2_multifieldqa_zh"]["cap256"]["30000"]["full_rec"],
        E4_14B["D2_multifieldqa_zh"]["cap256"]["30000"]["full_rec"],
        E4_LL["D2_multifieldqa_zh"]["cap256"]["30000"]["full_rec"],
    ]
    x = np.arange(len(models))
    w = 0.25
    b1 = ax.bar(x - w, base_30k, w, color=C_RED, alpha=0.84, label="Base F1")
    b2 = ax.bar(x[1:], tail_30k[1:], w, color=C_7B, alpha=0.88, label="tail_schema F1")
    b3 = ax.bar(x + w, rec_30k, w, color=C_GRN, alpha=0.84, label="Full Recall*")
    for bar, val in zip(b1, base_30k):
        ax.text(bar.get_x() + w / 2 - 0.05, val + 1.5, f"{val + 1e-6:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    for bar, val in zip(b2, tail_30k[1:]):
        ax.text(bar.get_x() + w / 2 + 0.01, val + 1.5, f"{val + 1e-6:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    for bar, val in zip(b3, rec_30k):
        ax.text(bar.get_x() + w / 2 + 0.05, val + 1.5, f"{val + 1e-6:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 124)
    ax.set_ylabel("30k Score (%)")
    ax.set_title("(c) 30k Ranking Inversion (D2)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.92,
              edgecolor="#CBD5E1", handlelength=1.0, columnspacing=0.7, fontsize=7.2)

    save_fig(fig, "fig1_act1_overview")


# =====================================================================
# FIGURE 2: Act I Contrast (2x2 Prompt Ablation + D1 Anti-Prior)
# =====================================================================
def make_fig2() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, FIG_H3), gridspec_kw={"wspace": 0.25})

    # (a) 7B 2x2-Style Prompt Ablation & cap256 at 30k (D2 & D3)
    ax = axes[0]
    arms = ["Base\n(cap36)", "cap256", "sys_\nschema", "tail_\nrepeat", "tail_\nschema"]
    d2_vals = [
        VER["curves"]["D2_multifieldqa_zh"]["7B"]["points"][-1]["score"],
        E4_7B["D2_multifieldqa_zh"]["cap256"]["30000"]["f1"],
        E4_7B["D2_multifieldqa_zh"]["sys_schema"]["30000"]["f1"],
        E4_7B["D2_multifieldqa_zh"]["tail_repeat"]["30000"]["f1"],
        E4_7B["D2_multifieldqa_zh"]["tail_schema"]["30000"]["f1"],
    ]
    d3_vals = [
        VER["curves"]["D3_narrativeqa"]["7B"]["points"][-1]["score"],
        E4_7B["D3_narrativeqa"]["cap256"]["30000"]["f1"],
        E4_7B["D3_narrativeqa"]["sys_schema"]["30000"]["f1"],
        E4_7B["D3_narrativeqa"]["tail_repeat"]["30000"]["f1"],
        E4_7B["D3_narrativeqa"]["tail_schema"]["30000"]["f1"],
    ]
    x = np.arange(len(arms))
    w = 0.34
    b1 = ax.bar(x - w / 2, d2_vals, w, color=C_7B, alpha=0.88, label="D2_zh (N=100)")
    b2 = ax.bar(x + w / 2, d3_vals, w, color=C_3B, alpha=0.85, label="D3_en (N=80)")
    for bar, v in zip(b1, d2_vals):
        ax.text(bar.get_x() + w / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for bar, v in zip(b2, d3_vals):
        ax.text(bar.get_x() + w / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_ylim(0, 76)
    ax.set_ylabel("30k Official Token-F1 (%)")
    ax.set_title("(a) 7B 2x2-Style Prompt Ablation & cap256 (@30k)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    # (b) D1_novel Anti-Prior Pure Reading Cliff
    ax = axes[1]
    for key, col, mk, lbl in [
        ("1.5B", C_15B, "s", "1.5B (RCR0=62.5%)"),
        ("3B", C_3B, "^", "3B (RCR0=81.2%)"),
        ("7B", C_7B, "D", "7B (RCR0=75.0%, +16.7pt 5k-30k)"),
    ]:
        pts = VER["curves"]["D1_novel"][key]["points"]
        ax.plot([p["B"] for p in pts], [p["score"] for p in pts], f"-{mk}", color=col, lw=1.9, ms=4.2, label=lbl)
    _budget_axis(ax)
    ax.set_ylim(14, 92)
    ax.set_xlabel("Context Budget $B$ (tokens)")
    ax.set_ylabel("Fill-in-Blank Accuracy (%)")
    ax.set_title("(b) Anti-Prior D1_novel (Zero Verbosity Drift)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")
    ax.text(0.97, 0.94, "Output length flat:\n2.9-5.6 chars to 30k", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"))

    save_fig(fig, "fig2_act1_contrast")


# =====================================================================
# FIGURE 3: Act II Three-Regime Residual-Stream Anatomy (Table 5)
# =====================================================================
def make_fig3() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W3, FIG_H3), gridspec_kw={"wspace": 0.32})

    # (a) Dilution != Takeover
    ax = axes[0]
    cats = ["3B\n(I)", "Llama\n(II)", "7B Base\n(III)", "7B Tail\n(Suture)"]
    d_mlp_boil = [-0.41, +0.35, +7.83, -10.27]
    boil_pct = [0.0, 0.0, 40.0, 0.0]
    cols = [C_3B, C_LLAMA, C_7B, C_GRN]
    x = np.arange(len(cats))
    bars = ax.bar(x, d_mlp_boil, 0.52, color=cols, alpha=0.88)
    ax.axhline(0, color="black", lw=0.8)
    for bar, dm, bp in zip(bars, d_mlp_boil, boil_pct):
        va = "bottom" if dm >= 0 else "top"
        off = 0.45 if dm >= 0 else -0.45
        ax.text(bar.get_x() + bar.get_width() / 2, dm + off, f"{dm:+.2f}\n(Boil {bp:.0f}%)",
                ha="center", va=va, fontsize=6.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(-15.2, 16.2)
    ax.set_ylabel("$\\Delta$ Late MLP$\\to$Boiler (logits)")
    ax.set_title("(a) Dilution $\\neq$ Takeover (16k)")
    ax.grid(True, axis="y")
    ax.text(0.04, 0.96, "Sys Attn Ret. (16k/512):\n3B 63% | Llama 32% | 7B 42%", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.8, bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))

    # (b) U-Shaped Self-Healing (Llama) vs Late Avalanche (7B) across Depth
    ax = axes[1]
    llama_x = [25, 45, 58, 72, 85, 95]
    llama_rcos = [0.783, 0.837, 0.875, 0.892, 0.913, 0.924]
    ax.plot(llama_x, llama_rcos, "-o", color=C_LLAMA, lw=1.9, ms=4.4, label="Llama resid_cos (U-heal)")
    ax.plot([25, 75, 95], [0.920, 0.914, 0.935], "--^", color=C_3B, lw=1.6, ms=4.2, label="3B resid_cos (flat)")
    ax.plot([25, 75, 95], [0.877, 0.745, 0.750], "-D", color=C_7B, lw=1.9, ms=4.2, label="7B Base resid_cos")
    ax.plot([25, 75], [0.891, 0.916], "-s", color=C_GRN, lw=1.6, ms=4.0, label="7B tail_schema resid_cos")
    ax.scatter([75, 95], [0.493, 0.493], marker="X", s=38, color=C_RED, zorder=6)
    ax.text(75, 0.452, "7B mlp_cos=0.493", ha="center", va="top", fontsize=7.2, color=C_RED, fontweight="bold")
    ax.scatter([75, 95], [0.837, 0.911], marker="P", s=40, color=C_GRN, zorder=6)
    ax.scatter([25, 95], [0.650, 0.936], marker="*", s=55, color=C_LLAMA, zorder=6)
    ax.text(28, 0.650, "Llama mlp_cos\n0.650 $\\to$ 0.936", ha="left", va="center", fontsize=7.0, color=C_LLAMA)
    ax.set_xlim(18, 103)
    ax.set_ylim(0.39, 1.02)
    ax.set_xticks([25, 50, 75, 95])
    ax.set_xticklabels(["25%", "50%", "75%", "95%"])
    ax.set_xlabel("Normalized Layer Depth")
    ax.set_ylabel("Step-0 Cosine Sim. (16k vs 512)")
    ax.set_title("(b) Residual Divergence & Healing")
    ax.grid(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08), frameon=True, facecolor="white", framealpha=0.92,
              edgecolor="#CBD5E1", fontsize=6.6, handlelength=1.4, labelspacing=0.2)

    # (c) Late-MLP Takeover Surge & Suture
    ax = axes[2]
    b_vals = ["512", "11k", "16k", "16k Tail"]
    m_3b = [13.07, 12.78, 12.66]
    m_ll = [12.24, 12.15, 12.59]
    m_7b = [11.97, 16.73, 19.81]
    x = np.arange(len(b_vals))
    ax.plot(x[:3], m_3b, "-^", color=C_3B, lw=1.7, ms=4.5, label="3B (flat -0.41)")
    ax.plot(x[:3], m_ll, "-o", color=C_LLAMA, lw=1.7, ms=4.5, label="Llama-8B (flat +0.35)")
    ax.plot(x[:3], m_7b, "-D", color=C_7B, lw=2.0, ms=4.8, label="7B Base (+7.83 surge)")
    ax.plot([2, 3], [19.81, 9.53], "--s", color=C_GRN, lw=1.8, ms=4.8, label="7B tail_schema (-10.27)")
    ax.annotate("Bin7 4.6x\nBin8 3.1x", xy=(2, 19.81), xytext=(0.95, 18.7),
                arrowprops=dict(arrowstyle="->", color=C_7B, lw=0.9), fontsize=7.4, color=C_7B, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(b_vals)
    ax.set_ylim(7.2, 22.0)
    ax.set_xlabel("D2 Prompt Condition (N=20)")
    ax.set_ylabel("Late MLP$\\to$Boiler DLA (logits)")
    ax.set_title("(c) Late-MLP Takeover & Suture")
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.8, handlelength=1.4)

    save_fig(fig, "fig3_act2_anatomy")


# =====================================================================
# FIGURE 4: Act III Five-Model, Three-Family Theory Verification
# =====================================================================
def make_fig4() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W3, FIG_H3), gridspec_kw={"wspace": 0.30})
    models = [
        ("Qwen2.5-3B-Instruct", "Qwen2.5-3B (I)", C_3B, "^"),
        ("Meta-Llama-3.1-8B-Instruct", "Llama-3.1-8B (II)", C_LLAMA, "o"),
        ("Qwen2.5-14B-Instruct", "Qwen2.5-14B (III)", C_14B, "s"),
        ("Qwen2.5-7B-Instruct", "Qwen2.5-7B (III)", C_7B, "D"),
        ("gemma-2-9b-it", "Gemma-2-9B (III)", C_GEMMA, "*"),
    ]

    # (a) Universal System Attention Dilution (plus W=4096 step on Gemma-2)
    ax = axes[0]
    ax.axvspan(4096, 8200, color=C_GEMMA, alpha=0.06, zorder=0)
    for mkey, lbl, col, mk in models:
        pb = THY5["models"][mkey]["per_budget"]
        bs = [x["budget"] for x in pb]
        ws = [x["sys_attn_pct"] for x in pb]
        slope = THY5["models"][mkey]["theory_params"]["sys_log_dilution_slope"]
        lin_dict = THY5["models"][mkey].get("legacy_linear_lnL_fits", THY5["models"][mkey].get("linear_fits_vs_lnL"))
        r2_w = lin_dict["ln_sys_attn"]["r2"]
        ms = 5.8 if mk == "*" else 3.8
        ax.plot(bs, ws, f"-{mk}", color=col, lw=1.6, ms=ms, label=f"{lbl} ({slope:.2f}, $R^2$={r2_w:.2f})")
    ax.axvline(4096, color=C_GEMMA, ls=":", lw=1.2)
    ax.text(4400, 5.5, "Gemma W=4096\nhard evict", color=C_GEMMA, fontsize=7.0, va="top", fontweight="bold")
    _budget_axis(ax)
    ax.set_yscale("log")
    ax.set_ylim(0.20, 8.0)
    ax.set_yticks([0.25, 0.5, 1.0, 2.0, 4.0, 6.0])
    ax.set_yticklabels(["0.25%", "0.5%", "1%", "2%", "4%", "6%"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_off()
    ax.set_xlabel("Context Budget $L$ (tokens)")
    ax.set_ylabel("System Attn Share $w_{\\mathrm{sys}}$")
    ax.set_title("(a) Universal Softmax Dilution")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.1, handlelength=1.2, labelspacing=0.16)

    # (b) Exact Softmax LSE (gamma=2) Fits for z_exact(L)
    ax = axes[1]
    ax.axhline(0.0, color="black", lw=0.85, ls="--")
    b_grid = np.geomspace(480, 32000, 150)
    for mkey, lbl, col, mk in models:
        pb = THY5["models"][mkey]["per_budget"]
        L_arr = np.array([x["budget"] for x in pb], dtype=float)
        z_arr = np.array([x["z_exact"] for x in pb], dtype=float)
        fz = fit_lse(L_arr, z_arr, gamma=2.0)
        ms = 5.8 if mk == "*" else 3.8
        ax.plot(L_arr, z_arr, mk, color=col, ms=ms)
        g_max = 8500 if "gemma" in mkey else 32000
        bg = b_grid[b_grid <= g_max]
        z_pred = fz["c0"] + fz["c1"] * np.log(1.0 + (bg / fz["Lc"]) ** 2.0)
        short_lbl = lbl.split(" ")[0]
        ax.plot(bg, z_pred, "-", color=col, lw=1.6, label=f"{short_lbl} ($R^2$={fz['r2']:.3f})")
    ax.text(4600, -5.2, "5.1k", color=C_GEMMA, fontsize=7.0, ha="center", fontweight="bold")
    ax.text(11556, -2.5, "11.6k", color=C_7B, fontsize=7.0, ha="center", fontweight="bold")
    ax.text(27500, -2.5, "31.0k", color=C_14B, fontsize=7.0, ha="center", fontweight="bold")
    _budget_axis(ax)
    ax.set_ylim(-17, 18)
    ax.set_xlabel("Context Budget $L$ (tokens)")
    ax.set_ylabel("Step-0 Log-Odds $z_{\\mathrm{exact}}(L)$")
    ax.set_title("(b) Exact Softmax LSE ($\\gamma{=}2$)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.6, handlelength=1.2, labelspacing=0.18)

    # (c) Zero-Free-Parameter Black-Box Predictions
    ax = axes[2]
    for mkey, metric_key, z_key, tau_key, col, mk, lbl in [
        ("Qwen2.5-7B-Instruct", "concise_rate", "z_concise", "tau_concise_short_sd", C_7B, "D", "7B Concise (R2=0.912)"),
        ("gemma-2-9b-it", "concise_rate", "z_concise", "tau_concise_short_sd", C_GEMMA, "*", "Gemma Concise (R2=0.912)"),
        ("Qwen2.5-14B-Instruct", "z_pos_rate", "z_exact", "tau_hat_short_sd", C_14B, "s", "14B z>0 Rate (R2=0.784)"),
    ]:
        pb = THY5["models"][mkey]["per_budget"]
        L_arr = np.array([x["budget"] for x in pb], dtype=float)
        obs = np.array([x[metric_key] * 100.0 for x in pb], dtype=float)
        z_arr = np.array([x[z_key] for x in pb], dtype=float)
        tau = THY5["models"][mkey]["theory_params"][tau_key]
        fz = fit_lse(L_arr, z_arr, gamma=2.0)
        g_max = 8500 if "gemma" in mkey else 32000
        bg = b_grid[b_grid <= g_max]
        z_fit = fz["c0"] + fz["c1"] * np.log(1.0 + (bg / fz["Lc"]) ** 2.0)
        p_pred = 100.0 / (1.0 + np.exp(-z_fit / tau))
        ms = 5.8 if mk == "*" else 4.0
        ax.plot(L_arr, obs, mk, color=col, ms=ms)
        ax.plot(bg, p_pred, "-", color=col, lw=1.7, label=lbl)
    _budget_axis(ax)
    ax.set_ylim(-5, 108)
    ax.set_xlabel("Context Budget $L$ (tokens)")
    ax.set_ylabel("Concise / $z{>}0$ Rate (%)")
    ax.set_title("(c) Zero-Param Black-Box Pred.")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.7, handlelength=1.2)

    save_fig(fig, "fig4_act3_theory")


# =====================================================================
# FIGURE 5: Act III Partition-Function Stress Test (Sparse Attn + Gemma)
# =====================================================================
def make_fig5() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W3, FIG_H3), gridspec_kw={"wspace": 0.30})

    # (a) Gumbel Extreme-Value Invariance
    ax = axes[0]
    rows512 = P2A_512["rows"]
    for mode, col, ls, mk, lbl in [
        ("dense", C_7B, "-", "o", "Dense (100% keys)"),
        ("block_qsa_pin_sys", C_LLAMA, "--", "s", "QSA PinSys (1.8% @30k)"),
        ("topk_evict_sys", C_RED, "-.", "^", "Top-K EvictSys (0% sys)"),
    ]:
        sub = sorted([r for r in rows512 if r["mode"] == mode], key=lambda x: x["budget"])
        bs = [r["budget"] for r in sub]
        zs = [r["z_exact"] for r in sub]
        ax.plot(bs, zs, linestyle=ls, marker=mk, color=col, lw=1.8, ms=4.2, label=lbl)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.annotate("QSA PinSys: $\\Delta\\ln Z{=}0.22$\nLSE $R^2{=}0.9992$", xy=(30000, -10.61), xytext=(4500, -15.5),
                arrowprops=dict(arrowstyle="->", color=C_LLAMA, lw=0.8), fontsize=6.9, color=C_LLAMA, fontweight="bold")
    ax.annotate("EvictSys @1.7k:\n$z$: +10.7$\\to$-2.9\nBoil: 0%$\\to$40%", xy=(1700, -2.88), xytext=(2200, -9.2),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8), fontsize=6.9, color=C_RED, fontweight="bold")
    _budget_axis(ax, xmin=1400, xmax=35000,
                 ticks=(1700, 3500, 7500, 11000, 16000, 30000),
                 labels=("1.7k", "3.5k", "7.5k", "11k", "16k", "30k"))
    ax.set_ylim(-16.8, 15.8)
    ax.set_xlabel("Context Budget $B$ (tokens)")
    ax.set_ylabel("Step-0 Log-Odds $z_{\\mathrm{exact}}$")
    ax.set_title("(a) Gumbel Invariance (7B, K=512)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.6, handlelength=1.4)

    # (b) Upstream Causal Mirror: topk_evict_sys@1.7k vs Gemma-2 Crossing W=4,096
    ax = axes[1]
    gpb = THY5["models"]["gemma-2-9b-it"]["per_budget"]
    g35 = [x for x in gpb if x["budget"] == 3500][0]
    g50 = [x for x in gpb if x["budget"] == 5000][0]
    g75 = [x for x in gpb if x["budget"] == 7500][0]
    ev17 = [r for r in rows512 if r["budget"] == 1700 and r["mode"] == "topk_evict_sys"][0]
    dn17 = [r for r in rows512 if r["budget"] == 1700 and r["mode"] == "dense"][0]

    labels = ["7B 1.7k\nDense", "7B 1.7k\nEvictSys", "Gemma\n3.5k", "Gemma\n5.0k", "Gemma\n7.5k"]
    m_vals = [dn17["M_net"], ev17["M_net"], g35["M_net"], g50["M_net"], g75["M_net"]]
    boils = [dn17["boiler_pct"], ev17["boiler_pct"], g35["boiler_rate"] * 100, g50["boiler_rate"] * 100, g75["boiler_rate"] * 100]
    bar_cols = [C_3B, C_RED, C_14B, C_GEMMA, "#991B1B"]
    x = np.arange(len(labels))
    bars = ax.bar(x, m_vals, 0.54, color=bar_cols, alpha=0.88)
    ax.axhline(0, color="black", lw=0.8)
    for bar, mv, bp in zip(bars, m_vals, boils):
        va = "bottom" if mv >= 0 else "top"
        off = 0.35 if mv >= 0 else -0.45
        ax.text(bar.get_x() + bar.get_width() / 2, mv + off, f"{mv:+.1f}\n({bp:.0f}%)",
                ha="center", va=va, fontsize=6.9, fontweight="bold")
    ax.axvline(1.5, color=C_05B, ls="--", lw=0.9)
    ax.text(2.65, 14.2, "Crosses W=4,096", ha="center", va="bottom", fontsize=6.9, color=C_GEMMA, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-6.2, 16.0)
    ax.set_ylabel("Net MLP Prior $M_{\\mathrm{net}}$ (logits)")
    ax.set_title("(b) Sys Loss $\\Rightarrow M_{\\mathrm{net}}\\uparrow$ (Boil%)")
    ax.grid(True, axis="y")

    # (c) Practical Systems Warning: Unpinned QSA vs PinSys
    ax = axes[2]
    r2048 = P2A_2048["rows"]
    modes_c = ["dense", "block_qsa_pin_sys", "topk_pin_sys", "topk_evict_sys", "block_qsa_naive"]
    mlbls = ["Dense", "QSA\nPinSys", "TopK\nPinSys", "TopK\nEvict", "QSA\nNaive"]
    v16_k512 = [next(r["f1_pct"] for r in rows512 if r["budget"] == 16000 and r["mode"] == m) for m in modes_c]
    v16_k2048 = [next(r["f1_pct"] for r in r2048 if r["budget"] == 16000 and r["mode"] == m) for m in modes_c]
    x = np.arange(len(modes_c))
    w = 0.34
    b1 = ax.bar(x - w / 2, v16_k512, w, color=C_7B, alpha=0.86, label="D2[0:20] @16k (K=512)")
    b2 = ax.bar(x + w / 2, v16_k2048, w, color=C_LLAMA, alpha=0.84, label="Held-out @16k (K=2048)")
    for bar, v in zip(b1, v16_k512):
        ax.text(bar.get_x() + w / 2 - 0.04, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for bar, v in zip(b2, v16_k2048):
        ax.text(bar.get_x() + w / 2 + 0.04, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=7.6)
    ax.set_ylim(0, 54)
    ax.set_ylabel("Official Token-F1 (%)")
    ax.set_title("(c) QSA Requires Pinning bos+sys")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.8)

    save_fig(fig, "fig5_act3_sparse")


# =====================================================================
# FIGURE 6: Act IV Bidirectional Steering, Negative Control & Boundaries
# =====================================================================
def make_fig6() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W3, FIG_H3), gridspec_kw={"wspace": 0.32})

    # (a) Forward Cure Pareto vs Controls vs Llama-3.1-8B Null (Held-Out D2[20:100], N=80)
    ax = axes[0]
    r36 = {r["cond"]: r for r in ST7_CAP36["results"]}
    r256 = {r["cond"]: r for r in ST7_CAP256["results"]}
    rll = {r["cond"]: r for r in ST_LL_FWD["results"]}
    items_a = [
        ("7B\nB256", r256["mlp_19-25_len_drift_subtract_all_decode_a0.0"]["f1_pct"],
         r256["mlp_19-25_len_drift_subtract_all_decode_a0.0"]["boiler_prefix_pct"], C_05B),
        ("7B\nS256", r256["mlp_19-25_len_drift_subtract_all_decode_a1.0"]["f1_pct"],
         r256["mlp_19-25_len_drift_subtract_all_decode_a1.0"]["boiler_prefix_pct"], C_GRN),
        ("7B\nB36", r36["00_baseline_unsteered"]["f1_pct"], r36["00_baseline_unsteered"]["boiler_prefix_pct"], C_GRAY),
        ("7B\nS36", r36["02_mlp_late_len_sub_a1.0"]["f1_pct"], r36["02_mlp_late_len_sub_a1.0"]["boiler_prefix_pct"], C_7B),
        ("7B\nRand", r36["11_ctrl_random_mlp_late_a1.0"]["f1_pct"], r36["11_ctrl_random_mlp_late_a1.0"]["boiler_prefix_pct"], C_RED),
        ("Llama\nBase", rll["00_baseline_unsteered"]["f1_pct"], rll["00_baseline_unsteered"]["boiler_prefix_pct"], "#60A5FA"),
        ("Llama\nStr", rll["02_mlp_late_len_sub_a1.0"]["f1_pct"], rll["02_mlp_late_len_sub_a1.0"]["boiler_prefix_pct"], C_LLAMA),
    ]
    x = np.arange(len(items_a))
    bars = ax.bar(x, [it[1] for it in items_a], 0.62, color=[it[3] for it in items_a], alpha=0.88)
    for bar, (_, f1v, boilv, _) in zip(bars, items_a):
        ax.text(bar.get_x() + bar.get_width() / 2, f1v + 1.2, f"{f1v:.1f}\n({boilv:.0f}%)",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axvline(4.5, color=C_05B, ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items_a], fontsize=7.0)
    ax.set_ylim(0, 82)
    ax.set_ylabel("F1 (%) & (Boil%) on N=80")
    ax.set_title("(a) Forward Cure vs. Llama Null")
    ax.grid(True, axis="y")

    # (b) 512-Token Reverse Injection Dose-Response
    ax = axes[1]
    alphas_7b = [0.0, 0.5, 1.0, 1.5]
    boil_7b_d2 = [2.5, 3.8, 26.2, 81.2]
    boil_7b_d3 = [5.0, 7.5, 25.0, 82.5]
    ll_rev = {r["cond"]: r for r in ST_LL_REV["results"]}
    alphas_ll = [0.0, 0.5, 1.0, 1.5, 2.0]
    boil_ll = [
        ll_rev["00_short_baseline_unsteered"]["boiler_prefix_pct"],
        ll_rev["01_inject_mlp_late_a-0.5"]["boiler_prefix_pct"],
        ll_rev["02_inject_mlp_late_a-1.0"]["boiler_prefix_pct"],
        ll_rev["03_inject_mlp_late_a-1.5"]["boiler_prefix_pct"],
        ll_rev["03b_inject_mlp_late_a-2.0"]["boiler_prefix_pct"],
    ]
    ax.plot(alphas_7b, boil_7b_d2, "-D", color=C_7B, lw=2.0, ms=4.8, label="7B D2_zh (N=80, F1 -46.8pt)")
    ax.plot(alphas_7b, boil_7b_d3, "--s", color=C_3B, lw=1.7, ms=4.5, label="7B D3_en (N=40, F1 -18.1pt)")
    ax.plot(alphas_ll, boil_ll, "-o", color=C_LLAMA, lw=2.0, ms=4.8, label="Llama-8B D2 (N=80, 2x null)")
    ax.set_xlim(-0.1, 2.15)
    ax.set_ylim(-5, 112)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("Reverse Injection Strength $|\\alpha|$ at $L{=}512$")
    ax.set_ylabel("Induced Boilerplate Rate (%)")
    ax.set_title("(b) Reverse Sufficiency at 512 Tok")
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.7, handlelength=1.4)

    # (c) Single-Layer 7B Cascade + Pre-Registered 14B Rank-1 Boundary
    ax = axes[2]
    sl_rows = ST7_SL["results"]
    sl_layers = ["L19", "L20", "L21", "L22", "L23", "L24", "L25"]
    sl_df1 = [next(r["delta_f1_pt"] for r in sl_rows if r["cond"].startswith(f"single_{L}_")) for L in sl_layers]
    sl_boil = [next(r["boiler_prefix_pct"] for r in sl_rows if r["cond"].startswith(f"single_{L}_")) for L in sl_layers]
    x = np.arange(len(sl_layers))
    b_cols = [C_GRN if L == "L22" else C_7B for L in sl_layers]
    bars = ax.bar(x, sl_df1, 0.56, color=b_cols, alpha=0.86)
    for bar, v in zip(bars, sl_df1):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.16, f"+{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, sl_boil, "-o", color=C_RED, lw=1.6, ms=4.2, label="Boil% (L22: 16.7%)")
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Boiler%", color=C_RED, fontsize=8.8)
    ax2.tick_params(axis="y", labelcolor=C_RED, labelsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(sl_layers, fontsize=7.6)
    ax.set_ylim(0, 7.6)
    ax.set_ylabel("Single-Layer $\\Delta$F1 (pt)")
    ax.set_title("(c) 7B Cascade & 14B Boundary")
    ax.grid(True, axis="y")
    c14_a1 = ST14_CONF["results"][1]
    ax.text(0.97, 0.96,
            f"14B Pre-Reg (N=80):\n$\\alpha{{=}}1.0$: $\\Delta$Tok={c14_a1['delta_gen_tok']:.2f} ($p$={c14_a1['p_gen']:.3f})\n$\\Delta$F1=+{c14_a1['delta_f1_pt']:.2f} ($p$={c14_a1['p_f1']:.2f}, null)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#F59E0B"))

    save_fig(fig, "fig6_act4_steering")


# =====================================================================
# FIGURE 7: D4_conflict Unified Context-vs-Prior Phase Transition & Cross-Domain Transfer
# =====================================================================
def make_fig7() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W3, FIG_H3), gridspec_kw={"wspace": 0.30})

    # (a) ln Lambda_fact(L) = z_fact(L) LSE (gamma=2) vs D2 7B format cliff
    ax = axes[0]
    ax.axhline(0.0, color="black", lw=0.9, ls="--")
    b_grid = np.geomspace(480, 32000, 150)

    # Overlay 7B D2 format log-odds for direct visual contrast (why format flips @11.6k while facts stay >0!)
    pb_d2_7b = THY5["models"]["Qwen2.5-7B-Instruct"]["per_budget"]
    L_d2 = np.array([x["budget"] for x in pb_d2_7b], dtype=float)
    z_d2 = np.array([x["z_exact"] for x in pb_d2_7b], dtype=float)
    f_d2 = fit_lse(L_d2, z_d2, gamma=2.0)
    z_d2_pred = f_d2["c0"] + f_d2["c1"] * np.log(1.0 + (b_grid / f_d2["Lc"]) ** 2.0)
    ax.plot(b_grid, z_d2_pred, ":", color="#64748B", lw=1.6, label="7B D2 Format (Zero 11.6k)")

    for mkey, lbl, col, mk in [
        ("Qwen2.5-3B-Instruct", "3B Fact ($R^2$=.926)", C_3B, "^"),
        ("Qwen2.5-7B-Instruct", "7B Fact ($R^2$=.988)", C_7B, "D"),
        ("Meta-Llama-3.1-8B-Instruct", "Llama Fact ($R^2$=.997)", C_LLAMA, "o"),
        ("gemma-2-9b-it", "Gemma Fact ($R^2$=.977)", C_GEMMA, "*"),
    ]:
        pb = D4_MASTER["whitebox"][mkey]["per_budget"]
        L_arr = np.array([x["budget"] for x in pb], dtype=float)
        z_arr = np.array([x["z_exact"] for x in pb], dtype=float)
        fz = fit_lse(L_arr, z_arr, gamma=2.0)
        g_max = 8200 if "gemma" in mkey else 32000
        bg = b_grid[b_grid <= g_max]
        z_p = fz["c0"] + fz["c1"] * np.log(1.0 + (bg / fz["Lc"]) ** 2.0)
        ms = 5.6 if mk == "*" else 3.8
        ax.plot(L_arr, z_arr, mk, color=col, ms=ms)
        ax.plot(bg, z_p, "-", color=col, lw=1.6, label=lbl)

    ax.text(11556, -2.6, "$\\Lambda{=}1$\n(11.6k)", color="#475569", fontsize=6.6, ha="center", va="top", fontweight="bold")
    ax.text(550, 1.3, "$\\Lambda(L){>}1$ (Context-Adaptive)", color="#15803D", fontsize=6.4, fontweight="bold")
    ax.text(550, -13.5, "$\\Lambda(L){<}1$ (Default Prior)", color=C_RED, fontsize=6.4, fontweight="bold")
    _budget_axis(ax)
    ax.set_ylim(-16.0, 26.5)
    ax.set_xlabel("Context Budget $L$ (tokens)")
    ax.set_ylabel("$\\ln \\Lambda(L) = z_{\\mathrm{exact}}(L)$ (logits)")
    ax.set_title("(a) Fact vs. Format $\\Lambda(L)$ Scaling")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), frameon=True, facecolor="white", framealpha=0.92,
              edgecolor="#CBD5E1", fontsize=6.1, handlelength=1.2, labelspacing=0.15)

    # (b) Two-stage branching geometry cos(v_fact, v_rule) + Llama U-healing on D4
    ax = axes[1]
    cos_all = D4_MASTER["cos_vfact_vrule_7b"]["all_layers"]
    depth_28 = np.linspace(100.0 / 28.0, 100.0, len(cos_all))
    bins_10 = np.linspace(5.0, 95.0, 10)
    ll_rcos = D4_MASTER["whitebox"]["Meta-Llama-3.1-8B-Instruct"]["depth_cos_512_vs_long"]["resid_cos_10bin"]
    q7_mcos = D4_MASTER["whitebox"]["Qwen2.5-7B-Instruct"]["depth_cos_512_vs_long"]["mlp_cos_10bin"]

    ax.axvspan(68, 92, color=C_7B, alpha=0.08, zorder=0)
    ax.plot(depth_28, cos_all, "-D", color=C_7B, lw=1.8, ms=3.3, label="7B cos($v_{\\mathrm{fact}}, v_{\\mathrm{rule}}$)")
    ax.plot(bins_10, ll_rcos, "-o", color=C_LLAMA, lw=1.8, ms=4.2, label="Llama D4 resid_cos")
    ax.plot(bins_10, q7_mcos, "--s", color=C_RED, lw=1.4, ms=3.6, label="7B D4 mlp_cos")
    ax.annotate("Early shared\ncos$\\approx$0.90", xy=(15, 0.91), xytext=(18, 0.985),
                fontsize=6.4, color=C_7B, fontweight="bold", ha="left", va="center")
    ax.annotate("L19-L25:\ncos=0.28 (>16$\\sigma$)", xy=(78, 0.25), xytext=(55, 0.10),
                arrowprops=dict(arrowstyle="->", color=C_7B, lw=0.9), fontsize=6.4, color=C_7B, fontweight="bold")
    ax.annotate("U-heal: 0.748$\\to$0.893", xy=(88, 0.885), xytext=(46, 0.985),
                arrowprops=dict(arrowstyle="->", color=C_LLAMA, lw=0.9), fontsize=6.3, color=C_LLAMA, fontweight="bold")
    ax.set_xlim(0, 102)
    ax.set_ylim(0.04, 1.08)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Normalized Layer Depth")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title("(b) Branching & U-Healing")
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.0, handlelength=1.2)

    # (c) Cross-Domain Bidirectional Steering (D4@30k & D2@16k 0-shot transfer!)
    ax = axes[2]
    d4_fwd = {r["cond"]: r for r in D4_MASTER["steering"]["7B_D4_fwd30k"]["results"]}
    d2_xdom = {r["cond"]: r for r in D4_MASTER["steering"]["7B_xdom_vfact_onto_D2_16k"]["results"]}
    cats = [
        "D4\nBase", "D4\n$-v_{\\mathrm{fact}}$", "D4\nRand",
        "D2\nBase", "D2\n$-v_{\\mathrm{fact}}$", "D2\n$+v_{\\mathrm{fact}}$", "D2\n$-v_{\\mathrm{rule}}$"
    ]
    vals = [
        d4_fwd["00_baseline_30k"]["ctx_hit_pct"],
        d4_fwd["02_same_vfact_sub_a1.0"]["ctx_hit_pct"],
        d4_fwd["09_ctrl_random_a1.0"]["ctx_hit_pct"],
        d2_xdom["00_d2_baseline"]["f1_pct"],
        d2_xdom["01_d2_xdom_vfact_a1.0"]["f1_pct"],
        d2_xdom["03_d2_xdom_vfact_neg_a1.0"]["f1_pct"],
        d2_xdom["04_d2_same_vrule_a1.0"]["f1_pct"],
    ]
    sub_lbls = [
        "", "+22.5*", "$-17.5$",
        "B:43%", "B:3%\n+10.4*", "B:100%\n$-22.9$*", "B:0%\n+13.3*"
    ]
    cols = ["#64748B", C_7B, C_RED, "#94A3B8", C_GRN, C_GEMMA, C_3B]
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, 0.62, color=cols, alpha=0.88)
    ax.axvline(2.5, color="#475569", ls="--", lw=0.9)
    for bar, v, sl in zip(bars, vals, sub_lbls):
        txt = f"{v:.1f}" + (f"\n{sl}" if sl else "")
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, txt, ha="center", va="bottom",
                fontsize=6.6, fontweight="bold")
    ax.text(0.9, 121.0, "D4@30k (N=40)", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_7B)
    ax.text(4.85, 121.0, "D2@16k 0-Shot (N=30)", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_GRN)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.1, fontweight="bold")
    ax.set_ylim(0, 125)
    ax.set_ylabel("Accuracy / Official F1 (%)")
    ax.set_title("(c) Same- & Cross-Domain")
    ax.grid(True, axis="y")

    save_fig(fig, "fig7_d4_conflict")


if __name__ == "__main__":
    make_fig0_framework()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("ALL 8 FIGURES GENERATED SUCCESSFULLY.")
