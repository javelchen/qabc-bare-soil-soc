#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
style_lib.py
Publication styling library for the QABC-DSM Geoderma/RSE manuscript package.
Enforces 100% Times New Roman Bold across ALL 14 figures (axes, ticks, legends,
panel labels, colorbars, math symbols, and annotations), with clean standard
scientific PNG/PDF/SVG metadata, compass rose, and segmented scalebars.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

import yaml

WORK_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = WORK_DIR / "results"
DERIVED_DIR = WORK_DIR / "derived"
_CFG = yaml.safe_load((WORK_DIR / "config.yaml").read_text(encoding="utf-8"))
CACHE_DIR = Path(_CFG["project"]["cache_dir"])
if not CACHE_DIR.is_absolute():
    CACHE_DIR = (WORK_DIR / CACHE_DIR).resolve()
FIG_DIR = WORK_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RSE = {
    "navy": "#1B3A5C",
    "blue": "#2878B5",
    "sky": "#6BAED6",
    "teal": "#0D9488",
    "mint": "#D1FAF5",
    "coral": "#E05246",
    "crimson": "#B91C1C",
    "amber": "#E69F00",
    "sand": "#FBF5E6",
    "plum": "#7B4F8A",
    "ink": "#111827",
    "slate": "#4B5563",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "sea": "#B8DCEB",
    "land": "#F4F5F6",
    "eu_land": "#FFFFFF",
    "border": "#4B5563",
}

PALETTE = {
    "navy": "#1F4E78",
    "blue": "#2878B5",
    "sky": "#5FA8D3",
    "teal": "#0D9488",
    "coral": "#E05246",
    "amber": "#E69F00",
    "plum": "#7B4F8A",
    "ink": "#111827",
    "slate": "#4B5563",
    "muted": "#6B7280",
    "light": "#E5E7EB",
}


def apply_tnr_style(base_size: float = 10.2) -> None:
    """Enforce 100% Times New Roman Bold typography + bold Times New Roman mathtext globally."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "font.weight": "bold",
        "font.size": base_size,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman:bold",
        "mathtext.it": "Times New Roman:bold:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.sf": "Times New Roman:bold",
        "mathtext.default": "bf",
        "axes.labelsize": base_size + 0.8,
        "axes.labelweight": "bold",
        "axes.labelcolor": RSE["ink"],
        "axes.edgecolor": RSE["ink"],
        "axes.linewidth": 0.90,
        "axes.titlesize": base_size + 1.0,
        "axes.titleweight": "bold",
        "figure.titleweight": "bold",
        "xtick.labelsize": base_size - 0.6,
        "ytick.labelsize": base_size - 0.6,
        "xtick.color": RSE["ink"],
        "ytick.color": RSE["ink"],
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": base_size - 0.4,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": "#334155",
        "legend.facecolor": "white",
        "legend.framealpha": 0.96,
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def apply_rse_style(base_size: float = 10.2) -> None:
    """Unified 100% Times New Roman Bold publication style."""
    apply_tnr_style(base_size=base_size)


def apply_journal_style(base_size: float = 10.0) -> None:
    """Unified 100% Times New Roman Bold publication style."""
    apply_tnr_style(base_size=base_size)


def style_rse_axes(ax: plt.Axes, grid_axis: str = "y", closed_box: bool = True) -> None:
    if closed_box:
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.85)
            ax.spines[sp].set_edgecolor(RSE["ink"])
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.85)
            ax.spines[sp].set_edgecolor(RSE["ink"])
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color="#E5E7EB", linestyle="-", linewidth=0.55, alpha=0.80, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.01, y: float = 1.022,
                    inside: bool = False, fontsize: float = 14.0) -> None:
    if inside:
        ax.text(0.025, 0.968, f"({letter})", transform=ax.transAxes,
                ha="left", va="top", fontsize=fontsize, fontweight="bold", color="#111827",
                bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=25)
    else:
        ax.text(x, y, f"({letter})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=fontsize, fontweight="bold", color="#111827", zorder=25)


def fmt_minus(val: float, fmt: str = ".2f") -> str:
    s = format(val, fmt)
    return s.replace("-", "\u2212")


def draw_compass_rose(ax: plt.Axes, x: float = 0.09, y: float = 0.21, size: float = 0.105) -> None:
    """Crisp two-tone cartographic North arrow (Broeg 2025 RSE style)."""
    h = size
    w = size * 0.42
    trans = ax.transAxes
    left_p = [(x, y + h * 0.55), (x - w * 0.5, y - h * 0.45), (x, y - h * 0.22)]
    right_p = [(x, y + h * 0.55), (x + w * 0.5, y - h * 0.45), (x, y - h * 0.22)]
    ax.add_patch(mpatches.Polygon(left_p, closed=True, transform=trans, facecolor="#111827", edgecolor="#111827", lw=0.65, zorder=22))
    ax.add_patch(mpatches.Polygon(right_p, closed=True, transform=trans, facecolor="white", edgecolor="#111827", lw=0.65, zorder=22))
    ax.text(x, y + h * 0.62, "N", transform=trans, ha="center", va="bottom",
            fontsize=11.2, fontweight="bold", color="#111827", zorder=23)


def draw_segmented_scalebar(ax: plt.Axes, length_data: float, end_label: str, mid_label: str = "",
                            x_frac: float = 0.04, y_frac: float = 0.042, n_seg: int = 2,
                            bar_h_frac: float = 0.018, fontsize: float = 9.8) -> None:
    """Crisp alternating black/white cartographic scalebar with readable bold Times New Roman ticks."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    frac_len = length_data / max(x1 - x0, 1e-9)
    trans = ax.transAxes
    pad_x, pad_y = 0.018, 0.014
    ax.add_patch(mpatches.Rectangle((x_frac - pad_x, y_frac - pad_y),
                                    frac_len + 3.2 * pad_x, bar_h_frac + 0.070,
                                    transform=trans, facecolor="white", edgecolor="none", alpha=0.86, zorder=20))
    seg_w = frac_len / n_seg
    for i in range(n_seg):
        fc = "#111827" if (i % 2 == 0) else "white"
        ax.add_patch(mpatches.Rectangle((x_frac + i * seg_w, y_frac), seg_w, bar_h_frac,
                                        transform=trans, facecolor=fc, edgecolor="#111827", lw=0.75, zorder=22))
    ty = y_frac + bar_h_frac + 0.009
    ax.text(x_frac, ty, "0", transform=trans, ha="center", va="bottom", fontsize=fontsize, fontweight="bold", color="#111827", zorder=23)
    if mid_label:
        ax.text(x_frac + frac_len * 0.5, ty, mid_label, transform=trans, ha="center", va="bottom",
                fontsize=fontsize, fontweight="bold", color="#111827", zorder=23)
    ax.text(x_frac + frac_len, ty, end_label, transform=trans, ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", color="#111827", zorder=23)


def enforce_tnr_bold(fig: plt.Figure) -> None:
    """Guarantee every single Text artist in fig uses Times New Roman Bold (zero leakage)."""
    for txt in fig.findobj(mpl.text.Text):
        txt.set_fontfamily("Times New Roman")
        txt.set_fontweight("bold")


def save_fig(fig: plt.Figure, stem: str, dpi: int = 600) -> None:
    """Enforce 100% Times New Roman Bold and save clean publication PNG, PDF, and SVG."""
    enforce_tnr_bold(fig)
    fig.canvas.draw()
    enforce_tnr_bold(fig)
    png_p = FIG_DIR / f"{stem}.png"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    svg_p = FIG_DIR / f"{stem}.svg"
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.05, facecolor="white",
                metadata={"Title": stem, "Software": "Matplotlib"})
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.05, facecolor="white",
                metadata={"Title": stem, "Creator": "Matplotlib"})
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"  Saved {stem} -> .png ({dpi} DPI), .pdf, .svg")
