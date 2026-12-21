#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig03_distributions.py
Unified inferno_r-harmonic split violins with MUCH LARGER crisp TNR Bold typography,
sharp right-angle borders, and ZERO dashed lines (600 DPI).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


CROP_SHORT = {
    "Common wheat": "Wheat", "Barley": "Barley", "Maize": "Maize", "Rape and turnip rape": "Rapeseed",
    "Triticale": "Triticale", "Durum wheat": "Durum\nwheat", "Sunflower": "Sunflower", "Rye": "Rye",
    "Oats": "Oats", "Sugar beet": "Sugar\nbeet", "Potatoes": "Potatoes", "Dry pulses": "Pulses",
    "Soya": "Soybean", "Other cereals": "Other\ncereals", "Olive groves": "Olive\ngroves",
    "Temporary grassland": "Temp.\ngrass", "Vineyards": "Vineyards",
}

COL_EXC = "#B03052"
COL_RET = "#F4B950"


def numpy_kde_1d_smooth(samples: np.ndarray, grid: np.ndarray, bw_scale: float = 1.25) -> tuple[np.ndarray, float]:
    x = np.asarray(samples, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.zeros_like(grid), 1.0
    bw = max(float(np.std(x, ddof=1)) * (n ** (-0.2)) * bw_scale, 1e-6)
    out = np.zeros_like(grid, dtype=np.float64)
    inv = 1.0 / (bw * np.sqrt(2.0 * np.pi))
    for i in range(0, n, 1024):
        xi = x[None, i:i + 1024]
        diff_pos = (grid[:, None] - xi) / bw
        diff_ref = (grid[:, None] + xi) / bw
        out += (np.exp(-0.5 * diff_pos * diff_pos) + np.exp(-0.5 * diff_ref * diff_ref)).sum(axis=1)
    return out * (inv / n), bw


def draw_split_violin(ax: plt.Axes, xpos: float, excl: np.ndarray, ret: np.ndarray,
                      ymax: float, width: float = 0.41, rng=None, show_sparse_pts: bool = False) -> None:
    if len(excl) >= 10:
        bw_e = max(float(np.std(excl, ddof=1)) * (len(excl) ** (-0.2)) * 1.25, 0.5)
        y_lo = max(0.0, float(np.min(excl)) - 2.4 * bw_e)
        y_hi = min(ymax, float(np.max(excl)) + 2.4 * bw_e)
        ys_e = np.linspace(y_lo, y_hi, 200)
        d_e, _ = numpy_kde_1d_smooth(excl, ys_e, bw_scale=1.25)
        if d_e.max() > 0:
            w_e = width * (d_e / d_e.max())
            w_e[0] = 0.0; w_e[-1] = 0.0
            ax.fill_betweenx(ys_e, xpos - w_e, xpos, facecolor=COL_EXC, alpha=0.86, edgecolor="#1F2937", lw=0.95, zorder=3)
            q25, med, q75 = np.percentile(excl, [25, 50, 75])
            ax.plot([xpos - 0.050, xpos - 0.050], [q25, q75], color="#1F2937", lw=2.5, solid_capstyle="butt", zorder=5)
            ax.scatter([xpos - 0.050], [med], s=26, color="white", edgecolor="#1F2937", lw=1.0, zorder=6)

    if len(ret) >= 10:
        bw_r = max(float(np.std(ret, ddof=1)) * (len(ret) ** (-0.2)) * 1.25, 0.5)
        y_lo = max(0.0, float(np.min(ret)) - 2.4 * bw_r)
        y_hi = min(ymax, float(np.max(ret)) + 2.4 * bw_r)
        ys_r = np.linspace(y_lo, y_hi, 200)
        d_r, _ = numpy_kde_1d_smooth(ret, ys_r, bw_scale=1.25)
        if d_r.max() > 0:
            w_r = width * (d_r / d_r.max())
            w_r[0] = 0.0; w_r[-1] = 0.0
            ax.fill_betweenx(ys_r, xpos, xpos + w_r, facecolor=COL_RET, alpha=0.88, edgecolor="#1F2937", lw=0.95, zorder=3)
            if show_sparse_pts and len(ret) < 40:
                jx = rng.uniform(0.08, 0.25, size=len(ret)) if rng is not None else np.full(len(ret), 0.16)
                ax.scatter(xpos + jx, np.clip(ret, 0.0, ymax), s=12.0, color="#8C4A15", edgecolor="none", alpha=0.60, zorder=4)
            q25, med, q75 = np.percentile(ret, [25, 50, 75])
            ax.plot([xpos + 0.050, xpos + 0.050], [q25, q75], color="#1F2937", lw=2.5, solid_capstyle="butt", zorder=5)
            ax.scatter([xpos + 0.050], [med], s=26, color="white", edgecolor="#1F2937", lw=1.0, zorder=6)
    elif len(ret) > 0:
        jx = rng.uniform(0.05, 0.24, size=len(ret)) if rng is not None else np.full(len(ret), 0.14)
        ax.scatter(xpos + jx, ret, s=28, color=COL_RET, edgecolor="#1F2937", lw=0.95, zorder=6)
        ax.text(xpos + 0.19, min(float(np.max(ret)) + 0.06 * ymax, ymax * 0.94), f"n = {len(ret)}",
                ha="center", va="bottom", fontsize=10.8, fontweight="bold", color="#9A6324", zorder=7)


def main() -> None:
    sl.apply_rse_style(base_size=12.4)
    rng = np.random.default_rng(42)

    targets = pd.read_parquet(sl.DERIVED_DIR / "lucas_targets.parquet")
    comps = pd.read_parquet(sl.DERIVED_DIR / "lucas_composites.parquet")
    df = targets.merge(comps, on="sample_id")
    df = df[df["is_mineral"]].reset_index(drop=True)
    df_s = df[df["has_socs_all"] & df["socs_mg_ha"].notna()].reset_index(drop=True)

    rules = [
        ("H4", "H4_L4_Relaxed_nobs"),
        ("N-mod", "N_moderate_nobs"),
        ("H2", "H2_L2_Strict_nobs"),
        ("N-strict", "N_strict_nobs"),
        ("H1", "H1_L1_Best_nobs"),
    ]

    fig = plt.figure(figsize=(10.20, 8.50))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.06, 1.04], hspace=0.38, wspace=0.25,
                          left=0.105, right=0.988, top=0.900, bottom=0.132)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    handles = [
        mpatches.Patch(facecolor=COL_EXC, edgecolor="#1F2937", lw=1.1, label="Excluded sites"),
        mpatches.Patch(facecolor=COL_RET, edgecolor="#1F2937", lw=1.1, label="Retained sites"),
        plt.Line2D([], [], color="#475569", lw=1.7, ls="-", label="Full C0 mean"),
        plt.Line2D([], [], color="#1F2937", marker="o", ms=7.0, markerfacecolor="white",
                   markeredgecolor="#1F2937", lw=2.2, label="Median & IQR"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.54, 0.992),
               frameon=False, fontsize=13.2, columnspacing=1.2, handletextpad=0.45)

    for ax, dsub, col, ylabel, ymax, letter in [
        (ax_a, df, "soc_g_kg", r"Topsoil SOC (g kg$^{-1}$)", 52.0, "a"),
        (ax_b, df_s, "socs_mg_ha", r"Topsoil SOC stock (Mg C ha$^{-1}$)", 128.0, "b"),
    ]:
        full_mean = float(dsub[col].mean())
        ax.axhline(full_mean, color="#475569", lw=1.35, ls="-", zorder=2)

        xlabels = []
        for i, (lbl, nobs_col) in enumerate(rules):
            m = dsub[nobs_col].to_numpy() > 0
            ret = dsub.loc[m, col].to_numpy(float)
            exc = dsub.loc[~m, col].to_numpy(float)
            draw_split_violin(ax, i, exc, ret, ymax=ymax, width=0.42, rng=rng)
            shift = float(ret.mean() - exc.mean())
            ax.text(i, ymax * 1.095, f"Δ={sl.fmt_minus(shift, '+.1f')}", ha="center", va="top",
                    fontsize=10.8, fontweight="bold", color="#8C1D40")
            xlabels.append(f"{lbl}\n({100.0 * m.mean():.0f}%)")

        ax.text(0.99, 0.995, "Δ = mean (Ret. − Excl.)", transform=ax.transAxes,
                ha="right", va="top", fontsize=11.0, fontweight="bold", color="#8C1D40")
        ax.set_xticks(np.arange(len(rules)))
        ax.set_xticklabels(xlabels, fontsize=12.0)
        ax.set_xlim(-0.56, len(rules) - 0.44)
        ax.set_ylim(0, ymax * 1.24)
        ax.set_ylabel(ylabel, fontsize=14.4, fontweight="bold")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.1); ax.spines["bottom"].set_linewidth(1.1)
        ax.grid(False)
        ax.tick_params(direction="out", length=3.8, width=1.0, labelsize=12.2)
        sl.add_panel_label(ax, letter, x=-0.01, y=1.022, fontsize=16.5)

    top10 = df["landcover_description"].value_counts().head(10).index.tolist()
    c_means = [(c, df.loc[df["landcover_description"] == c, "soc_g_kg"].mean()) for c in top10]
    c_means.sort(key=lambda t: t[1], reverse=True)
    ordered_crops = [c for c, _ in c_means]

    ax_c.axhline(float(df["soc_g_kg"].mean()), color="#475569", lw=1.35, ls="-", zorder=2)
    x_c_lbls = []
    for i, c in enumerate(ordered_crops):
        sub = df[df["landcover_description"] == c]
        m = sub["N_strict_nobs"].to_numpy() > 0
        draw_split_violin(ax_c, i, sub.loc[~m, "soc_g_kg"].to_numpy(float),
                          sub.loc[m, "soc_g_kg"].to_numpy(float), ymax=52.0, width=0.41, rng=rng, show_sparse_pts=True)
        x_c_lbls.append(f"{CROP_SHORT.get(c, c[:9])}\n({100.0 * m.mean():.0f}%)")

    ax_c.set_xticks(np.arange(len(ordered_crops)))
    ax_c.set_xticklabels(x_c_lbls, fontsize=11.6)
    ax_c.set_xlim(-0.55, len(ordered_crops) - 0.45)
    ax_c.set_ylim(0, 54.0)
    ax_c.set_ylabel(r"Topsoil SOC (g kg$^{-1}$)", fontsize=14.4, fontweight="bold")
    ax_c.set_xlabel("LUCAS crop class (N-strict retention % in parentheses)", fontsize=14.4, fontweight="bold", labelpad=6)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)
    ax_c.spines["left"].set_linewidth(1.1); ax_c.spines["bottom"].set_linewidth(1.1)
    ax_c.grid(False)
    ax_c.tick_params(direction="out", length=3.8, width=1.0, labelsize=12.2)
    sl.add_panel_label(ax_c, "c", x=-0.005, y=1.025, fontsize=16.5)

    sl.save_fig(fig, "Fig03_selection_distributions", dpi=600)


if __name__ == "__main__":
    main()
