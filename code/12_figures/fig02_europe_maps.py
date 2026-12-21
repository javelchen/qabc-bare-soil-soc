#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig02_europe_maps.py
Compact, pixel-aligned 2x2 European retention maps with right-side vertical colorbar/legend:
  - Colorbar + Excluded site + Full C0 density moved to clean RIGHT vertical sidebar so total
    figure height is significantly more compact (no tall bottom legend strip!)
  - Map frame uses adjustable='datalim' so left & right map borders align 100.000% PIXEL-FLUSH
    with the left spine of Density (ax_d) and right end of Retained (%) bars (ax_b)!
  - Tight inter-panel spacing (zero excess whitespace), large bold TNR fonts (600 DPI).
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


def draw_laea_graticules(ax: plt.Axes, label_left: bool = False, label_top: bool = False) -> None:
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lons = [-10, 0, 10, 20, 30]
    lats = [40, 50, 60]

    for lon in lons:
        lat_seq = np.linspace(30.0, 72.0, 180)
        gx, gy = tr.transform(np.full_like(lat_seq, float(lon)), lat_seq)
        ax.plot(gx, gy, color="#64748B", lw=0.45, ls="-", alpha=0.34, zorder=2.6)
        if label_top:
            idx = np.where((gy[:-1] <= y1) & (gy[1:] >= y1))[0]
            if len(idx):
                i = idx[0]
                frac = (y1 - gy[i]) / max(gy[i + 1] - gy[i], 1e-9)
                xi = gx[i] + frac * (gx[i + 1] - gx[i])
                if x0 + 0.04 * (x1 - x0) <= xi <= x1 - 0.04 * (x1 - x0):
                    lbl = f"{abs(lon)}°W" if lon < 0 else (f"{lon}°E" if lon > 0 else "0°")
                    fx = (xi - x0) / (x1 - x0)
                    ax.text(fx, 1.014, lbl, transform=ax.transAxes, ha="center", va="bottom",
                            fontsize=10.8, fontweight="bold", color="#1F2937")

    for lat in lats:
        lon_seq = np.linspace(-25.0, 48.0, 220)
        gx, gy = tr.transform(lon_seq, np.full_like(lon_seq, float(lat)))
        ax.plot(gx, gy, color="#64748B", lw=0.45, ls="-", alpha=0.34, zorder=2.6)
        if label_left:
            idx = np.where((gx[:-1] <= x0) & (gx[1:] >= x0))[0]
            if len(idx):
                i = idx[0]
                frac = (x0 - gx[i]) / max(gx[i + 1] - gx[i], 1e-9)
                yi = gy[i] + frac * (gy[i + 1] - gy[i])
                if y0 + 0.04 * (y1 - y0) <= yi <= y1 - 0.04 * (y1 - y0):
                    fy = (yi - y0) / (y1 - y0)
                    ax.text(-0.018, fy, f"{lat}°N", transform=ax.transAxes, ha="right", va="center",
                            fontsize=10.8, fontweight="bold", color="#1F2937")


EU28_ISO = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
    "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE", "GB",
}


def numpy_kde_1d(samples: np.ndarray, grid: np.ndarray, bw_scale: float = 1.0) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.zeros_like(grid)
    bw = max(float(np.std(x, ddof=1)) * (n ** (-0.2)) * bw_scale, 1e-6)
    out = np.zeros_like(grid, dtype=np.float64)
    inv = 1.0 / (bw * np.sqrt(2.0 * np.pi))
    for i in range(0, n, 1024):
        diff = (grid[:, None] - x[None, i:i + 1024]) / bw
        out += np.exp(-0.5 * diff * diff).sum(axis=1)
    return out * (inv / n)


def draw_gradient_density(ax: plt.Axes, tag: str, x_vals: np.ndarray, x_all: np.ndarray, cmap, norm,
                          show_xlabel: bool = False, show_ylabel: bool = False) -> None:
    xs = np.linspace(0.0, 50.0, 260)
    y_all = numpy_kde_1d(x_all, xs, bw_scale=1.15)
    y_ret = numpy_kde_1d(x_vals, xs, bw_scale=1.25)

    ax.plot(xs, y_all, color="#94A3B8", lw=1.55, ls="-", zorder=2)

    verts, cols = [], []
    for i in range(len(xs) - 1):
        xm = 0.5 * (xs[i] + xs[i + 1])
        verts.append([(xs[i], 0.0), (xs[i], y_ret[i]), (xs[i + 1], y_ret[i + 1]), (xs[i + 1], 0.0)])
        cols.append(cmap(norm(xm)))
    poly = PolyCollection(verts, facecolors=cols, edgecolors="none", zorder=3)
    ax.add_collection(poly)
    ax.plot(xs, y_ret, color="#111111", lw=1.30, zorder=4)

    med = float(np.median(x_vals))
    mu = float(np.mean(x_vals))
    ax.axvline(med, color="#111111", lw=1.05, ls="-", alpha=0.82, zorder=5)
    ax.text(0.985, 0.96, f"{tag}\nMean {mu:.1f} · Med. {med:.1f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=10.6, fontweight="bold", color="#111827", linespacing=1.14)

    ymax = max(y_all.max(), y_ret.max()) * 1.25
    ax.set_xlim(0.0, 50.0); ax.set_ylim(0.0, ymax)
    ax.set_yticks([])
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    if show_xlabel:
        ax.set_xlabel(r"Topsoil SOC (g kg$^{-1}$)", fontsize=12.8, fontweight="bold", labelpad=5)
        ax.tick_params(axis="x", labelsize=11.2, direction="out", length=3.6, width=0.95)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=2.8, width=0.90)
    if show_ylabel:
        ax.set_ylabel("Density", fontsize=12.4, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.05); ax.spines["bottom"].set_linewidth(1.05)


def draw_retention_bars(ax_b: plt.Axes, ret_pct: float, atl_pct: float, med_pct: float,
                        show_xlabel: bool = False) -> None:
    cats = ["Med.", "Atl.", "EU"]
    vals = [med_pct, atl_pct, ret_pct]
    cols = ["#DF6B3B", "#B03052", "#4A1942"]
    y = np.arange(3)

    ax_b.barh(y, [100.0, 100.0, 100.0], height=0.60, color="#EFECE7", edgecolor="none", zorder=1)
    ax_b.barh(y, vals, height=0.60, color=cols, edgecolor="#1F2937", lw=0.85, zorder=3)

    for yi, v in zip(y, vals):
        if v >= 58.0:
            ax_b.text(v - 3.5, yi, f"{v:.1f}%", ha="right", va="center",
                      fontsize=10.0, fontweight="bold", color="white", zorder=5)
        else:
            ax_b.text(v + 3.5, yi, f"{v:.1f}%", ha="left", va="center",
                      fontsize=10.0, fontweight="bold", color="#111827", zorder=5)

    ax_b.set_xlim(0.0, 105.0); ax_b.set_ylim(-0.55, 2.55)
    ax_b.set_yticks(y); ax_b.set_yticklabels(cats, fontsize=10.8, fontweight="bold")
    ax_b.set_xticks([0, 50, 100])
    if show_xlabel:
        ax_b.set_xlabel("Retained (%)", fontsize=12.8, fontweight="bold", labelpad=5)
        ax_b.tick_params(axis="x", labelsize=11.2, direction="out", length=3.6, width=0.95)
    else:
        ax_b.set_xticklabels([])
        ax_b.tick_params(axis="x", length=2.8, width=0.90)
    ax_b.tick_params(axis="y", length=0, pad=3.5)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_linewidth(1.05); ax_b.spines["bottom"].set_linewidth(1.05)


def main() -> None:
    sl.apply_rse_style(base_size=12.0)
    targets = pd.read_parquet(sl.DERIVED_DIR / "lucas_targets.parquet")
    comps = pd.read_parquet(sl.DERIVED_DIR / "lucas_composites.parquet")
    df = targets.merge(comps, on="sample_id")
    df = df[df["is_mineral"]].reset_index(drop=True)

    ne_zip = sl.CACHE_DIR / "ne_50m_admin_0_countries.zip"
    world = gpd.read_file(f"zip://{ne_zip}").cx[-22:46, 30:74].to_crs("EPSG:3035")
    iso_col = "ISO_A2_EH" if "ISO_A2_EH" in world.columns else "ISO_A2"
    eu_land = world[world[iso_col].isin(EU28_ISO)]
    other_land = world[~world[iso_col].isin(EU28_ISO)]

    pts_gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs="EPSG:4326").to_crs("EPSG:3035")
    xs_pt = pts_gdf.geometry.x.to_numpy()
    ys_pt = pts_gdf.geometry.y.to_numpy()
    soc_all = df["soc_g_kg"].to_numpy(dtype=float)

    cmap_soc = plt.get_cmap("inferno_r")
    norm_soc = mpl.colors.Normalize(vmin=5.0, vmax=38.0)

    atl_idx = (df["bioregion"] == "Atlantic_West").to_numpy()
    med_idx = (df["bioregion"] == "Mediterranean").to_numpy()

    m_nm = df["N_moderate_nobs"].to_numpy() > 0
    m_ns = df["N_strict_nobs"].to_numpy() > 0
    m_h1 = df["H1_L1_Best_nobs"].to_numpy() > 0
    regimes = [
        ("a", "C0", np.ones(len(df), dtype=bool), 100.0, 100.0, 100.0),
        ("b", "N-mod", m_nm, float(100.0 * m_nm.mean()), float(100.0 * m_nm[atl_idx].mean()), float(100.0 * m_nm[med_idx].mean())),
        ("c", "N-strict", m_ns, float(100.0 * m_ns.mean()), float(100.0 * m_ns[atl_idx].mean()), float(100.0 * m_ns[med_idx].mean())),
        ("d", "H1", m_h1, float(100.0 * m_h1.mean()), float(100.0 * m_h1[atl_idx].mean()), float(100.0 * m_h1[med_idx].mean())),
    ]

    # Much more compact height! Colorbar + legend sit cleanly on RIGHT vertical sidebar!
    fig = plt.figure(figsize=(11.10, 9.70))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.075, hspace=0.115,
                              left=0.062, right=0.878, top=0.946, bottom=0.065)

    y_lo, y_hi = 1.36e6, 5.14e6
    x_center = 4.50e6

    map_axes = []
    bot_axes = []
    for idx, (letter, tag, mask, ret_pct, atl_pct, med_pct) in enumerate(regimes):
        row, col = divmod(idx, 2)
        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[row, col],
                                                 height_ratios=[3.35, 1.05], hspace=0.048)
        ax_m = fig.add_subplot(inner[0])
        bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=inner[1],
                                               width_ratios=[1.54, 1.0], wspace=0.28)
        ax_d = fig.add_subplot(bot[0])
        ax_b = fig.add_subplot(bot[1])
        map_axes.append(ax_m)
        bot_axes.append(ax_d)

        ax_m.set_facecolor("#C6E2EF")
        other_land.plot(ax=ax_m, color="#E4E4E4", edgecolor="#8A949E", lw=0.40, zorder=1)
        eu_land.plot(ax=ax_m, color="#FFFFFF", edgecolor="#4B5563", lw=0.50, zorder=2)

        if (~mask).any():
            ax_m.scatter(xs_pt[~mask], ys_pt[~mask], s=4.2, c="#B8C2CC", alpha=0.60,
                         linewidths=0, marker="s", rasterized=True, zorder=3)
        ret_idx = np.where(mask)[0]
        order = ret_idx[np.argsort(soc_all[ret_idx])]
        ax_m.scatter(xs_pt[order], ys_pt[order], s=5.2, c=soc_all[order], cmap=cmap_soc, norm=norm_soc,
                     alpha=0.92, linewidths=0, marker="s", rasterized=True, zorder=4)

        # Compute EXACT xlim from ax_m physical box ratio so ax_m fills 100.000% width PIXEL-FLUSH with ax_d & ax_b!
        pos_m = ax_m.get_position()
        box_aspect = (pos_m.width * fig.get_figwidth()) / (pos_m.height * fig.get_figheight())
        half_dx = 0.5 * (y_hi - y_lo) * box_aspect
        ax_m.set_xlim(x_center - half_dx, x_center + half_dx)
        ax_m.set_ylim(y_lo, y_hi)
        ax_m.set_aspect("equal", adjustable="datalim")
        ax_m.set_xticks([]); ax_m.set_yticks([])
        ax_m.set_xlabel(""); ax_m.set_ylabel("")
        draw_laea_graticules(ax_m, label_left=(col == 0), label_top=(row == 0))
        for sp in ax_m.spines.values():
            sp.set_edgecolor("#111111"); sp.set_linewidth(1.15)

        ax_m.text(0.00, 1.064 if row == 0 else 1.018, f"({letter})", transform=ax_m.transAxes,
                  ha="left", va="bottom", fontsize=16.0, fontweight="bold", color="#111111")

        if idx == 0:
            sl.draw_compass_rose(ax_m, x=0.088, y=0.225, size=0.112)
            sl.draw_segmented_scalebar(ax_m, length_data=1_000_000.0, end_label="1,000 km", mid_label="",
                                       x_frac=0.036, y_frac=0.042, n_seg=2, bar_h_frac=0.022, fontsize=10.6)

        draw_gradient_density(ax_d, tag, soc_all[mask], soc_all, cmap_soc, norm_soc,
                              show_xlabel=(row == 1), show_ylabel=(col == 0))
        draw_retention_bars(ax_b, ret_pct, atl_pct, med_pct, show_xlabel=(row == 1))

    # Right vertical sidebar: EXACT pixel-flush alignment from top of map (b) to bottom of map (d)!
    fig.canvas.draw()
    p_top_map = map_axes[1].get_position()
    p_bot_map = map_axes[3].get_position()
    p_bot_sub = bot_axes[3].get_position()
    cb_top = p_top_map.y1
    cb_bot = p_bot_map.y0
    cax = fig.add_axes([0.898, cb_bot, 0.022, cb_top - cb_bot])
    sm = mpl.cm.ScalarMappable(cmap=cmap_soc, norm=norm_soc); sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.outline.set_linewidth(1.0); cb.outline.set_edgecolor("#111111")
    cb.set_ticks([10, 20, 30, 38])
    cb.set_ticklabels(["10", "20", "30", "38+"])
    cb.ax.tick_params(labelsize=11.4, length=3.4, pad=3.0)
    cb.set_label(r"Retained SOC (g kg$^{-1}$)", fontsize=12.6, fontweight="bold", labelpad=6)

    handles = [
        plt.Line2D([], [], color="none", marker="s", markersize=9.5, markerfacecolor="#B8C2CC",
                   markeredgecolor="#4B5563", markeredgewidth=0.85, label="Excluded\nsite"),
        plt.Line2D([], [], color="#94A3B8", lw=2.0, ls="-", label="Full C0\ndensity"),
    ]
    fig.legend(handles=handles, loc="center left",
               bbox_to_anchor=(0.886, 0.5 * (p_bot_sub.y0 + p_bot_sub.y1)),
               ncol=1, frameon=False, fontsize=11.4, labelspacing=0.85, handletextpad=0.45, handlelength=1.4)

    sl.save_fig(fig, "Fig02_europe_retention_maps", dpi=600)


if __name__ == "__main__":
    main()
