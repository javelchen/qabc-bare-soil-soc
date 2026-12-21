#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig08_suining_maps.py
Compact, zero-wasted-whitespace 10 m Suining spatial maps (600 DPI):
  - Tightened figure height & row spacing to eliminate excess blank gap between rows & legend
  - ZERO overlaid summary text boxes inside maps (all metrics cleanly in caption)
  - ZERO diagonal hatch stripes and ZERO dotted/dashed gridlines
  - Substantially enlarged crisp Times New Roman Bold typography across every label and tick.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


def read_masked(path: Path) -> tuple[np.ndarray, list[float]]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        b = src.bounds
    if nd is not None:
        arr[arr == nd] = np.nan
    return arr, [b.left, b.right, b.bottom, b.top]


def main() -> None:
    sl.apply_rse_style(base_size=12.2)
    map_dir = sl.CACHE_DIR / "suining_10m_maps"

    nobs_ns, ext = read_masked(map_dir / "suining_nobs_Nstrict_10m.tif")
    void_code, _ = read_masked(map_dir / "suining_void_code_10m.tif")
    soc_q, _ = read_masked(map_dir / "suining_soc_QABC_Q_10m.tif")
    pi90_w, _ = read_masked(map_dir / "suining_conformal_pi90_width_10m.tif")
    aoa, _ = read_masked(map_dir / "suining_AOA_10m.tif")

    # Tight vertical geometry matching exact Suining raster aspect ratio (ZERO excess blank row gap!)
    fig, axes = plt.subplots(2, 2, figsize=(9.80, 7.25), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.35, hspace=0.065, left=0.118, right=0.885, top=0.978, bottom=0.145)
    non_crop_bg = "#FFFFFF"

    ax = axes[0, 0]; ax.set_facecolor(non_crop_bg)
    cmap_a = plt.get_cmap("YlGnBu").copy(); cmap_a.set_bad(alpha=0.0)
    vmax_a = max(6.0, float(np.nanpercentile(nobs_ns, 99)))
    im_a = ax.imshow(nobs_ns, extent=ext, origin="upper", cmap=cmap_a, vmin=0, vmax=vmax_a, interpolation="nearest")
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.046, pad=0.028, shrink=0.95)
    cb_a.outline.set_linewidth(0.9); cb_a.outline.set_edgecolor("#111111")
    cb_a.set_label("N-strict passing dates", fontsize=12.6, fontweight="bold", labelpad=5)
    cb_a.ax.tick_params(labelsize=11.2, direction="out", length=3.2)

    ax = axes[0, 1]; ax.set_facecolor(non_crop_bg)
    cmap_b = mpl.colors.ListedColormap(["#1C3D52", "#5FA8D3", "#F6A641", "#C83E3B"]).copy()
    cmap_b.set_bad(alpha=0.0)
    norm_b = mpl.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_b.N)
    im_b = ax.imshow(void_code, extent=ext, origin="upper", cmap=cmap_b, norm=norm_b, interpolation="nearest")
    cb_b = fig.colorbar(im_b, ax=ax, fraction=0.046, pad=0.028, shrink=0.95, ticks=[0, 1, 2, 3])
    cb_b.outline.set_linewidth(0.9); cb_b.outline.set_edgecolor("#111111")
    cb_b.ax.set_yticklabels(["H1", "H2\nonly", "H3–H4", "Never\nbare"], fontsize=10.6)
    cb_b.ax.tick_params(length=0, pad=3.5)
    cb_b.set_label("Strictest tier passed", fontsize=12.6, fontweight="bold", labelpad=5)

    ax = axes[1, 0]; ax.set_facecolor(non_crop_bg)
    cmap_c = plt.get_cmap("inferno_r").copy(); cmap_c.set_bad(alpha=0.0)
    vmin_c, vmax_c = float(np.nanpercentile(soc_q, 2)), float(np.nanpercentile(soc_q, 98))
    im_c = ax.imshow(soc_q, extent=ext, origin="upper", cmap=cmap_c, vmin=vmin_c, vmax=vmax_c, interpolation="nearest")
    cb_c = fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.028, shrink=0.95)
    cb_c.outline.set_linewidth(0.9); cb_c.outline.set_edgecolor("#111111")
    cb_c.set_label(r"SOC equiv. (g kg$^{-1}$)", fontsize=12.6, fontweight="bold", labelpad=5)
    cb_c.ax.tick_params(labelsize=11.2, direction="out", length=3.2)

    ax = axes[1, 1]; ax.set_facecolor(non_crop_bg)
    cmap_d = plt.get_cmap("magma_r").copy(); cmap_d.set_bad(alpha=0.0)
    vmin_d, vmax_d = float(np.nanpercentile(pi90_w, 2)), float(np.nanpercentile(pi90_w, 98))
    im_d = ax.imshow(pi90_w, extent=ext, origin="upper", cmap=cmap_d, vmin=vmin_d, vmax=vmax_d, interpolation="nearest")
    out_aoa = np.where(np.isfinite(aoa) & (aoa < 0.5), 1.0, 0.0)
    ny, nx = aoa.shape
    xs = np.linspace(ext[0] + 5, ext[1] - 5, nx)
    ys = np.linspace(ext[3] - 5, ext[2] + 5, ny)
    ax.contourf(xs, ys, out_aoa, levels=[0.5, 1.5], colors=["#CBD5E17A"], zorder=4)
    ax.contour(xs, ys, out_aoa, levels=[0.5], colors=["#111111"], linewidths=0.90, zorder=5)
    cb_d = fig.colorbar(im_d, ax=ax, fraction=0.046, pad=0.028, shrink=0.95)
    cb_d.outline.set_linewidth(0.9); cb_d.outline.set_edgecolor("#111111")
    cb_d.set_label(r"90% PI width (g kg$^{-1}$)", fontsize=12.6, fontweight="bold", labelpad=5)
    cb_d.ax.tick_params(labelsize=11.2, direction="out", length=3.2)

    for ax, letter in zip(axes.ravel(), ["a", "b", "c", "d"]):
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
        ax.xaxis.set_major_locator(mticker.MultipleLocator(800))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(600))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.1f}"))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.1f}"))
        ax.tick_params(direction="in", top=True, right=True, length=4.0, width=0.95, labelsize=11.4)
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111"); sp.set_linewidth(1.10)
        ax.grid(False)
        sl.add_panel_label(ax, letter, inside=True, fontsize=15.8)
        if letter == "a":
            sl.draw_compass_rose(ax, x=0.910, y=0.840, size=0.112)
        if letter == "c":
            sl.draw_segmented_scalebar(ax, length_data=500.0, end_label="500 m", mid_label="",
                                       x_frac=0.038, y_frac=0.044, n_seg=2, bar_h_frac=0.022, fontsize=10.8)

    axes[1, 0].set_xlabel("UTM Easting (km, EPSG:32650)", fontsize=13.2, fontweight="bold", labelpad=5)
    axes[1, 1].set_xlabel("UTM Easting (km, EPSG:32650)", fontsize=13.2, fontweight="bold", labelpad=5)
    axes[0, 0].set_ylabel("UTM Northing (km, EPSG:32650)", fontsize=13.2, fontweight="bold", labelpad=5)
    axes[1, 0].set_ylabel("UTM Northing (km, EPSG:32650)", fontsize=13.2, fontweight="bold", labelpad=5)

    handles = [
        mpatches.Patch(facecolor="#FFFFFF", edgecolor="#334155", lw=1.3, label="Non-cropland mask"),
        mpatches.Patch(facecolor="#CBD5E1", edgecolor="#111111", lw=1.2, label="Outside AOA (DI > threshold; outlined)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.485, 0.015),
               frameon=False, fontsize=12.6, columnspacing=1.8, handletextpad=0.50)

    sl.save_fig(fig, "Fig08_suining_10m_maps", dpi=600)


if __name__ == "__main__":
    main()
