#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig07_shap_beeswarm.py
Substantially enlarged crisp Times New Roman Bold typography across beeswarm AND
inner/outer sunburst donut rings (600 DPI).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


CLEAN_SHORT = {
    "B2": "B2 (490 nm)", "B3": "B3 (560 nm)", "B4": "B4 (665 nm)", "B5": "B5 (705 nm)",
    "B6": "B6 (740 nm)", "B7": "B7 (783 nm)", "B8": "B8 (842 nm)", "B8A": "B8A (865 nm)",
    "B11": "B11 (1610 nm)", "B12": "B12 (2190 nm)",
    "comp_NDVI": "NDVI", "comp_BSI": "BSI", "comp_DBSI": "DBSI", "comp_NBR2": "NBR2",
    "comp_EVI": "EVI", "comp_SAVI": "SAVI", "comp_NDWI": "NDWI", "comp_BI": "BI",
    "DSM_m": "Elevation", "DSM_slope_deg": "Slope",
    "wc_MAP_mm": "BIO12 (MAP)", "wc_MAT_C": "BIO1 (MAT)", "wc_MDR_C": "BIO2 (MDR)",
    "wc_bio4_catalog_index": "BIO4 (Tseas)", "wc_dryquarter_mm": "BIO17 (PdryQ)",
    "wc_isothermality_pct": "BIO3 (Iso)", "wc_maxwarm_C": "BIO5 (Tmax)", "wc_mincold_C": "BIO6 (Tmin)",
    "wc_precip_cv": "BIO15 (Pseas)", "wc_wetquarter_mm": "BIO16 (PwetQ)",
    "q_n_obs": r"$N_{\mathrm{obs}}$", "q_S_max": r"$S_{\max}$", "q_S_mean": r"$\bar{S}$",
    "q_H_w": r"$H_w$", "q_min_NDVI": "min NDVI", "q_min_NBR2": "min NBR2", "q_max_BSI": "max BSI",
}

RING_SHORT = {
    "B6": "B6", "B8A": "B8A", "comp_BSI": "BSI", "comp_NBR2": "NBR2", "comp_NDWI": "NDWI",
    "DSM_m": "Elev.", "DSM_slope_deg": "Slope",
    "wc_MAT_C": "BIO1", "wc_MDR_C": "BIO2", "wc_bio4_catalog_index": "BIO4",
    "wc_dryquarter_mm": "BIO17", "wc_wetquarter_mm": "BIO16", "wc_MAP_mm": "BIO12",
    "wc_precip_cv": "BIO15", "wc_isothermality_pct": "BIO3", "wc_maxwarm_C": "BIO5", "wc_mincold_C": "BIO6",
    "q_n_obs": r"$N_{\mathrm{obs}}$", "q_S_max": r"$S_{\max}$", "q_S_mean": r"$\bar{S}$",
    "q_H_w": r"$H_w$", "q_min_NDVI": "min NDVI", "q_min_NBR2": "min NBR2", "q_max_BSI": "max BSI",
}

DOMAIN_SPEC = [
    ("Climate",              "Climate",       "#F48952"),
    ("Quality Metadata (Q)", "Quality (Q)",   "#5CC2A3"),
    ("Optical Bands",        "Optical bands", "#7E93C9"),
    ("Composite Indices",    "Indices",       "#D97ED9"),
    ("Topography",           "Topography",    "#E9BA57"),
]


def classify_feat(f: str) -> str:
    if f.startswith("wc_"):
        return "Climate"
    if f.startswith("q_"):
        return "Quality Metadata (Q)"
    if f.startswith("B") and f[1:2].isdigit():
        return "Optical Bands"
    if f.startswith("comp_"):
        return "Composite Indices"
    return "Topography"


def lighten(hex_col: str, factor: float) -> tuple[float, float, float]:
    r, g, b = mcolors.to_rgb(hex_col)
    return (r + (1.0 - r) * factor, g + (1.0 - g) * factor, b + (1.0 - b) * factor)


def draw_zhang_row(ax_bee: plt.Axes, ax_sun: plt.Axes, df_shap: pd.DataFrame, imp_df: pd.DataFrame,
                   cmap: mpl.colors.Colormap, xlabel: str, letter: str, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    feats = imp_df["feature"].tolist()[::-1]

    ax_bee.axvline(0.0, color="#1F2937", lw=1.15, zorder=2)

    all_sv = []
    for row_i, feat in enumerate(feats):
        sv_full = df_shap[f"shap_{feat}"].to_numpy(dtype=np.float64)
        fv_full = df_shap[f"val_{feat}"].to_numpy(dtype=np.float64)
        ok = np.isfinite(sv_full) & np.isfinite(fv_full)
        sv, fv = sv_full[ok], fv_full[ok]
        if len(sv) > 2200:
            idx = rng.choice(len(sv), size=2200, replace=False)
            sv, fv = sv[idx], fv[idx]
        all_sv.append(sv)
        lo, hi = np.percentile(fv, [2, 98])
        fn = np.clip((fv - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        cnts, edges = np.histogram(sv, bins=55)
        bi = np.clip(np.digitize(sv, edges) - 1, 0, 54)
        lw = cnts[bi] / max(cnts.max(), 1)
        jit = rng.uniform(-0.30, 0.30, size=len(sv)) * (0.14 + 0.86 * np.sqrt(lw))
        ax_bee.scatter(sv, row_i + jit, c=fn, cmap=cmap, vmin=0, vmax=1, s=5.5, alpha=0.72,
                       edgecolors="none", rasterized=True, zorder=3)

    cat_sv = np.concatenate(all_sv)
    xlo, xhi = np.percentile(cat_sv, [0.25, 99.75])
    span = xhi - xlo
    left_lim = xlo - 0.44 * span
    right_lim = xhi + 0.08 * span
    ax_bee.set_xlim(left_lim, right_lim)
    ax_bee.set_ylim(-0.65, len(feats) - 0.35)

    num_x = left_lim + 0.022 * (right_lim - left_lim)
    for row_i, feat in enumerate(feats):
        pct = float(imp_df.loc[imp_df["feature"] == feat, "pct_total_shap"].iloc[0])
        is_q = feat.startswith("q_")
        ax_bee.text(num_x, row_i, f"{pct:.1f}%", ha="left", va="center", fontsize=11.4,
                    fontweight="bold", color="#0D7A6C" if is_q else "#374151", zorder=6)

    ax_bee.set_yticks(np.arange(len(feats)))
    ax_bee.set_yticklabels([CLEAN_SHORT.get(f, f) for f in feats], fontsize=12.0)
    for tl, f in zip(ax_bee.get_yticklabels(), feats):
        if f.startswith("q_"):
            tl.set_fontweight("bold")
            tl.set_color("#0D7A6C")

    ax_bee.set_xlabel(xlabel, fontsize=13.6, fontweight="bold", labelpad=5)
    for sp in ax_bee.spines.values():
        sp.set_edgecolor("#1F2937"); sp.set_linewidth(1.10)
    ax_bee.tick_params(direction="out", length=3.8, width=1.0, labelsize=11.8)
    sl.add_panel_label(ax_bee, letter, x=-0.01, y=1.022, fontsize=16.5)

    # Right: Large 2-Layer Sunburst Donut with MUCH BIGGER bold typography inside both rings!
    inner_vals, inner_cols, inner_lbls = [], [], []
    outer_vals, outer_cols, outer_lbls = [], [], []
    for dom_key, dom_lbl, dom_col in DOMAIN_SPEC:
        sub_df = imp_df[imp_df["feature"].apply(classify_feat) == dom_key].sort_values("pct_total_shap", ascending=False)
        if len(sub_df) == 0:
            continue
        dom_sum = float(sub_df["pct_total_shap"].sum())
        inner_vals.append(dom_sum); inner_cols.append(dom_col); inner_lbls.append(f"{dom_sum:.1f}%")
        n_sub = len(sub_df)
        for k_i, (_, r_f) in enumerate(sub_df.iterrows()):
            outer_vals.append(float(r_f["pct_total_shap"]))
            # Uniform crisp tint matching the exact parent domain legend color (zero mysterious pale shades!)
            outer_cols.append(lighten(dom_col, 0.14))
            outer_lbls.append((RING_SHORT.get(r_f["feature"], r_f["feature"]), float(r_f["pct_total_shap"])))

    wedges_out, _ = ax_sun.pie(
        outer_vals, radius=1.04, colors=outer_cols, startangle=90, counterclock=False,
        wedgeprops=dict(width=0.49, edgecolor="white", linewidth=1.25),
    )
    wedges_in, _ = ax_sun.pie(
        inner_vals, radius=0.55, colors=inner_cols, startangle=90, counterclock=False,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=1.45),
    )

    for w, lbl, val in zip(wedges_in, inner_lbls, inner_vals):
        ang = 0.5 * (w.theta1 + w.theta2)
        rad = np.deg2rad(ang)
        r_txt = 0.30 if val >= 14 else 0.37
        ax_sun.text(r_txt * np.cos(rad), r_txt * np.sin(rad), lbl,
                    ha="center", va="center", fontsize=13.6 if val >= 14 else 11.4,
                    fontweight="bold", color="#111827", zorder=8)

    for w, (fnm, pct) in zip(wedges_out, outer_lbls):
        span_deg = w.theta2 - w.theta1
        ang = 0.5 * (w.theta1 + w.theta2)
        rad = np.deg2rad(ang)
        if span_deg >= 26.0:
            tang = (ang - 90.0) % 360.0
            if 90.0 < tang < 270.0:
                tang = (tang + 180.0) % 360.0
            txt = f"{fnm}\n({pct:.1f}%)"
            ax_sun.text(0.795 * np.cos(rad), 0.795 * np.sin(rad), txt,
                        ha="center", va="center", rotation=tang, rotation_mode="anchor",
                        fontsize=11.6, fontweight="bold",
                        color="#111827", linespacing=1.03, zorder=8)
        elif span_deg >= 9.0:
            rot = ang + 180 if 90 < (ang % 360) < 270 else ang
            ax_sun.text(0.795 * np.cos(rad), 0.795 * np.sin(rad), fnm,
                        ha="center", va="center", rotation=rot, rotation_mode="anchor",
                        fontsize=11.0, fontweight="bold", color="#111827", zorder=8)

    ax_sun.set_xlim(-1.07, 1.07); ax_sun.set_ylim(-1.07, 1.07)
    ax_sun.set_aspect("equal")


def main() -> None:
    sl.apply_rse_style(base_size=12.2)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "zhang_shap", ["#F8CC38", "#F19B55", "#C86A8C", "#7E3AF2", "#4C1D95"], N=256
    )

    df_soc = pd.read_parquet(sl.DERIVED_DIR / "09_oof_shap_vif5_soc_conc.parquet")
    df_socs = pd.read_parquet(sl.DERIVED_DIR / "09_oof_shap_vif5_socs_all.parquet")
    imp_soc = pd.read_csv(sl.RESULTS_DIR / "09_shap_importance_vif5_soc_conc.csv")
    imp_socs = pd.read_csv(sl.RESULTS_DIR / "09_shap_importance_vif5_socs_all.csv")

    fig = plt.figure(figsize=(10.20, 9.60))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.10, 1.18], wspace=0.03, hspace=0.28,
                          left=0.215, right=0.990, top=0.955, bottom=0.132)
    ax_a1, ax_a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_b1, ax_b2 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    draw_zhang_row(ax_a1, ax_a2, df_soc, imp_soc, cmap, r"SHAP value (g kg$^{-1}$)", "a", seed=42)
    draw_zhang_row(ax_b1, ax_b2, df_socs, imp_socs, cmap, r"SHAP value (Mg C ha$^{-1}$)", "b", seed=43)

    cax = fig.add_axes([0.230, 0.038, 0.235, 0.018])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=mpl.colors.Normalize(0, 1), orientation="horizontal")
    cb.outline.set_linewidth(0.9); cb.outline.set_edgecolor("#1F2937")
    cb.set_ticks([0.04, 0.96]); cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=12.0, length=0, pad=3)
    fig.text(0.216, 0.047, "Feature value", ha="right", va="center", fontsize=12.8, fontweight="bold", color="#111827")

    handles = [mpatches.Patch(facecolor=col, edgecolor="none", label=lbl) for _, lbl, col in DOMAIN_SPEC]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.745, 0.008),
               frameon=False, fontsize=12.4, columnspacing=0.95, handletextpad=0.40, handlelength=1.2)

    sl.save_fig(fig, "Fig07_shap_beeswarm", dpi=600)


if __name__ == "__main__":
    main()
