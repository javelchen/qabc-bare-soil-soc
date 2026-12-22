#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig01_roadmap.py
Publication-grade, 100%-real-data Graphical Abstract & Fig. 1 (600 DPI, 100% Times New Roman Bold):
  - Real high-res satellite RGB backdrops on ALL Suining 10 m maps (GA Band 3 & Fig. 1 Row 3)
    AND on both Suining (n=208) & Baima (n=65) field-sampling maps (Fig. 1 Row 1)
  - Graphical Abstract right column upgraded from pure-text cards to 3 real data/map visuals
    (Selection-bias collapse bars, Continental R² comparison, 10 m PI/AOA satellite map + coverage bars)
  - Fig. 1 Row 1 top-right upgraded to 2 real data mini-plots (Bias Isolation forest & Sobol S_T bars)
  - Fig. 1 Row 2 left: fixed S_t / w_t labelpad so ZERO spine overlap
  - Fig. 1 Row 2 right: visual + authentic model schematics (decision tree, MLP graph, real Matérn kernel)
    converging via NNLS Meta-Stacking into a REAL 1:1 observed-vs-predicted stacked SOC scatter plot
  - 100% sharp 90° borders, zero dashed lines, zero abrupt colored edge bars.
"""
from __future__ import annotations


import os
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from matplotlib.transforms import Affine2D
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


INK = "#111827"
SLATE = "#374151"
FRAME_EC = "#1E293B"
SUB_EC = "#334155"
GOLD = "#F4B950"
ORANGE = "#DF6B3B"
CRIMSON = "#A82846"
PLUM = "#4A1942"
HDR_BG = "#F3F4F6"
SUB_BG = "#F6F7F9"

RAW_S2_DIR = Path(os.environ.get("QABC_DATA_DIR", "./data")) / "map_v5_10m" / "daily_raw"
ANALYSIS_CSV = Path(os.environ.get("QABC_DATA_DIR", "./data")) / "annual_v3" / "analysis_table.csv"


def crisp_box(ax, x, y, w, h, fc="#FFFFFF", ec=FRAME_EC, lw=1.60, ls="-", z=3):
    p = mpatches.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(p)
    return p


def sarrow(ax, x0, y0, x1, y1, col=FRAME_EC, lw=1.65, ms=10.5, ls="-", rad=0.0, z=10):
    cs = f"arc3,rad={rad}" if rad != 0.0 else None
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=f"-|>,head_length={ms/14:.2f},head_width={ms/22:.2f}",
            lw=lw, color=col, linestyle=ls, shrinkA=0, shrinkB=0,
            **({"connectionstyle": cs} if cs else {}),
        ),
        zorder=z,
    )


def down_chevrons(ax, cx, cy, col=FRAME_EC, size=0.0118, z=10):
    for dy in (0.0045, -0.0045):
        y = cy + dy
        poly = [
            (cx - size, y + size * 0.55),
            (cx, y - size * 0.40),
            (cx + size, y + size * 0.55),
            (cx + size, y + size * 0.15),
            (cx, y - size * 0.80),
            (cx - size, y + size * 0.15),
        ]
        ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=col, edgecolor="none", zorder=z))


def draw_plus(ax, cx, cy, s=0.0122, fc=FRAME_EC, ec=INK, z=10):
    t = s * 0.35
    ax.add_patch(mpatches.Rectangle((cx - t, cy - s), 2 * t, 2 * s, fc=fc, ec=ec, lw=0.80, zorder=z))
    ax.add_patch(mpatches.Rectangle((cx - s, cy - t), 2 * s, 2 * t, fc=fc, ec=ec, lw=0.80, zorder=z))
    ax.add_patch(mpatches.Rectangle((cx - t * 0.86, cy - t * 0.86), 1.72 * t, 1.72 * t, fc=fc, ec="none", zorder=z + 1))


def load_real_s2_rgb_scenes() -> list[tuple[str, np.ndarray]]:
    scene_specs = [
        ("Mar (Wheat)", "days_028_2020-03-12_2020-03-27", "d20200320"),
        ("Jun (Bare soil)", "days_056_2020-05-24_2020-06-08", "d20200608"),
        ("Oct (Bare soil)", "days_112_2020-10-13_2020-10-28", "d20201023"),
    ]
    out = []
    for lbl, fname, dt in scene_specs:
        jf = RAW_S2_DIR / f"{fname}.bands.json"
        tf = RAW_S2_DIR / f"{fname}.tif"
        bnames = json.loads(jf.read_text(encoding="utf-8"))["bands"]
        i4 = bnames.index(f"{dt}_B4") + 1
        i3 = bnames.index(f"{dt}_B3") + 1
        i2 = bnames.index(f"{dt}_B2") + 1
        with rasterio.open(tf) as src:
            r = src.read(i4).astype(np.float32) * 0.0001
            g = src.read(i3).astype(np.float32) * 0.0001
            b = src.read(i2).astype(np.float32) * 0.0001
        r_c, g_c, b_c = r[32:208, 42:218], g[32:208, 42:218], b[32:208, 42:218]
        rgb = np.stack([r_c, g_c, b_c], axis=-1)
        rgb = np.nan_to_num(rgb, nan=0.12)
        rgb = np.clip((rgb - 0.020) / 0.245, 0.0, 1.0) ** 0.85
        out.append((lbl, rgb))
    return out


def draw_real_s2_cube(ax, scenes: list[tuple[str, np.ndarray]], x0: float, y0: float,
                      tile_w: float, tile_h: float, dx: float = 0.015, dy: float = -0.011,
                      skew_y: float = 0.14, z_base: int = 5) -> None:
    for i, (lbl, rgb) in enumerate(scenes):
        xi = x0 + i * dx
        yi = y0 + (len(scenes) - 1 - i) * (-dy)
        trans_shear = (
            Affine2D()
            .scale(tile_w, tile_h)
            .skew_deg(0.0, np.degrees(np.arctan(skew_y)))
            .translate(xi, yi)
            + ax.transData
        )
        ax.imshow(
            rgb, extent=[0.0, 1.0, 0.0, 1.0], origin="upper", aspect="auto",
            interpolation="bilinear", transform=trans_shear, zorder=z_base + i * 2,
        )
        corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        poly_pts = [(xi + cx * tile_w, yi + cy * tile_h + (cx * tile_w) * skew_y) for cx, cy in corners]
        ax.add_patch(mpatches.Polygon(poly_pts, closed=True, facecolor="none", edgecolor="white",
                                      linewidth=1.9, zorder=z_base + i * 2 + 0.6))
        ax.add_patch(mpatches.Polygon(poly_pts, closed=True, facecolor="none", edgecolor=FRAME_EC,
                                      linewidth=1.20, zorder=z_base + i * 2 + 1.0))
    ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.0); ax.set_aspect("auto")


def load_real_demo_data() -> dict:
    j05 = json.loads((sl.RESULTS_DIR / "05_selection_bias.json").read_text(encoding="utf-8"))
    j06 = json.loads((sl.RESULTS_DIR / "06_composite_benchmark.json").read_text(encoding="utf-8"))
    j06b = json.loads((sl.RESULTS_DIR / "06b_cohortC_cluster_bootstrap.json").read_text(encoding="utf-8"))
    j07 = json.loads((sl.RESULTS_DIR / "07_weight_sensitivity_full.json").read_text(encoding="utf-8"))
    j08 = json.loads((sl.RESULTS_DIR / "08_model_benchmark.json").read_text(encoding="utf-8"))

    bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    wl_nm = np.array([490, 560, 665, 705, 740, 783, 842, 865, 1610, 2190], dtype=float)
    daily = pd.read_parquet(
        sl.CACHE_DIR / "lucas_daily_8idx.parquet",
        columns=["sample_id", "utc_date", "NDVI", "BSI", "DBSI", "NBR2", "EVI", "SAVI", "NDWI", "BI"] + bands,
    )
    bare_m = (daily["NDVI"] < 0.15) & (daily["NBR2"] < 0.05) & (daily["NDWI"] < -0.05)
    veg_m = (daily["NDVI"] > 0.65) & (daily["NDWI"] < -0.05)
    spec_bare = np.array([float(daily.loc[bare_m, b].mean()) for b in bands])
    spec_veg = np.array([float(daily.loc[veg_m, b].mean()) for b in bands])

    idx_cols = ["NDVI", "BSI", "DBSI", "NBR2", "EVI", "SAVI", "NDWI", "BI"]
    inv_cols = {"NDVI", "NBR2", "EVI", "SAVI", "NDWI"}
    wts = {"NDVI": 0.20, "BSI": 0.20, "DBSI": 0.15, "NBR2": 0.10, "EVI": 0.10, "SAVI": 0.10, "NDWI": 0.05, "BI": 0.10}
    q01, q99 = daily[idx_cols].quantile(0.01), daily[idx_cols].quantile(0.99)
    cnts = daily.groupby("sample_id").size()
    cands = cnts[(cnts >= 20) & (cnts <= 28)].index[:400]
    sub = daily[daily["sample_id"].isin(cands)].copy()
    score = np.zeros(len(sub), dtype=np.float64)
    for col in idx_cols:
        z = np.clip((sub[col].to_numpy(float) - q01[col]) / max(q99[col] - q01[col], 1e-9), 0.0, 1.0)
        score += wts[col] * ((1.0 - z) if col in inv_cols else z)
    score[sub["NDWI"].to_numpy(float) >= -0.05] = 0.0
    sub["S_t"] = score
    sub["doy"] = pd.to_datetime(sub["utc_date"]).dt.dayofyear
    gstat = sub.groupby("sample_id")["S_t"].agg(["min", "max", "std"])
    gstat = gstat[(gstat["min"] < 0.28) & (gstat["max"] > 0.72)]
    best_sid = gstat["std"].idxmax() if len(gstat) else sub["sample_id"].iloc[0]
    px_ts = sub[sub["sample_id"] == best_sid].sort_values("doy")

    targets = pd.read_parquet(sl.DERIVED_DIR / "lucas_targets.parquet")
    comps = pd.read_parquet(sl.DERIVED_DIR / "lucas_composites.parquet")
    dfm = targets.merge(comps, on="sample_id")
    dfm = dfm[dfm["is_mineral"]].reset_index(drop=True)
    ne_zip = sl.CACHE_DIR / "ne_50m_admin_0_countries.zip"
    world_eu = gpd.read_file(f"zip://{ne_zip}").cx[-18:42, 32:72].to_crs("EPSG:3035")
    pts_eu = gpd.GeoDataFrame(
        dfm[["N_strict_nobs", "soc_g_kg"]],
        geometry=gpd.points_from_xy(dfm["longitude"], dfm["latitude"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:3035")

    # Real Suining 10 m rasters + exact matching high-res satellite RGB backdrop
    map_dir = sl.CACHE_DIR / "suining_10m_maps"
    with rasterio.open(map_dir / "suining_soc_QABC_Q_10m.tif") as src:
        soc_arr = src.read(1).astype(float); soc_arr[soc_arr == src.nodata] = np.nan
        sn_bounds = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
    with rasterio.open(map_dir / "suining_nobs_Nstrict_10m.tif") as src:
        ns_arr = src.read(1).astype(float); ns_arr[ns_arr == src.nodata] = np.nan
    with rasterio.open(map_dir / "suining_conformal_pi90_width_10m.tif") as src:
        pi90_arr = src.read(1).astype(float); pi90_arr[pi90_arr == src.nodata] = np.nan
    with rasterio.open(map_dir / "suining_AOA_10m.tif") as src:
        aoa_arr = src.read(1).astype(float); aoa_arr[aoa_arr == src.nodata] = np.nan

    sn_sat = np.asarray(Image.open(sl.CACHE_DIR / "suining_sat_rgb.jpg").convert("RGB"))
    bm_sat = np.asarray(Image.open(sl.CACHE_DIR / "baima_sat_rgb.jpg").convert("RGB"))
    bm_meta = json.loads((sl.CACHE_DIR / "baima_sat_meta.json").read_text(encoding="utf-8"))
    bm_bbox = bm_meta["bbox"]  # [lon0, lat0, lon1, lat1]

    # Real Suining (n=208) & Baima (n=65) field sampling coordinates
    atab = pd.read_csv(ANALYSIS_CSV, usecols=["site", "longitude", "latitude", "x_m", "y_m", "soc_g_kg"])
    sn_pts = atab[atab["site"] == "Suining"].reset_index(drop=True)
    bm_pts = atab[atab["site"] == "Baima"].reset_index(drop=True)

    # Real OOF stacked predictions for Fig. 1 Row 2 mini 1:1 scatter (subsampled cleanly for visual density)
    oof_s = pd.read_parquet(sl.DERIVED_DIR / "oof_models_socs_all.parquet",
                            columns=["socs_mg_ha", "pred_rand10_QABC-SuperStack"])
    rng = np.random.default_rng(2026)
    take = rng.choice(len(oof_s), size=min(1600, len(oof_s)), replace=False)
    sc_obs = oof_s["socs_mg_ha"].to_numpy(float)[take]
    sc_pred = oof_s["pred_rand10_QABC-SuperStack"].to_numpy(float)[take]
    ok_sc = np.isfinite(sc_obs) & np.isfinite(sc_pred) & (sc_obs < 105) & (sc_pred < 105)
    sc_obs, sc_pred = sc_obs[ok_sc], sc_pred[ok_sc]
    kde = gaussian_kde(np.vstack([sc_obs, sc_pred]))
    sc_z = kde(np.vstack([sc_obs, sc_pred]))
    sc_ord = np.argsort(sc_z)
    sc_obs, sc_pred, sc_z = sc_obs[sc_ord], sc_pred[sc_ord], sc_z[sc_ord]

    s2_rgb = load_real_s2_rgb_scenes()

    return {
        "j05": j05, "j06": j06, "j06b": j06b, "j07": j07, "j08": j08,
        "wl_nm": wl_nm, "spec_bare": spec_bare, "spec_veg": spec_veg,
        "px_doy": px_ts["doy"].to_numpy(float), "px_S": px_ts["S_t"].to_numpy(float),
        "world_eu": world_eu, "pts_x": pts_eu.geometry.x.to_numpy(), "pts_y": pts_eu.geometry.y.to_numpy(),
        "ns_ret": dfm["N_strict_nobs"].to_numpy() > 0, "soc_val": dfm["soc_g_kg"].to_numpy(float),
        "soc_arr": soc_arr, "ns_arr": ns_arr, "pi90_arr": pi90_arr, "aoa_arr": aoa_arr,
        "sn_bounds": sn_bounds, "sn_sat": sn_sat, "bm_sat": bm_sat, "bm_bbox": bm_bbox,
        "sn_pts": sn_pts, "bm_pts": bm_pts,
        "sc_obs": sc_obs, "sc_pred": sc_pred, "sc_z": sc_z,
        "s2_rgb": s2_rgb,
    }


def draw_suining_on_sat(ax_m: plt.Axes, sat_rgb: np.ndarray, data_arr: np.ndarray,
                        bounds: list[float], cmap, vmin: float, vmax: float,
                        aoa_arr: np.ndarray | None = None, dim_sat: float = 0.88) -> mpl.image.AxesImage:
    """Overlay Suining 10 m raster (with transparent NaNs) directly over real high-res satellite RGB."""
    sat_disp = np.clip(sat_rgb.astype(np.float32) / 255.0 * dim_sat + (1.0 - dim_sat) * 0.08, 0.0, 1.0)
    ax_m.imshow(sat_disp, extent=bounds, origin="upper", interpolation="bilinear", zorder=1)
    cm_t = cmap.copy()
    cm_t.set_bad((0.0, 0.0, 0.0, 0.0))
    im = ax_m.imshow(data_arr, extent=bounds, origin="upper", cmap=cm_t, vmin=vmin, vmax=vmax,
                     interpolation="nearest", zorder=2)
    if aoa_arr is not None:
        out_aoa = np.where(np.isfinite(aoa_arr) & (aoa_arr < 0.5), 1.0, 0.0)
        xs = np.linspace(bounds[0], bounds[1], aoa_arr.shape[1])
        ys = np.linspace(bounds[3], bounds[2], aoa_arr.shape[0])
        ax_m.contour(xs, ys, out_aoa, levels=[0.5], colors=["#111827"], linewidths=0.65, zorder=3)
    ax_m.set_xlim(bounds[0], bounds[1])
    ax_m.set_ylim(bounds[2], bounds[3])
    ax_m.set_aspect("equal")
    ax_m.set_xticks([]); ax_m.set_yticks([])
    for sp in ax_m.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.25)
    return im


def draw_mini_tree_icon(ax, x0: float, y0: float, w: float, h: float, z: int = 6) -> None:
    """Crisp academic miniature decision-tree diagram (solid edges + clean nodes)."""
    rx, ry = x0 + 0.50 * w, y0 + 0.82 * h
    l1x, l1y = x0 + 0.27 * w, y0 + 0.50 * h
    r1x, r1y = x0 + 0.73 * w, y0 + 0.50 * h
    leaves = [
        (x0 + 0.14 * w, y0 + 0.18 * h, GOLD),
        (x0 + 0.40 * w, y0 + 0.18 * h, ORANGE),
        (x0 + 0.60 * w, y0 + 0.18 * h, CRIMSON),
        (x0 + 0.86 * w, y0 + 0.18 * h, PLUM),
    ]
    for px, py, cx, cy in [(rx, ry, l1x, l1y), (rx, ry, r1x, r1y),
                           (l1x, l1y, leaves[0][0], leaves[0][1]), (l1x, l1y, leaves[1][0], leaves[1][1]),
                           (r1x, r1y, leaves[2][0], leaves[2][1]), (r1x, r1y, leaves[3][0], leaves[3][1])]:
        ax.plot([px, cx], [py, cy], color=FRAME_EC, lw=1.15, zorder=z)
    ax.scatter([rx, l1x, r1x], [ry, l1y, r1y], s=28, c="#FFFFFF", edgecolors=FRAME_EC, lw=1.15, zorder=z + 1)
    for lx, ly, lcol in leaves:
        ax.scatter([lx], [ly], s=26, c=lcol, edgecolors=FRAME_EC, lw=0.95, zorder=z + 1)


def draw_mini_mlp_icon(ax, x0: float, y0: float, w: float, h: float, z: int = 6) -> None:
    """Crisp academic miniature 3-layer MLP / ResNet schematic."""
    layers = [
        (x0 + 0.15 * w, [0.22, 0.50, 0.78], "#CBD5E1"),
        (x0 + 0.50 * w, [0.14, 0.38, 0.62, 0.86], ORANGE),
        (x0 + 0.85 * w, [0.32, 0.68], PLUM),
    ]
    for i in range(len(layers) - 1):
        xa, ya_l, _ = layers[i]
        xb, yb_l, _ = layers[i + 1]
        for ya in ya_l:
            for yb in yb_l:
                ax.plot([xa, xb], [y0 + ya * h, y0 + yb * h], color="#64748B", lw=0.65, zorder=z)
    for xi, ys_l, col in layers:
        for yi in ys_l:
            ax.scatter([xi], [y0 + yi * h], s=24, c=col, edgecolors=FRAME_EC, lw=0.85, zorder=z + 1)


def draw_mini_gp_icon(ax, x0: float, y0: float, w: float, h: float, z: int = 6) -> None:
    """Real Matérn-3/2 spatial covariance kernel decay curve k(d) with crisp axes."""
    ax.plot([x0 + 0.10 * w, x0 + 0.94 * w], [y0 + 0.18 * h, y0 + 0.18 * h], color=FRAME_EC, lw=1.0, zorder=z)
    ax.plot([x0 + 0.10 * w, x0 + 0.10 * w], [y0 + 0.18 * h, y0 + 0.90 * h], color=FRAME_EC, lw=1.0, zorder=z)
    d = np.linspace(0.0, 3.6, 50)
    k = (1.0 + np.sqrt(3.0) * d) * np.exp(-np.sqrt(3.0) * d)
    xx = x0 + (0.10 + 0.82 * (d / 3.6)) * w
    yy = y0 + (0.18 + 0.68 * k) * h
    ax.fill_between(xx, y0 + 0.18 * h, yy, color="#E9D5FF", alpha=0.85, zorder=z)
    ax.plot(xx, yy, color=PLUM, lw=1.65, zorder=z + 1)
    ax.text(x0 + 0.62 * w, y0 + 0.72 * h, r"$k(d)$", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=PLUM, zorder=z + 2)


# =============================================================================
# 1. GRAPHICAL ABSTRACT — Visual-First, 100% Real Data & Real Satellite Backdrops!
# =============================================================================
def build_graphical_abstract(D: dict) -> None:
    sl.apply_tnr_style(base_size=12.0)
    fig = plt.figure(figsize=(10.80, 6.20))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    bands_y = [
        (0.674, 0.318, "Continental\nBias Scale"),
        (0.341, 0.318, "Pixel-Series\nCompositing"),
        (0.008, 0.318, "10 m Field\nMapping"),
    ]
    for y0, bh, stitle in bands_y:
        crisp_box(ax, 0.005, y0, 0.990, bh, fc="#FFFFFF", ec=FRAME_EC, lw=1.75, z=1)
        ax.add_patch(mpatches.Rectangle((0.005, y0), 0.128, bh, facecolor=HDR_BG, edgecolor="none", zorder=1.5))
        ax.plot([0.133, 0.133], [y0, y0 + bh], color=FRAME_EC, lw=1.50, zorder=2.5)
        ax.text(0.069, y0 + bh * 0.50, stitle, ha="center", va="center",
                fontsize=16.2, fontweight="bold", color=INK, linespacing=1.15, zorder=6)

    # ---------------- BAND 1 ----------------
    draw_real_s2_cube(ax, D["s2_rgb"], x0=0.146, y0=0.790, tile_w=0.090, tile_h=0.142, dx=0.014, dy=-0.011, skew_y=0.13, z_base=4)
    ax.text(0.210, 0.718, "LUCAS 2018 (7,158)\n324,335 S2 Obs.", ha="center", va="center",
            fontsize=11.6, fontweight="bold", color=INK, linespacing=1.14, zorder=6)
    sarrow(ax, 0.282, 0.832, 0.318, 0.832, col=FRAME_EC, lw=1.70, ms=10.5)

    ax.text(0.436, 0.968, "N-strict Screening (EU)", ha="center", va="center",
            fontsize=12.6, fontweight="bold", color=INK, zorder=6)
    ax.scatter([0.330, 0.456], [0.939, 0.939], s=[28, 28], c=[CRIMSON, GOLD], edgecolors=INK, lw=0.7, zorder=8)
    ax.text(0.340, 0.939, "Excluded (80%)", ha="left", va="center", fontsize=10.2, fontweight="bold", color=SLATE, zorder=8)
    ax.text(0.466, 0.939, "Passed (20%)", ha="left", va="center", fontsize=10.2, fontweight="bold", color=SLATE, zorder=8)
    ax_eu = fig.add_axes([0.326, 0.686, 0.220, 0.235])
    ax_eu.set_facecolor("#EAF3F8")
    D["world_eu"].plot(ax=ax_eu, color="#FFFFFF", edgecolor="#64748B", lw=0.40, zorder=1)
    ret = D["ns_ret"]
    ax_eu.scatter(D["pts_x"][~ret], D["pts_y"][~ret], s=1.5, c=CRIMSON, alpha=0.68, lw=0, rasterized=True, zorder=2)
    ax_eu.scatter(D["pts_x"][ret], D["pts_y"][ret], s=1.8, c=GOLD, edgecolor=INK, lw=0.12, alpha=0.95, rasterized=True, zorder=3)
    ax_eu.set_xlim(2.55e6, 6.45e6); ax_eu.set_ylim(1.40e6, 5.10e6); ax_eu.set_aspect("equal")
    ax_eu.set_xticks([]); ax_eu.set_yticks([]); ax_eu.set_xlabel(""); ax_eu.set_ylabel("")
    for sp in ax_eu.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.25)

    sarrow(ax, 0.553, 0.832, 0.586, 0.832, col=FRAME_EC, lw=1.70, ms=10.5)

    # BAND 1 RIGHT: REAL DATA MINI-CHART (Bias Isolation ΔMAE + 92.2% Artifact!)
    crisp_box(ax, 0.592, 0.686, 0.392, 0.294, fc="#FFFFFF", ec=FRAME_EC, lw=1.50, z=2)
    ax.text(0.788, 0.964, "Selection Bias Diagnosis (EU)", ha="center", va="center",
            fontsize=12.4, fontweight="bold", color=INK, zorder=6)
    ax_b1 = fig.add_axes([0.696, 0.746, 0.274, 0.198])
    s6 = D["j06"]["suites"]["soc_conc_SpecEnv"]
    s6b = D["j06b"]["suites"]["soc_conc_SpecEnv"]
    b1_lbls = ["QABC+Q\n(full)", "N-strict\n(matched)", "IPW\nN-strict", "N-strict\n(apparent)"]
    b1_vals = [
        s6["paired_tests"]["QABC_Q_vs_C0_Clear"]["mae"]["delta"],
        s6["cohort_A_Nstrict"]["E2_strict_vs_C0_mae"]["delta"],
        s6b["ipw_oof_vs_c0_oof"]["N_strict"]["delta"],
        s6b["cohort_C"]["N_strict"]["delta"],
    ]
    b1_cols = [PLUM, "#CBD5E1", ORANGE, CRIMSON]
    y_b1 = np.arange(4)
    ax_b1.barh(y_b1, b1_vals, height=0.60, color=b1_cols, edgecolor=FRAME_EC, lw=0.95, zorder=3)
    ax_b1.axvline(0.0, color=FRAME_EC, lw=1.1, zorder=4)
    for yi, v in zip(y_b1, b1_vals):
        ax_b1.text(v - 0.035, yi, f"{v:.2f}".replace("-", "−"), ha="right", va="center",
                   fontsize=9.4, fontweight="bold", color=CRIMSON if yi == 3 else INK, zorder=5)
    ax_b1.set_yticks(y_b1); ax_b1.set_yticklabels(b1_lbls, fontsize=9.0, linespacing=0.92)
    ax_b1.set_xlim(-1.42, 0.10); ax_b1.set_xticks([-1.0, -0.5, 0.0])
    ax_b1.set_xticklabels(["−1.0", "−0.5", "0"], fontsize=9.2)
    ax_b1.set_xlabel(r"ΔMAE vs. C0 (g kg$^{-1}$)", fontsize=9.6, fontweight="bold", labelpad=1.5)
    ax_b1.text(-1.37, 0.42, "92.2% bias artifact\n(12–90% omitted)", ha="left", va="center",
               fontsize=9.2, fontweight="bold", color=CRIMSON, linespacing=1.12, zorder=6)
    sl.style_rse_axes(ax_b1, grid_axis="x", closed_box=False); ax_b1.tick_params(length=2.4, pad=1.5)

    # ---------------- BAND 2 ----------------
    ax.text(0.228, 0.640, "LUCAS S2 Spectra", ha="center", va="center",
            fontsize=12.4, fontweight="bold", color=INK, zorder=6)
    ax_sp = fig.add_axes([0.172, 0.402, 0.124, 0.208])
    ax_sp.set_facecolor("#FFFFFF")
    ax_sp.plot(D["wl_nm"], D["spec_bare"], color=ORANGE, lw=2.0, ls="-", marker="o", ms=3.8, label="Bare soil", zorder=4)
    ax_sp.plot(D["wl_nm"], D["spec_veg"], color=PLUM, lw=1.9, ls="-", marker="s", ms=3.4, label="Vegetated", zorder=3)
    ax_sp.set_xlim(420, 2280); ax_sp.set_ylim(0.0, 0.56)
    ax_sp.set_xticks([500, 1000, 1600, 2200]); ax_sp.set_xticklabels(["0.5", "1.0", "1.6", "2.2"], fontsize=9.4)
    ax_sp.set_yticks([0.0, 0.2, 0.4]); ax_sp.set_yticklabels(["0", "0.2", "0.4"], fontsize=9.4)
    ax_sp.set_xlabel("Wavelength (μm)", fontsize=10.2, fontweight="bold", labelpad=1.5)
    ax_sp.set_ylabel("Reflectance", fontsize=10.2, fontweight="bold", labelpad=1.5)
    ax_sp.tick_params(direction="in", length=2.6, width=1.0)
    ax_sp.legend(loc="upper left", fontsize=9.0, frameon=False, handlelength=1.3, borderpad=0.1, labelspacing=0.14)
    for sp in ax_sp.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.20)

    sarrow(ax, 0.302, 0.506, 0.328, 0.506, col=FRAME_EC, lw=1.65, ms=10.0)

    ax.text(0.456, 0.640, "Pixel Score & Weight", ha="center", va="center",
            fontsize=12.4, fontweight="bold", color=INK, zorder=6)
    ax_ts = fig.add_axes([0.368, 0.402, 0.168, 0.208])
    ax_ts.set_facecolor("#FFFFFF")
    doy, st = D["px_doy"], D["px_S"]
    w_q = np.exp((st - st.max()) / 0.07); w_q /= w_q.sum()
    ax_ts.fill_between(doy, 0, st, color="#FDEBD0", alpha=0.85, zorder=1)
    ax_ts.plot(doy, st, color=ORANGE, lw=1.9, marker="o", ms=3.5, markerfacecolor="white", zorder=3)
    ax_ts2 = ax_ts.twinx()
    ax_ts2.vlines(doy, 0, w_q, color=PLUM, lw=2.8, zorder=4)
    ax_ts2.scatter(doy, w_q, color=PLUM, s=20, zorder=5)
    ax_ts.set_xlim(15, 365); ax_ts.set_ylim(0, 1.38); ax_ts2.set_ylim(0, max(w_q.max() * 1.54, 0.48))
    ax_ts.set_yticks([0.0, 0.5, 1.0]); ax_ts.set_yticklabels(["0", "0.5", "1"], fontsize=9.4)
    ax_ts2.set_yticks([0.0, 0.2, 0.4]); ax_ts2.set_yticklabels(["0", "0.2", "0.4"], fontsize=9.4)
    ax_ts.set_xticks([60, 152, 244, 335]); ax_ts.set_xticklabels(["Mar", "Jun", "Sep", "Dec"], fontsize=9.4)
    ax_ts.set_ylabel(r"Bareness $S_t$", fontsize=10.2, fontweight="bold", color=ORANGE, labelpad=2.0)
    ax_ts2.set_ylabel(r"Weight $w_t$", fontsize=10.2, fontweight="bold", color=PLUM, labelpad=2.0)
    ax_ts.tick_params(direction="in", length=2.6, width=1.0, colors=INK)
    ax_ts2.tick_params(direction="in", length=2.6, width=1.0, colors=INK)
    for sp in ax_ts.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.20)
    for sp in ax_ts2.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.20)
    ax_ts.text(0.50, 0.97, r"$\hat{\mathbf{R}}_i=\sum_t \mathrm{softmax}(S_{i,t}/\tau^*)\mathbf{R}_{i,t}$",
               transform=ax_ts.transAxes, ha="center", va="top", fontsize=9.0, fontweight="bold", color=INK)
    ax_ts.annotate("Bare\nwindow", xy=(192, 0.66), xytext=(268, 0.76),
                   ha="center", va="center", fontsize=8.4, fontweight="bold", color=PLUM, linespacing=1.0,
                   arrowprops=dict(arrowstyle="-|>", lw=1.10, color=PLUM))

    sarrow(ax, 0.568, 0.506, 0.588, 0.506, col=FRAME_EC, lw=1.65, ms=10.0)

    # BAND 2 RIGHT: REAL DATA MINI-CHART (Continental Multi-Source R² Gains!)
    crisp_box(ax, 0.592, 0.353, 0.392, 0.294, fc="#FFFFFF", ec=FRAME_EC, lw=1.50, z=2)
    ax.text(0.788, 0.632, "Continental Multi-Source Skill (p = 843)", ha="center", va="center",
            fontsize=12.2, fontweight="bold", color=INK, zorder=6)
    ax_b2 = fig.add_axes([0.648, 0.420, 0.324, 0.194])
    x_g2 = np.arange(2)
    w_b2 = 0.24
    r_hf = [0.298, 0.343]
    r_sp = [0.458, 0.492]
    r_10 = [0.502, 0.533]
    b_hf = ax_b2.bar(x_g2 - w_b2, r_hf, width=w_b2, color=GOLD, edgecolor=FRAME_EC, lw=0.90, label="HF (p=31)")
    b_sp = ax_b2.bar(x_g2,        r_sp, width=w_b2, color=ORANGE, edgecolor=FRAME_EC, lw=0.90, label="100-km CV")
    b_10 = ax_b2.bar(x_g2 + w_b2, r_10, width=w_b2, color=PLUM, edgecolor=FRAME_EC, lw=0.90, label="10-fold CV")
    ax_b2.bar([2.0], [0.525], width=w_b2 * 1.15, color=CRIMSON, edgecolor=FRAME_EC, lw=0.90, label="Core BD (5-fold)")
    for bars in (b_hf, b_sp, b_10):
        for rect in bars:
            h = rect.get_height()
            ax_b2.text(rect.get_x() + rect.get_width() * 0.5, h + 0.014, f"{h:.3f}",
                       ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)
    ax_b2.text(2.0, 0.525 + 0.014, "0.525", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax_b2.set_xticks([0, 1, 2])
    ax_b2.set_xticklabels(["SOC Conc.", "SOC Stock", "Core BD"], fontsize=9.6)
    ax_b2.set_ylim(0.0, 0.86); ax_b2.set_yticks([0.0, 0.25, 0.50])
    ax_b2.set_yticklabels(["0", "0.25", "0.50"], fontsize=9.2)
    ax_b2.set_ylabel(r"CV $R^2$", fontsize=10.0, fontweight="bold", labelpad=1.5)
    ax_b2.legend(loc="upper center", ncol=2, fontsize=8.4, frameon=False,
                 columnspacing=1.0, handlelength=1.05, handletextpad=0.35, labelspacing=0.22,
                 bbox_to_anchor=(0.50, 1.04))
    sl.style_rse_axes(ax_b2, grid_axis="y", closed_box=False); ax_b2.tick_params(length=2.4, pad=1.6)
    ax.text(0.788, 0.369, "SoilGrids-free · 14-model spatial-feature stacking", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=SLATE, zorder=6)

    # ---------------- BAND 3 — REAL SATELLITE BACKDROPS ON ALL 3 MAPS! ----------------
    ax.text(0.224, 0.308, "N-strict (42.1% Gaps)", ha="center", va="center",
            fontsize=12.0, fontweight="bold", color=INK, zorder=6)
    ax_void = fig.add_axes([0.146, 0.048, 0.156, 0.240])
    ns_disp = np.where(np.isfinite(D["ns_arr"]), np.where(D["ns_arr"] > 0, 1.0, 0.0), np.nan)
    cmap_v = mpl.colors.ListedColormap([CRIMSON, "#F7E2B8"])
    draw_suining_on_sat(ax_void, D["sn_sat"], ns_disp, D["sn_bounds"], cmap_v, 0.0, 1.0, dim_sat=0.86)
    ax.text(0.224, 0.026, "Red = 0 bare dates", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=CRIMSON, zorder=6)

    sarrow(ax, 0.310, 0.168, 0.342, 0.168, col=FRAME_EC, lw=1.70, ms=10.5)

    ax.text(0.450, 0.308, "10 m QABC+Q SOC", ha="center", va="center",
            fontsize=12.0, fontweight="bold", color=INK, zorder=6)
    ax_sn = fig.add_axes([0.348, 0.048, 0.204, 0.240])
    v2, v98 = np.nanpercentile(D["soc_arr"], [2, 98])
    draw_suining_on_sat(ax_sn, D["sn_sat"], D["soc_arr"], D["sn_bounds"], plt.get_cmap("inferno_r"), v2, v98, dim_sat=0.86)
    ax.text(0.450, 0.026, "0% gaps · R² = 0.469", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=INK, zorder=6)

    sarrow(ax, 0.558, 0.168, 0.586, 0.168, col=FRAME_EC, lw=1.70, ms=10.5)

    # BAND 3 RIGHT: REAL 90% PI & AOA SATELLITE MAP + REAL COVERAGE BAR!
    crisp_box(ax, 0.592, 0.020, 0.392, 0.294, fc="#FFFFFF", ec=FRAME_EC, lw=1.50, z=2)
    ax.text(0.684, 0.298, "90% PI & AOA (10 m)", ha="center", va="center",
            fontsize=11.4, fontweight="bold", color=INK, zorder=6)
    ax_pi = fig.add_axes([0.602, 0.056, 0.166, 0.224])
    p2, p98 = np.nanpercentile(D["pi90_arr"], [2, 98])
    draw_suining_on_sat(ax_pi, D["sn_sat"], D["pi90_arr"], D["sn_bounds"], plt.get_cmap("magma_r"), p2, p98,
                        aoa_arr=D["aoa_arr"], dim_sat=0.86)
    ax.text(0.684, 0.036, "90.6% PI · 87.3% AOA", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=PLUM, zorder=6)

    ax.text(0.880, 0.298, "Pixel Coverage (%)", ha="center", va="center",
            fontsize=11.4, fontweight="bold", color=INK, zorder=6)
    ax_cov = fig.add_axes([0.822, 0.078, 0.150, 0.198])
    cov_lbls = ["H1", "N-str", "H2", "QABC"]
    cov_vals = [27.9, 57.9, 75.9, 100.0]
    cov_cols = [GOLD, ORANGE, CRIMSON, PLUM]
    yc = np.arange(4)
    ax_cov.barh(yc, cov_vals, height=0.62, color=cov_cols, edgecolor=FRAME_EC, lw=0.90, zorder=3)
    for yi, cv in zip(yc, cov_vals):
        if cv >= 70:
            ax_cov.text(cv - 4, yi, f"{cv:.0f}%", ha="right", va="center", fontsize=8.8, fontweight="bold", color="white")
        else:
            ax_cov.text(cv + 3, yi, f"{cv:.0f}%", ha="left", va="center", fontsize=8.8, fontweight="bold", color=INK)
    ax_cov.set_yticks(yc); ax_cov.set_yticklabels(cov_lbls, fontsize=9.2)
    ax_cov.set_xlim(0, 108); ax_cov.set_xticks([0, 50, 100]); ax_cov.set_xticklabels(["0", "50", "100"], fontsize=9.0)
    sl.style_rse_axes(ax_cov, grid_axis="x", closed_box=False); ax_cov.tick_params(length=2.4, pad=1.5)
    ax.text(0.880, 0.036, "Wall-to-wall 10 m", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=SLATE, zorder=6)

    sl.save_fig(fig, "Graphical_Abstract", dpi=600)


# =============================================================================
# 2. FIG. 1 — Visual-First, Real Multi-Scale Maps, Real Mini-Plots & Satellite Backdrops!
# =============================================================================
def build_fig01(D: dict) -> None:
    sl.apply_tnr_style(base_size=12.0)
    fig = plt.figure(figsize=(10.80, 9.05))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    crisp_box(ax, 0.006, 0.690, 0.988, 0.304, fc="#FFFFFF", ec=FRAME_EC, lw=1.80, z=1)
    crisp_box(ax, 0.006, 0.343, 0.988, 0.324, fc="#FFFFFF", ec=FRAME_EC, lw=1.80, z=1)
    crisp_box(ax, 0.006, 0.006, 0.988, 0.314, fc="#FFFFFF", ec=FRAME_EC, lw=1.80, z=1)

    for y0, bh, tlbl in [
        (0.690, 0.304, "Data & Bias Analysis"),
        (0.343, 0.324, "QABC & Stacking"),
        (0.006, 0.314, "Mapping & Validation"),
    ]:
        ax.add_patch(mpatches.Rectangle((0.006, y0), 0.050, bh, facecolor=HDR_BG, edgecolor="none", zorder=1.5))
        ax.plot([0.056, 0.056], [y0, y0 + bh], color=FRAME_EC, lw=1.50, zorder=2.5)
        ax.text(0.031, y0 + bh * 0.50, tlbl, rotation=90, ha="center", va="center",
                fontsize=16.0, fontweight="bold", color=INK, zorder=5)

    down_chevrons(ax, 0.295, 0.678, col=FRAME_EC)
    down_chevrons(ax, 0.725, 0.678, col=FRAME_EC)
    down_chevrons(ax, 0.295, 0.331, col=FRAME_EC)
    down_chevrons(ax, 0.725, 0.331, col=FRAME_EC)

    # ===================== ROW 1: 3 REAL MULTI-SCALE MAPS + S2 CUBE + 2 REAL MINI-PLOTS =====================
    # (1) Real Europe LUCAS 2018 Map
    ax_eu = fig.add_axes([0.068, 0.774, 0.194, 0.208])
    ax_eu.set_facecolor("#EAF3F8")
    D["world_eu"].plot(ax=ax_eu, color="#FFFFFF", edgecolor="#64748B", lw=0.40, zorder=1)
    ax_eu.scatter(D["pts_x"], D["pts_y"], s=1.1, c=CRIMSON, alpha=0.76, lw=0, rasterized=True, zorder=2)
    ax_eu.set_xlim(2.55e6, 6.45e6); ax_eu.set_ylim(1.40e6, 5.10e6); ax_eu.set_aspect("equal")
    ax_eu.set_xticks([]); ax_eu.set_yticks([]); ax_eu.set_xlabel(""); ax_eu.set_ylabel("")
    for sp in ax_eu.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.25)
    ax.text(0.165, 0.748, "LUCAS 2018 (EU-28)\n7,158 SOC · 6,128 Stock · 2,189 BD", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=INK, linespacing=1.12, zorder=6)

    # (2) Real Suining (n=208) Satellite + Sampling Points Map (top)
    ax_snp = fig.add_axes([0.278, 0.884, 0.172, 0.098])
    ax_snp.imshow(D["sn_sat"], extent=D["sn_bounds"], origin="upper", interpolation="bilinear", zorder=1)
    ax_snp.scatter(D["sn_pts"]["x_m"], D["sn_pts"]["y_m"], s=6.0, c=GOLD, edgecolors=INK, lw=0.28, zorder=3)
    ax_snp.set_xlim(D["sn_bounds"][0], D["sn_bounds"][1]); ax_snp.set_ylim(D["sn_bounds"][2], D["sn_bounds"][3])
    ax_snp.set_xticks([]); ax_snp.set_yticks([])
    for sp in ax_snp.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.20)
    ax_snp.text(0.03, 0.93, "Suining (n = 208)", transform=ax_snp.transAxes, ha="left", va="top",
                fontsize=9.2, fontweight="bold", color=INK,
                bbox=dict(boxstyle="square,pad=0.14", fc="#FFFFFF", ec=FRAME_EC, lw=0.75, alpha=0.92), zorder=5)

    # (3) Real Baima (n=65) Satellite + Sampling Points Map (bottom)
    bm_ext = [D["bm_bbox"][0], D["bm_bbox"][2], D["bm_bbox"][1], D["bm_bbox"][3]]
    ax_bmp = fig.add_axes([0.278, 0.774, 0.172, 0.098])
    ax_bmp.imshow(D["bm_sat"], extent=bm_ext, origin="upper", interpolation="bilinear", zorder=1)
    ax_bmp.scatter(D["bm_pts"]["longitude"], D["bm_pts"]["latitude"], s=9.0, c=GOLD, edgecolors=INK, lw=0.35, zorder=3)
    ax_bmp.set_xlim(bm_ext[0], bm_ext[1]); ax_bmp.set_ylim(bm_ext[2], bm_ext[3])
    ax_bmp.set_xticks([]); ax_bmp.set_yticks([])
    for sp in ax_bmp.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.20)
    ax_bmp.text(0.03, 0.93, "Baima (n = 65)", transform=ax_bmp.transAxes, ha="left", va="top",
                fontsize=9.2, fontweight="bold", color=INK,
                bbox=dict(boxstyle="square,pad=0.14", fc="#FFFFFF", ec=FRAME_EC, lw=0.75, alpha=0.92), zorder=5)
    ax.text(0.364, 0.748, "China Field Sites\n(Suining & Baima)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=SLATE, linespacing=1.12, zorder=6)

    draw_plus(ax, 0.470, 0.878, s=0.0122, fc=FRAME_EC, ec=INK)

    # Real S2 Cube
    draw_real_s2_cube(ax, D["s2_rgb"], x0=0.492, y0=0.822, tile_w=0.086, tile_h=0.118, dx=0.015, dy=-0.012, skew_y=0.14, z_base=4)
    ax.text(0.554, 0.758, "Sentinel-2 10 m Series\n(324,335 obs.)", ha="center", va="center",
            fontsize=10.4, fontweight="bold", color=INK, linespacing=1.12, zorder=6)

    sarrow(ax, 0.618, 0.878, 0.678, 0.878, col=FRAME_EC, lw=1.65, ms=10.5)
    ax.text(0.648, 0.904, "Screening", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK, zorder=6)

    # Top-Right 1: REAL Bias Isolation Mini Forest Plot
    crisp_box(ax, 0.684, 0.864, 0.298, 0.120, fc="#FFFFFF", ec=FRAME_EC, lw=1.40, z=3)
    ax.text(0.833, 0.971, "Bias Isolation (Cohorts C, IPW, A, B)", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=INK, zorder=6)
    ax_bi = fig.add_axes([0.764, 0.888, 0.208, 0.068])
    s6 = D["j06"]["suites"]["soc_conc_SpecEnv"]
    s6b = D["j06b"]["suites"]["soc_conc_SpecEnv"]
    bi_items = [
        ("QABC+Q", s6["paired_tests"]["QABC_Q_vs_C0_Clear"]["mae"], PLUM),
        ("Matched", s6["cohort_A_Nstrict"]["E2_strict_vs_C0_mae"], SLATE),
        ("IPW", s6b["ipw_oof_vs_c0_oof"]["N_strict"], ORANGE),
        ("Apparent", s6b["cohort_C"]["N_strict"], CRIMSON),
    ]
    ax_bi.axvline(0.0, color=FRAME_EC, lw=0.95, zorder=1)
    for yi, (lbl, rec, col) in enumerate(bi_items):
        ax_bi.plot([rec["ci_low"], rec["ci_high"]], [yi, yi], color=col, lw=1.6, zorder=3)
        mfc = "white" if (rec["ci_low"] < 0 < rec["ci_high"]) else col
        ax_bi.scatter([rec["delta"]], [yi], s=24, facecolor=mfc, edgecolor=col, lw=1.1, zorder=4)
    ax_bi.set_yticks(np.arange(4)); ax_bi.set_yticklabels([x[0] for x in bi_items], fontsize=8.0)
    ax_bi.set_xlim(-1.35, 0.18); ax_bi.set_ylim(-0.60, 3.60)
    ax_bi.set_xticks([-1.0, -0.5, 0.0]); ax_bi.set_xticklabels(["−1", "−0.5", "0"], fontsize=8.0)
    sl.style_rse_axes(ax_bi, grid_axis="x", closed_box=False); ax_bi.tick_params(length=2.2, pad=1.2)

    # Top-Right 2: REAL Global Sensitivity (Sobol S_T) Mini Bar Chart
    crisp_box(ax, 0.684, 0.734, 0.298, 0.120, fc="#FFFFFF", ec=FRAME_EC, lw=1.40, z=3)
    ax.text(0.833, 0.842, "Global Sensitivity (Sobol & PAWN)", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=INK, zorder=6)
    ax_gs = fig.add_axes([0.742, 0.766, 0.230, 0.062])
    vifs = D["j07"]["index_collinearity_and_pca"]["vif"]
    sobol_soc = D["j07"]["global_sensitivity"]["soc_conc"]["sobol"]
    g_names = ["NBR2", "BI", "DBSI", "BSI", "SAVI", "NDWI", "NDVI", "EVI"]
    g_vals = [sobol_soc[nm]["ST"] for nm in g_names]
    g_cols = [CRIMSON if vifs[nm] < 5.0 else ORANGE for nm in g_names]
    xg = np.arange(len(g_names))
    ax_gs.bar(xg, g_vals, width=0.66, color=g_cols, edgecolor=FRAME_EC, lw=0.75, zorder=3)
    ax_gs.set_xticks(xg); ax_gs.set_xticklabels(g_names, fontsize=6.8, rotation=22, ha="right")
    ax_gs.set_ylim(0, 0.92); ax_gs.set_yticks([0, 0.4, 0.8]); ax_gs.set_yticklabels(["0", "0.4", "0.8"], fontsize=7.6)
    ax_gs.set_ylabel(r"$S_T$", fontsize=8.4, fontweight="bold", labelpad=1.0)
    sl.style_rse_axes(ax_gs, grid_axis="y", closed_box=False); ax_gs.tick_params(length=1.8, pad=0.8)

    ax.text(0.262, 0.710, "Multi-Scale Soil Sampling Data", ha="center", va="center", fontsize=13.8, fontweight="bold", color=INK, zorder=6)
    ax.text(0.756, 0.710, "Sentinel-2 Series & Bias Diagnosis", ha="center", va="center", fontsize=13.8, fontweight="bold", color=INK, zorder=6)

    # ===================== ROW 2: FIXED S_t SPACING + VISUAL MODEL SCHEMATICS + REAL 1:1 SCATTER =====================
    # Left QABC plot with generous labelpad (ZERO overlap with spine!)
    ax_q = fig.add_axes([0.112, 0.494, 0.132, 0.138])
    ax_q.set_facecolor("#FFFFFF")
    doy, st = D["px_doy"], D["px_S"]
    w_q = np.exp((st - st.max()) / 0.07); w_q /= w_q.sum()
    ax_q.fill_between(doy, 0, st, color="#FDEBD0", alpha=0.85)
    ax_q.plot(doy, st, color=ORANGE, lw=1.70, marker="o", ms=2.8, markerfacecolor="white")
    ax_qb = ax_q.twinx()
    ax_qb.vlines(doy, 0, w_q, color=PLUM, lw=2.3)
    ax_q.set_xlim(15, 365); ax_q.set_ylim(0, 1.15); ax_qb.set_ylim(0, max(w_q.max() * 1.28, 0.44))
    ax_q.set_xticks([60, 152, 244, 335]); ax_q.set_xticklabels(["M", "J", "S", "D"], fontsize=9.8)
    ax_q.set_yticks([0.0, 0.5, 1.0]); ax_q.set_yticklabels(["0", "0.5", "1"], fontsize=9.6)
    ax_qb.set_yticks([0.0, 0.2, 0.4]); ax_qb.set_yticklabels(["0", "0.2", "0.4"], fontsize=9.6)
    ax_q.set_ylabel(r"$S_t$", fontsize=11.4, fontweight="bold", color=ORANGE, labelpad=4.5)
    ax_qb.set_ylabel(r"$w_t$", fontsize=11.4, fontweight="bold", color=PLUM, labelpad=4.0)
    ax_q.tick_params(direction="in", length=2.4, width=1.0, pad=2.5)
    ax_qb.tick_params(direction="in", length=2.4, width=1.0, pad=2.5)
    for sp in ax_q.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.20)
    for sp in ax_qb.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(1.20)
    ax.text(0.178, 0.650, r"QABC($\tau^*$) + 7 Q", ha="center", va="center",
            fontsize=12.4, fontweight="bold", color=INK, zorder=6)

    crisp_box(ax, 0.296, 0.576, 0.166, 0.080, fc=SUB_BG, ec=FRAME_EC, lw=1.50, z=4)
    ax.text(0.379, 0.616, "SoilGrids-Free EO\n(p = 843)", ha="center", va="center",
            fontsize=12.2, fontweight="bold", color=INK, linespacing=1.15, zorder=6)

    ax_sh = fig.add_axes([0.296, 0.484, 0.166, 0.052])
    ax_sh.set_xlim(0, 100); ax_sh.set_ylim(0, 1); ax_sh.axis("off")
    shares = [(44.3, ORANGE, "Clim 44%"), (27.6, CRIMSON, "Q 28%"), (19.4, PLUM, "Spec"), (8.7, GOLD, "")]
    xcur = 0.0
    for val, col, slbl in shares:
        ax_sh.barh(0.5, val, left=xcur, height=0.82, color=col, edgecolor=FRAME_EC, lw=1.00)
        if slbl:
            tc = "white" if col in (CRIMSON, PLUM) else INK
            ax_sh.text(xcur + val * 0.5, 0.5, slbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
        xcur += val
    ax.text(0.379, 0.552, "VIF < 5 SHAP Share", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=INK, zorder=6)

    ax.plot([0.178, 0.178], [0.460, 0.448], color=FRAME_EC, lw=1.40, zorder=5)
    ax.plot([0.379, 0.379], [0.482, 0.448], color=FRAME_EC, lw=1.40, zorder=5)
    ax.plot([0.178, 0.379], [0.448, 0.448], color=FRAME_EC, lw=1.40, zorder=5)
    sarrow(ax, 0.278, 0.448, 0.278, 0.434, col=FRAME_EC, lw=1.45, ms=9.5)

    crisp_box(ax, 0.068, 0.384, 0.394, 0.048, fc="#FFFFFF", ec=FRAME_EC, lw=1.50, z=4)
    ax.text(0.265, 0.408, "Within-Fold Feature Matrix (p = 843)", ha="center", va="center",
            fontsize=12.6, fontweight="bold", color=INK, zorder=6)
    ax.text(0.265, 0.362, "QABC+Q & Feature Synthesis", ha="center", va="center",
            fontsize=13.6, fontweight="bold", color=INK, zorder=6)

    # Right half: VISUAL MODEL CARDS (Tree / MLP / Matérn GP) -> NNLS Meta-Stacking -> REAL 1:1 Scatter!
    crisp_box(ax, 0.474, 0.432, 0.204, 0.226, fc=SUB_BG, ec=SUB_EC, lw=1.35, z=3)
    m_specs = [
        (0.588, "tree", "GBDT / AutoML\n(LGB·XGB·Cat)", r"$\hat{y}_{\mathrm{Tree}}$", 0.703, 0.618),
        (0.514, "mlp",  "Deep Tabular\n(PLR-ResNet)",   r"$\hat{y}_{\mathrm{MLP}}$",  0.691, 0.560),
        (0.440, "gp",   "Spatial GP\n(GW-GP·MKGP)",     r"$\hat{y}_{\mathrm{GP}}$",   0.703, 0.456),
    ]
    for yi, kind, m_lbl, y_tag, lbl_x, lbl_y in m_specs:
        crisp_box(ax, 0.480, yi, 0.192, 0.064, fc="#FFFFFF", ec=FRAME_EC, lw=1.40, z=4)
        if kind == "tree":
            draw_mini_tree_icon(ax, 0.483, yi + 0.005, 0.052, 0.054, z=6)
        elif kind == "mlp":
            draw_mini_mlp_icon(ax, 0.483, yi + 0.005, 0.052, 0.054, z=6)
        else:
            draw_mini_gp_icon(ax, 0.483, yi + 0.005, 0.052, 0.054, z=6)
        ax.plot([0.538, 0.538], [yi + 0.006, yi + 0.058], color="#CBD5E1", lw=0.85, zorder=5)
        ax.text(0.605, yi + 0.032, m_lbl, ha="center", va="center", fontsize=10.6, fontweight="bold",
                color=INK, linespacing=1.08, zorder=6)
        sarrow(ax, 0.674, yi + 0.032, 0.722, 0.546, col=FRAME_EC, lw=1.40, ms=8.8)
        ax.text(lbl_x, lbl_y, y_tag, ha="center", va="center", fontsize=9.0, fontweight="bold",
                color=SLATE, zorder=7)

    # Compact NNLS Meta-Stacking Hub
    crisp_box(ax, 0.722, 0.484, 0.088, 0.124, fc="#FFFFFF", ec=FRAME_EC, lw=1.50, z=4)
    ax.text(0.766, 0.546, "NNLS\nMeta-\nStacking", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color=INK, linespacing=1.14, zorder=6)
    sarrow(ax, 0.810, 0.546, 0.826, 0.546, col=FRAME_EC, lw=1.55, ms=9.5)

    # REAL 1:1 Stacked Prediction Mini-Scatter (clean pure-white header matching all other cards!)
    crisp_box(ax, 0.828, 0.432, 0.156, 0.226, fc="#FFFFFF", ec=FRAME_EC, lw=1.55, z=4)
    ax.text(0.906, 0.637, "Stacked SOC " + r"$\hat{y}_i$", ha="center", va="center",
            fontsize=11.4, fontweight="bold", color=INK, zorder=6)
    ax.plot([0.836, 0.976], [0.618, 0.618], color="#CBD5E1", lw=0.90, zorder=5)
    ax_sc = fig.add_axes([0.858, 0.464, 0.116, 0.142])
    ax_sc.scatter(D["sc_obs"], D["sc_pred"], c=D["sc_z"], cmap="viridis", s=2.2, alpha=0.85,
                  linewidths=0, rasterized=True, zorder=2)
    ax_sc.plot([0, 95], [0, 95], color=CRIMSON, lw=1.25, zorder=3)
    ax_sc.set_xlim(0, 95); ax_sc.set_ylim(0, 95)
    ax_sc.set_xticks([0, 45, 90]); ax_sc.set_xticklabels(["0", "45", "90"], fontsize=7.6)
    ax_sc.set_yticks([0, 45, 90]); ax_sc.set_yticklabels(["0", "45", "90"], fontsize=7.6)
    ax_sc.set_xlabel("Obs.", fontsize=8.2, fontweight="bold", labelpad=0.8)
    ax_sc.set_ylabel("Pred.", fontsize=8.2, fontweight="bold", labelpad=0.5)
    ax_sc.text(0.06, 0.92, r"$R^2$=0.533", transform=ax_sc.transAxes, ha="left", va="top",
               fontsize=8.2, fontweight="bold", color=INK, zorder=5)
    ax_sc.tick_params(direction="in", length=2.0, pad=1.2)
    for sp in ax_sc.spines.values():
        sp.set_edgecolor(FRAME_EC); sp.set_linewidth(0.95)

    # Bottom Meta Weights Bar
    ax_mw = fig.add_axes([0.556, 0.384, 0.428, 0.036])
    ax_mw.set_xlim(0, 100); ax_mw.set_ylim(0, 1); ax_mw.axis("off")
    xc = 0.0
    for val, col, mlbl in [(72, PLUM, "Spatial GP 72%"), (19, ORANGE, "Tree 19%"), (9, GOLD, "9%")]:
        ax_mw.barh(0.5, val, left=xc, height=0.82, color=col, edgecolor=FRAME_EC, lw=1.00)
        tc = "white" if col == PLUM else INK
        ax_mw.text(xc + val * 0.5, 0.5, mlbl, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tc)
        xc += val
    ax.text(0.548, 0.402, "Weights:", ha="right", va="center", fontsize=11.0, fontweight="bold", color=SLATE, zorder=6)
    ax.text(0.730, 0.362, "14-Model Stacking & Nested CV", ha="center", va="center",
            fontsize=13.6, fontweight="bold", color=INK, zorder=6)

    # ===================== ROW 3: REAL RESULTS + SATELLITE-BACKED SUINING 10 m MAPS =====================
    crisp_box(ax, 0.068, 0.044, 0.278, 0.268, fc="#FFFFFF", ec=SUB_EC, lw=1.45, z=2)
    ax31 = fig.add_axes([0.124, 0.114, 0.208, 0.182])
    ret_k = ["H4_L4_Relaxed", "N_moderate", "H2_L2_Strict", "N_strict", "H1_L1_Best"]
    ret_v = [100.0] + [D["j05"]["rules"][k]["soc_mineral"]["retention_pct"] for k in ret_k]
    bar_cols = [PLUM, "#6E2356", CRIMSON, ORANGE, "#EC9B4B", GOLD]
    ax31.bar(np.arange(6), ret_v, width=0.64, color=bar_cols, edgecolor=FRAME_EC, lw=0.95, zorder=3)
    ax31.set_xticks(np.arange(6))
    ax31.set_xticklabels(["C0", "H4", "N-\nmod", "H2", "N-\nstrict", "H1"], fontsize=9.8, linespacing=0.90)
    ax31.set_yticks([0, 50, 100]); ax31.set_yticklabels(["0", "50", "100"], fontsize=10.4)
    ax31.set_ylim(0, 118); ax31.set_ylabel("Retained (%)", fontsize=11.6, fontweight="bold", labelpad=1.5)
    ax31.text(0.97, 0.95, "92.2% bias\nartifact", transform=ax31.transAxes, ha="right", va="top",
              fontsize=10.4, fontweight="bold", color=CRIMSON)
    sl.style_rse_axes(ax31, grid_axis="y", closed_box=False); ax31.tick_params(length=2.8, pad=1.8)
    ax.text(0.207, 0.061, "EU Omission Bias", ha="center", va="center",
            fontsize=12.2, fontweight="bold", color=INK, zorder=6)

    crisp_box(ax, 0.356, 0.044, 0.282, 0.268, fc="#FFFFFF", ec=SUB_EC, lw=1.45, z=2)
    ax32 = fig.add_axes([0.418, 0.114, 0.208, 0.182])
    sp_m = D["j08"]["targets"]["socs_all"]["spat100"]["models"]
    r10_m = D["j08"]["targets"]["socs_all"]["rand10"]["models"]
    lbl4 = ["PLSR", "LGBM", "GW-GP", "Stack"]
    v_sp = [sp_m["PLSR"]["r2"], sp_m["LightGBM"]["r2"], sp_m["GW50_GP"]["r2"], sp_m["QABC-SuperStack"]["r2"]]
    v_r10 = [r10_m["PLSR"]["r2"], r10_m["LightGBM"]["r2"], r10_m["GW50_GP"]["r2"], r10_m["QABC-SuperStack"]["r2"]]
    x4 = np.arange(4)
    ax32.bar(x4 - 0.17, v_sp, width=0.33, color=ORANGE, edgecolor=FRAME_EC, lw=0.90, label="100-km")
    ax32.bar(x4 + 0.17, v_r10, width=0.33, color=PLUM, edgecolor=FRAME_EC, lw=0.90, label="10-fold")
    ax32.set_xticks(x4); ax32.set_xticklabels(lbl4, fontsize=10.2)
    ax32.set_ylim(0.34, 0.61); ax32.set_yticks([0.35, 0.45, 0.55]); ax32.set_yticklabels(["0.35", "0.45", "0.55"], fontsize=10.4)
    ax32.set_ylabel(r"Stock $R^2$", fontsize=11.6, fontweight="bold", labelpad=1.5)
    sl.style_rse_axes(ax32, grid_axis="y", closed_box=False); ax32.tick_params(length=2.8, pad=1.8)
    ax32.legend(loc="upper left", fontsize=10.0, frameon=False, handlelength=1.1, borderpad=0.1)
    ax.text(0.497, 0.061, "Continental R² (0.492 / 0.533)", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color=INK, zorder=6)

    # Suining 10 m SOC & 90% PI/AOA on REAL SATELLITE RGB BACKDROPS!
    crisp_box(ax, 0.648, 0.044, 0.336, 0.268, fc="#FFFFFF", ec=SUB_EC, lw=1.45, z=2)
    ax33a = fig.add_axes([0.660, 0.118, 0.150, 0.162])
    v2, v98 = np.nanpercentile(D["soc_arr"], [2, 98])
    draw_suining_on_sat(ax33a, D["sn_sat"], D["soc_arr"], D["sn_bounds"], plt.get_cmap("inferno_r"), v2, v98, dim_sat=0.86)
    ax.text(0.735, 0.296, "10 m SOC (g kg⁻¹)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK, zorder=6)

    ax33b = fig.add_axes([0.824, 0.118, 0.150, 0.162])
    p2, p98 = np.nanpercentile(D["pi90_arr"], [2, 98])
    im33b = draw_suining_on_sat(ax33b, D["sn_sat"], D["pi90_arr"], D["sn_bounds"], plt.get_cmap("magma_r"), p2, p98,
                                aoa_arr=D["aoa_arr"], dim_sat=0.86)
    ax.text(0.899, 0.296, "90% PI (g kg⁻¹) & AOA", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK, zorder=6)

    cax33 = fig.add_axes([0.672, 0.097, 0.126, 0.012])
    cb_a = fig.colorbar(mpl.cm.ScalarMappable(cmap=plt.get_cmap("inferno_r"), norm=mpl.colors.Normalize(v2, v98)),
                        cax=cax33, orientation="horizontal")
    cb_a.outline.set_linewidth(0.8); cb_a.set_ticks([round(v2, 1), round(v98, 1)])
    cb_a.set_ticklabels([f"{v2:.1f}", f"{v98:.1f}"])
    cb_a.ax.tick_params(labelsize=9.6, length=2.2, pad=1.0)

    cax34 = fig.add_axes([0.836, 0.097, 0.126, 0.012])
    cb_b = fig.colorbar(im33b, cax=cax34, orientation="horizontal")
    cb_b.outline.set_linewidth(0.8); cb_b.set_ticks([round(p2, 1), round(p98, 1)])
    cb_b.set_ticklabels([f"{p2:.1f}", f"{p98:.1f}"])
    cb_b.ax.tick_params(labelsize=9.6, length=2.2, pad=1.0)

    ax.text(0.816, 0.061, "Suining 10 m (0% Gaps; 90.6% PI)", ha="center", va="center",
            fontsize=11.4, fontweight="bold", color=INK, zorder=6)

    ax.text(0.525, 0.024, "Multi-Scale Evaluation & 10 m Operational Mapping",
            ha="center", va="center", fontsize=14.0, fontweight="bold", color=INK, zorder=6)

    sl.save_fig(fig, "Fig01_study_workflow", dpi=600)


def main() -> None:
    D = load_real_demo_data()
    build_graphical_abstract(D)
    build_fig01(D)


if __name__ == "__main__":
    main()
