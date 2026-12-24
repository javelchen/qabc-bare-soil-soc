#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS6_pixel_mechanism_cases.py
Real-pixel mechanism case study illustrating how continuous softmax weighting
QABC(tau) adapts effective averaged scene counts (N_eff) and composite Sentinel-2
reflectance spectra across two contrasting European LUCAS 2018 mineral croplands:
  (a, c) Intensively tilled low-SOC annual field passing H1 & N-strict
  (b, d) Humid carbon-rich cropland failing discrete hard thresholds (C0 fallback)

Strictly enforces 100% Times New Roman Bold, inferno_r-harmonic palette,
sharp rectangular boxes, ZERO dashed lines, ZERO panel text titles (600 DPI).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


def main() -> None:
    sl.apply_rse_style(base_size=10.8)
    j19 = json.loads((sl.RESULTS_DIR / "19_tau_ablation_and_pixel_cases.json").read_text(encoding="utf-8"))
    ca = j19["pixel_cases"]["case_A_tilled_lowSOC"]
    cb = j19["pixel_cases"]["case_B_humid_highSOC"]

    # Unified inferno_r-harmonic palette (zero dashed lines, sharp boxes)
    C_SCORE = "#1F2937"
    C_TAU03 = "#5B1A5C"   # deep plum
    C_TAU15 = "#D48224"   # warm amber-gold
    C_CRIMSON = "#B91C1C" # crimson (passing hard rule / QABC highlight)
    C_C0 = "#6B7280"      # cool slate gray
    C_BP = "#E8A648"      # golden ochre
    C_HF = "#2878B5"      # crisp muted steel blue (only where HF != C0)

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.85))
    fig.subplots_adjust(left=0.078, right=0.925, top=0.895, bottom=0.105, wspace=0.33, hspace=0.34)
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # ------------------------------------------------------------------
    # Row 1: Daily bareness score S_t & softmax weights w_{i,t}
    # ------------------------------------------------------------------
    for ax, case, letter in [(ax_a, ca, "a"), (ax_b, cb, "b")]:
        doy = np.asarray(case["doy"], dtype=float)
        st = np.asarray(case["S_t"], dtype=float)
        w03 = np.asarray(case["tau_profiles"]["0.03"]["weights"], dtype=float)
        w15 = np.asarray(case["tau_profiles"]["0.15"]["weights"], dtype=float)
        pass_ns = np.asarray(case["pass_nstrict"], dtype=bool)
        pass_h1 = np.asarray(case["pass_h1"], dtype=bool)

        ax2 = ax.twinx()
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

        # Bar widths in DOY units (clean non-overlapping side-by-side)
        bw = 4.2
        ax2.bar(doy - bw * 0.52, w03, width=bw, color=C_TAU03, alpha=0.82, edgecolor="#111827", lw=0.45,
                label=r"Weight $w_{i,t}$ ($\tau$ = 0.03)", zorder=2)
        ax2.bar(doy + bw * 0.52, w15, width=bw, color=C_TAU15, alpha=0.85, edgecolor="#111827", lw=0.45,
                label=r"Weight $w_{i,t}$ ($\tau$ = 0.15)", zorder=2)

        ax.plot(doy, st, color=C_SCORE, lw=1.75, ls="-", marker="o", ms=4.2,
                markerfacecolor="white", markeredgecolor=C_SCORE, markeredgewidth=1.1,
                label=r"Daily bareness score $S_t$", zorder=5)

        if np.any(pass_ns):
            ax.scatter(doy[pass_ns], st[pass_ns], s=48, marker="D", color=C_CRIMSON,
                       edgecolor="white", lw=0.65, label="Passes N-strict", zorder=7)
        if np.any(pass_h1):
            ax.scatter(doy[pass_h1], st[pass_h1], s=78, marker="*", color="#F59E0B",
                       edgecolor="#111827", lw=0.55, label="Passes H1", zorder=8)

        ax.set_xlim(1, 366)
        ax.set_ylim(0.0, 1.15)
        wmax = max(float(w03.max()), float(w15.max()), 0.25)
        ax2.set_ylim(0.0, min(1.05, wmax * 1.38))

        ax.set_xticks([1, 60, 121, 182, 244, 305, 365])
        ax.set_xticklabels(["Jan", "Mar", "May", "Jul", "Sep", "Nov", "Dec"], fontsize=9.8)
        ax.set_xlabel("2018 acquisition month", fontsize=11.0, fontweight="bold", labelpad=4)
        ax.set_ylabel(r"Daily bareness score $S_t$", fontsize=11.0, fontweight="bold")
        ax2.set_ylabel(r"Softmax weight $w_{i,t}$", fontsize=10.6, fontweight="bold", color=C_TAU03)
        ax2.tick_params(axis="y", colors=C_TAU03, direction="out", length=3.2, width=0.9, labelsize=9.6)
        ax.tick_params(direction="out", length=3.2, width=0.9, labelsize=9.8)

        for sp in ax.spines.values():
            sp.set_edgecolor("#111827"); sp.set_linewidth(1.0)
        for sp in ax2.spines.values():
            sp.set_edgecolor("#111827"); sp.set_linewidth(1.0)

        ne03 = case["tau_profiles"]["0.03"]["N_eff"]
        ne15 = case["tau_profiles"]["0.15"]["N_eff"]
        hw03 = case["tau_profiles"]["0.03"]["H_w"]
        hw15 = case["tau_profiles"]["0.15"]["H_w"]
        info_txt = (
            f"{case['country']} | SOC = {case['soc_g_kg']:.1f} g kg$^{{-1}}$ | $T_i$ = {case['T_i']}\n"
            f"$S_{{max}}$ = {case['S_max']:.2f}, H1/N-strict = {case['H1_nobs']}/{case['N_strict_nobs']}\n"
            f"$N_{{eff}}$($\\tau$=0.03) = {ne03:.1f} ($H_w$={hw03:.2f})\n"
            f"$N_{{eff}}$($\\tau$=0.15) = {ne15:.1f} ($H_w$={hw15:.2f})"
        )
        if letter == "a":
            box_x, box_ha = 0.975, "right"
        else:
            box_x, box_ha = 0.025, "left"
        ax.text(
            box_x, 0.968, info_txt, transform=ax.transAxes, ha=box_ha, va="top",
            fontsize=8.6, fontweight="bold", color="#111827",
            bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor="#334155", lw=0.8, alpha=0.95),
            zorder=15,
        )
        sl.add_panel_label(ax, letter, x=-0.01, y=1.025, fontsize=14.0)

    # Shared compact legend above top row
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a.right_ax.get_legend_handles_labels() if hasattr(ax_a, "right_ax") else ([], [])
    # Pull handles cleanly from dummy proxies so both rows have crisp legends
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    top_handles = [
        Line2D([0], [0], color=C_SCORE, lw=1.75, marker="o", ms=4.5, mfc="white", mec=C_SCORE, label=r"Daily score $S_t$"),
        Patch(facecolor=C_TAU03, edgecolor="#111827", lw=0.5, label=r"$w_{i,t}$ ($\tau$ = 0.03)"),
        Patch(facecolor=C_TAU15, edgecolor="#111827", lw=0.5, label=r"$w_{i,t}$ ($\tau$ = 0.15)"),
        Line2D([0], [0], color="none", marker="D", ms=6.2, mfc=C_CRIMSON, mec="white", label="Passes N-strict"),
        Line2D([0], [0], color="none", marker="*", ms=8.5, mfc="#F59E0B", mec="#111827", label="Passes H1"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.50, 0.988),
               ncol=5, frameon=False, fontsize=9.8, handlelength=1.6, columnspacing=1.2)

    # ------------------------------------------------------------------
    # Row 2: Composite 10-band Sentinel-2 reflectance spectra
    # ------------------------------------------------------------------
    bands = ca["spectra"]["bands"]
    x_pos = np.arange(len(bands), dtype=float)
    wl_lbls = [f"{b}\n({w})" for b, w in zip(bands, ca["spectra"]["wavelengths_nm"])]

    for ax, case, letter, show_hf_sep in [(ax_c, ca, "c", True), (ax_d, cb, "d", False)]:
        sp_c0 = np.asarray(case["spectra"]["C0"], dtype=float)
        sp_bp = np.asarray(case["spectra"]["BP"], dtype=float)
        sp_hf = np.asarray(case["spectra"]["HF"], dtype=float)
        sp_q03 = np.asarray(case["tau_profiles"]["0.03"]["spectrum"], dtype=float)
        sp_q15 = np.asarray(case["tau_profiles"]["0.15"]["spectrum"], dtype=float)

        ax.plot(x_pos, sp_c0, color=C_C0, lw=2.0, ls="-", marker="s", ms=4.6,
                label="C0 (unscreened median)" if show_hf_sep else "C0 = HF (fallback to median)", zorder=3)
        if show_hf_sep:
            ax.plot(x_pos, sp_hf, color=C_HF, lw=1.9, ls="-", marker="^", ms=4.8,
                    label=f"HF ({case['HF_tier'].split('_')[0]} tier)", zorder=4)
        ax.plot(x_pos, sp_bp, color=C_BP, lw=1.9, ls="-", marker="v", ms=4.8,
                label="BP (single barest date)", zorder=5)
        ax.plot(x_pos, sp_q15, color=C_TAU15, lw=2.2, ls="-", marker="D", ms=4.6,
                label=r"QABC ($\tau$ = 0.15)", zorder=6)
        ax.plot(x_pos, sp_q03, color=C_TAU03, lw=2.3, ls="-", marker="o", ms=5.0,
                label=r"QABC ($\tau$ = 0.03)", zorder=7)

        ymax = max(sp_c0.max(), sp_bp.max(), sp_hf.max(), sp_q03.max(), sp_q15.max())
        ax.set_ylim(0.0, ymax * 1.28)
        ax.set_xlim(-0.4, len(bands) - 0.6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(wl_lbls, fontsize=8.5)
        ax.set_xlabel("Sentinel-2 band and center wavelength (nm)", fontsize=10.8, fontweight="bold", labelpad=5)
        ax.set_ylabel("Surface reflectance", fontsize=11.0, fontweight="bold")
        sl.style_rse_axes(ax, grid_axis="y", closed_box=True)
        for sp in ax.spines.values():
            sp.set_edgecolor("#111827"); sp.set_linewidth(1.0)
        ax.tick_params(direction="out", length=3.2, width=0.9, labelsize=9.2)
        ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#334155",
                  facecolor="white", framealpha=0.95, fontsize=8.4, handlelength=1.6, borderpad=0.35, labelspacing=0.32)
        sl.add_panel_label(ax, letter, x=-0.01, y=1.025, fontsize=14.0)

    sl.save_fig(fig, "FigS6_pixel_mechanism_cases", dpi=600)


if __name__ == "__main__":
    main()
