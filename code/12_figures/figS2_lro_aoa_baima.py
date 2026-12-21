#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS2_lro_aoa_baima.py -> FigS3_lro_aoa
  - ZERO dashed lines (subtle clean solid horizontal gridlines!)
  - 100% sharp 90-degree rectangular legend boxes & percentage badges (zero rounded borders!)
  - Substantially enlarged crisp Times New Roman Bold typography (600 DPI).
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


def main() -> None:
    sl.apply_rse_style(base_size=11.0)
    j10 = json.loads((sl.RESULTS_DIR / "10_stats_and_regions.json").read_text(encoding="utf-8"))
    j17 = json.loads((sl.RESULTS_DIR / "17_revision_supplements.json").read_text(encoding="utf-8"))

    K_SAND, K_PLUM, K_ORNG, K_GOLD = "#EFE5D5", "#4A1942", "#DF6B3B", "#F4B950"

    fig, axes = plt.subplots(1, 3, figsize=(10.10, 5.10), gridspec_kw={"width_ratios": [1.58, 0.74, 0.74]})
    fig.subplots_adjust(wspace=0.35, left=0.078, right=0.988, top=0.895, bottom=0.190)

    # (a) Held-out European zone LRO MAE (SOC concentration, g kg^-1)
    ax = axes[0]
    lro38 = j10["leave_bioregion_out"]["soc_conc"]["regions"]
    lro843 = j17["lro_843"]["soc_conc"]["regions"]
    regs = sorted(lro38.keys())
    short_r = ["Atlantic\nWest", "Boreal–\nNordic", "Central\nCont.", "Eastern\nPann.", "Medit."]
    x = np.arange(len(regs)); w = 0.195

    series = [
        ([lro38[r]["methods"]["C0_Clear"]["mae"] for r in regs], K_SAND, "C0 (p = 31)"),
        ([lro38[r]["methods"]["HF_primary"]["mae"] for r in regs], K_GOLD, "HF (p = 31)"),
        ([lro38[r]["methods"]["QABC+Q"]["mae"] for r in regs], K_ORNG, "QABC+Q (p = 38)"),
        ([lro843[r]["Ensemble_843"]["mae"] for r in regs], K_PLUM, "Stack (p = 843)"),
    ]
    for i, (vals, col, lbl) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, edgecolor="#111827", lw=0.95, label=lbl, zorder=3)
        if i == 3:
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=9.4, fontweight="bold", color=K_PLUM, zorder=6)

    ax.set_xticks(x); ax.set_xticklabels(short_r, fontsize=10.2)
    ax.set_ylim(0, 9.8)
    ax.set_ylabel(r"LRO MAE (g kg$^{-1}$)", fontsize=12.0, fontweight="bold")
    ax.grid(axis="y", color="#E5E7EB", ls="-", lw=0.65, zorder=0)
    for sp in ax.spines.values():
        sp.set_edgecolor("#111827"); sp.set_linewidth(1.05)
    ax.tick_params(direction="out", length=3.5, width=0.9, labelsize=10.2)
    ax.legend(loc="upper center", ncol=2, fontsize=9.4, frameon=True, fancybox=False,
              facecolor="white", framealpha=0.96, edgecolor="#334155", columnspacing=0.9)
    sl.add_panel_label(ax, "a", x=-0.01, y=1.028, fontsize=14.6)

    a38_c = j10["leave_bioregion_out"]["soc_conc"]["overall_aoa_audit"]
    a843_c = j17["lro_843"]["soc_conc"]["overall_aoa_audit"]
    a38_s = j10["leave_bioregion_out"]["socs_all"]["overall_aoa_audit"]
    a843_s = j17["lro_843"]["socs_all"]["overall_aoa_audit"]

    aoa_specs = [
        (axes[1], "b", [a38_c["mae_in_aoa"], a843_c["mae_in_aoa"]], [a38_c["mae_out_aoa"], a843_c["mae_out_aoa"]],
         [100.0 * (a38_c["mae_out_aoa"] / a38_c["mae_in_aoa"] - 1.0), float(a843_c["out_vs_in_pct"])],
         r"Pooled LRO MAE (g kg$^{-1}$)", 11.2, True),
        (axes[2], "c", [a38_s["mae_in_aoa"], a843_s["mae_in_aoa"]], [a38_s["mae_out_aoa"], a843_s["mae_out_aoa"]],
         [100.0 * (a38_s["mae_out_aoa"] / a38_s["mae_in_aoa"] - 1.0), float(a843_s["out_vs_in_pct"])],
         r"Pooled LRO MAE (Mg C ha$^{-1}$)", 22.8, False),
    ]
    xb = np.arange(2); wb = 0.35

    def _f2(v: float) -> str:
        return str(Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    for ax_p, letter, in_v, out_v, pcts, ylab, ylim_hi, show_leg in aoa_specs:
        ax_p.bar(xb - wb / 2, in_v, width=wb, color=K_PLUM, edgecolor="#111827", lw=0.95, label="Inside AOA", zorder=3)
        ax_p.bar(xb + wb / 2, out_v, width=wb, color=K_ORNG, edgecolor="#111827", lw=0.95, label="Outside AOA", zorder=3)
        dy_val = 0.022 * ylim_hi
        dy_box = 0.125 * ylim_hi
        val_bbox = dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.84)
        for idx_b, (vi, vo, pc) in enumerate(zip(in_v, out_v, pcts)):
            ax_p.text(xb[idx_b] - wb / 2, vi + dy_val, _f2(vi),
                      ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=K_PLUM, bbox=val_bbox, zorder=5)
            ax_p.text(xb[idx_b] + wb / 2, vo + dy_val, _f2(vo),
                      ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#B44B1A", bbox=val_bbox, zorder=5)
            ax_p.text(xb[idx_b], max(vi, vo) + dy_box, f"+{pc:.1f}%", ha="center", va="bottom",
                      fontsize=9.4, fontweight="bold", color="#9B2226",
                      bbox=dict(boxstyle="square,pad=0.20", facecolor="#FAF1F3", edgecolor="#A82846", lw=0.90), zorder=6)
        ax_p.set_xticks(xb)
        ax_p.set_xticklabels(["Baseline\n(p = 38)", "Enriched\n(p = 843)"], fontsize=10.2)
        ax_p.set_xlim(-0.54, 1.54); ax_p.set_ylim(0, ylim_hi)
        ax_p.set_ylabel(ylab, fontsize=11.8, fontweight="bold")
        ax_p.grid(axis="y", color="#E5E7EB", ls="-", lw=0.65, zorder=0)
        for sp in ax_p.spines.values():
            sp.set_edgecolor("#111827"); sp.set_linewidth(1.05)
        ax_p.tick_params(direction="out", length=3.5, width=0.9, labelsize=10.2)
        if show_leg:
            ax_p.legend(loc="upper left", fontsize=9.2, frameon=True, fancybox=False,
                        facecolor="white", framealpha=0.96, edgecolor="#334155")
        sl.add_panel_label(ax_p, letter, x=-0.01, y=1.028, fontsize=14.6)

    sl.save_fig(fig, "FigS3_lro_aoa", dpi=600)


if __name__ == "__main__":
    main()
