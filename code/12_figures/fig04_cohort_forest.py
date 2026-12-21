#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig04_cohort_forest.py
Refined, cohesive academic cohort forest plot harmonized with the paper's Gold-Orange-Plum-Crimson palette:
  - Unified warm-editorial 5-tier palette (Cream-Amber / Soft-Apricot / Pearl-Slate / Plum-Mist / Rose-Crimson)
  - 100% opaque crisp jet-black (and pure-white on deep crimson) bold text in left cohort strip (zero faded text!)
  - Left cohort strip spans 100.0% EXACT SAME HEIGHT as panels (a) and (b) (zero top/bottom gap)
  - Spacious, symmetric 2-row bottom legend (Row 1: 5 cohort swatches; Row 2: 2 CI markers) with ample vertical gap below x-axis labels
  - Borderless bold '92.2% selection artifact' callout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_lib as sl


def extract_panel_rows(suite: dict, b_c_suite: dict) -> list[dict]:
    rows = []
    cc_bs = b_c_suite["cohort_C"]
    for key, lbl in [
        ("H4_L4_Relaxed", "H4 (apparent)"),
        ("N_moderate", "N-mod (apparent)"),
        ("H2_L2_Strict", "H2 (apparent)"),
        ("N_strict", "N-strict (apparent)"),
        ("H1_L1_Best", "H1 (apparent)"),
    ]:
        t = cc_bs[key]
        rows.append({"label": lbl, "grp": "C", "d": t["delta"], "lo": t["ci_low"], "hi": t["ci_high"]})

    ipw_bs = b_c_suite["ipw_oof_vs_c0_oof"]
    for key, lbl in [("H2_L2_Strict", "IPW · H2"), ("N_strict", "IPW · N-strict")]:
        t = ipw_bs[key]
        rows.append({"label": lbl, "grp": "IPW", "d": t["delta"], "lo": t["ci_low"], "hi": t["ci_high"]})

    a_ns = suite["cohort_A_Nstrict"]
    for pk, lbl in [("E2_strict_vs_C0_mae", "N-strict (matched)"), ("E2_QABC_Q_vs_C0_mae", "QABC+Q (matched N-strict)")]:
        t = a_ns[pk]
        rows.append({"label": lbl, "grp": "A", "d": t["delta"], "lo": t["ci_low"], "hi": t["ci_high"]})

    a_h1 = suite["cohort_A_H1"]
    for pk, lbl in [("E2_strict_vs_C0_mae", "H1 (matched)"), ("E2_QABC_Q_vs_C0_mae", "QABC+Q (matched H1)")]:
        t = a_h1[pk]
        rows.append({"label": lbl, "grp": "A", "d": t["delta"], "lo": t["ci_low"], "hi": t["ci_high"]})

    pt = suite["paired_tests"]
    for pk, lbl in [
        ("BP_vs_C0_Clear", "BP (vs. C0)"),
        ("HF_primary_vs_C0_Clear", "HF (vs. C0)"),
        ("QABC_Q_vs_C0_Clear", "QABC+Q (vs. C0)"),
    ]:
        t = pt[pk]["mae"]
        rows.append({"label": lbl, "grp": "B", "d": t["delta"], "lo": t["ci_low"], "hi": t["ci_high"]})

    e3 = pt["E3_QABC_Q_vs_HF_primary"]["mae"]
    rows.append({"label": "QABC+Q (vs. HF)", "grp": "B_HF", "d": e3["delta"], "lo": e3["ci_low"], "hi": e3["ci_high"]})
    return rows


def main() -> None:
    sl.apply_rse_style(base_size=12.4)
    bjson = json.loads((sl.RESULTS_DIR / "06_composite_benchmark.json").read_text(encoding="utf-8"))
    bjson_c = json.loads((sl.RESULTS_DIR / "06b_cohortC_cluster_bootstrap.json").read_text(encoding="utf-8"))

    rows_soc = extract_panel_rows(bjson["suites"]["soc_conc_SpecEnv"], bjson_c["suites"]["soc_conc_SpecEnv"])
    rows_socs = extract_panel_rows(bjson["suites"]["socs_all_SpecEnv"], bjson_c["suites"]["socs_all_SpecEnv"])

    n_rows = len(rows_soc)
    y_pos = np.arange(n_rows)[::-1]
    ylim_bot = -0.55
    ylim_top = n_rows + 0.30

    # Cohesive warm-editorial palette harmonized with the manuscript's Gold-Orange-Plum-Crimson scheme:
    # (group_label, y0, y1, label_bg, bar_bg_opaque, data_bg, text_color, edge_color)
    COHORT_BLOCKS = [
        ("Cohort C", y_pos[4] - 0.5,  ylim_top,       "#FBF2DC", "#F2D49B", "#FDFBF6", "#111827", "#B88428"),
        ("IPW",      y_pos[6] - 0.5,  y_pos[4] - 0.5, "#FCE8DA", "#F0BF9E", "#FFFFFF", "#111827", "#C25E28"),
        ("Cohort A", y_pos[10] - 0.5, y_pos[6] - 0.5, "#EEF1F5", "#D2DAE4", "#F8F9FB", "#111827", "#475569"),
        ("Cohort B", y_pos[13] - 0.5, y_pos[10] - 0.5,"#EFEBF5", "#CFC0DF", "#FFFFFF", "#111827", "#5B3278"),
        ("vs. HF",   ylim_bot,        y_pos[13] - 0.5,"#F9E3E9", "#A82846", "#FCF4F6", "#FFFFFF", "#8C1D3A"),
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.10, 8.05), sharey=True)
    fig.subplots_adjust(wspace=0.065, left=0.262, right=0.988, top=0.938, bottom=0.198)

    def _row_bg(y_val: float) -> str:
        for _, y0_b, y1_b, _, _, data_bg, _, _ in COHORT_BLOCKS:
            if y0_b <= y_val <= y1_b:
                return data_bg
        return "#FFFFFF"

    for ax, rows, xlabel, xlim, letter in [
        (ax_a, rows_soc, r"ΔMAE (g kg$^{-1}$)", (-1.88, 0.58), "a"),
        (ax_b, rows_socs, r"ΔMAE (Mg C ha$^{-1}$)", (-2.78, 1.08), "b"),
    ]:
        for _, y0_b, y1_b, _, _, data_bg, _, _ in COHORT_BLOCKS:
            ax.axhspan(y0_b, y1_b, color=data_bg, zorder=-3)
            ax.axhline(y0_b, color="#CBD5E1", lw=0.80, zorder=0)

        ax.axvline(0.0, color="#1F2937", lw=1.30, ls="-", zorder=1)
        ax.text(-0.025 * (xlim[1] - xlim[0]), ylim_top - 0.16, "← Lower error", ha="right", va="top",
                fontsize=12.0, color="#A82846", fontweight="bold", zorder=6)
        ax.text(+0.025 * (xlim[1] - xlim[0]), ylim_top - 0.16, "Higher →", ha="left", va="top",
                fontsize=12.0, color="#4B5563", fontweight="bold", zorder=6)

        span_x = xlim[1] - xlim[0]
        est_txt_w = 0.200 * span_x
        gap = 0.024 * span_x
        for row_idx, (y, r) in enumerate(zip(y_pos, rows)):
            is_flag = (r["grp"] == "B_HF")
            sig = (r["hi"] < 0.0) or (r["lo"] > 0.0)
            col = "#A82846" if is_flag else "#111827"
            ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=2.4 if is_flag else 1.65,
                    solid_capstyle="butt", zorder=3)
            ax.scatter([r["d"]], [y], s=74 if is_flag else 46, marker="D" if is_flag else "o",
                       facecolor=col if sig else "white", edgecolor=col, lw=1.40, zorder=4)

            txt = sl.fmt_minus(r["d"], "+.3f")
            tcol = "#A82846" if is_flag else "#111827"
            rbg = _row_bg(y)
            tbox = dict(boxstyle="square,pad=0.04", facecolor=rbg, edgecolor="none", alpha=0.94)

            if letter == "a" and row_idx == 7:
                ax.text(r["hi"] + gap, y, txt, va="center", ha="left", fontsize=11.4,
                        fontweight="bold", color=tcol, bbox=tbox, zorder=6)
                continue

            right_x0 = r["hi"] + gap
            right_x1 = right_x0 + est_txt_w
            left_x1 = r["lo"] - gap
            left_x0 = left_x1 - est_txt_w
            right_crosses_zero = (right_x0 < 0.012 * span_x) and (right_x1 > -0.012 * span_x)
            left_crosses_zero = (left_x0 < 0.012 * span_x) and (left_x1 > -0.012 * span_x)

            if (not right_crosses_zero) and (right_x1 <= xlim[1] - 0.01 * span_x):
                ax.text(right_x0, y, txt, va="center", ha="left", fontsize=11.4,
                        fontweight="bold", color=tcol, bbox=tbox, zorder=6)
            elif (not left_crosses_zero) and (left_x0 >= xlim[0] + 0.01 * span_x):
                ax.text(left_x1, y, txt, va="center", ha="right", fontsize=11.4,
                        fontweight="bold", color=tcol, bbox=tbox, zorder=6)
            elif right_x1 <= xlim[1] - 0.01 * span_x:
                ax.text(max(right_x0, 0.025 * span_x), y, txt, va="center", ha="left", fontsize=11.4,
                        fontweight="bold", color=tcol, bbox=tbox, zorder=6)
            else:
                ax.text(left_x1, y, txt, va="center", ha="right", fontsize=11.4,
                        fontweight="bold", color=tcol, bbox=tbox, zorder=6)

        if letter == "a":
            y_c_ns = y_pos[3]
            y_a_ns = y_pos[7]
            ax.plot([-1.30, -1.68], [y_c_ns, y_c_ns], color="#A82846", lw=1.60, ls="-", zorder=7)
            ax.annotate(
                "", xy=(-0.24, y_a_ns), xytext=(-1.68, y_c_ns),
                arrowprops=dict(arrowstyle="-|>,head_length=0.52,head_width=0.30",
                                lw=1.60, color="#A82846", ls="-",
                                connectionstyle="angle,angleA=-90,angleB=180,rad=0"),
                zorder=7,
            )
            ax.text(-1.80, y_pos[8] - 0.50, "92.2% selection\nartifact", ha="left", va="center",
                    fontsize=11.4, fontweight="bold", color="#A82846", zorder=8)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim_bot, ylim_top)
        ax.set_xlabel(xlabel, fontsize=14.6, fontweight="bold", labelpad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1F2937"); sp.set_linewidth(1.15)
        ax.tick_params(direction="out", length=3.8, width=1.0, labelsize=12.4)
        sl.add_panel_label(ax, letter, x=-0.01, y=1.018, fontsize=16.5)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r["label"] for r in rows_soc], fontsize=12.2, fontweight="bold", color="#111827")
    ax_a.get_yticklabels()[-1].set_color("#A82846")

    # Left cohort strip: tightened right beside longest row label (zero wasted blank corridor!)
    trans_y = ax_a.get_yaxis_transform()
    strip_w = 0.708
    bar_w = 0.132
    for g_lbl, y0_b, y1_b, lbl_bg, bar_bg, _, txt_col, _ in COHORT_BLOCKS:
        ax_a.add_patch(mpatches.Rectangle((-strip_w, y0_b), strip_w, y1_b - y0_b, transform=trans_y,
                                          facecolor=lbl_bg, edgecolor="none", clip_on=False, zorder=1))
        ax_a.add_patch(mpatches.Rectangle((-strip_w, y0_b), bar_w, y1_b - y0_b, transform=trans_y,
                                          facecolor=bar_bg, edgecolor="none", clip_on=False, zorder=2))
        ax_a.plot([-strip_w, 0.0], [y0_b, y0_b], transform=trans_y, color="#CBD5E1", lw=0.80,
                  clip_on=False, zorder=3)
        ymid = 0.5 * (y0_b + y1_b)
        rot = 90 if (y1_b - y0_b) >= 2.0 else 0
        fs = 13.8 if rot == 90 else 11.4
        ax_a.text(-strip_w + bar_w * 0.50, ymid, g_lbl, transform=trans_y, ha="center", va="center",
                  rotation=rot, fontsize=fs, fontweight="bold", color=txt_col, alpha=1.0,
                  clip_on=False, zorder=20)
    # Crisp vertical separator between left bar and row labels + uniform outer rectangle flush with ax_a
    ax_a.plot([-strip_w + bar_w, -strip_w + bar_w], [ylim_bot, ylim_top], transform=trans_y,
              color="#94A3B8", lw=0.85, clip_on=False, zorder=15)
    ax_a.add_patch(mpatches.Rectangle((-strip_w, ylim_bot), strip_w, ylim_top - ylim_bot, transform=trans_y,
                                      facecolor="none", edgecolor="#1F2937", lw=1.15, clip_on=False, zorder=25))

    # Spacious, symmetric 2-row bottom legend well separated from ΔMAE x-axis labels!
    row1_handles = [
        mpatches.Patch(facecolor="#F2D49B", edgecolor="#B88428", lw=0.9, label="Cohort C (apparent)"),
        mpatches.Patch(facecolor="#F0BF9E", edgecolor="#C25E28", lw=0.9, label="IPW Cohort C"),
        mpatches.Patch(facecolor="#D2DAE4", edgecolor="#475569", lw=0.9, label="Cohort A (matched)"),
        mpatches.Patch(facecolor="#CFC0DF", edgecolor="#5B3278", lw=0.9, label="Cohort B (vs. C0)"),
        mpatches.Patch(facecolor="#A82846", edgecolor="#8C1D3A", lw=0.9, label="QABC+Q (vs. HF)"),
    ]
    row2_handles = [
        mlines.Line2D([], [], color="#111827", marker="o", ms=7.8, mfc="#111827", lw=1.7,
                      label="95% BCa CI excludes 0"),
        mlines.Line2D([], [], color="#111827", marker="o", ms=7.8, mfc="white", lw=1.7,
                      label="95% BCa CI crosses 0"),
    ]
    leg1 = fig.legend(handles=row1_handles, loc="lower center", ncol=5, bbox_to_anchor=(0.505, 0.056),
                      frameon=False, fontsize=11.6, columnspacing=1.05, handletextpad=0.45, handlelength=1.4)
    fig.add_artist(leg1)
    fig.legend(handles=row2_handles, loc="lower center", ncol=2, bbox_to_anchor=(0.505, 0.012),
               frameon=False, fontsize=12.0, columnspacing=2.6, handletextpad=0.55, handlelength=2.0)

    sl.save_fig(fig, "Fig04_cohort_delta_mae_forest", dpi=600)


if __name__ == "__main__":
    main()
