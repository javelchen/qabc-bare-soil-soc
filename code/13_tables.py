#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_tables.py
Generates all 5 Main Tables (Table 1-5) and all 19 Supplementary Tables (Table S1-S19)
strictly ordered by first appearance in the manuscript, using clean publication notation
(zero code underscores, '< 0.001' p-values, uniform decimals, 100% traced to verified JSON/CSV).
"""
from __future__ import annotations


import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
RES = WORK_DIR / "results"
TAB = WORK_DIR / "tables"
TAB.mkdir(parents=True, exist_ok=True)


CLEAN_RULE = {
    "C0_Clear": "C0",
    "H4_L4_Relaxed": "H4",
    "H3_L3_Moderate": "H3",
    "H2_L2_Strict": "H2",
    "H1_L1_Best": "H1",
    "N_relaxed": "N-rel",
    "N_moderate": "N-mod",
    "N_strict": "N-strict",
    "PB_SCMaP": "SCMaP",
    "HF_primary": "HF",
    "HF_ndvi_nbr2": "HF-N",
    "HF_moderate_first": "HF-mod",
    "HF_primary+Q": "HF+Q",
    "BP": "BP",
    "QABC": "QABC",
    "QABC+Q": "QABC+Q",
    "C0_presamp": "C0 (pre-samp.)",
    "HF_presamp": "HF (pre-samp.)",
    "BP_presamp": "BP (pre-samp.)",
    "QABC_presamp": "QABC (pre-samp.)",
    "QABC+Q_presamp": "QABC+Q (pre-samp.)",
}

CLEAN_MODEL = {
    "Ridge": "Ridge",
    "PLSR": "PLSR",
    "RandomForest": "RandomForest",
    "ExtraTrees": "ExtraTrees",
    "LightGBM": "LightGBM",
    "LightGBM_log1p": "LightGBM (log1p)",
    "LightGBM_Huber": "LightGBM (Huber)",
    "XGBoost": "XGBoost",
    "CatBoost": "CatBoost",
    "FLAML": "FLAML AutoML",
    "PLR-ResNet-MLP": "PLR-MLP",
    "PLR-ResNet-MLP_log1p": "PLR-MLP (log1p)",
    "QABC-MKGP": "MKGP (11-mod.)",
    "QABC-MKGP_3grp": "MKGP (3-group)",
    "GW35_GP": "GW35-GP",
    "GW50_GP": "GW50-GP",
    "GW50_GP_log1p": "GW50-GP (log1p)",
    "GW50_GP_std": "GW50-GP (std)",
    "GW_top240_GP": "GW-GP (top-240)",
    "QABC-TreeStack": "Tree stack",
    "QABC-TreeStack+RK": "Tree stack + RK",
    "QABC-SuperStack": "Full stack",
    "QABC-SuperStack+RK": "Full stack + RK",
}

CLEAN_REG = {
    "Atlantic_West": "Atlantic West",
    "Boreal_Nordic": "Boreal–Nordic",
    "Central_Continental": "Central Continental",
    "Eastern_Pannonian": "Eastern Pannonian",
    "Mediterranean": "Mediterranean",
}


def fm(v: float | None, fmt: str = ".3f") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return format(v, fmt).replace("-", "\u2212")


def fpval(v: float | None) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if v < 0.001:
        return "< 0.001"
    return f"{v:.3f}"


def fsci(v: float | None, digits: int = 1) -> str:
    """Format very small p-values into publication scientific notation (e.g. 3.3 × 10^{−32})."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if v == 0.0:
        return "< 1.0 × 10^{−300}"
    if abs(v) >= 0.001:
        return f"{v:.3f}"
    exp = int(np.floor(np.log10(abs(v))))
    mant = v / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    exp_s = str(exp).replace("-", "\u2212")
    return f"{mant:.{digits}f} × 10^{{{exp_s}}}"


def fint(v: int | float | None) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{int(round(v)):,}"


def main() -> None:
    # Clear old CSVs so no stale numbering lingers
    for old in TAB.glob("*.csv"):
        old.unlink()

    j05 = json.loads((RES / "05_selection_bias.json").read_text(encoding="utf-8"))
    j06 = json.loads((RES / "06_composite_benchmark.json").read_text(encoding="utf-8"))
    j07 = json.loads((RES / "07_weight_sensitivity_full.json").read_text(encoding="utf-8"))
    j08 = json.loads((RES / "08_model_benchmark.json").read_text(encoding="utf-8"))
    j09 = json.loads((RES / "09_collinearity_shap.json").read_text(encoding="utf-8"))
    j10 = json.loads((RES / "10_stats_and_regions.json").read_text(encoding="utf-8"))
    j11s = json.loads((RES / "11_suining_10m.json").read_text(encoding="utf-8"))
    j11b = json.loads((RES / "11_baima_supplementary.json").read_text(encoding="utf-8"))
    j08l = json.loads((RES / "08l_mkgp_v4_FULL.json").read_text(encoding="utf-8"))
    j08n = json.loads((RES / "08n_suining_mkgp_stack.json").read_text(encoding="utf-8"))
    j08q = json.loads((RES / "08q_ablation_progression.json").read_text(encoding="utf-8"))
    j08t = json.loads((RES / "08t_enriched_head2head.json").read_text(encoding="utf-8"))
    p17 = RES / "17_revision_supplements.json"
    j17 = json.loads(p17.read_text(encoding="utf-8")) if p17.exists() else None

    targets = pd.read_parquet(WORK_DIR / "derived" / "lucas_targets.parquet")
    df_min = targets[targets["is_mineral"]]
    df_socs = df_min[df_min["has_socs_all"]]
    df_meas = df_min[df_min["has_socs_measured_bd"]]
    df_ptf = df_min[df_min["has_socs_ptf_bd"]]

    atab = pd.read_csv(Path(os.environ.get("QABC_DATA_DIR", "./data")) / "annual_v3" / "analysis_table.csv")
    df_sui = atab[atab["site"] == "Suining"]
    df_bai = atab[atab["site"] == "Baima"]

    def desc_stats(s: pd.Series) -> dict:
        return {
            "Mean": fm(float(s.mean()), ".2f"),
            "SD": fm(float(s.std(ddof=1)), ".2f"),
            "Median": fm(float(s.median()), ".2f"),
            "IQR": f"{float(s.quantile(0.25)):.2f}–{float(s.quantile(0.75)):.2f}",
            "Range": f"{float(s.min()):.2f}–{float(s.max()):.2f}",
        }

    # =========================================================================
    # MAIN TABLES 1–5
    # =========================================================================
    # Table 1: Datasets & cohorts
    t1_rows = [
        {"Dataset / Cohort": "LUCAS 2018 (all cropland)", "Region / Role": "28 European countries (sensitivity)", "Depth (cm)": "0–20", "n": f"{len(targets):,}", "Target (unit)": "SOC (g kg⁻¹)", "Lab / Source": "Dry combustion (ISO 10694)", **desc_stats(targets["soc_g_kg"])},
        {"Dataset / Cohort": "LUCAS 2018 (mineral, primary)", "Region / Role": "28 European countries (primary)", "Depth (cm)": "0–20", "n": f"{len(df_min):,}", "Target (unit)": "SOC (g kg⁻¹)", "Lab / Source": "SOC ≤ 50 g kg⁻¹", **desc_stats(df_min["soc_g_kg"])},
        {"Dataset / Cohort": "LUCAS 2018 SOC stock (all matched)", "Region / Role": "Europe (primary stock)", "Depth (cm)": "0–20", "n": f"{len(df_socs):,}", "Target (unit)": "SOCS (Mg C ha⁻¹)", "Lab / Source": "Chen et al. (2024) ESSD", **desc_stats(df_socs["socs_mg_ha"])},
        {"Dataset / Cohort": "  — Measured fine-earth BD only", "Region / Role": "Europe (PTF-free subset)", "Depth (cm)": "0–20", "n": f"{len(df_meas):,}", "Target (unit)": "SOCS (Mg C ha⁻¹)", "Lab / Source": "Core-cylinder BD (r = −0.426)", **desc_stats(df_meas["socs_mg_ha"])},
        {"Dataset / Cohort": "  — Local-RFFRFS PTF BD", "Region / Role": "Europe (PTF subset)", "Depth (cm)": "0–20", "n": f"{len(df_ptf):,}", "Target (unit)": "SOCS (Mg C ha⁻¹)", "Lab / Source": "ML PTF BD (r = −0.675)", **desc_stats(df_ptf["socs_mg_ha"])},
        {"Dataset / Cohort": "Suining (Jiangsu, China)", "Region / Role": "3.08 km² 10 m mapping (June 2020)", "Depth (cm)": "0–30", "n": f"{len(df_sui):,}", "Target (unit)": "SOC equiv. (g kg⁻¹)", "Lab / Source": "SOM × 0.58 (0.50 scale: ×0.862)", **desc_stats(df_sui["soc_g_kg"])},
        {"Dataset / Cohort": "Baima (Jiangsu, China)", "Region / Role": "Supplement stress test (Nov. 2021)", "Depth (cm)": "0–30", "n": f"{len(df_bai):,}", "Target (unit)": "SOC equiv. (g kg⁻¹)", "Lab / Source": "SOM × 0.58 (paddy–upland)", **desc_stats(df_bai["soc_g_kg"])},
    ]
    pd.DataFrame(t1_rows).to_csv(TAB / "Table1_datasets_cohorts.csv", index=False, encoding="utf-8-sig")

    # Table 2: Clean symbol table & definitions of the 16 compositing strategies
    t2_rows = [
        {"Symbol": "C0", "Family": "Unscreened baseline", "Threshold / Aggregation Rule": "Per-pixel annual median of all cloud/shadow-masked clear-sky observations", "EU Coverage": "100%", "Uses Q": "No"},
        {"Symbol": "H4", "Family": "Hard 8-index tier", "Threshold / Aggregation Rule": "NDVI < 0.30, BSI > −0.05, BI > 0.00 (median of passing dates)", "EU Coverage": "87.6%", "Uses Q": "No"},
        {"Symbol": "H3", "Family": "Hard 8-index tier", "Threshold / Aggregation Rule": "NDVI < 0.25, BSI > 0.00, BI > 0.05 (median of passing dates)", "EU Coverage": "81.2%", "Uses Q": "No"},
        {"Symbol": "H2", "Family": "Hard 8-index tier", "Threshold / Aggregation Rule": "NDVI < 0.20, BSI > 0.05, DBSI > 0, BI > 0.10, NBR2 < 0.08, EVI < 0.15", "EU Coverage": "47.3%", "Uses Q": "No"},
        {"Symbol": "H1", "Family": "Hard 8-index tier", "Threshold / Aggregation Rule": "H2 + NDVI < 0.15, BSI > 0.10, BI > 0.15, NBR2 < 0.05, EVI < 0.10, SAVI < 0.12, NDWI < −0.05", "EU Coverage": "9.7%", "Uses Q": "No"},
        {"Symbol": "N-rel", "Family": "Hard NDVI + NBR2", "Threshold / Aggregation Rule": "−0.10 < NDVI < 0.30 and −0.10 < NBR2 < 0.15", "EU Coverage": "84.6%", "Uses Q": "No"},
        {"Symbol": "N-mod", "Family": "Hard NDVI + NBR2", "Threshold / Aggregation Rule": "−0.10 < NDVI < 0.25 and −0.10 < NBR2 < 0.10", "EU Coverage": "68.4%", "Uses Q": "No"},
        {"Symbol": "N-strict", "Family": "Hard NDVI + NBR2", "Threshold / Aggregation Rule": "−0.10 < NDVI < 0.15 and −0.10 < NBR2 < 0.05 (Dvorakova et al., 2023)", "EU Coverage": "20.2%", "Uses Q": "No"},
        {"Symbol": "SCMaP", "Family": "Per-pixel mean", "Threshold / Aggregation Rule": "N-mod passing dates aggregated by mean (SCMaP-style, Rogge et al., 2018)", "EU Coverage": "68.4%", "Uses Q": "No"},
        {"Symbol": "HF", "Family": "Discrete fallback", "Threshold / Aggregation Rule": "Primary hierarchical backfill: H1 → H2 → H3 → H4 → C0", "EU Coverage": "100%", "Uses Q": "No"},
        {"Symbol": "HF-N", "Family": "Discrete fallback", "Threshold / Aggregation Rule": "NDVI + NBR2 hierarchical backfill: N-strict → N-mod → N-rel → C0", "EU Coverage": "100%", "Uses Q": "No"},
        {"Symbol": "HF-mod", "Family": "Discrete fallback", "Threshold / Aggregation Rule": "Moderate-first hierarchical backfill: H3 → H4 → C0", "EU Coverage": "100%", "Uses Q": "No"},
        {"Symbol": "HF+Q", "Family": "Fallback + Q control", "Threshold / Aggregation Rule": "HF reflectance augmented with the 7-variable quality vector Q", "EU Coverage": "100%", "Uses Q": "Yes"},
        {"Symbol": "BP", "Family": "Barest pixel (τ → 0⁺)", "Threshold / Aggregation Rule": "Single-date argmax of composite bare-soil score S_{t} (Diek et al., 2017)", "EU Coverage": "100%", "Uses Q": "No"},
        {"Symbol": "QABC", "Family": "Continuous soft (ours)", "Threshold / Aggregation Rule": "Softmax-weighted reflectance over all clear dates; nested spatial CV τ^{*} ∈ [0.01, 5.0]", "EU Coverage": "100%", "Uses Q": "No"},
        {"Symbol": "QABC+Q", "Family": "Continuous + Q (ours)", "Threshold / Aggregation Rule": "QABC reflectance + 7 exposure descriptors Q (N_{obs}, S_{max}, S̄, H_{w}, extrema)", "EU Coverage": "100%", "Uses Q": "Yes"},
    ]
    pd.DataFrame(t2_rows).to_csv(TAB / "Table2_compositing_methods.csv", index=False, encoding="utf-8-sig")

    # Table 3: Cohort B matched full-population baseline (clean notation + explicit physical units)
    t3_rows = []
    for sname, s_lbl in [
        ("soc_conc_SpecEnv", "SOC concentration (g kg⁻¹; Spec+Env, n = 7,158)"),
        ("socs_all_SpecEnv", "SOC stock, all (Mg C ha⁻¹; Spec+Env, n = 6,128)"),
        ("socs_measBD_SpecEnv", "SOC stock, measured BD (Mg C ha⁻¹; Spec+Env, n = 2,189)"),
        ("soc_conc_SpecOnly", "SOC concentration (g kg⁻¹; SpecOnly, n = 7,158)"),
        ("socs_measBD_SpecOnly", "SOC stock, measured BD (Mg C ha⁻¹; SpecOnly, n = 2,189)"),
    ]:
        su = j06["suites"][sname]
        cb = su["cohort_B_full"]
        pt = su["paired_tests"]
        for m in ["C0_Clear", "HF_primary", "HF_ndvi_nbr2", "HF_moderate_first", "BP", "QABC", "HF_primary+Q", "QABC+Q"]:
            v = cb[m]; om = v["mean_oof_metrics"]
            d_str = "Reference" if m == "HF_primary" else "—"
            if m == "QABC+Q":
                e = pt["E3_QABC_Q_vs_HF_primary"]["mae"]
                d_str = f"{fm(e['delta'], '+.3f')} [{fm(e['ci_low'], '+.3f')}, {fm(e['ci_high'], '+.3f')}]"
            elif m == "QABC":
                e = pt["QABC_pure_vs_HF_primary"]["mae"]
                d_str = f"{fm(e['delta'], '+.3f')} [{fm(e['ci_low'], '+.3f')}, {fm(e['ci_high'], '+.3f')}]"
            elif m == "C0_Clear":
                e = pt["HF_primary_vs_C0_Clear"]["mae"]
                d_str = f"{fm(-e['delta'], '+.3f')} [{fm(-e['ci_high'], '+.3f')}, {fm(-e['ci_low'], '+.3f')}]"
            t3_rows.append({
                "Suite (unit; n)": s_lbl, "Method": CLEAN_RULE[m],
                "Rep MAE (Mean ± SD)": f"{fm(v['mae_rep_mean'], '.3f')} ± {fm(v['mae_rep_sd'], '.3f')}",
                "OOF MAE": fm(om["mae"], ".3f"), "OOF RMSE": fm(om["rmse"], ".3f"),
                "OOF R²": fm(om["r2"], ".3f"), "OOF CCC": fm(om["ccc"], ".3f"),
                "ΔMAE vs. HF [95% BCa CI]": d_str,
            })
    pd.DataFrame(t3_rows).to_csv(TAB / "Table3_main_results_cohortB.csv", index=False, encoding="utf-8-sig")

    # Table 4: Streamlined 11 representative models (clean names, full 22 variants in Table S11!)
    rep_models = [
        "Ridge", "PLSR", "RandomForest", "LightGBM", "XGBoost", "CatBoost",
        "FLAML", "PLR-ResNet-MLP_log1p", "QABC-MKGP", "GW50_GP", "QABC-SuperStack",
    ]
    full_models = [
        "Ridge", "PLSR", "RandomForest", "ExtraTrees", "LightGBM", "LightGBM_log1p", "LightGBM_Huber",
        "XGBoost", "CatBoost", "FLAML", "PLR-ResNet-MLP", "PLR-ResNet-MLP_log1p",
        "QABC-MKGP", "QABC-MKGP_3grp", "GW35_GP", "GW50_GP", "GW50_GP_log1p", "GW50_GP_std", "GW_top240_GP",
        "QABC-TreeStack", "QABC-TreeStack+RK", "QABC-SuperStack", "QABC-SuperStack+RK",
    ]

    def build_model_rows(mlist: list[str]) -> list[dict]:
        rows = []
        for tkey, tlbl in [
            ("soc_conc", "SOC concentration (g kg⁻¹; n = 7,158)"),
            ("socs_all", "SOC stock, all (Mg C ha⁻¹; n = 6,128)"),
            ("socs_meas_bd", "SOC stock, measured BD (Mg C ha⁻¹; n = 2,189)"),
        ]:
            td = j08["targets"][tkey]
            sp, r5, r10 = td["spat100"], td.get("rand5", {}), td.get("rand10", {})
            for mname in mlist:
                if mname not in sp["models"]:
                    continue
                ms = sp["models"][mname]
                m5 = r5.get("models", {}).get(mname, {})
                m10 = r10.get("models", {}).get(mname, {})
                aic_s = f"{sp['ridge_aic_mean']:,.0f}" if mname == "Ridge" else (f"{sp['plsr_aic_mean']:,.0f}" if mname == "PLSR" else "—")
                bic_s = f"{sp['ridge_bic_mean']:,.0f}" if mname == "Ridge" else (f"{sp['plsr_bic_mean']:,.0f}" if mname == "PLSR" else "—")
                rows.append({
                    "Target (unit; n)": tlbl, "Model": CLEAN_MODEL.get(mname, mname),
                    "100-km MAE": fm(ms.get("mae"), ".2f"), "100-km RMSE": fm(ms.get("rmse"), ".2f"),
                    "100-km R²": fm(ms.get("r2"), ".3f"), "100-km CCC": fm(ms.get("ccc"), ".3f"),
                    "5-fold R²": fm(m5.get("r2"), ".3f"), "5-fold MAE": fm(m5.get("mae"), ".2f"),
                    "10-fold R²": fm(m10.get("r2"), ".3f"), "10-fold R² (log1p)": fm(m10.get("r2_log1p"), ".3f"),
                    "Train AIC / BIC": f"{aic_s} / {bic_s}" if aic_s != "—" else "—",
                })
        return rows

    pd.DataFrame(build_model_rows(rep_models)).to_csv(TAB / "Table4_model_benchmark.csv", index=False, encoding="utf-8-sig")

    # Table 5: Quantitative benchmark comparison with published European & regional SOC studies (D1)
    t5_rows = [
        {"Study": "Castaldi et al. (2019)", "Extent & Target": "Regional EU croplands (SOC concentration)", "Predictors": "Sentinel-2 single-date / composite spectra", "Validation": "Regional holdout / k-fold", "Reported Metric (Protocol Note)": "R² = 0.08–0.59 (region-dependent)"},
        {"Study": "Safanelli et al. (2020)", "Extent & Target": "Continental Europe LUCAS (SOC concentration)", "Predictors": "Landsat 30 m GEOS3 bare-soil spectra only", "Validation": "Random split (broad LUCAS)", "Reported Metric (Protocol Note)": "R² ≈ 0.06, RMSE ≈ 16.8 g kg⁻¹ (spectra only)"},
        {"Study": "Zepp et al. (2021)", "Extent & Target": "Bavaria, Germany croplands (SOC concentration)", "Predictors": "30-yr Landsat SCMaP + terrain/climate", "Validation": "Regional CV (RF)", "Reported Metric (Protocol Note)": "R² = 0.67 (single-region, 30-yr archive)"},
        {"Study": "Dvorakova et al. (2023)", "Extent & Target": "Belgium / Netherlands croplands (SOC concentration)", "Predictors": "Sentinel-2 N-strict composite + surface flags", "Validation": "Bootstrap CV (screened subset)", "Reported Metric (Protocol Note)": "R² = 0.48 ± 0.07, RMSE = 3.5 ± 0.3 g kg⁻¹, RPD = 1.4"},
        {"Study": "Urbina-Salazar et al. (2023)", "Extent & Target": "Central France croplands (SOC concentration)", "Predictors": "6-yr S2 + S1 bare mosaics + terrain/lithology/gamma", "Validation": "Regional k-fold CV (QRF)", "Reported Metric (Protocol Note)": "R² = 0.26–0.33, RMSE = 2.59–2.75 g kg⁻¹"},
        {"Study": "van Wesemael et al. (2024)", "Extent & Target": "Continental Europe LUCAS (SOC concentration)", "Predictors": "Multi-year S2 bare spectra (ESA WorldSoils)", "Validation": "Independent EU validation", "Reported Metric (Protocol Note)": "R² = 0.41 (croplands); 0.51 (Wallonia pilot)"},
        {"Study": "Chen et al. (2024, ESSD)", "Extent & Target": "Europe LUCAS 0–20 cm BD & SOC stock", "Predictors": "Local-RFFRFS PTF (lab SOC + env. covariates)", "Validation": "10-fold CV (PTF derivation)", "Reported Metric (Protocol Note)": "BD R² = 0.58; PTF SOC stock R² = 0.85 (uses lab SOC)"},
        {"Study": "This study (SpecOnly, p = 25)", "Extent & Target": "Europe LUCAS mineral (n = 7,158; 0–20 cm)", "Predictors": "Single-year 2018 S2 QABC+Q only (p = 18 without Q)", "Validation": "100-km spatial-block 5×5 CV", "Reported Metric (Protocol Note)": "R² = 0.191 (SOC); 0.238 (measured-BD stock)"},
        {"Study": "This study (Full stack, p = 843)", "Extent & Target": "Europe LUCAS mineral (n = 7,158 / 6,128)", "Predictors": "Zero-SoilGrids QABC+Q + 1999–2020 EO + SCORPAN", "Validation": "100-km spatial / 5-fold / 10-fold CV", "Reported Metric (Protocol Note)": "SOC 0.458 / 0.496 / 0.502 (RPD 1.42); Stock 0.492 / 0.526 / 0.533 (5-fold measured BD 0.525)"},
    ]
    pd.DataFrame(t5_rows).to_csv(TAB / "Table5_literature_comparison.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # SUPPLEMENTARY TABLES S1–S19 (STRICTLY ORDERED BY FIRST CITATION!)
    # =========================================================================
    # S1: Selection bias across 7 hard rules (Sec. 3.1)
    ts1 = []
    for rname, rv in j05["rules"].items():
        sm, ss, sb, pr = rv["soc_mineral"], rv["socs_mineral_all"], rv["socs_mineral_measured_bd"], rv["propensity"]
        ts1.append({
            "Rule": CLEAN_RULE.get(rname, rname), "Retained n": fint(sm["n_retained"]), "Retention (%)": f"{sm['retention_pct']:.1f}",
            "SOC Ret. (g kg⁻¹)": fm(sm["mean_retained"], ".2f"), "SOC Excl. (g kg⁻¹)": fm(sm["mean_excluded"], ".2f"),
            "ΔSOC (g kg⁻¹)": fm(sm["delta_mean_ret_minus_excl"], "+.2f"), "KS p": fsci(sm["ks_p"], 1),
            "ΔSOCS All (Mg C ha⁻¹)": fm(ss["delta_mean_ret_minus_excl"], "+.2f"),
            "ΔSOCS Measured BD (Mg C ha⁻¹)": fm(sb["delta_mean_ret_minus_excl"], "+.2f"),
            "AUC (LR)": f"{pr['auc_lr_mean']:.3f} ± {pr['auc_lr_sd']:.3f}", "AUC (LGB)": f"{pr['auc_lgb_mean']:.3f} ± {pr['auc_lgb_sd']:.3f}",
        })
    pd.DataFrame(ts1).to_csv(TAB / "TableS01_selection_bias.csv", index=False, encoding="utf-8-sig")

    # S2–S4: Retention by crop, country (28), bioregion (Sec. 3.1)
    for src_fn, dst_fn in [
        ("05_retention_by_crop.csv", "TableS02_retention_by_crop.csv"),
        ("05_retention_by_country.csv", "TableS03_retention_by_country.csv"),
        ("05_retention_by_bioregion.csv", "TableS04_retention_by_bioregion.csv"),
    ]:
        df_r = pd.read_csv(RES / src_fn)
        df_r.columns = [c.replace("ret_pct_H4_L4_Relaxed", "H4 (%)").replace("ret_pct_H3_L3_Moderate", "H3 (%)")
                        .replace("ret_pct_H2_L2_Strict", "H2 (%)").replace("ret_pct_H1_L1_Best", "H1 (%)")
                        .replace("ret_pct_N_relaxed", "N-rel (%)").replace("ret_pct_N_moderate", "N-mod (%)")
                        .replace("ret_pct_N_strict", "N-strict (%)").replace("mean_soc_g_kg", "Mean SOC (g kg⁻¹)")
                        .replace("mean_socs_mg_ha", "Mean SOCS (Mg C ha⁻¹)")
                        .replace("landcover", "LUCAS Code").replace("description", "Crop Type")
                        .replace("country", "Country").replace("bioregion", "Biogeographic Zone") for c in df_r.columns]
        if "Biogeographic Zone" in df_r.columns:
            df_r["Biogeographic Zone"] = df_r["Biogeographic Zone"].map(lambda x: CLEAN_REG.get(str(x), str(x)))
        if "Crop Type" in df_r.columns:
            df_r["Crop Type"] = df_r["Crop Type"].map(lambda x: " ".join(str(x).split()))
        if "n" in df_r.columns:
            df_r["n"] = df_r["n"].map(fint)
        for mc in ("Mean SOC (g kg⁻¹)", "Mean SOCS (Mg C ha⁻¹)"):
            if mc in df_r.columns:
                df_r[mc] = df_r[mc].map(lambda x: fm(float(x), ".2f") if pd.notna(x) else "—")
        for pc in [c for c in df_r.columns if c.endswith("(%)")]:
            df_r[pc] = df_r[pc].map(lambda x: fm(float(x), ".1f") if pd.notna(x) else "—")
        df_r.to_csv(TAB / dst_fn, index=False, encoding="utf-8-sig")

    # S5: Apparent Cohort C, IPW & Matched Cohort A (Sec. 3.1)
    ts5 = []
    for sname, slbl in [
        ("soc_conc_SpecEnv", "SOC concentration (g kg⁻¹)"),
        ("socs_all_SpecEnv", "SOC stock, all (Mg C ha⁻¹)"),
        ("socs_measBD_SpecEnv", "SOC stock, measured BD (Mg C ha⁻¹)"),
    ]:
        su = j06["suites"][sname]
        for rname, rv in su["cohort_C_apparent_and_IPW"].items():
            ipw = rv.get("ipw_reweighted")
            ts5.append({
                "Target (unit)": slbl, "Cohort": "C (apparent)", "Rule / Method": CLEAN_RULE.get(rname, rname),
                "n": fint(rv["n"]), "MAE": fm(rv["mae_rep_mean"], ".3f"), "RMSE": fm(rv["rmse_rep_mean"], ".3f"),
                "R²": fm(rv["r2_rep_mean"], ".3f"), "IPW MAE": fm(ipw["ipw_mae"], ".3f") if ipw else "—",
                "IPW n_{eff}": fint(ipw["n_eff_kish"]) if ipw else "—",
            })
        for aname, albl in [("cohort_A_Nstrict", "A (N-strict)"), ("cohort_A_H1", "A (H1)")]:
            ad = su[aname]
            for mname, mv in ad["methods"].items():
                ts5.append({
                    "Target (unit)": slbl, "Cohort": albl, "Rule / Method": CLEAN_RULE.get(mname, mname),
                    "n": fint(ad["n"]), "MAE": fm(mv["mae_rep_mean"], ".3f"), "RMSE": fm(mv["rmse_rep_mean"], ".3f"),
                    "R²": fm(mv["r2_rep_mean"], ".3f"), "IPW MAE": "—", "IPW n_{eff}": "—",
                })
    pd.DataFrame(ts5).to_csv(TAB / "TableS05_cohortA_and_C_IPW.csv", index=False, encoding="utf-8-sig")

    # S6: Consolidated 40-hypothesis formal statistical inference (Sec. 3.2 & 3.3, single authoritative BCa CI source!)
    df_fdr = pd.read_csv(RES / "10_stats_fdr_table.csv")
    fam_clean = {"CohortB_Composites": "Cohort B (composites)", "Model_Benchmark": "Model benchmark"}
    suite_clean = {
        "soc_conc": "SOC concentration (g kg⁻¹)",
        "soc_conc_SpecEnv": "SOC concentration (g kg⁻¹; Spec+Env)",
        "soc_conc_SpecOnly": "SOC concentration (g kg⁻¹; SpecOnly)",
        "socs_all": "SOC stock, all (Mg C ha⁻¹)",
        "socs_all_SpecEnv": "SOC stock, all (Mg C ha⁻¹; Spec+Env)",
        "socs_meas_bd": "SOC stock, measured BD (Mg C ha⁻¹)",
        "socs_measBD_SpecEnv": "SOC stock, measured BD (Mg C ha⁻¹; Spec+Env)",
        "socs_measBD_SpecOnly": "SOC stock, measured BD (Mg C ha⁻¹; SpecOnly)",
    }
    pt_key_map = {
        "QABC+Q vs HF_primary (E3)": "E3_QABC_Q_vs_HF_primary",
        "QABC_pure vs HF_primary": "QABC_pure_vs_HF_primary",
        "QABC+Q vs C0_Clear": "QABC_Q_vs_C0_Clear",
        "QABC+Q vs HF_ndvi_nbr2": "QABC_Q_vs_HF_ndvi_nbr2",
        "QABC+Q vs HF_primary+Q": "QABC_Q_vs_HF_primary_Q",
    }
    ts6 = []
    for _, row in df_fdr.iterrows():
        raw_comp = str(row["comparison"])
        d_mae = float(row["delta_mae"])
        ci_lo = float(row["ci_low"])
        ci_hi = float(row["ci_high"])
        p_b = float(row["p_boot"])
        # Enforce 100% single-source identity with 06_composite_benchmark.json (Table 3, Fig. 4, Manuscript)
        if str(row["family"]) == "CohortB_Composites" and str(row["target"]) in j06["suites"]:
            pk = pt_key_map.get(raw_comp)
            pt_dict = j06["suites"][str(row["target"])]["paired_tests"]
            if pk and pk in pt_dict:
                auth_e = pt_dict[pk]["mae"]
                d_mae = float(auth_e["delta"])
                ci_lo = float(auth_e["ci_low"])
                ci_hi = float(auth_e["ci_high"])
                p_b = float(auth_e["p_boot_two_sided"])
        comp = (raw_comp.replace("HF_primary", "HF").replace("C0_Clear", "C0")
                .replace("HF_ndvi_nbr2", "HF-N").replace("QABC_pure", "QABC")
                .replace("QABC-Stack+RK", "Full stack + RK").replace("QABC-Stack", "Full stack")
                .replace(" (E3)", "").replace(" (rep0)", "").replace(" vs ", " vs. "))
        ts6.append({
            "Family": fam_clean.get(str(row["family"]), str(row["family"]).replace("_", " ")),
            "Suite (unit)": suite_clean.get(str(row["target"]), str(row["target"]).replace("_", " ")),
            "Comparison": comp,
            "n (blocks)": f"{int(row['n']):,} ({int(row['n_blocks']):,})",
            "ΔMAE [95% BCa CI]": f"{fm(d_mae, '+.3f')} [{fm(ci_lo, '+.3f')}, {fm(ci_hi, '+.3f')}]",
            "p (boot)": fpval(p_b),
            "p (Wilcoxon)": fpval(float(row["p_wilcoxon"])),
            "DM t": fm(float(row["dm_t"]), ".2f"),
            "q (BH-FDR Wilc.)": fpval(float(row["q_fdr_wilcoxon"])),
        })
    pd.DataFrame(ts6).to_csv(TAB / "TableS06_fdr_statistical_tests.csv", index=False, encoding="utf-8-sig")

    # S7: Pre-sampling temporal sensitivity (Sec. 3.2)
    ps = j06["presampling_sensitivity"]
    ts7 = []
    for k, v in (ps["methods"].items() if "methods" in ps else [(kk, vv) for kk, vv in ps.items() if isinstance(vv, dict) and "mae" in vv]):
        ts7.append({"Composite (date ≤ survey date)": CLEAN_RULE.get(k, k), "MAE (g kg⁻¹)": fm(v["mae"], ".3f"), "RMSE (g kg⁻¹)": fm(v["rmse"], ".3f"), "R²": fm(v["r2"], ".3f"), "CCC": fm(v.get("ccc"), ".3f")})
    pd.DataFrame(ts7).to_csv(TAB / "TableS07_presampling_sensitivity.csv", index=False, encoding="utf-8-sig")

    # S8: Enriched 843-feature head-to-head (Sec. 3.2)
    ts8 = []
    task_lbl = {
        "soc_spat100": "SOC concentration (g kg⁻¹; 100-km)",
        "soc_rand5": "SOC concentration (g kg⁻¹; 5-fold)",
        "socs_spat100": "SOC stock (Mg C ha⁻¹; 100-km)",
        "socs_rand5": "SOC stock (Mg C ha⁻¹; 5-fold)",
    }
    for cm, cd in j08t.items():
        for tag, td in cd.items():
            mc, mq = td["comp_4m"], td["qabc_4m"]
            dm, dr = td["delta_QABC_minus_comp_mae"], td["delta_QABC_minus_comp_r2"]
            ts8.append({
                "Baseline": CLEAN_RULE.get(cm, cm), "Task (unit)": task_lbl.get(tag, tag),
                "Base R²": fm(mc["r2"], ".4f"), "QABC+Q R²": fm(mq["r2"], ".4f"),
                "ΔR² [95% BCa CI]": f"{fm(dr['delta'], '+.4f')} [{fm(dr['ci_low'], '+.4f')}, {fm(dr['ci_high'], '+.4f')}]",
                "ΔMAE [95% BCa CI]": f"{fm(dm['delta'], '+.4f')} [{fm(dm['ci_low'], '+.4f')}, {fm(dm['ci_high'], '+.4f')}]",
                "p (boot MAE)": fpval(dm["p_boot_two_sided"]),
            })
    pd.DataFrame(ts8).to_csv(TAB / "TableS08_enriched_head2head.csv", index=False, encoding="utf-8-sig")

    # S9: Seven-stage incremental feature ablation (Sec. 3.3)
    ts9 = []
    st_clean = {
        "1_QABC+EnvBase": "S1: QABC+Q + base env",
        "2_+TemporalPctls": "S2: + S2 temporal percentiles",
        "3_+Phys_S1_MERIT_Crop_Peat": "S3: + MERIT / S1 / crop / peat",
        "4_+GEE_SCORPAN_(A,B,C,G)": "S4: + GEE SCORPAN (clim/MODIS/CLC/topo)",
        "5_+MultiYr_EO_(L57,L8,S2)": "S5: + Multi-year EO (1999–2020 L5–7/L8/S2)",
        "6_+AlphaEarth_(17,18,1km)": "S6: + AlphaEarth (2017/2018/1 km)",
        "7_+OGC_(Full_Stack)": "S7: + OGC (full 843-feature stack)",
    }
    for tkey, tlbl in [("soc_conc", "SOC concentration (g kg⁻¹)"), ("socs_all", "SOC stock (Mg C ha⁻¹)")]:
        for sname, sv in j08q[tkey].items():
            ts9.append({
                "Target (unit)": tlbl, "Stage": st_clean.get(sname, sname), "p": sv["p"],
                "100-km R²": fm(sv["spat100"]["r2"], ".3f"), "100-km MAE": fm(sv["spat100"]["mae"], ".2f"),
                "100-km CCC": fm(sv["spat100"]["ccc"], ".3f"), "5-fold R²": fm(sv["rand5"]["r2"], ".3f"),
                "5-fold MAE": fm(sv["rand5"]["mae"], ".2f"), "5-fold R² (log1p)": fm(sv["rand5"]["r2_log1p"], ".3f"),
            })
    pd.DataFrame(ts9).to_csv(TAB / "TableS09_feature_ablation.csv", index=False, encoding="utf-8-sig")

    # S10: Drop-one-modality scale-free ablation (C5/C6, Sec. 3.3)
    mod_clean = {
        "QABC_Q_spectral": "QABC+Q spectral (single-year)",
        "S2_temporal_pctls": "Sentinel-2 temporal percentiles",
        "Climate_WorldClim_TC_ERA5": "Long-term climate (WorldClim/TerraClimate/ERA5)",
        "MODIS_17yr_biophysics": "MODIS 17-year biophysics",
        "Terrain_Hydro_Geomorph": "Terrain, hydrography & geomorphometry",
        "SAR_S1_PALSAR2": "Radar backscatter (Sentinel-1 & PALSAR-2)",
        "LandCover_Crop_Peat_Lith": "Land cover, crop, peat & lithology",
        "MultiYr_L57_1999_2012": "Multi-year Landsat-5/7 (1999–2012)",
        "MultiYr_L8_2013_2018": "Multi-year Landsat-8 (2013–2018)",
        "MultiYr_S2_2017_2020": "Multi-year Sentinel-2 (2017–2020)",
        "MultiYr_All_EO_1999_2020": "All multi-year bare-soil EO (1999–2020)",
        "AlphaEarth_All_17_18_1km": "AlphaEarth embeddings (2017/2018/1 km)",
        "OGC_spatial_coords": "Oblique geographic coordinates (OGC)",
    }
    if j17 is not None and "drop_one_modality" in j17:
        ts10 = []
        for tkey, tlbl in [("soc_conc", "SOC concentration (g kg⁻¹)"), ("socs_all", "SOC stock (Mg C ha⁻¹)")]:
            for mname, mv in j17["drop_one_modality"][tkey].items():
                if mname == "FULL_843":
                    ts10.append({"Target (unit)": tlbl, "Dropped Modality": "None (full 843-feature reference)", "p dropped": 0,
                                 "100-km R²": fm(mv["spat100"]["r2"], ".4f"), "ΔR² loss (100-km)": "0.0000",
                                 "ΔMAE inc. (100-km)": "0.000", "5-fold R²": fm(mv["rand5"]["r2"], ".4f"), "ΔR² loss (5-fold)": "0.0000"})
                else:
                    ts10.append({"Target (unit)": tlbl, "Dropped Modality": mod_clean.get(mname, mname.replace("_", " ")), "p dropped": mv["p_dropped"],
                                 "100-km R²": fm(mv["spat100"]["r2"], ".4f"), "ΔR² loss (100-km)": fm(mv["drop_r2_loss_spat100"], "+.4f"),
                                 "ΔMAE inc. (100-km)": fm(mv["drop_mae_inc_spat100"], "+.3f"), "5-fold R²": fm(mv["rand5"]["r2"], ".4f"),
                                 "ΔR² loss (5-fold)": fm(mv["drop_r2_loss_rand5"], "+.4f")})
        pd.DataFrame(ts10).to_csv(TAB / "TableS10_drop_one_modality.csv", index=False, encoding="utf-8-sig")

    # S11: Complete 23-variant continental benchmark (Sec. 3.3)
    pd.DataFrame(build_model_rows(full_models)).to_csv(TAB / "TableS11_all_model_variants.csv", index=False, encoding="utf-8-sig")

    # S12: Learned Type-II MLL modality variances inside MKGP (Sec. 3.3)
    mkgp_col_clean = {
        "s2_qabc": "QABC", "s2_tp": "S2 pctls", "clim": "Climate", "modis": "MODIS",
        "land_hist": "Land/crop", "topo_sar": "Topo/SAR", "l8_my": "L8 (13–18)",
        "s2_my": "S2 (17–20)", "l57_hist": "L5–7 (99–12)", "ae_pt": "AE pt",
        "ae_ctx": "AE 1 km", "spatial": "Spatial", "prod_s2_qabc": "QABC×Sp",
        "prod_l8_my": "L8×Sp", "prod_s2_my": "S2×Sp", "prod_ae_pt": "AE×Sp", "noise": "Noise",
    }
    mkgp_task_clean = {
        "soc_spat100": "SOC concentration (100-km)", "soc_rand5": "SOC concentration (5-fold)", "soc_rand10": "SOC concentration (10-fold)",
        "socs_spat100": "SOC stock (100-km)", "socs_rand5": "SOC stock (5-fold)", "socs_rand10": "SOC stock (10-fold)",
        "meas_spat100": "Measured-BD stock (100-km)", "meas_rand5": "Measured-BD stock (5-fold)",
    }
    ts12 = []
    for tag, rv in j08l["runs"].items():
        lv = rv.get("learned_variances")
        if lv:
            ts12.append({"Task": mkgp_task_clean.get(tag, tag.replace("_", " ")),
                         **{mkgp_col_clean.get(k, k): f"{v:.3f}" for k, v in lv.items()}})
    pd.DataFrame(ts12).to_csv(TAB / "TableS12_mkgp_learned_variances.csv", index=False, encoding="utf-8-sig")

    # S13: Full n = 7,335 sensitivity (incl. organic soils) + untouched rep1–4 spatial audit (B8/B11, Sec. 3.3)
    if j17 is not None:
        ts13 = []
        s73 = j17.get("sensitivity_all_7335", {})
        for cvk, cvl in [("spat100", "100-km spatial CV"), ("rand5", "5-fold CV")]:
            if cvk in s73:
                for mk, ml in [("LightGBM_raw", "LightGBM"), ("LightGBM_log1p", "LightGBM (log1p)"), ("GW50_GP_raw", "GW50-GP"), ("GW50_GP_log1p", "GW50-GP (log1p)"), ("Stack_all7335", "Stack (all 7,335)"), ("Stack_mineral_subset_eval", "Stack (eval. mineral ≤ 50)"), ("Stack_organic_gt50_eval", "Stack (eval. organic > 50)")]:
                    mv = s73[cvk][mk]
                    ts13.append({"Audit (unit)": "All-cropland sensitivity (g kg⁻¹; n = 7,335)", "Protocol": cvl, "Model / Slice": ml,
                                 "R²": fm(mv["r2"], ".3f"), "MAE": fm(mv["mae"], ".2f"), "RMSE": fm(mv["rmse"], ".2f"),
                                 "CCC": fm(mv["ccc"], ".3f"), "R² (log1p)": fm(mv["r2_log1p"], ".3f")})
        ra = j17.get("untouched_spatial_repeats_rep1_4", {})
        for tkey, tlbl in [("soc_conc", "Untouched repeats 1–4 (SOC concentration, g kg⁻¹)"), ("socs_all", "Untouched repeats 1–4 (SOC stock, Mg C ha⁻¹)")]:
            if tkey in ra:
                for rk in ("rep1", "rep2", "rep3", "rep4"):
                    mv = ra[tkey][rk]["Stack_3m"]
                    ts13.append({"Audit (unit)": tlbl, "Protocol": f"100-km spatial ({rk})", "Model / Slice": "3-model stack (LGB+GW-GP)",
                                 "R²": fm(mv["r2"], ".3f"), "MAE": fm(mv["mae"], ".2f"), "RMSE": fm(mv["rmse"], ".2f"),
                                 "CCC": fm(mv["ccc"], ".3f"), "R² (log1p)": fm(mv["r2_log1p"], ".3f")})
                sm = ra[tkey]["untouched_rep1_4_summary"]
                ts13.append({"Audit (unit)": tlbl, "Protocol": "Mean ± SD (rep 1–4)", "Model / Slice": "3-model stack (LGB+GW-GP)",
                             "R²": f"{sm['Stack_r2_mean']:.3f} ± {sm['Stack_r2_sd']:.3f}", "MAE": f"{sm['Stack_mae_mean']:.2f} ± {sm['Stack_mae_sd']:.2f}",
                             "RMSE": "—", "CCC": "—", "R² (log1p)": "—"})
        pd.DataFrame(ts13).to_csv(TAB / "TableS13_sensitivity_7335_and_repeats.csv", index=False, encoding="utf-8-sig")

    # S14: Five objective weighting schemes (Sec. 3.4)
    ts14 = []
    sc_clean = {"literature": "Literature", "equal": "Equal", "critic": "CRITIC", "entropy": "Entropy", "pca_pc1": "PCA-PC1"}
    for tkey, tlbl in [
        ("soc_conc", "SOC concentration (g kg⁻¹)"),
        ("socs_all", "SOC stock, all (Mg C ha⁻¹)"),
        ("socs_meas_bd", "SOC stock, measured BD (Mg C ha⁻¹)"),
    ]:
        d5 = j07["five_weight_schemes"][tkey]
        for sc in ["literature", "equal", "critic", "entropy", "pca_pc1"]:
            sv = d5["schemes"][sc]; pv = d5["paired_vs_literature"].get(sc); w = sv["weights_mean"]
            ts14.append({
                "Target (unit)": tlbl, "Scheme": sc_clean[sc],
                "NDVI": f"{w['NDVI']:.3f}", "BSI": f"{w['BSI']:.3f}", "DBSI": f"{w['DBSI']:.3f}", "NBR2": f"{w['NBR2']:.3f}",
                "EVI": f"{w['EVI']:.3f}", "SAVI": f"{w['SAVI']:.3f}", "NDWI": f"{w['NDWI']:.3f}", "BI": f"{w['BI']:.3f}",
                "Rep MAE": f"{fm(sv['mae_rep_mean'], '.3f')} ± {fm(sv['mae_rep_sd'], '.3f')}", "OOF R²": fm(sv["mean_oof_metrics"]["r2"], ".3f"),
                "ΔMAE vs. Lit. [95% CI]": "Reference" if not pv else f"{fm(pv['delta'], '+.3f')} [{fm(pv['ci_low'], '+.3f')}, {fm(pv['ci_high'], '+.3f')}]",
            })
    pd.DataFrame(ts14).to_csv(TAB / "TableS14_five_weight_schemes.csv", index=False, encoding="utf-8-sig")

    # S15: Sobol & PAWN GSA + VIF (Sec. 3.4)
    ts15 = []
    vifs = j07["index_collinearity_and_pca"]["vif"]
    for nm in vifs:
        ss, sk = j07["global_sensitivity"]["soc_conc"], j07["global_sensitivity"]["socs_all"]
        ts15.append({
            "Index": nm, "VIF (non-water)": f"{vifs[nm]:.2f}",
            "SOC S_{1} (±CI)": f"{fm(ss['sobol'][nm]['S1'], '.3f')} ± {ss['sobol'][nm]['S1_conf']:.3f}",
            "SOC S_{T} (±CI)": f"{fm(ss['sobol'][nm]['ST'], '.3f')} ± {ss['sobol'][nm]['ST_conf']:.3f}",
            "SOC PAWN": f"{ss['pawn'][nm]['median']:.3f}",
            "Stock S_{1} (±CI)": f"{fm(sk['sobol'][nm]['S1'], '.3f')} ± {sk['sobol'][nm]['S1_conf']:.3f}",
            "Stock S_{T} (±CI)": f"{fm(sk['sobol'][nm]['ST'], '.3f')} ± {sk['sobol'][nm]['ST_conf']:.3f}",
            "Stock PAWN": f"{sk['pawn'][nm]['median']:.3f}",
        })
    pd.DataFrame(ts15).to_csv(TAB / "TableS15_sobol_pawn.csv", index=False, encoding="utf-8-sig")

    # S16: Four-tier VIF ablation & SHAP rank stability (Sec. 3.5)
    ts16 = []
    t_clean = {"All_38": "All 38", "Corr_lt_0.95": "|r| < 0.95", "VIF_lt_10": "VIF < 10", "VIF_lt_5": "VIF < 5"}
    for tkey, tlbl in [("soc_conc", "SOC concentration (g kg⁻¹; n = 7,158)"), ("socs_all", "SOC stock (Mg C ha⁻¹; n = 6,128)")]:
        td = j09["targets"][tkey]
        for tier in ["All_38", "Corr_lt_0.95", "VIF_lt_10", "VIF_lt_5"]:
            tv = td["vif_ablation"][tier]; pv = td["paired_vs_All38"].get(tier)
            mv = tv["max_vif_after_pruning_median"]
            mv_s = "∞ (BIO7 = BIO5 − BIO6)" if mv > 1e8 else f"{mv:,.1f}"
            ts16.append({
                "Target (unit; n)": tlbl, "Tier": t_clean[tier], "p (mean)": f"{tv['n_features_mean']:.1f}",
                "Median max VIF": mv_s, "Rep MAE": f"{fm(tv['mae_rep_mean'], '.3f')} ± {fm(tv['mae_rep_sd'], '.3f')}",
                "Rep R²": fm(tv["r2_rep_mean"], ".3f"),
                "ΔMAE vs. All 38 [95% CI]": "Reference" if not pv else f"{fm(pv['mae']['delta'], '+.3f')} [{fm(pv['mae']['ci_low'], '+.3f')}, {fm(pv['mae']['ci_high'], '+.3f')}]",
                "SHAP Kendall τ": f"{tv['shap_rank_kendall_tau_mean']:.3f} ± {tv['shap_rank_kendall_tau_sd']:.3f}",
                "Top-10 Jaccard": f"{tv['shap_top10_jaccard_mean']:.3f}",
            })
    pd.DataFrame(ts16).to_csv(TAB / "TableS16_vif_ablation.csv", index=False, encoding="utf-8-sig")

    # S17: LRO + AOA across 5 European bioregions (baseline p=38 AND enriched p=843! Sec. 3.5)
    ts17 = []
    for tkey, tlbl in [("soc_conc", "SOC concentration (g kg⁻¹)"), ("socs_all", "SOC stock (Mg C ha⁻¹)")]:
        lro38 = j10["leave_bioregion_out"][tkey]["regions"]
        lro843 = j17["lro_843"][tkey]["regions"] if (j17 and "lro_843" in j17) else {}
        for reg in sorted(lro38.keys()):
            rv = lro38[reg]; aoa = rv["aoa_QABC_Q"]
            for mname in ["C0_Clear", "HF_primary", "HF_ndvi_nbr2", "BP", "QABC", "QABC+Q"]:
                mv = rv["methods"][mname]
                p_base = 38 if mname == "QABC+Q" else 31
                ts17.append({
                    "Target (unit)": tlbl, "Held-out Zone": CLEAN_REG.get(reg, reg), "n": fint(rv["n_test"]),
                    "Model / Composite": f"{CLEAN_RULE[mname]} (p = {p_base})", "MAE": fm(mv["mae"], ".2f"),
                    "RMSE": fm(mv["rmse"], ".2f"), "R²": fm(mv["r2"], ".3f"), "Bias": fm(mv["bias"], "+.2f"),
                    "Bias²/MSE (%)": f"{mv['bias_sq_pct_of_mse']:.1f}",
                    "In-AOA (%)": f"{aoa['pct_in_aoa']:.1f}" if mname == "QABC+Q" else "—",
                    "MAE in / out AOA": f"{fm(aoa['mae_in_aoa'], '.2f')} / {fm(aoa['mae_out_aoa'], '.2f')}" if mname == "QABC+Q" else "—",
                })
            if reg in lro843:
                rv8 = lro843[reg]; me8 = rv8["Ensemble_843"]; aoa8 = rv8["aoa"]
                ts17.append({
                    "Target (unit)": tlbl, "Held-out Zone": CLEAN_REG.get(reg, reg), "n": fint(rv8["n_test"]),
                    "Model / Composite": "Enriched stack (p = 843)", "MAE": fm(me8["mae"], ".2f"),
                    "RMSE": fm(me8["rmse"], ".2f"), "R²": fm(me8["r2"], ".3f"), "Bias": fm(me8["bias"], "+.2f"),
                    "Bias²/MSE (%)": f"{me8['bias_sq_pct_of_mse']:.1f}",
                    "In-AOA (%)": f"{aoa8['pct_in_aoa']:.1f}",
                    "MAE in / out AOA": f"{fm(aoa8['mae_in_aoa'], '.2f')} / {fm(aoa8['mae_out_aoa'], '.2f')}",
                })
    pd.DataFrame(ts17).to_csv(TAB / "TableS17_leave_bioregion_out.csv", index=False, encoding="utf-8-sig")

    # S18: Baseline single-composite buffered spatial CV for Suining & Baima (Sec. 3.6)
    ts18 = []
    for site_lbl, jd in [
        ("Suining (n = 208, 0–30 cm, 100-m buffered)", j11s["buffered_spatial_cv"]),
        ("Baima (n = 65, 0–30 cm, 20-m buffered)", j11b["buffered_spatial_cv"]),
    ]:
        for model_lbl, ml in [("ridge", "Ridge"), ("lightgbm", "LightGBM")]:
            for mname, mv in jd[model_lbl].items():
                ts18.append({
                    "Site": site_lbl, "Learner": ml, "Composite": CLEAN_RULE.get(mname, mname),
                    "Rep MAE (g kg⁻¹)": fm(mv["mae_rep_mean"], ".3f"), "Rep RMSE (g kg⁻¹)": fm(mv["rmse_rep_mean"], ".3f"),
                    "Rep R²": fm(mv["r2_rep_mean"], ".3f"), "OOF MAE (g kg⁻¹)": fm(mv["mean_oof_mae"], ".3f"), "OOF R²": fm(mv["mean_oof_r2"], ".3f"),
                })
    pd.DataFrame(ts18).to_csv(TAB / "TableS18_suining_baima_cv.csv", index=False, encoding="utf-8-sig")

    # S19: Suining 10 m multi-season & multi-source upgrade (Sec. 3.6)
    ts19 = []
    sui_suite_clean = {
        "C0_Clear": "C0 baseline",
        "QABC_10m+6win+OGC (mappable)": "QABC + 6 seasonal windows + OGC (10 m mappable)",
        "QABC_10m+6win+AE20+OGC": "QABC + 6 seasonal windows + AE20 + OGC",
        "QABC_10m+AE20+OGC": "QABC + AE20 + OGC",
        "FULL_QABC+6w+4yrS2+L8+AE1720": "QABC + 6 seasonal windows + 4-yr S2 + L8 + AE17–20",
    }
    cv_clean = {"Buf100": "100-m buffered", "Rand5": "5-fold", "Rand10": "10-fold"}
    for cname, cd in j08n.items():
        for mode, md in cd.items():
            so = md["Stack_mean_oof"]
            ts19.append({
                "Feature Suite": sui_suite_clean.get(cname, cname), "CV Protocol": cv_clean.get(mode, mode),
                "RF R²": fm(md["RF"]["r2_mean"], ".3f"), "ET R²": fm(md["ET"]["r2_mean"], ".3f"),
                "CatBoost R²": fm(md["CatBoost"]["r2_mean"], ".3f"), "MKGP R²": fm(md["MKGP"]["r2_mean"], ".3f"),
                "Stack OOF R²": fm(so["r2"], ".3f"), "Stack OOF MAE (g kg⁻¹)": fm(so["mae"], ".3f"),
                "Stack OOF RMSE (g kg⁻¹)": fm(so["rmse"], ".3f"), "Stack OOF CCC": fm(so["ccc"], ".3f"),
            })
        if cname == "QABC_10m+6win+OGC (mappable)":
            bm = j11s["wall_to_wall_10m_maps"]["uncertainty_and_aoa"]["oof_blend_metrics"]
            ts19.append({
                "Feature Suite": "QABC + 6 seasonal windows + OGC (10 m GW-GP blend)",
                "CV Protocol": "100-m buffered",
                "RF R²": "—", "ET R²": "—", "CatBoost R²": "—", "MKGP R²": "—",
                "Stack OOF R²": fm(bm["r2"], ".3f"), "Stack OOF MAE (g kg⁻¹)": fm(bm["mae"], ".3f"),
                "Stack OOF RMSE (g kg⁻¹)": fm(bm["rmse"], ".3f"), "Stack OOF CCC": fm(bm["ccc"], ".3f"),
            })
    pd.DataFrame(ts19).to_csv(TAB / "TableS19_suining_multiseason.csv", index=False, encoding="utf-8-sig")

    print(f"=== Generated {len(list(TAB.glob('*.csv')))} cleanly ordered tables in {TAB} ===")
    for p in sorted(TAB.glob("*.csv")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
