# QABC-DSM: Continuous Quality-Aware Sentinel-2 Bare-Soil Compositing & Cropland SOC Mapping

Official reproducible code repository (**https://github.com/javelchen/qabc-bare-soil-soc**) accompanying the manuscript:

> **Continuous quality-aware Sentinel-2 bare soil compositing improves spatial coverage and accuracy in cropland soil organic carbon mapping**
> Xionghai Chen, Fei Yuan, Yuri Konstantinovich Shashko, Igor Stepanovich Kruk, Yan Gao, Wei Li, Yue Li, Xiaojun Liu, Yongchao Tian, Yan Zhu, Weixing Cao, Qiang Cao*

## Repository Layout

```text
├── code/                  # 53 privacy-sanitized Python scripts (GEE, QABC+Q, GSA, 14-model stacking, figures, tables)
│   └── 12_figures/        # 15 publication-grade 600 DPI figure generation scripts
├── results_aggregated/    # 15 non-identifying aggregated CSV tables (Tables 1–5, single-frame Tables S1–S9 & full 41-crop archival table)
├── splits/                # Fixed 5-repeat 100-km spatial-block CV assignments for public LUCAS 2018 IDs (n = 7,335)
├── config.yaml            # Relative-path experimental configuration
├── environment.yml        # Conda/Python environment specification
├── run_manifest.json      # Path-stripped provenance manifest
├── CITATION.cff           # Machine-readable citation metadata
├── PRIVACY_AUDIT.md       # Automated privacy & zero-leakage verification report
└── LICENSE                # MIT License
```

## Configuration & Environment Variables

All scripts use relative defaults (`./data`, `./cache`) that can be overridden via environment variables:
- `QABC_DATA_DIR`: root folder for input datasets (default `./data`)
- `QABC_CACHE_DIR`: folder for cached parquet/intermediate artifacts (default `./cache`)
- `GEE_PROJECT`: your Google Earth Engine Cloud project ID (for `code/01*.py` GEE extraction scripts)

## Pipeline & Verified Script Map (`code/`)

1. **Environment & Data Preparation**
   - `00_env_check.py`: Verify Python/CUDA geospatial stack.
   - `01_build_daily.py`: Recompute 8 bare-soil indices, hard masks, and pre-sampling flags across 324,335 daily Sentinel-2 observations.
   - `01b_gee_enrich_scorpan.py`, `01d_gee_fast_interactive.py`, `01e_gee_extra_and_suining.py`, `01f_fix_e_chunk41.py`: Extract all 9 zero-SoilGrids Google Earth Engine covariate stacks (1999–2020).
   - `02_composites.py`, `03_targets.py`, `04_splits.py`: Build static composites, match Chen et al. (2024, *ESSD*) 0–20 cm SOC stocks (2,189 measured BD + 3,939 PTF BD), and freeze 5-repeat 100-km spatial-block CV splits (`SHA256: a166ef4a...`).
2. **Core QABC Engine, Bias Diagnostics & GSA**
   - `qabc_engine.py`, `metrics_lib.py`: Fold-safe 1%–99% normalizer, continuous softmax `QABC(τ)+Q` engine, Lin's CCC, and 2,000-resample spatial-block BCa bootstrap.
   - `05_selection_bias.py`: Hard-threshold retention, SOC/SOCS shifts, and propensity AUC diagnostics.
   - `06_composite_benchmark.py`, `06b_cohortC_cluster_bootstrap.py`: Matched Cohorts C, IPW, A, and B benchmarks (`Spec+Env`, `SpecOnly`, pre-sampling sensitivity) and joint 2,000-resample spatial-block cluster BCa CIs for unpaired Cohort C and IPW contrasts.
   - `07_weight_sensitivity.py`: Five objective weighting schemes, 250 simplex-normalized Latin-hypercube draws, Sobol (`N = 256`, 2,560 evals per target), and PAWN (1,000 evals per target).
3. **Zero-SoilGrids 843-Feature Continental Benchmark & Audits**
   - `08p_build_full_npz.py`: Assemble fold-safe 843-feature (`QABC+Q`) and 806-feature (`HF`, `C0`) stacks.
   - `08l_mkgp_v4_4090.py`: GPU exact gain-weighted (`GW-GP`) and 11-modality `MKGP` + `LightGBM` (`MSE`, `log1p`, `Huber`).
   - `08r_plr_mlp_fast_4090.py` (calling `08f_plr_mlp_and_gp_4090.py`): GPU PyTorch `PLR-ResNet-MLP`.
   - `08s_panel_and_flaml.py`: `Ridge`/`PLSR` (Gaussian AIC/BIC), `RF`/`ET`/`XGBoost`/`CatBoost`, nested `FLAML AutoML`, and cross-family stacking (`Full stack`).
   - `08q_ablation_progression.py`, `08t_enriched_head2head.py`: 7-stage incremental ablation and 843-feature `QABC+Q` vs. `HF`/`C0` head-to-head tests.
   - `17_revision_supplements.py`: Drop-one-modality ablation, 843-feature LRO+AOA, full `n = 7,335` sensitivity (incl. organic soils), held-out `rep1–rep4` spatial-block validation, and decile attenuation analysis.
4. **Interpretability, Regional Transfer & 10 m Operational Mapping**
   - `09_collinearity_shap.py`, `10_stats_and_regions.py`: 4-tier `VIF` ablation, `VIF < 5` `TreeSHAP`, LRO+AOA, and 40-hypothesis BH-FDR table.
   - `08i_suining_multiseason_060.py`, `08n_suining_mkgp_stack.py`, `08u_suining_gwgp_fast.py`, `11_suining_10m_and_baima_supp.py`, `11b_suining_10m_upgrade.py`: Suining 10 m wall-to-wall mapping, true out-of-fold cross-conformal 90% PI, AOA, and Baima (`n = 65`) supplementary validation.
   - `19_tau_ablation_and_pixel_cases.py`: Fixed-τ vs. fold-tuned adaptive-τ* ablation (`Table S3`) and contrasting real-pixel mechanism case study (`Fig. S6`).
5. **Tables, Figures & Packaging**
   - `12_figures/*.py`, `13_tables.py`, `14_build_manifest.py`, `15_verify_citations.py`, `16_build_submission_bundle.py`.

## Data Access

- **LUCAS 2018 Topsoil**: European Commission JRC ESDAC (https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data).
- **European 0–20 cm Bulk Density & SOC Stock**: Chen et al. (2024, *ESSD*, https://doi.org/10.5194/essd-16-2367-2024).
- **Multi-Source EO Stacks**: Public Google Earth Engine catalog (`COPERNICUS/S2_SR_HARMONIZED`, Landsat C2 L2, Sentinel-1, ALOS PALSAR-2, WorldClim 2, TerraClimate, ERA5-Land, MODIS, MERIT Hydro, Geomorpho90m, CORINE, EUCROPMAP, GLiM, AlphaEarth Foundations).
- **Suining & Baima Field Surveys**: Available from the corresponding author upon reasonable academic request.

## License

MIT License (see `LICENSE`).
