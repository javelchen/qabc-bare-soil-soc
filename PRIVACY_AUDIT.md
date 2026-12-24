# Public Release Privacy and Integrity Audit

- **Core modeling, GEE, table & packaging scripts (`code/*.py`)**: 38 Python files (100% `py_compile` verified)
- **Publication figure scripts (`code/12_figures/*.py`)**: 15 Python files (100% `py_compile` verified)
- **Aggregated validation tables (`results_aggregated/`)**: 15 non-identifying CSV files (Main Tables 1–5, 9 single-frame wide Supplementary Tables S1–S9, and the full 41-crop archival table `SuppData_LUCAS_all41_crops_retention.csv`)
- **Spatial CV split file (`splits/lucas_spatial_splits.parquet`)**: Public European LUCAS 2018 IDs only (`n = 7,335`; zero coordinates, zero China field samples)
- **Restricted geospatial rasters/vectors (`.tif`, `.shp`, `.gpkg`, `.geojson`)**: **0** (excluded)
- **Model checkpoints / raw sample tables (`.pt`, `.npz`, `.pkl`)**: **0** (excluded)
- **Coordinate or sample-identifier columns across all CSVs**: **0**
- **Personal local paths, credentials, or GEE project IDs in code/text**: **0**

Status: **PASS — safe for public upload to GitHub (`https://github.com/javelchen/qabc-bare-soil-soc`) and Zenodo.**
