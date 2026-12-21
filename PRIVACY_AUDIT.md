# Public Release Privacy and Integrity Audit

- **Core modeling, GEE, table & packaging scripts (`code/*.py`)**: 35 Python files (100% `py_compile` verified)
- **Publication figure scripts (`code/12_figures/*.py`)**: 14 Python files (100% `py_compile` verified)
- **Aggregated validation tables (`results_aggregated/`)**: 24 non-identifying CSV files (Tables 1–5 & Tables S1–S19)
- **Spatial CV split file (`splits/lucas_spatial_splits.parquet`)**: Public European LUCAS 2018 IDs only (`n = 7,335`; zero coordinates, zero China field samples)
- **Restricted geospatial rasters/vectors (`.tif`, `.shp`, `.gpkg`, `.geojson`)**: **0** (excluded)
- **Model checkpoints / raw sample tables (`.pt`, `.npz`, `.pkl`)**: **0** (excluded)
- **Coordinate or sample-identifier columns across all CSVs**: **0**
- **Personal local paths, credentials, or GEE project IDs in code/text**: **0**

Status: **PASS — safe for public upload to GitHub (`https://github.com/javelchen/qabc-bare-soil-soc`) and Zenodo.**
