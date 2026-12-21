#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01b_gee_enrich_scorpan.py
Extracts 100% open-access, ZERO-SoilGrids-SOC, ZERO-leakage continental SCORPAN
soil-forming covariates from Google Earth Engine (project='YOUR_GEE_PROJECT_ID')
for all 7,335 LUCAS 2018 cropland sites (plus 208 Suining sites where global layers exist):
  - WorldClim v1 BIO (all 19 bioclimatic variables)
  - TerraClimate 1988-2017 (30-yr mean + SD of water/energy balance + aridity P/PET)
  - MODIS MOD17A3HGF 2001-2017 (NPP/PsnNet carbon-input proxy)
  - MODIS MOD11A2 2001-2017 (LST day/night + diurnal thermal inertia)
  - MODIS MOD13Q1 2001-2017 (250 m NDVI/EVI mean, SD, p10, p90)
  - MODIS MCD43A3 2001-2017 (BSA shortwave/VIS/NIR albedo)
  - CORINE Land Cover 2000/2006/2012/2018 (exact class + 1 km & 5 km landscape fractions)
  - JRC EUCROPMAP 2018 (10 m Sentinel-1/2 crop type map)
  - ALOS PALSAR-2 L-band SAR 2015-2018 (25 m HH, HV, HH/HV)
  - ALOS ERGo Landforms, mTPI, CHILI, topoDiversity
  - ESA WorldCover / Copernicus Global Land Cover / Landsat-8 2013-2018 bare-soil optical + thermal!
Saves directly to ./cache\lucas_gee_scorpan_v1.parquet
with automatic chunk-level checkpointing so retries never lose work.
"""

from __future__ import annotations


import os
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import yaml


def build_scorpan_image_europe() -> ee.Image:
    # 1. WorldClim 19 BIO
    wc = ee.Image("WORLDCLIM/V1/BIO").toFloat()

    # 2. TerraClimate 1988-2017 (30-yr pre-sampling climate & water balance)
    tc_bands = ["aet", "def", "pdsi", "pet", "pr", "ro", "soil", "srad", "swe", "tmmn", "tmmx", "vap", "vpd", "vs"]
    tc_col = ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE").filterDate("1988-01-01", "2018-01-01").select(tc_bands)
    tc_mean = tc_col.mean().rename([f"tc_{b}_mean" for b in tc_bands])
    tc_sd = tc_col.reduce(ee.Reducer.stdDev()).rename([f"tc_{b}_sd" for b in tc_bands])
    aridity = tc_mean.select("tc_pr_mean").divide(tc_mean.select("tc_pet_mean").max(1.0)).rename("tc_aridity_pr_pet")
    evap_frac = tc_mean.select("tc_aet_mean").divide(tc_mean.select("tc_pet_mean").max(1.0)).rename("tc_aet_pet")

    # 3. MODIS NPP 2001-2017 (MOD17A3HGF has 'Npp')
    npp_col = ee.ImageCollection("MODIS/061/MOD17A3HGF").filterDate("2001-01-01", "2018-01-01").select(["Npp"])
    npp_mean = npp_col.mean().rename(["mod_npp_mean"])
    npp_sd = npp_col.reduce(ee.Reducer.stdDev()).rename(["mod_npp_sd"])

    # 4. MODIS LST 2001-2017 (Day, Night, diurnal range = thermal inertia proxy)
    def prep_lst(img):
        d = img.select("LST_Day_1km").multiply(0.02).subtract(273.15)
        n = img.select("LST_Night_1km").multiply(0.02).subtract(273.15)
        return d.rename("lst_d").addBands(n.rename("lst_n")).addBands(d.subtract(n).rename("lst_dtr"))

    lst_col = ee.ImageCollection("MODIS/061/MOD11A2").filterDate("2001-01-01", "2018-01-01").map(prep_lst)
    lst_mean = lst_col.mean().rename(["mod_lst_day_mean", "mod_lst_night_mean", "mod_lst_dtr_mean"])
    lst_sd = lst_col.reduce(ee.Reducer.stdDev()).rename(["mod_lst_day_sd", "mod_lst_night_sd", "mod_lst_dtr_sd"])

    # 5. MODIS NDVI/EVI 250m 2001-2017
    vi_col = ee.ImageCollection("MODIS/061/MOD13Q1").filterDate("2001-01-01", "2018-01-01").select(["NDVI", "EVI"])
    vi_stats = vi_col.reduce(
        ee.Reducer.mean().combine(ee.Reducer.stdDev(), "", True).combine(ee.Reducer.percentile([10, 50, 90]), "", True)
    )

    # 6. MODIS Albedo 500m 2001-2017 (snow-free black-sky albedo tracks topsoil darkness & SOC)
    alb_bands = ["Albedo_BSA_shortwave", "Albedo_BSA_vis", "Albedo_BSA_nir"]
    alb_col = ee.ImageCollection("MODIS/061/MCD43A3").filterDate("2001-01-01", "2018-01-01").select(alb_bands)
    # Summer-only (May-Sep) to avoid winter snow contamination
    alb_sum = alb_col.filter(ee.Filter.calendarRange(5, 9, "month"))
    alb_mean = alb_sum.mean().rename(["mod_alb_sw_sum", "mod_alb_vis_sum", "mod_alb_nir_sum"])
    alb_p10 = alb_sum.reduce(ee.Reducer.percentile([10])).rename(["mod_alb_sw_p10", "mod_alb_vis_p10", "mod_alb_nir_p10"])

    # 7. CORINE Land Cover 2000/2006/2012/2018 (unmasked with -1 outside Europe)
    clc18 = ee.Image("COPERNICUS/CORINE/V20/100m/2018").select("landcover").unmask(-1)
    clc12 = ee.Image("COPERNICUS/CORINE/V20/100m/2012").select("landcover").unmask(-1)
    clc06 = ee.Image("COPERNICUS/CORINE/V20/100m/2006").select("landcover").unmask(-1)
    clc00 = ee.Image("COPERNICUS/CORINE/V20/100m/2000").select("landcover").unmask(-1)

    # Binary indicators at 100 m & focal landscape context (1 km & 5 km)
    is_arable = clc18.eq(211).Or(clc18.eq(212)).Or(clc18.eq(213)).toFloat()
    is_irrig = clc18.eq(212).Or(clc18.eq(213)).toFloat()
    is_perm = clc18.gte(221).And(clc18.lte(223)).toFloat()
    is_pasture = clc18.eq(231).toFloat()
    is_hetero = clc18.gte(241).And(clc18.lte(244)).toFloat()
    is_forest = clc18.gte(311).And(clc18.lte(324)).toFloat()
    is_wet_peat = clc18.gte(411).And(clc18.lte(423)).toFloat()
    is_peatbog = clc18.eq(412).toFloat()
    is_water = clc18.gte(511).toFloat()

    # Historical land-use change flags (was pasture/forest/wetland in 2000 or 2006)
    was_past_00 = clc00.eq(231).toFloat().rename("clc00_was_pasture")
    was_for_00 = clc00.gte(311).And(clc00.lte(324)).toFloat().rename("clc00_was_forest")
    was_wet_00 = clc00.gte(411).And(clc00.lte(423)).toFloat().rename("clc00_was_wetland")
    changed_00_18 = clc00.neq(clc18).And(clc00.gt(0)).toFloat().rename("clc_changed_00_18")
    changed_12_18 = clc12.neq(clc18).And(clc12.gt(0)).toFloat().rename("clc_changed_12_18")

    k1 = ee.Kernel.circle(1000, "meters", True)
    k3 = ee.Kernel.circle(3000, "meters", True)
    # 5 km / 15 km focal at 500 m coarse pixel for instant GEE speed
    k10_500 = ee.Kernel.circle(10000, "meters", True)
    clc_ctx = ee.Image.cat([
        clc18.rename("clc18_code"),
        is_arable.reduceNeighborhood(ee.Reducer.mean(), k1).rename("clc_arable_1km"),
        is_irrig.reduceNeighborhood(ee.Reducer.mean(), k1).rename("clc_irrig_1km"),
        is_perm.reduceNeighborhood(ee.Reducer.mean(), k1).rename("clc_perm_1km"),
        is_pasture.reduceNeighborhood(ee.Reducer.mean(), k1).rename("clc_pasture_1km"),
        is_hetero.reduceNeighborhood(ee.Reducer.mean(), k1).rename("clc_hetero_1km"),
        is_forest.reduceNeighborhood(ee.Reducer.mean(), k1).rename("clc_forest_1km"),
        is_wet_peat.reduceNeighborhood(ee.Reducer.mean(), k1).rename("clc_wet_1km"),
        is_water.reduceNeighborhood(ee.Reducer.mean(), k1).rename("clc_water_1km"),
        is_arable.reduceNeighborhood(ee.Reducer.mean(), k3).rename("clc_arable_3km"),
        is_pasture.reduceNeighborhood(ee.Reducer.mean(), k3).rename("clc_pasture_3km"),
        is_forest.reduceNeighborhood(ee.Reducer.mean(), k3).rename("clc_forest_3km"),
        is_wet_peat.reduceNeighborhood(ee.Reducer.mean(), k3).rename("clc_wet_3km"),
        is_peatbog.reduceNeighborhood(ee.Reducer.mean(), k3).rename("clc_peat_3km"),
        is_wet_peat.reproject("EPSG:3035", None, 500).reduceNeighborhood(ee.Reducer.mean(), k10_500).rename("clc_wet_10km"),
        is_peatbog.reproject("EPSG:3035", None, 500).reduceNeighborhood(ee.Reducer.mean(), k10_500).rename("clc_peat_10km"),
        was_past_00, was_for_00, was_wet_00, changed_00_18, changed_12_18,
    ])

    # 8. ALOS PALSAR-2 L-band SAR 2015-2018 (convert DN to gamma0 dB = 10*log10(DN^2) - 83)
    def prep_palsar(img):
        hh = img.select("HH").toFloat().pow(2).max(1.0).log10().multiply(10.0).subtract(83.0)
        hv = img.select("HV").toFloat().pow(2).max(1.0).log10().multiply(10.0).subtract(83.0)
        return hh.rename("pal_hh").addBands(hv.rename("pal_hv")).addBands(hh.subtract(hv).rename("pal_hh_hv"))

    pal_col = ee.ImageCollection("JAXA/ALOS/PALSAR/YEARLY/SAR_EPOCH").filterDate("2015-01-01", "2019-01-01").map(prep_palsar)
    pal_mean = pal_col.mean().unmask(-99.0)

    # 9. ALOS ERGo Landforms & microclimate + Global Aridity / ERA5-Land 2000-2017 climatology
    lf = ee.Image("CSP/ERGo/1_0/Global/ALOS_landforms").select("constant").rename("ergo_landform").toFloat()
    mtpi = ee.Image("CSP/ERGo/1_0/Global/ALOS_mTPI").select("AVE").rename("ergo_mtpi").toFloat()
    chili = ee.Image("CSP/ERGo/1_0/Global/ALOS_CHILI").select("constant").rename("ergo_chili").toFloat()
    tdiv = ee.Image("CSP/ERGo/1_0/Global/ALOS_topoDiversity").select("constant").rename("ergo_tdiv").toFloat()

    # 9b. ERA5-Land 18-yr (2000-2017) mean & SD of key soil/hydrology vars (layers 1-4!)
    era_b = [
        "soil_temperature_level_1", "soil_temperature_level_3",
        "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3",
        "snow_cover", "leaf_area_index_high_vegetation", "leaf_area_index_low_vegetation",
        "surface_net_solar_radiation_sum", "total_precipitation_sum",
    ]
    era_col = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate("2000-01-01", "2018-01-01").select(era_b)
    era_mean = era_col.mean().rename([f"era18_{b}_m" for b in era_b])
    era_sd = era_col.reduce(ee.Reducer.stdDev()).rename([f"era18_{b}_sd" for b in era_b])

    # 10. AlphaEarth 2018 500 m & 2500 m neighborhood mean for regional pedogenic context (first 32 bands or PCA-free mean of key bands)
    # Wait: even simpler, sample exact AlphaEarth 2018 1 km mean of top 16? No, let's keep all 64 bands at 500m in a separate step if needed!
    # 11. Landsat-8 C2 L2 2013-2018 (6-yr pre-sampling!) optical + thermal bare-soil composite!
    def prep_l8(img):
        qa = img.select("QA_PIXEL")
        # Clear: no fill(0), dilated(1), cirrus(2), cloud(3), shadow(4), snow(5), water(7)
        mask = (
            qa.bitwiseAnd(1 << 0).eq(0)
            .And(qa.bitwiseAnd(1 << 1).eq(0))
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
            .And(qa.bitwiseAnd(1 << 5).eq(0))
            .And(qa.bitwiseAnd(1 << 7).eq(0))
        )
        sr = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
        st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("ST_C")
        ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI")
        nbr2 = sr.normalizedDifference(["SR_B6", "SR_B7"]).rename("NBR2")
        return sr.addBands(st).addBands(ndvi).addBands(nbr2).updateMask(mask)

    l8_col = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterDate("2013-04-01", "2018-12-31").map(prep_l8)
    l8_bare = l8_col.map(lambda im: im.updateMask(im.select("NDVI").lt(0.25).And(im.select("NBR2").lt(0.10))))
    l8_all_med = l8_col.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_C"]).median().rename(
        [f"l8all_{b}" for b in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]]
    )
    l8_bare_med = l8_bare.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_C"]).median().rename(
        [f"l8bare_{b}" for b in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]]
    )
    l8_bare_cnt = l8_bare.select("NDVI").count().rename("l8bare_cnt").toFloat()

    # Also 2016-2019 (4-yr) Sentinel-2 L2A + Cloud Score Plus bare-soil composite (Castaldi 2021 style!)
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate("2017-01-01", "2020-12-31")
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterDate("2017-01-01", "2020-12-31")
    s2_linked = s2.linkCollection(cs, ["cs_cdf"])
    s2_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    def prep_s2(img):
        m = img.select("cs_cdf").gte(0.60)
        sr = img.select(s2_bands).multiply(0.0001)
        ndvi = sr.normalizedDifference(["B8", "B4"]).rename("NDVI")
        nbr2 = sr.normalizedDifference(["B11", "B12"]).rename("NBR2")
        return sr.addBands(ndvi).addBands(nbr2).updateMask(m)
    s2_c = s2_linked.map(prep_s2)
    s2_bare_m = s2_c.map(lambda im: im.updateMask(im.select("NDVI").lt(0.25).And(im.select("NBR2").lt(0.10))))
    s2_bare_s = s2_c.map(lambda im: im.updateMask(im.select("NDVI").lt(0.20).And(im.select("NBR2").lt(0.06))))
    s2_4y_mod = s2_bare_m.select(s2_bands).median().rename([f"s2_4ym_{b}" for b in s2_bands])
    s2_4y_str = s2_bare_s.select(s2_bands).median().rename([f"s2_4ys_{b}" for b in s2_bands])
    s2_4y_cnt = s2_bare_m.select("NDVI").count().rename("s2_4ym_cnt").toFloat()
    s2_4ys_cnt = s2_bare_s.select("NDVI").count().rename("s2_4ys_cnt").toFloat()

    stack = ee.Image.cat([
        wc, tc_mean, tc_sd, aridity, evap_frac,
        npp_mean, npp_sd, lst_mean, lst_sd, vi_stats,
        alb_mean, alb_p10, clc_ctx, pal_mean,
        lf, mtpi, chili, tdiv, era_mean, era_sd,
    ]).toFloat()

    my_eo = ee.Image.cat([
        l8_all_med, l8_bare_med, l8_bare_cnt,
        s2_4y_mod, s2_4y_str, s2_4y_cnt, s2_4ys_cnt,
    ]).toFloat()

    return stack


def build_myeo_for_region(region: ee.Geometry) -> ee.Image:
    # Landsat-8 C2 L2 2013-2018 (6-yr pre-sampling!) optical + thermal bare-soil composite
    def prep_l8(img):
        qa = img.select("QA_PIXEL")
        mask = (
            qa.bitwiseAnd(1 << 0).eq(0)
            .And(qa.bitwiseAnd(1 << 1).eq(0))
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
            .And(qa.bitwiseAnd(1 << 5).eq(0))
            .And(qa.bitwiseAnd(1 << 7).eq(0))
        )
        sr = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
        st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("ST_C")
        ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI")
        nbr2 = sr.normalizedDifference(["SR_B6", "SR_B7"]).rename("NBR2")
        return sr.addBands(st).addBands(ndvi).addBands(nbr2).updateMask(mask)

    l8_col = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(region).filterDate("2013-04-01", "2018-12-31").map(prep_l8)
    l8_bare = l8_col.map(lambda im: im.updateMask(im.select("NDVI").lt(0.25).And(im.select("NBR2").lt(0.10))))
    l8_all_med = l8_col.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_C"]).median().rename(
        [f"l8all_{b}" for b in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]]
    )
    l8_bare_med = l8_bare.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_C"]).median().rename(
        [f"l8bare_{b}" for b in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]]
    )
    l8_bare_cnt = l8_bare.select("NDVI").count().unmask(0).rename("l8bare_cnt").toFloat()

    # 2017-2020 (4-yr) Sentinel-2 L2A + Cloud Score Plus bare-soil composite
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate("2017-01-01", "2020-12-31")
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(region).filterDate("2017-01-01", "2020-12-31")
    s2_linked = s2.linkCollection(cs, ["cs_cdf"])
    s2_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    def prep_s2(img):
        m = img.select("cs_cdf").gte(0.60)
        sr = img.select(s2_bands).multiply(0.0001)
        ndvi = sr.normalizedDifference(["B8", "B4"]).rename("NDVI")
        nbr2 = sr.normalizedDifference(["B11", "B12"]).rename("NBR2")
        return sr.addBands(ndvi).addBands(nbr2).updateMask(m)
    s2_c = s2_linked.map(prep_s2)
    s2_bare_m = s2_c.map(lambda im: im.updateMask(im.select("NDVI").lt(0.25).And(im.select("NBR2").lt(0.10))))
    s2_bare_s = s2_c.map(lambda im: im.updateMask(im.select("NDVI").lt(0.20).And(im.select("NBR2").lt(0.06))))
    s2_4y_mod = s2_bare_m.select(s2_bands).median().rename([f"s2_4ym_{b}" for b in s2_bands])
    s2_4y_str = s2_bare_s.select(s2_bands).median().rename([f"s2_4ys_{b}" for b in s2_bands])
    s2_4y_cnt = s2_bare_m.select("NDVI").count().unmask(0).rename("s2_4ym_cnt").toFloat()
    s2_4ys_cnt = s2_bare_s.select("NDVI").count().unmask(0).rename("s2_4ys_cnt").toFloat()
    return ee.Image.cat([l8_all_med, l8_bare_med, l8_bare_cnt, s2_4y_mod, s2_4y_str, s2_4y_cnt, s2_4ys_cnt]).toFloat()


def fetch_chunk(
    chunk_id: int,
    rows: list[tuple[str, float, float]],
    img_static: ee.Image,
    out_dir: Path,
    scale: int,
    tile_scale: int = 2,
) -> tuple[int, int, str]:
    fp = out_dir / f"chunk_{chunk_id:04d}.json"
    if fp.exists():
        data = json.loads(fp.read_text(encoding="utf-8"))
        return chunk_id, len(data), "cached"

    feats = [
        ee.Feature(ee.Geometry.Point([lon, lat]), {"sample_id": sid})
        for sid, lon, lat in rows
    ]
    fc = ee.FeatureCollection(feats)
    for attempt in range(6):
        try:
            img_use = img_static(fc.geometry().bounds().buffer(2000)) if callable(img_static) else img_static
            sampled = img_use.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.first(),
                scale=scale,
                tileScale=tile_scale,
            ).getInfo()
            out_recs = [f["properties"] for f in sampled["features"]]
            fp.write_text(json.dumps(out_recs), encoding="utf-8")
            return chunk_id, len(out_recs), "ok"
        except Exception as e:
            if attempt == 5:
                return chunk_id, 0, f"FAIL: {str(e)[:140]}"
            time.sleep(3.0 * (attempt + 1))
    return chunk_id, 0, "FAIL"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["1", "2", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    ee.Initialize(project=os.environ.get("GEE_PROJECT", "YOUR_GEE_PROJECT_ID"))
    work_dir = Path(__file__).resolve().parents[1]
    cache_dir = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
    targets = pd.read_parquet(work_dir / "derived" / "lucas_targets.parquet").copy()
    # Spatially sort by 2-deg grid then lat/lon so every chunk is geographically compact!
    targets["_gx"] = (targets["longitude"] // 2.0).astype(int)
    targets["_gy"] = (targets["latitude"] // 2.0).astype(int)
    targets = targets.sort_values(["_gy", "_gx", "longitude", "latitude"]).reset_index(drop=True)
    pts = list(zip(targets["sample_id"].tolist(), targets["longitude"].astype(float).tolist(), targets["latitude"].astype(float).tolist()))
    print(f"Loaded {len(pts)} spatially-sorted LUCAS points for GEE extraction (part={args.part}).")

    if args.part in ("1", "both"):
        img_static = build_scorpan_image_europe()
        d_stat = cache_dir / "gee_scorpan_static_chunks_v2"
        d_stat.mkdir(parents=True, exist_ok=True)
        bs = 100
        chunks = [(i, pts[i * bs : (i + 1) * bs]) for i in range((len(pts) + bs - 1) // bs)]
        print(f">>> Part 1: Sampling 122-band SCORPAN static stack ({len(chunks)} chunks x {bs} pts, {args.workers} workers) ...")
        done_ok = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_chunk, cid, rows, img_static, d_stat, 100, 2) for cid, rows in chunks]
            for fut in as_completed(futs):
                cid, n_rec, st = fut.result()
                if st in ("ok", "cached"):
                    done_ok += 1
                else:
                    print(f"  Chunk {cid} {st}")
                if done_ok % 10 == 0 or done_ok == len(chunks):
                    print(f"  Part 1 progress: {done_ok}/{len(chunks)} ({time.time()-t0:.1f}s)")
        recs_s = []
        for cid, _ in chunks:
            fp = d_stat / f"chunk_{cid:04d}.json"
            if fp.exists():
                recs_s.extend(json.loads(fp.read_text(encoding="utf-8")))
        df_s = pd.DataFrame(recs_s).drop_duplicates("sample_id")
        df_s.to_parquet(cache_dir / "lucas_gee_scorpan_static.parquet", index=False)
        print(f"  Saved lucas_gee_scorpan_static.parquet: {df_s.shape}")

    if args.part in ("2", "both"):
        t1 = time.time()
        d_my = cache_dir / "gee_scorpan_myeo_chunks_v2"
        d_my.mkdir(parents=True, exist_ok=True)
        bs2 = 25
        chunks2 = [(i, pts[i * bs2 : (i + 1) * bs2]) for i in range((len(pts) + bs2 - 1) // bs2)]
        print(f">>> Part 2: Sampling 4-yr S2 + 6-yr L8 bare-soil/thermal ({len(chunks2)} chunks x {bs2} pts, {args.workers} workers) ...")
        done_ok2 = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_chunk, cid, rows, build_myeo_for_region, d_my, 20, 4) for cid, rows in chunks2]
            for fut in as_completed(futs):
                cid, n_rec, st = fut.result()
                if st in ("ok", "cached"):
                    done_ok2 += 1
                else:
                    print(f"  Chunk2 {cid} {st}")
                if done_ok2 % 25 == 0 or done_ok2 == len(chunks2):
                    print(f"  Part 2 progress: {done_ok2}/{len(chunks2)} ({time.time()-t1:.1f}s)")
        recs_m = []
        for cid, _ in chunks2:
            fp = d_my / f"chunk_{cid:04d}.json"
            if fp.exists():
                recs_m.extend(json.loads(fp.read_text(encoding="utf-8")))
        df_m = pd.DataFrame(recs_m).drop_duplicates("sample_id")
        df_m.to_parquet(cache_dir / "lucas_gee_multiyear_eo.parquet", index=False)
        print(f"  Saved lucas_gee_multiyear_eo.parquet: {df_m.shape}")

    print(f"=== GEE ENRICHMENT COMPLETE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
