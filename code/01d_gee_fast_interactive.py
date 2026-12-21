#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01d_gee_fast_interactive.py
Fast, low-memory interactive GEE reduceRegions extraction split into 5 compact stacks
(zero Export permission required, zero GCS cost, chunk-level checkpointing on local cache):
  1. A_clim (scale=1000, chunk=250): WorldClim 19 BIO + TerraClimate 30yr + ERA5-Land 18yr
  2. B_modis (scale=500, chunk=150): MODIS NPP + LST + NDVI/EVI + MCD43A3 Albedo
  3. C_clc_topo (scale=250, chunk=100): CORINE 2000-2018 + 1/5/15km focal fractions + PALSAR-2 + ALOS ERGo
  4. D_l8_my (scale=30, chunk=40, filterBounds): Landsat-8 2013-2018 bare-soil optical + thermal
  5. E_s2_my (scale=20, chunk=25, filterBounds): Sentinel-2 2017-2020 4-yr bare-soil composites
  6. F_ae_ctx (scale=250, chunk=150): AlphaEarth 2018 500m & 2.5km regional neighborhood mean (64D)
100% open-access EO/climate/terrain/land-cover — ZERO SoilGrids SOC, ZERO label leakage!
"""

from __future__ import annotations


import os
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import pandas as pd


CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))


def build_A_clim() -> ee.Image:
    wc = ee.Image("WORLDCLIM/V1/BIO").toFloat()
    tc_b = ["aet", "def", "pdsi", "pet", "pr", "ro", "soil", "srad", "swe", "tmmn", "tmmx", "vap", "vpd", "vs"]
    tc_col = ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE").filterDate("1988-01-01", "2018-01-01").select(tc_b)
    tc_m = tc_col.mean().rename([f"tc_{b}_m" for b in tc_b])
    tc_s = tc_col.reduce(ee.Reducer.stdDev()).rename([f"tc_{b}_sd" for b in tc_b])
    arid = tc_m.select("tc_pr_m").divide(tc_m.select("tc_pet_m").max(1.0)).rename("tc_aridity")
    ef = tc_m.select("tc_aet_m").divide(tc_m.select("tc_pet_m").max(1.0)).rename("tc_aet_pet")
    era_b = [
        "soil_temperature_level_1", "soil_temperature_level_3",
        "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3",
        "snow_cover", "leaf_area_index_high_vegetation", "leaf_area_index_low_vegetation",
        "surface_net_solar_radiation_sum", "total_precipitation_sum",
    ]
    era_col = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate("2000-01-01", "2018-01-01").select(era_b)
    era_m = era_col.mean().rename([f"era_{i}_m" for i in range(len(era_b))])
    era_s = era_col.reduce(ee.Reducer.stdDev()).rename([f"era_{i}_sd" for i in range(len(era_b))])
    return ee.Image.cat([wc, tc_m, tc_s, arid, ef, era_m, era_s]).toFloat()


def build_B_modis() -> ee.Image:
    npp = ee.ImageCollection("MODIS/061/MOD17A3HGF").filterDate("2001-01-01", "2018-01-01").select(["Npp"])
    npp_m = npp.mean().rename("mod_npp_m")
    npp_s = npp.reduce(ee.Reducer.stdDev()).rename("mod_npp_sd")

    def prep_lst(im):
        d = im.select("LST_Day_1km").multiply(0.02).subtract(273.15)
        n = im.select("LST_Night_1km").multiply(0.02).subtract(273.15)
        return d.rename("ld").addBands(n.rename("ln")).addBands(d.subtract(n).rename("ldtr"))

    lst = ee.ImageCollection("MODIS/061/MOD11A2").filterDate("2001-01-01", "2018-01-01").map(prep_lst)
    lst_m = lst.mean().rename(["mod_lst_d_m", "mod_lst_n_m", "mod_lst_dtr_m"])
    lst_s = lst.reduce(ee.Reducer.stdDev()).rename(["mod_lst_d_sd", "mod_lst_n_sd", "mod_lst_dtr_sd"])

    vi = ee.ImageCollection("MODIS/061/MOD13Q1").filterDate("2001-01-01", "2018-01-01").select(["NDVI", "EVI"])
    vi_m = vi.mean().rename(["mod_ndvi_m", "mod_evi_m"])
    vi_s = vi.reduce(ee.Reducer.stdDev()).rename(["mod_ndvi_sd", "mod_evi_sd"])
    vi_sum = vi.filter(ee.Filter.calendarRange(6, 8, "month")).mean().rename(["mod_ndvi_sum", "mod_evi_sum"])
    vi_win = vi.filter(ee.Filter.calendarRange(12, 2, "month")).mean().rename(["mod_ndvi_win", "mod_evi_win"])

    alb = (ee.ImageCollection("MODIS/061/MCD43A3").filterDate("2001-01-01", "2018-01-01")
           .filter(ee.Filter.calendarRange(5, 9, "month"))
           .select(["Albedo_BSA_shortwave", "Albedo_BSA_vis", "Albedo_BSA_nir"]))
    alb_m = alb.mean().rename(["mod_alb_sw", "mod_alb_vis", "mod_alb_nir"])
    alb_s = alb.reduce(ee.Reducer.stdDev()).rename(["mod_alb_sw_sd", "mod_alb_vis_sd", "mod_alb_nir_sd"])
    return ee.Image.cat([npp_m, npp_s, lst_m, lst_s, vi_m, vi_s, vi_sum, vi_win, alb_m, alb_s]).toFloat()


def build_C_clc_topo() -> ee.Image:
    clc18 = ee.Image("COPERNICUS/CORINE/V20/100m/2018").select("landcover").unmask(-1)
    clc00 = ee.Image("COPERNICUS/CORINE/V20/100m/2000").select("landcover").unmask(-1)
    clc12 = ee.Image("COPERNICUS/CORINE/V20/100m/2012").select("landcover").unmask(-1)

    c_stack = ee.Image.cat([
        clc18.gte(211).And(clc18.lte(213)).toFloat(),
        clc18.eq(212).Or(clc18.eq(213)).toFloat(),
        clc18.gte(221).And(clc18.lte(223)).toFloat(),
        clc18.eq(231).toFloat(),
        clc18.gte(241).And(clc18.lte(244)).toFloat(),
        clc18.gte(311).And(clc18.lte(324)).toFloat(),
        clc18.gte(411).And(clc18.lte(423)).toFloat(),
        clc18.eq(412).toFloat(),
    ]).rename(["ar", "ir", "pm", "pa", "ht", "fo", "wt", "pt"])

    # Simple fast focalMean at 250 m sampling scale (radius 1 km = 4 px, 5 km = 20 px)
    c_1km = c_stack.focalMean(1000, "circle", "meters").rename([f"clc_{x}_1km" for x in ["ar", "ir", "pm", "pa", "ht", "fo", "wt", "pt"]])
    c_5km = c_stack.focalMean(4000, "circle", "meters").rename([f"clc_{x}_4km" for x in ["ar", "ir", "pm", "pa", "ht", "fo", "wt", "pt"]])

    hist = ee.Image.cat([
        clc18.rename("clc18"),
        clc00.eq(231).toFloat().rename("clc00_pa"),
        clc00.gte(311).And(clc00.lte(324)).toFloat().rename("clc00_fo"),
        clc00.gte(411).And(clc00.lte(423)).toFloat().rename("clc00_wt"),
        clc00.neq(clc18).And(clc00.gt(0)).toFloat().rename("clc_chg00"),
        clc12.neq(clc18).And(clc12.gt(0)).toFloat().rename("clc_chg12"),
    ])

    def prep_pal(im):
        hh = im.select("HH").toFloat().pow(2).max(1.0).log10().multiply(10.0).subtract(83.0)
        hv = im.select("HV").toFloat().pow(2).max(1.0).log10().multiply(10.0).subtract(83.0)
        return hh.rename("pal_hh").addBands(hv.rename("pal_hv")).addBands(hh.subtract(hv).rename("pal_diff"))

    pal = ee.ImageCollection("JAXA/ALOS/PALSAR/YEARLY/SAR_EPOCH").filterDate("2015-01-01", "2019-01-01").map(prep_pal).mean()
    lf = ee.Image("CSP/ERGo/1_0/Global/ALOS_landforms").select("constant").rename("ergo_lf")
    mtpi = ee.Image("CSP/ERGo/1_0/Global/ALOS_mTPI").select("AVE").rename("ergo_mtpi")
    chili = ee.Image("CSP/ERGo/1_0/Global/ALOS_CHILI").select("constant").rename("ergo_chili")
    tdiv = ee.Image("CSP/ERGo/1_0/Global/ALOS_topoDiversity").select("constant").rename("ergo_tdiv")
    return ee.Image.cat([hist, c_1km, c_5km, pal, lf, mtpi, chili, tdiv]).toFloat()


def build_D_l8(region: ee.Geometry) -> ee.Image:
    def prep_l8(img):
        qa = img.select("QA_PIXEL")
        m = (qa.bitwiseAnd(1 << 0).eq(0).And(qa.bitwiseAnd(1 << 1).eq(0)).And(qa.bitwiseAnd(1 << 2).eq(0))
             .And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0))
             .And(qa.bitwiseAnd(1 << 5).eq(0)).And(qa.bitwiseAnd(1 << 7).eq(0)))
        sr = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
        st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("ST")
        ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI")
        nbr2 = sr.normalizedDifference(["SR_B6", "SR_B7"]).rename("NBR2")
        return sr.addBands(st).addBands(ndvi).addBands(nbr2).updateMask(m)

    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(region).filterDate("2013-04-01", "2018-12-31").map(prep_l8)
    l8_b = l8.map(lambda im: im.updateMask(im.select("NDVI").lt(0.25).And(im.select("NBR2").lt(0.10))))
    l8_all = l8.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST"]).median().rename([f"l8a_{x}" for x in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]])
    l8_bm = l8_b.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST"]).median().rename([f"l8b_{x}" for x in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]])
    l8_cnt = l8_b.select("NDVI").count().unmask(0).rename("l8b_cnt")
    return ee.Image.cat([l8_all, l8_bm, l8_cnt]).toFloat()


def build_E_s2(region: ee.Geometry) -> ee.Image:
    s2_b = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate("2017-01-01", "2020-12-31")
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(region).filterDate("2017-01-01", "2020-12-31")
    def prep_s2(im):
        m = im.select("cs_cdf").gte(0.60)
        sr = im.select(s2_b).multiply(0.0001)
        ndvi = sr.normalizedDifference(["B8", "B4"]).rename("NDVI")
        nbr2 = sr.normalizedDifference(["B11", "B12"]).rename("NBR2")
        return sr.addBands(ndvi).addBands(nbr2).updateMask(m)
    s2c = s2.linkCollection(cs, ["cs_cdf"]).map(prep_s2)
    s2m = s2c.map(lambda im: im.updateMask(im.select("NDVI").lt(0.25).And(im.select("NBR2").lt(0.10))))
    s2s = s2c.map(lambda im: im.updateMask(im.select("NDVI").lt(0.20).And(im.select("NBR2").lt(0.06))))
    return ee.Image.cat([
        s2m.select(s2_b).median().rename([f"s24m_{b}" for b in s2_b]),
        s2s.select(s2_b).median().rename([f"s24s_{b}" for b in s2_b]),
        s2m.select("NDVI").count().unmask(0).rename("s24m_cnt"),
        s2s.select("NDVI").count().unmask(0).rename("s24s_cnt"),
    ]).toFloat()


def build_F_ae_ctx(region: ee.Geometry) -> ee.Image:
    ae = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterBounds(region).filterDate("2018-01-01", "2019-01-01").mosaic()
    bnames = [f"A{i:02d}" for i in range(64)]
    return ae.select(bnames).focalMean(1000, "circle", "meters").rename([f"ae1k_{b}" for b in bnames]).toFloat()


def run_stack(tag: str, builder, pts: list[tuple[str, float, float]], chunk_sz: int, scale: int, workers: int, is_regional: bool = False) -> None:
    t0 = time.time()
    cdir = CACHE_DIR / f"gee_i_{tag}"
    cdir.mkdir(parents=True, exist_ok=True)
    chunks = [(i, pts[i * chunk_sz : (i + 1) * chunk_sz]) for i in range((len(pts) + chunk_sz - 1) // chunk_sz)]
    static_img = None if is_regional else builder()
    print(f"\n>>> [{tag}] {len(chunks)} chunks x {chunk_sz} pts (scale={scale}m, workers={workers}) ...")

    def worker(cid, rows):
        fp = cdir / f"c_{cid:04d}.json"
        if fp.exists():
            return cid, "cached", ""
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([round(lon, 6), round(lat, 6)]), {"sample_id": sid}) for sid, lon, lat in rows])
        for att in range(6):
            try:
                im = builder(fc.geometry().bounds().buffer(1500)) if is_regional else static_img
                res = im.reduceRegions(fc, ee.Reducer.first(), scale=scale, tileScale=4).getInfo()
                fp.write_text(json.dumps([f["properties"] for f in res["features"]]), encoding="utf-8")
                return cid, "ok", ""
            except Exception as e:
                if att == 5:
                    return cid, "fail", str(e)[:150]
                time.sleep(2.5 * (att + 1))
        return cid, "fail", "unknown"

    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(worker, cid, rows) for cid, rows in chunks]
        for fut in as_completed(futs):
            cid, st, msg = fut.result()
            if st in ("ok", "cached"):
                ok += 1
            else:
                fail += 1
                if fail <= 10:
                    print(f"  [{tag}] chunk {cid} FAIL: {msg}")
            if (ok + fail) % max(1, len(chunks) // 6) == 0 or (ok + fail) == len(chunks):
                print(f"  [{tag}] {ok}/{len(chunks)} ok, {fail} fail ({time.time()-t0:.1f}s)")

    recs = []
    for cid, _ in chunks:
        fp = cdir / f"c_{cid:04d}.json"
        if fp.exists():
            recs.extend(json.loads(fp.read_text(encoding="utf-8")))
    if recs:
        df = pd.DataFrame(recs).drop_duplicates("sample_id")
        out_p = CACHE_DIR / f"lucas_gee_{tag}.parquet"
        df.to_parquet(out_p, index=False)
        print(f"  Saved {out_p.name}: {df.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stacks", default="A_clim,B_modis,C_clc_topo,D_l8_my,E_s2_my")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ee.Initialize(project=os.environ.get("GEE_PROJECT", "YOUR_GEE_PROJECT_ID"))
    targets = pd.read_parquet(Path(__file__).resolve().parents[1] / "derived" / "lucas_targets.parquet").copy()
    targets["_gx"] = (targets["longitude"] // 2.0).astype(int)
    targets["_gy"] = (targets["latitude"] // 2.0).astype(int)
    targets = targets.sort_values(["_gy", "_gx", "longitude", "latitude"]).reset_index(drop=True)
    pts = list(zip(targets["sample_id"].tolist(), targets["longitude"].astype(float).tolist(), targets["latitude"].astype(float).tolist()))

    spec = {
        "A_clim": (build_A_clim, 250, 1000, False),
        "B_modis": (build_B_modis, 150, 500, False),
        "C_clc_topo": (build_C_clc_topo, 80, 250, False),
        "D_l8_my": (build_D_l8, 40, 30, True),
        "E_s2_my": (build_E_s2, 20, 20, True),
        "F_ae_ctx": (build_F_ae_ctx, 100, 250, True),
    }
    for tag in [s.strip() for s in args.stacks.split(",") if s.strip()]:
        fn, cs, sc, is_reg = spec[tag]
        run_stack(tag, fn, pts, cs, sc, args.workers, is_reg)


if __name__ == "__main__":
    main()
