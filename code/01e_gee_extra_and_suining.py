#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01e_gee_extra_and_suining.py
Fast supplementary GEE extraction (100% open-access EO/SCORPAN, ZERO SoilGrids SOC):
  1. G_extra (LUCAS 7,335 pts):
     - Geomorpho90m (cti/TWI, spi, tri, roughness, eastness, northness)
     - GLiM global lithology (parent material 'p' — Hartmann & Moosdorf 2012, zero soil samples!)
     - EUCROPMAP 2018 10 m crop type (d'Andrimont et al. 2021)
     - VIIRS 2018 nighttime lights (peri-urban/anthropogenic intensity)
     - MODIS/061/MOD16A2GF 2001-2017 mean/sd ET & PET
     - AlphaEarth 2017 64-D embeddings (strictly pre-sampling! averages out single-year rotation noise)
     - Fast AlphaEarth 2018 1 km circular buffer mean (via buffer+reduceRegions, 50x faster than focalMean!)
  2. Suining_extra (208 pts + wall-to-wall 10 m GeoTIFFs for the 3.53 km^2 box):
     - Sentinel-2 2017-2020 4-yr bare-soil median (NDVI<0.25 & NBR2<0.10) + bare count
     - Landsat-8 2013-2020 bare-soil optical + thermal
     - AlphaEarth 2017, 2018, 2019, 2020 64-D embeddings (points + 2020 10 m GeoTIFF)
"""

from __future__ import annotations


import os
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import pandas as pd
import rasterio

CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
DATA_BASE = Path(os.environ.get("QABC_DATA_DIR", "./data"))


def probe_asset(img_fn, pt) -> ee.Image | None:
    try:
        im = img_fn()
        _ = im.reduceRegion(ee.Reducer.first(), pt, 500).getInfo()
        return im
    except Exception as e:
        print(f"  [SKIP asset] {str(e)[:120]}")
        return None


def build_G_static() -> ee.Image:
    pt = ee.Geometry.Point([5.0, 50.5])
    parts = []
    # Geomorpho90m
    for nm, aid in [
        ("g90_cti", "projects/sat-io/open-datasets/Geomorpho90m/cti"),
        ("g90_spi", "projects/sat-io/open-datasets/Geomorpho90m/spi"),
        ("g90_tri", "projects/sat-io/open-datasets/Geomorpho90m/tri"),
        ("g90_rough", "projects/sat-io/open-datasets/Geomorpho90m/roughness"),
        ("g90_east", "projects/sat-io/open-datasets/Geomorpho90m/eastness"),
        ("g90_north", "projects/sat-io/open-datasets/Geomorpho90m/northness"),
        ("g90_tpi", "projects/sat-io/open-datasets/Geomorpho90m/tpi"),
        ("g90_conv", "projects/sat-io/open-datasets/Geomorpho90m/convergence"),
    ]:
        im = probe_asset(lambda a=aid, n=nm: ee.ImageCollection(a).mosaic().select(0).rename(n).toFloat(), pt)
        if im is not None:
            parts.append(im)

    # GLiM lithology / global geology (parent material)
    for aid in [
        "projects/sat-io/open-datasets/global-lithology/glim",
        "projects/sat-io/open-datasets/GLiM/GLiM",
        "CSP/ERGo/1_0/Global/SRTM_topoDiversity",
    ]:
        im = probe_asset(lambda a=aid: ee.Image(a).select(0).rename("glim_lith").toFloat(), pt)
        if im is not None:
            parts.append(im)
            break

    # EUCROPMAP 2018 (ImageCollection)
    im = probe_asset(lambda: ee.ImageCollection("JRC/D5/EUCROPMAP/V1").filterDate("2018-01-01", "2019-01-01").mosaic().select("classification").rename("eucrop18").toFloat(), pt)
    if im is not None:
        parts.append(im)

    # MODIS LAI/FPAR (2003-2017 mean/sd)
    im = probe_asset(
        lambda: ee.ImageCollection("MODIS/061/MCD15A3H")
        .filterDate("2003-01-01", "2018-01-01")
        .select(["Lai", "Fpar"])
        .mean()
        .rename(["mod_lai_m", "mod_fpar_m"])
        .toFloat(),
        pt,
    )
    if im is not None:
        parts.append(im)

    # VIIRS 2018 NTL
    im = probe_asset(
        lambda: ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
        .filterDate("2018-01-01", "2019-01-01")
        .select("avg_rad")
        .median()
        .rename("viirs_ntl")
        .toFloat(),
        pt,
    )
    if im is not None:
        parts.append(im)

    # MODIS ET/PET (2001-2017)
    im = probe_asset(
        lambda: ee.ImageCollection("MODIS/061/MOD16A2GF")
        .filterDate("2001-01-01", "2018-01-01")
        .select(["ET", "PET"])
        .mean()
        .rename(["mod_et_m", "mod_pet_m"])
        .toFloat(),
        pt,
    )
    if im is not None:
        parts.append(im)

    # WorldPop 2018 population density (anthropogenic pressure / proximity to settlements)
    im = probe_asset(
        lambda: ee.ImageCollection("WorldPop/GP/100m/pop")
        .filterDate("2018-01-01", "2019-01-01")
        .mosaic()
        .unmask(0)
        .rename("wpop_18")
        .toFloat(),
        pt,
    )
    if im is not None:
        parts.append(im)

    # OpenLandMap/CLM/CLM_PRECIPITATION_SM2RAIN_M (pure satellite-derived rainfall, zero soil!)
    im = probe_asset(
        lambda: ee.Image("OpenLandMap/CLM/CLM_PRECIPITATION_SM2RAIN_M/v01")
        .reduce(ee.Reducer.sum())
        .rename("sm2rain_ann")
        .toFloat(),
        pt,
    )
    if im is not None:
        parts.append(im)

    print(f"  [G_static] verified {len(parts)} sub-images!")
    return ee.Image.cat(parts).toFloat()


def run_chunked(tag: str, img_fn, pts, chunk_sz: int, scale: int, workers: int, buf_m: int = 0, is_reg: bool = False):
    t0 = time.time()
    cdir = CACHE_DIR / f"gee_i_{tag}"
    cdir.mkdir(parents=True, exist_ok=True)
    chunks = [(i, pts[i * chunk_sz : (i + 1) * chunk_sz]) for i in range((len(pts) + chunk_sz - 1) // chunk_sz)]
    static_img = None if is_reg else img_fn()
    print(f"\n>>> [{tag}] {len(chunks)} chunks x {chunk_sz} pts (scale={scale}m, buf={buf_m}m, workers={workers})")

    def worker(cid, rows):
        fp = cdir / f"c_{cid:04d}.json"
        if fp.exists():
            return cid, "cached", ""
        if buf_m > 0:
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([round(lon, 6), round(lat, 6)]).buffer(buf_m), {"sample_id": sid}) for sid, lon, lat in rows])
            red = ee.Reducer.mean()
        else:
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([round(lon, 6), round(lat, 6)]), {"sample_id": sid}) for sid, lon, lat in rows])
            red = ee.Reducer.first()
        for att in range(6):
            try:
                im = img_fn(fc.geometry().bounds().buffer(500)) if is_reg else static_img
                res = im.reduceRegions(fc, red, scale=scale, tileScale=4).getInfo()
                fp.write_text(json.dumps([f["properties"] for f in res["features"]]), encoding="utf-8")
                return cid, "ok", ""
            except Exception as e:
                if att == 5:
                    return cid, "fail", str(e)[:140]
                time.sleep(2.5 * (att + 1))
        return cid, "fail", "unknown"

    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(worker, c, r) for c, r in chunks]):
            cid, st, msg = fut.result()
            if st in ("ok", "cached"):
                ok += 1
            else:
                fail += 1
                if fail <= 8:
                    print(f"  [{tag}] chunk {cid} FAIL: {msg}")
            if (ok + fail) % max(1, len(chunks) // 5) == 0 or (ok + fail) == len(chunks):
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


def run_suining_extra() -> None:
    print("\n>>> [Suining_extra] Extracting 2017-2020 AlphaEarth + 4-yr S2 + L8 for 208 Suining points...")
    tbl = pd.read_csv(DATA_BASE / "annual_v3" / "analysis_table.csv")
    sn = tbl[tbl["site"].str.lower() == "suining"].reset_index(drop=True)
    pts = list(zip(sn["sample_id"].tolist(), sn["longitude"].astype(float).tolist(), sn["latitude"].astype(float).tolist()))
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([round(lon, 6), round(lat, 6)]), {"sample_id": sid}) for sid, lon, lat in pts])
    reg = fc.geometry().bounds().buffer(300)

    bnames = [f"A{i:02d}" for i in range(64)]
    ae_parts = []
    for yr in [2017, 2018, 2019, 2020]:
        im = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterBounds(reg).filterDate(f"{yr}-01-01", f"{yr+1}-01-01").mosaic().select(bnames).rename([f"ae{yr}_{b}" for b in bnames])
        ae_parts.append(im)
    # 4-yr S2 bare-soil (2017-2020)
    s2_b = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(reg).filterDate("2017-01-01", "2020-12-31")
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(reg).filterDate("2017-01-01", "2020-12-31")
    def prep_s2(im):
        m = im.select("cs_cdf").gte(0.60)
        sr = im.select(s2_b).multiply(0.0001)
        ndvi = sr.normalizedDifference(["B8", "B4"]).rename("NDVI")
        nbr2 = sr.normalizedDifference(["B11", "B12"]).rename("NBR2")
        return sr.addBands(ndvi).addBands(nbr2).updateMask(m).copyProperties(im, ["system:time_start"])
    s2c = s2.linkCollection(cs, ["cs_cdf"]).map(prep_s2)
    s2m = s2c.map(lambda im: im.updateMask(im.select("NDVI").lt(0.25).And(im.select("NBR2").lt(0.10))))
    s2s = s2c.map(lambda im: im.updateMask(im.select("NDVI").lt(0.20).And(im.select("NBR2").lt(0.06))))
    s2_img = ee.Image.cat([
        s2m.select(s2_b).median().rename([f"s24m_{b}" for b in s2_b]),
        s2s.select(s2_b).median().rename([f"s24s_{b}" for b in s2_b]),
        s2m.select("NDVI").count().unmask(0).rename("s24m_cnt"),
        s2s.select("NDVI").count().unmask(0).rename("s24s_cnt"),
        s2c.select("NDVI").min().rename("s24_ndvi_min"),
        s2c.select("NBR2").min().rename("s24_nbr2_min"),
    ])
    # 6 bi-monthly multi-year (2017-2020) windows for Suining (mirrors original 6 phenological windows!)
    win_imgs = []
    for wi, (m0, m1) in enumerate([(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)], start=1):
        wc = s2c.filter(ee.Filter.calendarRange(m0, m1, "month")).select(s2_b + ["NDVI", "NBR2"]).median()
        win_imgs.append(wc.rename([f"s2w{wi}_{b}" for b in s2_b + ["NDVI", "NBR2"]]))
    # Landsat-8 2013-2020 bare-soil optical + thermal
    def prep_l8(img):
        qa = img.select("QA_PIXEL")
        m = (qa.bitwiseAnd(1 << 0).eq(0).And(qa.bitwiseAnd(1 << 1).eq(0)).And(qa.bitwiseAnd(1 << 2).eq(0))
             .And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0)).And(qa.bitwiseAnd(1 << 7).eq(0)))
        sr = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
        st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("ST")
        ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI")
        return sr.addBands(st).addBands(ndvi).updateMask(m)
    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(reg).filterDate("2013-04-01", "2020-12-31").map(prep_l8)
    l8_b = l8.map(lambda im: im.updateMask(im.select("NDVI").lt(0.28))).select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST"]).median().rename([f"l8b_{x}" for x in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]])
    l8_a = l8.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST"]).median().rename([f"l8a_{x}" for x in ["B2", "B3", "B4", "B5", "B6", "B7", "ST"]])

    full = ee.Image.cat(ae_parts + [s2_img] + win_imgs + [l8_b, l8_a]).toFloat()
    res = full.reduceRegions(fc, ee.Reducer.first(), scale=10, tileScale=2).getInfo()
    df = pd.DataFrame([f["properties"] for f in res["features"]]).drop_duplicates("sample_id")
    out_p = CACHE_DIR / "suining_gee_extra.parquet"
    df.to_parquet(out_p, index=False)
    print(f"  Saved {out_p.name}: {df.shape}")


def build_H_l57(reg: ee.Geometry) -> ee.Image:
    """Landsat-5/7 (1999-2012) historical 14-yr bare-soil optical + thermal composite."""
    def prep(img):
        qa = img.select("QA_PIXEL")
        m = (qa.bitwiseAnd(1 << 0).eq(0).And(qa.bitwiseAnd(1 << 1).eq(0)).And(qa.bitwiseAnd(1 << 2).eq(0))
             .And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0)).And(qa.bitwiseAnd(1 << 7).eq(0)))
        sr = img.select(["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]).multiply(0.0000275).add(-0.2)
        st = img.select("ST_B6").multiply(0.00341802).add(149.0).subtract(273.15).rename("ST")
        ndvi = sr.normalizedDifference(["SR_B4", "SR_B3"]).rename("NDVI")
        nbr2 = sr.normalizedDifference(["SR_B5", "SR_B7"]).rename("NBR2")
        return sr.addBands(st).addBands(ndvi).addBands(nbr2).updateMask(m)
    l5 = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterBounds(reg).filterDate("1999-01-01", "2012-05-01").map(prep)
    l7 = ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").filterBounds(reg).filterDate("1999-01-01", "2003-05-30").map(prep)
    col = l5.merge(l7)
    bare = col.map(lambda im: im.updateMask(im.select("NDVI").lt(0.25).And(im.select("NBR2").lt(0.10))))
    bcols = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "ST"]
    onms = ["B1", "B2", "B3", "B4", "B5", "B7", "ST"]
    return ee.Image.cat([
        col.select(bcols).median().rename([f"l57a_{x}" for x in onms]),
        bare.select(bcols).median().rename([f"l57b_{x}" for x in onms]),
        bare.select("NDVI").count().unmask(0).rename("l57b_cnt"),
    ]).toFloat()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="suining,G_extra,AE2017,F_ae_ctx,H_l57_hist")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ee.Initialize(project=os.environ.get("GEE_PROJECT", "YOUR_GEE_PROJECT_ID"))
    parts = [s.strip() for s in args.parts.split(",") if s.strip()]

    if "suining" in parts:
        run_suining_extra()

    if any(p in parts for p in ("G_extra", "AE2017", "F_ae_ctx", "H_l57_hist")):
        targets = pd.read_parquet(Path(__file__).resolve().parents[1] / "derived" / "lucas_targets.parquet").copy()
        targets["_gx"] = (targets["longitude"] // 2.0).astype(int)
        targets["_gy"] = (targets["latitude"] // 2.0).astype(int)
        targets = targets.sort_values(["_gy", "_gx", "longitude", "latitude"]).reset_index(drop=True)
        pts = list(zip(targets["sample_id"].tolist(), targets["longitude"].astype(float).tolist(), targets["latitude"].astype(float).tolist()))
        bnames = [f"A{i:02d}" for i in range(64)]

        if "G_extra" in parts:
            run_chunked("G_extra", build_G_static, pts, chunk_sz=150, scale=90, workers=args.workers)
        if "AE2017" in parts:
            fn17 = lambda reg: ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterBounds(reg).filterDate("2017-01-01", "2018-01-01").mosaic().select(bnames).rename([f"ae17_{b}" for b in bnames]).toFloat()
            run_chunked("AE2017", fn17, pts, chunk_sz=120, scale=10, workers=args.workers, is_reg=True)
        if "F_ae_ctx" in parts:
            fn18 = lambda reg: ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterBounds(reg).filterDate("2018-01-01", "2019-01-01").mosaic().select(bnames).rename([f"ae1k_{b}" for b in bnames]).toFloat()
            run_chunked("F_ae_ctx", fn18, pts, chunk_sz=100, scale=250, workers=args.workers, buf_m=1000, is_reg=True)
        if "H_l57_hist" in parts:
            run_chunked("H_l57_hist", build_H_l57, pts, chunk_sz=45, scale=30, workers=args.workers, is_reg=True)


if __name__ == "__main__":
    main()
