#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Grab the 20 missing LUCAS points from E_s2_my (chunk 41 OOM) in mini-chunks of 4 pts with tileScale=8."""
from __future__ import annotations


import os
import importlib.util
import time
from pathlib import Path

import ee
import pandas as pd

CACHE_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache"))
WORK_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    ee.Initialize(project=os.environ.get("GEE_PROJECT", "YOUR_GEE_PROJECT_ID"))
    sp = importlib.util.spec_from_file_location("m01d", str(WORK_DIR / "code" / "01d_gee_fast_interactive.py"))
    m01d = importlib.util.module_from_spec(sp); sp.loader.exec_module(m01d)

    targets = pd.read_parquet(WORK_DIR / "derived" / "lucas_targets.parquet")
    e_path = CACHE_DIR / "lucas_gee_E_s2_my.parquet"
    df_e = pd.read_parquet(e_path)
    missing = targets[~targets["sample_id"].isin(set(df_e["sample_id"]))].reset_index(drop=True)
    print(f"Missing E_s2_my points: {len(missing)}")
    if len(missing) == 0:
        return

    new_recs = []
    for i in range(0, len(missing), 4):
        sub = missing.iloc[i : i + 4]
        fc = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([round(float(r.longitude), 6), round(float(r.latitude), 6)]), {"sample_id": r.sample_id})
            for r in sub.itertuples()
        ])
        for att in range(4):
            try:
                im = m01d.build_E_s2(fc.geometry().bounds().buffer(500))
                res = im.reduceRegions(fc, ee.Reducer.first(), scale=20, tileScale=8).getInfo()
                new_recs.extend([f["properties"] for f in res["features"]])
                print(f"  mini {i//4+1}: ok ({len(sub)} pts)")
                break
            except Exception as ex:
                print(f"  mini {i//4+1} att {att+1} err: {str(ex)[:100]}")
                time.sleep(3)
    if new_recs:
        out = pd.concat([df_e, pd.DataFrame(new_recs)], ignore_index=True).drop_duplicates("sample_id")
        out.to_parquet(e_path, index=False)
        print(f"Updated {e_path.name}: {out.shape}")


if __name__ == "__main__":
    main()
