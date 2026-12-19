"""Download Copernicus model surface chlorophyll-a (GLOBAL_MULTIYEAR_BGC_001_029, monthly) on a 3-degree
ocean grid for March and September 2024, for the poster maps. Land points are skipped using Natural Earth."""
import json
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "map_grid_3deg.csv"
LAYER = "GLOBAL_MULTIYEAR_BGC_001_029/cmems_mod_glo_bgc_my_0.25deg_P1M-m_202406/chl"
MONTHS = ["2024-03", "2024-09"]
STEP = 3.0


def land_paths():
    g = json.loads((ROOT / "data" / "basemap" / "ne_110m_land.geojson").read_text(encoding="utf-8"))
    paths = []
    for f in g["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            paths.append(MPath(np.array(poly[0])))
    return paths


def url(lat, lon, month):
    deg = 180 / 16
    col, row = int((lon + 180) // deg), int((90 - lat) // deg)
    i = int(((lon + 180) - col * deg) / deg * 256)
    j = int(((90 - lat) - row * deg) / deg * 256)
    return ("https://wmts.marine.copernicus.eu/teroWmts?SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetFeatureInfo"
            f"&LAYER={LAYER}&TILEMATRIXSET=EPSG:4326&TILEMATRIX=4&TILEROW={row}&TILECOL={col}&I={i}&J={j}"
            f"&INFOFORMAT=application/json&TIME={month}-01T00:00:00Z")


def fetch(job):
    month, lat, lon = job
    for attempt in range(10):
        try:
            with urllib.request.urlopen(url(lat, lon, month), timeout=60) as r:
                v = json.loads(r.read())["features"][0]["properties"].get("value")
                return month, lat, lon, v
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return month, lat, lon, None
            time.sleep(3 + 3 * attempt)
        except Exception:
            time.sleep(3 + 3 * attempt)
    return month, lat, lon, "FAILED"


def main():
    paths = land_paths()
    lats = np.arange(-90 + STEP / 2, 90, STEP)
    lons = np.arange(-180 + STEP / 2, 180, STEP)
    pts = [(la, lo) for la in lats for lo in lons
           if la > -78 and not any(p.contains_point((lo, la)) for p in paths)]
    jobs = [(m, la, lo) for m in MONTHS for la, lo in pts]
    print(f"{len(pts)} ocean points x {len(MONTHS)} months = {len(jobs)} requests", flush=True)
    t0, rows = time.time(), []
    with ThreadPoolExecutor(8) as ex:
        for k, res in enumerate(ex.map(fetch, jobs), 1):
            rows.append(res)
            if k % 500 == 0:
                print(f"{k}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    failed = sum(r[3] == "FAILED" for r in rows)
    with OUT.open("w", encoding="utf-8") as f:
        f.write("month,lat,lon,chl\n")
        for m, la, lo, v in rows:
            if v is not None and v != "FAILED":
                f.write(f"{m},{la},{lo},{v}\n")
    print(f"done: {sum(isinstance(r[3], float) for r in rows)} values, failed={failed}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
