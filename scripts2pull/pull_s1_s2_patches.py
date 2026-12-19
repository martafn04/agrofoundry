"""
AgroFoundry - pull Sentinel-1 + Sentinel-2 patches for a list of points.

Input : CSV with columns  id, lon, lat, year   (optional: start_month, default 1)
        e.g. the soil-data locations, so every patch has a matching soil point.
Output: per point, two GeoTIFFs in Google Drive (folder DRIVE_FOLDER):
          s2_<id>_<year>.tif  -> 120 bands = 12 monthly composites x 10 S2 bands, uint16
          s1_<id>_<year>.tif  ->  24 bands = 12 monthly composites x VV,VH (dB), float32
        plus a local index.csv (id, lon, lat, year, epsg, s2_file, s1_file).

Patch: 128 x 128 px at 10 m (1.28 x 1.28 km), centred on the point, in the local UTM zone.
Band order in the file: m01_B2, m01_B3, ..., m01_B12, m02_B2, ...  -> reshape to (12, C, 128, 128).
Missing months (clouds / no acquisition): S2 = 0, S1 = -9999.

Notes:
- Sentinel-2 L2A in GEE is reliable from 2017 (Europe) / end of 2018 (global). Sentinel-1 from 2015.
- start_month lets you shift the 12-month window, e.g. 9 for southern-hemisphere maize
  (Sep of `year` to Aug of year+1).

Usage in Colab (create the Drive folder DRIVE_FOLDER by hand first, otherwise parallel
tasks can create several folders with the same name):
    import ee; ee.Authenticate(); ee.Initialize(project="YOUR-GEE-PROJECT")
    %run pull_s1_s2_patches.py points.csv --project YOUR-GEE-PROJECT
"""

import argparse
import csv
import math
import re

import ee

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
PATCH_PX = 128
RES = 10
CLOUD_THRESH = 0.6          # Cloud Score+ cs_cdf, higher = clearer
DRIVE_FOLDER = "agrofoundry_s1s2"
S1_NODATA = -9999


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def month_windows(year, start_month):
    out = []
    for k in range(12):
        m = (start_month - 1 + k) % 12 + 1
        y = year + (start_month - 1 + k) // 12
        start = ee.Date.fromYMD(y, m, 1)
        out.append((start, start.advance(1, "month")))
    return out


def empty_image(bands):
    """Fully masked placeholder, so a month without any acquisition still has all bands."""
    return ee.Image.constant([0] * len(bands)).rename(bands).toFloat().updateMask(0)


def monthly(col, a, b, bands):
    return ee.ImageCollection([empty_image(bands)]).merge(col.filterDate(a, b))


def s2_stack(region, windows):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
           .filterBounds(region)
           .linkCollection(cs, ["cs_cdf"])
           .map(lambda img: ee.Image(img.updateMask(img.select("cs_cdf").gte(CLOUD_THRESH))
                                        .select(S2_BANDS).toFloat()
                                        .copyProperties(img, ["system:time_start"]))))
    imgs = []
    for i, (a, b) in enumerate(windows):
        comp = (monthly(col, a, b, S2_BANDS).median()
                .select(S2_BANDS)
                .unmask(0)
                .rename([f"m{i+1:02d}_{band}" for band in S2_BANDS]))
        imgs.append(comp)
    return ee.Image.cat(imgs).toUint16()


def s1_stack(region, windows):
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(region)
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
           .select(S1_BANDS))
    # average in linear power, convert back to dB
    to_lin = lambda img: ee.Image(ee.Image(10).pow(img.divide(10)).rename(S1_BANDS).toFloat()
                                  .copyProperties(img, ["system:time_start"]))
    col = col.map(to_lin)
    imgs = []
    for i, (a, b) in enumerate(windows):
        comp = (monthly(col, a, b, S1_BANDS).mean()
                .log10().multiply(10)
                .select(S1_BANDS)
                .unmask(S1_NODATA)
                .rename([f"m{i+1:02d}_{band}" for band in S1_BANDS]))
        imgs.append(comp)
    return ee.Image.cat(imgs).toFloat()


def patch_grid(lon, lat):
    """Square 128x128 px region snapped to the 10 m UTM grid."""
    epsg = utm_epsg(lon, lat)
    x, y = ee.Geometry.Point([lon, lat]).transform(f"EPSG:{epsg}", 1).coordinates().getInfo()
    half = PATCH_PX * RES / 2
    x0 = math.floor((x - half) / RES) * RES
    y0 = math.floor((y + half) / RES) * RES          # top edge
    size = PATCH_PX * RES
    eps = 1  # 1 m inset, so rounding at the edges never adds a 129th pixel row/column
    region = ee.Geometry.Rectangle([x0 + eps, y0 - size + eps, x0 + size - eps, y0 - eps],
                                   proj=f"EPSG:{epsg}", geodesic=False)
    transform = [RES, 0, x0, 0, -RES, y0]
    return epsg, region, transform


def export(img, name, region, epsg, transform):
    task = ee.batch.Export.image.toDrive(
        image=img, description=name[:100], folder=DRIVE_FOLDER, fileNamePrefix=name,
        region=region, crs=f"EPSG:{epsg}", crsTransform=transform,
        fileFormat="GeoTIFF", maxPixels=1e9)
    task.start()
    return task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("points_csv")
    ap.add_argument("--project", required=True, help="GEE Cloud project ID")
    ap.add_argument("--index", default="index.csv")
    ap.add_argument("--only", choices=["s1", "s2"], help="export only one sensor")
    args = ap.parse_args()

    try:
        ee.Initialize(project=args.project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=args.project)

    with open(args.points_csv, newline="") as f:
        points = list(csv.DictReader(f))

    rows = []
    for p in points:
        # GEE task names only allow letters, digits, - and _
        pid = re.sub(r"[^A-Za-z0-9_-]", "_", str(p["id"]).strip())
        lon, lat, year = float(p["lon"]), float(p["lat"]), int(float(p["year"]))
        start_month = int(float(p.get("start_month") or 1))
        in_europe = -25 <= lon <= 45 and 34 <= lat <= 72
        if args.only != "s1" and year < 2017:
            print(f"[warn] {pid}: year {year} < 2017, Sentinel-2 will be mostly empty")
        elif args.only != "s1" and year < 2019 and not in_europe:
            print(f"[warn] {pid}: Sentinel-2 L2A outside Europe is sparse before end of 2018")

        epsg, region, transform = patch_grid(lon, lat)
        windows = month_windows(year, start_month)
        s2_name, s1_name = f"s2_{pid}_{year}", f"s1_{pid}_{year}"

        if args.only != "s1":
            export(s2_stack(region, windows), s2_name, region, epsg, transform)
        if args.only != "s2":
            export(s1_stack(region, windows), s1_name, region, epsg, transform)

        rows.append({"id": pid, "lon": lon, "lat": lat, "year": year, "start_month": start_month,
                     "epsg": epsg,
                     "s2_file": s2_name + ".tif" if args.only != "s1" else "",
                     "s1_file": s1_name + ".tif" if args.only != "s2" else ""})
        print(f"started {pid} ({year})")

    if not rows:
        print("No points in CSV, nothing exported.")
        return

    with open(args.index, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} points queued -> Drive/{DRIVE_FOLDER}. "
          f"Progress: https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
