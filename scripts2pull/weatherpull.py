import xarray as xr
import pandas as pd
from numpy import exp
from dask.diagnostics import ProgressBar

def open_database(which: str, ymin: int, ymax: int, points):

    if which == "hourly": URL = "https://data.earthdatahub.destine.eu/era5/era5-land-v0.zarr"
    elif which == "daily": URL = "https://data.earthdatahub.destine.eu/era5/era5-land-daily-utc-v1.zarr"
    else: raise ValueError("This dataset is not included :(")
    data = xr.open_dataset(URL,
        storage_options = {"client_kwargs": {"trust_env": True}},
        chunks = {},
        engine = "zarr"
    )
    if which == "hourly": data = data.t2m
    else: data = data[["ssrd","t2m","d2m","tp","swvl1","swvl2"]]
    data = data.sel(valid_time = slice(str(ymin),str(ymax)))
    try:
        data = data.sel(
                latitude=xr.DataArray(points.centroid_lat, dims="points"),
                longitude=xr.DataArray(points.centroid_lon, dims="points"),
                method="nearest"
            )
    except: raise ValueError("Coordinates are not as expected.")
    data = data.assign_coords(field_id=("points", points.field_id))
    data = data.swap_dims({"points": "field_id"}).drop_vars("points")

    return data

def calc_vpd(daily: xr.Dataset):

    t2m = daily.t2m - 273.15
    d2m = daily.d2m - 273.15
    es = 0.6108 * exp((17.27*t2m)/(t2m+237.3))
    ea = 0.6108 * exp((17.27*d2m)/(d2m+237.3))
    return es - ea

def export_month(data: xr.Dataset, path: str, y: int, m: int):

    data = data.unify_chunks()
    data = data.to_dask_dataframe()
    try:
        with ProgressBar():
            data.to_parquet(f"{path}/{y}/{m:02d}")
        return True
    except Exception as e:
        with open(f"{path}/missing.txt","a") as f:
            f.write(f"{path}/{y}/{m:02d} : {repr(e)}.\n")
        return False

miny = 2002
maxy = 2016
fields = pd.read_parquet("smoketest/fields_with_soil_tabular.parquet")
mapped = pd.read_parquet("smoketest/field2tif_map.parquet")
fields = fields[fields.field_id.isin(mapped.field_id)]
print(fields)
fields = fields[["field_id", "centroid_lat", "centroid_lon"]]
fields["centroid_lon"] = fields["centroid_lon"] % 360
path = "smoketest/weather_data"

era5_daily = open_database(
    which="daily",
    ymin=miny, ymax=maxy,
    points=fields,
)
era5_hourly = open_database(
    which="hourly",
    ymin=miny, ymax=maxy,
    points=fields
)

print(f"Connected to databases, writing in {path}.")

for y in range(miny, maxy + 1):
    for m in range(1,13):

        daily = era5_daily.sel(valid_time=f"{y}/{m:02d}")
        hourly = era5_hourly.sel(valid_time=f"{y}/{m:02d}")

        tmax = hourly.resample(valid_time = "1D").max()
        tmax = tmax - 273.15
        vpd = calc_vpd(daily)

        data = xr.Dataset(
            data_vars = {
                "ssrd": (daily.ssrd * 1e-6).astype("float16"),
                "t2m": (daily.t2m - 273.15).astype("float16"),
                "tp": (daily.tp * 1e3).astype("float16"),
                "swv": ((daily.swvl1 + daily.swvl2)/2).astype("float16"),
                "vpd": vpd.astype("float16"),
                "tmax": tmax.astype("float16")
            }
        )

        if export_month(data=data, path=path, y=y, m=m):
            print(f"Succesfully exported {y}-{m:02d}")
        else: print(f"Failed to export {y}-{m:02d}")
