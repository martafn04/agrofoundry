import numpy as np
import torch
import os
import pandas as pd
from model2.utils import SoilWeatherDataset
from torch.utils.data import (DataLoader, Dataset, random_split) 
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm


class BigDataset(Dataset):

    def __init__(self,
        soil_path: str,
        weather_path: str,
        satelllite_path: str,
        yield_path: str,
        target_year: str = None):

        super().__init__()

        self.sw_data = SoilWeatherDataset(soil_path=soil_path,
            weather_path=weather_path)
        self.sat_data = TIFDataset(soil_path=soil_path,
            tif_dir=satelllite_path)
        
        yield_df = pd.read_parquet(yield_path)
        if "year" in yield_df.columns and target_year is not None:
            yield_df = yield_df[yield_df["year"] == target_year]

        self.yield_by_patch = (yield_df.groupby("soil_grid_patch_id")["yield_tha"].mean().to_dict())     

    def __len__(self) -> int:
        return len(self.sat_data)

    def compute_stats(self, train_indices):
        self.sw_data.compute_soil_stats(train_indices)
        self.sw_data.compute_weather_stats(train_indices)
        self.sat_data.compute_stats(train_indices)

        self.w_means = self.sw_data.w_means
        self.w_stds = self.sw_data.w_stds
        self.soil_means = self.sw_data.s_means
        self.soil_stds = self.sw_data.s_stds

        self.s2_means = self.sat_data.s2_mean
        self.s2_stds = self.sat_data.s2_std
        self.s2_means = self.sat_data.s2_mean
        self.s2_stds = self.sat_data.s2_std

    def __getitem__(self, idx):

        sw = self.sw_data[idx]
        weather = {"norm_seq": sw["norm_seq"],
            "pad_mask": sw["pad_mask"]}
        satellite = self.sat_data[idx]
        patch_id = satellite.pop("patch_id")
        yiel = self.yield_data[self.yield_data.soil_grid_patch_id == patch_id][["year", "yield_tha"]]

        patch_id = satellite.pop("patch_id")
        y_val = self.yield_by_patch.get(patch_id, float("nan"))
        target_y = torch.tensor(float(y_val), dtype=torch.float32)   

        return {
            "weather": weather,
            "soil": sw["norm_soil"],
            "target_gdhy": target_y,
            "satellite": satellite,
        }

def field2tif_map(
        soil_path: str,
        tif_dir: str,
        save_path: str) -> pd.DataFrame:

    if os.path.exists(save_path): return pd.read_parquet(save_path)
    fields = pd.read_parquet(soil_path)
    lon_min, lon_max = fields["field_lon_min"].to_numpy(), fields["field_lon_max"].to_numpy()
    lat_min, lat_max = fields["field_lat_min"].to_numpy(), fields["field_lat_max"].to_numpy()
    fids = fields["field_id"].to_numpy()
    pids = fields["patch_id"].to_numpy()
    # making corners of a field
    corners_lon = np.concatenate([lon_min, lon_max, lon_min, lon_max])
    corners_lat = np.concatenate([lat_min, lat_min, lat_max, lat_max])
    n_fields = len(fields)

    projected_cache = {}
    field_to_tifs = {fid: [] for fid in fids}
    tif_paths = sorted(Path(tif_dir).glob("*.tif"))

    for path in tif_paths:
        with rasterio.open(path) as src: crs_key = str(src.crs)

        if crs_key not in projected_cache:
            xs_c, ys_c = transform("EPSG:4326", src.crs, corners_lon, corners_lat)
            xs_c = np.asarray(xs_c).reshape(4, n_fields)
            ys_c = np.asarray(ys_c).reshape(4, n_fields)
            # bounding boxes
            fx_min = xs_c.min(axis=0)
            fx_max = xs_c.max(axis=0)
            fy_min = ys_c.min(axis=0)
            fy_max = ys_c.max(axis=0)
            projected_cache[crs_key] = (fx_min, fx_max, fy_min, fy_max)

        fx_min, fx_max, fy_min, fy_max = projected_cache[crs_key]
        b = src.bounds
        # looking for intersections
        intersects = ((fx_min <= b.right) & (fx_max >= b.left)
                & (fy_min <= b.top) & (fy_max >= b.bottom))
        for fid in fids[intersects]:
            field_to_tifs[fid].append(path.name)

    # only fields with at least a tif
    matched_field_to_tifs = [{"field_id":fid, "patch_id":pid, "tifs": tifs}
        for pid, (fid, tifs) in zip(pids, field_to_tifs.items()) if len(tifs) > 0]
    df = pd.DataFrame(matched_field_to_tifs)
    df.to_parquet(save_path, index=False)
    return df    
    

class TIFDataset(Dataset):
    """
    lazy dataset for s1 and s2 in separated files
    with field: [list of tifs], returns
    - s2: (26, 10, H, W) float32
    - s1: (26, 2, H, W) float32
    - s2_valid_step: (26,) bool
    """
    def __init__(self,
        soil_path: str,
        tif_dir: str,
        map_save_path: str = "smoketest/field2tif_map.parquet",
        s2_dir: Optional[Union[str, Path]] = None,
        s1_dir: Optional[Union[str, Path]] = None,
        s2_bands: int = 10,
        s1_bands: int = 2,
        timesteps: int = 26,
        patch_size: Tuple[int, int] = (128, 128),
        s2_memmap_path: Optional[Union[str, Path]] = None,
        s1_memmap_path: Optional[Union[str, Path]] = None,
        num_memmap_samples: Optional[int] = None,) -> None:
        
        super().__init__()
        self.s2_dir = Path(s2_dir) if s2_dir is not None else Path(tif_dir)
        self.s1_dir = Path(s1_dir) if s1_dir is not None else self.s2_dir
        self.s2_bands = s2_bands
        self.s1_bands = s1_bands
        self.timesteps = timesteps
        self.patch_size = patch_size

        self.s2_mean: Optional[np.ndarray] = None
        self.s2_std: Optional[np.ndarray] = None
        self.s1_mean: Optional[np.ndarray] = None
        self.s1_std: Optional[np.ndarray] = None

        map_df = field2tif_map(soil_path, tif_dir, map_save_path)
        self.field_ids = map_df["field_id"].tolist()
        self.patch_ids = map_df["patch_id"].tolist()
        self.tifs_list = [list(x) for x in map_df["tifs"].tolist()]

        s_df = pd.read_parquet(soil_path).set_index("field_id")
        self.centers = {}
        for fid in self.field_ids:
            if fid in s_df.index:
                r = s_df.loc[fid]
                lon_c = 0.5 * (float(r["field_lon_min"]) + float(r["field_lon_max"]))
                lat_c = 0.5 * (float(r["field_lat_min"]) + float(r["field_lat_max"]))
                self.centers[fid] = (lon_c, lat_c)

        self.s2_memmap = None
        self.s1_memmap = None
        if s2_memmap_path is not None and num_memmap_samples is not None:
            self.s2_memmap = np.memmap(s2_memmap_path,mode="r",dtype=np.float32,
                shape=(num_memmap_samples, timesteps, s2_bands, patch_size[0], patch_size[1]),)
        if s1_memmap_path is not None and num_memmap_samples is not None:
            self.s1_memmap = np.memmap(s1_memmap_path,mode="r",dtype=np.float32,
                shape=(num_memmap_samples, timesteps, s1_bands, patch_size[0], patch_size[1]),)

    def __len__(self) -> int:
        if self.s2_memmap is not None: return int(self.s2_memmap.shape[0])
        return len(self.field_ids)

    def _read_window(self, path: Path, expected_bands: int, lon_lat) -> np.ndarray:
        win_h, win_w = self.patch_size
        with rasterio.open(path) as src:
            row_c, col_c = src.height // 2, src.width // 2
            if lon_lat is not None and src.crs is not None:
                xs, ys = transform("EPSG:4326", src.crs, [lon_lat[0]], [lon_lat[1]])
                r_idx, c_idx = src.index(float(xs[0]), float(ys[0]))
                row_c, col_c = int(r_idx), int(c_idx)

            r0 = max(0, min(row_c - win_h // 2, max(0, src.height - win_h)))
            c0 = max(0, min(col_c - win_w // 2, max(0, src.width - win_w)))
            h = min(win_h, src.height - r0)
            w = min(win_w, src.width - c0)
            raw = src.read(window=Window(col_off=c0, row_off=r0, width=w, height=h)).astype(np.float32)

        out = np.zeros((self.timesteps, expected_bands, win_h, win_w), dtype=np.float32)
        if raw.shape[0] >= self.timesteps * expected_bands:
            out[:, :, :h, :w] = raw[: self.timesteps * expected_bands].reshape(
                self.timesteps, expected_bands, h, w)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _get_raw(self, idx: int):
        if self.s2_memmap is not None:
            s2_raw = np.asarray(self.s2_memmap[idx], dtype=np.float32)
            s1_raw = (np.asarray(self.s1_memmap[idx], dtype=np.float32)
                if self.s1_memmap is not None
                else np.zeros((self.timesteps, self.s1_bands, *self.patch_size), dtype=np.float32))
            s2_valid_step = np.abs(s2_raw).sum(axis=(1, 2, 3)) > 0
            return s2_raw, s1_raw, s2_valid_step

        fid = self.field_ids[idx]
        tif_name = self.tifs_list[idx][0]
        s2_path = self.s2_dir / tif_name
        s1_path = self.s1_dir / tif_name.replace("S2", "S1").replace("s2", "s1")
        if not s1_path.exists():
            s1_path = self.s1_dir / tif_name

        lon_lat = self.centers.get(fid)
        s2_raw = self._read_window(s2_path, self.s2_bands, lon_lat)
        s2_valid_step = (np.abs(s2_raw).sum(axis=1) > 0).mean(axis=(1, 2)) > 0.01

        if s1_path.exists():
            s1_raw = self._read_window(s1_path, self.s1_bands, lon_lat)
        else:
            s1_raw = np.zeros((self.timesteps, self.s1_bands, *self.patch_size), dtype=np.float32)

        return s2_raw, s1_raw, s2_valid_step

    def compute_stats(self, train_indices: Sequence[int]) -> None:
        s2_count = np.zeros(self.s2_bands, dtype=np.int64)
        s2_sum = np.zeros(self.s2_bands, dtype=np.float64)
        s2_sq = np.zeros(self.s2_bands, dtype=np.float64)

        s1_count = np.zeros(self.s1_bands, dtype=np.int64)
        s1_sum = np.zeros(self.s1_bands, dtype=np.float64)
        s1_sq = np.zeros(self.s1_bands, dtype=np.float64)

        for idx in tqdm(train_indices, desc="Computing TIF stats", unit="field", leave=False):
            s2_raw, s1_raw, _ = self._get_raw(int(idx))

            v2 = np.moveaxis(s2_raw, 1, -1).reshape(-1, self.s2_bands).astype(np.float64)
            m2 = np.any(v2 != 0.0, axis=1) & np.all(np.isfinite(v2), axis=1)
            if np.any(m2):
                x2 = v2[m2]
                s2_count += x2.shape[0]
                s2_sum += x2.sum(axis=0)
                s2_sq += np.square(x2).sum(axis=0)

            v1 = np.moveaxis(s1_raw, 1, -1).reshape(-1, self.s1_bands).astype(np.float64)
            m1 = np.all(np.isfinite(v1), axis=1)
            if np.any(m1):
                x1 = v1[m1]
                s1_count += x1.shape[0]
                s1_sum += x1.sum(axis=0)
                s1_sq += np.square(x1).sum(axis=0)

        self.s2_mean = (s2_sum / np.maximum(s2_count, 1)).astype(np.float32).reshape(1, self.s2_bands, 1, 1)
        var2 = np.maximum(s2_sq / np.maximum(s2_count, 1) - self.s2_mean.reshape(-1) ** 2, 0.0)
        self.s2_std = np.where(np.sqrt(var2) < 1e-6, 1.0, np.sqrt(var2)).astype(np.float32).reshape(1, self.s2_bands, 1, 1)

        if np.any(s1_count > 0):
            self.s1_mean = (s1_sum / s1_count).astype(np.float32).reshape(1, self.s1_bands, 1, 1)
            var1 = np.maximum(s1_sq / s1_count - self.s1_mean.reshape(-1) ** 2, 0.0)
            self.s1_std = np.where(np.sqrt(var1) < 1e-6, 1.0, np.sqrt(var1)).astype(np.float32).reshape(1, self.s1_bands, 1, 1)
        else:
            self.s1_mean = np.zeros((1, self.s1_bands, 1, 1), dtype=np.float32)
            self.s1_std = np.ones((1, self.s1_bands, 1, 1), dtype=np.float32)

    def __getitem__(self, idx: int):
        s2_raw, s1_raw, s2_valid_step = self._get_raw(idx)

        if self.s2_mean is not None and self.s2_std is not None:
            has_val = np.abs(s2_raw).sum(axis=1, keepdims=True) > 0
            s2 = np.where(has_val, (s2_raw - self.s2_mean) / (self.s2_std + 1e-6), 0.0).astype(np.float32)
        else: s2 = s2_raw

        if self.s1_mean is not None and self.s1_std is not None:
            s1 = ((s1_raw - self.s1_mean) / (self.s1_std + 1e-6)).astype(np.float32)
        else: s1 = s1_raw

        return {"s2": torch.from_numpy(s2),
            "s1": torch.from_numpy(s1),
            "s2_valid_step": torch.from_numpy(s2_valid_step),
            "patch_id": self.patch_ids[idx]}