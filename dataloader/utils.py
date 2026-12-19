from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import torch
from torch.utils.data import (DataLoader, Dataset, random_split) 
import os
from model.WeatherEncoder import (SoilStaticEncoder, WeatherMaskedEncoder, WeatherSoilSelfSupervised)
from tqdm.auto import tqdm

WEATHER_COLS = ["ssrd", "t2m", "tp", "swv", "vpd", "tmax"]
DROP_SOIL_COLS = {'patch_id', 'field_id', 'centroid_lat', 'centroid_lon', 'area_ha',
       'perimeter_m', 'ftw_score', 'field_lon_min', 'field_lat_min',
       'field_lon_max', 'field_lat_max','wc_tempcrop_frac', 'wc_valid_pixels', "__null_dask_index__"}
if torch.cuda.is_available(): DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available(): DEVICE = torch.device("mps")
else: DEVICE = torch.device("cpu")
PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHECKPOINTS = os.path.join(PATH, "encoders/checkpoints")
os.makedirs(CHECKPOINTS, exist_ok=True)

class SoilWeatherDataset(Dataset):

    def __init__(self,
        soil_path: str,
        weather_path: str,
        max_len: int = 364):

        super().__init__()
        self.max_len = max_len
        # self.weather_by_field: dict[str, np.ndarray] = {}

        s = pd.read_parquet(soil_path, engine="pyarrow")
        self.field_ids = s.field_id.tolist()
        field_id_set = set(self.field_ids)
        years = sorted(
            os.path.join(weather_path, y)
            for y in os.listdir(weather_path)
            if os.path.isdir(os.path.join(weather_path, y)))

        w_cols = ["field_id", "valid_time", *WEATHER_COLS]

        self.paths = {}
        self.offsets = {}
        self.valid_times = {}

        preproc_dir = os.path.join(CHECKPOINTS, "preproc")
        os.makedirs(preproc_dir, exist_ok=True)

        for y in tqdm(years, desc="Preprocessing weather", unit="year"):

            year = os.path.basename(y)
            val_path = os.path.join(preproc_dir, f"{year}_values.npy")
            offset_path = os.path.join(preproc_dir, f"{year}_offsets.npy")
            times_path = os.path.join(preproc_dir, f"{year}_times.npy")

            w = pd.read_parquet(y, columns=w_cols, engine="pyarrow")
            w = w[w.field_id.isin(field_id_set)]
            if w.empty: del w; continue
            w.valid_time = pd.to_datetime(w.valid_time)
            w = w.sort_values(["field_id", "valid_time"])
            fids = w["field_id"].to_numpy()
            vals = w[WEATHER_COLS].to_numpy(dtype=np.float16)
            times = w["valid_time"].to_numpy(dtype="datetime64[ns]")
            # here we identify when the field changes without .groupby
            change_idx = np.flatnonzero(fids[1:] != fids[:-1]) + 1
            starts = np.concatenate(([0], change_idx))
            ends = np.concatenate((change_idx, [len(fids)]))
            lengths = dict(zip(fids[starts], ends - starts)) if len(fids) else {}
            counts = np.array([lengths.get(fid, 0) for fid in self.field_ids],dtype=np.int64)
            offsets = np.concatenate(([0], np.cumsum(counts)))

            order = {fid: i for i, fid in enumerate(self.field_ids)}

            if len(fids):
                group_order = sorted(range(len(starts)),key=lambda i: order[fids[starts[i]]])
                row_order = np.concatenate([np.arange(starts[i], ends[i]) for i in group_order])

                vals = vals[row_order]
                times = times[row_order]

            # Salva array contigui, compatibili con mmap
            np.save(val_path, vals)
            np.save(offset_path, offsets)
            np.save(times_path, times)

            self.paths[year] = val_path
            self.offsets[year] = offset_path
            self.valid_times[year] = times_path

            print(f"{year} processed.")

        self.weather_arrays = {year: np.load(path, mmap_mode="r") for year, path in self.paths.items()}
        self.offset_arrays = {year: np.load(path) for year, path in self.offsets.items()}        

        s_cols = [c for c in s.select_dtypes(include=[np.number]).columns if c not in DROP_SOIL_COLS]
        self.s_raw = s[s_cols].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.field_ids)

    def __getitem__(self, idx):

        # Sceglie casualmente un anno
        year = np.random.choice(list(self.paths))
        offsets = self.offset_arrays[year]

        start = int(offsets[idx])
        end = int(offsets[idx + 1])
        n = end - start

        out = np.zeros((self.max_len, len(WEATHER_COLS)),dtype=np.float32)
        pad_mask = np.ones(self.max_len, dtype=bool)

        if n > 0:

            if n > self.max_len:
                start += np.random.randint(0, n - self.max_len + 1)

            end = min(start + self.max_len, end)
            raw = np.asarray(self.weather_arrays[year][start:end],dtype=np.float32)
            norm = (raw - self.w_means) / self.w_stds
            norm = np.nan_to_num(norm,nan=0.0,posinf=0.0,neginf=0.0)
            T = len(norm)

            out[:T] = norm
            pad_mask[:T] = False

        soil = (self.s_raw[idx] - self.s_means) / self.s_stds
        soil = np.nan_to_num(soil,nan=0.0,posinf=0.0,neginf=0.0).astype(np.float32)

        return {"norm_seq": torch.from_numpy(out),
            "pad_mask": torch.from_numpy(pad_mask),
            "norm_soil": torch.from_numpy(soil)}        

    def compute_weather_stats(self, train_indices):

        n_features = len(WEATHER_COLS)
        count = np.zeros(n_features, dtype=np.int64)
        total = np.zeros(n_features, dtype=np.float64)
        total_sq = np.zeros(n_features, dtype=np.float64)

        for year in sorted(self.paths):

            values = np.load(self.paths[year],mmap_mode="r")
            offsets = np.load(self.offsets[year])

            for idx in tqdm(train_indices,desc=f"Weather stats {year}",unit="field",leave=False):

                idx = int(idx)
                start = int(offsets[idx])
                end = int(offsets[idx + 1])
                if start == end: continue
                # reading for one field
                x = np.asarray(values[start:end],dtype=np.float64)
                valid = np.isfinite(x)
                clean = np.where(valid, x, 0.0)

                count += valid.sum(axis=0)
                total += clean.sum(axis=0)
                total_sq += np.square(clean).sum(axis=0)

            print(f"Statistics computed for {year}")
# to remove !!!!!
        if np.any(count == 0):
            zero_cols = [WEATHER_COLS[i] for i in np.flatnonzero(count == 0)]
            raise ValueError(
                f"Zero valid observations for {zero_cols} across years"
                f" {sorted(self.paths)} (counts={count.tolist()})"
            )

        if np.any(count == 0): raise ValueError("Some weather features have no valid observations")

        self.w_means = (total / count).astype(np.float32)
        variance = total_sq / count - (total / count) ** 2
        self.w_stds = np.sqrt(np.maximum(variance, 0.0)).astype(np.float32)
        self.w_stds = np.where(self.w_stds < 1e-6,1.0,self.w_stds)
        print("Weather normalization computed.")

    def compute_soil_stats(self, train_indices):

        s_train = self.s_raw[train_indices]
        self.s_means = np.nanmean(s_train, axis=0)
        self.s_stds = np.nanstd(s_train, axis=0)
        self.s_means = np.nan_to_num(self.s_means, nan=0.0)
        self.s_stds = np.where(self.s_stds < 1e-6,1.0,self.s_stds)
        

    
def random_mask(pad_mask: torch.Tensor,
    mask_ratio: float = 0.25) -> torch.Tensor:
    """
    Random boolean mask (B,T) over non-padded positions
    """
    B,T = pad_mask.shape
    rand = torch.rand(B,T,device=pad_mask.device)
    valid = ~pad_mask
    return (rand < mask_ratio) & valid

def loader_kwargs(batch_size, device = DEVICE):

    is_cuda = device.type == "cuda"
    workers = min(4, os.cpu_count() or 2) if is_cuda else 0
    loader_kwargs = {"batch_size": batch_size, "num_workers": workers, "pin_memory": is_cuda}
    if workers > 0: loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})

    return loader_kwargs