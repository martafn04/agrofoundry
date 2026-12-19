import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (DataLoader, Dataset, random_split) 
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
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


class LIFSpikeBlock(nn.Module):
    """
    LIF block, made of Leaky-Integrate-and-Fire neurons.
    Used to implement Spiking NNs for extreme climate events.
    """

    def __init__(self,
        d_model: int, # number of neurons
        beta: float = 0.85,
        threshold: float = 1.0, # activation threshold
        surrogate_scale: float = 4.0):

        super().__init__()
        self.beta = beta
        self.threshold = threshold
        self.surrogate_scale = surrogate_scale

        self.in_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # consider x in shape (Batch, Time, Dimension)
        B,T,D = x.shape
        inp = self.in_proj(x)
        mem = torch.zeros(B,D, device=x.device, dtype=x.dtype)
        spikes = []

        for t in range(T):
            # with sigmoid for backprop
            mem = self.beta * mem + inp[:,t,:] # update all batches, all dims
            spike = torch.sigmoid(self.surrogate_scale * (mem - self.threshold))
            mem = mem - spike * self.threshold
            spikes.append(spike)

        spikes = torch.stack(spikes, dim=1) # dim 1 is T
        return self.norm(x + self.out_proj(spikes))

class WeatherMaskedEncoder(nn.Module):
    """
    Encoder for weather series, with extreme climate events branch
    masking -> proj + pos_emb -> LIF and Transformer -> pooled + recon
    """

    def __init__(self,
        in_features: int,
        d_model: int = 256,
        max_len: int = 364, # a year: we can shorten it
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        beta: float = 0.85,
        threshold: float = 1.0,
        surrogate_scale: float = 4.0,
        channels: int = 26):

        super().__init__()
        self.in_features = in_features
        self.d_model = d_model

        self.mask_token = nn.Parameter(torch.zeros(1,1,in_features))
        nn.init.normal_(self.mask_token, std = 0.02)

        self.in_proj = nn.Linear(in_features, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        ## extreme climate events branch
        self.lif_block = LIFSpikeBlock(d_model = d_model,
            beta = beta,
            threshold = threshold,
            surrogate_scale = surrogate_scale)
        # regular processing
        encoder = nn.TransformerEncoderLayer(d_model = d_model,
            nhead = nhead,
            dim_feedforward = d_model * nhead,
            dropout = dropout,
            activation = "gelu",
            batch_first = True,
            norm_first = True)
        self.transformer = nn.TransformerEncoder(encoder, num_layers = num_layers)
        
        self.out_proj = nn.Linear(2 * d_model, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.temporal_pool = nn.AdaptiveAvgPool1d(channels)
        self.recon_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, in_features))

    def forward(self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # consider x in shape (Batch, Time, Dimension)
        B,T,_ = x.shape

        if mask is not None:
            # expand the mask over time or dims if needed
            expanded = mask.unsqueeze(-1).expand_as(x) if mask.dim() == 2 else mask
            x_masked = torch.where(expanded, self.mask_token.expand(B,T,-1), x)
        else: x_masked = x

        pos = torch.arange(T, device = x.device).unsqueeze(0).expand(B,T)
        h = self.in_proj(x_masked) + self.pos_emb(pos)
        h = self.dropout(self.in_norm(h))
        h_lif = self.lif_block(h)
        h_trans = self.transformer(h, src_key_padding_mask = src_key_padding_mask)
        h = self.out_proj(torch.cat([h_lif, h_trans], dim = -1))
        seq_out = self.out_norm(h)
        seq_weather = self.temporal_pool(seq_out.transpose(1,2)).transpose(1,2)

        if src_key_padding_mask is not None:
            valid = (~src_key_padding_mask).unsqueeze(-1).float()
            pooled = (seq_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            pooled = seq_out.mean(dim=1)

        recon = self.recon_head(seq_out)
        return {"seq_out": seq_out,  # (B, T, d_model)
            "pooled": pooled,    # (B, d_model)
            "recon": recon,
            "seq_weather": seq_weather,
            "skip_weather": pooled}      # (B, T, in_features)

    def forward_yield(self, x, pad_mask=None):

        out = self.forward(x,src_key_padding_mask=pad_mask)
        return out["seq_weather"], out["skip_weather"]

class WeatherDataset(Dataset):

    def __init__(self,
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