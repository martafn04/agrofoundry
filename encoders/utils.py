from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import (DataLoader, Dataset, random_split) 
import os
from weatherencoder import (SoilStaticEncoder, WeatherMaskedEncoder, WeatherSoilSelfSupervised)
from tqdm.auto import tqdm

WEATHER_COLS = ["ssrd", "t2m", "tp", "swv", "vpd", "tmax"]
DROP_SOIL_COLS = {"patch_id", "field_id", "__null_dask_index__"}
if torch.cuda.is_available(): DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available(): DEVICE = torch.device("mps")
else: DEVICE = torch.device("cpu")

class SoilWeatherDataset(Dataset):

    def __init__(self,
        soil_path: str,
        weather_path: str,
        max_len: int = 150):

        super().__init__()
        self.max_len = max_len
        self.weather_by_field: dict[str, np.ndarray] = {}

        s = pd.read_parquet(soil_path)
        self.field_ids = s.field_id.tolist()
        years = [os.path.join(weather_path, y) for y in os.listdir(weather_path)
            if os.path.isdir(os.path.join(weather_path, y))]

        for y in years:
            # to float32 for further processing
            w = pd.read_parquet(y)
            w["valid_time"] = pd.to_datetime(w["valid_time"])
            w = w.sort_values(["field_id", "valid_time"])
            f16 = w.select_dtypes(include=["float16"]).columns
            w[f16] = w[f16].astype("float32")
            # get time series by grouping by field_id
            for id, series in w.groupby("field_id", sort=False):
                if id not in self.field_ids: continue # only if we have soil for them
                vals = series[WEATHER_COLS].to_numpy(dtype=np.float32)
                if id in self.weather_by_field:
                    self.weather_by_field[id] = np.concatenate((self.weather_by_field[str(id)], vals))
                else: self.weather_by_field[id] = vals
            print(f"{y} processed.")
        
        soil_cols = [c for c in s.select_dtypes(include=[np.number]).columns if c not in DROP_SOIL_COLS]
        self.soil_raw = s[soil_cols].to_numpy(dtype=np.float32)
        self.soil_means = np.nanmean(self.soil_raw, axis = 0)
        self.soil_means = np.nan_to_num(self.soil_means, nan = 0.0)
        soil_std = np.nanstd(self.soil_raw, axis = 0)
        self.soil_stds = np.where(soil_std<1e-6, 1.0, soil_std)
        soil_norm = (self.soil_raw - self.soil_means) / self.soil_stds
        self.soil_norms = np.nan_to_num(soil_norm, nan=0.0, posinf=0.0, neginf=0.0)

    def __len__(self) -> int:
        return len(self.field_ids)

    def __getitem__(self, idx: int):
        """
        Returns the normalized time series
        """
        id = self.field_ids[idx]
        raw = self.weather_by_field[id]
        norm = (raw - self.weather_means) / self.weather_stds
        norm = np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        T = min(len(norm), self.max_len)
        if len(norm) > self.max_len: # gets random windows
            start = np.random.randint(0, len(norm) - self.max_len + 1)
            norm = norm[start:start+self.max_len]
        out = np.zeros((self.max_len, len(WEATHER_COLS)), dtype=np.float32)
        out[:T] = norm[:T]

        pad_mask = np.ones(self.max_len, dtype=bool)
        pad_mask[:T] = False

        return ({"norm_seq": torch.from_numpy(out),
            "pad_mask": torch.from_numpy(pad_mask),
            "norm_soil": torch.from_numpy(self.soil_norms[idx])})

    def compute_weather_stats(self, train_indices):

        n_features = len(WEATHER_COLS)
        count = np.zeros(n_features, dtype=np.int64)
        total = np.zeros(n_features, dtype=np.float64)
        total_sq = np.zeros(n_features, dtype=np.float64)

        for idx in train_indices:

            field_id = self.field_ids[int(idx)]
            x = self.weather_by_field[field_id].astype(np.float64)
            valid = np.isfinite(x)
            count += valid.sum(axis=0)
            total += np.where(valid, x, 0).sum(axis=0)
            total_sq += np.where(valid, x**2, 0).sum(axis=0)

        if np.any(count == 0): raise ValueError("Some features have no valid observations.")

        self.weather_means = total / count
        variance = total_sq / count - self.weather_means**2
        self.weather_stds = np.sqrt(np.maximum(variance, 0))
        self.weather_stds = np.where(self.weather_stds < 1e-6,1.0,self.weather_stds)

    def compute_soil_stats(self, train_indices):

        train_soil = self.soil_raw[train_indices]
        self.soil_means = np.nanmean(train_soil, axis=0)
        self.soil_stds = np.nanstd(train_soil, axis=0)
        self.soil_means = np.nan_to_num(self.soil_means, nan=0.0)
        self.soil_stds = np.where(self.soil_stds < 1e-6,1.0,self.soil_stds)
        self.soil_norms = np.nan_to_num((self.soil_raw - self.soil_means) / self.soil_stds, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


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
    workers = 2 if is_cuda else 0
    loader_kwargs = {"batch_size": batch_size, "num_workers": workers, "pin_memory": is_cuda,}
    if workers > 0: loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})

    return loader_kwargs

def train(soil_path: str = "weather_data/fields_with_soil_tabular.parquet",
    weather_path: str = "weather_data",
    epochs: int = 3,
    batch_size: int = 8,
    max_len: int = 150,
    lr: float = 1e-3,
    mask_ratio: float = 0.25,
    contrastive_weight: float = 0.1,
    save_path: str = "checkpoints/weather_soil_ssl.pt"):

    device = DEVICE
    if os.path.exists("checkpoints/processed_dataset.pt"):
        dataset = torch.load("checkpoints/processed_dataset.pt", map_location=device, weights_only=False)
        print("Data was already there.")
    else:
        dataset = SoilWeatherDataset(soil_path=soil_path, weather_path=weather_path, max_len=max_len)
        print("Dataset: created.")
        torch.save(dataset, "checkpoints/processed_dataset.pt")
    train_ds, val_ds, test_ds = random_split(dataset, [0.6, 0.2, 0.2], generator=torch.Generator().manual_seed(42))
    torch.save(test_ds.indices, "checkpoints/test_indices.pt")
    dataset.compute_weather_stats(train_ds.indices)
    dataset.compute_soil_stats(train_ds.indices)
                                    
    print("Dataset: shipped.")
    assert len(dataset) > 0, ("No match over field id, check the keys!")
    soil_features = dataset.soil_norms.shape[1]

    batch_size = min(batch_size, len(dataset))
    kwargs = loader_kwargs(batch_size, device=DEVICE) # depending on: Mac, or server GPUs
    train_loader = DataLoader(train_ds, shuffle=True, **kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **kwargs)

    weather_enc = WeatherMaskedEncoder(in_features=len(WEATHER_COLS),max_len=max_len)
    soil_enc = SoilStaticEncoder(num_static_features=soil_features)
    model = WeatherSoilSelfSupervised(weather_encoder=weather_enc,soil_encoder=soil_enc,).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_loss = float("inf")

    for epoch in range(0,epochs):
        model.train()
        tot_loss = tot_rec = tot_con = 0.0
        steps = 0

        for e in tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{epochs}"):

            weather = e["norm_seq"].to(device, dtype=torch.float32)
            soil = e["norm_soil"].to(device, dtype=torch.float32)
            pad_mask = e["pad_mask"].to(device)
            mask = random_mask(pad_mask, mask_ratio=mask_ratio)

            optimizer.zero_grad()
            out = model(weather_x = weather,
                static_x = soil,
                mask = mask,
                src_key_padding_mask = pad_mask,
                contrastive_weight = contrastive_weight)

            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tot_loss += loss.item()
            tot_rec += out["recon_loss"].item()
            tot_con += out["contr_loss"].item()
            steps += 1

        model.eval()
        val_loss = val_recon = val_contr = 0.0
        val_steps = 0
        with torch.no_grad():
            for e in tqdm(val_loader, desc=f"Valid Epoch {epoch+1}/{epochs}"):
                weather = e["norm_seq"].to(device, dtype=torch.float32)
                soil = e["norm_soil"].to(device, dtype=torch.float32)
                pad_mask = e["pad_mask"].to(device)
                mask = random_mask(pad_mask, mask_ratio=mask_ratio)

                out = model(weather_x=weather,
                    static_x=soil,
                    mask=mask,
                    src_key_padding_mask=pad_mask,
                    contrastive_weight=contrastive_weight)

                val_loss += out["loss"].item()
                val_recon += out["recon_loss"].item()
                val_contr += out["contr_loss"].item()
                val_steps += 1

        print(f"Epoch {epoch:02d}/{epochs:02d} | "
            f"loss: {tot_loss / steps:.4f} | "
            f"recon: {tot_rec / steps:.4f} | "
            f"contr: {tot_con / steps:.4f}")
        print(f"Validation | "
            f"loss: {val_loss / val_steps:.4f} | "
            f"recon: {val_recon / val_steps:.4f} | "
            f"contr: {val_contr / val_steps:.4f}")

        avg_val_loss = val_loss / val_steps
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss

            torch.save({"model_state_dict": model.state_dict(),
                "w_mean": dataset.weather_means,
                "w_std": dataset.weather_stds,
                "static_mean": dataset.soil_means,
                "static_std": dataset.soil_stds,
                "max_len": max_len,
                "epoch": epoch,
                "val_loss": avg_val_loss,}, save_path)

def prepare_dataset(soil_path: str = "weather_data/fields_with_soil_tabular.parquet",
    weather_path: str = "weather_data",
    max_len: int = 150):

    dataset = SoilWeatherDataset(soil_path=soil_path, weather_path=weather_path, max_len=max_len)
    torch.save(dataset, "checkpoints/processed_dataset.pt")