import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Se il tuo file si chiama spatio_temporal_encoder.py, usa:
# from spatio_temporal_encoder import SSLSatellitePretrainer, SpatioTemporalEncoder
from model.SpatialEncoder import SSLSatellitePretrainer, SpatioTemporalEncoder


PATCH_DIR = Path(
    r"C:\Users\lomba\Desktop\TUM\CORSI\3 SEM\TUM Data Innovation Lab\agrofoundry_pretrain_EU\agrofoundry_pretrain_EU"
)
PARENT_DIR = PATCH_DIR.parent


def resolve_index_file(stem: str = "index_EU_2022") -> Path:
    candidates = [
        PATCH_DIR / f"{stem}.csv",
        PATCH_DIR / stem,
        PARENT_DIR / f"{stem}.csv",
        PARENT_DIR / stem,
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    raise FileNotFoundError(f"File indice non trovato tra: {candidates}")


def resolve_patch_file(row: pd.Series, patch_dir: Path = PATCH_DIR) -> Path:
    candidate_names: list[str] = []

    if "file" in row and pd.notna(row["file"]) and str(row["file"]).strip():
        candidate_names.append(str(row["file"]).strip())

    if "patch_id" in row and pd.notna(row["patch_id"]):
        pid = str(row["patch_id"]).strip()
        if "year" in row and pd.notna(row["year"]):
            yr = str(int(row["year"])) if isinstance(row["year"], (int, float)) else str(row["year"]).strip()
            candidate_names.append(f"{pid}_{yr}")
        candidate_names.append(pid)

    for raw_name in candidate_names:
        p = Path(raw_name)
        if p.is_absolute() and p.exists():
            return p

        for candidate in (
            patch_dir / raw_name,
            patch_dir / f"{raw_name}.tif",
            patch_dir / f"{raw_name}.tiff",
            patch_dir / f"{p.stem}.tif",
            patch_dir / f"{p.stem}.tiff",
        ):
            if candidate.exists() and candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"Patch non trovata in {patch_dir} a partire dai candidati {candidate_names} (riga: {row.to_dict()})"
    )


class LocalEUSentinelDataset(Dataset):
    """Dataset per testare le patch EU 2022 in locale."""

    def __init__(
        self,
        index_path: Path,
        s2_dir: Path,
        s1_dir: Optional[Path] = None,
        s2_mean: Optional[np.ndarray] = None,
        s2_std: Optional[np.ndarray] = None,
        s1_mean: Optional[np.ndarray] = None,
        s1_std: Optional[np.ndarray] = None,
    ):
        self.df = pd.read_csv(index_path)
        self.s2_dir = Path(s2_dir)
        self.s1_dir = Path(s1_dir) if s1_dir is not None else None

        # Statistiche placeholder: sostituire con quelle calcolate sul training set
        self.s2_mean = np.array(s2_mean if s2_mean is not None else [1200.0] * 10, dtype=np.float32).reshape(1, 10, 1, 1)
        self.s2_std = np.array(s2_std if s2_std is not None else [800.0] * 10, dtype=np.float32).reshape(1, 10, 1, 1)
        self.s1_mean = np.array(s1_mean if s1_mean is not None else [-11.0, -18.0], dtype=np.float32).reshape(1, 2, 1, 1)
        self.s1_std = np.array(s1_std if s1_std is not None else [4.0, 4.5], dtype=np.float32).reshape(1, 2, 1, 1)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        s2_path = resolve_patch_file(row, self.s2_dir)

        with rasterio.open(s2_path) as src_s2:
            s2_raw = src_s2.read().astype(np.float32)

        if np.isnan(s2_raw).any() or np.isinf(s2_raw).any():
            raise ValueError(f"Trovati NaN o Inf in {s2_path.name}")

        if s2_raw.shape[0] != 260:
            raise ValueError(f"{s2_path.name}: attese 260 bande, trovate {s2_raw.shape[0]} (shape: {s2_raw.shape})")

        _, h, w = s2_raw.shape
        s2 = s2_raw.reshape(26, 10, h, w)

        s2_valid_pixel = np.abs(s2).sum(axis=1, keepdims=True) > 0
        s2_valid_step = s2_valid_pixel.mean(axis=(1, 2, 3)) > 0.01

        s2_norm = np.where(
            s2_valid_pixel,
            (s2 - self.s2_mean) / (self.s2_std + 1e-6),
            0.0,
        ).astype(np.float32)

        if self.s1_dir is not None:
            s1_path = resolve_patch_file(row, self.s1_dir)
            with rasterio.open(s1_path) as src_s1:
                s1_raw = src_s1.read().astype(np.float32)
            if s1_raw.shape[0] != 52:
                raise ValueError(f"{s1_path.name}: attese 52 bande, trovate {s1_raw.shape[0]}")
            s1 = s1_raw.reshape(26, 2, h, w)
            s1_norm = ((s1 - self.s1_mean) / (self.s1_std + 1e-6)).astype(np.float32)
        else:
            s1_norm = np.zeros((26, 2, h, w), dtype=np.float32)

        sample: Dict[str, torch.Tensor] = {
            "s2": torch.from_numpy(s2_norm),
            "s1": torch.from_numpy(s1_norm),
            "s2_valid_step": torch.from_numpy(s2_valid_step),
        }
        if "lon" in row and "lat" in row:
            sample["lon_lat"] = torch.tensor([float(row["lon"]), float(row["lat"])], dtype=torch.float32)
        return sample


def run_multi_epoch_test(
    batch_size: int = 4,
    num_epochs: int = 10,
    max_batches_per_epoch: Optional[int] = None,
    s1_dir: Optional[Path] = None,
    lr: float = 1e-4,
) -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    index_path = resolve_index_file("index_EU_2022")
    dataset = LocalEUSentinelDataset(index_path=index_path, s2_dir=PATCH_DIR, s1_dir=s1_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    encoder = SpatioTemporalEncoder(d_model=256).to(device)
    if hasattr(encoder, "temporal_transformer") and isinstance(encoder.temporal_transformer, nn.TransformerEncoder):
        encoder.temporal_transformer.enable_nested_tensor = False

    ssl_model = SSLSatellitePretrainer(encoder).to(device)
    optimizer = torch.optim.AdamW(ssl_model.parameters(), lr=lr)

    print(f"Dataset: {len(dataset)} patch | Batch size: {batch_size} | Epoche: {num_epochs} | Device: {device}")

    for epoch in range(1, num_epochs + 1):
        t_ep = time.perf_counter()
        ssl_model.train()

        total_loss = 0.0
        total_s2 = 0.0
        total_s1 = 0.0
        total_valid = 0.0
        steps_count = 0

        for step, batch in enumerate(loader):
            if max_batches_per_epoch is not None and step >= max_batches_per_epoch:
                break

            s2 = batch["s2"].to(device)
            s1 = batch["s1"].to(device)
            s2_valid_step = batch["s2_valid_step"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, metrics = ssl_model(s2, s1, s2_valid_step)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"Loss non valida (NaN/Inf) all'epoca {epoch}, step {step + 1}")

            loss.backward()

            has_bad_grad = any(
                p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                for p in ssl_model.parameters()
            )
            if has_bad_grad:
                raise RuntimeError(f"NaN o Inf nei gradienti all'epoca {epoch}, step {step + 1}")

            optimizer.step()

            total_loss += loss.item()
            total_s2 += metrics["loss_s2"]
            total_s1 += metrics["loss_s1"]
            total_valid += s2_valid_step.float().mean().item()
            steps_count += 1

        ep_time = time.perf_counter() - t_ep
        print(
            f"Epoch {epoch:02d}/{num_epochs:02d} ({steps_count} batch, {ep_time:.1f}s) | "
            f"mean_loss: {total_loss / steps_count:.4f} | "
            f"s2: {total_s2 / steps_count:.4f} | "
            f"s1: {total_s1 / steps_count:.4f} | "
            f"valid_steps: {total_valid / steps_count:.1%}"
        )

    print(f"Completato in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    # Su 100 patch con batch_size=4 ci sono 25 batch per epoca.
    # Se su CPU dovesse sembrarti lento, puoi impostare max_batches_per_epoch=10.
    run_multi_epoch_test(batch_size=4, num_epochs=10, max_batches_per_epoch=None, s1_dir=None, lr=1e-4)