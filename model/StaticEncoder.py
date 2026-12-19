import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

DEFAULT_SOIL_COLS: Tuple[str, ...] = (
    "socd_0_30cm_mean",
    "socd_0_30cm_std",
    "soc_0_30cm_mean",
    "soc_0_30cm_std",
    "ph_h2o_0_30cm_mean",
    "ph_h2o_0_30cm_std",
    "bd_core_0_30cm_mean",
    "bd_core_0_30cm_std",
    "sand_0_30cm_mean",
    "sand_0_30cm_std",
    "silt_0_30cm_mean",
    "silt_0_30cm_std",
    "clay_0_30cm_mean",
    "clay_0_30cm_std",
)


# =====================================================================
# 1. CODIFICA CICLICA COORDINATE GEOGRAFICHE (Scala Globale)
# =====================================================================

class CyclicCoordinateEncoder(nn.Module):
    """
    Converte coordinate geografiche (lon, lat) in gradi in 4 feature continue su [-1, 1]:
    [sin(lat), cos(lat), sin(lon), cos(lon)].
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(self, lon_lat_deg: torch.Tensor) -> torch.Tensor:
        """
        Input: nx2 array, with longitude on the first coordinate and latitude on the second
        Output: components of vectors lat and lon
        """
        if lon_lat_deg.size(-1) != 2: raise ValueError(f"Last lon_lat dimension must be 2, found instead {lon_lat_deg.shape}")

        rad = lon_lat_deg.float() * (math.pi / 180.0)
        lon_rad = rad[..., 0]
        lat_rad = rad[..., 1]

        encoded = torch.stack([torch.sin(lat_rad), torch.cos(lat_rad), torch.sin(lon_rad), torch.cos(lon_rad)],dim=-1,)
        return encoded.to(lon_lat_deg.dtype)


# =====================================================================
# 2. SQUEEZE-AND-EXCITATION (SE) TABELLARE
# =====================================================================

class TabularSEBlock(nn.Module):
    """
    Input: concatenated soil + coordinates
    Output: SE activation (sigmoid in float32 for numerical precision)
    """

    def __init__(self, in_features: int, reduction: int = 2) -> None:
        super().__init__()
        hidden_dim = max(8, in_features // reduction)
        self.fc1 = nn.Linear(in_features, hidden_dim, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, in_features, bias=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.fc2(self.relu(self.fc1(x)))
        weights = torch.sigmoid(logits.float()).to(x.dtype)
        return {"output":x * weights, "weights": weights}


# =====================================================================
# 3. RAMO 3 COMPLETO: STATIC CONTEXT ENCODER (Ottimizzato Dual RTX 3090)
# =====================================================================

class StaticContextEncoder(nn.Module):
    """
    Ramo 3 dell'architettura multimodale: Suolo (0-30cm mean/std) + Coordinate + Crop Token.

    Supporta sia input 2D `(N, F_s)` sia bag MIL 3D `(B, K, F_s)` per celle GDHY.

    Input:
      - static_vars: `(..., num_static_features)` variabili continue Z-score (default 14 colonne suolo).
      - crop_id: opzionale `(...,)` tensor `long` (`0 = Mais`, ecc.). Se `None` (es. Fase 1 SSL),
        usa il token generico `UNK_CROP` all'indice `num_crops`.
      - lon_lat: opzionale `(..., 2)` in gradi `[centroid_lon, centroid_lat]`.
      - static_valid_mask: opzionale `(..., num_static_features)` (1 = valido, 0 = mancante/NaN).

    Output:
      - static_feat: `(..., d_model)` (default `256`) per Path 2 Cross-Attention (`Q`),
        gating del Sparse MoE e Outer Skip Connection.
    """

    def __init__(
        self,
        num_static_features: int = len(DEFAULT_SOIL_COLS),
        d_model: int = 256,
        se_reduction: int = 2,
        dropout: float = 0.1,
        use_cyclic_coords: bool = True,
        zscore_clip: float = 10.0,) -> None:

        super().__init__()
        if num_static_features < 0: raise ValueError("num_static_features must be >= 0.")
        if num_static_features == 0 and not use_cyclic_coords: raise ValueError("At least a static feature, or use_cyclic_coords=True.")

        self.num_static_features = num_static_features
        self.d_model = d_model
        self.use_cyclic_coords = use_cyclic_coords
        self.zscore_clip = zscore_clip

        self.coord_encoder = CyclicCoordinateEncoder() if use_cyclic_coords else None
        coord_dim = 4 if use_cyclic_coords else 0

        self.in_dim = num_static_features + coord_dim
        self.se_block = TabularSEBlock(in_features=self.in_dim, reduction=se_reduction)

        self.fc1 = nn.Linear(self.in_dim, d_model, bias=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.act1 = nn.GELU()
        self.drop = nn.Dropout(dropout)

        self.fc2 = nn.Linear(d_model, d_model, bias=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.act2 = nn.GELU()

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.crop_embedding.weight, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(
        self,
        static_vars: Optional[torch.Tensor] = None,
        lon_lat: Optional[torch.Tensor] = None,
        static_valid_mask: Optional[torch.Tensor] = None,
        return_se_weights: bool = False,) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:

        features_list = []
        ref_tensor = static_vars if static_vars is not None else lon_lat
        if ref_tensor is None: raise ValueError("Input at least `static_vars` or `lon_lat`.")

        target_dtype = ref_tensor.dtype if ref_tensor.is_floating_point() else torch.float32

        if self.num_static_features > 0:
            if static_vars is None: raise ValueError(f"Expected `static_vars` with {self.num_static_features} features.")
            if static_vars.size(-1) != self.num_static_features: raise ValueError(f"Expected {self.num_static_features} static features, found {static_vars.size(0)} instead.")

            clean_static = torch.nan_to_num(static_vars, nan=0.0, posinf=0.0, neginf=0.0)
            if static_valid_mask is not None: clean_static = clean_static * static_valid_mask.to(clean_static.dtype)
            if self.zscore_clip > 0.0: clean_static = clean_static.clamp(-self.zscore_clip, self.zscore_clip)
            features_list.append(clean_static.to(target_dtype))

        if self.use_cyclic_coords:
            if lon_lat is None: raise ValueError("`use_cyclic_coords=True` requires tensor `lon_lat` (..., 2) in degrees.")
            coord_feat = self.coord_encoder(lon_lat).to(target_dtype)
            features_list.append(coord_feat)

        x_in = torch.cat(features_list, dim=-1)
        x_se, se_weights = self.se_block(x_in)

        h1 = self.act1(self.norm1(self.fc1(x_se)))
        h2 = self.fc2(self.drop(h1))
        static_feat = self.act2(self.norm2(h1 + h2))  # (..., 256)

        if return_se_weights:
            return {"output": static_feat, 
                "weights": se_weights}
        return static_feat

# =====================================================================
# 4. HELPER DI PREPROCESSING PER IL DATAFRAME DEI CAMPI
# =====================================================================

class SoilDataset(Dataset):
# built with andi pipeline in mind, i.e. using fields_with_soil_tabular.parquet
    def __init__(self,
        soil_path: str):

        super().__init__()
        self.soil_means = self.soil_stds = None
        df = pd.read_parquet(soil_path)
        self.field_ids = df.field_id.tolist()
        # sets the order in the df to be the same as self.field_ids
        df = df.set_index("field_id").loc[self.field_ids].reset_index()

        self.soil_raw = df.loc[:, list(DEFAULT_SOIL_COLS)].to_numpy(dtype=np.float32)
        with [c for c in DEFAULT_SOIL_COLS if c not in self.soil_raw.columns] as missing:
            if len(missing) != 0: raise KeyError(f"Dataframe missing following soil colums: {missing}")

        lon = df.loc[:, ["centroid_lon"]].to_numpy(dtype=np.float32) if "centroid_lon" in df.columns else np.zeros(len(df), dtype=np.float32)
        lat = df.loc["centroid_lat"].to_numpy(dtype=np.float32) if "centroid_lat" in df.columns else np.zeros(len(df), dtype=np.float32)
        self.lon_lat = np.stack([lon, lat], axis=-1)
        self.area_ha = df["area_ha"].to_numpy(dtype=np.float32) if "area_ha" in df.columns else np.ones(len(df), dtype=np.float32)

    def __getitem__(self, index):

        fid = self.field_ids[index]
        raw = self.soil_raw[index]
        valid_mask = np.isfinite(raw)
        clean_raw = np.where(np.isfinite(raw), raw, np.nan)

        if self.soil_means is not None and self.soil_stds is not None:
            norm_soil = (clean_raw - self.soil_means) / (self.soil_stds + 1e-6)
        else: norm_soil = clean_raw

        lon_lat = self.lon_lat[fid]
        area_ha = self.area_ha[fid]

        return {"static_vars": torch.from_numpy(norm_soil),
            "static_valid_mask": torch.from_numpy(valid_mask),
            "lon_lat": torch.from_numpy(self),
            "area_ha": torch.from_numpy(area_ha),}

    def __len__(self):
        return len(self.field_ids)

    def compute_stats(self, train_indices):

        s_train = self.soil_raw[train_indices]
        self.soil_means = np.nanmean(s_train, axis = 0)
        self.soil_means = np.nan_to_num(self.soil_means, nan=0.)
        self.soil_stds = np.nanstd(s_train, axis=0)
        self.soil_stds = np.where(self.soil_stds < 1e-6, 0., self.soil_stds)