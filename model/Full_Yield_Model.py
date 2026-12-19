import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from model.SpatialEncoder import SpatioTemporalEncoder
from model.StaticEncoder import DEFAULT_SOIL_COLS, StaticContextEncoder
from Fusion_MoE_Head import FusionMoEYieldPredictor, GDHYAreaWeightedHuberLoss


# =====================================================================
# 1. PLACEHOLDER / ADAPTER RAMO 2 (In attesa di Weather_Encoder.py)
# =====================================================================

class MockDailyWeatherEncoder(nn.Module):
    """
    Adapter leggero con lo stesso contratto di I/O del futuro Weather_Encoder (SNN LIF + Transformer):
      - Input:  `weather_daily` di shape `(N, 364, F_w)` (es. F_w = 3 per [T_min, T_max, Delta_T])
                oppure già aggregato a 26 finestre `(N, 26, F_w)`.
      - Output: `seq_weather` `(N, 26, 256)` e `skip_weather` `(N, 256)`.
    Sostituibile direttamente passando il modulo reale della tua collega a `MultimodalCropYieldModel`.
    """

    def __init__(self, in_features: int = 3, num_timesteps: int = 26, d_model: int = 256) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_timesteps = num_timesteps
        self.d_model = d_model

        # Patchification a 14 giorni (364 -> 26 step), identica al Sub-branch B definitivo
        self.patch_conv = nn.Conv1d(in_features, d_model, kernel_size=14, stride=14, bias=True)
        self.step_proj = nn.Linear(in_features, d_model, bias=True)

        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=True),
            nn.LayerNorm(d_model),
        )
        self.pool_score = nn.Linear(d_model, 1)

    def forward(
        self,
        weather: torch.Tensor,
        weather_obs_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_lead_shape = weather.shape[:-2]
        T_in, F_in = weather.shape[-2], weather.shape[-1]
        x = weather.reshape(-1, T_in, F_in)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        if T_in == self.num_timesteps * 14:  # Serie giornaliera (364 giorni -> 26 finestre da 14gg)
            x_seq = self.patch_conv(x.transpose(1, 2)).transpose(1, 2)  # (N, 26, 256)
        elif T_in == self.num_timesteps:     # Già allineato a 26 finestre
            x_seq = self.step_proj(x)
        else:
            x_rs = nn.functional.adaptive_avg_pool1d(x.transpose(1, 2), self.num_timesteps).transpose(1, 2)
            x_seq = self.step_proj(x_rs)

        seq_weather = self.mlp(x_seq)  # (N, 26, 256)

        logits = self.pool_score(seq_weather).squeeze(-1)  # (N, 26)
        if weather_obs_mask is not None:
            m = weather_obs_mask.reshape(-1, logits.size(-1))
            invalid = ~m.bool()
            all_inv = invalid.all(dim=1, keepdim=True)
            logits = logits.masked_fill(invalid & (~all_inv), -1e4)

        weights = torch.softmax(logits.float(), dim=-1).to(seq_weather.dtype).unsqueeze(-1)
        skip_weather = (seq_weather * weights).sum(dim=1)  # (N, 256)

        seq_weather = seq_weather.view(*orig_lead_shape, self.num_timesteps, self.d_model)
        skip_weather = skip_weather.view(*orig_lead_shape, self.d_model)
        return seq_weather, skip_weather


# =====================================================================
# 2. MODELLO COMPLETO END-TO-END (Fase 2 Mais MIL + Inferenza + Fase 3)
# =====================================================================

class MultimodalCropYieldModel(nn.Module):
    """
    Architettura completa per la stima della resa agricola (Foundational Crop Yield Model):
      - Ramo 1 (`spatial_encoder`): Dual-Stem 2D CNN (S2+S1) + ResBlocks + Masked Spatial Pool + Flash Transformer
      - Ramo 2 (`weather_encoder`): Daily Weather Temporal Encoder (SNN LIF + Transformer, con caching 9x9km)
      - Ramo 3 (`static_encoder`):  Soil (0-30cm mean/std) + Cyclic Coords + Crop Token + SE Block + MLP
      - Stadio B & C (`fusion_moe_head`): Dual-Path Cross-Attention + Heterogeneous Top-2 MoE + Skip Regression Head

    Supporta due modalità di forward:
      1. **MIL Cell-Level Bag `(B, K, ...)`**: B celle GDHY x K campi campionati (es. B=4, K=32 su ogni RTX 3090).
      2. **Field-Level Inferenza `(N, ...)`**: N campi indipendenti, restituisce direttamente `y_hat_i` [t/ha].
    """

    def __init__(
        self,
        spatial_encoder: Optional[SpatioTemporalEncoder] = None,
        weather_encoder: Optional[nn.Module] = None,
        static_encoder: Optional[StaticContextEncoder] = None,
        fusion_moe_head: Optional[FusionMoEYieldPredictor] = None,
        d_model: int = 256,
        num_static_features: int = len(DEFAULT_SOIL_COLS),
        weather_in_features: int = 3,
        num_crops: int = 10,
        spatial_chunk_size: int = 256,
        use_spatial_grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.spatial_encoder = (
            spatial_encoder
            if spatial_encoder is not None
            else SpatioTemporalEncoder(
                d_model=d_model,
                use_channels_last=True,
                use_grad_checkpointing=use_spatial_grad_checkpointing,
                spatial_chunk_size=spatial_chunk_size,
            )
        )

        self.weather_encoder = (
            weather_encoder
            if weather_encoder is not None
            else MockDailyWeatherEncoder(in_features=weather_in_features, num_timesteps=26, d_model=d_model)
        )

        self.static_encoder = (
            static_encoder
            if static_encoder is not None
            else StaticContextEncoder(
                num_static_features=num_static_features,
                num_crops=num_crops,
                d_model=d_model,
                use_cyclic_coords=True,
            )
        )

        self.fusion_moe_head = (
            fusion_moe_head
            if fusion_moe_head is not None
            else FusionMoEYieldPredictor(d_model=d_model, cross_attn_heads=4, top_k_experts=2)
        )

    # -----------------------------------------------------------------
    # Helper per Fase 1 -> Fase 2 (pesi SSL e LR differenziati) e Fase 3
    # -----------------------------------------------------------------

    def load_ssl_pretrained_spatial(self, checkpoint_path: str, strict: bool = True) -> None:
        """Carica i pesi di `SpatioTemporalEncoder` salvati al termine della Fase 1 SSL."""
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "encoder" in state and isinstance(state["encoder"], dict):
            state = state["encoder"]
        elif any(k.startswith("encoder.") for k in state.keys()):
            state = {k.replace("encoder.", "", 1): v for k, v in state.items() if k.startswith("encoder.")}
        self.spatial_encoder.load_state_dict(state, strict=strict)

    def build_optimizer_param_groups(
        self,
        lr_encoders: float = 1e-4,
        lr_head_moe: float = 1e-3,
        weight_decay: float = 1e-2,
    ) -> List[Dict[str, Any]]:
        """
        Crea gruppi di parametri con Learning Rate differenziato (come da piano Fase 2):
          - `lr_encoders` (es. 1e-4) sui 3 encoder di modalità;
          - `lr_head_moe` (es. 1e-3) su Cross-Attention, MoE e Regression Head;
          - `weight_decay = 0.0` su bias, LayerNorm, GroupNorm ed Embedding.
        """
        no_decay_keywords = ("bias", "norm", "gn", "embedding")
        groups: Dict[Tuple[str, bool], List[nn.Parameter]] = {
            ("enc", True): [],
            ("enc", False): [],
            ("head", True): [],
            ("head", False): [],
        }

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_enc = name.startswith(("spatial_encoder.", "weather_encoder.", "static_encoder."))
            use_decay = not any(nd in name.lower() for nd in no_decay_keywords) and param.dim() >= 2
            groups[("enc" if is_enc else "head", use_decay)].append(param)

        param_groups = []
        for (branch_type, use_decay), params in groups.items():
            if not params:
                continue
            param_groups.append(
                {
                    "params": params,
                    "lr": lr_encoders if branch_type == "enc" else lr_head_moe,
                    "weight_decay": weight_decay if use_decay else 0.0,
                }
            )
        return param_groups

    def configure_for_crop_finetuning(self, train_expert_adapters: bool = True) -> None:
        """
        Configurazione Fase 3 (Fine-tuning su nuove colture: Grano, Soia, Riso):
        Congela i 3 encoder pesanti e i corpi degli esperti, lasciando allenabili solo:
          - `crop_embedding` nello Static Encoder,
          - Gating Network + (opzionale) Expert Adapters nel MoE,
          - Regression Head finale.
        """
        for p in self.parameters():
            p.requires_grad = False

        for p in self.static_encoder.crop_embedding.parameters():
            p.requires_grad = True
        for p in self.fusion_moe_head.moe.gate.parameters():
            p.requires_grad = True
        if train_expert_adapters:
            for p in self.fusion_moe_head.moe.adapters.parameters():
                p.requires_grad = True
        for p in self.fusion_moe_head.reg_head.parameters():
            p.requires_grad = True

    # -----------------------------------------------------------------
    # Ottimizzazione Meteo 9x9 km: 1 solo forward sui pixel unici della cella
    # -----------------------------------------------------------------

    def _encode_weather_optimized(
        self,
        is_mil_bag: bool,
        B: int,
        K: int,
        weather: Optional[torch.Tensor],
        unique_cell_weather: Optional[torch.Tensor],
        field_weather_idx: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Due modalità per il meteo:
          A) `unique_cell_weather` (B, U, 364, F_w) + `field_weather_idx` (B, K) con valori in [0, U-1]:
             calcola il Ramo 2 solo sui B*U pixel 9x9km unici della cella GDHY e fa gather sui K campi!
          B) `weather` diretto per campo: `(B, K, 364, F_w)` oppure `(N, 364, F_w)`.
        """
        if unique_cell_weather is not None and field_weather_idx is not None:
            if not is_mil_bag:
                raise ValueError("`unique_cell_weather` + `field_weather_idx` richiede input MIL (B, K, ...).")
            B_u, U, T_w, F_w = unique_cell_weather.shape
            uniq_flat = unique_cell_weather.reshape(B_u * U, T_w, F_w)

            seq_u, skip_u = self.weather_encoder(uniq_flat)
            T_out = seq_u.size(-2)
            seq_u = seq_u.view(B_u, U, T_out, self.d_model)
            skip_u = skip_u.view(B_u, U, self.d_model)

            idx_safe = field_weather_idx.long().clamp(0, U - 1)  # (B, K)
            idx_seq = idx_safe[:, :, None, None].expand(B, K, T_out, self.d_model)
            idx_skip = idx_safe[:, :, None].expand(B, K, self.d_model)

            seq_w = torch.gather(seq_u, dim=1, index=idx_seq)    # (B, K, 26, 256)
            skip_w = torch.gather(skip_u, dim=1, index=idx_skip)  # (B, K, 256)
            return seq_w, skip_w

        if weather is None:
            raise ValueError("Fornire `weather` per campo oppure la coppia (`unique_cell_weather`, `field_weather_idx`).")

        if is_mil_bag:
            _, _, T_w, F_w = weather.shape
            seq_w, skip_w = self.weather_encoder(weather.reshape(B * K, T_w, F_w))
            seq_w = seq_w.view(B, K, -1, self.d_model) if seq_w.dim() == 3 else seq_w.view(B, K, self.d_model)
            skip_w = skip_w.view(B, K, self.d_model)
            return seq_w, skip_w

        return self.weather_encoder(weather)

    # -----------------------------------------------------------------
    # Forward End-to-End
    # -----------------------------------------------------------------

    def forward(
        self,
        s2: torch.Tensor,
        s1: torch.Tensor,
        static_vars: Optional[torch.Tensor],
        lon_lat: Optional[torch.Tensor],
        weather: Optional[torch.Tensor] = None,
        unique_cell_weather: Optional[torch.Tensor] = None,
        field_weather_idx: Optional[torch.Tensor] = None,
        crop_id: Optional[torch.Tensor] = None,
        field_mask: Optional[torch.Tensor] = None,
        s2_obs_mask: Optional[torch.Tensor] = None,
        static_valid_mask: Optional[torch.Tensor] = None,
        valid_field_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Shape attese per s2:
          - Modalità MIL (Celle GDHY): `(B, K, 26, 10, 128, 128)` -> restituisce `field_yields (B, K)`
          - Modalità Singolo Campo:    `(N, 26, 10, 128, 128)`    -> restituisce `field_yields (N,)`
        """
        is_mil_bag = s2.dim() == 6

        if is_mil_bag:
            B, K, T, C2, H, W = s2.shape
            C1 = s1.size(3)
            N = B * K

            s2_flat = s2.reshape(N, T, C2, H, W)
            s1_flat = s1.reshape(N, T, C1, H, W)
            fmask_flat = field_mask.reshape(N, 1, H, W) if field_mask is not None else None
            s2_obs_flat = (
                s2_obs_mask.reshape(N, T)
                if (s2_obs_mask is not None and s2_obs_mask.dim() == 3)
                else (s2_obs_mask.reshape(N, T, 1, H, W) if s2_obs_mask is not None else None)
            )

            seq_sat_flat, skip_sat_flat = self.spatial_encoder(
                s2=s2_flat,
                s1=s1_flat,
                s2_obs_mask=s2_obs_flat,
                field_mask=fmask_flat,
            )
            seq_sat = seq_sat_flat.view(B, K, T, self.d_model)
            skip_sat = skip_sat_flat.view(B, K, self.d_model)
        else:
            B, K = s2.size(0), 1
            seq_sat, skip_sat = self.spatial_encoder(
                s2=s2,
                s1=s1,
                s2_obs_mask=s2_obs_mask,
                field_mask=field_mask,
            )

        # Ramo 2: Meteo (con condivisione pixel 9x9km se forniti)
        seq_weather, skip_weather = self._encode_weather_optimized(
            is_mil_bag=is_mil_bag,
            B=B,
            K=K,
            weather=weather,
            unique_cell_weather=unique_cell_weather,
            field_weather_idx=field_weather_idx,
        )

        # Ramo 3: Suolo + Coordinate Cicliche + Crop Token
        static_feat = self.static_encoder(
            static_vars=static_vars,
            crop_id=crop_id,
            lon_lat=lon_lat,
            static_valid_mask=static_valid_mask,
        )

        # Stadio B + Stadio C: Cross-Attention + Top-2 Sparse MoE + Skip Regression Head
        field_yields, moe_aux_loss, info = self.fusion_moe_head(
            seq_sat=seq_sat,
            skip_sat=skip_sat,
            seq_weather=seq_weather,
            skip_weather=skip_weather,
            static_feat=static_feat,
            valid_field_mask=valid_field_mask,
        )

        return field_yields, moe_aux_loss, info


# =====================================================================
# 3. UTILITY DDP + BFLOAT16 PER 2x NVIDIA RTX 3090
# =====================================================================

def setup_ddp_environment() -> Tuple[bool, int, int, torch.device]:
    """
    Rileva automaticamente se lo script è stato lanciato con `torchrun --nproc_per_node=2`
    oppure in modalità singola GPU / CPU locale.
    """
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return True, rank, world_size, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, device


def cleanup_ddp_environment(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


# =====================================================================
# 4. SMOKE TEST END-TO-END (Locale CPU/GPU oppure `torchrun --nproc_per_node=2`)
# =====================================================================

if __name__ == "__main__":
    is_ddp, rank, world_size, dev = setup_ddp_environment()
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    # Su CPU locale usa un micro-batch leggero (B=2 celle x K=4 campi) per verificare tutto in pochi secondi;
    # sulle RTX 3090 testa un carico realistico (B=2 celle x K=32 campi per GPU = 128 campi su 2 GPU).
    B_cells = 2
    K_fields = 32 if dev.type == "cuda" else 4
    U_weather_pixels = 9  # Pixel meteo 9x9km unici simulati dentro la cella GDHY 55x55km

    base_model = MultimodalCropYieldModel(
        d_model=256,
        num_static_features=len(DEFAULT_SOIL_COLS),  # 14 colonne suolo del tuo DataFrame
        weather_in_features=3,                       # [T_min, T_max, Delta_T]
        num_crops=10,
        spatial_chunk_size=128,
        use_spatial_grad_checkpointing=(dev.type == "cuda"),
    ).to(dev)

    param_groups = base_model.build_optimizer_param_groups(lr_encoders=1e-4, lr_head_moe=1e-3)
    optimizer = torch.optim.AdamW(param_groups)
    criterion = GDHYAreaWeightedHuberLoss(huber_delta=1.0, aux_loss_weight=0.01, use_area_weights=True)

    if is_ddp:
        ddp_kwargs = {"device_ids": [dev.index]} if dev.type == "cuda" else {}
        model: nn.Module = DDP(base_model, find_unused_parameters=False, **ddp_kwargs)
    else:
        model = base_model

    # Generazione batch sintetico MIL completo
    s2_bag = torch.randn(B_cells, K_fields, 26, 10, 128, 128, device=dev)
    s2_bag.masked_fill_(torch.rand(B_cells, K_fields, 26, 1, 1, 1, device=dev) < 0.2, 0.0)
    s1_bag = torch.randn(B_cells, K_fields, 26, 2, 128, 128, device=dev)
    fmask_bag = (torch.rand(B_cells, K_fields, 1, 128, 128, device=dev) > 0.35).float()

    # Pixel meteo 9x9km unici per cella + indice di appartenenza di ciascun campo al pixel meteo
    uniq_weather = torch.randn(B_cells, U_weather_pixels, 364, 3, device=dev)
    weather_idx = torch.randint(0, U_weather_pixels, (B_cells, K_fields), device=dev)

    # 14 feature suolo + coordinate + ID mais (0) + area_ha
    soil_bag = torch.randn(B_cells, K_fields, len(DEFAULT_SOIL_COLS), device=dev)
    lon_lat_bag = torch.tensor([11.57, 48.13], device=dev).expand(B_cells, K_fields, 2)
    maize_crop_id = torch.zeros((B_cells, K_fields), dtype=torch.long, device=dev)
    areas_ha = torch.rand(B_cells, K_fields, device=dev) * 40.0 + 1.0
    valid_fields = torch.ones((B_cells, K_fields), dtype=torch.bool, device=dev)
    valid_fields[-1, -1] = False  # Testa anche il padding di campi mancanti
    y_gdhy = torch.tensor([9.6, 7.8], device=dev)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
        y_fields, moe_aux, routing_info = model(
            s2=s2_bag,
            s1=s1_bag,
            static_vars=soil_bag,
            lon_lat=lon_lat_bag,
            unique_cell_weather=uniq_weather,
            field_weather_idx=weather_idx,
            crop_id=maize_crop_id,
            field_mask=fmask_bag,
            valid_field_mask=valid_fields,
        )
        loss, y_cells, metrics = criterion(
            field_preds=y_fields,
            target_gdhy=y_gdhy,
            area_ha=areas_ha,
            valid_field_mask=valid_fields,
            moe_aux_loss=moe_aux,
        )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    if rank == 0:
        n_total = sum(p.numel() for p in base_model.parameters())
        n_sat = sum(p.numel() for p in base_model.spatial_encoder.parameters())
        n_wea = sum(p.numel() for p in base_model.weather_encoder.parameters())
        n_sta = sum(p.numel() for p in base_model.static_encoder.parameters())
        n_fus = sum(p.numel() for p in base_model.fusion_moe_head.parameters())
        missing_g = [n for n, p in base_model.named_parameters() if p.requires_grad and p.grad is None]

        print(f"=== FULL MULTIMODAL YIELD MODEL | DDP={is_ddp} (world_size={world_size}) | Device={dev} | bf16={use_bf16} ===")
        print(f"Parametri Totali: {n_total:,} (~{n_total / 1e6:.2f}M)")
        print(f"  - Ramo 1 (Satellite):     {n_sat:,}")
        print(f"  - Ramo 2 (Weather mock):  {n_wea:,}")
        print(f"  - Ramo 3 (Static 14col):  {n_sta:,}")
        print(f"  - Fusion + MoE + Head:    {n_fus:,}")
        print(f"Output y_fields: {tuple(y_fields.shape)} | Output y_cells (GDHY): {tuple(y_cells.shape)}")
        print(f"Metriche step: {metrics} | Parametri senza gradiente: {len(missing_g)}")

    cleanup_ddp_environment(is_ddp)