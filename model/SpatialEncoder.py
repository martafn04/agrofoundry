import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# =====================================================================
# 1. DUAL-STEM 2D CNN + FUSIONE PRECOCE (64 canali, 64x64)
# =====================================================================

class DualStemFusion(nn.Module):
    """
    Elabora separatamente Sentinel-2 (ottico + maschera validità) e Sentinel-1 (SAR + maschera SSL)
    con GroupNorm + GELU e li fonde precocemente a risoluzione 64x64 con 64 canali.
    """

    def __init__(self, s2_bands: int = 10, s1_bands: int = 2):
        super().__init__()
        # Stem S2: (10 bande + 1 maschera) -> 48 canali, 128x128 -> 64x64
        self.stem_s2 = nn.Sequential(
            nn.Conv2d(s2_bands + 1, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=48),
            nn.GELU(),
        )
        # Stem S1: (2 bande + 1 maschera) -> 16 canali, 128x128 -> 64x64
        self.stem_s1 = nn.Sequential(
            nn.Conv2d(s1_bands + 1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=16),
            nn.GELU(),
        )

    def forward(self, s2_in: torch.Tensor, s1_in: torch.Tensor) -> torch.Tensor:
        x_s2 = self.stem_s2(s2_in)          # (N, 48, 64, 64)
        x_s1 = self.stem_s1(s1_in)          # (N, 16, 64, 64)
        return torch.cat([x_s2, x_s1], dim=1)  # (N, 64, 64, 64)


# =====================================================================
# 2. BACKBONE RESIDUO 2D (64x64 -> 32x32 -> 16x16 -> 8x8, 256 canali)
# =====================================================================

class ResidualConvBlock(nn.Module):
    """Blocco residuo 2D con GroupNorm (indipendente dal batch size per DDP su 2x RTX 3090)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, groups: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


# =====================================================================
# 3. SPATIAL ATTENTION POOLING MASCHERATO (8x8 -> vettore 256)
# =====================================================================

class SpatialAttentionPooling(nn.Module):
    """
    Comprime (N, D, 8, 8) -> (N, D).
    - Con `field_mask`: restringe l'attenzione ai soli pixel attivi del campo/mais.
    - Senza `field_mask`: usa i pesi appresi per ignorare strade, edifici e bordi patch.
    """

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.attn_proj = nn.Sequential(
            nn.Conv2d(d_model, d_model // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(d_model // 4, 1, kernel_size=1),
        )

    def forward(self, feat_map: torch.Tensor, field_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        _, _, h, w = feat_map.shape
        logits = self.attn_proj(feat_map)  # (N, 1, 8, 8)

        if field_mask is not None:
            mask_small = F.adaptive_avg_pool2d(field_mask.to(feat_map.dtype), (h, w))
            valid = mask_small > 0.05
            # Fallback sicuro se un poligono molto piccolo non supera la soglia dopo il pooling
            fallback = ~valid.any(dim=(2, 3), keepdim=True)
            valid = valid | fallback
            logits = logits.masked_fill(~valid, -1e4)

        # Softmax in float32 per massima precisione numerica sotto autocast bfloat16
        weights = F.softmax(logits.flatten(2).float(), dim=-1).to(feat_map.dtype)  # (N, 1, 64)
        pooled = torch.bmm(feat_map.flatten(2), weights.transpose(1, 2)).squeeze(-1)  # (N, D)
        return pooled


# =====================================================================
# 4. POSITIONAL ENCODING + TRANSFORMER PRE-LN CON FLASH-ATTENTION (SDPA)
# =====================================================================

class SinusoidalPositionalEncoding(nn.Module):
    """Codifica posizionale sinusoidale per le 26 finestre bi-settimanali."""

    def __init__(self, d_model: int = 256, max_len: int = 52):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :].to(x.dtype)


class PreLNFlashTransformerLayer(nn.Module):
    """
    Transformer Encoder Layer Pre-LN ottimizzato per GPU Ampere (RTX 3090).
    Usa direttamente F.scaled_dot_product_attention (FlashAttention / Memory-Efficient kernel)
    evitando i warning e il fallback lento di nn.TransformerEncoder con norm_first=True.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) deve essere divisibile per nhead ({nhead}).")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.resid_drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, T, D)
        key_padding_mask: (B, T) bool -> True dove il timestep è invalido/mascherato
        """
        B, T, D = x.shape
        h = self.norm1(x)

        qkv = self.qkv(h).reshape(B, T, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # ciascuno: (B, nhead, T, head_dim)

        attn_mask = None
        if key_padding_mask is not None:
            # Sicurezza contro righe interamente True (evita NaN in softmax)
            all_masked = key_padding_mask.all(dim=1, keepdim=True)
            safe_kpm = key_padding_mask & (~all_masked)
            # In SDPA booleana: True = partecipa all'attenzione, False = ignorato
            attn_mask = (~safe_kpm)[:, None, None, :]  # (B, 1, 1, T)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        x = x + self.resid_drop1(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class TemporalAttentionPooling(nn.Module):
    """Comprime la sequenza temporale (B, 26, D) -> (B, D) per la Outer Skip Connection."""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, seq: torch.Tensor, invalid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = self.score(seq).squeeze(-1)  # (B, T)
        if invalid_mask is not None:
            all_masked = invalid_mask.all(dim=1, keepdim=True)
            safe_mask = invalid_mask & (~all_masked)
            logits = logits.masked_fill(safe_mask, -1e4)

        weights = F.softmax(logits.float(), dim=-1).to(seq.dtype).unsqueeze(-1)  # (B, T, 1)
        return (seq * weights).sum(dim=1)  # (B, D)


# =====================================================================
# 5. RAMO 1 COMPLETO: SPATIO-TEMPORAL ENCODER (Ottimizzato Dual RTX 3090)
# =====================================================================

class SpatioTemporalEncoder(nn.Module):
    """
    Ramo 1 dell'architettura multimodale (Fase 1 SSL + Fase 2 MIL su GDHY).

    Input:
      - s2: (B, 26, 10, 128, 128) normalizzato Z-score sui pixel validi, 0.0 sui cloud gap
      - s1: (B, 26, 2, 128, 128) normalizzato Z-score (continuo)
      - s2_obs_mask: opzionale (B, 26) o (B, 26, 1, 128, 128), 1/True = valido, 0/False = gap o mask SSL
      - s1_obs_mask: opzionale (B, 26) o (B, 26, 1, 128, 128), usata in Fase 1 SSL
      - field_mask: opzionale (B, 1, 128, 128), maschera binaria dei pixel del campo/mais

    Output:
      - seq_features: (B, 26, 256) -> Keys & Values (K, V) per Dual-Path Cross-Attention
      - pooled_features: (B, 256)  -> Vettore globale skip_sat per Outer Skip Connection
    """

    def __init__(
        self,
        s2_bands: int = 10,
        s1_bands: int = 2,
        num_timesteps: int = 26,
        d_model: int = 256,
        nhead: int = 8,
        num_temporal_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        use_channels_last: bool = True,
        use_grad_checkpointing: bool = False,
        spatial_chunk_size: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_timesteps = num_timesteps
        self.use_channels_last = use_channels_last
        self.use_grad_checkpointing = use_grad_checkpointing
        self.spatial_chunk_size = spatial_chunk_size

        # 1. Dual-Stem con fusione precoce -> (N, 64, 64, 64)
        self.dual_stem = DualStemFusion(s2_bands=s2_bands, s1_bands=s1_bands)

        # 2. Backbone residuo 2D -> (N, 256, 8, 8)
        self.spatial_backbone = nn.Sequential(
            ResidualConvBlock(64, 128, stride=2, groups=16),    # 64x64 -> 32x32
            ResidualConvBlock(128, 192, stride=2, groups=16),   # 32x32 -> 16x16
            ResidualConvBlock(192, d_model, stride=2, groups=16),  # 16x16 -> 8x8
        )

        # 3. Spatial Attention Pooling mascherato -> (N, 256)
        self.spatial_pool = SpatialAttentionPooling(d_model=d_model)

        # 4. Codifica posizionale + Transformer temporale Pre-LN (FlashAttention)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model=d_model, max_len=max(num_timesteps, 52))
        self.temporal_layers = nn.ModuleList(
            [
                PreLNFlashTransformerLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_temporal_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # 5. Temporal Attention Pooling -> (B, 256)
        self.temporal_pool = TemporalAttentionPooling(d_model=d_model)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _build_mask_map(
        obs_mask: Optional[torch.Tensor],
        ref_tensor: torch.Tensor,
        detect_zeros: bool,
    ) -> torch.Tensor:
        B, T, _, H, W = ref_tensor.shape
        dtype = ref_tensor.dtype
        if obs_mask is None:
            if detect_zeros:
                return (ref_tensor.abs().sum(dim=2, keepdim=True) > 0).to(dtype)
            return torch.ones((B, T, 1, H, W), device=ref_tensor.device, dtype=dtype)
        if obs_mask.dim() == 2:
            return obs_mask[:, :, None, None, None].expand(B, T, 1, H, W).to(dtype)
        if obs_mask.dim() == 4:
            return obs_mask.unsqueeze(2).to(dtype)
        return obs_mask.to(dtype)

    def _encode_spatial_step_batch(
        self,
        s2_chunk: torch.Tensor,
        s1_chunk: torch.Tensor,
        fmask_chunk: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.use_channels_last and s2_chunk.is_cuda:
            s2_chunk = s2_chunk.contiguous(memory_format=torch.channels_last)
            s1_chunk = s1_chunk.contiguous(memory_format=torch.channels_last)

        x = self.dual_stem(s2_chunk, s1_chunk)  # (n, 64, 64, 64)
        feat_map = self.spatial_backbone(x)      # (n, 256, 8, 8)
        return self.spatial_pool(feat_map, field_mask=fmask_chunk)  # (n, 256)

    def forward(
        self,
        s2: torch.Tensor,
        s1: torch.Tensor,
        s2_obs_mask: Optional[torch.Tensor] = None,
        s1_obs_mask: Optional[torch.Tensor] = None,
        field_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C2, H, W = s2.shape
        _, _, C1, _, _ = s1.shape
        N = B * T

        # 1. Maschere di validità / osservazione
        s2_mask_map = self._build_mask_map(s2_obs_mask, s2, detect_zeros=True)
        s1_mask_map = self._build_mask_map(s1_obs_mask, s1, detect_zeros=False)

        s2_clean = s2 * s2_mask_map
        s1_clean = s1 * s1_mask_map

        s2_in = torch.cat([s2_clean, s2_mask_map], dim=2).reshape(N, C2 + 1, H, W)
        s1_in = torch.cat([s1_clean, s1_mask_map], dim=2).reshape(N, C1 + 1, H, W)

        f_mask_bt = None
        if field_mask is not None:
            if field_mask.dim() == 3:
                field_mask = field_mask.unsqueeze(1)
            f_mask_bt = field_mask.unsqueeze(1).expand(B, T, 1, H, W).reshape(N, 1, H, W)

        # 2. Estrazione spaziale 2D (con supporto a chunking e gradient checkpointing per MIL)
        chunk = self.spatial_chunk_size or N
        tokens_list = []
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            s2_c = s2_in[start:end]
            s1_c = s1_in[start:end]
            fm_c = f_mask_bt[start:end] if f_mask_bt is not None else None

            if self.use_grad_checkpointing and self.training:
                tok = checkpoint(self._encode_spatial_step_batch, s2_c, s1_c, fm_c, use_reentrant=False)
            else:
                tok = self._encode_spatial_step_batch(s2_c, s1_c, fm_c)
            tokens_list.append(tok)

        spatial_tokens = torch.cat(tokens_list, dim=0) if len(tokens_list) > 1 else tokens_list[0]
        seq = spatial_tokens.view(B, T, self.d_model)  # (B, 26, 256)

        # 3. Maschera di validità a livello di timestep (cieco solo se mancano SIA S2 SIA S1)
        s2_t_valid = s2_mask_map.mean(dim=(2, 3, 4)) > 0.01  # (B, 26)
        s1_t_valid = s1_mask_map.mean(dim=(2, 3, 4)) > 0.01  # (B, 26)
        both_invalid = ~(s2_t_valid | s1_t_valid)

        # 4. Positional Encoding + Pre-LN Flash Transformer
        seq = self.pos_encoder(seq)
        for layer in self.temporal_layers:
            seq = layer(seq, key_padding_mask=both_invalid)
        seq_features = self.final_norm(seq)  # (B, 26, 256)

        # 5. Pooling temporale per la Skip Connection esterna
        pooled_features = self.temporal_pool(seq_features, invalid_mask=both_invalid)  # (B, 256)

        return seq_features, pooled_features


# =====================================================================
# 6. WRAPPER FASE 1: SELF-SUPERVISED PRE-TRAINING (Block Masking)
# =====================================================================

class SSLSatellitePretrainer(nn.Module):
    """
    Wrapper per Fase 1 SSL (Opzione C):
    Applica Block Masking temporale (~40% S2, ~30% S1) e ricostruisce i profili medi
    spettrali/radar (calcolati sui soli pixel del campo se `field_mask` è fornita).
    """

    def __init__(self, encoder: SpatioTemporalEncoder, s2_bands: int = 10, s1_bands: int = 2):
        super().__init__()
        self.encoder = encoder
        d = encoder.d_model
        self.s2_decoder = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, s2_bands))
        self.s1_decoder = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, s1_bands))

    @staticmethod
    def generate_block_mask(
        batch_size: int,
        seq_len: int = 26,
        mask_ratio: float = 0.4,
        block_len: int = 3,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Restituisce maschera booleana (B, T): True = VISIBILE, False = MASCHERATO."""
        keep_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        num_to_mask = max(1, int(round(seq_len * mask_ratio)))
        max_start = max(1, seq_len - block_len + 1)

        for b in range(batch_size):
            masked = 0
            attempts = 0
            while masked < num_to_mask and attempts < 30:
                start = int(torch.randint(0, max_start, (1,), device=device).item())
                keep_mask[b, start : start + block_len] = False
                masked = int((~keep_mask[b]).sum().item())
                attempts += 1
        return keep_mask

    @staticmethod
    def _masked_spatial_mean(cube: torch.Tensor, field_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Calcola la media spaziale (B, T, C) sull'intera patch o sui soli pixel del campo."""
        if field_mask is None:
            return cube.mean(dim=(-2, -1))
        if field_mask.dim() == 3:
            field_mask = field_mask.unsqueeze(1)
        m = field_mask.unsqueeze(1).to(cube.dtype)  # (B, 1, 1, H, W)
        denom = m.sum(dim=(-2, -1)).clamp_min(1.0)
        return (cube * m).sum(dim=(-2, -1)) / denom

    def forward(
        self,
        s2: torch.Tensor,
        s1: torch.Tensor,
        s2_natural_valid: torch.Tensor,
        field_mask: Optional[torch.Tensor] = None,
        s2_ssl_keep: Optional[torch.Tensor] = None,
        s1_ssl_keep: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, T = s2.shape[:2]
        device = s2.device

        if s2_ssl_keep is None:
            s2_ssl_keep = self.generate_block_mask(B, T, mask_ratio=0.40, block_len=3, device=device)
        if s1_ssl_keep is None:
            s1_ssl_keep = self.generate_block_mask(B, T, mask_ratio=0.30, block_len=3, device=device)

        # Garantisce che almeno 1 timestep per campione resti visibile su almeno un sensore
        completely_blind = (~(s2_natural_valid & s2_ssl_keep)) & (~s1_ssl_keep)
        if completely_blind.all(dim=1).any():
            s1_ssl_keep[:, 0] = True

        s2_visible = (s2_natural_valid & s2_ssl_keep).to(s2.dtype)
        s1_visible = s1_ssl_keep.to(s1.dtype)

        seq_feat, _ = self.encoder(
            s2,
            s1,
            s2_obs_mask=s2_visible,
            s1_obs_mask=s1_visible,
            field_mask=field_mask,
        )

        pred_s2 = self.s2_decoder(seq_feat)  # (B, 26, 10)
        pred_s1 = self.s1_decoder(seq_feat)  # (B, 26, 2)

        with torch.no_grad():
            target_s2 = self._masked_spatial_mean(s2, field_mask)
            target_s1 = self._masked_spatial_mean(s1, field_mask)

        eval_s2 = s2_natural_valid & (~s2_ssl_keep)
        eval_s1 = ~s1_ssl_keep

        loss_s2 = (
            F.huber_loss(pred_s2[eval_s2].float(), target_s2[eval_s2].float())
            if eval_s2.any()
            else pred_s2.sum() * 0.0
        )
        loss_s1 = (
            F.huber_loss(pred_s1[eval_s1].float(), target_s1[eval_s1].float())
            if eval_s1.any()
            else pred_s1.sum() * 0.0
        )

        total_loss = loss_s2 + 0.5 * loss_s1
        return total_loss, {"loss_s2": float(loss_s2.detach().item()), "loss_s1": float(loss_s1.detach().item())}


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16_ok = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    model = SpatioTemporalEncoder(
        d_model=256,
        nhead=8,
        num_temporal_layers=3,
        use_channels_last=True,
        spatial_chunk_size=256,
    ).to(dev)
    ssl = SSLSatellitePretrainer(model).to(dev)

    B_test = 4
    s2_dummy = torch.randn(B_test, 26, 10, 128, 128, device=dev)
    gaps = torch.rand(B_test, 26, 1, 1, 1, device=dev) < 0.2
    s2_dummy = s2_dummy.masked_fill(gaps, 0.0)
    s2_valid = ~gaps.squeeze(-1).squeeze(-1).squeeze(-1)
    s1_dummy = torch.randn(B_test, 26, 2, 128, 128, device=dev)
    fmask_dummy = (torch.rand(B_test, 1, 128, 128, device=dev) > 0.4).float()

    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16_ok):
        seq_kv, skip_sat = model(s2_dummy, s1_dummy, field_mask=fmask_dummy)
        loss_val, logs = ssl(s2_dummy, s1_dummy, s2_valid, field_mask=fmask_dummy)

    loss_val.backward()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {dev} | bfloat16: {bf16_ok} | Parametri Ramo 1: {n_params:,}")
    print(f"seq_features: {tuple(seq_kv.shape)} | pooled_features: {tuple(skip_sat.shape)} | SSL loss: {loss_val.item():.4f} {logs}")