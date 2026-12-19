from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 1. STADIO B: DUAL-PATH CROSS-ATTENTION FUSION (ispirato a CA-MFFNet)
# =====================================================================

class MultiHeadCrossAttentionBlock(nn.Module):
    """
    Singolo percorso di Cross-Attention Pre-LN ottimizzato con FlashAttention (SDPA):
      - Query (Q): modalità condizionante (Weather oppure Static Soil/Context)
      - Key, Value (K, V): sequenza satellitare della chioma (seq_sat: N, 26, 256)
    """

    def __init__(self, d_model: int = 256, nhead: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) deve essere divisibile per nhead ({nhead}).")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.resid_drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        kv_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        query: (N, T_q, D)
        key_value: (N, T_kv, D)
        kv_padding_mask: opzionale (N, T_kv) bool -> True dove il timestep satellitare è invalido
        """
        N, T_q, D = query.shape
        T_kv = key_value.size(1)

        q_in = self.norm_q(query)
        kv_in = self.norm_kv(key_value)

        q = self.q_proj(q_in).view(N, T_q, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(N, T_kv, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(N, T_kv, self.nhead, self.head_dim).transpose(1, 2)

        attn_mask = None
        if kv_padding_mask is not None:
            all_masked = kv_padding_mask.all(dim=1, keepdim=True)
            safe_kpm = kv_padding_mask & (~all_masked)
            # In SDPA booleana: True = partecipa all'attenzione, False = mascherato
            attn_mask = (~safe_kpm)[:, None, None, :]  # (N, 1, 1, T_kv)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(N, T_q, D)
        return self.out_norm(query + self.resid_drop(self.out_proj(attn_out)))


class DualPathCrossAttentionFusion(nn.Module):
    """
    Fonde i 3 rami facendo interagire fisicamente Meteo e Suolo con la risposta satellitare:
      - Path 1 (Weather -> Canopy): Q = seq_weather (N, 26 o 1, 256), K = V = seq_sat (N, 26, 256)
      - Path 2 (Static  -> Canopy): Q = static_feat (N, 1, 256),      K = V = seq_sat (N, 26, 256)
    Restituisce il vettore fuso `(N, 512)` pronto per il routing nel Mixture-of-Experts.
    """

    def __init__(self, d_model: int = 256, nhead: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model

        self.weather_cross_attn = MultiHeadCrossAttentionBlock(d_model=d_model, nhead=nhead, dropout=dropout)
        self.static_cross_attn = MultiHeadCrossAttentionBlock(d_model=d_model, nhead=nhead, dropout=dropout)

        # Pooling temporale leggero se seq_weather ha 26 finestre invece di 1 token
        self.weather_pool_score = nn.Linear(d_model, 1)

        # Proiezione congiunta (1 Linear layer come da Carta d'Identità del modello)
        self.fusion_proj = nn.Sequential(
            nn.Linear(2 * d_model, 2 * d_model, bias=True),
            nn.LayerNorm(2 * d_model),
            nn.GELU(),
        )

    def forward(
        self,
        seq_sat: torch.Tensor,
        seq_weather: torch.Tensor,
        static_feat: torch.Tensor,
        sat_invalid_mask: Optional[torch.Tensor] = None,
        weather_invalid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Normalizza la forma di seq_weather: accetta sia (N, 256) sia (N, T_w, 256)
        if seq_weather.dim() == 2:
            q_weather = seq_weather.unsqueeze(1)  # (N, 1, 256)
        else:
            q_weather = seq_weather               # (N, T_w, 256), es. T_w = 26

        q_static = static_feat.unsqueeze(1) if static_feat.dim() == 2 else static_feat  # (N, 1, 256)

        # Path 1: Weather Queries x Satellite Keys/Values
        fused_w_seq = self.weather_cross_attn(q_weather, seq_sat, kv_padding_mask=sat_invalid_mask)
        if fused_w_seq.size(1) == 1:
            fused_w = fused_w_seq.squeeze(1)  # (N, 256)
        else:
            w_logits = self.weather_pool_score(fused_w_seq).squeeze(-1)  # (N, T_w)
            if weather_invalid_mask is not None:
                all_m = weather_invalid_mask.all(dim=1, keepdim=True)
                w_logits = w_logits.masked_fill(weather_invalid_mask & (~all_m), -1e4)
            w_weights = F.softmax(w_logits.float(), dim=-1).to(fused_w_seq.dtype).unsqueeze(-1)
            fused_w = (fused_w_seq * w_weights).sum(dim=1)  # (N, 256)

        # Path 2: Static Soil/Context Query x Satellite Keys/Values
        fused_s = self.static_cross_attn(q_static, seq_sat, kv_padding_mask=sat_invalid_mask).squeeze(1)  # (N, 256)

        fused = torch.cat([fused_w, fused_s], dim=-1)  # (N, 512)
        return self.fusion_proj(fused)                 # (N, 512)


# =====================================================================
# 2. STADIO C1: HETEROGENEOUS TOP-2 SPARSE MoE (da STF-MoE, DDP-Safe)
# =====================================================================

class Expert0TwoLayerGELU(nn.Module):
    """Expert 0 (Medio - Smooth): 512 -> 256 -> 256, GELU, Dropout(0.2, 0.1)."""

    def __init__(self, in_dim: int = 512, d_model: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Expert1WideReLU(nn.Module):
    """Expert 1 (Largo - Interazioni non lineari complesse): 512 -> 512 -> 256, ReLU, Dropout(0.3)."""

    def __init__(self, in_dim: int = 512, d_model: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 2 * d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Expert2NarrowSiLU(nn.Module):
    """Expert 2 (Stretto - Variazioni sottili/locali): 512 -> 128 -> 256, SiLU, Dropout(0.1)."""

    def __init__(self, in_dim: int = 512, d_model: int = 256) -> None:
        super().__init__()
        narrow = d_model // 2
        self.fc1 = nn.Linear(in_dim, narrow)
        self.act1 = nn.SiLU()
        self.drop = nn.Dropout(0.1)
        self.fc2 = nn.Linear(narrow, d_model)
        self.act2 = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act2(self.fc2(self.drop(self.act1(self.fc1(x)))))


class Expert3SingleGELU(nn.Module):
    """Expert 3 (Rapido - Trend lineari/debolmente non lineari): 512 -> 256, GELU."""

    def __init__(self, in_dim: int = 512, d_model: int = 256) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, d_model)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.fc(x))


class Expert4DeepReLU(nn.Module):
    """Expert 4 (Profondo - Gerarchico a 3 layer): 512 -> 128 -> 128 -> 256, ReLU, Dropout(0.2)."""

    def __init__(self, in_dim: int = 512, d_model: int = 256) -> None:
        super().__init__()
        narrow = d_model // 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, narrow),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(narrow, narrow),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(narrow, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HeterogeneousSparseMoE(nn.Module):
    """
    Heterogeneous Mixture-of-Experts con Top-2 Sparse Gating (ispirato a STF-MoE):
      - Gating Network condizionata su `[fused_feat (512), static_feat (256)]` -> 768 -> 256 -> 5
      - Dispatch realmente sparso (ogni esperto elabora solo i campi assegnati dal Top-2)
      - DDP-Safe: se su una GPU un esperto riceve 0 campi, aggancia un termine nullo `0.0 * sum(p)`
        così `DistributedDataParallel(find_unused_parameters=False)` non va mai in deadlock NCCL.
      - Restituisce `moe_out (N, 256)`, `aux_load_loss` scalare e le statistiche di routing.
    """

    def __init__(
        self,
        in_dim: int = 512,
        context_dim: int = 256,
        d_model: int = 256,
        top_k: int = 2,
        renormalize_topk: bool = True,
    ) -> None:
        super().__init__()
        self.num_experts = 5
        self.top_k = top_k
        self.d_model = d_model
        self.renormalize_topk = renormalize_topk

        # Gating Network a 2 layer lineari + GELU (Eq. 2 STF-MoE, arricchita col contesto statico)
        self.gate = nn.Sequential(
            nn.Linear(in_dim + context_dim, d_model, bias=True),
            nn.GELU(),
            nn.Linear(d_model, self.num_experts, bias=True),
        )

        # Pool dei 5 Esperti Eterogenei (Eq. 5-9 STF-MoE)
        self.experts = nn.ModuleList(
            [
                Expert0TwoLayerGELU(in_dim=in_dim, d_model=d_model),
                Expert1WideReLU(in_dim=in_dim, d_model=d_model),
                Expert2NarrowSiLU(in_dim=in_dim, d_model=d_model),
                Expert3SingleGELU(in_dim=in_dim, d_model=d_model),
                Expert4DeepReLU(in_dim=in_dim, d_model=d_model),
            ]
        )

        # Expert Adapters lineari per standardizzare la scala dei 5 esperti (Eq. 3 STF-MoE)
        self.adapters = nn.ModuleList([nn.Linear(d_model, d_model, bias=True) for _ in range(self.num_experts)])

    def forward(
        self,
        fused_feat: torch.Tensor,
        static_feat: torch.Tensor,
        valid_field_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        fused_feat: (N, 512)
        static_feat: (N, 256)
        valid_field_mask: opzionale (N,) bool -> False per eventuali campi di padding nelle celle GDHY
        """
        N = fused_feat.size(0)
        dtype = fused_feat.dtype
        device = fused_feat.device

        gate_in = torch.cat([fused_feat, static_feat], dim=-1)  # (N, 768)
        gate_logits = self.gate(gate_in)                        # (N, 5)

        # Softmax in float32 per stabilità del routing e della load-balancing loss sotto bfloat16
        probs_fp32 = F.softmax(gate_logits.float(), dim=-1)     # (N, 5)
        topk_vals, topk_idx = torch.topk(probs_fp32, k=self.top_k, dim=-1)  # (N, 2)

        if self.renormalize_topk:
            topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            topk_weights = topk_vals

        moe_out = torch.zeros((N, self.d_model), device=device, dtype=dtype)

        # Esecuzione condizionale sparsa sui 5 esperti
        for e in range(self.num_experts):
            hit_mask = topk_idx == e              # (N, 2)
            token_mask = hit_mask.any(dim=-1)     # (N,)

            if token_mask.any():
                x_e = fused_feat[token_mask]
                out_e = self.adapters[e](self.experts[e](x_e))  # (N_e, 256)
                w_e = (topk_weights * hit_mask.float()).sum(dim=-1, keepdim=True)[token_mask]  # (N_e, 1)
                moe_out[token_mask] = moe_out[token_mask] + out_e * w_e.to(out_e.dtype)
            elif self.training:
                # Salvaguardia DDP: mantiene tutti i parametri nel grafo autograd con gradiente 0
                dummy = sum(p.sum() for p in self.experts[e].parameters()) + sum(
                    p.sum() for p in self.adapters[e].parameters()
                )
                moe_out = moe_out + (dummy * 0.0).to(dtype)

        # Switch-style Load Balancing Auxiliary Loss (calcolata solo sui campi reali, non sul padding)
        if valid_field_mask is not None and valid_field_mask.any():
            valid_probs = probs_fp32[valid_field_mask]
            valid_topk = topk_idx[valid_field_mask]
        else:
            valid_probs = probs_fp32
            valid_topk = topk_idx

        mean_prob_per_expert = valid_probs.mean(dim=0)  # P_e: (5,) differenziabile
        dispatch_frac = F.one_hot(valid_topk, num_classes=self.num_experts).float().mean(dim=(0, 1))  # f_e: (5,)
        aux_loss = self.num_experts * torch.sum(dispatch_frac * mean_prob_per_expert)

        return moe_out, aux_loss, probs_fp32.detach()


# =====================================================================
# 3. STADIO C2: REGRESSION HEAD CON OUTER SKIP CONNECTIONS A 4 VIE
# =====================================================================

class YieldRegressionHead(nn.Module):
    """
    Integra l'uscita del MoE con le 3 Outer Skip Connections globali:
      `[moe_out (256), skip_sat (256), skip_weather (256), skip_static (256)]` -> `1024`
      Linear(1024 -> 512) + LN + GELU + Drop(0.2)
      Linear(512  -> 256) + LN + GELU + Drop(0.1)
      Linear(256  -> 1)   -> resa predetta del singolo campo y_hat_i [t/ha]
    """

    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * d_model, 2 * d_model, bias=True),
            nn.LayerNorm(2 * d_model),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(2 * d_model, d_model, bias=True),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, 1, bias=True),
        )

    def forward(
        self,
        moe_out: torch.Tensor,
        skip_sat: torch.Tensor,
        skip_weather: torch.Tensor,
        skip_static: torch.Tensor,
    ) -> torch.Tensor:
        concat_feat = torch.cat([moe_out, skip_sat, skip_weather, skip_static], dim=-1)  # (N, 1024)
        return self.mlp(concat_feat).squeeze(-1)  # (N,)


# =====================================================================
# 4. MODULO UNIFICATO FUSION + MoE + REGRESSION HEAD (Supporta 2D e MIL 3D)
# =====================================================================

class FusionMoEYieldPredictor(nn.Module):
    """
    Assembla Stadio B (Dual-Path Cross-Attention) + Stadio C (Sparse MoE + Skip Head).
    Accetta sia batch di singoli campi `(N, ...)` sia bag MIL per celle GDHY `(B, K, ...)`:
      - Se riceve `(N, ...)`, restituisce `field_yields` di forma `(N,)`
      - Se riceve `(B, K, ...)`, restituisce `field_yields` di forma `(B, K)`
    """

    def __init__(
        self,
        d_model: int = 256,
        cross_attn_heads: int = 4,
        top_k_experts: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.cross_fusion = DualPathCrossAttentionFusion(
            d_model=d_model,
            nhead=cross_attn_heads,
            dropout=dropout,
        )
        self.moe = HeterogeneousSparseMoE(
            in_dim=2 * d_model,
            context_dim=d_model,
            d_model=d_model,
            top_k=top_k_experts,
        )
        self.reg_head = YieldRegressionHead(d_model=d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        seq_sat: torch.Tensor,
        skip_sat: torch.Tensor,
        seq_weather: torch.Tensor,
        skip_weather: torch.Tensor,
        static_feat: torch.Tensor,
        sat_invalid_mask: Optional[torch.Tensor] = None,
        weather_invalid_mask: Optional[torch.Tensor] = None,
        valid_field_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        is_mil_bag = skip_sat.dim() == 3  # True se input è (B, K, 256)
        if is_mil_bag:
            B, K, D = skip_sat.shape
            N = B * K
            seq_sat_f = seq_sat.reshape(N, seq_sat.size(2), D)
            skip_sat_f = skip_sat.reshape(N, D)
            skip_weather_f = skip_weather.reshape(N, D)
            static_feat_f = static_feat.reshape(N, D)
            seq_weather_f = (
                seq_weather.reshape(N, D)
                if seq_weather.dim() == 3
                else seq_weather.reshape(N, seq_weather.size(2), D)
            )
            sat_inv_f = sat_invalid_mask.reshape(N, -1) if sat_invalid_mask is not None else None
            wea_inv_f = weather_invalid_mask.reshape(N, -1) if weather_invalid_mask is not None else None
            valid_f = valid_field_mask.reshape(N) if valid_field_mask is not None else None
        else:
            seq_sat_f = seq_sat
            skip_sat_f = skip_sat
            seq_weather_f = seq_weather
            skip_weather_f = skip_weather
            static_feat_f = static_feat
            sat_inv_f = sat_invalid_mask
            wea_inv_f = weather_invalid_mask
            valid_f = valid_field_mask

        # 1. Dual-Path Cross-Attention -> (N, 512)
        fused_512 = self.cross_fusion(
            seq_sat=seq_sat_f,
            seq_weather=seq_weather_f,
            static_feat=static_feat_f,
            sat_invalid_mask=sat_inv_f,
            weather_invalid_mask=wea_inv_f,
        )

        # 2. Heterogeneous Top-2 Sparse MoE -> (N, 256)
        moe_out, aux_loss, expert_probs = self.moe(
            fused_feat=fused_512,
            static_feat=static_feat_f,
            valid_field_mask=valid_f,
        )

        # 3. Outer Skip Connections + Regression Head -> (N,)
        field_yields = self.reg_head(
            moe_out=moe_out,
            skip_sat=skip_sat_f,
            skip_weather=skip_weather_f,
            skip_static=static_feat_f,
        )

        if is_mil_bag:
            field_yields = field_yields.view(B, K)
            expert_probs = expert_probs.view(B, K, -1)

        info = {"expert_usage_mean": expert_probs.mean(dim=tuple(range(expert_probs.dim() - 1)))}
        return field_yields, aux_loss, info


# =====================================================================
# 5. STADIO D: GDHY AREA-WEIGHTED MIL HUBER LOSS (+ MoE AUX LOSS)
# =====================================================================

class GDHYAreaWeightedHuberLoss(nn.Module):
    """
    Aggrega in modo differenziabile le predizioni dei singoli campi `y_hat_{b,i}` [t/ha]
    alla scala della cella GDHY (0.5° x 0.5°, ~55x55 km) prima di calcolare la Huber Loss:

      Y_hat_{b,cell} = (sum_{i=1}^K m_{b,i} * A_{b,i} * y_hat_{b,i}) / (sum_{i=1}^K m_{b,i} * A_{b,i})

    Modalità supportate:
      - `use_area_weights=True` (default): media ponderata esplicita con `area_ha` (esatta sia per
        campionamento uniforme, sia per celle con < K campi, sia per full-cell validation).
      - `use_area_weights=False`: media semplice sui campi validi (stimatore Hansen-Hurwitz non distorto
        quando il DataLoader campiona già i K campi con probabilità PPS proporzionale ad `area_ha`).
    """

    def __init__(
        self,
        huber_delta: float = 1.0,
        aux_loss_weight: float = 0.01,
        use_area_weights: bool = True,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.aux_loss_weight = aux_loss_weight
        self.use_area_weights = use_area_weights

    def aggregate_cell_yield(
        self,
        field_preds: torch.Tensor,
        area_ha: Optional[torch.Tensor] = None,
        valid_field_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        field_preds: (B, K) rese predette per campo [t/ha]
        area_ha: opzionale (B, K) superficie di ciascun campo [ha]
        valid_field_mask: opzionale (B, K) bool -> False per i campi di padding se la cella ha < K campi
        Restituisce: `cell_preds` (B,) in float32 [t/ha].
        """
        preds_fp32 = field_preds.float()

        if valid_field_mask is not None:
            mask_fp32 = valid_field_mask.float()
        else:
            mask_fp32 = torch.ones_like(preds_fp32)

        if self.use_area_weights and area_ha is not None:
            weights = area_ha.float().clamp_min(0.0) * mask_fp32
        else:
            weights = mask_fp32

        denom = weights.sum(dim=-1, keepdim=True)
        # Fallback di sicurezza se una riga avesse tutte aree nulle
        safe_weights = torch.where(denom > 1e-8, weights, mask_fp32.clamp_min(1e-8))
        safe_denom = safe_weights.sum(dim=-1).clamp_min(1e-8)

        return (preds_fp32 * safe_weights).sum(dim=-1) / safe_denom  # (B,)

    def forward(
        self,
        field_preds: torch.Tensor,
        target_gdhy: torch.Tensor,
        area_ha: Optional[torch.Tensor] = None,
        valid_field_mask: Optional[torch.Tensor] = None,
        moe_aux_loss: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        target_fp32 = target_gdhy.float().view(-1)
        cell_preds = self.aggregate_cell_yield(
            field_preds=field_preds,
            area_ha=area_ha,
            valid_field_mask=valid_field_mask,
        )

        huber = F.huber_loss(cell_preds, target_fp32, delta=self.huber_delta, reduction="mean")

        if moe_aux_loss is not None:
            aux = moe_aux_loss.float()
            total_loss = huber + self.aux_loss_weight * aux
            aux_val = float(aux.detach().item())
        else:
            total_loss = huber
            aux_val = 0.0

        with torch.no_grad():
            diff = cell_preds - target_fp32
            rmse = torch.sqrt(torch.mean(diff * diff)).item()
            mae = torch.mean(torch.abs(diff)).item()

        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_huber": float(huber.detach().item()),
            "loss_moe_aux": aux_val,
            "cell_rmse_tha": rmse,
            "cell_mae_tha": mae,
        }
        return total_loss, cell_preds, metrics


# =====================================================================
# 6. SMOKE TEST COMPLETO (MIL Bag B=4 celle x K=32 campi in bfloat16)
# =====================================================================

if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16_ok = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    predictor = FusionMoEYieldPredictor(d_model=256, cross_attn_heads=4, top_k_experts=2).to(dev)
    criterion = GDHYAreaWeightedHuberLoss(huber_delta=1.0, aux_loss_weight=0.01, use_area_weights=True)

    # Simula B=4 celle GDHY, ciascuna con un bag di K=32 campi di mais
    B_cells, K_fields, T_steps, D = 4, 32, 26, 256
    seq_sat_dummy = torch.randn(B_cells, K_fields, T_steps, D, device=dev)
    skip_sat_dummy = torch.randn(B_cells, K_fields, D, device=dev)

    # Simula output del Ramo 2 (funziona sia con (B, K, 26, 256) sia con (B, K, 1, 256))
    seq_weather_dummy = torch.randn(B_cells, K_fields, T_steps, D, device=dev)
    skip_weather_dummy = torch.randn(B_cells, K_fields, D, device=dev)

    # Simula output del Ramo 3 (StaticContextEncoder)
    static_dummy = torch.randn(B_cells, K_fields, D, device=dev)

    # Simula una cella GDHY marginale (cella 3) che contiene solo 12 campi reali + 20 di padding
    valid_fields = torch.ones((B_cells, K_fields), dtype=torch.bool, device=dev)
    valid_fields[3, 12:] = False

    areas_ha = torch.rand(B_cells, K_fields, device=dev) * 45.0 + 0.5  # Campi tra 0.5 e 45.5 ha
    y_gdhy = torch.tensor([9.8, 7.4, 11.2, 5.6], device=dev)           # Target GDHY [t/ha]

    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16_ok):
        y_fields, moe_aux, routing_info = predictor(
            seq_sat=seq_sat_dummy,
            skip_sat=skip_sat_dummy,
            seq_weather=seq_weather_dummy,
            skip_weather=skip_weather_dummy,
            static_feat=static_dummy,
            valid_field_mask=valid_fields,
        )
        loss, y_cells, logs = criterion(
            field_preds=y_fields,
            target_gdhy=y_gdhy,
            area_ha=areas_ha,
            valid_field_mask=valid_fields,
            moe_aux_loss=moe_aux,
        )

    loss.backward()

    # Verifica compatibilità DDP: NESSUN parametro con gradiente None o NaN
    missing_grads = [n for n, p in predictor.named_parameters() if p.requires_grad and p.grad is None]
    nan_grads = [n for n, p in predictor.named_parameters() if p.grad is not None and torch.isnan(p.grad).any()]
    n_params = sum(p.numel() for p in predictor.parameters() if p.requires_grad)

    print(f"Device: {dev} | bfloat16: {bf16_ok} | Parametri Fusion+MoE+Head: {n_params:,}")
    print(f"Rese singoli campi (B, K): {tuple(y_fields.shape)} | Rese aggregate cella (B,): {tuple(y_cells.shape)}")
    print(f"Uso medio 5 esperti: {[round(x, 3) for x in routing_info['expert_usage_mean'].tolist()]}")
    print(f"Metriche Loss: {logs}")
    print(f"DDP Check -> Parametri senza grad: {len(missing_grads)} | Parametri con NaN: {len(nan_grads)}")