import torch
import torch.nn as nn
import torch.nn.functional as F

class LIFSpikeBlock(nn.Module):
    """
    LIF block, made of Leaky-Integrate-and-Fire neurons.
    Used to implement Spiking NNs.
    """

    def __init__(
        self,
        d_model: int, # number of neurons
        beta: float = 0.85,
        threshold: float = 1.0, # activation threshold
        surrogate_scale: float = 4.0
    ):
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
    Encoder for weather series
    masking -> proj + pos_emb -> LIF and Transformer -> pooled + recon
    """

    def __init__(
        self,
        in_features: int,
        d_model: int = 128,
        max_len: int = 366, # a year: we can shorten it
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        beta: float = 0.85,
        threshold: float = 1.0,
        surrogate_scale: float = 4.0
    ):
        super().__init__()
        self.in_features = in_features
        self.d_model = d_model

        self.mask_token = nn.Parameter(torch.zeros(1,1,in_features))
        nn.init.normal_(self.mask_token, std = 0.02)

        self.in_proj = nn.Linear(in_features, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.lif_block = LIFSpikeBlock(
            d_model = d_model,
            beta = beta,
            threshold = threshold,
            surrogate_scale = surrogate_scale
        )

        encoder = nn.TransformerEncoderLayer(
            d_model = d_model,
            nhead = nhead,
            dim_feedforward = d_model * nhead,
            dropout = dropout,
            activation = "gelu",
            batch_first = True,
            norm_first = True
        )
        self.transformer = nn.TransformerEncoder(encoder, num_layers = num_layers)
        self.out_proj = nn.Linear(2 * d_model, d_model)
        self.out_norm = nn.LayerNorm(d_model)

        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, in_features)
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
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

        if src_key_padding_mask is not None:
            valid = (~src_key_padding_mask).unsqueeze(-1).float()
            pooled = (seq_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            pooled = seq_out.mean(dim=1)

        recon = self.recon_head(seq_out)
        return {
            "seq_out": seq_out,  # (B, T, d_model)
            "pooled": pooled,    # (B, d_model)
            "recon": recon,      # (B, T, in_features)
        }

class SqueezeExcitation1D(nn.Module):
    
    def __init__(self, d_model: int, reduction: int = 4):
        
        super().__init__()
        hidden = max(8, d_model // reduction)
        self.gate = nn.Sequential(
            nn.Linear(d_model, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, d_model, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)

class SoilStaticEncoder(nn.Module):
    """
    Static data encoder (soil and crop)
    MLP -> SE
    """

    def __init__(
        self,
        num_static_features: int,
        num_crops: int = 1,
        d_model: int = 128,
        crop_emb_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.crop_embedding = nn.Embedding(num_crops, crop_emb_dim)
        in_dim = num_static_features + crop_emb_dim

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.se = SqueezeExcitation1D(d_model=d_model)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, static_x: torch.Tensor, crop_id: torch.Tensor) -> torch.Tensor:

        crop_emb = self.crop_embedding(crop_id)
        feat = torch.cat([static_x, crop_emb], dim=-1)
        h = self.se(self.mlp(feat))

        return self.out_norm(h)  # (B, d_model)

class WeatherSoilSelfSupervised(nn.Module):
    """
    Modulo congiunto per self-supervised pre-training:
    - Ricostruzione mascherata su weather
    - Allineamento contrastivo (InfoNCE) tra rappresentazione weather e soil
    """

    def __init__(
        self,
        weather_encoder: WeatherMaskedEncoder,
        soil_encoder: SoilStaticEncoder,
        proj_dim: int = 64,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.weather_encoder = weather_encoder
        self.soil_encoder = soil_encoder
        self.temperature = temperature

        d_w = weather_encoder.d_model
        d_s = soil_encoder.out_norm.normalized_shape[0]

        self.weather_proj = nn.Sequential(
            nn.Linear(d_w, d_w),
            nn.GELU(),
            nn.Linear(d_w, proj_dim),
        )
        self.soil_proj = nn.Sequential(
            nn.Linear(d_s, d_s),
            nn.GELU(),
            nn.Linear(d_s, proj_dim),
        )

    def contrastive_loss(self, w_emb: torch.Tensor, s_emb: torch.Tensor) -> torch.Tensor:

        z_w = F.normalize(self.weather_proj(w_emb), dim=-1)
        z_s = F.normalize(self.soil_proj(s_emb), dim=-1)

        logits = (z_w @ z_s.T) / self.temperature
        labels = torch.arange(z_w.size(0), device = z_w.device)
        loss_w2s = F.cross_entropy(logits, labels)
        loss_s2w = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_w2s + loss_s2w)

    def forward(
        self,
        weather_x: torch.Tensor,
        static_x: torch.Tensor,
        crop_id: torch.Tensor,
        mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        contrastive_weight: float = 0.1,
    ) -> dict[str, torch.Tensor]:
        
        w_out = self.weather_encoder(
            x = weather_x,
            mask = mask,
            src_key_padding_mask = src_key_padding_mask,
        )
        s_out = self.soil_encoder(static_x = static_x, crop_id = crop_id)
 
        if mask is not None:
            mask_exp = mask.unsqueeze(-1).expand_as(weather_x) if mask.dim() == 2 else mask
            recon_loss = F.mse_loss(w_out["recon"][mask_exp], weather_x[mask_exp])
        else: recon_loss = F.mse_loss(w_out["recon"], weather_x)

        contr_loss = self.contrastive_loss(w_out["pooled"], s_out)
        total_loss = recon_loss + contrastive_weight * contr_loss

        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "contrastive_loss": contr_loss,
            "weather_pooled": w_out["pooled"],
            "soil_out": s_out,
        }