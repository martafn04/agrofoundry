import os, torch, pandas as pd, numpy as np
import torch.nn as nn
from torch.utils.data import Dataset
from tqdm.auto import tqdm

WEATHER_COLS = ["ssrd", "t2m", "tp", "swv", "vpd", "tmax"]

if torch.cuda.is_available(): DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available(): DEVICE = torch.device("mps")
else: DEVICE = torch.device("cpu")

PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINTS = os.path.join(PATH, "checkpoints")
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

        years = sorted([os.path.join(weather_path, y)
            for y in os.listdir(weather_path) if os.path.isdir(os.path.join(weather_path, y))])
        self.columns = ["field_id", "valid_time", *WEATHER_COLS]

        self.paths = dict()
        self.offsets = dict()
        self.valid_times = dict()
        self.order = dict()

        preproc = os.path.join(CHECKPOINTS, "preprocessed")
        os.makedirs(preproc, exist_ok=True)

        for y in tqdm(years, desc="Preprocessing weather", unit="year"):

            year = os.path.basename(y)
            val_path = os.path.join(preproc, f"{year}_values.npy")
            offset_path = os.path.join(preproc, f"{year}_offsets.npy")
            time_path = os.path.join(preproc, f"{year}_times.npy")

            w = pd.read_parquet(y, columns=self.columns, engine="pyarrow")
            if w.empty: del w; continue

            w.valid_time = pd.to_datetime(w.valid_time)
            w = w.sort_values(["field_id", "valid_time"])
            fids = w["field_id"].to_numpy()
            vals = w[WEATHER_COLS].to_numpy(dtype=np.float16)
            times = w["valid_time"].to_numpy(dtype="datetime64[ns]")

            change_idx = np.flatnonzero(fids[1:] != fids[:-1]) + 1
            starts = np.concatenate(([0], change_idx))
            ends = np.concatenate((change_idx, [len(fids)]))
            lengths = dict(zip(fids[starts], ends - starts)) if len(fids) else {}
            counts = np.array([lengths.get(fid, 0) for fid in self.field_ids],dtype=np.int64)
            offsets = np.concatenate([0, np.cumsum(lengths)])

            self.order = {fid: i for i, fid in enumerate(w["field_id"])}

            if len(fids):
                group_order = sorted(range(len(starts)), key=lambda i: lengths[fids[starts[i]]])
