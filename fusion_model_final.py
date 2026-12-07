"""F2-only Exo + Mocap + Text concatenation fusion model.

This module intentionally contains only the selected F2 temporal representation.
Its state-dict parameter names and forward signature match FusionNet("F2") in
fusion_model.py so the architecture can be checked against the experiment model.
"""

import torch
from torch import nn

MODALITIES = ("exo", "mocap", "text")


def collate(items):
    """Dynamically pad Exo sequences within each batch; retain valid-frame mask."""
    batch_size = len(items)
    max_frames = max(len(item["exo"]) for item in items)
    exo = torch.zeros(batch_size, max_frames, 512, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_frames, dtype=torch.bool)
    mocap = torch.empty(batch_size, 32, dtype=torch.float32)
    text = torch.empty(batch_size, 384, dtype=torch.float32)
    labels = torch.empty(batch_size, dtype=torch.long)

    for i, item in enumerate(items):
        n_frames = len(item["exo"])
        if n_frames < 1:
            raise ValueError("Each Exo sequence must contain at least one valid frame.")
        exo[i, :n_frames] = torch.as_tensor(item["exo"], dtype=torch.float32)
        mask[i, :n_frames] = True
        mocap[i] = torch.as_tensor(item["mocap"], dtype=torch.float32)
        text[i] = torch.as_tensor(item["text"], dtype=torch.float32)
        labels[i] = int(item["label"])

    return exo, mask, mocap, text, labels


def masked_mean(values, mask):
    mask_3d = mask.unsqueeze(-1)
    summed = values.masked_fill(~mask_3d, 0.0).sum(dim=1)
    counts = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return summed / counts


def masked_std(values, mask):
    mean = masked_mean(values, mask)
    variance = masked_mean((values - mean.unsqueeze(1)).square(), mask)
    return torch.where(
        variance > 0,
        torch.sqrt(variance.clamp_min(1e-8)),
        torch.zeros_like(variance),
    )


def half_delta(values, mask):
    """Last-half mean minus first-half mean; ignore middle frame if length is odd."""
    lengths = mask.sum(dim=1, keepdim=True)
    frame_indices = torch.arange(values.shape[1], device=values.device).unsqueeze(0)
    half = lengths // 2
    last_half = masked_mean(values, mask & (frame_indices >= lengths - half))
    first_half = masked_mean(values, mask & (frame_indices < half))
    return last_half - first_half


class ExoEncoderF2(nn.Module):
    """512-d ResNet frame features -> F2 mean/std/half-difference -> 32-d."""

    def __init__(self):
        super().__init__()
        self.frame = nn.Sequential(
            nn.Linear(512, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
        )
        self.out = nn.Sequential(
            nn.Linear(96, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.35),
        )

    def forward(self, exo, mask):
        hidden = self.frame(exo)
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0.0)
        pooled = torch.cat(
            [
                masked_mean(hidden, mask),
                masked_std(hidden, mask),
                half_delta(hidden, mask),
            ],
            dim=1,
        )
        return self.out(pooled)


class F2FusionNet(nn.Module):
    """Selected 96-d Exo + cached M3 + MiniLM concatenation classifier."""

    def __init__(self):
        super().__init__()
        self.exo = ExoEncoderF2()
        # M3 embeddings already passed through its LayerNorm + ReLU output block.
        self.mocap = nn.Dropout(0.35)
        self.text = nn.Sequential(
            nn.Linear(384, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.35),
        )
        self.head = nn.Sequential(
            nn.Linear(96, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(32, 8),
        )

    def forward(self, exo, mask, mocap, text):
        exo_embedding = self.exo(exo, mask)
        mocap_embedding = self.mocap(mocap)
        text_embedding = self.text(text)
        fused = torch.cat([exo_embedding, mocap_embedding, text_embedding], dim=1)
        return self.head(fused)
