"""Fusion of CLIP and detector features for binary classification."""
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F
from flash_attn.modules.mha import MHA

from .backbone import Backbone
from .vision_encoder import VisionTower
from ..utils.config import INPUT_SIZES


class View(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.view(*self.shape)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, causal=False):
        super().__init__()
        self.attn = MHA(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, causal=causal)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attn(x)))
        return self.norm2(x + self.dropout(self.ffn(x)))


class BridgeProjection(nn.Module):
    def __init__(self, hidden_size, bridge_adapter_dim, seq_len=3051):
        super().__init__()
        self.hidden_size = hidden_size
        self.seq_len = seq_len

        self.bridge_adapter_proj = nn.Sequential(
            View(-1, self.hidden_size), nn.Linear(self.hidden_size, 1), nn.LayerNorm(1)
        )

        self.bridge_adapter_reduction = nn.Sequential(
            nn.Linear(self.seq_len, bridge_adapter_dim), nn.LayerNorm(bridge_adapter_dim)
        )

    def forward(self, x, batch_size):
        x = self.bridge_adapter_proj(x)
        x = x.view(batch_size, -1)
        x = self.bridge_adapter_reduction(x)
        return x


def projection(dim):
    return nn.Sequential(nn.Linear(dim, 1024), nn.LayerNorm(1024))


def bridge_grid(tokens, target):
    if tokens.size(1) == target * target:
        return tokens
    side = isqrt(tokens.size(1))
    grid = tokens.transpose(1, 2).unflatten(-1, (side, side))
    grid = F.interpolate(grid, size=(target, target), mode="bilinear", align_corners=False)
    return grid.flatten(2).transpose(1, 2)


class CAEIR(nn.Module):
    """Binary face forgery detector. Input is a CLIP-normalized RGB batch."""

    def __init__(self, *, pretrained_vit=False):
        super().__init__()
        self.clip_vision_encoder = VisionTower()
        self.deepfake_encoder = Backbone(pretrained_vit)
        self.deepfake_proj = projection(384)
        self.vision_proj = projection(1024)
        self.clip_vision_alpha = nn.Parameter(torch.tensor(0.5))
        self.clip_text_alpha = nn.Parameter(torch.tensor(4.0))
        self.bridge_adapter = nn.ModuleList(TransformerEncoderBlock(64, 4, 32) for _ in range(3))
        self.linear_lst = nn.ModuleList(nn.Linear(384, 64) for _ in range(3))
        self.clip_reduction = nn.Linear(1024, 64)
        self.bridge_adapter_proj = BridgeProjection(64, 128)
        self.output = nn.Linear(2176, 2)
        for module in (self.vision_proj, self.output, self.bridge_adapter_proj):
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=0.01)
                    nn.init.zeros_(layer.bias)

    def forward(self, images, *, vision=None):
        height, width = images.shape[-2:]
        if height != width or width not in INPUT_SIZES:
            raise ValueError(f"Expected square inputs with side length in {INPUT_SIZES}")
        if vision is None:
            vision = self.clip_vision_encoder(images)
        visual_cls = self.clip_vision_alpha * self.vision_proj(vision)[:, 0]
        cls, features, routes = self.deepfake_encoder(images)
        patches = bridge_grid(self.clip_reduction(vision[:, 1:]), 24)
        bridge = None
        for proj, block, feature in zip(self.linear_lst, self.bridge_adapter, features):
            parts = [bridge_grid(proj(feature), 21), patches]
            if bridge is not None:
                parts.insert(0, bridge.transpose(0, 1))
            # Preserve the sequence-first layout used by the detector checkpoints.
            bridge = block(torch.cat(parts, dim=1).transpose(0, 1))
        adapted = self.clip_text_alpha * self.bridge_adapter_proj(bridge, len(images))
        logits = self.output(torch.cat([visual_cls, adapted, self.deepfake_proj(cls)], dim=1))
        return logits, routes
