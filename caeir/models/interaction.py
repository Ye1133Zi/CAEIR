"""Exchange evidence across the four experts for each face."""
from typing import Tuple

import torch
from torch import nn


class ExpertInteraction(nn.Module):
    """Lightweight interaction module over heterogeneous expert evidence nodes."""

    def __init__(self, embed_dim: int, num_experts: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.num_experts = num_experts
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=max(int(num_heads), 1),
            dropout=float(dropout),
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = max(embed_dim // 2, 64)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.logit_proj = nn.Linear(embed_dim, 1)
        self.feature_proj = nn.Linear(embed_dim, 1)
        nn.init.normal_(self.logit_proj.weight, std=0.01)
        nn.init.zeros_(self.logit_proj.bias)
        nn.init.normal_(self.feature_proj.weight, std=0.01)
        nn.init.zeros_(self.feature_proj.bias)

    def forward(self, expert_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if expert_tokens.ndim != 3:
            raise ValueError(
                f"ExpertInteraction expects [B, E, C], got shape={tuple(expert_tokens.shape)}"
            )
        tokens = self.norm1(expert_tokens.float())
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        interacted = expert_tokens.float() + attn_out
        interacted = interacted + self.mlp(self.norm2(interacted))
        logit_delta = self.logit_proj(interacted).squeeze(-1)
        logit_delta = logit_delta - logit_delta.mean(dim=1, keepdim=True)
        feature_delta = torch.tanh(self.feature_proj(interacted).squeeze(-1))
        return logit_delta, feature_delta
