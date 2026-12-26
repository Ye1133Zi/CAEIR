"""ViT-S/16 with interaction layers in its last nine blocks."""
import torch
from torch import nn
from timm import create_model
from timm.layers import resample_abs_pos_embed

from .router import InteractionLayer


class Block(nn.Module):
    def __init__(self, vit_block, use_experts):
        super().__init__()
        self.vit_block = vit_block
        self.moe_layer = None
        if use_experts:
            self.moe_layer = InteractionLayer(384)
            self.norm = nn.LayerNorm(384)
            self.moe_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x = self.vit_block(x)
        if self.moe_layer is None:
            return x, None
        delta, probs = self.moe_layer(x)
        update = torch.cat([torch.zeros_like(x[:, :1]), self.norm(delta)], dim=1)
        return x + update * self.moe_scale, probs


class Backbone(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        vit = create_model("vit_small_patch16_224", pretrained=pretrained, img_size=336)
        self.patch_embeding = vit.patch_embed
        self.patch_embeding.strict_img_size = False
        self.cls_token = vit.cls_token
        self.pos_embed = vit.pos_embed
        self.pos_drop = vit.pos_drop
        self.blocks = nn.ModuleList(Block(block, i >= 3) for i, block in enumerate(vit.blocks))

    def forward(self, images):
        x = self.patch_embeding(images)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1)
        grid = self.patch_embeding.dynamic_feat_size(images.shape[-2:])
        positions = resample_abs_pos_embed(self.pos_embed, grid)
        x = self.pos_drop(x + positions)
        features, routes = [], []
        for i, block in enumerate(self.blocks):
            x, probs = block(x)
            if probs is not None:
                routes.append(probs)
            if i in (3, 7, 11):
                features.append(x[:, 1:])
        return x[:, 0], features, routes
