"""Frozen CLIP vision encoder."""
import torch
from torch import nn
from timm.layers import resample_abs_pos_embed
from transformers import CLIPVisionConfig, CLIPVisionModel


class VisionTower(nn.Module):
    def __init__(self):
        super().__init__()
        config = CLIPVisionConfig(
            image_size=336,
            patch_size=14,
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
        )
        self.model = CLIPVisionModel(config).requires_grad_(False)

    def forward(self, images):
        if images.shape[-1] == self.model.config.image_size:
            return self.model(images, output_hidden_states=True).hidden_states[-2]

        vision = self.model.vision_model
        embed = vision.embeddings
        patches = embed.patch_embedding(images.to(embed.patch_embedding.weight.dtype))
        positions = resample_abs_pos_embed(
            embed.position_embedding.weight.unsqueeze(0), patches.shape[-2:]
        )
        cls = embed.class_embedding.expand(len(images), 1, -1)
        tokens = torch.cat([cls, patches.flatten(2).transpose(1, 2)], dim=1)
        hidden = vision.pre_layrnorm(tokens + positions)
        return vision.encoder(inputs_embeds=hidden, output_hidden_states=True).hidden_states[-2]
