"""Frozen CLIP vision encoder."""
from torch import nn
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
        return self.model(images, output_hidden_states=True).hidden_states[-2]
