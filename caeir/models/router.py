"""Route each sample using expert evidence and the class token."""
import torch
from torch import nn

from .experts import CNNExpertWrapper, ScanExpert, SS1D, TransformerExpertWrapper
from .interaction import ExpertInteraction


class Router(nn.Module):
    def __init__(self, in_ch: int, num_experts: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_ch, num_experts, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class InteractionLayer(nn.Module):
    """Compute all expert responses, then inject the highest-ranked response."""

    def __init__(self, dim):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                CNNExpertWrapper(dim),
                TransformerExpertWrapper(dim),
                ScanExpert(SS1D(dim, low_dim=dim // 2), "horizontal"),
                ScanExpert(SS1D(dim, low_dim=dim // 2), "vertical"),
            ]
        )
        self.gate = Router(dim, 4)
        self.expert_interaction = ExpertInteraction(dim, 4, num_heads=4, dropout=0.1)

    def forward(self, tokens):
        patches = tokens[:, 1:]
        responses = [expert(patches) for expert in self.experts]
        evidence = torch.stack([x.mean(dim=1) for x in responses], dim=1)
        logits, modulation = self.expert_interaction(evidence)
        probs = (self.gate(tokens[:, 0]).float() + 0.1 * logits).softmax(dim=1)
        winner = probs.topk(1, dim=1).indices
        weights = torch.zeros_like(probs).scatter(1, winner, probs.gather(1, winner))
        result = torch.zeros_like(patches)
        for i, response in enumerate(responses):
            gain = 1 + 0.075 * modulation[:, i, None, None]
            result = result + response * gain * weights[:, i, None, None]
        return result, probs
