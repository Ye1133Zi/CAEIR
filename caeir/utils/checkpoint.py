"""Read detector weights and write training checkpoints atomically."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def read_weights(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Expected a tensor state dictionary")
    return state


def load_detector(path: Path, device):
    from ..models.caeir import CAEIR

    model = CAEIR()
    state = read_weights(path)
    # Some checkpoints also store an unused text tower, router buffers and
    # duplicate names for the same three projections.
    for name in list(state):
        if name.startswith(("clip_text_encoder.", "text_proj.")):
            del state[name]
        elif name.endswith((".moe_layer.ema_expert_load", ".moe_layer.balance_bias")):
            del state[name]
        elif name.startswith(("linear_1.", "linear_2.", "linear_3.")):
            alias, param = name.split(".", 1)
            target = f"linear_lst.{int(alias[-1])-1}.{param}"
            if not torch.equal(state[name], state[target]):
                raise ValueError(f"Inconsistent projection weights: {name}")
            del state[name]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def save_checkpoint(model, destination: Path):
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(model.state_dict(), temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
