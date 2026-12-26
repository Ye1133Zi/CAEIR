"""Combine a pretrained image projection with a new detector evidence projection."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from caeir.explanation.connector import Connector
from caeir.explanation.loading import base_config, tensors


def initialize(base, output, seed):
    config = base_config(base)
    if getattr(config, "caeir_merged", False):
        raise ValueError("Use an unmerged base to initialize projectors")
    prefix = "model.mm_projector."
    weights = {
        key.removeprefix(prefix): value
        for key, value in tensors(base, lambda k: k.startswith(prefix))
    }
    if not weights:
        raise ValueError("Missing image projector in the base model")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        connector = Connector(config.hidden_size)
    connector.mm_projector.load_state_dict(weights, strict=True)
    output.mkdir(parents=True, exist_ok=False)
    save_file(connector.state_dict(), str(output / "projectors.safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    initialize(args.base, args.output, args.seed)


if __name__ == "__main__":
    main()
