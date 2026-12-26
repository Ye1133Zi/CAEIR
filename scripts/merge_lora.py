"""Export a CAEIR explanation base with language adapters merged for inference."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from caeir.explanation.loading import (
    TOWER,
    apply_lora,
    base_config,
    load_base,
    load_projectors,
    tensors,
)


@torch.no_grad()
def merge(base, adapter, output):
    if output.exists():
        raise FileExistsError(output)
    if getattr(base_config(base), "caeir_merged", False):
        raise ValueError("Cannot merge an adapter into an already merged model")
    language, tokenizer, connector, _ = load_base(base, None, "cpu", torch.float32)
    load_projectors(connector, adapter)
    model = apply_lora(language, adapter, trainable=False).merge_and_unload(safe_merge=True)
    model.config.caeir_merged = True
    model.config.name_or_path = ""
    state = model.state_dict()
    state.update(tensors(base, lambda k: k.startswith(TOWER)))
    for key, value in connector.state_dict().items():
        name = "model." + key if key.startswith("mm_projector.") else key
        state[name] = value
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        model.save_pretrained(tmp, state_dict=state, safe_serialization=True)
        tokenizer.save_pretrained(tmp)
        Path(tmp).rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    merge(args.base, args.adapter, args.output)


if __name__ == "__main__":
    main()
