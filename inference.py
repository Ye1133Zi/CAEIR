"""Predict the forgery score of one face crop."""
import argparse
from pathlib import Path
import torch
from caeir.datasets.faces import face
from caeir.utils.checkpoint import load_detector
from caeir.utils.config import add_input_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--face", type=Path, required=True)
    add_input_size(parser)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_detector(args.checkpoint, device)
    with torch.inference_mode():
        logits, _ = model(face(args.face, args.input_size).unsqueeze(0).to(device))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite prediction")
        print(f"fake_probability={logits.softmax(-1)[0, 1].item():.8f}")


if __name__ == "__main__":
    main()
