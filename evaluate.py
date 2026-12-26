"""Evaluate a labeled collection of face sequences."""
import argparse
import csv
import json
from pathlib import Path

import torch

from caeir.utils.metrics import evaluate
from caeir.utils.checkpoint import load_detector
from caeir.utils.config import add_input_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    add_input_size(parser)
    parser.add_argument("--scores", type=Path, help="Optional per-video CSV file")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_detector(args.checkpoint, device)
    metrics, rows = evaluate(model, args.labels, args.batch_size, args.input_size)
    if args.scores:
        with args.scores.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["video_id", "label", "score"])
            writer.writerows(rows)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
