"""Image sizes and training options."""
import argparse
import math
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "caeir.yaml"
DEFAULT_CROP_SIZE = 224
DEFAULT_INPUT_SIZE = 336
INPUT_SIZES = (224, 336, 448)


def add_crop_size(parser, default=DEFAULT_CROP_SIZE):
    parser.add_argument(
        "--crop-size", type=int, choices=(224, 336, 380, 448),
        default=default, help="SBI crop size in pixels",
    )


def add_input_size(parser):
    parser.add_argument(
        "--input-size", type=int, choices=INPUT_SIZES,
        default=DEFAULT_INPUT_SIZE, help="Detector input size in pixels",
    )


def training_args(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    config_args, _ = config_parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        description="Train CAEIR on paired face crops.",
        parents=[config_parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ffpp", type=Path, help="Prepared FF++ C23 root for online SBI")
    inputs.add_argument("--pairs", type=Path, help="Training pair manifest")
    parser.add_argument("--sbi-root", type=Path, help="SBI checkout for --ffpp")
    parser.add_argument("--vision-tower", type=Path, required=True, help="Vision weights")
    parser.add_argument("--output", type=Path, required=True, help="A new output directory")
    add_crop_size(parser, default=argparse.SUPPRESS)
    add_input_size(parser)
    fields = {
        "epochs": (int, "Training epochs"),
        "batch_pairs": (int, "Face pairs per batch"),
        "accumulation": (int, "Batches per optimizer step"),
        "workers": (int, "Data loader workers"),
        "learning_rate": (float, "Adam learning rate"),
        "balance_weight": (float, "Expert load-balancing loss coefficient"),
    }
    try:
        config = yaml.safe_load(config_args.config.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not isinstance(config, dict) or config.keys() != fields.keys():
        parser.error("Configuration must contain exactly these keys: " + ", ".join(fields))
    for key, (kind, description) in fields.items():
        value = config[key]
        accepted = (int,) if kind is int else (int, float)
        if type(value) not in accepted:
            parser.error(f"Invalid value for {key} in {config_args.config}")
        parser.add_argument("--" + key.replace("_", "-"), type=kind, default=value, help=description)
    args = parser.parse_args(argv)
    if args.sbi_root and not args.ffpp:
        parser.error("--sbi-root requires --ffpp")
    if hasattr(args, "crop_size") and not args.ffpp:
        parser.error("--crop-size requires --ffpp")
    if not hasattr(args, "crop_size"):
        args.crop_size = DEFAULT_CROP_SIZE
    if min(args.batch_pairs, args.epochs, args.accumulation) < 1 or args.workers < 0:
        parser.error("Batch pairs, accumulation and epochs must be positive, workers nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be positive and finite")
    if not math.isfinite(args.balance_weight) or args.balance_weight < 0:
        parser.error("Balance weight must be nonnegative and finite")
    if args.output.exists():
        parser.error("Use a new output directory")
    return args
