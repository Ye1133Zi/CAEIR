"""Fine-tune language adapters and the detector evidence projector."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

from caeir.datasets.faces import face, relative_file
from caeir.explanation.loading import build_explainer, save_adapter
from caeir.utils.config import DEFAULT_INPUT_SIZE, add_input_size


class Conversations(Dataset):
    """Read prepared LLaVA conversations, one face per dialogue."""

    def __init__(self, path, root, input_size=DEFAULT_INPUT_SIZE):
        self.input_size = input_size
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list) or not records:
            raise ValueError("Expected a nonempty JSON array")
        self.samples = []
        for index, record in enumerate(records):
            turns = record["conversations"]
            if not turns or len(turns) % 2:
                raise ValueError(f"Expected complete question/answer pairs at row {index}")
            dialogue = []
            for user, assistant in zip(turns[::2], turns[1::2]):
                if (user["from"], assistant["from"]) != ("human", "gpt"):
                    raise ValueError(f"Invalid conversation roles at row {index}")
                question = user["value"].replace("<image>", "").replace("<deepfake>", "").strip()
                answer = assistant["value"].strip()
                if not question or not answer:
                    raise ValueError(f"Empty message at row {index}")
                dialogue.append((question, answer))
            weight = float(record.get("loss_sample_weight", 1.0))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"Invalid sample weight at row {index}")
            self.samples.append((relative_file(root, record["image"]), dialogue, weight))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, dialogue, weight = self.samples[index]
        return face(path, self.input_size), dialogue, weight


def collate(samples):
    images, dialogues, weights = zip(*samples)
    return torch.stack(images), dialogues, torch.tensor(weights)


def train(model, loader, args):
    device = next(model.detector.parameters()).device
    parameters = [p for p in model.language.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("No trainable language adapters")
    groups = [
        {"params": parameters, "lr": args.learning_rate},
        {"params": model.connector.deepfake_projector.parameters(), "lr": args.projector_lr},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    steps = math.ceil(len(loader) / args.accumulation) * args.epochs
    warmup = min(steps - 1, math.ceil(0.1 * steps))
    schedule = get_cosine_schedule_with_warmup(optimizer, warmup, steps)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        total = 0.0
        for step, (images, dialogues, weights) in enumerate(loader):
            loss = model(images.to(device), dialogues, weights, args.label_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite language loss")
            start = step - step % args.accumulation
            window = min(args.accumulation, len(loader) - start)
            (loss / window).backward()
            total += loss.detach().item()
            if (step + 1) % args.accumulation == 0 or step + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
        print(json.dumps({"epoch": epoch + 1, "loss": total / len(loader)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--init-adapter", type=Path, help="Existing adapter and projectors")
    initial.add_argument("--init-projectors", type=Path, help="Initial projector directory")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    add_input_size(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-7)
    parser.add_argument("--projector-lr", type=float, default=1e-5)
    parser.add_argument("--label-weight", type=float, default=6.0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if min(args.epochs, args.batch_size, args.accumulation) < 1:
        parser.error("Epochs, batch size and accumulation must be positive")
    if not all(
        math.isfinite(v) and v > 0
        for v in (args.learning_rate, args.projector_lr, args.label_weight)
    ):
        parser.error("Learning rates and label weight must be finite and positive")
    dataset = Conversations(args.data, args.image_root, args.input_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    model = build_explainer(
        args.base,
        args.checkpoint,
        args.init_adapter,
        trainable=True,
        init_projectors=args.init_projectors,
    )
    train(model, loader, args)
    save_adapter(model, args.output)


if __name__ == "__main__":
    main()
