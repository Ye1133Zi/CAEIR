"""Train the CAEIR detector on real and self-blended face pairs."""
import json

import torch
from torch.utils.data import DataLoader

from caeir.datasets.faces import FacePairs
from caeir.models.caeir import CAEIR
from caeir.utils.checkpoint import read_weights, save_checkpoint
from caeir.utils.config import training_args
from caeir.utils.losses import detection_loss


def train_epoch(model, batches, optimizer, accumulation, balance_weight):
    model.train()
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for step, (real, fake) in enumerate(batches, 1):
        images = torch.cat([real, fake]).to(device)
        labels = torch.arange(2, device=device).repeat_interleave(len(real))
        logits, routes = model(images)
        loss = detection_loss(logits, labels, routes, balance_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        (loss / accumulation).backward()
        total += loss.detach().item()
        if step % accumulation == 0 or step == len(batches):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return total / len(batches)


def main():
    args = training_args()
    if args.ffpp:
        from caeir.datasets.sbi import DEFAULT_SBI, OnlinePairs

        pairs = OnlinePairs(
            args.ffpp,
            args.sbi_root or DEFAULT_SBI,
            crop_size=args.crop_size,
            input_size=args.input_size,
        )
    else:
        pairs = FacePairs(args.pairs, args.input_size)
    batches = DataLoader(
        pairs,
        shuffle=True,
        batch_size=args.batch_pairs,
        drop_last=True,
        num_workers=args.workers,
    )
    if not len(batches):
        raise SystemExit("Provide at least one full batch of pairs")
    model = CAEIR(pretrained_vit=True)
    tower = {
        k.removeprefix("vision_tower."): v for k, v in read_weights(args.vision_tower).items()
    }
    model.clip_vision_encoder.model.load_state_dict(tower, strict=True)
    del tower
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, batches, optimizer, args.accumulation, args.balance_weight)
        print(json.dumps({"epoch": epoch, "train_loss": loss}), flush=True)
        save_checkpoint(model, args.output / "last.pth")


if __name__ == "__main__":
    main()
