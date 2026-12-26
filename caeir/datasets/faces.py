"""Input contracts for aligned RGB faces and paired SBI crops."""
import csv
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import CLIPImageProcessor

_processor = CLIPImageProcessor(size=336, crop_size=336)


def face(path):
    with Image.open(path) as image:
        return _processor(images=image.convert("RGB"), return_tensors="pt").pixel_values[0]


def preprocess(crops):
    if not isinstance(crops, torch.Tensor) or crops.ndim != 4 or crops.shape[1] != 3:
        raise ValueError("Expected RGB crops with shape [N,3,H,W]")
    if crops.dtype == torch.uint8:
        pixels = crops
    elif (
        crops.is_floating_point()
        and torch.isfinite(crops).all()
        and crops.min() >= 0
        and crops.max() <= 1
    ):
        pixels = (crops.float() * 255).to(torch.uint8)
    else:
        raise ValueError("Expected uint8 or finite floating-point crops in [0,1]")
    images = [Image.fromarray(x) for x in pixels.permute(0, 2, 3, 1).numpy()]
    return _processor(images=images, return_tensors="pt").pixel_values


def relative_file(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Invalid input file: {name}")
    return path


class FacePairs(Dataset):
    def __init__(self, manifest: Path):
        with manifest.open(newline="", encoding="utf-8") as stream:
            self.pairs = [
                (
                    relative_file(manifest.parent, row["real"]),
                    relative_file(manifest.parent, row["fake"]),
                )
                for row in csv.DictReader(stream)
            ]
        if not self.pairs or any(a == b for a, b in self.pairs):
            raise ValueError("Expected nonempty, distinct real and fake face pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        real, fake = self.pairs[index]
        return face(real), face(fake)
