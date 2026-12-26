"""Adapters for a separate checkout of Self-Blended Images."""
import os
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Dataset

from .faces import preprocess
from ..utils.config import DEFAULT_CROP_SIZE, DEFAULT_INPUT_SIZE


DEFAULT_SBI = Path("third_party/SelfBlendedImages")


def sbi_source(root, filename):
    path = root.resolve() / "src" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Point --sbi-root to an SBI checkout.")
    return path


def retinaface():
    from retinaface.pre_trained_models import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = get_model("resnet50_2020-07-20", max_size=2048, device=device)
    detector.eval()
    return detector


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def load_training_split(root, ffpp, crop_size=DEFAULT_CROP_SIZE):
    module = sbi_source(root, "utils/sbi.py")
    source = str(module.parents[1])
    if source not in sys.path:
        sys.path.insert(0, source)
    with warnings.catch_warnings():
        from utils import sbi

    if Path(sbi.__file__).resolve() != module:
        raise ImportError("Another utils.sbi module was imported. Check your Python path.")

    ffpp = ffpp.resolve()
    c23 = ffpp / "original_sequences/youtube/c23"
    if not (ffpp / "train.json").is_file() or not all(
        (c23 / name).is_dir() for name in ("frames", "landmarks", "retina")
    ):
        raise ValueError(f"Expected train.json and prepared C23 data under {ffpp}")

    # SBI indexes a relative raw/ tree. Resolve its entries before removing the links.
    with TemporaryDirectory() as tmp, working_directory(tmp):
        view = Path("data/FaceForensics++")
        youtube = view / "original_sequences/youtube"
        youtube.mkdir(parents=True)
        (view / "train.json").symlink_to(ffpp / "train.json")
        raw = youtube / "raw"
        raw.symlink_to(c23, target_is_directory=True)
        dataset = sbi.SBI_Dataset(phase="train", image_size=crop_size, n_frames=8)
        dataset.image_list = [
            str(c23 / Path(item).relative_to(raw)) for item in dataset.image_list
        ]
    if not len(dataset):
        raise ValueError("No training frames with both landmarks and RetinaFace boxes")
    return dataset


class OnlinePairs(Dataset):
    def __init__(
        self, ffpp, sbi_root=DEFAULT_SBI, *,
        crop_size=DEFAULT_CROP_SIZE, input_size=DEFAULT_INPUT_SIZE,
    ):
        self.dataset = load_training_split(sbi_root, ffpp, crop_size)
        self.input_size = input_size

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        fake, real = self.dataset[index]
        crops = torch.from_numpy(np.stack([real, fake]))
        return preprocess(crops, self.input_size).unbind(0)
