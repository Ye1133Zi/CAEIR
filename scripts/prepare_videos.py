"""Convert Celeb-DF or a CSV of labeled videos to CAEIR evaluation tensors."""
import argparse
import csv
import re
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from caeir.datasets.faces import relative_file
from caeir.datasets.sbi import DEFAULT_SBI, retinaface, sbi_source
from caeir.utils.config import add_crop_size


def celeb_df_rows(root):
    with (root / "List_of_testing_videos.txt").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            label, name = line.strip().split(maxsplit=1)
            if label not in ("0", "1"):
                raise ValueError(f"Invalid Celeb-DF label for {name}")
            path = Path(name)
            if len(path.parts) == 2 and not (root / path).is_file():
                path = path.parent / "videos" / path.name
            yield path.stem, path, 1 - int(label)


def csv_rows(manifest):
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            yield row["video_id"], Path(row["path"]), int(row["label"])


def video_list(celeb_df, manifest):
    root = celeb_df or manifest.parent
    rows = celeb_df_rows(celeb_df) if celeb_df else csv_rows(manifest)
    videos = {}
    seen = set()
    for key, path, label in rows:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key.lower() == "labels":
            raise ValueError(f"Invalid video ID: {key}")
        if path.is_absolute() or label not in (0, 1):
            raise ValueError(f"Expected a relative path and binary label for {key}")
        video = relative_file(root, path)
        if key in videos or video in seen:
            raise ValueError(f"Repeated video ID or path: {key}")
        videos[key] = (video, label)
        seen.add(video)
    if {label for _, label in videos.values()} != {0, 1}:
        raise ValueError("Evaluation requires both real and fake videos")
    return videos


def prepare(args):
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    videos = video_list(args.celeb_df, args.manifest)
    extract = run_path(str(sbi_source(args.sbi_root, "inference/preprocess.py")))["extract_frames"]
    model = retinaface()
    size = (args.crop_size, args.crop_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        labels = {}
        for i, (key, (video, label)) in enumerate(videos.items(), 1):
            print(f"[{i}/{len(videos)}] {key}", flush=True)
            result = extract(str(video), args.frames, model, image_size=size)
            if len(result) != 2 or not result[0]:
                raise ValueError(f"No faces extracted from {video}")
            faces, indices = result
            tensor = torch.from_numpy(np.stack(faces))
            indices = [int(index) for index in indices]
            if (
                tensor.shape != (len(indices), 3, *size)
                or tensor.dtype != torch.uint8
                or indices != sorted(indices)
            ):
                raise ValueError(f"Unexpected SBI output for {video}")
            torch.save({"tensor": tensor, "idx_list": indices}, Path(tmp) / f"{key}.pt")
            labels[key] = label
        torch.save(labels, Path(tmp) / "labels.pt")
        Path(tmp).rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--celeb-df", type=Path, help="Celeb-DF v2 root with its test list")
    inputs.add_argument("--manifest", type=Path, help="CSV with video_id,path,label columns")
    parser.add_argument("--output", type=Path, required=True, help="New tensor directory")
    parser.add_argument("--sbi-root", type=Path, default=DEFAULT_SBI)
    parser.add_argument("--frames", type=int, default=32)
    add_crop_size(parser)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
