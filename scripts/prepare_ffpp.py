"""Prepare FaceForensics++ C23 training frames with the SBI face croppers."""
import argparse
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from caeir.datasets.sbi import DEFAULT_SBI, retinaface, sbi_source, working_directory


def training_videos(ffpp):
    split = json.loads((ffpp / "train.json").read_text(encoding="utf-8"))
    ids = {item for pair in split for item in pair}
    directory = ffpp / "original_sequences/youtube/c23/videos"
    videos = sorted(p for p in directory.glob("*.mp4") if p.stem in ids)
    if not videos:
        raise ValueError(f"No MP4 files matching train.json in {directory}")
    return videos


def prepare(args):
    import dlib

    videos = training_videos(args.ffpp.resolve())
    c23 = videos[0].parent.parent
    folders = ("frames", "landmarks", "retina")
    if any((c23 / name).exists() for name in folders):
        raise FileExistsError("Use a C23 directory without existing preprocessing outputs")

    landmarks = run_path(str(sbi_source(args.sbi_root, "preprocess/crop_dlib_ff.py")))["facecrop"]
    boxes = run_path(str(sbi_source(args.sbi_root, "preprocess/crop_retina_ff.py")))["facecrop"]
    predictor = dlib.shape_predictor(str(args.predictor))
    detector = dlib.get_frontal_face_detector()
    model = retinaface()
    # The upstream croppers use np.int for sampled frame indices.
    with TemporaryDirectory(dir=c23) as tmp:
        matched = 0
        with working_directory(tmp), patch.object(np, "int", int, create=True):
            for i, video in enumerate(videos, 1):
                print(f"[{i}/{len(videos)}] {video.name}", flush=True)
                landmarks(str(video), "./", detector, predictor, num_frames=args.frames)
                boxes(model, str(video), "./", num_frames=args.frames)
                keys = [
                    {p.stem for p in (Path(name) / video.stem).glob("*.npy")}
                    for name in ("landmarks", "retina")
                ]
                frames = {p.stem for p in (Path("frames") / video.stem).glob("*.png")}
                count = len(frames.intersection(*keys))
                if not count:
                    print(f"No matched frames for {video.name}")
                matched += count
        if not matched:
            raise ValueError("No frames with both landmarks and RetinaFace boxes")
        for name in folders:
            (Path(tmp) / name).rename(c23 / name)
    print(f"Prepared {matched} matched frames under {c23}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffpp", type=Path, required=True, help="FF++ directory with train.json")
    parser.add_argument("--sbi-root", type=Path, default=DEFAULT_SBI)
    parser.add_argument("--predictor", type=Path, required=True, help="81-point dlib predictor")
    parser.add_argument("--frames", type=int, default=32)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
