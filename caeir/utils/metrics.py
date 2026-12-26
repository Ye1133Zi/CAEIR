"""Video scoring for face crops grouped by frame."""
from itertools import groupby
from operator import index
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ..datasets.faces import preprocess, relative_file
from .config import DEFAULT_INPUT_SIZE


def video_score(scores, indices):
    if len(scores) == 0 or len(scores) != len(indices) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores and one frame index per face")
    frame_ids = [index(i) for i in indices]
    if any(a > b for a, b in zip(frame_ids, frame_ids[1:])):
        raise ValueError("Frame indices must be nondecreasing")
    frames = [
        max(score for _, score in group)
        for _, group in groupby(zip(frame_ids, scores), key=lambda item: item[0])
    ]
    values = np.asarray(frames, dtype=np.float32)
    k = max(1, int(len(values) * 0.2))
    return float(np.sort(values)[-k:].mean())


@torch.inference_mode()
def evaluate(model, labels_path: Path, batch_size: int, input_size=DEFAULT_INPUT_SIZE):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    labels = torch.load(labels_path, map_location="cpu", weights_only=True)
    if not isinstance(labels, dict) or set(labels.values()) != {0, 1}:
        raise ValueError("Expected a video ID to label mapping with both binary classes")
    model.eval()
    device = next(model.parameters()).device
    rows, targets, predictions = [], [], []
    for video, label in labels.items():
        path = relative_file(labels_path.parent, f"{video}.pt")
        data = torch.load(path, map_location="cpu", weights_only=True)
        crops, indices = data["tensor"], data["idx_list"]
        if not len(crops) or len(crops) != len(indices):
            raise ValueError(f"Empty or mismatched face sequence for {video}")
        scores = []
        for start in range(0, len(crops), batch_size):
            images = preprocess(crops[start : start + batch_size], input_size).to(device)
            logits, _ = model(images)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Nonfinite prediction for {video}")
            scores.extend(logits.softmax(1)[:, 1].cpu().tolist())
        rows.append((video, label, video_score(scores, indices)))
        predictions.extend(scores)
        targets.extend([label] * len(scores))
    return {
        "videos": len(rows),
        "crops": len(targets),
        "video_auc": float(roc_auc_score([r[1] for r in rows], [r[2] for r in rows])),
        "crop_auc": float(roc_auc_score(targets, predictions)),
    }, rows
