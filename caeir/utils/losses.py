"""Binary classification with expert load balancing."""
import torch
from torch.nn import functional as F


def balance_loss(routes):
    losses = []
    for probs in routes:
        n = probs.size(1)
        counts = torch.bincount(probs.argmax(1), minlength=n).float()
        fraction = counts / probs.size(0)
        losses.append(n * (fraction * probs.mean(0)).sum())
    return sum(losses) / len(losses)


def detection_loss(logits, labels, routes, balance_weight):
    return F.cross_entropy(logits, labels) + balance_weight * balance_loss(routes)
