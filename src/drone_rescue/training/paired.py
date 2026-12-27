"""Balanced, within-source ranking for reviewed motion tracks."""
from collections import Counter

import torch
from torch.nn import functional as F


def source_pairs(groups, labels):
    """Return pairs from the same recording group only, with positives first."""
    if len(groups) != len(labels):
        raise ValueError("one group per label required")
    by_group = {}
    for i, (group, label) in enumerate(zip(groups, labels, strict=True)):
        if label not in (0, 1):
            raise ValueError("expected binary labels")
        by_group.setdefault(group, ([], []))[int(label)].append(i)
    return [(positive, negative) for negative, positive in by_group.values() if positive and negative]


def balanced_weights(groups, labels):
    """Draw each class equally and each source equally within its class."""
    keys = list(zip(groups, labels, strict=True))
    counts = Counter(keys)
    sources = Counter(label for _, label in counts)
    return torch.tensor([1 / (counts[key] * sources[key[1]]) for key in keys])


def rank_loss(logits):
    """Paired rows are positive then negative. The margin is in log odds."""
    if logits.ndim != 2 or logits.shape[1] != 2 or len(logits) % 2 or not len(logits):
        raise ValueError("expected nonempty paired binary logits")
    odds = logits[:, 1] - logits[:, 0]
    return F.softplus(.5 - (odds[0::2] - odds[1::2])).mean()
