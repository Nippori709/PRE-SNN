"""Confidence-based progressive stopping at a prescribed threshold."""
from __future__ import annotations
import torch


def exit_steps(logits: torch.Tensor, threshold: float, warmup_steps: int = 2) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError('Expected logits of shape [batch, observation_steps, classes]')
    confidence = logits.softmax(-1).amax(-1)
    batch, steps = confidence.shape
    allowed = confidence >= float(threshold)
    allowed[:, :min(int(warmup_steps), steps)] = False
    allowed[:, -1] = True
    return allowed.to(torch.int64).argmax(1) + 1
