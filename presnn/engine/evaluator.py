from __future__ import annotations

import torch

from ..metrics import DynamicMetrics
from ..utils import to_device


@torch.no_grad()
def collect_logits(model, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval(); logits, labels = [], []
    for batch in loader:
        batch = to_device(batch, device)
        output, _ = model(batch["x"])
        logits.append(output.cpu()); labels.append(batch["y"].cpu())
    return torch.cat(logits), torch.cat(labels)


@torch.no_grad()
def evaluate_dynamic(model, loader, device: torch.device, thresholds: dict, energy_weights: dict,
                     baseline_energy: float | None = None) -> dict:
    model.eval()
    metrics = DynamicMetrics(model.steps, energy_weights, baseline_energy)
    for batch in loader:
        batch = to_device(batch, device)
        output = model.dynamic_forward(batch["x"], thresholds)
        metrics.update(output, batch["y"])
    return metrics.compute()
