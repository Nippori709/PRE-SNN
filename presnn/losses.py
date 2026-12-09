from __future__ import annotations

import torch
import torch.nn.functional as F


def late_ramp_weights(steps: int, device: torch.device, power: float = 1.0) -> torch.Tensor:
    weights = torch.arange(1, steps + 1, device=device, dtype=torch.float32).pow(float(power))
    return weights / weights.sum()


def soft_halting_cost(
    logits: torch.Tensor,
    target: torch.Tensor,
    start_step: int = 2,
    margin_center: float = 0.0,
    temperature: float = 0.5,
) -> torch.Tensor:
    """Expected stopping-step penalty under differentiable class margins."""
    start = max(int(start_step), 0)
    steps = logits.shape[1]
    if start >= steps - 1:
        return logits.new_zeros(())
    selected = logits[:, start:]
    target_logits = selected.gather(
        -1, target[:, None, None].expand(-1, selected.shape[1], 1)
    ).squeeze(-1)
    target_mask = F.one_hot(target, num_classes=logits.shape[-1]).bool()[:, None, :]
    strongest_wrong = selected.masked_fill(target_mask, -torch.inf).amax(-1)
    margin = target_logits - strongest_wrong
    hazard = torch.sigmoid((margin - float(margin_center)) / max(float(temperature), 1e-4))
    learned_hazard = hazard[:, :-1]
    survival = torch.cumprod(
        torch.cat(
            [torch.ones_like(learned_hazard[:, :1]), 1.0 - learned_hazard + 1e-6], dim=1
        ),
        dim=1,
    )
    stop_prob = survival[:, :-1] * learned_hazard
    final_prob = survival[:, -1]
    step_values = torch.arange(start + 1, steps, device=logits.device, dtype=logits.dtype)
    expected = (stop_prob * step_values[None]).sum(1) + final_prob * float(steps)
    return (expected / float(steps)).mean()


def pre_loss(logits: torch.Tensor, aux: dict[str, torch.Tensor], target: torch.Tensor, cfg: dict):
    """Stage-I progressive evidence formation: late-ramp TWS + Soft-Halting."""
    weights = late_ramp_weights(logits.shape[1], logits.device, cfg.get('tws_power', 1.0))
    ce_by_step = torch.stack(
        [F.cross_entropy(logits[:, t], target) for t in range(logits.shape[1])]
    )
    tws = (weights * ce_by_step).sum()
    halting = soft_halting_cost(
        logits, target,
        start_step=int(cfg.get('halting_start_step', 2)),
        margin_center=float(cfg.get('halting_margin_center', 0.0)),
        temperature=float(cfg.get('halting_temperature', 0.5)),
    )
    spike = aux['rates'].sum(-1).mean()
    total = tws + float(cfg.get('lambda_halting', 0.015)) * halting + float(cfg.get('lambda_spike', 0.005)) * spike
    return total, {
        'loss': float(total.detach()),
        'tws': float(tws.detach()),
        'halting': float(halting.detach()),
        'spike_rate': float(aux['rates'].mean().detach()),
    }
