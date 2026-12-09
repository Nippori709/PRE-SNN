from __future__ import annotations

import torch
from torch import nn


class SurrogateHeaviside(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.scale = scale
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        return grad_output / (1 + ctx.scale * x.abs()).square(), None


class LIF(nn.Module):
    def __init__(self, beta: float = .95, threshold: float = 1., surrogate_scale: float = 5.) -> None:
        super().__init__()
        self.beta, self.threshold, self.surrogate_scale = beta, threshold, surrogate_scale

    def forward(self, current: torch.Tensor, membrane: torch.Tensor | None = None):
        if membrane is None:
            membrane = torch.zeros_like(current)
        pre_reset = self.beta * membrane + current
        spike = SurrogateHeaviside.apply(pre_reset - self.threshold, self.surrogate_scale)
        membrane = pre_reset - spike * self.threshold
        residual = (1 - spike) * membrane
        flat_spike, flat_residual = spike.flatten(1), residual.flatten(1)
        ratio = flat_spike.norm(dim=1) / (flat_residual.norm(dim=1) + 1e-6)
        rate = flat_spike.mean(dim=1)
        count = flat_spike.sum(dim=1)
        return spike, membrane, ratio, rate, count
