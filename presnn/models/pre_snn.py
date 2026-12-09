from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .neuron import LIF


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = next(g for g in (8, 4, 2, 1) if channels % g == 0)
    return nn.GroupNorm(groups, channels)


class PRESNN(nn.Module):
    """Stateful spiking backbone for progressive RF identification."""

    def __init__(self, num_classes: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.length = int(cfg.get("input_length", 256))
        self.steps = int(cfg.get("num_steps", 8))
        self.warmup = int(cfg.get("warmup_steps", 2))
        self.progressive_observation = bool(cfg.get("progressive_observation", True))
        self.hidden_dim = 128

        beta = float(cfg.get("beta", 0.95))
        threshold = float(cfg.get("threshold", 1.0))
        surrogate_scale = float(cfg.get("surrogate_scale", 5.0))

        self.conv1 = nn.Conv1d(2, 16, 3, padding=1, bias=False)
        self.norm1 = _group_norm(16)
        self.conv2 = nn.Conv1d(16, 32, 3, padding=1, bias=False)
        self.norm2 = _group_norm(32)
        self.conv3 = nn.Conv1d(32, 32, 3, padding=1, bias=False)
        self.norm3 = _group_norm(32)
        self.conv4 = nn.Conv1d(32, 32, 3, padding=1, bias=False)
        self.norm4 = _group_norm(32)
        self.pool = nn.AvgPool1d(2)

        self.classifier_length = self.length // 16
        self.fc1 = nn.Linear(32 * self.classifier_length, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.num_classes)
        self.dropout = nn.Dropout(float(cfg.get("dropout", 0.25)))
        self.lifs = nn.ModuleList(
            [LIF(beta, threshold, surrogate_scale) for _ in range(5)]
        )

        self.register_buffer(
            "prefix_lengths",
            torch.tensor(
                [math.ceil(t * self.length / self.steps) for t in range(1, self.steps + 1)]
            ),
            persistent=False,
        )

    def _input_at(self, x: torch.Tensor, step: int) -> torch.Tensor:
        """Return either the full RF packet or the cumulative prefix for one step."""
        if not self.progressive_observation:
            return x
        target_visible = int(self.prefix_lengths[step])
        visible = target_visible
        if visible >= self.length:
            return x
        return F.pad(x[..., :visible], (0, self.length - visible))

    def forward_step(
        self,
        x: torch.Tensor,
        state: list[torch.Tensor | None] | None,
        step: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
        """Advance the five LIF states by one RF-evidence step."""
        state = state or [None] * 5
        if len(state) != 5:
            raise ValueError("PRESNN state must contain exactly five LIF membrane tensors")

        rates, counts, new_state = [], [], []

        current = self.norm1(self.conv1(x))
        spike, mem, _, rate, count = self.lifs[0](current, state[0])
        new_state.append(mem)
        rates.append(rate)
        counts.append(count)
        value = self.pool(spike)

        for idx, (conv, norm) in enumerate(
            (
                (self.conv2, self.norm2),
                (self.conv3, self.norm3),
                (self.conv4, self.norm4),
            ),
            start=1,
        ):
            current = norm(conv(value))
            spike, mem, _, rate, count = self.lifs[idx](current, state[idx])
            new_state.append(mem)
            rates.append(rate)
            counts.append(count)
            value = self.pool(spike)

        features = value.flatten(1)
        current = self.fc1(self.dropout(features))
        spike, mem, _, rate, count = self.lifs[4](current, state[4])
        new_state.append(mem)
        rates.append(rate)
        counts.append(count)

        logits = self.fc2(self.dropout(spike))
        return logits, new_state, {
            "rates": torch.stack(rates, 1),
            "counts": torch.stack(counts, 1),
        }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        state = None
        logits_all, rates_all, counts_all = [], [], []
        for step in range(self.steps):
            logits, state, stats = self.forward_step(
                self._input_at(x, step), state, step=step
            )
            logits_all.append(logits)
            rates_all.append(stats["rates"])
            counts_all.append(stats["counts"])
        return torch.stack(logits_all, 1), {
            "rates": torch.stack(rates_all, 1),
            "counts": torch.stack(counts_all, 1),
        }

    def operation_profile(self) -> dict[str, Any]:
        lengths = [
            self.length,
            self.length // 2,
            self.length // 4,
            self.length // 8,
        ]
        input_macs = lengths[0] * 16 * 2 * 3
        event_macs = [
            lengths[1] * 32 * 16 * 3,
            lengths[2] * 32 * 32 * 3,
            lengths[3] * 32 * 32 * 3,
            32 * self.classifier_length * self.hidden_dim,
            self.hidden_dim * self.num_classes,
        ]
        neurons = [
            16 * lengths[0],
            32 * lengths[1],
            32 * lengths[2],
            32 * lengths[3],
            self.hidden_dim,
        ]
        return {
            "input_macs": input_macs,
            "event_macs": event_macs,
            "neurons": neurons,
        }

    @torch.no_grad()
    def dynamic_forward(
        self, x: torch.Tensor, thresholds: dict[str, float]
    ) -> dict[str, torch.Tensor]:
        """Active-batch shrinking with validation-calibrated confidence stopping."""
        total = x.shape[0]
        active = torch.arange(total, device=x.device)
        final_logits = x.new_zeros((total, self.num_classes))
        exit_steps = torch.full(
            (total,), self.steps, device=x.device, dtype=torch.long
        )
        spike_count = x.new_zeros(total)
        neuron_slots = x.new_zeros(total)
        input_macs = x.new_zeros(total)
        event_sops = x.new_zeros(total)
        state = None

        profile = self.operation_profile()
        event_weights = x.new_tensor(profile["event_macs"])
        neuron_weight = float(sum(profile["neurons"]))
        confidence_threshold = float(thresholds["confidence"])

        for step in range(self.steps):
            logits, state, stats = self.forward_step(
                self._input_at(x[active], step), state, step=step
            )
            rates, counts = stats["rates"], stats["counts"]
            spike_count[active] += counts.sum(1)
            neuron_slots[active] += neuron_weight
            input_macs[active] += float(profile["input_macs"])
            event_sops[active] += (rates * event_weights).sum(1)

            confidence = logits.softmax(-1).amax(1)
            exit_now = torch.zeros(len(active), dtype=torch.bool, device=x.device)
            if step + 1 > self.warmup:
                exit_now = confidence >= confidence_threshold
            if step + 1 == self.steps:
                exit_now.fill_(True)

            exited = active[exit_now]
            final_logits[exited] = logits[exit_now]
            exit_steps[exited] = step + 1
            if exit_now.all():
                break

            keep = ~exit_now
            active = active[keep]
            state = [value[keep] for value in state]

        return {
            "logits": final_logits,
            "exit_steps": exit_steps,
            "spike_count": spike_count,
            "neuron_slots": neuron_slots,
            "input_macs": input_macs,
            "event_sops": event_sops,
        }
