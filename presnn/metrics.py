from __future__ import annotations

from collections import Counter

import torch


class DynamicMetrics:
    def __init__(self, max_steps: int, energy_weights: dict, baseline_energy: float | None = None) -> None:
        self.max_steps = max_steps
        self.weights = energy_weights
        self.baseline_energy = baseline_energy
        self.n = self.correct = 0
        self.exit_sum = self.spikes = self.neuron_slots = 0.0
        self.input_macs = self.event_sops = 0.0
        self.histogram: Counter[int] = Counter()

    def update(self, output: dict[str, torch.Tensor], labels: torch.Tensor) -> None:
        pred = output["logits"].argmax(1)
        exits = output["exit_steps"]
        self.n += len(labels)
        self.correct += int(pred.eq(labels).sum())
        self.exit_sum += float(exits.sum())
        self.spikes += float(output["spike_count"].sum())
        self.neuron_slots += float(output["neuron_slots"].sum())
        self.input_macs += float(output["input_macs"].sum())
        self.event_sops += float(output["event_sops"].sum())
        self.histogram.update(int(v) for v in exits.cpu().tolist())

    def compute(self) -> dict:
        n = max(self.n, 1)
        input_macs = self.input_macs / n
        event_sops = self.event_sops / n
        spikes = self.spikes / n
        energy = (
            self.weights.get("mac", 1.0) * input_macs
            + self.weights.get("sop", 0.2) * event_sops
            + self.weights.get("spike", 0.05) * spikes
        )
        total_ops_proxy = input_macs + event_sops
        return {
            "accuracy": self.correct / n,
            "avg_t": self.exit_sum / n,
            "nasfr": self.spikes / max(self.neuron_slots, 1.0),
            "input_macs": input_macs,
            "event_sops": event_sops,
            "total_ops_proxy": total_ops_proxy,
            "total_ops_proxy_m": total_ops_proxy / 1e6,
            "sops": total_ops_proxy,
            "spike_count": spikes,
            "energy_proxy": energy,
            "norm_energy": energy / self.baseline_energy if self.baseline_energy else None,
            "exit_histogram": {str(k): self.histogram[k] for k in range(1, self.max_steps + 1)},
        }
