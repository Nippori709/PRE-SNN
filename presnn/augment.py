from __future__ import annotations

import math

import torch


class IQAugment:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.cfg.get("enabled", True):
            return x
        out = x.clone()
        batch = out.shape[0]
        max_shift = int(self.cfg.get("time_shift", 0))
        if max_shift:
            shifts = torch.randint(-max_shift, max_shift + 1, (batch,), device=out.device)
            out = torch.stack([torch.roll(v, int(s), dims=-1) for v, s in zip(out, shifts)], 0)
        gain = float(self.cfg.get("gain_jitter", 0.0))
        if gain:
            scale = 1 + (torch.rand(batch, 1, 1, device=out.device) * 2 - 1) * gain
            out = out * scale
        degrees = float(self.cfg.get("phase_jitter_deg", 0.0))
        if degrees:
            angle = (torch.rand(batch, 1, 1, device=out.device) * 2 - 1) * math.radians(degrees)
            i, q = out[:, :1], out[:, 1:2]
            out = torch.cat((i * angle.cos() - q * angle.sin(), i * angle.sin() + q * angle.cos()), 1)
        drift_degrees = float(self.cfg.get("phase_drift_deg", 0.0))
        if drift_degrees:
            end_angle = (torch.rand(batch, 1, 1, device=out.device) * 2 - 1) * math.radians(drift_degrees)
            ramp = torch.linspace(0.0, 1.0, out.shape[-1], device=out.device, dtype=out.dtype).view(1, 1, -1)
            angle = end_angle * ramp
            i, q = out[:, :1], out[:, 1:2]
            out = torch.cat((i * angle.cos() - q * angle.sin(), i * angle.sin() + q * angle.cos()), 1)
        noise = float(self.cfg.get("additive_noise_std", 0.0))
        if noise:
            out = out + torch.randn_like(out) * noise
        return out
