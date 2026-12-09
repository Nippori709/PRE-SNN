from __future__ import annotations

from typing import Any

from torch import nn

from .pre_snn import PRESNN


def build_model(num_classes: int, cfg: dict[str, Any]) -> nn.Module:
    """Build the PRE-SNN backbone."""
    return PRESNN(num_classes, cfg)


__all__ = ["PRESNN", "build_model"]
