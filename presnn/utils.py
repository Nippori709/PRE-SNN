from __future__ import annotations

import json
import hashlib
import os
import platform
import random
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_fingerprint(split: dict[str, np.ndarray]) -> str:
    """Stable fingerprint for the exact sample indices in a train/val/test split."""
    digest = hashlib.sha256()
    for name in sorted(split):
        values = np.asarray(split[name], dtype=np.int64)
        digest.update(name.encode("utf-8"))
        digest.update(len(values).to_bytes(8, "little", signed=False))
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def code_fingerprint(project_root: str | Path) -> str:
    """Hash experiment-relevant source/config files when a Git commit is unavailable."""
    root = Path(project_root).resolve()
    digest = hashlib.sha256()
    paths: list[Path] = []
    for folder in ("presnn", "baselines", "scripts", "configs"):
        base = root / folder
        if base.exists():
            paths.extend(p for p in base.rglob("*") if p.is_file() and p.suffix in {".py", ".yaml", ".yml"})
    for name in ("run_sota_baselines.py", "pyproject.toml"):
        path = root / name
        if path.exists():
            paths.append(path)
    for path in sorted(set(paths)):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def build_provenance(cfg: dict[str, Any], split: dict[str, np.ndarray], project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    training_seed = int(cfg.get("experiment", {}).get("seed", 0))
    split_seed = int(cfg.get("split", {}).get("seed", training_seed))
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_seed": training_seed,
        "split_seed": split_seed,
        "split_fingerprint": split_fingerprint(split),
        "code_fingerprint": code_fingerprint(root),
        "git_commit": _git_commit(root),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }


def atomic_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, default=str)
    os.replace(temp, path)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def average(self) -> float:
        return self.total / max(self.count, 1)
