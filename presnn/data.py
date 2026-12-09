from __future__ import annotations

import bisect
import json
import os
import pickle
import tempfile
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .utils import atomic_json


def inspect_source_payload(payload: dict[str, Any]) -> dict[str, Any]:
    required = {"tx_list", "rx_list", "capture_date_list", "equalized_list", "data"}
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"ManySig pickle is missing keys: {missing}")
    return {
        "tx_ids": [str(v) for v in payload["tx_list"]],
        "rx_ids": [str(v) for v in payload["rx_list"]],
        "day_ids": [str(v) for v in payload["capture_date_list"]],
        "equalized_ids": [int(v) for v in payload["equalized_list"]],
        "max_sig": int(payload.get("max_sig", 0)),
    }


def _as_iq(array: np.ndarray, length: int) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 3:
        raise ValueError(f"Expected a 3-D signal block, got {array.shape}")
    if array.shape[-1] == 2:
        array = array[:, :length, :].transpose(0, 2, 1)
    elif array.shape[1] == 2:
        array = array[:, :, :length]
    else:
        raise ValueError(f"Cannot identify I/Q axis in {array.shape}")
    if array.shape[-1] < length:
        array = np.pad(array, ((0, 0), (0, 0), (0, length - array.shape[-1])))
    return np.ascontiguousarray(array, dtype=np.float32)


def prepare_manysig(
    pickle_path: str | Path,
    output_dir: str | Path,
    *,
    length: int = 256,
    equalized: Iterable[int] | None = None,
    max_per_block: int | None = None,
    force: bool = False,
) -> Path:
    """Convert the monolithic source pickle to mmap-friendly float32 block files.

    Conversion loads the source pickle once. Expect roughly 3 GB of free RAM; blocks are
    released as soon as they have been written.
    """
    pickle_path, output_dir = Path(pickle_path), Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and not force:
        return manifest_path
    output_dir.mkdir(parents=True, exist_ok=True)
    blocks_dir = output_dir / "blocks"
    blocks_dir.mkdir(exist_ok=True)
    with pickle_path.open("rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    meta = inspect_source_payload(payload)
    selected = set(equalized) if equalized is not None else set(meta["equalized_ids"])
    blocks: list[dict[str, Any]] = []
    for tx, tx_data in enumerate(payload["data"]):
        for rx, rx_data in enumerate(tx_data):
            for day, day_data in enumerate(rx_data):
                for eq, raw in enumerate(day_data):
                    eq_id = meta["equalized_ids"][eq]
                    if eq_id not in selected or raw is None or len(raw) == 0:
                        continue
                    signal = _as_iq(raw, length)
                    if max_per_block:
                        signal = signal[:max_per_block]
                    name = f"tx{tx:03d}_rx{rx:03d}_day{day:02d}_eq{eq_id}.npy"
                    target = blocks_dir / name
                    with target.open("wb") as handle:
                        np.save(handle, signal, allow_pickle=False)
                    blocks.append({
                        "path": str(Path("blocks") / name), "count": len(signal),
                        "tx": tx, "rx": rx, "day": day, "equalized": eq_id,
                    })
                    payload["data"][tx][rx][day][eq] = None
    manifest = {
        "format_version": 1, "source": str(pickle_path.resolve()), "length": length,
        **meta, "blocks": blocks, "num_samples": sum(v["count"] for v in blocks),
    }
    atomic_json(manifest, manifest_path)
    return manifest_path


class ManySigDataset(Dataset):
    def __init__(self, manifest: str | Path, normalize: bool = True, mmap_cache: int = 16) -> None:
        self.manifest_path = Path(manifest).resolve()
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            self.meta = json.load(handle)
        self.blocks = self.meta["blocks"]
        self.ends = np.cumsum([b["count"] for b in self.blocks], dtype=np.int64)
        self.starts = np.r_[0, self.ends[:-1]]
        self.normalize = normalize
        self.mmap_cache = mmap_cache
        self._arrays: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return int(self.ends[-1]) if len(self.ends) else 0

    def _array(self, block_id: int) -> np.ndarray:
        if block_id not in self._arrays:
            path = self.manifest_path.parent / self.blocks[block_id]["path"]
            self._arrays[block_id] = np.load(path, mmap_mode="r", allow_pickle=False)
            if len(self._arrays) > self.mmap_cache:
                self._arrays.popitem(last=False)
        self._arrays.move_to_end(block_id)
        return self._arrays[block_id]

    def locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += len(self)
        block_id = bisect.bisect_right(self.ends, index)
        if block_id >= len(self.blocks):
            raise IndexError(index)
        return block_id, int(index - self.starts[block_id])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        block_id, offset = self.locate(index)
        info = self.blocks[block_id]
        x = torch.from_numpy(np.array(self._array(block_id)[offset], copy=True))
        if self.normalize:
            rms = (x.square().sum() / x.shape[-1] + 1e-8).sqrt()
            x = x / rms
        return {
            "x": x, "y": torch.tensor(info["tx"], dtype=torch.long),
            "rx": torch.tensor(info["rx"]), "day": torch.tensor(info["day"]),
            "equalized": torch.tensor(info["equalized"]), "index": torch.tensor(index),
        }

    def block_indices(self, block_ids: Iterable[int]) -> np.ndarray:
        chunks = [np.arange(self.starts[b], self.ends[b], dtype=np.int64) for b in block_ids]
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)


def _value_index(values: list[str], requested: str | int | None, fallback: int) -> int:
    if requested is None:
        return fallback % len(values)
    if isinstance(requested, int):
        return requested
    if requested not in values:
        raise ValueError(f"Unknown held-out id {requested!r}; choose from {values}")
    return values.index(requested)


def build_split(dataset: ManySigDataset, cfg: dict, seed: int) -> dict[str, np.ndarray]:
    protocol = cfg.get("protocol", "in_domain").lower().replace("-", "_")
    rng = np.random.default_rng(seed)
    if protocol == "in_domain":
        train, val, test = [], [], []
        train_ratio, val_ratio = float(cfg.get("train_ratio", .8)), float(cfg.get("val_ratio", .1))
        # Equalized/raw blocks can be paired views of the same packet. Reuse one
        # local-index assignment within each Tx/Rx/Day group to prevent view leakage.
        condition_groups: dict[tuple[int, int, int], list[int]] = {}
        for block_id, block in enumerate(dataset.blocks):
            condition_groups.setdefault((block["tx"], block["rx"], block["day"]), []).append(block_id)
        for block_ids in condition_groups.values():
            maximum = max(dataset.blocks[b]["count"] for b in block_ids)
            order = rng.permutation(maximum)
            assignment = np.full(maximum, 2, dtype=np.int8)
            assignment[order[:int(maximum * train_ratio)]] = 0
            assignment[order[int(maximum * train_ratio):int(maximum * (train_ratio + val_ratio))]] = 1
            for block_id in block_ids:
                count = dataset.blocks[block_id]["count"]
                ids = np.arange(dataset.starts[block_id], dataset.ends[block_id], dtype=np.int64)
                train.append(ids[assignment[:count] == 0])
                val.append(ids[assignment[:count] == 1])
                test.append(ids[assignment[:count] == 2])
        return {"train": np.concatenate(train), "val": np.concatenate(val), "test": np.concatenate(test)}

    rx_values, day_values = dataset.meta["rx_ids"], dataset.meta["day_ids"]
    test_rx = _value_index(rx_values, cfg.get("test_rx"), -1)
    val_rx = _value_index(rx_values, cfg.get("val_rx"), -2)
    test_day = _value_index(day_values, cfg.get("test_day"), -1)
    val_day = _value_index(day_values, cfg.get("val_day"), -2)
    groups: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for block_id, b in enumerate(dataset.blocks):
        split = None
        if protocol == "cross_day":
            split = "test" if b["day"] == test_day else "val" if b["day"] == val_day else "train"
        elif protocol == "cross_rx":
            split = "test" if b["rx"] == test_rx else "val" if b["rx"] == val_rx else "train"
        elif protocol == "cross_rx_day":
            if b["rx"] == test_rx and b["day"] == test_day: split = "test"
            elif b["rx"] == val_rx and b["day"] == val_day: split = "val"
            elif b["rx"] not in (test_rx, val_rx) and b["day"] not in (test_day, val_day): split = "train"
        else:
            raise ValueError(f"Unknown protocol: {protocol}")
        if split:
            groups[split].append(block_id)
    result = {name: dataset.block_indices(ids) for name, ids in groups.items()}
    if any(len(v) == 0 for v in result.values()):
        raise ValueError(f"Protocol {protocol} produced an empty split")
    return result


def load_or_create_split(dataset: ManySigDataset, cfg: dict, run_dir: str | Path, seed: int) -> dict[str, np.ndarray]:
    run_dir = Path(run_dir)
    split_seed = int(cfg.get("seed", seed))
    cache_value = cfg.get("cache_dir")
    cache_dir = Path(cache_value) if cache_value else run_dir
    path = cache_dir / "split.npz"
    split = None
    if path.exists() and cfg.get("reuse", True):
        try:
            with np.load(path) as saved:
                split = {key: saved[key] for key in ("train", "val", "test")}
        except (EOFError, OSError, ValueError, zipfile.BadZipFile):
            # A previous concurrent writer may have left a partial cache.
            # Rebuild deterministically below and replace it atomically.
            split = None
    if split is None:
        split = build_split(dataset, cfg, split_seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            temp_path = Path(handle.name)
        try:
            np.savez_compressed(temp_path, **split)
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
    local_path = run_dir / "split.npz"
    if local_path.resolve() != path.resolve():
        run_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=run_dir, suffix=".npz", delete=False) as handle:
            temp_local = Path(handle.name)
        try:
            np.savez_compressed(temp_local, **split)
            os.replace(temp_local, local_path)
        finally:
            if temp_local.exists():
                temp_local.unlink()
    return split


def make_loaders(dataset: ManySigDataset, split: dict[str, np.ndarray], cfg: dict) -> dict[str, DataLoader]:
    common = dict(batch_size=int(cfg["batch_size"]), num_workers=int(cfg.get("num_workers", 0)),
                  pin_memory=bool(cfg.get("pin_memory", True)), persistent_workers=bool(cfg.get("num_workers", 0)))
    return {
        name: DataLoader(Subset(dataset, ids.tolist()), shuffle=name == "train", drop_last=name == "train", **common)
        for name, ids in split.items()
    }
