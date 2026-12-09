import json

import numpy as np

from presnn.data import ManySigDataset, build_split, load_or_create_split
from presnn.utils import split_fingerprint


def test_prepared_dataset_and_indomain_split(tmp_path):
    blocks = tmp_path / "blocks"; blocks.mkdir()
    entries = []
    for tx in range(2):
        path = blocks / f"tx{tx}.npy"
        np.save(path, np.random.randn(10, 2, 256).astype("float32"))
        entries.append({"path": f"blocks/{path.name}", "count": 10, "tx": tx, "rx": 0, "day": 0, "equalized": 1})
    manifest = {"tx_ids": ["a", "b"], "rx_ids": ["r"], "day_ids": ["d"],
                "equalized_ids": [1], "blocks": entries, "num_samples": 20}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dataset = ManySigDataset(tmp_path / "manifest.json")
    assert dataset[0]["x"].shape == (2, 256)
    split = build_split(dataset, {"protocol": "in_domain", "train_ratio": .8, "val_ratio": .1}, 42)
    assert {k: len(v) for k, v in split.items()} == {"train": 16, "val": 2, "test": 2}


def test_equalized_views_share_split_assignment(tmp_path):
    blocks = tmp_path / "blocks"; blocks.mkdir()
    entries = []
    for eq in (0, 1):
        path = blocks / f"eq{eq}.npy"; np.save(path, np.zeros((10, 2, 256), dtype="float32"))
        entries.append({"path": f"blocks/{path.name}", "count": 10, "tx": 0, "rx": 0, "day": 0, "equalized": eq})
    manifest = {"tx_ids": ["a"], "rx_ids": ["r"], "day_ids": ["d"], "equalized_ids": [0, 1],
                "blocks": entries, "num_samples": 20}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    split = build_split(ManySigDataset(tmp_path / "manifest.json"),
                        {"protocol": "in_domain", "train_ratio": .8, "val_ratio": .1}, 42)
    membership = {int(index): name for name, values in split.items() for index in values}
    assert all(membership[i] == membership[i + 10] for i in range(10))


def test_fixed_split_seed_is_independent_of_training_seed(tmp_path):
    blocks = tmp_path / "blocks"; blocks.mkdir()
    path = blocks / "x.npy"; np.save(path, np.zeros((30, 2, 256), dtype="float32"))
    manifest = {"tx_ids": ["a"], "rx_ids": ["r"], "day_ids": ["d"], "equalized_ids": [1],
                "blocks": [{"path": "blocks/x.npy", "count": 30, "tx": 0, "rx": 0, "day": 0, "equalized": 1}],
                "num_samples": 30}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dataset = ManySigDataset(tmp_path / "manifest.json")
    cache = tmp_path / "shared_split"
    cfg = {"protocol": "in_domain", "train_ratio": .8, "val_ratio": .1,
           "seed": 123, "cache_dir": str(cache), "reuse": True}
    split_a = load_or_create_split(dataset, cfg, tmp_path / "run_a", seed=1)
    split_b = load_or_create_split(dataset, cfg, tmp_path / "run_b", seed=999)
    assert split_fingerprint(split_a) == split_fingerprint(split_b)
    assert (tmp_path / "run_a" / "split.npz").exists()
    assert (tmp_path / "run_b" / "split.npz").exists()


def test_corrupt_shared_split_cache_is_rebuilt(tmp_path):
    blocks = tmp_path / "blocks"; blocks.mkdir()
    path = blocks / "x.npy"; np.save(path, np.zeros((30, 2, 256), dtype="float32"))
    manifest = {"tx_ids": ["a"], "rx_ids": ["r"], "day_ids": ["d"], "equalized_ids": [1],
                "blocks": [{"path": "blocks/x.npy", "count": 30, "tx": 0, "rx": 0, "day": 0, "equalized": 1}],
                "num_samples": 30}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dataset = ManySigDataset(tmp_path / "manifest.json")
    cache = tmp_path / "shared_split"; cache.mkdir()
    (cache / "split.npz").write_bytes(b"")
    cfg = {"protocol": "in_domain", "train_ratio": .8, "val_ratio": .1,
           "seed": 42, "cache_dir": str(cache), "reuse": True}
    split = load_or_create_split(dataset, cfg, tmp_path / "run", seed=999)
    assert {k: len(v) for k, v in split.items()} == {"train": 24, "val": 3, "test": 3}
    with np.load(cache / "split.npz") as saved:
        assert all(key in saved.files for key in ("train", "val", "test"))
