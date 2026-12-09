from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from presnn.augment import IQAugment
from presnn.data import ManySigDataset
from presnn.engine import load_model_checkpoint
from presnn.models import build_model

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = {"id", "cd", "cr", "crd"}
EPOCHS = 8
BATCH_SIZE = 256
LEARNING_RATE = 2e-5
WARMUP_STEPS = 2
ALPHA_MAX = 0.35
LAMBDA_TEMPORAL = 0.50
LAMBDA_SPIKE = 0.005


class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, indices) -> None:
        self.base = base
        self.indices = np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.base[int(self.indices[index])]


def residual_decision_innovation(logits: torch.Tensor) -> torch.Tensor:
    delta = torch.zeros(logits.shape[:2], device=logits.device, dtype=logits.dtype)
    delta[:, 1:] = (logits[:, 1:] - logits[:, :-1]).abs().amax(-1)
    suffix = torch.flip(torch.cumsum(torch.flip(delta, dims=[1]), dim=1), dims=[1])
    remaining = suffix - delta
    total = delta.sum(1, keepdim=True).clamp_min(1e-6)
    return (remaining / total).clamp(0, 1).detach()


def soft_target_ce(logits: torch.Tensor, labels: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    alpha = alpha.to(dtype=logits.dtype)
    _, classes = logits.shape
    target = torch.zeros_like(logits)
    target.copy_((alpha / (classes - 1)).unsqueeze(-1).expand_as(logits))
    target.scatter_(1, labels[:, None], (1 - alpha)[:, None])
    return -(target * F.log_softmax(logits, -1)).sum(-1)


def iats_loss(logits: torch.Tensor, aux: dict, labels: torch.Tensor):
    _, steps, _ = logits.shape
    q = residual_decision_innovation(logits)
    final_ce = F.cross_entropy(logits[:, -1], labels)
    temporal_terms = []
    alpha_terms = []
    for t in range(WARMUP_STEPS, steps):
        alpha = ALPHA_MAX * q[:, t]
        temporal_terms.append(soft_target_ce(logits[:, t], labels, alpha))
        alpha_terms.append(alpha)
    temporal = torch.stack(temporal_terms, 1).mean()
    mean_alpha = torch.stack(alpha_terms, 1).mean()
    spike = aux["rates"].sum(-1).mean()
    total = final_ce + LAMBDA_TEMPORAL * temporal + LAMBDA_SPIKE * spike
    return total, {
        "final_ce": float(final_ce.detach()),
        "temporal": float(temporal.detach()),
        "mean_alpha": float(mean_alpha.detach()),
        "spike": float(spike.detach()),
    }


@torch.no_grad()
def infer(model, dataset, indices, device):
    logits_all, labels_all = [], []
    loader = DataLoader(
        IndexedDataset(dataset, indices),
        batch_size=512,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    for batch in loader:
        logits, _ = model(batch["x"].to(device))
        logits_all.append(logits.cpu())
        labels_all.append(batch["y"].cpu())
    return torch.cat(logits_all), torch.cat(labels_all)


def exits(logits: torch.Tensor, threshold: float) -> torch.Tensor:
    confidence = logits.softmax(-1).amax(-1)
    batch, steps = confidence.shape
    exit_step = torch.full((batch,), steps, dtype=torch.long)
    done = torch.zeros(batch, dtype=torch.bool)
    for t in range(steps):
        hit = (~done) & (t + 1 > WARMUP_STEPS) & (confidence[:, t] >= threshold)
        if t == steps - 1:
            hit = ~done
        exit_step[hit] = t + 1
        done |= hit
    return exit_step


def metrics(logits: torch.Tensor, labels: torch.Tensor, exit_step: torch.Tensor) -> dict:
    batch, steps, _ = logits.shape
    row = torch.arange(batch)
    prediction = logits[row, exit_step - 1].argmax(-1)
    final_prediction = logits[:, -1].argmax(-1)
    early = exit_step < steps
    correct = prediction.eq(labels)
    return {
        "accuracy": float(correct.float().mean()),
        "avg_t": float(exit_step.float().mean()),
        "early_error_fraction": float((early & ~correct).float().mean()),
        "coverage": float(early.float().mean()),
        "final_accuracy": float(final_prediction.eq(labels).float().mean()),
        "final_agreement": float(prediction.eq(final_prediction).float().mean()),
    }


def select_training_validation_policy(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    full_accuracy = float(logits[:, -1].argmax(-1).eq(labels).float().mean())
    candidates = []
    for threshold in [0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.997, 0.999, 2.0]:
        row = metrics(logits, labels, exits(logits, threshold))
        if row["accuracy"] >= full_accuracy - 0.01 - 1e-12 and row["early_error_fraction"] <= 0.02 + 1e-12:
            candidates.append({"threshold": threshold, "metrics": row})
    candidates.sort(key=lambda item: (item["metrics"]["avg_t"], -item["metrics"]["accuracy"], item["metrics"]["early_error_fraction"]))
    if not candidates:
        raise RuntimeError("No validation operating point satisfies the configured reliability constraints.")
    return candidates[0]


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m scripts.train_stage2 <id|cd|cr|crd> <seed>")

    protocol = sys.argv[1].lower()
    seed = int(sys.argv[2])
    if protocol not in PROTOCOLS:
        raise SystemExit(f"Unknown protocol: {protocol}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = json.loads((ROOT / f"configs/{protocol}.json").read_text())
    split = np.load(ROOT / f"splits/{protocol}/split.npz")
    dataset = ManySigDataset(cfg["data"]["manifest"], normalize=cfg["data"].get("normalize", True))

    model = build_model(len(dataset.meta["tx_ids"]), cfg["model"]).to(device)
    stage1_checkpoint = ROOT / f"checkpoints/{protocol}/seed_{seed}/stage1.pt"
    load_model_checkpoint(model, stage1_checkpoint, device)

    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("fc1") or name.startswith("fc2")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]

    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    augment = IQAugment(cfg["training"]["augment"])
    train_loader = DataLoader(
        IndexedDataset(dataset, split["train"]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    output_dir = ROOT / f"runs/{protocol}/seed_{seed}/stage2"
    output_dir.mkdir(parents=True, exist_ok=True)

    best = None
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        sums = {"final_ce": 0.0, "temporal": 0.0, "mean_alpha": 0.0, "spike": 0.0}
        for batch in tqdm(train_loader, desc=f"IATS {protocol} seed={seed} epoch={epoch}", leave=False):
            x = augment(batch["x"].to(device))
            y = batch["y"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits, aux = model(x)
                loss, parts = iats_loss(logits, aux, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            scaler.step(optimizer)
            scaler.update()
            count = len(y)
            total_count += count
            total_loss += float(loss.detach()) * count
            for key in sums:
                sums[key] += parts[key] * count

        model.eval()
        val_logits, val_labels = infer(model, dataset, split["val"], device)
        policy = select_training_validation_policy(val_logits, val_labels)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / total_count,
            "train_parts": {key: value / total_count for key, value in sums.items()},
            "val_final_acc": float(val_logits[:, -1].argmax(-1).eq(val_labels).float().mean()),
            "confidence_policy": policy,
        }
        history.append(row)
        key = (policy["metrics"]["avg_t"], -row["val_final_acc"])
        if best is None or key < best[0]:
            best = (
                key,
                epoch,
                policy,
                {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
            )

    model.load_state_dict(best[3])
    model.eval()
    test_logits, test_labels = infer(model, dataset, split["test"], device)
    test_metrics = metrics(test_logits, test_labels, exits(test_logits, best[2]["threshold"]))
    result = {
        "seed": seed,
        "protocol": protocol,
        "method": "IATS",
        "definition": {
            "alpha_max": ALPHA_MAX,
            "lambda_temporal": LAMBDA_TEMPORAL,
            "lambda_spike": LAMBDA_SPIKE,
            "trainable_parameters": "fc1+fc2",
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "smoothing": "alpha_t = alpha_max * residual_decision_innovation_ratio",
        },
        "best_epoch": best[1],
        "validation_policy": best[2],
        "test_full_accuracy": float(test_logits[:, -1].argmax(-1).eq(test_labels).float().mean()),
        "test_dynamic": test_metrics,
        "history": history,
    }
    torch.save({"state_dict": model.state_dict(), "result": result}, output_dir / "best.pt")
    (output_dir / "result.json").write_text(json.dumps(result, indent=2))
    checkpoint_dir = ROOT / f"checkpoints/{protocol}/seed_{seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, checkpoint_dir / "stage2.pt")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
