from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from ..augment import IQAugment
from ..losses import pre_loss
from ..utils import AverageMeter, to_device


class Trainer:
    """Training loop for the frozen PRE-SNN backbone."""

    def __init__(
        self,
        model: nn.Module,
        cfg: dict,
        device: torch.device,
        run_dir: str | Path,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device

        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg.get("weight_decay", 0.0)),
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=float(cfg.get("lr_factor", 0.5)),
            patience=int(cfg.get("lr_patience", 4)),
            min_lr=float(cfg.get("min_lr", 1e-6)),
        )
        self.amp = bool(cfg.get("amp", True) and device.type == "cuda")
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self.augment = IQAugment(cfg.get("augment", {}))
        self.best_accuracy = -1.0
        self.start_epoch = 1
        self.bad_epochs = 0

    def _checkpoint(self, path: Path, epoch: int) -> None:
        state = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_accuracy": self.best_accuracy,
            "bad_epochs": self.bad_epochs,
            "config": self.cfg,
        }
        temp = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, temp)
        os.replace(temp, path)

    def resume(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_accuracy = float(checkpoint.get("best_accuracy", -1.0))
        self.bad_epochs = int(checkpoint.get("bad_epochs", 0))

    def run_epoch(
        self,
        loader,
        training: bool,
        epoch: int | None = None,
        total_epochs: int | None = None,
    ) -> dict[str, float]:
        self.model.train(training)
        meters = {
            key: AverageMeter()
            for key in ("loss", "tws", "halting", "spike_rate", "accuracy")
        }

        context = torch.enable_grad if training else torch.no_grad
        phase = "train" if training else "val"
        description = (
            phase if epoch is None else f"Epoch {epoch}/{total_epochs or '?'} {phase}"
        )
        batches = tqdm(
            loader,
            desc=description,
            unit="batch",
            leave=False,
            dynamic_ncols=True,
            position=1,
            disable=not bool(self.cfg.get("progress", True)),
        )

        with context():
            for batch in batches:
                batch = to_device(batch, self.device)
                x, target = batch["x"], batch["y"]

                if training:
                    x = self.augment(x)
                    self.optimizer.zero_grad(set_to_none=True)

                with torch.cuda.amp.autocast(enabled=self.amp):
                    logits, aux = self.model(x)
                    loss_cfg = dict(self.cfg["loss"])
                    if epoch is not None:
                        loss_cfg["_epoch"] = int(epoch)
                    if total_epochs is not None:
                        loss_cfg["_total_epochs"] = int(total_epochs)
                    loss, details = pre_loss(
                        logits, aux, target, loss_cfg
                    )

                if training:
                    # Stage-wise Gradient Routing:
                    # the backbone follows progressive evidence formation;
                    # the decision head mixes Stage-I and final-step gradients.
                    head_params = [
                        p for name, p in self.model.named_parameters()
                        if name.startswith("fc1") or name.startswith("fc2")
                    ]
                    final_ce = torch.nn.functional.cross_entropy(logits[:, -1], target)
                    final_grads = torch.autograd.grad(
                        final_ce, head_params, retain_graph=True, allow_unused=True
                    )
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    beta = float(self.cfg.get("head_stage1_beta", 0.75))
                    beta = max(0.0, min(1.0, beta))
                    for p, g_final in zip(head_params, final_grads):
                        g_stage1 = p.grad
                        if g_stage1 is None and g_final is None:
                            p.grad = None
                        elif g_stage1 is None:
                            p.grad = (1.0 - beta) * g_final.detach()
                        elif g_final is None:
                            p.grad = beta * g_stage1
                        else:
                            p.grad = beta * g_stage1 + (1.0 - beta) * g_final.detach()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        float(self.cfg.get("grad_clip", 5.0)),
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                size = len(target)
                details["accuracy"] = float(
                    logits[:, -1].argmax(1).eq(target).float().mean()
                )
                for key, value in details.items():
                    meters.setdefault(key, AverageMeter()).update(value, size)

                batches.set_postfix(
                    loss=f"{meters['loss'].average:.4f}",
                    acc=f"{meters['accuracy'].average:.3f}",
                    spike=f"{meters['spike_rate'].average:.3f}",
                    lr=f"{self.optimizer.param_groups[0]['lr']:.2e}",
                )

        return {key: meter.average for key, meter in meters.items()}

    def fit(self, train_loader, val_loader) -> Path:
        last = self.run_dir / "last.pt"
        best = self.run_dir / "best.pt"
        if self.cfg.get("resume", True) and last.exists():
            self.resume(last)

        history = self.run_dir / "history.jsonl"
        total_epochs = int(self.cfg["epochs"])
        show_progress = bool(self.cfg.get("progress", True))
        epochs = tqdm(
            range(self.start_epoch, total_epochs + 1),
            total=max(total_epochs - self.start_epoch + 1, 0),
            desc="Training",
            unit="epoch",
            dynamic_ncols=True,
            position=0,
            disable=not show_progress,
        )

        for epoch in epochs:
            train = self.run_epoch(train_loader, True, epoch, total_epochs)
            val = self.run_epoch(val_loader, False, epoch, total_epochs)
            self.scheduler.step(val["loss"])

            row = {
                "epoch": epoch,
                "lr": self.optimizer.param_groups[0]["lr"],
                "train": train,
                "val": val,
            }
            with history.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")

            improved = val["accuracy"] > self.best_accuracy
            if improved:
                self.best_accuracy = val["accuracy"]
                self.bad_epochs = 0
            else:
                self.bad_epochs += 1

            self._checkpoint(last, epoch)
            if improved:
                self._checkpoint(best, epoch)

            summary = (
                f"epoch={epoch:03d} train_loss={train['loss']:.4f} "
                f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} "
                f"spike={val['spike_rate']:.4f}"
            )
            tqdm.write(summary) if show_progress else print(summary)

            epochs.set_postfix(
                val_loss=f"{val['loss']:.4f}",
                val_acc=f"{val['accuracy']:.3f}",
            )
            if self.bad_epochs >= int(
                self.cfg.get("early_stopping_patience", 12)
            ):
                break

        return best


def load_model_checkpoint(
    model: nn.Module, path: str | Path, device: torch.device
) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.get("model", checkpoint))
    return checkpoint
