from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from data.dataloader import get_dataloader
from models.model import VEGT2IAA
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.metrics import compute_metrics


class Solver:
    def __init__(self, config, run_id, cache):
        self.config = config
        self.run_id = run_id
        self.device = torch.device(config.device)
        self.model = VEGT2IAA().to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=config.lr,
                                     weight_decay=config.weight_decay)
        warmup = optim.lr_scheduler.LinearLR(self.optimizer, start_factor=0.1,
                                             end_factor=1.0, total_iters=3)
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, config.epochs - 3), eta_min=config.lr * 0.01)
        self.scheduler = optim.lr_scheduler.SequentialLR(
            self.optimizer, schedulers=[warmup, cosine], milestones=[3])
        self.criterion = nn.L1Loss()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
        self.fixed_split = config.dataset == "longt2ibench"
        split_dir = Path(config.splits_root) if self.fixed_split else Path(config.splits_root) / run_id
        if config.mode == "train":
            self.train_loader = get_dataloader(split_dir / "train.csv", cache, config.batch_size, training=True)
            if self.fixed_split:
                self.validation_loader = get_dataloader(split_dir / "val.csv", cache, 32)
        self.test_loader = get_dataloader(split_dir / "test.csv", cache, 32)
        self.checkpoint_path = Path(config.checkpoint_dir) / f"{run_id}.pt"
        train_size = len(self.train_loader.dataset) if config.mode == "train" else 0
        print(f"{run_id}: {sum(parameter.numel() for parameter in self.model.parameters()):,} parameters, "
              f"train={train_size}, test={len(self.test_loader.dataset)}")

    def train_epoch(self):
        self.model.train()
        losses, predictions, targets = [], [], []
        for batch in self.train_loader:
            batch = self._batch_to_device(batch)
            self.optimizer.zero_grad()
            with torch.amp.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                prediction = self.model(batch)["alignment_scores"]
                loss = self.criterion(prediction, batch["scores"])
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            losses.append(loss.item())
            predictions.extend(np.atleast_1d(prediction.detach().cpu().numpy()))
            targets.extend(np.atleast_1d(batch["scores"].detach().cpu().numpy()))
        return float(np.mean(losses)), compute_metrics(predictions, targets)["srcc"]

    @torch.no_grad()
    def evaluate(self, loader=None):
        self.model.eval()
        predictions, targets = [], []
        if loader is None:
            loader = self.test_loader
        for batch in loader:
            batch = self._batch_to_device(batch)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                prediction = self.model(batch)["alignment_scores"]
            predictions.extend(np.atleast_1d(prediction.detach().cpu().numpy()))
            targets.extend(np.atleast_1d(batch["scores"].detach().cpu().numpy()))
        return compute_metrics(predictions, targets), predictions, targets

    def train(self):
        best_srcc, best_state, best_epoch = float("-inf"), None, -1
        best_metrics = None
        patience_counter = 0
        if self.fixed_split:
            print("Epoch\tTrain_Loss\tTrain_SRCC\tVal_SRCC\tVal_PLCC\tVal_KRCC")
        else:
            print("Epoch\tTrain_Loss\tTrain_SRCC")
        for epoch in range(self.config.epochs):
            loss, train_srcc = self.train_epoch()
            if self.fixed_split:
                metrics, _, _ = self.evaluate(self.validation_loader)
                if metrics["srcc"] > best_srcc:
                    best_srcc, best_epoch = metrics["srcc"], epoch
                    best_metrics = metrics
                    best_state = {name: value.detach().cpu().clone()
                                  for name, value in self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                print(f"{epoch + 1}\t{loss:.4f}\t{train_srcc:.4f}\t"
                      f"{metrics['srcc']:.4f}\t{metrics['plcc']:.4f}\t{metrics['krcc']:.4f}")
                if patience_counter >= 12:
                    print("Early stopping after 12 epochs without improvement.")
                    break
            else:
                print(f"{epoch + 1}\t{loss:.4f}\t{train_srcc:.4f}")
            self.scheduler.step()

        if self.fixed_split:
            selected_epoch = best_epoch + 1
            self.model.load_state_dict(best_state)
        else:
            selected_epoch = self.config.epochs
            best_state = {name: value.detach().cpu().clone()
                          for name, value in self.model.state_dict().items()}

        test_metrics, predictions, targets = self.evaluate(self.test_loader)
        result = {"run_id": self.run_id, "epoch": selected_epoch,
                  "selection_metrics": best_metrics, "metrics": test_metrics}
        save_checkpoint(self.checkpoint_path, best_state, result, self.config, selected_epoch, self.run_id)
        print(f"Selected epoch {selected_epoch}; test={test_metrics}; checkpoint={self.checkpoint_path}")
        return result, predictions, targets

    def test(self):
        checkpoint = load_checkpoint(self.checkpoint_path, self.model)
        if checkpoint["config"]["dataset"] != self.config.dataset or checkpoint["run_id"] != self.run_id:
            raise ValueError("Checkpoint dataset or run ID does not match the current run")
        if not self.fixed_split and checkpoint.get("metrics", {}).get("selection_metrics") is not None:
            raise ValueError("This five-fold checkpoint selected its epoch using test-set SRCC. "
                             "Retrain the fold before reporting its test metrics.")
        metrics, predictions, targets = self.evaluate(self.test_loader)
        result = {"run_id": self.run_id, "epoch": checkpoint["epoch"], "metrics": metrics}
        print(f"Test {self.run_id}: {metrics}")
        return result, predictions, targets

    def _batch_to_device(self, batch):
        return {name: value.to(self.device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                for name, value in batch.items()}
