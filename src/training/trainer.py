import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.losses import warmup_lambda, total_loss as compute_total_loss


class SSADPTrainer:
    def __init__(
        self,
        model:           nn.Module,
        train_loader:    DataLoader,
        val_loader:      DataLoader,
        num_classes:     int,
        lr:              float = 2e-4,
        weight_decay:    float = 0.01,
        max_epochs:      int   = 15,
        patience:        int   = 5,
        lambda_pred_max: float = 0.1,
        warmup_epochs:   int   = 3,
        device:          str   = "cuda",
        save_dir:        str   = "results",
        run_name:        str   = "run",
    ):
        self.model    = model.to(device)
        self.train_dl = train_loader
        self.val_dl   = val_loader
        self.device   = device
        self.max_epochs      = max_epochs
        self.patience        = patience
        self.lambda_pred_max = lambda_pred_max
        self.warmup_epochs   = warmup_epochs
        self.save_dir  = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.run_name  = run_name
        self.history   = []

        self.optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay,
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max_epochs)

    def _epoch(self, loader: DataLoader, epoch: int, train: bool) -> dict:
        self.model.train(train)
        total_loss_val, correct, n = 0.0, 0, 0
        lambda_p = warmup_lambda(epoch, self.lambda_pred_max, self.warmup_epochs)

        with torch.set_grad_enabled(train):
            for batch in tqdm(loader, desc=f"{'train' if train else 'val'} e{epoch}",
                              leave=False):
                hidden = [h.to(self.device) for h in batch["hidden_states"]]
                mask   = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                logits, adp_loss = self.model(hidden, mask, labels)
                task_l = nn.functional.cross_entropy(logits, labels)
                loss   = compute_total_loss(task_l, adp_loss, lambda_p)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                B = labels.size(0)
                total_loss_val += loss.item() * B
                correct += (logits.argmax(-1) == labels).sum().item()
                n += B

        return {"loss": total_loss_val / n, "accuracy": correct / n,
                "lambda_p": lambda_p}

    def train(self) -> dict:
        best_val_acc, patience_cnt = 0.0, 0
        best_ckpt   = self.save_dir / f"{self.run_name}_best.pt"
        resume_ckpt = self.save_dir / f"{self.run_name}_resume.pt"
        start_epoch = 1

        if resume_ckpt.exists():
            ckpt = torch.load(resume_ckpt, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch   = ckpt["epoch"] + 1
            best_val_acc  = ckpt["best_val_acc"]
            patience_cnt  = ckpt["patience_cnt"]
            self.history  = ckpt["history"]
            print(f"Resumed from epoch {ckpt['epoch']}  "
                  f"(best_val_acc={best_val_acc:.4f}, patience={patience_cnt})")

        for epoch in range(start_epoch, self.max_epochs + 1):
            t0  = time.time()
            tr  = self._epoch(self.train_dl, epoch, train=True)
            val = self._epoch(self.val_dl,   epoch, train=False)
            self.scheduler.step()

            row = {"epoch": epoch, "train": tr, "val": val,
                   "time": time.time() - t0}
            self.history.append(row)
            print(f"E{epoch:02d} | train={tr['accuracy']:.4f} | "
                  f"val={val['accuracy']:.4f} | λ={tr['lambda_p']:.4f}")

            if val["accuracy"] > best_val_acc:
                best_val_acc = val["accuracy"]
                patience_cnt = 0
                torch.save(self.model.state_dict(), best_ckpt)
            else:
                patience_cnt += 1
                if patience_cnt >= self.patience:
                    print(f"Early stopping at epoch {epoch}")
                    # save final resume state so a re-run sees early stop
                    torch.save({
                        "epoch": epoch, "model": self.model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "best_val_acc": best_val_acc,
                        "patience_cnt": patience_cnt,
                        "history": self.history,
                    }, resume_ckpt)
                    break

            # save resume checkpoint after every epoch
            torch.save({
                "epoch": epoch, "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "patience_cnt": patience_cnt,
                "history": self.history,
            }, resume_ckpt)

        self.model.load_state_dict(torch.load(best_ckpt, weights_only=True))
        final_val = self._epoch(self.val_dl, 0, train=False)

        result = {
            "run_name":         self.run_name,
            "best_val_acc":     best_val_acc,
            "final_val_acc":    final_val["accuracy"],
            "history":          self.history,
            "trainable_params": sum(p.numel() for p in self.model.parameters()
                                    if p.requires_grad),
        }
        out = self.save_dir / f"{self.run_name}_result.json"
        out.write_text(json.dumps(result, indent=2))
        resume_ckpt.unlink(missing_ok=True)  # clean up: run is complete
        return result
