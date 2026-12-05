"""
trainer.py

Complete pretraining pipeline for Monolingual Transformer Language Models.
Features:
1. AdamW optimization with decoupled weight decay (excludes LayerNorm and biases).
2. Cosine Annealing learning rate schedule with linear warmup.
3. Gradient clipping (max_norm=1.0) and mixed precision (FP16 / BF16).
4. Full checkpoint saving and seamless interruption recovery (Requirement 2.2).
5. Validation evaluation tracking Cross-Entropy Loss, Perplexity (PPL), and Bits-Per-Byte (BPB).
6. Metrics logging to JSON, CSV, and console.
"""

import csv
import json
import math
import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple, Any
from pathlib import Path

from src.model import ModelConfig, DecoderTransformer


def configure_optimizers(
    model: DecoderTransformer,
    weight_decay: float = 0.01,
    learning_rate: float = 6e-4,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> AdamW:
    """
    Separates parameters into decay and no-decay groups.
    Biases and 1D normalization weights do not receive weight decay.
    """
    decay = set()
    no_decay = set()
    whitelist_weight_modules = (nn.Linear,)
    blacklist_weight_modules = (nn.LayerNorm, nn.Embedding)

    for mn, m in model.named_modules():
        for pn, p in m.named_parameters():
            fpn = f"{mn}.{pn}" if mn else pn
            if pn.endswith("bias"):
                no_decay.add(fpn)
            elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                decay.add(fpn)
            elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                no_decay.add(fpn)

    # Validate that all parameters are accounted for (filtering out deduplicated tied parameters)
    param_dict = {pn: p for pn, p in model.named_parameters()}
    decay = {pn for pn in decay if pn in param_dict}
    no_decay = {pn for pn in no_decay if pn in param_dict}

    inter_params = decay & no_decay
    union_params = decay | no_decay
    assert len(inter_params) == 0, f"Parameters {inter_params} in both decay & no_decay groups!"
    assert len(param_dict.keys() - union_params) == 0, f"Parameters {param_dict.keys() - union_params} not categorized!"

    optim_groups = [
        {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": weight_decay},
        {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
    ]

    optimizer = AdamW(optim_groups, lr=learning_rate, betas=betas, eps=eps)
    return optimizer


def get_cosine_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """
    Cosine learning rate schedule with linear warmup.
    """
    if step < warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


class Trainer:
    """
    Pretraining controller managing optimization, evaluation, checkpointing, and logging.
    """

    def __init__(
        self,
        model: DecoderTransformer,
        config: ModelConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        output_dir: str,
        learning_rate: float = 6e-4,
        min_lr: float = 6e-5,
        weight_decay: float = 0.01,
        max_steps: int = 50000,
        warmup_steps: int = 2000,
        grad_clip: float = 1.0,
        eval_interval: int = 500,
        save_interval: int = 1000,
        log_interval: int = 50,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        chars_per_token: float = 3.0,
        grad_accum_steps: int = 1,
        use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.learning_rate = learning_rate
        self.min_lr = min_lr
        self.weight_decay = weight_decay
        self.max_steps = max_steps
        self.warmup_steps = warmup_steps
        self.grad_clip = grad_clip
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.log_interval = log_interval
        self.device = device
        self.chars_per_token = chars_per_token
        self.grad_accum_steps = max(1, grad_accum_steps)
        is_cuda = (device == "cuda" or (isinstance(device, str) and device.startswith("cuda")))
        self.use_amp = use_amp and is_cuda and torch.cuda.is_available()
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.optimizer = configure_optimizers(
            self.model,
            weight_decay=weight_decay,
            learning_rate=learning_rate,
        )

        self.current_step = 0
        self.best_val_loss = float("inf")
        self.history = []

        # Setup CSV log file
        self.csv_log_path = self.output_dir / "training_log.csv"
        if not self.csv_log_path.exists():
            with open(self.csv_log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "train_loss", "val_loss", "val_ppl", "val_bpb", "lr", "tok_per_sec", "timestamp"])

    def save_checkpoint(self, path_or_filename: str = "best_model.pt", is_best: bool = False):
        """
        Saves model weights and metrics. To conserve disk quota, best_model.pt only stores
        model_state_dict and config (~105MB). latest_checkpoint.pt also includes optimizer state.
        """
        path = Path(path_or_filename)
        if not path.is_absolute() and not str(path).startswith(str(self.output_dir)):
            path = self.output_dir / path

        include_optimizer = ("latest" in str(path) or "checkpoint" in str(path))
        ckpt = {
            "step": self.current_step,
            "model_state_dict": self.model.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config.to_dict(),
            "history": self.history,
        }
        if include_optimizer:
            ckpt["optimizer_state_dict"] = self.optimizer.state_dict()

        # Temporary file save + atomic rename prevents corrupt files if interrupted
        temp_path = path.with_suffix(".tmp")
        try:
            torch.save(ckpt, temp_path)
            if temp_path.exists():
                temp_path.replace(path)
        except Exception as e:
            print(f"[!] Warning: Failed to save checkpoint to {path}: {e}")
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    def load_checkpoint(self, checkpoint_path: str):
        """
        Restores training state from checkpoint.
        """
        print(f"Loading checkpoint from: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.current_step = ckpt.get("step", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        self.history = ckpt.get("history", [])
        print(f"[RESUME] Resumed successfully at step {self.current_step} (Best Val Loss: {self.best_val_loss:.4f})")

    @torch.no_grad()
    def evaluate(self, max_eval_batches: int = 50) -> Dict[str, float]:
        """
        Evaluates model on validation data, computing Cross-Entropy Loss, Perplexity, and Bits-Per-Byte.
        """
        self.model.eval()
        total_loss = 0.0
        total_batches = 0

        for idx, (x, y) in enumerate(self.val_loader):
            if idx >= max_eval_batches:
                break
            x, y = x.to(self.device), y.to(self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                out = self.model(x, targets=y)
                loss = out["loss"]
            total_loss += loss.item()
            total_batches += 1

        avg_loss = total_loss / max(1, total_batches)
        ppl = math.exp(min(avg_loss, 20.0))  # Cap to prevent math overflow

        # Calculate BPB (Assuming approx avg chars/token from tokenizer report ~3.0 bytes/token for Indic)
        bytes_per_token = max(1.0, self.chars_per_token)
        bpb = avg_loss / (math.log(2.0) * bytes_per_token)

        self.model.train()
        return {
            "val_loss": avg_loss,
            "val_ppl": ppl,
            "val_bpb": bpb,
        }

    def train(self):
        """
        Main pretraining loop executing optimization, scheduling, checkpointing, and evaluation.
        """
        self.model.train()
        print(f"Starting pretraining on device: {self.device}")
        print(f"Target steps: {self.max_steps:,} | Batch size: {self.train_loader.batch_size} | Context: {self.config.max_seq_len}")

        train_iter = iter(self.train_loader)
        start_time = time.time()
        running_loss = 0.0
        step_in_epoch = 0

        while self.current_step < self.max_steps:
            self.current_step += 1
            step_start = time.time()

            # Fetch batch
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                x, y = next(train_iter)

            x, y = x.to(self.device), y.to(self.device)

            # Update Learning Rate according to Cosine Schedule
            lr = get_cosine_lr(
                step=self.current_step,
                warmup_steps=self.warmup_steps,
                max_steps=self.max_steps,
                max_lr=self.learning_rate,
                min_lr=self.min_lr,
            )
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Forward & Backward Pass with Gradient Accumulation & AMP
            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for micro_step in range(self.grad_accum_steps):
                if micro_step > 0:
                    try:
                        x, y = next(train_iter)
                    except StopIteration:
                        train_iter = iter(self.train_loader)
                        x, y = next(train_iter)
                    x, y = x.to(self.device), y.to(self.device)

                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    out = self.model(x, targets=y)
                    loss = out["loss"] / self.grad_accum_steps

                self.scaler.scale(loss).backward()
                accum_loss += loss.item() * self.grad_accum_steps

            # Gradient Clipping
            if self.grad_clip > 0.0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += accum_loss
            step_in_epoch += 1

            # Logging
            if self.current_step % self.log_interval == 0:
                avg_train_loss = running_loss / self.log_interval
                running_loss = 0.0
                elapsed = time.time() - step_start
                tokens_per_sec = (x.size(0) * self.grad_accum_steps * x.size(1)) / max(1e-5, elapsed)

                print(
                    f"Step {self.current_step:6d}/{self.max_steps} | "
                    f"Train Loss: {avg_train_loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Throughput: {tokens_per_sec:,.0f} tok/s | "
                    f"Step Time: {elapsed*1000:.1f}ms"
                )

            # Validation Evaluation
            if self.current_step % self.eval_interval == 0 or self.current_step == self.max_steps:
                eval_metrics = self.evaluate()
                val_loss = eval_metrics["val_loss"]
                val_ppl = eval_metrics["val_ppl"]
                val_bpb = eval_metrics["val_bpb"]

                print(
                    f"\n>>> [EVALUATION] Step {self.current_step} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Val PPL: {val_ppl:.2f} | "
                    f"Val BPB: {val_bpb:.4f} <<<\n"
                )

                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss

                # Record history
                entry = {
                    "step": self.current_step,
                    "train_loss": avg_train_loss if "avg_train_loss" in locals() else loss.item(),
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "val_bpb": val_bpb,
                    "lr": lr,
                    "tokens_per_sec": tokens_per_sec if "tokens_per_sec" in locals() else 0,
                    "time_sec": time.time() - start_time,
                }
                self.history.append(entry)

                # Write to CSV log
                with open(self.csv_log_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        entry["step"],
                        f"{entry['train_loss']:.4f}",
                        f"{entry['val_loss']:.4f}",
                        f"{entry['val_ppl']:.2f}",
                        f"{entry['val_bpb']:.4f}",
                        f"{entry['lr']:.2e}",
                        f"{entry['tokens_per_sec']:.0f}",
                        f"{entry['time_sec']:.1f}",
                    ])

                # Save JSON history
                with open(self.output_dir / "metrics_history.json", "w", encoding="utf-8") as f:
                    json.dump(self.history, f, indent=2)

                # Save checkpoint: Only maintain 'best_model.pt' and rolling 'latest_checkpoint.pt'
                if is_best:
                    self.save_checkpoint("best_model.pt", is_best=True)
                if self.current_step % self.save_interval == 0:
                    self.save_checkpoint("latest_checkpoint.pt", is_best=False)

            # Regular Checkpoint saving
            elif self.current_step % self.save_interval == 0:
                self.save_checkpoint("latest_checkpoint.pt", is_best=False)

        # Final checkpoint save
        self.save_checkpoint("latest_checkpoint.pt", is_best=False)
        print(f"[COMPLETE] Pretraining finished after {self.current_step} steps. Total time: {(time.time()-start_time)/60:.1f} mins.")
