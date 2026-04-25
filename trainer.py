"""Phase 1: PyTorch trainer for the Agentic ML Swarm.

Loads a config JSON, trains a small MNIST classifier, logs every epoch to
MLflow, writes metrics/model/logs to disk, and supports deterministic
failure injection (NaN, OOM-sim, plateau) so the agent has something
to heal.

Interface:
    python trainer.py --config configs/base_config.json --run_id trial_123
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

try:
    import mlflow
    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False


REPO_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
MLRUNS_DIR = REPO_ROOT / "mlruns"
LOGS_DIR = REPO_ROOT / "logs"
EXPERIMENTS_DIR.mkdir(exist_ok=True)
MLRUNS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TinyMLP(nn.Module):
    """Small configurable MLP — size scales with hidden_dim/num_layers."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        layers = []
        in_dim = 28 * 28
        for _ in range(max(1, num_layers)):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.net(x)


def model_size_mb(model: nn.Module) -> float:
    bytes_total = sum(p.numel() * p.element_size() for p in model.parameters())
    bytes_total += sum(b.numel() * b.element_size() for b in model.buffers())
    return bytes_total / (1024 * 1024)


def synthetic_mnist(n_train: int, n_val: int, seed: int) -> tuple[TensorDataset, TensorDataset]:
    """Generate deterministic synthetic MNIST-shaped data so the trainer
    runs offline (no network downloads). Each digit class has a distinct
    Gaussian centroid in flattened pixel space."""
    g = torch.Generator().manual_seed(seed)
    centroids = torch.randn(10, 28 * 28, generator=g) * 1.5

    def make_split(n: int, gen: torch.Generator) -> TensorDataset:
        labels = torch.randint(0, 10, (n,), generator=gen)
        noise = torch.randn(n, 28 * 28, generator=gen) * 0.6
        data = centroids[labels] + noise
        data = data.view(n, 1, 28, 28).float()
        return TensorDataset(data, labels)

    train_gen = torch.Generator().manual_seed(seed + 1)
    val_gen = torch.Generator().manual_seed(seed + 2)
    return make_split(n_train, train_gen), make_split(n_val, val_gen)


def maybe_inject_failure(cfg: dict, epoch: int, loss: torch.Tensor) -> torch.Tensor:
    """Inject deterministic failures based on cfg['fail_mode']."""
    mode = cfg.get("fail_mode", "none")
    fail_at = int(cfg.get("fail_at_epoch", -1))
    if mode == "none" or epoch < fail_at:
        return loss
    if mode == "nan":
        return loss * float("nan")
    if mode == "explode":
        return loss * 1e12
    if mode == "oom":
        # Simulate OOM via a reported flag — actual allocation would be unsafe.
        raise RuntimeError("CUDA out of memory (simulated)")
    if mode == "plateau":
        # Force loss to stay flat by detaching & returning a constant-like tensor.
        return loss.detach() * 0 + 1.0
    return loss


def train_one_run(cfg: dict, run_id: str, run_dir: Path, log_file) -> dict:
    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TinyMLP(
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg.get("dropout", 0.2)),
    ).to(device)

    size_mb = model_size_mb(model)
    print(f"[{run_id}] model_size_mb={size_mb:.3f}", file=log_file, flush=True)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 0.01)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )

    train_ds, val_ds = synthetic_mnist(
        int(cfg.get("subset_size", 4000)),
        int(cfg.get("val_subset_size", 1000)),
        int(cfg.get("seed", 42)),
    )
    train_loader = DataLoader(
        train_ds, batch_size=int(cfg.get("batch_size", 64)), shuffle=True
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    epochs = int(cfg.get("epochs", 10))
    grad_clip = float(cfg.get("gradient_clip", 0.0))
    max_size = float(cfg.get("max_model_size_mb", 10))

    history = []
    best_val_loss = float("inf")
    failure: str | None = None

    if size_mb > max_size:
        failure = "MODEL_TOO_LARGE"
        print(
            f"[{run_id}] CONSTRAINT_VIOLATION model_size_mb={size_mb:.2f} > {max_size}",
            file=log_file,
            flush=True,
        )

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss = maybe_inject_failure(cfg, epoch, loss)
            if torch.isnan(loss) or torch.isinf(loss):
                failure = "NAN_LOSS"
                total_loss = float("nan")
                n_batches = 1
                break
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        train_loss = total_loss / max(1, n_batches)

        # Validation
        model.eval()
        val_loss_total = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                vl = F.cross_entropy(logits, y, reduction="sum")
                val_loss_total += float(vl.item())
                val_correct += int((logits.argmax(dim=1) == y).sum().item())
                val_total += int(y.size(0))
        val_loss = val_loss_total / max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        if not math.isnan(val_loss):
            best_val_loss = min(best_val_loss, val_loss)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "model_size_mb": size_mb,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(epoch_record)
        print(
            f"[{run_id}] epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
            file=log_file,
            flush=True,
        )

        if HAS_MLFLOW:
            try:
                mlflow.log_metrics(
                    {
                        "train_loss": float(train_loss) if not math.isnan(train_loss) else -1.0,
                        "val_loss": float(val_loss) if not math.isnan(val_loss) else -1.0,
                        "val_acc": float(val_acc),
                        "model_size_mb": float(size_mb),
                    },
                    step=epoch,
                )
            except Exception as e:
                print(f"[{run_id}] mlflow log failed: {e}", file=log_file, flush=True)

        if failure == "NAN_LOSS":
            break

    # Save model
    model_path = run_dir / "model.pt"
    try:
        torch.save(model.state_dict(), model_path)
    except Exception as e:
        print(f"[{run_id}] save model failed: {e}", file=log_file, flush=True)

    final = {
        "run_id": run_id,
        "config": cfg,
        "history": history,
        "best_val_loss": best_val_loss if best_val_loss != float("inf") else None,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "final_val_acc": history[-1]["val_acc"] if history else None,
        "model_size_mb": size_mb,
        "constraint_met": size_mb <= max_size and failure != "MODEL_TOO_LARGE",
        "failure": failure,
        "status": "failed" if failure else "completed",
    }
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config JSON")
    parser.add_argument("--run_id", required=True, help="Trial / run identifier")
    parser.add_argument(
        "--out_dir",
        default=None,
        help="Output dir (default: experiments/<run_id>)",
    )
    parser.add_argument(
        "--mlflow_uri",
        default=str(MLRUNS_DIR.as_uri()),
        help="MLflow tracking URI",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    with cfg_path.open() as f:
        cfg = json.load(f)
    cfg["trial_id"] = args.run_id

    run_dir = Path(args.out_dir) if args.out_dir else EXPERIMENTS_DIR / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "logs.txt"
    log_file = log_path.open("w")

    if HAS_MLFLOW:
        try:
            mlflow.set_tracking_uri(args.mlflow_uri)
            mlflow.set_experiment("agentic-ml-swarm")
            mlflow.start_run(run_name=args.run_id)
            mlflow.log_params({k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool))})
        except Exception as e:
            print(f"[{args.run_id}] mlflow init failed: {e}", file=log_file, flush=True)

    started = time.time()
    try:
        result = train_one_run(cfg, args.run_id, run_dir, log_file)
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[{args.run_id}] EXCEPTION {e}\n{tb}", file=log_file, flush=True)
        result = {
            "run_id": args.run_id,
            "config": cfg,
            "history": [],
            "best_val_loss": None,
            "final_val_loss": None,
            "final_val_acc": None,
            "model_size_mb": None,
            "constraint_met": False,
            "failure": "EXCEPTION",
            "status": "failed",
            "error": str(e),
        }
    finally:
        result["elapsed_s"] = time.time() - started
        with (run_dir / "metrics.json").open("w") as f:
            json.dump(result, f, indent=2, default=str)
        if HAS_MLFLOW:
            try:
                mlflow.log_artifact(str(run_dir / "metrics.json"))
                mlflow.log_artifact(str(log_path))
                mlflow.end_run(status="FINISHED" if result["status"] == "completed" else "FAILED")
            except Exception:
                pass
        log_file.close()

    # Print a one-line summary to stdout for parent processes.
    print(json.dumps({
        "run_id": result["run_id"],
        "status": result["status"],
        "best_val_loss": result["best_val_loss"],
        "model_size_mb": result["model_size_mb"],
        "failure": result["failure"],
    }))


if __name__ == "__main__":
    main()
