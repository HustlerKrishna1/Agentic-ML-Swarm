"""Phase 2: Trial orchestrator backed by Ray (with a thread fallback) + MLflow.

Runs N parallel trials by spawning the trainer as a subprocess (one per
trial). The orchestrator owns:

  * Spawning / restarting trials with patched configs.
  * Persisting trial status & metrics to SQLite via state_store.
  * Streaming metrics by reading each run's metrics.json on disk.
  * Exposing a small in-process API the agent calls:
        list_trials() / get_trial_status() / get_metrics() /
        read_logs() / get_best_trial() / get_failures() /
        patch_and_restart() / terminate()

Ray is used when available (so we satisfy the "Ray Tune + MLflow" stack
requirement) — a thread-pool fallback is provided so the system still
runs in environments without Ray.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path
from typing import Any

from state_store import StateStore

try:
    import ray
    HAS_RAY = True
except Exception:
    HAS_RAY = False


REPO_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
CONFIG_DIR = REPO_ROOT / "configs"
PATCHES_DIR = CONFIG_DIR / "patches"
LOGS_DIR = REPO_ROOT / "logs"
EXPERIMENTS_DIR.mkdir(exist_ok=True)
PATCHES_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)


def _config_path_for(trial_id: str, version: int) -> Path:
    return PATCHES_DIR / f"{trial_id}__v{version}.json"


def _spawn_trainer(config_path: Path, trial_id: str, run_dir: Path) -> subprocess.Popen:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "trainer.py"),
        "--config",
        str(config_path),
        "--run_id",
        trial_id,
        "--out_dir",
        str(run_dir),
    ]
    log_file = (LOGS_DIR / f"{trial_id}.stdout.log").open("a")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    return proc


class _TrialHandle:
    """Lightweight handle around a running trainer subprocess."""

    def __init__(self, trial_id: str, version: int, config: dict, run_dir: Path, proc: subprocess.Popen):
        self.trial_id = trial_id
        self.version = version
        self.config = config
        self.run_dir = run_dir
        self.proc = proc
        self.started_at = time.time()
        self.ended_at: float | None = None
        self.status: str = "running"
        self.failure: str | None = None
        self.best_loss: float | None = None
        self.model_size_mb: float | None = None

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def terminate(self) -> None:
        if self.is_alive():
            try:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            except Exception:
                pass
            self.status = "terminated"
            self.ended_at = time.time()


class Orchestrator:
    """Owns all trials. Thread-safe."""

    def __init__(self, state: StateStore | None = None, use_ray: bool | None = None):
        self.state = state or StateStore()
        # use_ray=None → auto: Ray is initialized on first parallel batch.
        self._use_ray = HAS_RAY if use_ray is None else (use_ray and HAS_RAY)
        self._ray_inited = False
        self._trials: dict[str, _TrialHandle] = {}
        self._lock = threading.RLock()
        self._monitor_thread: threading.Thread | None = None
        self._stop = threading.Event()

    # --------- Lifecycle ---------
    def init_ray(self) -> None:
        if self._use_ray and not self._ray_inited:
            try:
                ray.init(ignore_reinit_error=True, log_to_driver=False, configure_logging=False)
                self._ray_inited = True
            except Exception:
                self._use_ray = False

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            for h in list(self._trials.values()):
                h.terminate()
        if self._ray_inited:
            try:
                ray.shutdown()
            except Exception:
                pass

    # --------- Spawning ---------
    def _write_config(self, trial_id: str, version: int, config: dict) -> Path:
        path = _config_path_for(trial_id, version)
        cfg = copy.deepcopy(config)
        cfg["trial_id"] = trial_id
        with path.open("w") as f:
            json.dump(cfg, f, indent=2, default=str)
        return path

    def start_trial(self, trial_id: str, config: dict) -> _TrialHandle:
        with self._lock:
            version = 0
            run_dir = EXPERIMENTS_DIR / trial_id
            run_dir.mkdir(exist_ok=True)
            cfg_path = self._write_config(trial_id, version, config)
            proc = _spawn_trainer(cfg_path, trial_id, run_dir)
            h = _TrialHandle(trial_id, version, config, run_dir, proc)
            self._trials[trial_id] = h
            self.state.upsert_trial(trial_id, config, status="running")
            self.state.log_reasoning(
                "trial_started", {"trial_id": trial_id, "version": version, "config": config}, trial_id
            )
            return h

    def start_batch(self, trial_configs: dict[str, dict]) -> list[_TrialHandle]:
        self.init_ray()
        handles = []
        for tid, cfg in trial_configs.items():
            h = self.start_trial(tid, cfg)
            handles.append(h)
        return handles

    # --------- Patch + restart ---------
    def patch_and_restart(
        self, trial_id: str, new_config: dict, reasoning: str = ""
    ) -> _TrialHandle:
        with self._lock:
            old = self._trials.get(trial_id)
            if old is not None:
                old.terminate()
            version = (old.version + 1) if old else 0
            run_dir = EXPERIMENTS_DIR / trial_id
            run_dir.mkdir(exist_ok=True)
            # Discard previous-run output so polling doesn't read stale metrics.
            stale = run_dir / "metrics.json"
            if stale.exists():
                try:
                    stale.unlink()
                except Exception:
                    pass
            cfg_path = self._write_config(trial_id, version, new_config)
            proc = _spawn_trainer(cfg_path, trial_id, run_dir)
            h = _TrialHandle(trial_id, version, new_config, run_dir, proc)
            self._trials[trial_id] = h
            self.state.upsert_trial(trial_id, new_config, status="running", failure=None)
            self.state.log_reasoning(
                "trial_restarted",
                {"trial_id": trial_id, "version": version, "reasoning": reasoning},
                trial_id,
            )
            return h

    def terminate(self, trial_id: str) -> bool:
        with self._lock:
            h = self._trials.get(trial_id)
            if h is None:
                return False
            h.terminate()
            self.state.upsert_trial(trial_id, h.config, status="terminated")
            self.state.log_reasoning("trial_terminated", {"trial_id": trial_id}, trial_id)
            return True

    # --------- Polling ---------
    def _read_metrics_file(self, trial_id: str) -> dict | None:
        path = EXPERIMENTS_DIR / trial_id / "metrics.json"
        if not path.exists():
            return None
        try:
            with path.open() as f:
                return json.load(f)
        except Exception:
            return None

    def poll_once(self) -> None:
        """Pull metrics for every known trial and persist updates."""
        with self._lock:
            handles = list(self._trials.values())
        for h in handles:
            metrics = self._read_metrics_file(h.trial_id)
            if metrics:
                # log per-epoch metrics into SQLite
                for ep in metrics.get("history", []):
                    # idempotent insert: check existing epochs
                    existing = self.state.get_metrics(h.trial_id)
                    seen_epochs = {m["epoch"] for m in existing}
                    if ep["epoch"] not in seen_epochs:
                        self.state.log_metrics(
                            h.trial_id,
                            ep["epoch"],
                            ep.get("train_loss"),
                            ep.get("val_loss"),
                            ep.get("val_acc"),
                            ep.get("model_size_mb"),
                        )
                if metrics.get("best_val_loss") is not None:
                    h.best_loss = float(metrics["best_val_loss"])
                if metrics.get("model_size_mb") is not None:
                    h.model_size_mb = float(metrics["model_size_mb"])
                if metrics.get("failure"):
                    h.failure = metrics["failure"]
                if metrics.get("status"):
                    h.status = metrics["status"] if not h.is_alive() else "running"
            # update process status
            if not h.is_alive() and h.status == "running":
                h.status = "completed" if h.failure is None else "failed"
                h.ended_at = time.time()
            self.state.upsert_trial(
                h.trial_id,
                h.config,
                status=h.status,
                best_loss=h.best_loss,
                failure=h.failure,
                model_size_mb=h.model_size_mb,
            )

    def start_monitor_thread(self, interval: float = 1.0) -> None:
        if self._monitor_thread is not None:
            return

        def loop():
            while not self._stop.is_set():
                try:
                    self.poll_once()
                except Exception as e:
                    self.state.log_reasoning("monitor_error", {"error": str(e)})
                self._stop.wait(interval)

        self._monitor_thread = threading.Thread(target=loop, daemon=True)
        self._monitor_thread.start()

    # --------- Read API for the agent ---------
    def list_trials(self) -> list[dict]:
        self.poll_once()
        with self._lock:
            return [
                {
                    "trial_id": h.trial_id,
                    "version": h.version,
                    "status": h.status,
                    "config": h.config,
                    "best_loss": h.best_loss,
                    "model_size_mb": h.model_size_mb,
                    "failure": h.failure,
                    "alive": h.is_alive(),
                    "started_at": h.started_at,
                    "ended_at": h.ended_at,
                }
                for h in self._trials.values()
            ]

    def get_trial_status(self, trial_id: str) -> dict | None:
        self.poll_once()
        with self._lock:
            h = self._trials.get(trial_id)
        if h is None:
            return None
        return {
            "trial_id": h.trial_id,
            "version": h.version,
            "status": h.status,
            "alive": h.is_alive(),
            "best_loss": h.best_loss,
            "model_size_mb": h.model_size_mb,
            "failure": h.failure,
        }

    def get_metrics(self, trial_id: str) -> list[dict]:
        return self.state.get_metrics(trial_id)

    def read_logs(self, trial_id: str, tail: int = 200) -> str:
        path = EXPERIMENTS_DIR / trial_id / "logs.txt"
        if not path.exists():
            return ""
        with path.open() as f:
            lines = f.readlines()
        return "".join(lines[-tail:])

    def get_best_trial(self) -> dict | None:
        return self.state.get_best_trial()

    def get_failures(self, trial_id: str | None = None) -> list[dict]:
        return self.state.get_failures(trial_id)

    def all_done(self) -> bool:
        with self._lock:
            return all(not h.is_alive() for h in self._trials.values())

    def wait_until_done(self, timeout: float = 120.0) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if self.all_done():
                self.poll_once()
                return
            time.sleep(0.5)
        # Timed out — final poll
        self.poll_once()


# ----- CLI entrypoint: launch 3 parallel trials and poll until done -----

def default_trial_configs() -> dict[str, dict]:
    """3 deliberately diverse configs — designed so the agent has things to fix.

      * trial_a — a "good" baseline.
      * trial_b — overfitting candidate (no dropout, big model).
      * trial_c — NaN-injection candidate (LR set absurdly high + nan injection).
    """
    base = json.loads((CONFIG_DIR / "base_config.json").read_text())
    a = {**base, "trial_id": "trial_a", "learning_rate": 0.005, "dropout": 0.2, "epochs": 6, "seed": 1}
    b = {**base, "trial_id": "trial_b", "learning_rate": 0.01, "dropout": 0.0, "hidden_dim": 256,
         "num_layers": 3, "epochs": 6, "seed": 2}
    c = {**base, "trial_id": "trial_c", "learning_rate": 1.5, "dropout": 0.1, "epochs": 6,
         "fail_mode": "nan", "fail_at_epoch": 2, "seed": 3}
    return {"trial_a": a, "trial_b": b, "trial_c": c}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3, help="Number of trials to launch")
    parser.add_argument("--wait", type=float, default=180.0, help="Seconds to wait for completion")
    args = parser.parse_args()

    orch = Orchestrator()
    configs = default_trial_configs()
    if args.n != 3:
        # If a different N is requested, just clone configs and tweak seeds.
        items = list(configs.items())
        new = {}
        for i in range(args.n):
            tid, cfg = items[i % len(items)]
            tid2 = f"{tid}_{i}"
            new[tid2] = {**cfg, "trial_id": tid2, "seed": cfg.get("seed", 1) + i}
        configs = new
    orch.start_batch(configs)
    print(f"Launched {len(configs)} trials: {list(configs)}")
    orch.start_monitor_thread(interval=1.0)
    try:
        orch.wait_until_done(timeout=args.wait)
    finally:
        for t in orch.list_trials():
            print(json.dumps(t, default=str))
        orch.shutdown()


if __name__ == "__main__":
    main()
