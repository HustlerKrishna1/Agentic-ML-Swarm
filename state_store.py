"""Phase 4: SQLite-backed state store for the Agentic ML Swarm.

Persists trial status, per-epoch metrics, interventions, and reasoning
events. The agent reads/writes here; the orchestrator updates trial
status and metrics.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = REPO_ROOT / "agentic_ml_swarm.db"

_LOCK = threading.RLock()


SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    trial_id TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    best_loss REAL,
    intervention_count INTEGER NOT NULL DEFAULT 0,
    failure TEXT,
    model_size_mb REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    train_loss REAL,
    val_loss REAL,
    val_acc REAL,
    model_size_mb REAL,
    timestamp REAL NOT NULL,
    FOREIGN KEY(trial_id) REFERENCES trials(trial_id)
);
CREATE INDEX IF NOT EXISTS idx_metrics_trial ON metrics(trial_id);

CREATE TABLE IF NOT EXISTS interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    actions_json TEXT NOT NULL,
    old_config_json TEXT NOT NULL,
    new_config_json TEXT NOT NULL,
    success INTEGER NOT NULL,
    reasoning TEXT,
    timestamp REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_interv_trial ON interventions(trial_id);

CREATE TABLE IF NOT EXISTS reasoning (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id TEXT,
    event TEXT NOT NULL,
    payload_json TEXT,
    timestamp REAL NOT NULL
);
"""


def _config_hash(cfg: dict) -> str:
    payload = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


class StateStore:
    """Thread-safe SQLite wrapper used by orchestrator and agent."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self._init_db()

    @contextmanager
    def _connect(self):
        with _LOCK:
            conn = sqlite3.connect(str(self.db_path), timeout=30, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            try:
                yield conn
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    # ----- Trials -----
    def upsert_trial(
        self,
        trial_id: str,
        config: dict,
        status: str = "pending",
        best_loss: float | None = None,
        failure: str | None = None,
        model_size_mb: float | None = None,
    ) -> None:
        now = time.time()
        cfg_json = json.dumps(config, default=str)
        cfg_hash = _config_hash(config)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT trial_id, intervention_count FROM trials WHERE trial_id=?",
                (trial_id,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """INSERT INTO trials
                       (trial_id, config_json, config_hash, status, best_loss,
                        intervention_count, failure, model_size_mb, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?)""",
                    (
                        trial_id,
                        cfg_json,
                        cfg_hash,
                        status,
                        best_loss,
                        failure,
                        model_size_mb,
                        now,
                        now,
                    ),
                )
            else:
                conn.execute(
                    """UPDATE trials
                       SET config_json=?, config_hash=?, status=?, best_loss=?,
                           failure=?, model_size_mb=?, updated_at=?
                       WHERE trial_id=?""",
                    (
                        cfg_json,
                        cfg_hash,
                        status,
                        best_loss,
                        failure,
                        model_size_mb,
                        now,
                        trial_id,
                    ),
                )

    def get_trial(self, trial_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trials WHERE trial_id=?", (trial_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json"))
        return d

    def list_trials(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM trials ORDER BY created_at").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["config"] = json.loads(d.pop("config_json"))
            out.append(d)
        return out

    # ----- Metrics -----
    def log_metrics(
        self,
        trial_id: str,
        epoch: int,
        train_loss: float | None,
        val_loss: float | None,
        val_acc: float | None,
        model_size_mb: float | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO metrics
                   (trial_id, epoch, train_loss, val_loss, val_acc, model_size_mb, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (trial_id, epoch, train_loss, val_loss, val_acc, model_size_mb, time.time()),
            )

    def get_metrics(self, trial_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM metrics WHERE trial_id=? ORDER BY epoch", (trial_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def latest_metrics(self, trial_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM metrics WHERE trial_id=? ORDER BY epoch DESC LIMIT 1",
                (trial_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_trial_history(self, trial_id: str) -> dict:
        return {
            "trial": self.get_trial(trial_id),
            "metrics": self.get_metrics(trial_id),
            "interventions": self.get_interventions(trial_id),
        }

    # ----- Interventions -----
    def log_intervention(
        self,
        trial_id: str,
        rule_name: str,
        actions: list[dict],
        old_config: dict,
        new_config: dict,
        success: bool,
        reasoning: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO interventions
                   (trial_id, rule_name, actions_json, old_config_json,
                    new_config_json, success, reasoning, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    trial_id,
                    rule_name,
                    json.dumps(actions, default=str),
                    json.dumps(old_config, default=str),
                    json.dumps(new_config, default=str),
                    1 if success else 0,
                    reasoning,
                    time.time(),
                ),
            )
            conn.execute(
                "UPDATE trials SET intervention_count=intervention_count+1, updated_at=? WHERE trial_id=?",
                (time.time(), trial_id),
            )
            return cur.lastrowid

    def get_interventions(self, trial_id: str | None = None) -> list[dict]:
        with self._connect() as conn:
            if trial_id is None:
                rows = conn.execute(
                    "SELECT * FROM interventions ORDER BY timestamp"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM interventions WHERE trial_id=? ORDER BY timestamp",
                    (trial_id,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["actions"] = json.loads(d.pop("actions_json"))
            d["old_config"] = json.loads(d.pop("old_config_json"))
            d["new_config"] = json.loads(d.pop("new_config_json"))
            out.append(d)
        return out

    # ----- Reasoning -----
    def log_reasoning(
        self, event: str, payload: dict | None = None, trial_id: str | None = None
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO reasoning (trial_id, event, payload_json, timestamp) VALUES (?, ?, ?, ?)",
                (trial_id, event, json.dumps(payload or {}, default=str), time.time()),
            )

    def get_reasoning(self, limit: int = 200) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reasoning ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
            out.append(d)
        return list(reversed(out))

    # ----- Queries used by the agent -----
    def get_failures(self, trial_id: str | None = None) -> list[dict]:
        with self._connect() as conn:
            if trial_id is None:
                rows = conn.execute(
                    "SELECT trial_id, failure, status, best_loss, model_size_mb FROM trials WHERE failure IS NOT NULL"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT trial_id, failure, status, best_loss, model_size_mb FROM trials WHERE trial_id=? AND failure IS NOT NULL",
                    (trial_id,),
                ).fetchone()
                rows = [rows] if rows else []
        return [dict(r) for r in rows]

    def get_best_trial(self) -> dict | None:
        trials = self.list_trials()
        candidates = [
            t
            for t in trials
            if t.get("best_loss") is not None
            and t.get("model_size_mb") is not None
            and t["model_size_mb"] <= t["config"].get("max_model_size_mb", 10)
            and t.get("status") != "failed"
            and t.get("failure") is None
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda t: t["best_loss"])

    def get_similar_failed_configs(self, current_config: dict) -> list[dict]:
        """Return failed trials that share key hyperparameter values with current_config.
        Useful so the agent can avoid repeating mistakes."""
        keys = ("learning_rate", "dropout", "hidden_dim", "num_layers")
        out = []
        for t in self.list_trials():
            if t.get("status") != "failed":
                continue
            cfg = t.get("config", {})
            shared = sum(1 for k in keys if cfg.get(k) == current_config.get(k))
            if shared >= 2:
                out.append({**t, "shared_keys": shared})
        return out

    def reset(self) -> None:
        """Drop everything — handy for tests / fresh runs."""
        with self._connect() as conn:
            for table in ("metrics", "interventions", "reasoning", "trials"):
                conn.execute(f"DELETE FROM {table}")


def get_default_store() -> StateStore:
    return StateStore()


if __name__ == "__main__":
    s = StateStore()
    print(f"DB initialized at {s.db_path}")
    print(f"Trials: {len(s.list_trials())}")
