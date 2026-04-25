"""Phase 4 tests: SQLite state store."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from state_store import StateStore


@pytest.fixture
def store(tmp_path):
    return StateStore(db_path=tmp_path / "test.db")


def test_upsert_and_get_trial(store):
    cfg = {"learning_rate": 0.01, "dropout": 0.1, "max_model_size_mb": 10}
    store.upsert_trial("t1", cfg, status="running")
    trial = store.get_trial("t1")
    assert trial is not None
    assert trial["status"] == "running"
    assert trial["config"]["learning_rate"] == 0.01

    store.upsert_trial("t1", cfg, status="completed", best_loss=0.05, model_size_mb=2.3)
    trial = store.get_trial("t1")
    assert trial["status"] == "completed"
    assert trial["best_loss"] == pytest.approx(0.05)
    assert trial["model_size_mb"] == pytest.approx(2.3)


def test_log_metrics_and_history(store):
    cfg = {"learning_rate": 0.01, "max_model_size_mb": 10}
    store.upsert_trial("t1", cfg, status="running")
    for i in range(1, 4):
        store.log_metrics("t1", i, 1.0 / i, 1.2 / i, 0.9, 1.5)
    rows = store.get_metrics("t1")
    assert len(rows) == 3
    assert rows[0]["epoch"] == 1
    latest = store.latest_metrics("t1")
    assert latest["epoch"] == 3


def test_log_intervention_increments_count(store):
    cfg = {"learning_rate": 0.01, "max_model_size_mb": 10}
    store.upsert_trial("t1", cfg)
    iv_id = store.log_intervention(
        "t1",
        "NAN_LOSS",
        [{"param": "learning_rate", "op": "divide", "value": 10}],
        cfg,
        {**cfg, "learning_rate": 0.001},
        success=True,
        reasoning="nan detected",
    )
    assert iv_id > 0
    trial = store.get_trial("t1")
    assert trial["intervention_count"] == 1
    interventions = store.get_interventions("t1")
    assert interventions[0]["rule_name"] == "NAN_LOSS"
    assert interventions[0]["success"] == 1


def test_best_trial_respects_constraints(store):
    cfg_good = {"learning_rate": 0.01, "max_model_size_mb": 10}
    cfg_oversized = {"learning_rate": 0.005, "max_model_size_mb": 10}
    store.upsert_trial("t1", cfg_good, status="completed", best_loss=0.2, model_size_mb=2.0)
    store.upsert_trial("t2", cfg_oversized, status="completed", best_loss=0.05, model_size_mb=20.0)
    store.upsert_trial("t3", cfg_good, status="completed", best_loss=0.1, model_size_mb=8.0)
    best = store.get_best_trial()
    assert best["trial_id"] == "t3"  # t2 wins on loss but violates size constraint


def test_failures_listing(store):
    cfg = {"learning_rate": 0.01, "max_model_size_mb": 10}
    store.upsert_trial("t1", cfg, status="failed", failure="NAN_LOSS")
    store.upsert_trial("t2", cfg, status="completed", best_loss=0.1, model_size_mb=1.0)
    failures = store.get_failures()
    assert len(failures) == 1
    assert failures[0]["trial_id"] == "t1"


def test_similar_failed_configs(store):
    cfg = {"learning_rate": 0.5, "dropout": 0.1, "hidden_dim": 256, "num_layers": 3}
    store.upsert_trial("failed1", cfg, status="failed", failure="NAN_LOSS")
    similar = store.get_similar_failed_configs(cfg)
    assert len(similar) == 1
    assert similar[0]["trial_id"] == "failed1"
