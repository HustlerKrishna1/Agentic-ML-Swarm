"""Phase 3 tests: deterministic intervention rules."""

from __future__ import annotations

import math

import pytest

from agent_rules import (
    RULES_BY_NAME,
    apply_rule,
    classify_failure,
    select_rule,
)


def base_cfg(**overrides):
    cfg = {
        "learning_rate": 0.01,
        "dropout": 0.1,
        "batch_size": 64,
        "hidden_dim": 128,
        "num_layers": 2,
        "weight_decay": 1e-4,
        "gradient_clip": 0.0,
        "max_model_size_mb": 10,
    }
    cfg.update(overrides)
    return cfg


def test_nan_loss_rule_lowers_lr_and_adds_clip():
    cfg = base_cfg(learning_rate=0.5)
    state = {"failure": "NAN_LOSS", "train_loss": float("nan"), "val_loss": float("nan"), **cfg}
    assert classify_failure(state) == "NAN_LOSS"
    rule = select_rule(state)
    new_cfg, applied = apply_rule(rule, cfg)
    assert new_cfg["learning_rate"] == pytest.approx(0.05)
    assert new_cfg["gradient_clip"] == 1.0


def test_overfitting_rule_adds_dropout():
    cfg = base_cfg(dropout=0.1, weight_decay=1e-4)
    state = {"train_loss": 0.05, "val_loss": 0.4, **cfg}
    assert classify_failure(state) == "OVERFITTING"
    rule = select_rule(state)
    new_cfg, applied = apply_rule(rule, cfg)
    assert new_cfg["dropout"] == pytest.approx(0.3)
    assert new_cfg["weight_decay"] == pytest.approx(5e-4)


def test_no_learning_rule_bumps_lr():
    cfg = base_cfg(learning_rate=0.001)
    state = {"train_loss": 2.0, "epochs_without_improvement": 4, **cfg}
    assert classify_failure(state) == "NO_LEARNING"
    rule = select_rule(state)
    new_cfg, _ = apply_rule(rule, cfg)
    assert new_cfg["learning_rate"] == pytest.approx(0.003)


def test_plateau_rule_halves_lr():
    cfg = base_cfg(learning_rate=0.01)
    state = {"train_loss": 0.5, "val_loss": 0.6, "epochs_without_improvement": 6, **cfg}
    # NO_LEARNING fires first only if train_loss>1.5 — here it's 0.5 so PLATEAU triggers.
    label = classify_failure(state)
    assert label == "PLATEAU"
    rule = select_rule(state)
    new_cfg, _ = apply_rule(rule, cfg)
    assert new_cfg["learning_rate"] == pytest.approx(0.005)


def test_oom_rule_shrinks_batch_and_hidden():
    cfg = base_cfg(batch_size=64, hidden_dim=256)
    state = {"failure": "OOM", **cfg}
    assert classify_failure(state) == "OOM"
    new_cfg, _ = apply_rule(select_rule(state), cfg)
    assert new_cfg["batch_size"] == 32
    assert new_cfg["hidden_dim"] == 128


def test_model_too_large_rule_shrinks_capacity():
    cfg = base_cfg(hidden_dim=512, num_layers=3)
    state = {"model_size_mb": 25.0, "max_model_size_mb": 10, **cfg}
    assert classify_failure(state) == "MODEL_TOO_LARGE"
    new_cfg, _ = apply_rule(select_rule(state), cfg)
    assert new_cfg["hidden_dim"] == 256
    assert new_cfg["num_layers"] == 2


def test_exploding_loss_rule_lowers_lr():
    cfg = base_cfg(learning_rate=0.1, gradient_clip=0.0)
    state = {"train_loss": 1e6, **cfg}
    assert classify_failure(state) == "EXPLODING_LOSS"
    new_cfg, _ = apply_rule(select_rule(state), cfg)
    assert new_cfg["learning_rate"] == pytest.approx(0.02)
    assert new_cfg["gradient_clip"] == 1.0


def test_no_failure_returns_no_rule():
    cfg = base_cfg()
    state = {"train_loss": 0.1, "val_loss": 0.12, "epochs_without_improvement": 0, **cfg}
    assert classify_failure(state) is None
    assert select_rule(state) is None


def test_apply_rule_preserves_int_types():
    cfg = base_cfg(batch_size=8, hidden_dim=16)
    rule = RULES_BY_NAME["OOM"]
    new_cfg, _ = apply_rule(rule, cfg)
    # min batch_size=8, min hidden_dim=32 enforced by clamp ops
    assert isinstance(new_cfg["batch_size"], int)
    assert isinstance(new_cfg["hidden_dim"], int)
    assert new_cfg["batch_size"] >= 8
    assert new_cfg["hidden_dim"] >= 32
