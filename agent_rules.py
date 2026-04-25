"""Phase 3: Deterministic intervention rules for the self-healing agent.

A rule is { name, description, classify, condition, actions }.

`classify` returns a failure label (or None) given the trial state — it
is used by the agent to label what is wrong without committing to a
patch yet. `condition` decides whether the rule's actions should fire.
`actions` mutate a config dict using the operations: set, add, multiply,
divide, min, max, clamp.

The rules are intentionally small + composable so the agent's decisions
are auditable. Every patch is logged with the rule name and reasoning.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable


def _execute_op(current: Any, op: str, value: Any) -> Any:
    if current is None:
        current = 0
    if op == "set":
        return value
    if op == "add":
        return float(current) + float(value)
    if op == "multiply":
        return float(current) * float(value)
    if op == "divide":
        return float(current) / float(value)
    if op == "min":
        return min(float(current), float(value))
    if op == "max":
        return max(float(current), float(value))
    if op == "clamp":
        lo, hi = value
        return max(float(lo), min(float(hi), float(current)))
    raise ValueError(f"Unknown op: {op}")


@dataclass
class Rule:
    name: str
    description: str
    classify: Callable[[dict], str | None]
    condition: Callable[[dict], bool]
    actions: list[dict] = field(default_factory=list)


def _safe(metrics: dict, key: str, default: float = float("inf")) -> float:
    v = metrics.get(key)
    if v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default


def _present(metrics: dict, key: str) -> bool:
    """True when the metric is actually populated (not None / not NaN)."""
    v = metrics.get(key)
    if v is None:
        return False
    try:
        fv = float(v)
    except Exception:
        return False
    return not math.isnan(fv) and not math.isinf(fv)


# ---------------- Rule definitions ----------------

INTERVENTION_RULES: list[Rule] = [
    Rule(
        name="NAN_LOSS",
        description="Loss became NaN/Inf. Lower LR aggressively and add gradient clipping.",
        classify=lambda m: "NAN_LOSS"
        if (
            m.get("failure") == "NAN_LOSS"
            or (m.get("val_loss") is not None and math.isnan(_safe(m, "val_loss")))
            or (m.get("train_loss") is not None and math.isnan(_safe(m, "train_loss")))
        )
        else None,
        condition=lambda m: (
            m.get("failure") == "NAN_LOSS"
            or math.isnan(_safe(m, "val_loss", 0.0))
            or math.isnan(_safe(m, "train_loss", 0.0))
        ),
        actions=[
            {"param": "learning_rate", "op": "divide", "value": 10.0},
            {"param": "gradient_clip", "op": "set", "value": 1.0},
            {"param": "fail_mode", "op": "set", "value": "none"},
        ],
    ),
    Rule(
        name="OVERFITTING",
        description="train_loss << val_loss → add dropout, increase weight decay.",
        classify=lambda m: "OVERFITTING"
        if (
            _present(m, "train_loss")
            and _present(m, "val_loss")
            and _safe(m, "train_loss") > 0
            and _safe(m, "val_loss") > 2 * _safe(m, "train_loss")
            and _safe(m, "train_loss") < 1.0
        )
        else None,
        condition=lambda m: (
            _present(m, "train_loss")
            and _present(m, "val_loss")
            and _safe(m, "train_loss") > 0
            and _safe(m, "val_loss") > 2 * _safe(m, "train_loss")
            and _safe(m, "train_loss") < 1.0
        ),
        actions=[
            {"param": "dropout", "op": "add", "value": 0.2},
            {"param": "dropout", "op": "clamp", "value": [0.0, 0.7]},
            {"param": "weight_decay", "op": "multiply", "value": 5.0},
        ],
    ),
    Rule(
        name="NO_LEARNING",
        description="Train loss flat / barely moves over many epochs → bump LR.",
        classify=lambda m: "NO_LEARNING"
        if (
            _present(m, "train_loss")
            and m.get("epochs_without_improvement", 0) >= 3
            and _safe(m, "train_loss", 0) > 1.5
        )
        else None,
        condition=lambda m: (
            _present(m, "train_loss")
            and m.get("epochs_without_improvement", 0) >= 3
            and _safe(m, "train_loss", 0) > 1.5
        ),
        actions=[
            {"param": "learning_rate", "op": "multiply", "value": 3.0},
            {"param": "learning_rate", "op": "clamp", "value": [1e-5, 0.5]},
        ],
    ),
    Rule(
        name="PLATEAU",
        description="Val loss has not improved in N epochs → halve LR (LR scheduler-style).",
        classify=lambda m: "PLATEAU"
        if m.get("epochs_without_improvement", 0) >= 5
        else None,
        condition=lambda m: m.get("epochs_without_improvement", 0) >= 5,
        actions=[
            {"param": "learning_rate", "op": "divide", "value": 2.0},
            {"param": "learning_rate", "op": "clamp", "value": [1e-6, 0.5]},
        ],
    ),
    Rule(
        name="OOM",
        description="Out-of-memory simulated → halve batch size and shrink hidden_dim.",
        classify=lambda m: "OOM" if m.get("failure") == "OOM" else None,
        condition=lambda m: m.get("failure") == "OOM",
        actions=[
            {"param": "batch_size", "op": "divide", "value": 2.0},
            {"param": "batch_size", "op": "max", "value": 8},
            {"param": "hidden_dim", "op": "divide", "value": 2.0},
            {"param": "hidden_dim", "op": "max", "value": 32},
            {"param": "fail_mode", "op": "set", "value": "none"},
        ],
    ),
    Rule(
        name="MODEL_TOO_LARGE",
        description="Model exceeds the size budget → shrink hidden_dim & layers.",
        classify=lambda m: "MODEL_TOO_LARGE"
        if (
            (_present(m, "model_size_mb")
             and _safe(m, "model_size_mb", 0) > _safe(m, "max_model_size_mb", 10))
            or m.get("failure") == "MODEL_TOO_LARGE"
        )
        else None,
        condition=lambda m: (
            (_present(m, "model_size_mb")
             and _safe(m, "model_size_mb", 0) > _safe(m, "max_model_size_mb", 10))
            or m.get("failure") == "MODEL_TOO_LARGE"
        ),
        actions=[
            {"param": "hidden_dim", "op": "divide", "value": 2.0},
            {"param": "hidden_dim", "op": "max", "value": 16},
            {"param": "num_layers", "op": "add", "value": -1},
            {"param": "num_layers", "op": "max", "value": 1},
        ],
    ),
    Rule(
        name="EXPLODING_LOSS",
        description="Loss is huge but finite → lower LR and add grad clipping.",
        classify=lambda m: "EXPLODING_LOSS"
        if (_present(m, "train_loss") and _safe(m, "train_loss") > 50.0)
        else None,
        condition=lambda m: (
            _present(m, "train_loss") and _safe(m, "train_loss") > 50.0
        ),
        actions=[
            {"param": "learning_rate", "op": "divide", "value": 5.0},
            {"param": "gradient_clip", "op": "max", "value": 1.0},
        ],
    ),
]


RULES_BY_NAME = {r.name: r for r in INTERVENTION_RULES}


def classify_failure(state: dict) -> str | None:
    """Run all rule classifiers in priority order and return the first label.

    `state` is a flat dict combining latest metrics, config, and trial fields:
    `failure`, `val_loss`, `train_loss`, `model_size_mb`, `max_model_size_mb`,
    `epochs_without_improvement`.
    """
    for rule in INTERVENTION_RULES:
        label = rule.classify(state)
        if label:
            return label
    return None


def select_rule(state: dict) -> Rule | None:
    failure = classify_failure(state)
    if failure is None:
        return None
    return RULES_BY_NAME.get(failure)


def apply_rule(rule: Rule, current_config: dict) -> tuple[dict, list[dict]]:
    """Return (new_config, applied_actions). Pure — no side effects."""
    new_config = copy.deepcopy(current_config)
    applied = []
    for action in rule.actions:
        param = action["param"]
        op = action["op"]
        value = action["value"]
        old_value = new_config.get(param)
        new_value = _execute_op(old_value, op, value)
        # Coerce to int for int-typed hyperparams
        if param in {"batch_size", "hidden_dim", "num_layers", "epochs"}:
            new_value = max(1, int(new_value))
        new_config[param] = new_value
        applied.append(
            {"param": param, "op": op, "value": value, "old": old_value, "new": new_value}
        )
    return new_config, applied


def reasoning_for(rule: Rule, state: dict, applied: list[dict]) -> str:
    bits = [f"Detected {rule.name}: {rule.description}"]
    if state.get("val_loss") is not None:
        bits.append(f"val_loss={state.get('val_loss')}")
    if state.get("train_loss") is not None:
        bits.append(f"train_loss={state.get('train_loss')}")
    if state.get("epochs_without_improvement"):
        bits.append(f"plateau_epochs={state.get('epochs_without_improvement')}")
    if state.get("model_size_mb") is not None:
        bits.append(f"size_mb={state.get('model_size_mb')}")
    bits.append("Applied: " + "; ".join(
        f"{a['param']} {a['op']} {a['value']} ({a['old']}→{a['new']})" for a in applied
    ))
    return " | ".join(bits)


if __name__ == "__main__":
    # Quick demo
    cfg = {"learning_rate": 0.1, "dropout": 0.1, "batch_size": 64, "hidden_dim": 128, "num_layers": 2, "weight_decay": 1e-4, "gradient_clip": 0.0}
    state = {"failure": "NAN_LOSS", "train_loss": float("nan"), "val_loss": float("nan"), **cfg}
    rule = select_rule(state)
    new_cfg, applied = apply_rule(rule, cfg)
    print("Rule:", rule.name)
    print("New config:", new_cfg)
    print("Reasoning:", reasoning_for(rule, state, applied))
