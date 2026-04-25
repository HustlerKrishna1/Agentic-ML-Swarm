"""Phase 5: Self-healing agent loop.

The agent OBSERVE → DIAGNOSE → DECIDE → ACT → LOG every few seconds.
It NEVER edits .py files, NEVER kills processes via os.system, NEVER
runs arbitrary shell commands. Its only side effects go through the
orchestrator's narrow API:

  * orchestrator.list_trials()
  * orchestrator.get_metrics(trial_id)
  * orchestrator.read_logs(trial_id)
  * orchestrator.patch_and_restart(trial_id, new_config, reasoning)
  * orchestrator.terminate(trial_id)

Every decision is logged to logs/agent_reasoning.log AND state_store.reasoning.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

from agent_rules import (
    INTERVENTION_RULES,
    RULES_BY_NAME,
    apply_rule,
    classify_failure,
    reasoning_for,
    select_rule,
)
from orchestrator import Orchestrator, default_trial_configs
from state_store import StateStore

REPO_ROOT = Path(__file__).resolve().parent
LOGS_DIR = REPO_ROOT / "logs"
REPORTS_DIR = REPO_ROOT / "reports"
LOGS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


# ---------- Decision helpers ----------

def _epochs_without_improvement(metrics_rows: list[dict]) -> int:
    if not metrics_rows:
        return 0
    best = float("inf")
    streak = 0
    for m in metrics_rows:
        v = m.get("val_loss")
        if v is None or (isinstance(v, float) and math.isnan(v)):
            streak += 1
            continue
        if v < best - 1e-6:
            best = v
            streak = 0
        else:
            streak += 1
    return streak


def build_state_for_rules(trial: dict, metrics_rows: list[dict]) -> dict:
    latest = metrics_rows[-1] if metrics_rows else {}
    cfg = trial.get("config", {})
    return {
        "trial_id": trial["trial_id"],
        "failure": trial.get("failure"),
        "status": trial.get("status"),
        "train_loss": latest.get("train_loss"),
        "val_loss": latest.get("val_loss"),
        "val_acc": latest.get("val_acc"),
        "model_size_mb": trial.get("model_size_mb") or latest.get("model_size_mb"),
        "max_model_size_mb": cfg.get("max_model_size_mb", 10),
        "epochs_without_improvement": _epochs_without_improvement(metrics_rows),
        # Pass-through config so rule conditions can inspect them.
        **{k: v for k, v in cfg.items() if not isinstance(v, dict)},
    }


def should_intervene(state: dict, max_interventions: int, current_count: int) -> tuple[bool, str]:
    label = classify_failure(state)
    needs_action = False
    reason = "no_action_needed"
    if state.get("model_size_mb") and state["model_size_mb"] > state.get("max_model_size_mb", 10):
        needs_action, reason = True, "constraint_violated"
    elif state.get("failure"):
        needs_action, reason = True, f"failure:{state['failure']}"
    elif state.get("val_loss") is not None and isinstance(state["val_loss"], float) and math.isnan(state["val_loss"]):
        needs_action, reason = True, "nan_val_loss"
    elif state.get("epochs_without_improvement", 0) >= 5:
        needs_action, reason = True, "plateau"
    elif label:
        needs_action, reason = True, f"rule_match:{label}"

    if not needs_action:
        return False, reason
    if current_count >= max_interventions:
        return False, "intervention_budget_exhausted"
    return True, reason


# ---------- Agent loop ----------

class Agent:
    def __init__(
        self,
        orchestrator: Orchestrator,
        state: StateStore,
        poll_interval: float = 5.0,
        max_interventions_per_trial: int = 3,
        log_path: Path = LOGS_DIR / "agent_reasoning.log",
    ):
        self.orch = orchestrator
        self.state = state
        self.poll_interval = poll_interval
        self.max_interventions_per_trial = max_interventions_per_trial
        self.intervention_counts: dict[str, int] = {}

        self.log = logging.getLogger("agent")
        self.log.setLevel(logging.DEBUG)
        # Don't double-add handlers across reruns.
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path for h in self.log.handlers):
            fh = logging.FileHandler(log_path)
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.log.addHandler(fh)
        if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in self.log.handlers):
            sh = logging.StreamHandler()
            sh.setFormatter(logging.Formatter("[agent] %(message)s"))
            self.log.addHandler(sh)

    def _log_decision(self, event: str, payload: dict, trial_id: str | None = None) -> None:
        msg = f"{event} {json.dumps(payload, default=str)}"
        self.log.info(msg)
        self.state.log_reasoning(event, payload, trial_id)

    def step(self) -> dict:
        """One observe→diagnose→decide→act cycle. Returns a summary dict."""
        # 1. OBSERVE
        trials = self.orch.list_trials()
        observation = {
            "n_trials": len(trials),
            "running": sum(1 for t in trials if t.get("status") == "running"),
            "completed": sum(1 for t in trials if t.get("status") == "completed"),
            "failed": sum(1 for t in trials if t.get("status") == "failed"),
        }
        self._log_decision("observe", observation)

        decisions: list[dict] = []
        for t in trials:
            tid = t["trial_id"]
            metrics_rows = self.orch.get_metrics(tid)
            state_for_rules = build_state_for_rules(t, metrics_rows)

            # 2. DIAGNOSE
            failure_label = classify_failure(state_for_rules)
            self._log_decision(
                "diagnose",
                {"trial_id": tid, "label": failure_label, "state": state_for_rules},
                tid,
            )

            # 3. DECIDE
            current_count = self.intervention_counts.get(tid, 0)
            do_act, reason = should_intervene(
                state_for_rules, self.max_interventions_per_trial, current_count
            )
            decisions.append({"trial_id": tid, "act": do_act, "reason": reason, "label": failure_label})
            if not do_act:
                self._log_decision(
                    "skip", {"trial_id": tid, "reason": reason, "label": failure_label}, tid
                )
                continue

            rule = select_rule(state_for_rules)
            if rule is None:
                self._log_decision(
                    "no_rule", {"trial_id": tid, "label": failure_label, "reason": reason}, tid
                )
                continue

            # 4. ACT
            old_config = copy.deepcopy(t["config"])
            new_config, applied = apply_rule(rule, old_config)
            reasoning_text = reasoning_for(rule, state_for_rules, applied)
            self._log_decision(
                "intervene",
                {
                    "trial_id": tid,
                    "rule": rule.name,
                    "applied": applied,
                    "reasoning": reasoning_text,
                    "old_config": old_config,
                    "new_config": new_config,
                },
                tid,
            )

            try:
                self.orch.patch_and_restart(tid, new_config, reasoning=reasoning_text)
                success = True
            except Exception as e:
                success = False
                self._log_decision(
                    "intervene_failed",
                    {"trial_id": tid, "rule": rule.name, "error": str(e)},
                    tid,
                )

            self.state.log_intervention(
                tid,
                rule.name,
                applied,
                old_config,
                new_config,
                success=success,
                reasoning=reasoning_text,
            )
            if success:
                self.intervention_counts[tid] = current_count + 1

        return {"observation": observation, "decisions": decisions}

    def run(self, total_seconds: float = 60.0, stop_when_idle: bool = True) -> dict:
        """Run intervention loop until trials are settled or hard-timeout.

        `total_seconds` is a soft deadline — once the soft deadline passes
        the loop keeps polling (without further intervention) for a short
        grace window so post-process metrics.json writes can be picked up,
        then exits. This avoids the case where slow subprocess imports push
        actual training past the soft deadline and the loop ends without
        ever observing a failure.
        """
        soft_end = time.time() + total_seconds
        hard_end = soft_end + max(60.0, 2 * self.poll_interval)
        last = None
        while time.time() < hard_end:
            last = self.step()
            done = self.orch.all_done()
            if done:
                # Subprocess exited; metrics.json should be flushed. Give a
                # tiny grace period and step once more to intervene on any
                # failure that just appeared, then break.
                time.sleep(1.0)
                last = self.step()
                if not any(d["act"] for d in last["decisions"]):
                    break
            elif time.time() >= soft_end:
                # Past the soft deadline: keep polling but no extra delay.
                pass
            time.sleep(self.poll_interval)
        return last or {}


# ---------- Report generator ----------

def generate_report(state: StateStore, orch: Orchestrator, out_path: Path | None = None) -> Path:
    out_path = out_path or REPORTS_DIR / "final_report.md"
    trials = state.list_trials()
    interventions = state.get_interventions()
    best = state.get_best_trial()
    reasoning = state.get_reasoning(limit=400)

    def fmt_loss(v):
        return f"{v:.4f}" if isinstance(v, (int, float)) and not math.isnan(v) else "—"

    def fmt_size(v):
        return f"{v:.2f} MB" if isinstance(v, (int, float)) else "—"

    def constraint_check(t):
        size = t.get("model_size_mb")
        max_mb = t["config"].get("max_model_size_mb", 10)
        if size is None:
            return "?"
        return "[ok]" if size <= max_mb else "[fail]"

    sorted_trials = sorted(
        trials,
        key=lambda t: (t.get("best_loss") if t.get("best_loss") is not None else float("inf")),
    )

    lines: list[str] = []
    lines.append("# Agentic ML Swarm — Final Report")
    lines.append("")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Leaderboard")
    lines.append("")
    lines.append("| Trial | LR | Dropout | Hidden | Best Val Loss | Model Size | Constraint | Status | Interventions |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for t in sorted_trials:
        cfg = t.get("config", {})
        lines.append(
            f"| {t['trial_id']} | {cfg.get('learning_rate')} | {cfg.get('dropout')} | "
            f"{cfg.get('hidden_dim')} | {fmt_loss(t.get('best_loss'))} | "
            f"{fmt_size(t.get('model_size_mb'))} | {constraint_check(t)} | "
            f"{t.get('status')} | {t.get('intervention_count', 0)} |"
        )

    lines.append("")
    lines.append("## Best Configuration")
    if best:
        cfg = best.get("config", {})
        lines.append(f"- **Trial:** {best['trial_id']}")
        lines.append(f"- **Learning Rate:** {cfg.get('learning_rate')}")
        lines.append(f"- **Dropout:** {cfg.get('dropout')}")
        lines.append(f"- **Batch Size:** {cfg.get('batch_size')}")
        lines.append(f"- **Hidden Dim:** {cfg.get('hidden_dim')}")
        lines.append(f"- **Num Layers:** {cfg.get('num_layers')}")
        lines.append(f"- **Model Size:** {fmt_size(best.get('model_size_mb'))}")
        lines.append(f"- **Best Val Loss:** {fmt_loss(best.get('best_loss'))}")
        lines.append(f"- **Constraints met:** {constraint_check(best)}")
    else:
        lines.append("- No constraint-satisfying trial completed.")

    lines.append("")
    lines.append("## Interventions Applied")
    if interventions:
        for iv in interventions:
            applied_str = "; ".join(
                f"{a['param']} {a['op']} {a['value']} ({a.get('old')}→{a.get('new')})"
                for a in iv["actions"]
            )
            ok = "[ok]" if iv["success"] else "[fail]"
            lines.append(f"- **{iv['trial_id']}** — `{iv['rule_name']}` {ok}: {applied_str}")
            if iv.get("reasoning"):
                lines.append(f"    - reasoning: {iv['reasoning']}")
    else:
        lines.append("- No interventions were needed.")

    lines.append("")
    lines.append("## Failures Detected")
    failed = [t for t in trials if t.get("failure")]
    if failed:
        for t in failed:
            lines.append(f"- **{t['trial_id']}**: failure=`{t['failure']}`, final status=`{t['status']}`")
    else:
        lines.append("- No failures recorded.")

    lines.append("")
    lines.append("## Agent Reasoning Log (recent)")
    lines.append("")
    lines.append("```")
    for r in reasoning[-40:]:
        lines.append(f"{time.strftime('%H:%M:%S', time.localtime(r['timestamp']))} {r['event']} {r.get('trial_id') or '-'}")
    lines.append("```")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    return out_path


# ---------- CLI ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=120.0, help="Max seconds to run the agent loop")
    parser.add_argument("--interval", type=float, default=3.0, help="Seconds between agent steps")
    parser.add_argument(
        "--max-interventions",
        type=int,
        default=3,
        help="Max interventions per trial before the agent gives up",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="If set, the agent also launches the default 3-trial batch (otherwise it expects orchestrator.py to have already started trials in the same process)",
    )
    parser.add_argument(
        "--reset", action="store_true", help="Wipe SQLite state before running"
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level))

    state = StateStore()
    if args.reset:
        state.reset()

    orch = Orchestrator(state=state)
    if args.launch:
        configs = default_trial_configs()
        orch.start_batch(configs)
        orch.start_monitor_thread(interval=1.0)

    agent = Agent(
        orch,
        state,
        poll_interval=args.interval,
        max_interventions_per_trial=args.max_interventions,
    )
    try:
        last = agent.run(total_seconds=args.duration)
        # Final wait so the last patch-restart can finish.
        orch.wait_until_done(timeout=60)
    finally:
        report_path = generate_report(state, orch)
        print(f"Final report: {report_path}")
        orch.shutdown()


if __name__ == "__main__":
    main()
