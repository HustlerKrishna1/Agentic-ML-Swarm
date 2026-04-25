"""Phase 6: HTTP "MCP" server — exposes the orchestrator API as REST endpoints.

  GET  /trials                → list all trials
  GET  /trial/<id>            → status + latest metrics
  GET  /metrics/<id>          → full per-epoch metric history
  GET  /logs/<id>?tail=200    → tail of training logs
  POST /patch                 → body: {trial_id, new_config, reasoning} → restarts trial
  POST /terminate/<id>        → stop a trial
  GET  /best                  → best constraint-satisfying trial
  GET  /failures              → failed trials
  GET  /state                 → full system state (trials + interventions + reasoning)
  POST /start                 → body: {configs:{trial_id:cfg}} → spawn trials
  GET  /healthz               → liveness

The server holds a singleton Orchestrator + StateStore so the agent (or
a curl user) can drive trials end-to-end via HTTP.
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from flask import Flask, jsonify, request

from orchestrator import Orchestrator, default_trial_configs
from state_store import StateStore

REPO_ROOT = Path(__file__).resolve().parent

app = Flask(__name__)

_lock = threading.Lock()
_state = StateStore()
_orch = Orchestrator(state=_state)
_orch.start_monitor_thread(interval=1.0)


@app.get("/healthz")
def healthz():
    return jsonify(ok=True)


@app.get("/trials")
def list_trials():
    return jsonify(_orch.list_trials())


@app.get("/trial/<trial_id>")
def get_trial(trial_id):
    status = _orch.get_trial_status(trial_id)
    if status is None:
        return jsonify(error="not_found"), 404
    status["latest_metrics"] = _state.latest_metrics(trial_id)
    return jsonify(status)


@app.get("/metrics/<trial_id>")
def get_metrics(trial_id):
    return jsonify(_orch.get_metrics(trial_id))


@app.get("/logs/<trial_id>")
def get_logs(trial_id):
    tail = int(request.args.get("tail", 200))
    return jsonify(logs=_orch.read_logs(trial_id, tail=tail))


@app.post("/patch")
def patch_trial():
    payload = request.get_json(force=True) or {}
    trial_id = payload.get("trial_id")
    new_config = payload.get("new_config")
    reasoning = payload.get("reasoning", "")
    if not trial_id or not new_config:
        return jsonify(error="trial_id and new_config required"), 400
    with _lock:
        try:
            h = _orch.patch_and_restart(trial_id, new_config, reasoning=reasoning)
            return jsonify(ok=True, trial_id=trial_id, version=h.version)
        except Exception as e:
            return jsonify(ok=False, error=str(e)), 500


@app.post("/terminate/<trial_id>")
def terminate(trial_id):
    ok = _orch.terminate(trial_id)
    return jsonify(ok=ok)


@app.get("/best")
def best():
    b = _orch.get_best_trial()
    if b is None:
        return jsonify(error="no_constraint_satisfying_trial"), 404
    return jsonify(b)


@app.get("/failures")
def failures():
    return jsonify(_orch.get_failures())


@app.get("/state")
def system_state():
    return jsonify(
        trials=_state.list_trials(),
        interventions=_state.get_interventions(),
        reasoning=_state.get_reasoning(limit=200),
    )


@app.post("/start")
def start():
    payload = request.get_json(force=True) or {}
    configs = payload.get("configs") or default_trial_configs()
    handles = _orch.start_batch(configs)
    return jsonify(ok=True, started=[h.trial_id for h in handles])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    print(f"MCP server listening on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
