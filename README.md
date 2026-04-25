# Agentic ML Swarm

A self-healing ML experimentation system that runs locally on PyTorch +
Ray + MLflow. An agent monitors parallel trials, diagnoses failures
(NaN loss, overfitting, plateau, OOM, oversized model, exploding loss),
and applies deterministic fixes by patching configs and restarting
trials — without touching code or killing processes directly.

**Goal:** minimize validation loss while keeping model size <= 10 MB.

## Architecture

```
+-----------+    spawns / restarts    +-----------------+
|   Agent   | ----------------------> |  Orchestrator   |
| (agent.py)|                         | (orchestrator.py)|
+-----------+                         +-----------------+
      |                                       |
      | reads / writes                        | spawns
      v                                       v
+-----------+                         +-----------------+
|state_store|<-- metrics / status --- |    trainer.py    |
|  SQLite   |                         |  (PyTorch + MLflow)
+-----------+                         +-----------------+
                                              |
                                              v
                                        mlruns/ (MLflow)
                                        experiments/<trial>/
```

* `trainer.py` — PyTorch trainer (synthetic MNIST). Reads a config JSON,
  trains a small MLP, logs every epoch to MLflow, supports failure
  injection (`fail_mode = nan | explode | oom | plateau`).
* `orchestrator.py` — Spawns trials as subprocesses, polls their
  metrics.json, persists everything to SQLite, exposes the API the
  agent uses (`list_trials`, `get_metrics`, `patch_and_restart`, etc.).
* `agent_rules.py` — Deterministic rules: NAN_LOSS, OVERFITTING,
  NO_LEARNING, PLATEAU, OOM, MODEL_TOO_LARGE, EXPLODING_LOSS.
* `state_store.py` — SQLite tables: `trials`, `metrics`,
  `interventions`, `reasoning`.
* `agent.py` — OBSERVE -> DIAGNOSE -> DECIDE -> ACT -> LOG loop.
  Generates `reports/final_report.md`.
* `mcp_server.py` — Flask HTTP server exposing the orchestrator over
  REST: `/trials`, `/trial/<id>`, `/metrics/<id>`, `/logs/<id>`,
  `/patch`, `/terminate/<id>`, `/best`, `/state`, `/start`, `/healthz`.

## Quick start

```bash
./setup.sh               # installs deps, launches MLflow UI + MCP server + agent
```

Or run things piecewise:

```bash
# 1. one trial
python trainer.py --config configs/base_config.json --run_id smoke

# 2. unit tests
python -m pytest tests/ -v

# 3. end-to-end agent loop (launches 3 trials, heals them, writes report)
python agent.py --launch --reset --duration 120 --interval 4

# 4. HTTP MCP server
python mcp_server.py --port 5050
curl http://127.0.0.1:5050/trials
```

## Default 3-trial swarm

`orchestrator.default_trial_configs()` produces three trials engineered
to exercise the agent:

| Trial | Setup | Expected event |
|---|---|---|
| trial_a | lr=0.005, dropout=0.2 | clean baseline |
| trial_b | lr=0.01, dropout=0, hidden=256 | overfitting |
| trial_c | lr=1.5, fail_mode=nan@2 | NaN loss → agent halves LR + adds clip |

After ~60s the agent emits `reports/final_report.md` with a leaderboard,
intervention log, and reasoning trail.

## Safety guardrails

The agent **only** calls these orchestrator methods. It cannot touch
code, the filesystem outside `configs/patches/`, or run shell commands.

| Allowed | Forbidden |
|---|---|
| Read configs / metrics / logs | Edit `.py` files |
| Call `orchestrator.patch_and_restart` | `os.system` / shell |
| Call `orchestrator.terminate` | Write outside the project |
| Log to `logs/agent_reasoning.log` | Network calls |

Every decision is persisted in SQLite (`reasoning` and `interventions`
tables) and appended to `logs/agent_reasoning.log`.

## Layout

```
agentic-ml-swarm/
├── trainer.py                  Phase 1
├── orchestrator.py             Phase 2
├── agent_rules.py              Phase 3
├── state_store.py              Phase 4
├── agent.py                    Phase 5 (loop + report generator)
├── mcp_server.py               Phase 6
├── configs/
│   ├── base_config.json
│   └── patches/                auto-generated per trial+version
├── experiments/<trial>/        metrics.json, model.pt, logs.txt
├── mlruns/                     MLflow tracking store
├── logs/agent_reasoning.log    every decision the agent made
├── reports/final_report.md     leaderboard + interventions
├── tests/                      pytest unit tests
├── requirements.txt
└── setup.sh
```

## Reproducibility

All randomness is seeded from `config["seed"]` (default 42). The
synthetic MNIST is generated deterministically from the seed so no
network access is required.
