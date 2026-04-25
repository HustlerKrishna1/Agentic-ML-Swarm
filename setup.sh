#!/usr/bin/env bash
# Quick-start script: install deps, prepare dirs, launch the swarm.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "[setup] installing requirements..."
pip install -q -r requirements.txt

echo "[setup] preparing directories..."
mkdir -p configs/patches experiments mlruns logs reports

echo "[setup] launching MLflow UI on :5000 (background)..."
mlflow ui --backend-store-uri "file://$ROOT/mlruns" --host 127.0.0.1 --port 5000 \
  > logs/mlflow.log 2>&1 &
MLFLOW_PID=$!

echo "[setup] launching MCP server on :5050 (background)..."
python mcp_server.py --host 127.0.0.1 --port 5050 \
  > logs/mcp.log 2>&1 &
MCP_PID=$!

cleanup() {
  echo
  echo "[setup] shutting down..."
  kill "$MLFLOW_PID" "$MCP_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "[setup] running self-healing agent (launch + heal + report)..."
python agent.py --launch --duration 120 --interval 4 --reset

echo "[setup] done. See reports/final_report.md and logs/agent_reasoning.log"
