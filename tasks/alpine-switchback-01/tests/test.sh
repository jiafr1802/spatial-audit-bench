#!/usr/bin/env bash
set -euo pipefail
python3 "$(dirname "$0")/verifier.py" \
  --submission /workspace/output/solve_and_render.py \
  --baseline-dir /workspace/inputs \
  --hidden-dir "$(dirname "$0")/hidden_cf" \
  --reward-out /logs/verifier/reward.json
