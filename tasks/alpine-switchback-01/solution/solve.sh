#!/usr/bin/env bash
set -euo pipefail
mkdir -p /workspace/output
cp "$(dirname "$0")/oracle_solver.py" /workspace/output/solve_and_render.py
chmod +x /workspace/output/solve_and_render.py
python3 /workspace/output/solve_and_render.py --input-dir /workspace/inputs --output-dir /workspace/output --render
