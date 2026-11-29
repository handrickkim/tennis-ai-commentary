#!/usr/bin/env bash
# CPU-only checks used to verify this public release (no GPU, no model download, no data needed).
# Run from the repository root:  bash tests/run_cpu_checks.sh
# Note: test_bridge_v2.py / test_bridge_v3.py write their summary JSON into a results/ folder
# next to the test (ignored by Git if you add it, or delete it afterwards).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
PY="${PYTHON:-python}"
echo "[1/5] Python syntax of all files"
"$PY" - <<'PY'
import ast, pathlib, sys
bad = []
for p in pathlib.Path('.').rglob('*.py'):
    try: ast.parse(p.read_text(encoding='utf-8'))
    except SyntaxError as e: bad.append((str(p), e))
print(len(bad), 'syntax errors'); sys.exit(1 if bad else 0)
PY
echo "[2/5] generator v1 unit tests"
"$PY" -B project/experiments/commentary-bridge-tvl-20261128/test_bridge.py
echo "[3/5] generator v2 exhaustive test (9,216 inputs)"
"$PY" -B project/experiments/tennisvl-commentary-bridge-v2-20261128/test_bridge_v2.py | tail -3
echo "[4/5] generator v3 exhaustive test"
"$PY" -B project/experiments/tennisvl-commentary-bridge-v3-20261128/test_bridge_v3.py | tail -1
echo "[5/5] README figures from results/metrics"
"$PY" results/make_figures.py
