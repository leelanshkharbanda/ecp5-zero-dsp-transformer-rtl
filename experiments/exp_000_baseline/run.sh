#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

cleanup_on_success() {
    local status=$?
    if [[ $status -eq 0 ]]; then
        rm -rf -- "$EXPERIMENT_DIR/obj_dir"
        find "$EXPERIMENT_DIR" -type f -name '*.vcd' -delete
    fi
}
trap cleanup_on_success EXIT

python3 "$RESEARCH_ROOT/tools/measure_hw.py" "$EXPERIMENT_DIR" \
    --top baseline_relu \
    --max-active-mse 0 \
    --max-full-mse 0

python3 - "$EXPERIMENT_DIR/metrics.json" <<'PY'
import json
from pathlib import Path
import sys

metrics = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert metrics["status"] == "pass"
assert metrics["input"]["exhaustive"] is True
assert metrics["verification"]["unique_inputs"] == metrics["input"]["vectors"]
assert metrics["verification"]["unique_outputs"] > 1
assert metrics["active_MSE"] == 0.0
assert metrics["full_MSE"] == 0.0
assert metrics["eda_timeout_seconds"] == 60
PY
