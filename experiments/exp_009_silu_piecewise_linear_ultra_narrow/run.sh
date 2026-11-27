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
        find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +
    fi
}
trap cleanup_on_success EXIT

python3 - "$RESEARCH_ROOT/tools/measure_hw.py" <<'PY'
import hashlib
from pathlib import Path
import sys

oracle = Path(sys.argv[1])
digest = hashlib.sha256(oracle.read_bytes()).hexdigest()
assert digest == "28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812"
PY

RUN_STARTED_NS="$(date +%s%N)"
export RUN_STARTED_NS

python3 "$RESEARCH_ROOT/tools/measure_hw.py" "$EXPERIMENT_DIR" \
    --top silu_piecewise_linear_ultra_narrow \
    --package CABGA381 \
    --freq 25.0 \
    --seed 1 \
    --max-active-mse 0.0001 \
    --max-full-mse 0.00001

find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +

python3 - "$EXPERIMENT_DIR" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

experiment = Path(sys.argv[1])
metrics_path = experiment / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
assert metrics_path.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"])
assert metrics["status"] == "pass"
assert metrics["experiment"] == "exp_009_silu_piecewise_linear_ultra_narrow"
assert metrics["top"] == "silu_piecewise_linear_ultra_narrow"
assert metrics["input"] == {
    "encoding": "signed Q8.8",
    "width": 16,
    "scale": 256.0,
    "vectors": 65536,
    "exhaustive": True,
    "active_range": [-8.0, 8.0],
    "active_vectors": 4097,
}
assert metrics["verification"]["unique_inputs"] == 65536
assert metrics["verification"]["unique_outputs"] > 1
assert metrics["eda_timeout_seconds"] == 60
assert metrics["target"] == {
    "device": "ECP5-25K",
    "package": "CABGA381",
    "frequency_mhz": 25.0,
    "seed": 1,
}
assert metrics["DSP"] == 0
assert metrics["Fmax"] >= 25.0
assert metrics["latency"] <= 2
assert metrics["latency_cycles_min"] == metrics["latency_cycles_max"]
assert metrics["active_MSE"] <= 0.0001
assert metrics["full_MSE"] <= 0.00001
assert metrics["active_max_abs_error"] <= 8.0 / 256.0
assert metrics["full_max_abs_error"] <= 8.0 / 256.0
assert all(metrics["tool_versions"].values())
for relative_path, expected_hash in metrics["source_sha256"].items():
    actual_hash = hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest()
    assert actual_hash == expected_hash, relative_path
assert not (experiment / "obj_dir").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
print(f"LUT hypothesis (<151): {'pass' if metrics['LUT'] < 151 else 'fail'}")
print(f"FF hypothesis (<51): {'pass' if metrics['FF'] < 51 else 'fail'}")
print(f"Latency hypothesis (<=2): {'pass' if metrics['latency'] <= 2 else 'fail'}")
PY
