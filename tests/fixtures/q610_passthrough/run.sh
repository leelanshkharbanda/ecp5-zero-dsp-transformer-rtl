#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

RUN_STARTED_NS="$(python -c 'import time; print(time.time_ns())')"
export RUN_STARTED_NS

python "$RESEARCH_ROOT/tools/profiles/q610_single.py" "$EXPERIMENT_DIR" \
    --top q610_passthrough \
    --package CABGA381 \
    --freq 100.0 \
    --seed 1 \
    --max-active-mse 0 \
    --max-full-mse 0 \
    --max-active-max-abs-error 0

python - "$EXPERIMENT_DIR" "$RESEARCH_ROOT/tools/profiles/q610_single.py" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

experiment = Path(sys.argv[1])
profile = Path(sys.argv[2])
metrics_path = experiment / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
assert metrics_path.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"])
assert metrics["status"] == "pass"
assert metrics["profile_name"] == "q610_single"
assert metrics["oracle_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest()
assert metrics["input"] == {
    "encoding": "signed Q6.10",
    "width": 16,
    "scale": 1024.0,
    "vectors": 65536,
    "exhaustive": True,
    "active_range": [-8.0, 8.0],
    "active_vectors": 16385,
}
assert metrics["verification"]["accuracy_records"] == 65536
assert metrics["verification"]["unique_inputs"] == 65536
assert metrics["verification"]["stream_vectors"] == 65536
assert metrics["verification"]["ii"] == 1
assert metrics["verification"]["back_to_back"] is True
assert metrics["verification"]["valid_gaps"] == 0
assert metrics["verification"]["reset_clears_valid_out"] is True
assert metrics["eda_timeout_seconds"] == 60
assert metrics["target"]["frequency_mhz"] == 100.0
assert metrics["target"]["min_fmax_mhz"] is None
assert metrics["active_MSE"] == metrics["full_MSE"] == metrics["active_DWMSE"] == 0
assert metrics["active_max_abs_error"] == 0
assert metrics["latency"] == 1
for relative_path, expected_hash in metrics["source_sha256"].items():
    actual_hash = hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest()
    assert actual_hash == expected_hash, relative_path
assert not (experiment / "obj_dir").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
PY
