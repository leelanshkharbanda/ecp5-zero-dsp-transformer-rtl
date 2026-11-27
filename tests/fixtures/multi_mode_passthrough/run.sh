#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

RUN_STARTED_NS="$(python -c 'import time; print(time.time_ns())')"
export RUN_STARTED_NS

python "$RESEARCH_ROOT/tools/profiles/multi_mode_16b.py" "$EXPERIMENT_DIR" \
    --top multi_mode_passthrough \
    --reference "$EXPERIMENT_DIR/reference.py" \
    --package CABGA381 \
    --freq 100.0 \
    --seed 1 \
    --max-active-mse 0 \
    --max-full-mse 0 \
    --max-active-max-abs-error 0

python - "$EXPERIMENT_DIR" "$RESEARCH_ROOT/tools/profiles/multi_mode_16b.py" <<'PY'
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
assert metrics["profile_name"] == "multi_mode_16b"
assert metrics["oracle_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest()
assert metrics["reference"]["kind"] == "explicit_fixture_override"
assert metrics["reference"]["research_use"] is False
assert metrics["input"]["encoding"] == "signed Q8.8"
assert metrics["input"]["scale"] == 256.0
assert metrics["input"]["vectors"] == 65536
assert metrics["input"]["total_vectors"] == 131072
assert metrics["input"]["exhaustive_per_mode"] is True
assert metrics["verification"]["accuracy_records"] == 131072
assert metrics["verification"]["accuracy_records_per_mode"] == {
    "gelu": 65536,
    "silu": 65536,
}
assert metrics["verification"]["stream_vectors"] == 131072
assert metrics["verification"]["stream_records_per_mode"] == {
    "gelu": 65536,
    "silu": 65536,
}
assert metrics["verification"]["mixed_mode"] is True
assert metrics["verification"]["interleaved"] is True
assert metrics["verification"]["ii"] == 1
assert metrics["verification"]["back_to_back"] is True
assert metrics["verification"]["input_interval_cycles"] == 1
assert metrics["verification"]["idle_input_cycles"] == 0
assert metrics["verification"]["valid_gaps"] == 0
assert metrics["verification"]["reset_clears_valid_out"] is True
assert metrics["eda_timeout_seconds"] == 60
assert metrics["target"]["frequency_mhz"] == 100.0
assert metrics["target"]["min_fmax_mhz"] is None
assert metrics["accuracy"]["aggregate"]["active_MSE"] == 0
assert metrics["accuracy"]["aggregate"]["full_MSE"] == 0
assert metrics["accuracy"]["aggregate"]["active_DWMSE"] == 0
assert metrics["accuracy"]["aggregate"]["active_max_abs_error"] == 0
for mode_name in ("gelu", "silu"):
    accuracy = metrics["accuracy"]["per_mode"][mode_name]
    assert accuracy["active_MSE"] == 0
    assert accuracy["full_MSE"] == 0
    assert accuracy["active_DWMSE"] == 0
    assert accuracy["active_max_abs_error"] == 0
assert metrics["latency"] == 0
assert metrics["DSP"] == 0
for relative_path, expected_hash in metrics["source_sha256"].items():
    actual_hash = hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest()
    assert actual_hash == expected_hash, relative_path
assert not (experiment / "obj_dir").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
PY
