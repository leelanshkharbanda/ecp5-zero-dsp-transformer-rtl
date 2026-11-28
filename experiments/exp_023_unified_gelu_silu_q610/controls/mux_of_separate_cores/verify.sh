#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../../../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

PROFILE="$RESEARCH_ROOT/tools/profiles/multi_mode_q610.py"
PROFILE_SHA256="b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef"
export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"

python3 - "$PROFILE" "$PROFILE_SHA256" <<'PY'
import hashlib
from pathlib import Path
import sys

assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() == sys.argv[2]
PY

python3 "$PROFILE" "$EXPERIMENT_DIR" \
    --top mux_of_separate_cores \
    --package CABGA381 \
    --freq 100.0 \
    --seed 1 \
    --max-active-mse 1.173643018944515e-06 \
    --max-full-mse 4.207454387702731e-07 \
    --max-active-max-abs-error 0.0044251087806624345

python3 - "$EXPERIMENT_DIR" "$PROFILE" <<'PY'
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
assert metrics["top"] == "mux_of_separate_cores"
assert metrics["profile_name"] == "multi_mode_q610"
assert metrics["oracle_sha256"] == hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
assert metrics["LUT"] >= 240, metrics
assert metrics["DSP"] == 0
assert metrics["latency"] == 1
assert metrics["verification"]["accuracy_records"] == 131072
assert metrics["verification"]["stream_vectors"] == 131072
assert metrics["verification"]["ii"] == 1
assert metrics["verification"]["valid_gaps"] == 0
assert metrics["verification"]["reset_clears_valid_out"] is True
for relative_path, expected_hash in metrics["source_sha256"].items():
    assert hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest() == expected_hash
assert not (experiment / "obj_dir").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
print(f"expected resource rejection: LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']}")
PY
