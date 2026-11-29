#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"
export PYTHONDONTWRITEBYTECODE=1

PROFILE="$RESEARCH_ROOT/tools/profiles/multi_mode_q610_stream.py"
PROFILE_SHA256="3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49"
BASELINE_RTL_SHA256="6aa02430131a08b120c6c4daf8dc08a7737509ff0b4bd3a0fa46baa97cb99116"
BASELINE_TB_SHA256="abad78c9408678bc267f0c14cb969c731fcd061eefbf35cce1e7712c526a2567"

cleanup_on_success() {
    local status=$?
    if [[ $status -eq 0 ]]; then
        find "$EXPERIMENT_DIR" -type d -name 'obj_dir*' -prune -exec rm -rf -- {} +
        find "$EXPERIMENT_DIR" -type f -name '*.vcd' -delete
        find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +
        rm -f -- "$EXPERIMENT_DIR/research.log"
    fi
}
trap cleanup_on_success EXIT

python3 - "$PROFILE" "$PROFILE_SHA256" \
    "$RESEARCH_ROOT/experiments/exp_023_unified_gelu_silu_q610/rtl/unified_gelu_silu_q610.sv" "$BASELINE_RTL_SHA256" \
    "$RESEARCH_ROOT/experiments/exp_023_unified_gelu_silu_q610/tb/tb_unified_gelu_silu_q610.cpp" "$BASELINE_TB_SHA256" <<'PY'
import hashlib
from pathlib import Path
import sys

for index in range(1, len(sys.argv), 2):
    path = Path(sys.argv[index])
    expected = sys.argv[index + 1]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, (path, actual, expected)
PY

rm -f -- "$EXPERIMENT_DIR/metrics.json" "$EXPERIMENT_DIR/metrics.json.tmp" \
    "$EXPERIMENT_DIR/audit.json" "$EXPERIMENT_DIR/bit_exact.json" \
    "$EXPERIMENT_DIR/controls/accuracy_records.i16" "$EXPERIMENT_DIR/controls/negative_controls.json" \
    "$EXPERIMENT_DIR/research.log"
find "$EXPERIMENT_DIR" -type d -name 'obj_dir*' -prune -exec rm -rf -- {} +
find "$EXPERIMENT_DIR" -type f -name '*.vcd' -delete
find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"
python3 "$EXPERIMENT_DIR/floor_control.py" --check
python3 "$EXPERIMENT_DIR/controls/verify_negative.py"

cd "$RESEARCH_ROOT"
PYTHONDONTWRITEBYTECODE=1 python3 tools/profiles/multi_mode_q610_stream.py \
    experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue \
    --top unified_gelu_silu_q610 \
    --package CABGA381 \
    --freq 100.0 \
    --seeds 1,2,3 \
    --max-active-mse 1.173643018944515e-06 \
    --max-full-mse 4.207454387702731e-07 \
    --max-active-max-abs-error 0.0044251087806624345 > "$EXPERIMENT_DIR/research.log" 2>&1

python3 "$EXPERIMENT_DIR/audit.py"
