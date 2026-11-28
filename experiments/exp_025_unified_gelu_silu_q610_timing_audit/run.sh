#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../.." && pwd)"
cd -- "$RESEARCH_ROOT"
source tools/env.sh
export PYTHONDONTWRITEBYTECODE=1

PROFILE="tools/profiles/multi_mode_q610_stream.py"
PROFILE_SHA256="3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49"
RTL_SHA256="6aa02430131a08b120c6c4daf8dc08a7737509ff0b4bd3a0fa46baa97cb99116"
TB_SHA256="abad78c9408678bc267f0c14cb969c731fcd061eefbf35cce1e7712c526a2567"

cleanup_on_success() {
    local status=$?
    if [[ $status -eq 0 ]]; then
        rm -rf -- "$EXPERIMENT_DIR/obj_dir"
        find "$EXPERIMENT_DIR" -type f -name '*.vcd' -delete
        find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +
        find "$EXPERIMENT_DIR" -type f -name '*.pyc' -delete
    fi
}
trap cleanup_on_success EXIT

python3 - "$RESEARCH_ROOT" "$EXPERIMENT_DIR" "$PROFILE_SHA256" "$RTL_SHA256" "$TB_SHA256" "$EXPERIMENT_DIR/audit.py" <<'PY'
import hashlib
import importlib.util
from pathlib import Path
import sys

root = Path(sys.argv[1])
experiment = Path(sys.argv[2])
expected = {
    root / "tools/profiles/multi_mode_q610_stream.py": sys.argv[3],
    experiment / "rtl/unified_gelu_silu_q610.sv": sys.argv[4],
    experiment / "tb/tb_unified_gelu_silu_q610.cpp": sys.argv[5],
}
for path, digest in expected.items():
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == digest, (path, actual, digest)
for relative in ("rtl/unified_gelu_silu_q610.sv", "tb/tb_unified_gelu_silu_q610.cpp"):
    copied = experiment / relative
    baseline = root / "experiments/exp_023_unified_gelu_silu_q610" / relative
    assert copied.read_bytes() == baseline.read_bytes(), relative

spec = importlib.util.spec_from_file_location("exp025_audit", sys.argv[6])
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
assert audit.HASHES == {
    "profile": "3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49",
    "behavioral_profile": "b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef",
    "rtl": "6aa02430131a08b120c6c4daf8dc08a7737509ff0b4bd3a0fa46baa97cb99116",
    "testbench": "abad78c9408678bc267f0c14cb969c731fcd061eefbf35cce1e7712c526a2567",
}
assert audit.CONTRACT == {
    "experiment": "exp_025_unified_gelu_silu_q610_timing_audit",
    "top": "unified_gelu_silu_q610",
    "encoding": "signed Q6.10",
    "scale": 1024.0,
    "accuracy_per_mode": 65536,
    "stream_records": 131072,
    "mode_0": "gelu",
    "mode_1": "silu",
    "ii": 1,
    "target": {
        "device": "ECP5-25K",
        "package": "CABGA381",
        "frequency_mhz": 100.0,
        "seeds": [1, 2, 3],
        "min_fmax_mhz": None,
    },
}
assert audit.GATES == {
    "aggregate": {
        "active_MSE": 1.173643018944515e-06,
        "full_MSE": 4.207454387702731e-07,
        "active_max_abs_error": 0.0044251087806624345,
        "full_max_abs_error": 0.0044251087806624345,
        "active_DWMSE": 2.031681253174662e-06,
    },
    "per_mode": {
        "gelu": {
            "active_MSE": 5.643250445141283e-07,
            "full_MSE": 1.41089872045349e-07,
            "active_max_abs_error": 0.004028964062792,
            "full_max_abs_error": 0.004028964062792,
            "active_DWMSE": 1.4614000705802626e-06,
        },
        "silu": {
            "active_MSE": 1.173643018944515e-06,
            "full_MSE": 4.207454387702731e-07,
            "active_max_abs_error": 0.0044251087806624345,
            "full_max_abs_error": 0.0044251087806624345,
            "active_DWMSE": 2.031681253174662e-06,
        },
    },
    "resources": {
        "LUT_exclusive_max": 240,
        "FF_max": 68,
        "DSP": 0,
        "latency": 1,
    },
}
PY

rm -f -- "$EXPERIMENT_DIR/metrics.json" "$EXPERIMENT_DIR/metrics.json.tmp"
export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"

python tools/profiles/multi_mode_q610_stream.py experiments/exp_025_unified_gelu_silu_q610_timing_audit \
    --top unified_gelu_silu_q610 \
    --package CABGA381 \
    --freq 100.0 \
    --seeds 1,2,3 \
    --max-active-mse 1.173643018944515e-06 \
    --max-full-mse 4.207454387702731e-07 \
    --max-active-max-abs-error 0.0044251087806624345

python3 "$EXPERIMENT_DIR/audit.py"
