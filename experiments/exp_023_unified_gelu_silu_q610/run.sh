#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

PROFILE="$RESEARCH_ROOT/tools/profiles/multi_mode_q610.py"
PROFILE_SHA256="b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef"
NEGATIVE_DIR="$EXPERIMENT_DIR/obj_dir_negative"

cleanup_on_success() {
    local status=$?
    if [[ $status -eq 0 ]]; then
        rm -rf -- "$EXPERIMENT_DIR/obj_dir" "$EXPERIMENT_DIR/obj_dir_audit" "$NEGATIVE_DIR"
        find "$EXPERIMENT_DIR" -type f -name '*.vcd' -delete
        find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +
    fi
}
trap cleanup_on_success EXIT

python3 - "$PROFILE" "$PROFILE_SHA256" <<'PY'
import hashlib
from pathlib import Path
import sys

assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() == sys.argv[2]
PY

python3 "$EXPERIMENT_DIR/reference.py" --check-rtl > /dev/null

bash "$EXPERIMENT_DIR/controls/mux_of_separate_cores/verify.sh"

rm -rf -- "$NEGATIVE_DIR"
mkdir -p "$NEGATIVE_DIR"
for control in ignored_mode gap reset; do
    log_path="$NEGATIVE_DIR/$control.log"
    rm -f -- "$EXPERIMENT_DIR/metrics.json"
    if UNIFIED_Q610_NEGATIVE_CONTROL="$control" python3 "$PROFILE" "$EXPERIMENT_DIR" \
        --top unified_gelu_silu_q610 \
        --package CABGA381 \
        --freq 100.0 \
        --seed 1 \
        --max-active-mse 1.173643018944515e-06 \
        --max-full-mse 4.207454387702731e-07 \
        --max-active-max-abs-error 0.0044251087806624345 > "$log_path" 2>&1; then
        echo "negative control $control unexpectedly passed" >&2
        exit 1
    fi
    python3 - "$log_path" "$control" "$EXPERIMENT_DIR/metrics.json" <<'PY'
from pathlib import Path
import sys

text = Path(sys.argv[1]).read_text(encoding="utf-8")
control = sys.argv[2]
expected = {
    "ignored_mode": "simulation outputs ignore runtime mode selection",
    "gap": "valid-cycle evidence has gaps or extras",
    "reset": "reset evidence does not prove synchronous",
}[control]
assert expected in text, (control, text)
assert not Path(sys.argv[3]).exists()
print(f"negative control {control}: rejected as expected; no metrics")
PY
    rm -rf -- "$EXPERIMENT_DIR/obj_dir"
done

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"

python3 "$PROFILE" "$EXPERIMENT_DIR" \
    --top unified_gelu_silu_q610 \
    --package CABGA381 \
    --freq 100.0 \
    --seed 1 \
    --max-active-mse 1.173643018944515e-06 \
    --max-full-mse 4.207454387702731e-07 \
    --max-active-max-abs-error 0.0044251087806624345

python3 "$EXPERIMENT_DIR/audit.py"

python3 - "$EXPERIMENT_DIR" "$PROFILE" "$PROFILE_SHA256" <<'PY'
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

experiment = Path(sys.argv[1])
profile = Path(sys.argv[2])
metrics_path = experiment / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
assert metrics_path.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"])
assert metrics["status"] == "pass"
assert metrics["experiment"] == "exp_023_unified_gelu_silu_q610"
assert metrics["top"] == "unified_gelu_silu_q610"
assert metrics["profile_name"] == "multi_mode_q610"
assert metrics["oracle_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest() == sys.argv[3]
assert metrics["target"] == {
    "device": "ECP5-25K",
    "package": "CABGA381",
    "frequency_mhz": 100.0,
    "seed": 1,
    "min_fmax_mhz": None,
}
assert metrics["input"] == {
    "encoding": "signed Q6.10",
    "width": 16,
    "scale": 1024.0,
    "vectors": 65536,
    "total_vectors": 131072,
    "exhaustive_per_mode": True,
    "modes": {"0": "gelu", "1": "silu"},
    "active_range": [-8.0, 8.0],
    "active_vectors_per_mode": {"gelu": 16385, "silu": 16385},
}
assert metrics["reference"]["kind"] == "builtin_fp64_activation_reference"
assert metrics["reference"]["research_use"] is True
verification = metrics["verification"]
assert verification["accuracy_records"] == 131072
assert verification["accuracy_records_per_mode"] == {"gelu": 65536, "silu": 65536}
assert verification["unique_mode_inputs"] == 131072
assert verification["unique_outputs"] > 1
assert verification["stream_vectors"] == 131072
assert verification["stream_records_per_mode"] == {"gelu": 65536, "silu": 65536}
assert verification["mixed_mode"] is True
assert verification["interleaved"] is True
assert verification["ii"] == 1
assert verification["back_to_back"] is True
assert verification["input_interval_cycles"] == 1
assert verification["idle_input_cycles"] == 0
assert verification["valid_gaps"] == 0
assert verification["reset_clears_valid_out"] is True
assert verification["mode_dispatch_differs"] is True
assert verification["mode_switch_count"] == 131071
assert verification["stream_first_accept_cycle"] == 0
assert verification["stream_last_accept_cycle"] == 131071
assert verification["regime_coverage"] == {
    "near_zero": {"gelu": 5, "silu": 5},
    "tail": {"gelu": 2, "silu": 2},
    "outlier": {"gelu": 4, "silu": 4},
}
assert all(verification["reset_evidence"].values())
assert len(verification["stream_report_sha256"]) == 64
assert metrics["eda_timeout_seconds"] == 60
assert metrics["LUT"] < 240
assert metrics["FF"] <= 68
assert metrics["DSP"] == 0
assert metrics["latency"] <= 1
assert metrics["latency_cycles_min"] == metrics["latency_cycles_max"] == metrics["latency"] == 1
assert math.isfinite(metrics["Fmax"]) and metrics["Fmax"] > 0

spec_path = experiment / "reference.py"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("exp023_reference", spec_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for mode, activation in module.specifications().items():
    accuracy = metrics["accuracy"]["per_mode"][activation.name]
    limits = activation.limits
    assert accuracy["vectors"] == 65536
    assert accuracy["active_vectors"] == 16385
    assert accuracy["dwmse_sigma"] == 1.5
    assert accuracy["active_MSE"] <= limits.active_mse
    assert accuracy["full_MSE"] <= limits.full_mse
    assert accuracy["active_max_abs_error"] <= limits.active_max_abs_error
    assert accuracy["full_max_abs_error"] <= limits.full_max_abs_error
    assert accuracy["active_DWMSE"] <= limits.active_dwmse
aggregate = metrics["accuracy"]["aggregate"]
assert aggregate["vectors"] == 131072
assert aggregate["active_vectors"] == 32770
assert aggregate["dwmse_sigma"] == 1.5
assert all(math.isfinite(aggregate[key]) for key in (
    "active_MSE", "full_MSE", "active_max_abs_error", "full_max_abs_error", "active_DWMSE"
))
assert aggregate["active_max_abs_error"] == max(
    metrics["accuracy"]["per_mode"][name]["active_max_abs_error"]
    for name in ("gelu", "silu")
)
assert all(metrics["tool_versions"].values())
command = metrics["commands"]["nextpnr-ecp5"]
assert "--freq 100.0" in command
assert "--timing-allow-fail" in command
assert "--seed 1" in command
expected_sources = {
    "rtl/unified_gelu_silu_q610.sv",
    "tb/tb_unified_gelu_silu_q610.cpp",
}
assert set(metrics["source_sha256"]) == expected_sources
for relative_path, expected_hash in metrics["source_sha256"].items():
    assert hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest() == expected_hash

audit = json.loads((experiment / "audit.json").read_text(encoding="utf-8"))
assert audit["premap_multiplier_cells"] == 0
assert audit["premap_divider_cells"] == 0
assert audit["premap_memory_cells"] >= 4
assert audit["rtl_has_multiplication_operator"] is False
assert audit["LUT4"] + audit["TRELLIS_COMB"] == audit["LUT"] == metrics["LUT"]
assert audit["FF"] == metrics["FF"]
assert audit["DSP"] == metrics["DSP"] == 0
assert audit["Fmax"] == metrics["Fmax"]
assert audit["netlist_cell_counts"].get("MULT18X18D", 0) == 0
assert audit["critical_paths"]
assert any(
    "input_stage1" in str(path["start_cell"]) and "y_TRELLIS_FF" in str(path["end_cell"])
    for path in audit["critical_paths"]
)
assert not (experiment / "obj_dir").exists()
assert not (experiment / "obj_dir_audit").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
print(
    f"verified LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
    f"Fmax={metrics['Fmax']}MHz latency={metrics['latency']} "
    f"worst_MaxAE={aggregate['active_max_abs_error']} "
    f"aggregate_DWMSE={aggregate['active_DWMSE']}"
)
PY
