#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

cleanup_on_success() {
    local status=$?
    if [[ $status -eq 0 ]]; then
        rm -rf -- "$EXPERIMENT_DIR/obj_dir" "$EXPERIMENT_DIR/obj_dir_audit"
        find "$EXPERIMENT_DIR" -type f -name '*.vcd' -delete
        find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +
    fi
}
trap cleanup_on_success EXIT

python3 - "$RESEARCH_ROOT/tools/profiles/q610_single.py" <<'PY'
import hashlib
from pathlib import Path
import sys

oracle = Path(sys.argv[1])
digest = hashlib.sha256(oracle.read_bytes()).hexdigest()
assert digest == "8cfe41067a8da73b961a7ba92c3465f68fd3acfc796df2e9357c1ce192c637fa"
PY

python3 "$EXPERIMENT_DIR/reference.py" --check-rtl

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"

python3 "$RESEARCH_ROOT/tools/profiles/q610_single.py" "$EXPERIMENT_DIR" \
    --top silu_q610_rom_interp \
    --package CABGA381 \
    --freq 100.0 \
    --seed 1 \
    --max-active-mse 2.0e-6 \
    --max-full-mse 5.0e-7 \
    --max-active-max-abs-error 0.005

python3 "$EXPERIMENT_DIR/audit.py"

python3 - "$EXPERIMENT_DIR" "$RESEARCH_ROOT/tools/profiles/q610_single.py" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

experiment = Path(sys.argv[1])
oracle = Path(sys.argv[2])
metrics_path = experiment / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
assert metrics_path.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"])
assert metrics["status"] == "pass"
assert metrics["experiment"] == "exp_021_silu_q610_rom_interp"
assert metrics["top"] == "silu_q610_rom_interp"
assert metrics["profile_name"] == "q610_single"
assert metrics["oracle_sha256"] == hashlib.sha256(oracle.read_bytes()).hexdigest()
assert metrics["input"] == {
    "encoding": "signed Q6.10",
    "width": 16,
    "scale": 1024.0,
    "vectors": 65536,
    "exhaustive": True,
    "active_range": [-8.0, 8.0],
    "active_vectors": 16385,
}
assert metrics["target"] == {
    "device": "ECP5-25K",
    "package": "CABGA381",
    "frequency_mhz": 100.0,
    "seed": 1,
    "min_fmax_mhz": None,
}
verification = metrics["verification"]
assert verification["accuracy_records"] == 65536
assert verification["unique_inputs"] == 65536
assert verification["unique_outputs"] > 1
assert verification["stream_vectors"] == 65536
assert verification["unique_stream_inputs"] == 65536
assert verification["stream_first_accept_cycle"] == 0
assert verification["stream_last_accept_cycle"] == 65535
assert verification["input_interval_cycles"] == 1
assert verification["ii"] == 1
assert verification["back_to_back"] is True
assert verification["valid_gaps"] == 0
assert verification["reset_clears_valid_out"] is True
assert len(verification["stream_report_sha256"]) == 64
assert metrics["eda_timeout_seconds"] == 60
assert metrics["LUT"] < 180
assert metrics["DSP"] == 0
assert metrics["latency"] <= 3
assert metrics["latency_cycles_min"] == metrics["latency_cycles_max"] == 1
assert metrics["active_MSE"] <= 2.0e-6
assert metrics["full_MSE"] <= 5.0e-7
assert metrics["active_max_abs_error"] <= 0.005
assert metrics["full_max_abs_error"] <= 0.005
assert metrics["active_DWMSE"] <= 5.0e-6
assert metrics["dwmse_sigma"] == 1.5
assert all(metrics["tool_versions"].values())
assert "--freq 100.0" in metrics["commands"]["nextpnr-ecp5"]
assert "--timing-allow-fail" in metrics["commands"]["nextpnr-ecp5"]
expected_sources = {
    "rtl/silu_q610_rom_interp.sv",
    "tb/tb_silu_q610_rom_interp.cpp",
    "reference.py",
}
assert set(metrics["source_sha256"]) == expected_sources
for relative_path, expected_hash in metrics["source_sha256"].items():
    actual_hash = hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest()
    assert actual_hash == expected_hash, relative_path
audit = json.loads((experiment / "audit.json").read_text(encoding="utf-8"))
assert audit["premap_multiplier_cells"] == 0
assert audit["premap_divider_cells"] == 0
assert audit["LUT"] == metrics["LUT"]
assert audit["FF"] == metrics["FF"]
assert audit["DSP"] == metrics["DSP"] == 0
assert audit["Fmax"] == metrics["Fmax"]
assert not (experiment / "obj_dir").exists()
assert not (experiment / "obj_dir_audit").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
print(
    f"verified LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
    f"Fmax={metrics['Fmax']}MHz latency={metrics['latency']} "
    f"MaxAE={metrics['active_max_abs_error']} DWMSE={metrics['active_DWMSE']}"
)
PY
