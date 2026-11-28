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

python3 - "$RESEARCH_ROOT/tools/profiles/q88_single_stream.py" <<'PY'
import hashlib
from pathlib import Path
import sys

oracle = Path(sys.argv[1])
digest = hashlib.sha256(oracle.read_bytes()).hexdigest()
assert digest == "193101d3f036f9a6694f8e679263eb62ee38b064398ba6a737cc11c8cf5538d1"
PY

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"

python3 "$RESEARCH_ROOT/tools/profiles/q88_single_stream.py" "$EXPERIMENT_DIR" \
    --top silu_q88_timing_audit \
    --package CABGA381 \
    --freq 100.0 \
    --seeds 1,2,3 \
    --max-active-mse 0.0001 \
    --max-full-mse 0.00001 \
    --max-active-max-abs-error 0.03125

find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +

python3 - "$EXPERIMENT_DIR" "$RESEARCH_ROOT/tools/profiles/q88_single_stream.py" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

experiment = Path(sys.argv[1])
oracle = Path(sys.argv[2])
metrics_path = experiment / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
assert metrics_path.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"])
assert metrics["status"] == "pass"
assert metrics["experiment"] == "exp_011_silu_q88_timing_audit"
assert metrics["top"] == "silu_q88_timing_audit"
assert metrics["profile_name"] == "q88_single_stream"
assert metrics["oracle_sha256"] == hashlib.sha256(oracle.read_bytes()).hexdigest()
assert metrics["input"] == {
    "encoding": "signed Q8.8",
    "width": 16,
    "scale": 256.0,
    "vectors": 65536,
    "exhaustive": True,
    "active_range": [-8.0, 8.0],
    "active_vectors": 4097,
}
assert metrics["target"] == {
    "device": "ECP5-25K",
    "package": "CABGA381",
    "frequency_mhz": 100.0,
    "seeds": [1, 2, 3],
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
assert verification["ii"] == 1
assert verification["back_to_back"] is True
assert verification["input_interval_cycles"] == 1
assert verification["idle_input_cycles"] == 0
assert verification["valid_gaps"] == 0
assert verification["reset_clears_valid_out"] is True
assert len(verification["stream_report_sha256"]) == 64
assert metrics["eda_timeout_seconds"] == 60
assert metrics["DSP"] == 0
assert metrics["LUT"] <= 130
assert metrics["FF"] <= 50
assert metrics["latency"] <= 2
assert metrics["latency_cycles_min"] == metrics["latency_cycles_max"] == metrics["latency"]
assert metrics["active_MSE"] <= 0.0001
assert metrics["full_MSE"] <= 0.00001
assert metrics["active_max_abs_error"] <= 0.03125
assert metrics["full_max_abs_error"] <= 0.03125
assert metrics["dwmse_sigma"] == 1.5
assert all(metrics["tool_versions"].values())

timing = metrics["timing"]
assert timing["unit"] == "MHz"
assert [result["seed"] for result in timing["results"]] == [1, 2, 3]
fmax_values = [result["Fmax"] for result in timing["results"]]
assert all(value > 0 for value in fmax_values)
assert timing["median"] == statistics.median(fmax_values)
assert timing["min"] == min(fmax_values)
assert timing["max"] == max(fmax_values)
assert timing["spread"] == max(fmax_values) - min(fmax_values)
assert metrics["Fmax"] == timing["median"]
assert metrics["reuse"]["simulation_runs"] == 1
assert metrics["reuse"]["synthesis_runs"] == 1
assert metrics["reuse"]["route_runs"] == 3
assert len(metrics["reuse"]["simulation_trace_sha256"]) == 64
assert len(metrics["reuse"]["synth_netlist_sha256"]) == 64
assert sorted(metrics["routing_evidence"]) == ["1", "2", "3"]
assert sorted(metrics["commands"]["nextpnr-ecp5"]) == ["1", "2", "3"]
for seed in (1, 2, 3):
    key = str(seed)
    command = metrics["commands"]["nextpnr-ecp5"][key]
    assert "--freq 100.0" in command
    assert "--timing-allow-fail" in command
    assert f"--seed {seed}" in command
    evidence = metrics["routing_evidence"][key]
    assert set(evidence) == {"report_sha256", "log_sha256", "textcfg_sha256"}
    assert all(len(value) == 64 for value in evidence.values())

expected_sources = {
    "rtl/silu_q88_timing_audit.sv",
    "tb/tb_silu_q88_timing_audit.cpp",
    "reference.py",
}
assert set(metrics["source_sha256"]) == expected_sources
for relative_path, expected_hash in metrics["source_sha256"].items():
    actual_hash = hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest()
    assert actual_hash == expected_hash, relative_path
assert metrics["reference"]["sha256"] == metrics["source_sha256"]["reference.py"]
assert not (experiment / "obj_dir").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
print(
    f"verified LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
    f"Fmax_median={metrics['Fmax']}MHz Fmax_spread={timing['spread']}MHz "
    f"latency={metrics['latency']} MaxAE={metrics['active_max_abs_error']} "
    f"DWMSE={metrics['active_DWMSE']}"
)
PY
