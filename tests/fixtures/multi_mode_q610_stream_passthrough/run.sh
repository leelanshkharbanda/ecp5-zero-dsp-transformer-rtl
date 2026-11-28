#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"
export PYTHONDONTWRITEBYTECODE=1

RUN_STARTED_NS="$(python -c 'import time; print(time.time_ns())')"
export RUN_STARTED_NS

python "$RESEARCH_ROOT/tools/profiles/multi_mode_q610_stream.py" "$EXPERIMENT_DIR" \
    --top multi_mode_q610_stream_passthrough \
    --fixture-reference "$EXPERIMENT_DIR/reference.py" \
    --package CABGA381 \
    --freq 100.0 \
    --seeds 1,2,3 \
    --max-active-mse 0 \
    --max-full-mse 0 \
    --max-active-max-abs-error 0

python - "$EXPERIMENT_DIR" "$RESEARCH_ROOT/tools/profiles/multi_mode_q610_stream.py" <<'PY'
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
assert metrics["profile_name"] == "multi_mode_q610_stream"
assert metrics["oracle_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest()
assert metrics["behavioral_contract"]["profile_name"] == "multi_mode_q610"
assert metrics["reference"]["kind"] == "explicit_fixture_override"
assert metrics["reference"]["research_use"] is False
assert metrics["input"]["encoding"] == "signed Q6.10"
assert metrics["input"]["scale"] == 1024.0
assert metrics["input"]["vectors"] == 65536
assert metrics["input"]["total_vectors"] == 131072
assert metrics["input"]["exhaustive_per_mode"] is True
assert metrics["input"]["active_vectors_per_mode"] == {"gelu": 16385, "silu": 16385}
verification = metrics["verification"]
assert verification["accuracy_records"] == 131072
assert verification["accuracy_records_per_mode"] == {"gelu": 65536, "silu": 65536}
assert verification["stream_vectors"] == 131072
assert verification["stream_records_per_mode"] == {"gelu": 65536, "silu": 65536}
assert verification["mixed_mode"] is True
assert verification["interleaved"] is True
assert verification["accuracy_stream_equal"] is True
assert verification["ii"] == 1
assert verification["back_to_back"] is True
assert verification["input_interval_cycles"] == 1
assert verification["idle_input_cycles"] == 0
assert verification["valid_gaps"] == 0
assert verification["reset_clears_valid_out"] is True
assert verification["reset_evidence"]["valid_before_assertion"] is True
assert verification["mode_dispatch_differs"] is True
assert verification["mode_switch_count"] == 131071
assert verification["regime_coverage"] == {
    "near_zero": {"gelu": 5, "silu": 5},
    "tail": {"gelu": 2, "silu": 2},
    "outlier": {"gelu": 4, "silu": 4},
}
assert metrics["eda_timeout_seconds"] == 60
assert metrics["target"]["frequency_mhz"] == 100.0
assert metrics["target"]["seeds"] == [1, 2, 3]
assert metrics["target"]["min_fmax_mhz"] is None
assert sorted(metrics["commands"]["nextpnr-ecp5"]) == ["1", "2", "3"]
for seed in ("1", "2", "3"):
    assert "--freq 100.0" in metrics["commands"]["nextpnr-ecp5"][seed]
    assert "--timing-allow-fail" in metrics["commands"]["nextpnr-ecp5"][seed]
    assert f"--seed {seed}" in metrics["commands"]["nextpnr-ecp5"][seed]
assert metrics["reuse"]["verilator_builds"] == 1
assert metrics["reuse"]["simulation_runs"] == 1
assert metrics["reuse"]["synthesis_runs"] == 1
assert metrics["reuse"]["route_runs"] == 3
assert len(metrics["reuse"]["simulation_trace_sha256"]) == 64
assert len(metrics["reuse"]["synth_netlist_sha256"]) == 64
assert sorted(metrics["routing_evidence"]) == ["1", "2", "3"]
timing = metrics["timing"]
assert [record["seed"] for record in timing["results"]] == [1, 2, 3]
fmax_values = [record["Fmax"] for record in timing["results"]]
assert all(value > 0 for value in fmax_values)
assert timing["median"] == sorted(fmax_values)[1]
assert timing["min"] == min(fmax_values)
assert timing["max"] == max(fmax_values)
assert timing["spread"] == max(fmax_values) - min(fmax_values)
assert metrics["Fmax"] == timing["median"]
for scope in (metrics["accuracy"]["aggregate"], *metrics["accuracy"]["per_mode"].values()):
    assert scope["active_MSE"] == 0
    assert scope["full_MSE"] == 0
    assert scope["active_max_abs_error"] == 0
    assert scope["full_max_abs_error"] == 0
    assert scope["active_DWMSE"] == 0
    assert scope["dwmse_sigma"] == 1.5
assert metrics["latency"] == 1
assert metrics["latency_cycles_min"] == metrics["latency_cycles_max"] == 1
assert metrics["DSP"] == 0
for relative_path, expected_hash in metrics["source_sha256"].items():
    actual_hash = hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest()
    assert actual_hash == expected_hash, relative_path
assert not (experiment / "obj_dir").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
PY
