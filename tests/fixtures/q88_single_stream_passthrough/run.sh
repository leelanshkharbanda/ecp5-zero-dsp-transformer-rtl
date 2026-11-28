#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

RUN_STARTED_NS="$(python -c 'import time; print(time.time_ns())')"
export RUN_STARTED_NS

python "$RESEARCH_ROOT/tools/profiles/q88_single_stream.py" "$EXPERIMENT_DIR" \
    --top q88_single_stream_passthrough \
    --package CABGA381 \
    --freq 100.0 \
    --seeds 1,2,3 \
    --max-active-mse 0 \
    --max-full-mse 0 \
    --max-active-max-abs-error 0

python - "$EXPERIMENT_DIR" "$RESEARCH_ROOT/tools/profiles/q88_single_stream.py" <<'PY'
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
assert metrics["profile_name"] == "q88_single_stream"
assert metrics["oracle_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest()
assert metrics["input"] == {
    "encoding": "signed Q8.8",
    "width": 16,
    "scale": 256.0,
    "vectors": 65536,
    "exhaustive": True,
    "active_range": [-8.0, 8.0],
    "active_vectors": 4097,
}
verification = metrics["verification"]
assert verification["accuracy_records"] == 65536
assert verification["unique_inputs"] == 65536
assert verification["stream_vectors"] == 65536
assert verification["unique_stream_inputs"] == 65536
assert verification["ii"] == 1
assert verification["back_to_back"] is True
assert verification["input_interval_cycles"] == 1
assert verification["idle_input_cycles"] == 0
assert verification["valid_gaps"] == 0
assert verification["reset_clears_valid_out"] is True
assert metrics["eda_timeout_seconds"] == 60
assert metrics["target"]["frequency_mhz"] == 100.0
assert metrics["target"]["seeds"] == [1, 2, 3]
assert metrics["target"]["min_fmax_mhz"] is None
assert sorted(metrics["commands"]["nextpnr-ecp5"]) == ["1", "2", "3"]
for seed in ("1", "2", "3"):
    assert "--freq 100.0" in metrics["commands"]["nextpnr-ecp5"][seed]
    assert "--timing-allow-fail" in metrics["commands"]["nextpnr-ecp5"][seed]
    assert f"--seed {seed}" in metrics["commands"]["nextpnr-ecp5"][seed]
assert metrics["reuse"]["simulation_runs"] == 1
assert metrics["reuse"]["synthesis_runs"] == 1
assert metrics["reuse"]["route_runs"] == 3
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
assert metrics["active_MSE"] == metrics["full_MSE"] == metrics["active_DWMSE"] == 0
assert metrics["active_max_abs_error"] == 0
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
