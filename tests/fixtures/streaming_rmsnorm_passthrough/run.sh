#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"
unset STREAMING_RMSNORM_NEGATIVE_CONTROL

RUN_STARTED_NS="$(python -c 'import time; print(time.time_ns())')"
export RUN_STARTED_NS

python "$RESEARCH_ROOT/tools/profiles/streaming_rmsnorm.py" "$EXPERIMENT_DIR" \
    --top streaming_rmsnorm_passthrough \
    --fixture-reference "$EXPERIMENT_DIR/reference.py" \
    --package CABGA381 \
    --freq 100.0 \
    --seeds 1 \
    --max-vector-mse 0 \
    --max-vector-max-abs-error 0 \
    --min-cosine-similarity 1

python - "$EXPERIMENT_DIR" "$RESEARCH_ROOT/tools/profiles/streaming_rmsnorm.py" <<'PY'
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
assert metrics["profile_name"] == "streaming_rmsnorm"
assert metrics["oracle_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest()
assert metrics["reference"]["kind"] == "explicit_fixture_override"
assert metrics["reference"]["research_use"] is False
assert metrics["reference"]["epsilon"] == metrics["epsilon"] == 1e-6
assert metrics["reference"]["sha256"] == hashlib.sha256(
    (experiment / "reference.py").read_bytes()
).hexdigest()
assert metrics["input"]["encoding"] == "signed Q8.8"
assert metrics["input"]["scale"] == 256.0
assert metrics["input"]["vector_lengths"] == [64]
assert metrics["input"]["vector_length_sequence"] == [64] * 4
assert metrics["input"]["regimes"] == ["normal", "outlier", "near_zero", "low_variance"]
assert metrics["input"]["regime_sequence"] == ["normal", "outlier", "near_zero", "low_variance"]
assert metrics["input"]["seeds"] == [6401, 6402, 6403, 6404]
assert metrics["input"]["outlier_scale"] == 10.0
assert metrics["input"]["outlier_channels"] == [0, 7, 15, 23, 31, 39, 47, 55]
assert metrics["input"]["vectors"] == 4
assert metrics["input"]["elements"] == 256
assert len(metrics["input"]["vectors_sha256"]) == 64
verification = metrics["verification"]
assert verification["accuracy_records"] == verification["stream_records"] == 256
assert verification["vector_lengths"] == [64] * 4
assert verification["ii"] == 1
assert verification["back_to_back"] is True
assert verification["input_interval_cycles"] == 1
assert verification["idle_input_cycles"] == 0
assert verification["valid_gaps"] == 0
assert verification["reset_clears_valid_out"] is True
assert verification["reset_clearing_cycle"] == verification["reset_assertion_cycle"] + 1
assert verification["reset_release_cycle"] >= verification["reset_clearing_cycle"] + 1
assert verification["input_throughput_elements_per_cycle"] == 1.0
assert verification["output_throughput_elements_per_cycle"] == 1.0
assert verification["burst_throughput_elements_per_cycle"] == 256 / 257
assert [row["vector_length"] for row in verification["vectors"]] == [64] * 4
assert all(row["output_interval_cycles"] == 1 for row in verification["vectors"])
assert metrics["latency"] == metrics["latency_cycles_min"] == metrics["latency_cycles_max"] == 1
assert len(metrics["accuracy"]["per_vector"]) == 4
for group in (metrics["accuracy"]["aggregate"], *metrics["accuracy"]["per_vector"]):
    if "vector_MSE" in group:
        assert group["vector_MSE"] == 0.0
        assert group["vector_max_abs_error"] == 0.0
        assert group["cosine_similarity"] == 1.0
    else:
        assert group["MSE"] == 0.0
        assert group["max_abs_error"] == 0.0
        assert group["minimum_cosine_similarity"] == 1.0
assert metrics["accuracy"]["aggregate"]["minimum_cosine_similarity"] == 1.0
assert metrics["accuracy"]["aggregate"]["worst_vector_MSE"] == 0.0
assert metrics["accuracy"]["aggregate"]["worst_vector_max_abs_error"] == 0.0
assert metrics["eda_timeout_seconds"] == 60
assert metrics["target"]["frequency_mhz"] == 100.0
assert metrics["target"]["seeds"] == [1]
assert metrics["target"]["min_fmax_mhz"] is None
command = metrics["commands"]["nextpnr-ecp5"]["1"]
assert "--freq 100.0" in command
assert "--timing-allow-fail" in command
assert "--seed 1" in command
assert metrics["reuse"]["simulation_runs"] == 1
assert metrics["reuse"]["synthesis_runs"] == 1
assert metrics["reuse"]["route_runs"] == 1
assert metrics["LUT"] > 0
assert metrics["FF"] > 0
assert metrics["DSP"] == 0
assert metrics["Fmax"] > 0
assert metrics["throughput"]["input_elements_per_cycle"] == 1.0
assert metrics["throughput"]["output_elements_per_cycle"] == 1.0
assert metrics["throughput"]["input_melements_per_second"] == metrics["Fmax"]
assert metrics["throughput"]["output_melements_per_second"] == metrics["Fmax"]
assert metrics["throughput"]["burst_elements_per_cycle"] == 256 / 257
assert metrics["throughput"]["burst_melements_per_second"] == metrics["Fmax"] * 256 / 257
expected_sources = {
    "rtl/streaming_rmsnorm_passthrough.sv",
    "tb/tb_streaming_rmsnorm_passthrough.cpp",
    "reference.py",
}
assert set(metrics["source_sha256"]) == expected_sources
for relative_path, expected_hash in metrics["source_sha256"].items():
    actual_hash = hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest()
    assert actual_hash == expected_hash, relative_path
assert set(metrics["tool_versions"]) == {"verilator", "yosys", "nextpnr-ecp5"}
assert not (experiment / "obj_dir").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
PY
