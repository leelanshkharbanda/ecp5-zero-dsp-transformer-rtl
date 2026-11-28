#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

PROFILE="$RESEARCH_ROOT/tools/profiles/multi_mode_16b.py"
PROFILE_SHA256="14f4c3c2fcdbf00dbe7b4d2334b5ade5d12a553e9240a7c75f4eeb02ab691ff6"
REFERENCE_SHA256="2d31200342a12f0c65b617994e89a134abd6a6896c359ddeaafc12ba15b14a92"

cleanup_on_success() {
    local status=$?
    if [[ $status -eq 0 ]]; then
        rm -rf -- "$EXPERIMENT_DIR/obj_dir"
        find "$EXPERIMENT_DIR" -type f -name '*.vcd' -delete
        find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +
    fi
}
trap cleanup_on_success EXIT

python3 - "$PROFILE" "$EXPERIMENT_DIR/reference.py" "$PROFILE_SHA256" "$REFERENCE_SHA256" <<'PY'
import hashlib
from pathlib import Path
import sys

for filename, expected in ((sys.argv[1], sys.argv[3]), (sys.argv[2], sys.argv[4])):
    digest = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    assert digest == expected, (filename, digest, expected)
PY

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"

python3 "$PROFILE" "$EXPERIMENT_DIR" \
    --top unified_gelu_silu_q88 \
    --package CABGA381 \
    --freq 100.0 \
    --seed 1 \
    --max-active-mse 8.594727284559059e-05 \
    --max-full-mse 5.404762947379886e-06 \
    --max-active-max-abs-error 0.02754041421009347

find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +

python3 - "$EXPERIMENT_DIR" "$PROFILE" "$PROFILE_SHA256" "$REFERENCE_SHA256" <<'PY'
import hashlib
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
assert metrics["experiment"] == "exp_013_unified_gelu_silu_q88"
assert metrics["top"] == "unified_gelu_silu_q88"
assert metrics["profile_name"] == "multi_mode_16b"
assert metrics["oracle_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest() == sys.argv[3]
assert hashlib.sha256((experiment / "reference.py").read_bytes()).hexdigest() == sys.argv[4]
assert metrics["target"] == {
    "device": "ECP5-25K",
    "package": "CABGA381",
    "frequency_mhz": 100.0,
    "seed": 1,
    "min_fmax_mhz": None,
}
assert metrics["input"] == {
    "encoding": "signed Q8.8",
    "width": 16,
    "scale": 256.0,
    "vectors": 65536,
    "total_vectors": 131072,
    "exhaustive_per_mode": True,
    "modes": {"0": "gelu", "1": "silu"},
    "active_range": [-8.0, 8.0],
    "active_vectors_per_mode": {"gelu": 4097, "silu": 4097},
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
assert len(verification["stream_report_sha256"]) == 64
assert metrics["eda_timeout_seconds"] == 60
assert metrics["LUT"] < 192
assert metrics["FF"] <= 68
assert metrics["DSP"] == 0
assert metrics["latency"] <= 1
assert metrics["latency_cycles_min"] == metrics["latency_cycles_max"] == metrics["latency"]
assert math.isfinite(metrics["Fmax"]) and metrics["Fmax"] > 0

limits = {
    "gelu": {
        "active_MSE": 4.6883068405997194e-05,
        "full_MSE": 2.9309071542262345e-06,
        "active_max_abs_error": 0.024675350701685,
        "full_max_abs_error": 0.024675350701685,
        "active_DWMSE": 0.00012650115821159766,
    },
    "silu": {
        "active_MSE": 8.594727284559059e-05,
        "full_MSE": 5.404762947379886e-06,
        "active_max_abs_error": 0.02754041421009347,
        "full_max_abs_error": 0.02754041421009347,
        "active_DWMSE": 9.616062486562985e-05,
    },
}
for mode, mode_limits in limits.items():
    accuracy = metrics["accuracy"]["per_mode"][mode]
    assert accuracy["vectors"] == 65536
    assert accuracy["active_vectors"] == 4097
    assert accuracy["dwmse_sigma"] == 1.5
    for metric_name, limit in mode_limits.items():
        assert accuracy[metric_name] <= limit, (mode, metric_name, accuracy[metric_name], limit)
aggregate = metrics["accuracy"]["aggregate"]
assert aggregate["vectors"] == 131072
assert aggregate["active_vectors"] == 8194
assert aggregate["dwmse_sigma"] == 1.5
assert all(math.isfinite(aggregate[key]) for key in (
    "active_MSE", "full_MSE", "active_max_abs_error", "full_max_abs_error", "active_DWMSE"
))
assert all(metrics["tool_versions"].values())
command = metrics["commands"]["nextpnr-ecp5"]
assert "--freq 100.0" in command
assert "--timing-allow-fail" in command
assert "--seed 1" in command

expected_sources = {
    "rtl/unified_gelu_silu_q88.sv",
    "tb/tb_unified_gelu_silu_q88.cpp",
}
assert set(metrics["source_sha256"]) == expected_sources
for relative_path, expected_hash in metrics["source_sha256"].items():
    assert hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest() == expected_hash
assert not (experiment / "obj_dir").exists()
assert not any(experiment.rglob("*.vcd"))
assert not any(experiment.rglob("__pycache__"))
print(
    f"verified LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
    f"Fmax={metrics['Fmax']}MHz latency={metrics['latency']} "
    f"worst_MaxAE={aggregate['active_max_abs_error']} "
    f"aggregate_DWMSE={aggregate['active_DWMSE']}"
)
PY
