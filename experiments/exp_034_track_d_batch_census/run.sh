#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"
export PYTHONDONTWRITEBYTECODE=1

PROFILE="$RESEARCH_ROOT/tools/profiles/track_d_activation_v2.py"
BEHAVIORAL_PROFILE="$RESEARCH_ROOT/tools/profiles/track_d_activation.py"
EXPORTER="$RESEARCH_ROOT/tools/profiles/track_d_activation_export.cpp"
CHECKPOINT="$RESEARCH_ROOT/experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt"
RTL="$RESEARCH_ROOT/experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv"
PYTHON="$RESEARCH_ROOT/.tools/track-d-venv/bin/python"

python3 - "$PROFILE" "861c9180f33ae86c9e2ff124729e0cb37062b4360be4c39b3b9f06d6f6edfd2c" \
    "$BEHAVIORAL_PROFILE" "14ee5f1dc46bc774ed9bfd290ebea69a338fba42c5eaf7b49ee2777277bbd9f6" \
    "$EXPORTER" "4c66082124a79d1f035ae0d754c73e1fa1ce6e052d7e5c54101e429282254abe" \
    "$CHECKPOINT" "b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0" \
    "$RTL" "2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7" <<'PY'
import hashlib
from pathlib import Path
import sys

for index in range(1, len(sys.argv), 2):
    path = Path(sys.argv[index])
    expected = sys.argv[index + 1]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, (path, actual, expected)
PY

cleanup() {
    find "$EXPERIMENT_DIR" -type d \( -name 'obj_dir*' -o -name '__pycache__' \) -prune -exec rm -rf -- {} +
    find "$EXPERIMENT_DIR" -type f \( -name '*.vcd' -o -name '*.pyc' -o -name '*.tmp' \) -delete
}
trap cleanup EXIT
cleanup

"$PYTHON" "$EXPERIMENT_DIR/audit.py" --preflight
RUN_SCRIPT_SHA256="$("$PYTHON" -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$EXPERIMENT_DIR/run.sh")"
AUDIT_SCRIPT_SHA256="$("$PYTHON" -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$EXPERIMENT_DIR/audit.py")"

mkdir -p -- "$EXPERIMENT_DIR/batch_83" "$EXPERIMENT_DIR/batch_109"
cd "$RESEARCH_ROOT"

STARTED_83="$(python3 -c 'import time; print(time.time_ns())')"
set +e
(
    source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_034_track_d_batch_census/batch_83/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,83,33 --training-steps 0
) >"$EXPERIMENT_DIR/batch_83/run.log" 2>&1
EXIT_83=$?
FINISHED_83="$(python3 -c 'import time; print(time.time_ns())')"
set -e

STARTED_109="$(python3 -c 'import time; print(time.time_ns())')"
set +e
(
    source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_034_track_d_batch_census/batch_109/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,109,33 --training-steps 0
) >"$EXPERIMENT_DIR/batch_109/run.log" 2>&1
EXIT_109=$?
FINISHED_109="$(python3 -c 'import time; print(time.time_ns())')"
set -e

"$PYTHON" - "$EXPERIMENT_DIR" "$RUN_SCRIPT_SHA256" "$AUDIT_SCRIPT_SHA256" \
    "$STARTED_83" "$FINISHED_83" "$EXIT_83" "$STARTED_109" "$FINISHED_109" "$EXIT_109" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

experiment = Path(sys.argv[1])
config = '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}'
records = []
for batch, seed, started, finished, exit_code in (
    ("batch_83", 83, sys.argv[4], sys.argv[5], sys.argv[6]),
    ("batch_109", 109, sys.argv[7], sys.argv[8], sys.argv[9]),
):
    log_path = experiment / batch / "run.log"
    command = (
        "source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python "
        "tools/profiles/track_d_activation_v2.py --rtl "
        "experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv "
        "--top unified_gelu_silu_q610 --output-metrics "
        f"experiments/{experiment.name}/{batch}/metrics.json "
        "--checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt "
        f"--model-config '{config}' --seeds 11,{seed},33 --training-steps 0"
    )
    records.append({
        "batch": batch,
        "token_seed": seed,
        "command": command,
        "attempt_count": 1,
        "started_ns": int(started),
        "finished_ns": int(finished),
        "profile_exit_code": int(exit_code),
        "training_steps": 0,
        "log": f"experiments/{experiment.name}/{batch}/run.log",
        "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
    })
payload = {
    "schema_version": 1,
    "experiment": experiment.name,
    "base_commit": "645e4b3f61150874c65ac04d7e115b4d480b081d",
    "seed_order": ["weights", "tokens", "torch"],
    "fixed_seeds": {"weights": 11, "torch": 33},
    "run_script_sha256": sys.argv[2],
    "audit_script_sha256": sys.argv[3],
    "batches": records,
}
temporary = experiment / "execution.json.tmp"
temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
temporary.replace(experiment / "execution.json")
PY

cleanup
set +e
"$PYTHON" "$EXPERIMENT_DIR/audit.py" --write-audit
AUDIT_EXIT_CODE=$?
set -e
exit "$AUDIT_EXIT_CODE"
