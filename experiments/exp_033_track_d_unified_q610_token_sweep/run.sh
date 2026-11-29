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

find "$EXPERIMENT_DIR" -type d \( -name 'obj_dir*' -o -name '__pycache__' \) -prune -exec rm -rf -- {} +
find "$EXPERIMENT_DIR" -type f \( -name '*.vcd' -o -name '*.pyc' -o -name '*.log' -o -name '*.tmp' \) -delete
"$PYTHON" "$EXPERIMENT_DIR/audit.py" --preflight

mkdir -p -- "$EXPERIMENT_DIR/batch_47" "$EXPERIMENT_DIR/batch_83" "$EXPERIMENT_DIR/batch_109"
RUN_OUTPUTS=()
cleanup() {
    local output
    if [[ ${#RUN_OUTPUTS[@]} -gt 0 ]]; then
        for output in "${RUN_OUTPUTS[@]}"; do
            rm -f -- "$output"
        done
    fi
    find "$EXPERIMENT_DIR" -type d \( -name 'obj_dir*' -o -name '__pycache__' \) -prune -exec rm -rf -- {} +
    find "$EXPERIMENT_DIR" -type f \( -name '*.vcd' -o -name '*.pyc' -o -name '*.log' -o -name '*.tmp' \) -delete
}
trap cleanup EXIT

audit_current_batch() {
    local batch="$1"
    local audit_exit_code
    set +e
    "$PYTHON" "$EXPERIMENT_DIR/audit.py" --batch "$batch"
    audit_exit_code=$?
    set -e
    if [[ $audit_exit_code -ne 0 ]]; then
        exit "$audit_exit_code"
    fi
    if [[ $PROFILE_EXIT_CODE -ne 0 ]]; then
        exit "$PROFILE_EXIT_CODE"
    fi
}

cd "$RESEARCH_ROOT"

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"
RUN_OUTPUT="$(mktemp "${TMPDIR:-/tmp}/exp033-batch47.XXXXXX")"
RUN_OUTPUTS+=("$RUN_OUTPUT")
set +e
(
    source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_033_track_d_unified_q610_token_sweep/batch_47/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,47,33 --training-steps 0
) >"$RUN_OUTPUT" 2>&1
PROFILE_EXIT_CODE=$?
set -e
export PROFILE_EXIT_CODE
export RUN_FINISHED_NS="$(python3 -c 'import time; print(time.time_ns())')"
export AUDIT_BATCH=batch_47
audit_current_batch batch_47

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"
RUN_OUTPUT="$(mktemp "${TMPDIR:-/tmp}/exp033-batch83.XXXXXX")"
RUN_OUTPUTS+=("$RUN_OUTPUT")
set +e
(
    source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_033_track_d_unified_q610_token_sweep/batch_83/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,83,33 --training-steps 0
) >"$RUN_OUTPUT" 2>&1
PROFILE_EXIT_CODE=$?
set -e
export PROFILE_EXIT_CODE
export RUN_FINISHED_NS="$(python3 -c 'import time; print(time.time_ns())')"
export AUDIT_BATCH=batch_83
audit_current_batch batch_83

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"
RUN_OUTPUT="$(mktemp "${TMPDIR:-/tmp}/exp033-batch109.XXXXXX")"
RUN_OUTPUTS+=("$RUN_OUTPUT")
set +e
(
    source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_033_track_d_unified_q610_token_sweep/batch_109/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,109,33 --training-steps 0
) >"$RUN_OUTPUT" 2>&1
PROFILE_EXIT_CODE=$?
set -e
export PROFILE_EXIT_CODE
export RUN_FINISHED_NS="$(python3 -c 'import time; print(time.time_ns())')"
export AUDIT_BATCH=batch_109
audit_current_batch batch_109
