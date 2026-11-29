#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$EXPERIMENT_DIR/../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"
export PYTHONDONTWRITEBYTECODE=1

PROFILE="$RESEARCH_ROOT/tools/profiles/track_d_activation_v2.py"
BEHAVIORAL_PROFILE="$RESEARCH_ROOT/tools/profiles/track_d_activation.py"
EXPORTER="$RESEARCH_ROOT/tools/profiles/track_d_activation_export.cpp"
RTL="$RESEARCH_ROOT/experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv"
BASELINE_METRICS="$RESEARCH_ROOT/experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/metrics.json"

python3 - "$PROFILE" "861c9180f33ae86c9e2ff124729e0cb37062b4360be4c39b3b9f06d6f6edfd2c" \
    "$BEHAVIORAL_PROFILE" "14ee5f1dc46bc774ed9bfd290ebea69a338fba42c5eaf7b49ee2777277bbd9f6" \
    "$EXPORTER" "4c66082124a79d1f035ae0d754c73e1fa1ce6e052d7e5c54101e429282254abe" \
    "$RTL" "2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7" \
    "$BASELINE_METRICS" "0065b4bbcd9e429ae457b645179eb248b6a24d45751893060ac4ea03c2c1da63" <<'PY'
import hashlib
from pathlib import Path
import sys

for index in range(1, len(sys.argv), 2):
    path = Path(sys.argv[index])
    expected = sys.argv[index + 1]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, (path, actual, expected)
PY

rm -f -- "$EXPERIMENT_DIR/metrics.json" "$EXPERIMENT_DIR/metrics.json.tmp" \
    "$EXPERIMENT_DIR/metrics.checkpoint.pt" "$EXPERIMENT_DIR/metrics.checkpoint.pt.tmp" \
    "$EXPERIMENT_DIR/metrics.gelu.i2" "$EXPERIMENT_DIR/metrics.gelu.i2.tmp" \
    "$EXPERIMENT_DIR/metrics.silu.i2" "$EXPERIMENT_DIR/metrics.silu.i2.tmp" \
    "$EXPERIMENT_DIR/diagnostics.json" "$EXPERIMENT_DIR/diagnostics.json.tmp" \
    "$EXPERIMENT_DIR/audit.json" "$EXPERIMENT_DIR/audit.json.tmp"
find "$EXPERIMENT_DIR" -type d -name 'obj_dir*' -prune -exec rm -rf -- {} +
find "$EXPERIMENT_DIR" -type f -name '*.vcd' -delete
find "$EXPERIMENT_DIR" -type d -name '__pycache__' -prune -exec rm -rf -- {} +
find "$EXPERIMENT_DIR" -type f -name '*.pyc' -delete
find "$EXPERIMENT_DIR" -type f -name '*.log' -delete
find "$EXPERIMENT_DIR" -type f -name '*.tmp' -delete

RUN_OUTPUT="$(mktemp "${TMPDIR:-/tmp}/exp031-run.XXXXXX")"
cleanup() {
    rm -f -- "$RUN_OUTPUT"
}
trap cleanup EXIT

export RUN_STARTED_NS="$(python3 -c 'import time; print(time.time_ns())')"
cd "$RESEARCH_ROOT"
set +e
PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_031_track_d_unified_q610_trained/metrics.json --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,22,33 --training-steps 400 >"$RUN_OUTPUT" 2>&1
PROFILE_EXIT_CODE=$?
set -e
export PROFILE_EXIT_CODE

set +e
"$RESEARCH_ROOT/.tools/track-d-venv/bin/python" "$EXPERIMENT_DIR/audit.py"
AUDIT_EXIT_CODE=$?
set -e

if [[ $AUDIT_EXIT_CODE -ne 0 ]]; then
    exit "$AUDIT_EXIT_CODE"
fi
exit "$PROFILE_EXIT_CODE"
