#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
source tools/env.sh
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
export PYTHONDONTWRITEBYTECODE=1
python3 tools/profiles/streaming_rmsnorm_v2.py "$WORK" \
  --model-check tests/fixtures/streaming_rmsnorm_v2/model.py \
  --model-output "$WORK/model_check.json" \
  --max-vector-mse 0.02 \
  --max-vector-max-abs-error 0.1 \
  --min-cosine-similarity 0.99
if python3 tools/profiles/streaming_rmsnorm_v2.py "$WORK" \
  --model-check tests/fixtures/streaming_rmsnorm_v2/model_perturbed.py \
  --model-output "$WORK/model_check.json" \
  --max-vector-mse 0.02 \
  --max-vector-max-abs-error 0.1 \
  --min-cosine-similarity 0.99; then
  printf 'perturbed RMSNorm model unexpectedly passed\n' >&2
  exit 1
fi
python3 - "$WORK" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
diagnostics = json.loads((root / "diagnostics.json").read_text())
assert diagnostics["status"] == "fail"
assert "accuracy.aggregate.max_abs_error" in diagnostics["failed_gates"]
assert not (root / "metrics.json").exists()
print(json.dumps({"status": "pass", "negative_control": diagnostics["failed_gates"]}))
PY
