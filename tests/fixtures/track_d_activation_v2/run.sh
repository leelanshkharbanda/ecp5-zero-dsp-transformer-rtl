#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
source tools/env.sh
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
export PYTHONDONTWRITEBYTECODE=1
.tools/track-d-venv/bin/python \
  tests/fixtures/track_d_activation_v2/make_fixture_checkpoint.py "$WORK/checkpoint.pt"
test -s "$WORK/checkpoint.pt"
.tools/track-d-venv/bin/python - "$WORK/checkpoint.pt" <<'PY'
import hashlib
from pathlib import Path
import sys
import torch
path = Path(sys.argv[1])
payload = torch.load(path, map_location="cpu", weights_only=True)
assert payload["format"] == "track_d_activation_v2"
assert payload["training"]["optimizer_steps"] == 2
assert payload["training"]["research_use"] is False
print(hashlib.sha256(path.read_bytes()).hexdigest())
PY
