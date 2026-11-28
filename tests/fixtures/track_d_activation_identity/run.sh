#!/usr/bin/env bash
set -euo pipefail

FIXTURE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESEARCH_ROOT="$(cd -- "$FIXTURE_DIR/../../.." && pwd)"
source "$RESEARCH_ROOT/tools/env.sh"

RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/track-d-identity.XXXXXX")"
trap 'rm -rf "$RUN_DIR"' EXIT

"$RESEARCH_ROOT/.tools/track-d-venv/bin/python" \
  "$RESEARCH_ROOT/tools/profiles/track_d_activation.py" \
  --rtl "$FIXTURE_DIR/rtl/track_d_identity_q610.sv" \
  --top track_d_identity_q610 \
  --output-metrics "$RUN_DIR/metrics.json" \
  --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' \
  --seeds 11,22,33 \
  --max-activation-mse 0 \
  --max-activation-max-ae 0 \
  --max-perplexity-delta 0 \
  --min-final-hidden-cosine 1 \
  --min-top1-agreement 1 \
  --identity-self-test > /dev/null

"$RESEARCH_ROOT/.tools/track-d-venv/bin/python" - "$RUN_DIR/metrics.json" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

metrics_path = Path(sys.argv[1])
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
assert metrics["status"] == "pass"
assert metrics["profile_name"] == "track_d_activation"
assert metrics["reference"]["kind"] == "identity_q610_self_test"
assert metrics["reference"]["research_use"] is False
assert metrics["model_config_sha256"]
assert metrics["exporter_sha256"]
assert metrics["verification"]["input_count"] == 131072
assert metrics["verification"]["unique_mode_inputs"] == 131072
assert metrics["verification"]["accuracy_stream_equal"] is True
assert metrics["verification"]["ii"] == 1
assert metrics["verification"]["back_to_back"] is True
assert metrics["verification"]["idle_input_cycles"] == 0
assert metrics["verification"]["valid_gaps"] == 0
assert metrics["verification"]["reset_clears_valid_out"] is True
assert metrics["torch_version"]
assert metrics["seeds"] == {"weights": 11, "tokens": 22, "torch": 33}
assert metrics["token_count"] == 14
for name in ("gelu", "silu"):
    table = metrics["tables"][name]
    assert table["input_count"] == 65536
    artifact = metrics_path.parent / table["artifact"]
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == table["sha256"]
    values = metrics["sensitivity"]["per_activation"][name]
    assert table["sha256"] == "697df5e3231fd569f25e5826e4aab08fe4526bb6730a7489aabeb4708e6efe5d"
    assert values["bitwise_identical"] is True
    assert values["final_hidden_state_sha256"] == values["reference_final_hidden_state_sha256"]
    assert values["logits_sha256"] == values["reference_logits_sha256"]
    assert values["activation_MSE"] == 0.0
    assert values["activation_MaxAE"] == 0.0
    assert values["perplexity_delta"] == 0.0
    assert values["top1_agreement"] == 1.0
    assert values["final_hidden_state_cosine_similarity"] == 1.0
gelu = metrics["sensitivity"]["per_activation"]["gelu"]
silu = metrics["sensitivity"]["per_activation"]["silu"]
assert gelu["final_hidden_state_sha256"] == silu["final_hidden_state_sha256"]
assert gelu["logits_sha256"] == silu["logits_sha256"]
print(json.dumps({
    "status": "pass",
    "profile": metrics["profile_name"],
    "reference": metrics["reference"]["kind"],
    "research_use": metrics["reference"]["research_use"],
    "bitwise_identical": all(values["bitwise_identical"] for values in (gelu, silu)),
    "tables": {name: values["sha256"] for name, values in metrics["tables"].items()},
    "sensitivity": metrics["sensitivity"]["aggregate"],
}, sort_keys=True))
PY
