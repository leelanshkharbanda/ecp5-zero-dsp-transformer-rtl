"""Generate a tiny trained checkpoint for tests only.

Usage: make_fixture_checkpoint.py OUTPUT.pt
The resulting artifact is research_use=false and never supports a research claim.
"""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.profiles import track_d_activation_v2 as track_d


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_fixture_checkpoint.py OUTPUT.pt")
    output = Path(sys.argv[1]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    identity = np.arange(-32768, 32768, dtype=np.int16)
    tables = {}
    for name in ("gelu", "silu"):
        path = output.with_suffix(f".{name}.i2")
        path.write_bytes(identity.astype("<i2").tobytes())
        tables[name] = str(path)
    config = {
        "vocab_size": 16,
        "d_model": 8,
        "n_layers": 1,
        "n_heads": 2,
        "d_ff": 16,
        "seq_len": 4,
        "batch_size": 2,
    }
    report = track_d.run_torch_worker(
        {
            "model_config": config,
            "seeds": {"weights": 11, "tokens": 22, "torch": 33},
            "tables": tables,
            "identity": False,
            "checkpoint": None,
            "checkpoint_output": str(output),
            "training_steps": 2,
            "test_only": True,
        },
        output.parent / "fixture-worker",
    )
    if report["checkpoint"]["research_use"]:
        raise SystemExit("fixture checkpoint must remain research_use=false")
    print(report["checkpoint"]["sha256"])


if __name__ == "__main__":
    main()
