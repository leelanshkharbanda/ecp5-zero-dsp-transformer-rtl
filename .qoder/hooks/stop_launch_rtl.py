#!/usr/bin/env python3
import os
import sys
from pathlib import Path

root = Path(os.environ.get("QODER_PROJECT_DIR", Path.cwd()))
state = root / ".qoder" / "state"
done = state / "exp_019_model_done.json"
launched = state / "exp_019_rtl_launched"

if done.exists() and not launched.exists():
    print(
        "The exp_019 bit-level model is complete. Read its five-line report and launch the fresh RTL implementation agent now. After the Agent tool accepts the launch, create .qoder/state/exp_019_rtl_launched.",
        file=sys.stderr,
    )
    sys.exit(2)

sys.exit(0)
