#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

payload = json.load(sys.stdin)
if payload.get("hook_event_name") != "SubagentStop":
    sys.exit(0)

message = payload.get("last_assistant_message", "")
if "id: exp_019_bit_model" not in message:
    sys.exit(0)

root = Path(os.environ.get("QODER_PROJECT_DIR", Path.cwd()))
state = root / ".qoder" / "state"
state.mkdir(parents=True, exist_ok=True)
signal = state / "exp_019_model_done.json"
temporary = state / "exp_019_model_done.json.tmp"
temporary.write_text(
    json.dumps(
        {
            "agent_id": payload.get("agent_id"),
            "agent_type": payload.get("agent_type"),
            "last_assistant_message": message,
        },
        indent=2,
    )
    + "\n"
)
temporary.replace(signal)
print(json.dumps({"suppressOutput": True}))
