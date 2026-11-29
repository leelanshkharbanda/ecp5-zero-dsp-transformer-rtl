#!/usr/bin/env python3
"""Build once and prove four deterministic exp_030 negative controls fail."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENT.parents[1]
BUILD = EXPERIMENT / "obj_dir_negative"
ARTIFACT = EXPERIMENT / "controls" / "negative_controls.json"
EXPECTED_OUTPUT_SHA256 = "79a5e0782e7628e4f286b301acee6ec428417798ed0faf22e10923850b155f8c"

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools" / "profiles"))
import multi_mode_q610 as behavioral


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir()
    verilator_dir = BUILD / "verilator"
    command = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "--build-jobs",
        "1",
        "--assert",
        "--top-module",
        "unified_gelu_silu_q610",
        "--prefix",
        "Vdut",
        "--Mdir",
        str(verilator_dir),
        "-CFLAGS",
        "-std=c++17 -O2",
        "-o",
        "dut_sim",
        str(EXPERIMENT / "rtl" / "unified_gelu_silu_q610.sv"),
        str(EXPERIMENT / "tb" / "tb_unified_gelu_silu_q610.cpp"),
    ]
    behavioral.run_eda(command, BUILD / "verilator.log", cwd=EXPERIMENT)
    binary = verilator_dir / "dut_sim"
    results = {}
    expected_rejections = {
        "ignored_mode": "simulation outputs ignore runtime mode selection",
        "gap": "stream valid-cycle evidence has gaps or extras",
        "reset": "stream reset evidence does not prove synchronous",
        "bit_exact_mismatch": "bit_exact_mismatch control retained the baseline hash",
    }
    for control in ("ignored_mode", "gap", "reset", "bit_exact_mismatch"):
        trace = BUILD / f"{control}.tsv"
        report = BUILD / f"{control}-stream.json"
        records = BUILD / f"{control}.i16"
        simulation = [str(binary), f"+stream_report={report}"]
        previous_control = os.environ.get("EXP030_NEGATIVE_CONTROL")
        previous_records = os.environ.get("EXP030_BIT_EXACT_RECORDS")
        os.environ["EXP030_NEGATIVE_CONTROL"] = control
        os.environ["EXP030_BIT_EXACT_RECORDS"] = str(records)
        try:
            behavioral.run_simulation(simulation, BUILD / f"{control}.log", trace, cwd=EXPERIMENT)
            inputs, modes, outputs, latencies = behavioral.parse_simulation(trace)
            if control == "ignored_mode":
                behavioral.validate_mode_dispatch(inputs, modes, outputs)
            elif control in {"gap", "reset"}:
                behavioral.parse_stream_report(report)
            else:
                artifact = np.fromfile(records, dtype="<i2").reshape(-1, 4)
                order = np.lexsort((artifact[:, 1], artifact[:, 0]))
                canonical = artifact[order, 2].astype("<i2")
                observed_hash = hashlib.sha256(canonical.tobytes()).hexdigest()
                if observed_hash == EXPECTED_OUTPUT_SHA256:
                    raise AssertionError("bit_exact_mismatch control retained the baseline hash")
                results[control] = {
                    "rejected": True,
                    "reason": "bit_exact_mismatch control changed the exhaustive output hash",
                    "observed_output_sha256": observed_hash,
                }
                continue
        except (RuntimeError, ValueError, AssertionError) as error:
            reason = str(error)
            if expected_rejections[control] not in reason:
                raise AssertionError(f"negative control {control} failed for the wrong reason: {reason}") from error
            results[control] = {"rejected": True, "reason": reason}
        else:
            raise AssertionError(f"negative control {control} unexpectedly passed")
        finally:
            if previous_control is None:
                os.environ.pop("EXP030_NEGATIVE_CONTROL", None)
            else:
                os.environ["EXP030_NEGATIVE_CONTROL"] = previous_control
            if previous_records is None:
                os.environ.pop("EXP030_BIT_EXACT_RECORDS", None)
            else:
                os.environ["EXP030_BIT_EXACT_RECORDS"] = previous_records
    artifact = {
        "schema_version": 1,
        "experiment": EXPERIMENT.name,
        "status": "pass",
        "controls": results,
        "verilator_builds": 1,
        "simulation_runs": 4,
        "eda_timeout_seconds": 60,
        "source_sha256": {
            "rtl/unified_gelu_silu_q610.sv": sha256(EXPERIMENT / "rtl" / "unified_gelu_silu_q610.sv"),
            "tb/tb_unified_gelu_silu_q610.cpp": sha256(EXPERIMENT / "tb" / "tb_unified_gelu_silu_q610.cpp"),
        },
    }
    temporary = ARTIFACT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(ARTIFACT)
    shutil.rmtree(BUILD)
    print("negative controls pass ignored_mode, gap, reset, bit_exact_mismatch rejected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
