#!/usr/bin/env python3
"""Audit exp_030 floor, bit-exactness, streaming, resources, timing, and cleanup."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys

import numpy as np


sys.dont_write_bytecode = True

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
BASELINE = ROOT / "experiments" / "exp_023_unified_gelu_silu_q610"
TIMING_BASELINE = ROOT / "experiments" / "exp_025_unified_gelu_silu_q610_timing_audit"
PROFILE = ROOT / "tools" / "profiles" / "multi_mode_q610_stream.py"
BEHAVIORAL_PROFILE = ROOT / "tools" / "profiles" / "multi_mode_q610.py"
RTL_RELATIVE = Path("rtl/unified_gelu_silu_q610.sv")
TB_RELATIVE = Path("tb/tb_unified_gelu_silu_q610.cpp")
RECORDS = EXPERIMENT / "controls" / "accuracy_records.i16"
BIT_EXACT = EXPERIMENT / "bit_exact.json"
MODEL_CONTROL = EXPERIMENT / "model_control.json"
BUILD = EXPERIMENT / "obj_dir_audit"
TIMEOUT_SECONDS = 60
TOP = "unified_gelu_silu_q610"

HASHES = {
    "profile": "3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49",
    "behavioral_profile": "b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef",
    "baseline_rtl": "6aa02430131a08b120c6c4daf8dc08a7737509ff0b4bd3a0fa46baa97cb99116",
    "baseline_testbench": "abad78c9408678bc267f0c14cb969c731fcd061eefbf35cce1e7712c526a2567",
    "baseline_reference": "7c8dcad1b167804200ae0c6c80ca165d343ef9760a2aba8e3391bc98a8f9310e",
    "model_control": "9ed10f055ecbb6bf6ebc5195b59aeb38d8f7ef9259ad1b6c4b992af4db5c407e",
    "baseline_outputs": "79a5e0782e7628e4f286b301acee6ec428417798ed0faf22e10923850b155f8c",
    "recovered_rtl": "2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7",
    "candidate_testbench": "57602989e564fc77d693ac008cb77a23161f3cac197305db70cee5fc706ecd92",
}

CONTRACT = {
    "experiment": EXPERIMENT.name,
    "top": TOP,
    "encoding": "signed Q6.10",
    "scale": 1024.0,
    "accuracy_per_mode": 65536,
    "stream_records": 131072,
    "mode_0": "gelu",
    "mode_1": "silu",
    "ii": 1,
    "target": {
        "device": "ECP5-25K",
        "package": "CABGA381",
        "frequency_mhz": 100.0,
        "seeds": [1, 2, 3],
        "min_fmax_mhz": None,
    },
}

GATES = {
    "aggregate": {
        "active_MSE": 1.173643018944515e-06,
        "full_MSE": 4.207454387702731e-07,
        "active_max_abs_error": 0.0044251087806624345,
        "full_max_abs_error": 0.0044251087806624345,
        "active_DWMSE": 2.031681253174662e-06,
    },
    "per_mode": {
        "gelu": {
            "active_MSE": 5.643250445141283e-07,
            "full_MSE": 1.41089872045349e-07,
            "active_max_abs_error": 0.004028964062792,
            "full_max_abs_error": 0.004028964062792,
            "active_DWMSE": 1.4614000705802626e-06,
        },
        "silu": {
            "active_MSE": 1.173643018944515e-06,
            "full_MSE": 4.207454387702731e-07,
            "active_max_abs_error": 0.0044251087806624345,
            "full_max_abs_error": 0.0044251087806624345,
            "active_DWMSE": 2.031681253174662e-06,
        },
    },
    "resources": {
        "LUT_exclusive_max": 231,
        "FF_max": 70,
        "DSP": 0,
        "EBR": 0,
        "latency": 2,
        "median_fmax_min": 75.0,
        "stretch_fmax": 95.0,
        "rescue_max_abs_error": 0.0045,
    },
}

ACCURACY_FIELDS = {
    "vectors",
    "active_vectors",
    "active_MSE",
    "full_MSE",
    "active_max_abs_error",
    "full_max_abs_error",
    "active_DWMSE",
    "dwmse_sigma",
}
RESET_FIELDS = {
    "active_low",
    "synchronous",
    "valid_before_assertion",
    "valid_out_low_after_assertion",
    "valid_out_low_after_release",
    "cleared_inflight_valid",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def expect_equal(actual, expected, context: str) -> None:
    require(actual == expected, f"{context}: expected {expected!r}, received {actual!r}")


def require_number(value, context: str) -> float:
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{context} must be numeric",
    )
    require(math.isfinite(value), f"{context} must be finite")
    return float(value)


def require_digest(value, context: str) -> None:
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        f"{context} must be a lowercase SHA-256 digest",
    )


def validate_negative_controls() -> dict:
    path = EXPERIMENT / "controls" / "negative_controls.json"
    require(path.is_file(), "negative_controls.json is missing")
    require(path.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"]), "negative controls predate RUN_STARTED_NS")
    artifact = json.loads(path.read_text(encoding="utf-8"))
    expect_equal(artifact["schema_version"], 1, "negative control schema")
    expect_equal(artifact["experiment"], EXPERIMENT.name, "negative control experiment")
    expect_equal(artifact["status"], "pass", "negative control status")
    expect_equal(set(artifact["controls"]), {"ignored_mode", "gap", "reset", "bit_exact_mismatch"}, "negative control set")
    for name, result in artifact["controls"].items():
        expect_equal(result["rejected"], True, f"negative control {name}")
        require(bool(result["reason"]), f"negative control {name} has no rejection reason")
    expect_equal(artifact["verilator_builds"], 1, "negative control Verilator builds")
    expect_equal(artifact["simulation_runs"], 4, "negative control simulation runs")
    expect_equal(artifact["eda_timeout_seconds"], 60, "negative control EDA timeout")
    expect_equal(
        artifact["source_sha256"],
        {
            "rtl/unified_gelu_silu_q610.sv": HASHES["recovered_rtl"],
            "tb/tb_unified_gelu_silu_q610.cpp": HASHES["candidate_testbench"],
        },
        "negative control source hashes",
    )
    return artifact


def validate_floor_artifact() -> dict:
    require(sha256(MODEL_CONTROL) == HASHES["model_control"], "model_control.json SHA-256 changed")
    artifact = json.loads(MODEL_CONTROL.read_text(encoding="utf-8"))
    expect_equal(artifact["status"], "pass", "floor status")
    expect_equal(artifact["baseline_model"]["output_sha256"], HASHES["baseline_outputs"], "floor baseline output hash")
    expect_equal(artifact["input_sha256"], "feaa48d03c8da471dc3dc764e605a2fb0546826c6175e283de86720607be5723", "floor input hash")
    expect_equal(
        artifact["ground_truth_fp64_sha256"],
        "0d1b1679a5d02e0bfb3f2f7c82d179540b9722008f45bc8e9501c0ed1c1737a0",
        "floor truth hash",
    )
    expect_equal(
        artifact["rounded_floor_output_sha256"],
        "694d8288120e7d4cfd0c226a0799ee61dab95f87e26c38f646b04becfb403c3f",
        "floor output hash",
    )
    for scope, checks in artifact["floor_gates"].items():
        for metric, check in checks.items():
            expect_equal(check["pass"], True, f"floor {scope}.{metric}")
            require(check["headroom"] > 0.0, f"floor {scope}.{metric} has no headroom")
            require(check["observed"] <= check["limit"], f"floor {scope}.{metric} exceeds limit")
    for name in ("passthrough", "latency_only"):
        control = artifact["negative_controls"][name]
        expect_equal(control["rejected"], True, f"negative control {name}")
        require(control["mismatches_vs_exp023"] > 0, f"negative control {name} is bit-exact")
    return artifact


def validate_hashes_and_sources(metrics: dict) -> dict:
    expect_equal(metrics["profile_name"], "multi_mode_q610_stream", "profile_name")
    expect_equal(metrics["oracle_sha256"], HASHES["profile"], "oracle_sha256")
    expect_equal(sha256(PROFILE), HASHES["profile"], "profile file SHA-256")
    expect_equal(
        metrics["behavioral_contract"],
        {"profile_name": "multi_mode_q610", "sha256": HASHES["behavioral_profile"]},
        "behavioral_contract",
    )
    expect_equal(sha256(BEHAVIORAL_PROFILE), HASHES["behavioral_profile"], "behavioral profile SHA-256")
    expect_equal(sha256(BASELINE / RTL_RELATIVE), HASHES["baseline_rtl"], "exp_023 RTL SHA-256")
    expect_equal(sha256(BASELINE / TB_RELATIVE), HASHES["baseline_testbench"], "exp_023 TB SHA-256")
    expect_equal(sha256(BASELINE / "reference.py"), HASHES["baseline_reference"], "exp_023 reference SHA-256")
    expect_equal(sha256(EXPERIMENT / "reference.py"), HASHES["baseline_reference"], "copied reference SHA-256")

    expected_sources = {
        RTL_RELATIVE.as_posix(): HASHES["recovered_rtl"],
        TB_RELATIVE.as_posix(): HASHES["candidate_testbench"],
    }
    expect_equal(metrics["source_sha256"], expected_sources, "source_sha256")
    for relative, expected_hash in expected_sources.items():
        copied = EXPERIMENT / relative
        require(copied.is_file(), f"missing candidate source {relative}")
        expect_equal(sha256(copied), expected_hash, f"{relative} SHA-256")
    expect_equal(
        sorted(path.relative_to(EXPERIMENT).as_posix() for path in (EXPERIMENT / "rtl").glob("*") if path.is_file()),
        [RTL_RELATIVE.as_posix()],
        "RTL file set",
    )
    expect_equal(
        sorted(path.relative_to(EXPERIMENT).as_posix() for path in (EXPERIMENT / "tb").glob("*") if path.is_file()),
        [TB_RELATIVE.as_posix()],
        "testbench file set",
    )
    require(
        (EXPERIMENT / RTL_RELATIVE).read_bytes() != (BASELINE / RTL_RELATIVE).read_bytes(),
        "candidate RTL is unchanged from exp_023",
    )
    return {relative: expected_sources[relative] for relative in sorted(expected_sources)}


def validate_contract(metrics: dict) -> None:
    expect_equal(metrics["schema_version"], 1, "schema_version")
    expect_equal(metrics["experiment"], CONTRACT["experiment"], "experiment")
    expect_equal(metrics["top"], CONTRACT["top"], "top")
    expect_equal(metrics["status"], "pass", "status")
    timestamp = datetime.strptime(metrics["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    started_ns = int(os.environ["RUN_STARTED_NS"])
    require(timestamp.timestamp() >= started_ns // 1_000_000_000, "metrics timestamp predates RUN_STARTED_NS")
    expect_equal(metrics["target"], CONTRACT["target"], "target")
    expect_equal(
        metrics["input"],
        {
            "encoding": CONTRACT["encoding"],
            "width": 16,
            "scale": CONTRACT["scale"],
            "vectors": CONTRACT["accuracy_per_mode"],
            "total_vectors": CONTRACT["stream_records"],
            "exhaustive_per_mode": True,
            "modes": {"0": CONTRACT["mode_0"], "1": CONTRACT["mode_1"]},
            "active_range": [-8.0, 8.0],
            "active_vectors_per_mode": {"gelu": 16385, "silu": 16385},
        },
        "input",
    )
    expect_equal(
        metrics["reference"],
        {
            "kind": "builtin_fp64_activation_reference",
            "research_use": True,
            "mode_0": "GELU(x)=x*Phi(x)",
            "mode_1": "SiLU(x)=x*sigmoid(x)",
        },
        "reference",
    )

    verification = metrics["verification"]
    expected_fixed = {
        "simulation_returncode": 0,
        "accuracy_records": CONTRACT["stream_records"],
        "accuracy_records_per_mode": {"gelu": 65536, "silu": 65536},
        "unique_mode_inputs": CONTRACT["stream_records"],
        "stream_vectors": CONTRACT["stream_records"],
        "stream_records_per_mode": {"gelu": 65536, "silu": 65536},
        "mixed_mode": True,
        "interleaved": True,
        "accuracy_stream_equal": True,
        "ii": CONTRACT["ii"],
        "back_to_back": True,
        "input_interval_cycles": 1,
        "idle_input_cycles": 0,
        "valid_gaps": 0,
        "reset_clears_valid_out": True,
        "mode_dispatch_differs": True,
        "mode_switch_count": 131071,
        "regime_coverage": {
            "near_zero": {"gelu": 5, "silu": 5},
            "tail": {"gelu": 2, "silu": 2},
            "outlier": {"gelu": 4, "silu": 4},
        },
        "stream_first_accept_cycle": 0,
        "stream_last_accept_cycle": 131071,
    }
    for key, expected in expected_fixed.items():
        expect_equal(verification[key], expected, f"verification.{key}")
    require(verification["unique_outputs"] > 1, "verification.unique_outputs must prove a live datapath")
    for key in ("output_min_raw", "output_max_raw"):
        require(
            isinstance(verification[key], int) and not isinstance(verification[key], bool),
            f"verification.{key} must be an integer",
        )
    require(-32768 <= verification["output_min_raw"] <= verification["output_max_raw"] <= 32767, "output raw range is invalid")
    expect_equal(verification["reset_evidence"], {key: True for key in RESET_FIELDS}, "verification.reset_evidence")
    require_digest(verification["stream_report_sha256"], "verification.stream_report_sha256")


def validate_accuracy(metrics: dict) -> None:
    accuracy = metrics["accuracy"]
    expect_equal(set(accuracy), {"aggregate", "per_mode"}, "accuracy scopes")
    expect_equal(set(accuracy["per_mode"]), {"gelu", "silu"}, "accuracy per_mode scopes")
    scopes = {"aggregate": accuracy["aggregate"], **accuracy["per_mode"]}
    for scope, values in scopes.items():
        expect_equal(set(values), ACCURACY_FIELDS, f"accuracy.{scope} fields")
        expected_vectors = 131072 if scope == "aggregate" else 65536
        expected_active = 32770 if scope == "aggregate" else 16385
        expect_equal(values["vectors"], expected_vectors, f"accuracy.{scope}.vectors")
        expect_equal(values["active_vectors"], expected_active, f"accuracy.{scope}.active_vectors")
        expect_equal(values["dwmse_sigma"], 1.5, f"accuracy.{scope}.dwmse_sigma")
        limits = GATES["aggregate"] if scope == "aggregate" else GATES["per_mode"][scope]
        for metric, limit in limits.items():
            value = require_number(values[metric], f"accuracy.{scope}.{metric}")
            require(value >= 0.0, f"accuracy.{scope}.{metric} must be nonnegative")
            require(value <= limit, f"accuracy.{scope}.{metric}={value} exceeds fixed limit {limit}")
        require(
            max(values["active_max_abs_error"], values["full_max_abs_error"]) <= GATES["resources"]["rescue_max_abs_error"],
            f"accuracy.{scope} exceeds rescue MaxAE",
        )

    for metric in ("active_max_abs_error", "full_max_abs_error"):
        worst_mode = max(accuracy["per_mode"][mode][metric] for mode in ("gelu", "silu"))
        expect_equal(accuracy["aggregate"][metric], worst_mode, f"accuracy.aggregate.{metric}")
    for metric in ("active_MSE", "full_MSE", "active_DWMSE"):
        per_mode = [accuracy["per_mode"][mode][metric] for mode in ("gelu", "silu")]
        require(min(per_mode) <= accuracy["aggregate"][metric] <= max(per_mode), f"accuracy.aggregate.{metric} is outside its per-mode range")


def validate_resources(metrics: dict) -> None:
    gates = GATES["resources"]
    for key in ("LUT", "FF", "DSP", "latency", "latency_cycles_min", "latency_cycles_max"):
        require(
            isinstance(metrics[key], int) and not isinstance(metrics[key], bool),
            f"{key} must be an integer",
        )
    require(metrics["LUT"] < gates["LUT_exclusive_max"], f"LUT={metrics['LUT']} violates strict <{gates['LUT_exclusive_max']} gate")
    require(metrics["FF"] <= gates["FF_max"], f"FF={metrics['FF']} exceeds {gates['FF_max']}")
    expect_equal(metrics["DSP"], gates["DSP"], "DSP")
    expect_equal(metrics["latency"], gates["latency"], "latency")
    expect_equal(metrics["latency_cycles_min"], gates["latency"], "latency_cycles_min")
    expect_equal(metrics["latency_cycles_max"], gates["latency"], "latency_cycles_max")


def expected_commands() -> dict:
    build = EXPERIMENT / "obj_dir"
    verilator = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "--build-jobs",
        "1",
        "--assert",
        "--top-module",
        CONTRACT["top"],
        "--prefix",
        "Vdut",
        "--Mdir",
        str(build / "verilator"),
        "-CFLAGS",
        "-std=c++17 -O2",
        "-o",
        "dut_sim",
        str(EXPERIMENT / RTL_RELATIVE),
        str(EXPERIMENT / TB_RELATIVE),
    ]
    nextpnr = {}
    for seed in CONTRACT["target"]["seeds"]:
        nextpnr[str(seed)] = [
            "nextpnr-ecp5",
            "--25k",
            "--package",
            "CABGA381",
            "--json",
            str(build / "synth.json"),
            "--textcfg",
            str(build / f"seed-{seed}.config"),
            "--report",
            str(build / f"nextpnr-seed-{seed}-report.json"),
            "--freq",
            "100.0",
            "--timing-allow-fail",
            "--seed",
            str(seed),
            "--lpf-allow-unconstrained",
        ]
    return {
        "verilator": verilator,
        "simulation": [
            str(build / "verilator" / "dut_sim"),
            f"+stream_report={build / 'stream-report.json'}",
        ],
        "yosys": ["yosys", "-s", str(build / "synth.ys")],
        "nextpnr-ecp5": nextpnr,
    }


def validate_timing_reuse_and_commands(metrics: dict) -> None:
    timing = metrics["timing"]
    expect_equal(set(timing), {"unit", "results", "median", "min", "max", "spread"}, "timing fields")
    expect_equal(timing["unit"], "MHz", "timing.unit")
    expect_equal(len(timing["results"]), 3, "timing result count")
    expect_equal([result["seed"] for result in timing["results"]], [1, 2, 3], "timing seeds")
    for result in timing["results"]:
        expect_equal(set(result), {"seed", "Fmax"}, "timing result fields")
        require_number(result["Fmax"], f"timing seed {result['seed']} Fmax")
        require(result["Fmax"] > 0.0, f"timing seed {result['seed']} Fmax must be positive")
    values = [result["Fmax"] for result in timing["results"]]
    expect_equal(timing["median"], statistics.median(values), "timing.median")
    expect_equal(timing["min"], min(values), "timing.min")
    expect_equal(timing["max"], max(values), "timing.max")
    expect_equal(timing["spread"], max(values) - min(values), "timing.spread")
    expect_equal(metrics["Fmax"], timing["median"], "top-level Fmax")
    require(timing["median"] >= GATES["resources"]["median_fmax_min"], "median Fmax is below 75.0 MHz hard floor")

    expected_reuse = {
        "verilator_builds": 1,
        "simulation_runs": 1,
        "synthesis_runs": 1,
        "route_runs": 3,
        "simulation_trace_sha256": metrics["reuse"]["simulation_trace_sha256"],
        "synth_netlist_sha256": metrics["reuse"]["synth_netlist_sha256"],
    }
    expect_equal(metrics["reuse"], expected_reuse, "reuse counts")
    require_digest(metrics["reuse"]["simulation_trace_sha256"], "reuse.simulation_trace_sha256")
    require_digest(metrics["reuse"]["synth_netlist_sha256"], "reuse.synth_netlist_sha256")

    expect_equal(set(metrics["routing_evidence"]), {"1", "2", "3"}, "routing_evidence seeds")
    for seed in (1, 2, 3):
        evidence = metrics["routing_evidence"][str(seed)]
        expect_equal(set(evidence), {"report_sha256", "log_sha256", "textcfg_sha256"}, f"routing_evidence[{seed}] fields")
        for key, value in evidence.items():
            require_digest(value, f"routing_evidence[{seed}].{key}")

    commands = metrics["commands"]
    expect_equal(set(commands), {"verilator", "simulation", "yosys", "nextpnr-ecp5"}, "command fields")
    expected = expected_commands()
    for key in ("verilator", "simulation", "yosys"):
        expect_equal(shlex.split(commands[key]), expected[key], f"commands.{key}")
    expect_equal(set(commands["nextpnr-ecp5"]), {"1", "2", "3"}, "nextpnr command seeds")
    for seed in (1, 2, 3):
        key = str(seed)
        tokens = shlex.split(commands["nextpnr-ecp5"][key])
        expect_equal(tokens, expected["nextpnr-ecp5"][key], f"commands.nextpnr-ecp5[{key}]")
        require("--min-fmax" not in tokens, f"nextpnr seed {seed} declares --min-fmax")

    expect_equal(set(metrics["tool_versions"]), {"verilator", "yosys", "nextpnr-ecp5"}, "tool version fields")
    for tool, marker in (("verilator", "Verilator"), ("yosys", "Yosys"), ("nextpnr-ecp5", "nextpnr-ecp5")):
        value = metrics["tool_versions"][tool]
        require(isinstance(value, str) and marker in value, f"tool_versions.{tool} is missing its version marker")
    expect_equal(metrics["eda_timeout_seconds"], 60, "eda_timeout_seconds")


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_bit_exact() -> dict:
    started_ns = int(os.environ["RUN_STARTED_NS"])
    require(RECORDS.is_file(), "independent accuracy_records.i16 artifact is missing")
    require(RECORDS.stat().st_mtime_ns >= started_ns, "accuracy_records.i16 predates RUN_STARTED_NS")
    require(RECORDS.stat().st_size == 131072 * 4 * 2, "accuracy_records.i16 has the wrong byte count")
    records = np.fromfile(RECORDS, dtype="<i2").reshape(-1, 4)
    modes = records[:, 0].astype(np.int64)
    inputs = records[:, 1].astype(np.int64)
    outputs = records[:, 2].astype(np.int64)
    latencies = records[:, 3].astype(np.int64)
    require(set(int(mode) for mode in np.unique(modes)) == {0, 1}, "record artifact must contain both modes")
    require(np.all((inputs >= -32768) & (inputs <= 32767)), "record artifact input is outside int16")
    require(np.all((outputs >= -32768) & (outputs <= 32767)), "record artifact output is outside int16")
    require(np.all(latencies == 2), "record artifact latency is not exactly 2")
    keys = np.column_stack((modes, inputs))
    require(np.unique(keys, axis=0).shape[0] == 131072, "record artifact has duplicate mode/input keys")
    for mode in (0, 1):
        observed = np.sort(inputs[modes == mode])
        require(np.array_equal(observed, np.arange(-32768, 32768, dtype=np.int64)), f"mode {mode} is not exhaustive")

    order = np.lexsort((inputs, modes))
    canonical_outputs = outputs[order]
    codes = np.arange(-32768, 32768, dtype=np.int64)
    baseline_inputs = np.concatenate((codes, codes))
    baseline_modes = np.concatenate((np.zeros(65536, dtype=np.int64), np.ones(65536, dtype=np.int64)))
    spec_path = EXPERIMENT / "reference.py"
    spec = importlib.util.spec_from_file_location("exp030_audit_reference", spec_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    expected = module.rtl_model(baseline_inputs, baseline_modes)
    mismatches = np.flatnonzero(canonical_outputs != expected)
    candidate_hash = hashlib.sha256(canonical_outputs.astype("<i2").tobytes()).hexdigest()
    baseline_hash = hashlib.sha256(expected.astype("<i2").tobytes()).hexdigest()
    require(baseline_hash == HASHES["baseline_outputs"], "audit baseline output hash changed")
    first_mismatch = None
    if mismatches.size:
        index = int(mismatches[0])
        first_mismatch = {
            "mode": int(baseline_modes[index]),
            "input": int(baseline_inputs[index]),
            "expected": int(expected[index]),
            "observed": int(canonical_outputs[index]),
        }
    artifact = {
        "schema_version": 1,
        "experiment": EXPERIMENT.name,
        "status": "pass" if mismatches.size == 0 else "fail",
        "records": 131072,
        "per_mode": {"gelu": 65536, "silu": 65536},
        "record_encoding": "little-endian int16 columns mode,input,output,latency",
        "record_artifact_sha256": sha256(RECORDS),
        "candidate_output_sha256": candidate_hash,
        "baseline_output_sha256": baseline_hash,
        "gelu_output_sha256": hashlib.sha256(canonical_outputs[:65536].astype("<i2").tobytes()).hexdigest(),
        "silu_output_sha256": hashlib.sha256(canonical_outputs[65536:].astype("<i2").tobytes()).hexdigest(),
        "mismatches": int(mismatches.size),
        "first_mismatch": first_mismatch,
        "latency": 2,
        "run_started_ns": started_ns,
        "artifact_mtime_ns": RECORDS.stat().st_mtime_ns,
    }
    write_json(BIT_EXACT, artifact)
    require(mismatches.size == 0, f"candidate is not bit-exact to exp_023: {artifact['mismatches']} mismatches")
    return artifact


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def always_ff_blocks(text: str) -> list[dict]:
    blocks = []
    pattern = re.compile(r"\balways_ff\s*@\s*\(([^)]*)\)\s*begin\b")
    for match in pattern.finditer(text):
        depth = 1
        cursor = match.end()
        token = re.compile(r"\b(begin|end)\b")
        while cursor < len(text):
            found = token.search(text, cursor)
            if found is None:
                raise ValueError("unbalanced always_ff begin/end block")
            depth += 1 if found.group(1) == "begin" else -1
            cursor = found.end()
            if depth == 0:
                blocks.append({"sensitivity": match.group(1), "body": text[match.end():found.start()], "start": match.start(), "end": cursor})
                break
    return blocks


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def validate_architecture() -> dict:
    baseline_text = strip_comments((BASELINE / RTL_RELATIVE).read_text(encoding="utf-8"))
    candidate_text = strip_comments((EXPERIMENT / RTL_RELATIVE).read_text(encoding="utf-8"))
    expect_equal(sha256(EXPERIMENT / RTL_RELATIVE), HASHES["recovered_rtl"], "recovered exp_026 RTL SHA-256")
    baseline_blocks = always_ff_blocks(baseline_text)
    candidate_blocks = always_ff_blocks(candidate_text)
    expect_equal(len(baseline_blocks), 1, "exp_023 always_ff block count")
    expect_equal(len(candidate_blocks), 1, "recovered exp_026 always_ff block count")
    block = candidate_blocks[0]
    expect_equal(normalize(block["sensitivity"]), "posedge clk", "candidate always_ff sensitivity")
    require(re.search(r"\bif\s*\(\s*!\s*rst_n\s*\)", block["body"]) is not None, "candidate lacks synchronous active-low reset")

    interior_signals = [
        "value_stage2",
        "delta_stage2",
        "fraction_stage2",
        "magnitude_stage2",
        "negative_stage2",
        "tail_stage2",
        "valid_stage2",
    ]
    for signal in interior_signals:
        require(
            re.search(rf"\b{signal}\s*<=", block["body"]) is not None,
            f"interior register {signal} is missing",
        )
    require(re.search(r"\bvalue_stage2\s*<=\s*value_comb\s*;", block["body"]) is not None, "value ROM output is not registered")
    require(re.search(r"\bdelta_stage2\s*<=\s*delta_comb\s*;", block["body"]) is not None, "delta ROM output is not registered")
    require(re.search(r"\bvalid_stage2\s*<=\s*valid_stage1\s*;", block["body"]) is not None, "interior valid is not aligned")
    require(re.search(r"\bvalid_out\s*<=\s*valid_stage2\s*;", block["body"]) is not None, "output valid is not aligned to Stage2")
    require(re.search(r"\by\s*<=\s*result_comb\s*;", block["body"]) is not None, "output data is not registered from Stage2 result")
    for signal in ("valid_stage1", "valid_stage2", "valid_out"):
        require(
            re.search(rf"\b{signal}\s*<=\s*1'b0\s*;", block["body"]) is not None,
            f"{signal} is not synchronously reset",
        )

    rom_pattern = re.compile(r"\b(?:gelu|silu)_(?:value|delta)_rom\s*\[[^\]]+\]\s*=\s*[^;]+;")
    baseline_rom = rom_pattern.findall(baseline_text)
    candidate_rom = rom_pattern.findall(candidate_text)
    expect_equal(len(baseline_rom), 192, "exp_023 ROM literal count")
    expect_equal(candidate_rom, baseline_rom, "ROM literal contents or ordering changed")
    rom_hash = hashlib.sha256("\n".join(baseline_rom).encode("utf-8")).hexdigest()

    operator_text = re.sub(r"`timescale\s+[^;]+;", "", candidate_text)
    operator_text = re.sub(r"\(\*.*?\*\)", "", operator_text, flags=re.DOTALL)
    require(not re.search(r"(?<![<>=!])/(?![/*])", operator_text), "candidate RTL contains a division operator")
    require(not re.search(r"(?<![<>=!])\*(?![/*])", operator_text), "candidate RTL contains a multiplication operator")
    return {
        "recovered_exp026_rtl_sha256": HASHES["recovered_rtl"],
        "recovered_exp026_rtl_byte_identical": True,
        "baseline_always_ff_blocks": len(baseline_blocks),
        "candidate_always_ff_blocks": len(candidate_blocks),
        "interior_register_stages": 1,
        "interior_registered_signals": interior_signals,
        "registered_selected_rom_outputs": ["value_comb", "delta_comb"],
        "stage2_output_assignments": ["y <= result_comb", "valid_out <= valid_stage2"],
        "rom_literal_count": len(candidate_rom),
        "rom_literal_sha256": rom_hash,
        "rtl_multiplication_operator": False,
        "rtl_division_operator": False,
    }


def run(command: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        result = subprocess.run(command, cwd=EXPERIMENT, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{Path(command[0]).name} exited {result.returncode}; see {log_path}")


def premap_cell_counts(log_path: Path) -> dict[str, int]:
    text = log_path.read_text(encoding="utf-8")
    markers = list(re.finditer(r"^[ \t]*(?:\d+(?:\.\d+)*\.[ \t]+)?Printing statistics\.[ \t]*$", text, flags=re.MULTILINE))
    require(markers, f"no pre-mapping statistics in {log_path}")
    section_start = markers[0].end()
    next_pass = re.search(r"^[ \t]*\d+(?:\.\d+)*\. Executing", text[section_start:], flags=re.MULTILINE)
    end = section_start + next_pass.start() if next_pass else len(text)
    counts = {}
    for match in re.finditer(r"^[ \t]*(\d+)[ \t]+(\$[A-Za-z0-9_]+)[ \t]*$", text[section_start:end], re.MULTILINE):
        counts[match.group(2)] = int(match.group(1))
    require(counts, f"no pre-mapping cell counts in {log_path}")
    return counts


def mapped_resources(log_path: Path) -> dict[str, int]:
    text = log_path.read_text(encoding="utf-8")
    markers = list(re.finditer(r"^[ \t]*(?:\d+(?:\.\d+)*\.[ \t]+)?Printing statistics\.[ \t]*$", text, flags=re.MULTILINE))
    if markers:
        text = text[markers[-1].end():]
    counts = {"LUT4": 0, "TRELLIS_COMB": 0, "TRELLIS_FF": 0, "MULT18X18D": 0}
    for match in re.finditer(r"^[ \t]*(\d+)[ \t]+(LUT4|TRELLIS_COMB|TRELLIS_FF|MULT18X18D)[ \t]*$", text, flags=re.MULTILINE):
        counts[match.group(2)] = int(match.group(1))
    require(any(counts.values()), f"no mapped resource counts in {log_path}")
    return {
        "LUT4": counts["LUT4"],
        "TRELLIS_COMB": counts["TRELLIS_COMB"],
        "LUT": counts["LUT4"] + counts["TRELLIS_COMB"],
        "FF": counts["TRELLIS_FF"],
        "DSP": counts["MULT18X18D"],
    }


def summarize_path(path: dict) -> dict:
    elements = [element for element in path.get("path", []) if isinstance(element, dict)]
    return {
        "from": path.get("from"),
        "to": path.get("to"),
        "delay_ns": float(sum(float(element.get("delay", 0.0)) for element in elements)),
        "start_cell": elements[0].get("from", {}).get("cell") if elements else None,
        "end_cell": elements[-1].get("to", {}).get("cell") if elements else None,
    }


def independent_map(metrics: dict) -> dict:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir()
    synth_json = BUILD / "synth.json"
    synth_script = BUILD / "synth.ys"
    synth_script.write_text(
        f"read_verilog -sv {json.dumps(str(EXPERIMENT / RTL_RELATIVE))}\n"
        f"hierarchy -check -top {TOP}\n"
        "proc\n"
        "opt\n"
        "stat\n"
        "select -assert-none t:$mul\n"
        "select -assert-none t:$div\n"
        f"synth_ecp5 -top {TOP} -json {json.dumps(str(synth_json))}\n"
        "stat\n"
        "check -assert\n",
        encoding="utf-8",
    )
    yosys_command = ["yosys", "-s", str(synth_script)]
    run(yosys_command, BUILD / "yosys.log")
    premap = premap_cell_counts(BUILD / "yosys.log")
    resources = mapped_resources(BUILD / "yosys.log")
    netlist = json.loads(synth_json.read_text(encoding="utf-8"))
    netlist_cells = Counter(cell["type"] for cell in netlist["modules"][TOP]["cells"].values())
    require(netlist_cells["DP16KD"] == 0, "independent map inferred a DP16KD EBR")
    require(netlist_cells["MULT18X18D"] == 0, "independent map inferred a DSP")
    require(premap.get("$mul", 0) == 0 and premap.get("$div", 0) == 0, "pre-mapping multiplier or divider remains")
    expect_equal(resources["LUT"], metrics["LUT"], "independent LUT")
    expect_equal(resources["FF"], metrics["FF"], "independent FF")
    expect_equal(resources["DSP"], metrics["DSP"], "independent DSP")

    report_path = BUILD / "nextpnr-report.json"
    textcfg = BUILD / "audit.config"
    nextpnr_command = [
        "nextpnr-ecp5",
        "--25k",
        "--package",
        "CABGA381",
        "--json",
        str(synth_json),
        "--textcfg",
        str(textcfg),
        "--report",
        str(report_path),
        "--freq",
        "100.0",
        "--timing-allow-fail",
        "--seed",
        "1",
        "--lpf-allow-unconstrained",
    ]
    run(nextpnr_command, BUILD / "nextpnr.log")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    achieved = [
        float(clock["achieved"])
        for clock in report.get("fmax", {}).values()
        if isinstance(clock, dict) and isinstance(clock.get("achieved"), (int, float))
    ]
    require(achieved, "audit route has no achieved frequency")
    fmax = min(achieved)
    seed1 = next(result["Fmax"] for result in metrics["timing"]["results"] if result["seed"] == 1)
    expect_equal(fmax, seed1, "independent seed-1 Fmax")
    return {
        "premap_multiplier_cells": premap.get("$mul", 0),
        "premap_divider_cells": premap.get("$div", 0),
        "premap_assertions": ["select -assert-none t:$mul", "select -assert-none t:$div"],
        "premap_cell_counts": premap,
        "premap_memory_cells": sum(count for name, count in premap.items() if name.startswith("$mem")),
        **resources,
        "EBR": netlist_cells["DP16KD"],
        "Fmax": fmax,
        "netlist_cell_counts": dict(sorted(netlist_cells.items())),
        "netlist_sha256": sha256(synth_json),
        "routing_report_sha256": sha256(report_path),
        "critical_paths": [summarize_path(path) for path in report.get("critical_paths", []) if isinstance(path, dict)],
        "commands": {"yosys": shlex.join(yosys_command), "nextpnr-ecp5": shlex.join(nextpnr_command)},
        "eda_timeout_seconds": TIMEOUT_SECONDS,
    }


def validate_freshness_and_cleanup(metrics_path: Path) -> None:
    started_ns = int(os.environ["RUN_STARTED_NS"])
    require(metrics_path.stat().st_mtime_ns >= started_ns, "metrics.json mtime predates RUN_STARTED_NS")
    require(not metrics_path.with_suffix(".json.tmp").exists(), "stale metrics.json.tmp remains")
    require(not any(path.is_dir() for path in EXPERIMENT.rglob("obj_dir*")), "generated obj_dir remains")
    require(not any(EXPERIMENT.rglob("*.vcd")), "generated VCD remains")
    require(not any(EXPERIMENT.rglob("__pycache__")), "Python cache directory remains")
    require(not any(EXPERIMENT.rglob("*.pyc")), "Python bytecode remains")
    require(not any(EXPERIMENT.rglob("*.log")), "raw tool log remains")


def main() -> None:
    metrics_path = EXPERIMENT / "metrics.json"
    require(metrics_path.is_file(), "fresh metrics.json is missing")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    floor = validate_floor_artifact()
    negative_controls = validate_negative_controls()
    sources = validate_hashes_and_sources(metrics)
    validate_contract(metrics)
    validate_accuracy(metrics)
    validate_resources(metrics)
    validate_timing_reuse_and_commands(metrics)
    bit_exact = validate_bit_exact()
    architecture = validate_architecture()
    mapped = independent_map(metrics)
    shutil.rmtree(BUILD)
    (EXPERIMENT / "research.log").unlink(missing_ok=True)
    validate_freshness_and_cleanup(metrics_path)
    audit = {
        "schema_version": 2,
        "experiment": EXPERIMENT.name,
        "status": "pass",
        "floor_artifact_sha256": HASHES["model_control"],
        "floor_status": floor["status"],
        "negative_controls": negative_controls,
        "source_sha256": sources,
        "bit_exact": bit_exact,
        "architecture": architecture,
        **mapped,
        "hard_gates": GATES,
        "stretch_fmax_met": metrics["Fmax"] >= GATES["resources"]["stretch_fmax"],
        "eda_timeout_seconds": TIMEOUT_SECONDS,
    }
    write_json(EXPERIMENT / "audit.json", audit)
    aggregate = metrics["accuracy"]["aggregate"]
    print(
        f"audit pass LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
        f"EBR={mapped['EBR']} latency={metrics['latency']} "
        f"Fmax_median={metrics['Fmax']}MHz Fmax_spread={metrics['timing']['spread']}MHz "
        f"bit_exact={bit_exact['mismatches']} MaxAE={aggregate['active_max_abs_error']} "
        f"DWMSE={aggregate['active_DWMSE']} stretch_met={audit['stretch_fmax_met']}"
    )


if __name__ == "__main__":
    main()
