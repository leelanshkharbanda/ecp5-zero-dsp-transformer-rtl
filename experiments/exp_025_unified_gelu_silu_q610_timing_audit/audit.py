#!/usr/bin/env python3
"""Audit the fresh three-seed metrics for the unchanged Q6.10 finalist."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics


EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
BASELINE = ROOT / "experiments" / "exp_023_unified_gelu_silu_q610"
PROFILE = ROOT / "tools" / "profiles" / "multi_mode_q610_stream.py"
BEHAVIORAL_PROFILE = ROOT / "tools" / "profiles" / "multi_mode_q610.py"
RTL_RELATIVE = Path("rtl/unified_gelu_silu_q610.sv")
TB_RELATIVE = Path("tb/tb_unified_gelu_silu_q610.cpp")

HASHES = {
    "profile": "3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49",
    "behavioral_profile": "b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef",
    "rtl": "6aa02430131a08b120c6c4daf8dc08a7737509ff0b4bd3a0fa46baa97cb99116",
    "testbench": "abad78c9408678bc267f0c14cb969c731fcd061eefbf35cce1e7712c526a2567",
}

CONTRACT = {
    "experiment": "exp_025_unified_gelu_silu_q610_timing_audit",
    "top": "unified_gelu_silu_q610",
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
        "LUT_exclusive_max": 240,
        "FF_max": 68,
        "DSP": 0,
        "latency": 1,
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


def validate_hashes_and_sources(metrics: dict) -> None:
    expect_equal(metrics["profile_name"], "multi_mode_q610_stream", "profile_name")
    expect_equal(metrics["oracle_sha256"], HASHES["profile"], "oracle_sha256")
    expect_equal(sha256(PROFILE), HASHES["profile"], "profile file SHA-256")
    expect_equal(
        metrics["behavioral_contract"],
        {"profile_name": "multi_mode_q610", "sha256": HASHES["behavioral_profile"]},
        "behavioral_contract",
    )
    expect_equal(
        sha256(BEHAVIORAL_PROFILE),
        HASHES["behavioral_profile"],
        "behavioral profile SHA-256",
    )

    expected_sources = {
        RTL_RELATIVE.as_posix(): HASHES["rtl"],
        TB_RELATIVE.as_posix(): HASHES["testbench"],
    }
    expect_equal(metrics["source_sha256"], expected_sources, "source_sha256")
    for relative, expected_hash in expected_sources.items():
        copied = EXPERIMENT / relative
        baseline = BASELINE / relative
        require(copied.is_file(), f"missing copied source {relative}")
        require(baseline.is_file(), f"missing baseline source {relative}")
        expect_equal(sha256(copied), expected_hash, f"{relative} SHA-256")
        require(copied.read_bytes() == baseline.read_bytes(), f"{relative} is not byte-identical to exp_023")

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


def validate_contract(metrics: dict) -> None:
    expect_equal(metrics["schema_version"], 1, "schema_version")
    expect_equal(metrics["experiment"], CONTRACT["experiment"], "experiment")
    expect_equal(metrics["top"], CONTRACT["top"], "top")
    expect_equal(metrics["status"], "pass", "status")
    timestamp = datetime.strptime(metrics["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    started_ns = int(os.environ["RUN_STARTED_NS"])
    require(
        timestamp.timestamp() >= started_ns // 1_000_000_000,
        "metrics timestamp predates RUN_STARTED_NS",
    )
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

    expect_equal(
        metrics["reuse"],
        {
            "verilator_builds": 1,
            "simulation_runs": 1,
            "synthesis_runs": 1,
            "route_runs": 3,
            "simulation_trace_sha256": metrics["reuse"]["simulation_trace_sha256"],
            "synth_netlist_sha256": metrics["reuse"]["synth_netlist_sha256"],
        },
        "reuse counts",
    )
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


def validate_freshness_and_cleanup(metrics_path: Path) -> None:
    started_ns = int(os.environ["RUN_STARTED_NS"])
    require(metrics_path.stat().st_mtime_ns >= started_ns, "metrics.json mtime predates RUN_STARTED_NS")
    require(not metrics_path.with_suffix(".json.tmp").exists(), "stale metrics.json.tmp remains")
    require(not any(path.is_dir() for path in EXPERIMENT.rglob("obj_dir*")), "generated obj_dir remains")
    require(not any(EXPERIMENT.rglob("*.vcd")), "generated VCD remains")
    require(not any(EXPERIMENT.rglob("__pycache__")), "Python cache directory remains")
    require(not any(EXPERIMENT.rglob("*.pyc")), "Python bytecode remains")


def main() -> None:
    metrics_path = EXPERIMENT / "metrics.json"
    require(metrics_path.is_file(), "fresh metrics.json is missing")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    validate_hashes_and_sources(metrics)
    validate_contract(metrics)
    validate_accuracy(metrics)
    validate_resources(metrics)
    validate_timing_reuse_and_commands(metrics)
    validate_freshness_and_cleanup(metrics_path)
    timing = metrics["timing"]
    aggregate = metrics["accuracy"]["aggregate"]
    print(
        f"audit pass LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
        f"latency={metrics['latency']} Fmax_median={timing['median']}MHz "
        f"Fmax_spread={timing['spread']}MHz MaxAE={aggregate['active_max_abs_error']} "
        f"DWMSE={aggregate['active_DWMSE']}"
    )


if __name__ == "__main__":
    main()
