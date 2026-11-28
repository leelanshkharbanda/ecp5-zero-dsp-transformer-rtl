#!/usr/bin/env python3
"""Immutable signed-Q8.8 exhaustive reset/II=1 multi-seed ECP5 oracle.

One simulation and one synthesis are reused across a predeclared nextpnr seed
list.  Metrics are atomically published only after every requested route passes.
"""

from __future__ import annotations

import argparse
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
import signal
import statistics
import subprocess
import sys
from typing import Callable

import numpy as np


PROFILE_NAME = "q88_single_stream"
PROFILE_PATH = Path(__file__).resolve()
EDA_TIMEOUT_SECONDS = 60
INPUT_WIDTH = 16
VECTOR_COUNT = 1 << INPUT_WIDTH
FIXED_POINT_SCALE = 256.0
ACTIVE_RANGE = (-8.0, 8.0)
DWMSE_SIGMA = 1.5
INT16_MIN = -32768
INT16_MAX = 32767
MAX_LATENCY = 1_000_000
SCHEMA_VERSION = 1
Reference = Callable[[np.ndarray], np.ndarray]


class ToolTimeout(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_tool(
    command: list[str],
    log_path: Path,
    timeout: float = EDA_TIMEOUT_SECONDS,
    cwd: Path | None = None,
    stdout_path: Path | None = None,
) -> None:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("tool timeout must be finite and positive")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if stdout_path is not None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        stdout = stdout_path.open("w", encoding="utf-8") if stdout_path else None
        try:
            try:
                process = subprocess.Popen(
                    command,
                    cwd=cwd,
                    stdout=stdout if stdout is not None else log,
                    stderr=subprocess.STDOUT if stdout is None else log,
                    start_new_session=True,
                )
            except FileNotFoundError as error:
                raise RuntimeError(
                    f"missing tool {command[0]!r}; source tools/env.sh first"
                ) from error

            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise ToolTimeout(
                    f"{Path(command[0]).name} exceeded {timeout:g}s; see {log_path}"
                ) from error
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
        finally:
            if stdout is not None:
                stdout.close()

    if returncode != 0:
        raise RuntimeError(
            f"{Path(command[0]).name} exited {returncode}; see {log_path}"
        )


def run_eda(command: list[str], log_path: Path, cwd: Path | None = None) -> None:
    run_tool(command, log_path, timeout=EDA_TIMEOUT_SECONDS, cwd=cwd)


def run_simulation(
    command: list[str],
    log_path: Path,
    trace_path: Path,
    cwd: Path | None = None,
) -> None:
    run_tool(
        command,
        log_path,
        timeout=EDA_TIMEOUT_SECONDS,
        cwd=cwd,
        stdout_path=trace_path,
    )


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"missing tool {name!r}; source tools/env.sh first")
    return path


def tool_version(name: str, log_path: Path) -> str:
    flag = "-V" if name == "yosys" else "--version"
    run_eda([name, flag], log_path)
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("$ ") and line.strip():
            return line.strip()
    raise ValueError(f"{name} produced no version string")


def parse_yosys_resources(log_path: Path) -> dict[str, int]:
    text = log_path.read_text(encoding="utf-8")
    stat_markers = list(
        re.finditer(
            r"^[ \t]*(?:\d+(?:\.\d+)*\.[ \t]+)?Printing statistics\.[ \t]*$",
            text,
            flags=re.MULTILINE,
        )
    )
    if stat_markers:
        text = text[stat_markers[-1].end() :]

    cell_counts = {
        "LUT4": 0,
        "TRELLIS_COMB": 0,
        "TRELLIS_FF": 0,
        "MULT18X18D": 0,
    }
    found_cell_count = False
    for match in re.finditer(
        r"^[ \t]*(\d+)[ \t]+(LUT4|TRELLIS_COMB|TRELLIS_FF|MULT18X18D)[ \t]*$",
        text,
        flags=re.MULTILINE,
    ):
        cell_counts[match.group(2)] = int(match.group(1))
        found_cell_count = True
    if not found_cell_count:
        raise ValueError(f"Yosys log has no final mapped cell counts: {log_path}")
    return {
        "LUT": cell_counts["LUT4"] + cell_counts["TRELLIS_COMB"],
        "FF": cell_counts["TRELLIS_FF"],
        "DSP": cell_counts["MULT18X18D"],
    }


def parse_nextpnr_fmax(
    report_path: Path, log_path: Path | None = None, minimum: float | None = None
) -> float:
    achieved: list[float] = []
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError(f"nextpnr report must be a JSON object: {report_path}")
        fmax = report.get("fmax", {})
        if isinstance(fmax, dict):
            for clock in fmax.values():
                if isinstance(clock, dict):
                    value = clock.get("achieved")
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                    ):
                        achieved.append(float(value))

    if not achieved and log_path is not None and log_path.exists():
        text = log_path.read_text(encoding="utf-8")
        matches = re.findall(
            r"Max frequency for clock\s+'[^']+':\s*([0-9]+(?:\.[0-9]+)?)\s*MHz",
            text,
        )
        achieved = [float(value) for value in matches]

    if not achieved or any(value <= 0 for value in achieved):
        raise ValueError(f"nextpnr output has no positive achieved frequency: {report_path}")
    fmax = min(achieved)
    if minimum is not None and fmax < minimum:
        raise ValueError(
            f"achieved Fmax {fmax}MHz for seed route is below explicit minimum "
            f"Fmax {minimum:g}MHz"
        )
    return fmax


def aggregate_fmax(results: list[tuple[int, float]]) -> dict:
    """Aggregate per-seed worst-clock Fmax without hiding any route result."""
    if not isinstance(results, list) or not results:
        raise ValueError("at least one seed Fmax result is required")
    normalized: list[tuple[int, float]] = []
    seen: set[int] = set()
    for result in results:
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise ValueError("each seed Fmax result must contain seed and Fmax")
        seed, fmax = result
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed Fmax result seed must be a nonnegative integer")
        if seed in seen:
            raise ValueError(f"duplicate seed Fmax result for seed {seed}")
        if (
            not isinstance(fmax, (int, float))
            or isinstance(fmax, bool)
            or not math.isfinite(fmax)
            or fmax <= 0
        ):
            raise ValueError("seed Fmax result must be finite and positive")
        seen.add(seed)
        normalized.append((seed, float(fmax)))
    values = [fmax for _, fmax in normalized]
    return {
        "unit": "MHz",
        "results": [
            {"seed": seed, "Fmax": fmax} for seed, fmax in normalized
        ],
        "median": float(statistics.median(values)),
        "min": min(values),
        "max": max(values),
        "spread": max(values) - min(values),
    }


def parse_seed_list(value: str) -> tuple[int, ...]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("seed list must be a comma-separated list of nonnegative integers")
    seeds: list[int] = []
    for field in value.split(","):
        field = field.strip()
        if not re.fullmatch(r"[0-9]+", field):
            raise ValueError(f"invalid seed {field!r}; use comma-separated nonnegative integers")
        seeds.append(int(field))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seed list must be nonempty and contain unique seeds")
    return tuple(seeds)


def _raw_vector(values, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{name} must be a nonempty vector")
    if raw.dtype.kind not in {"i", "u"}:
        raise ValueError(f"{name} must contain integer codes")
    return raw.astype(np.int64)


def _int16(value: int, context: str) -> int:
    if not (INT16_MIN <= value <= INT16_MAX):
        raise ValueError(f"{context} is outside int16")
    return value


def compute_error_metrics(
    inputs_raw: np.ndarray,
    outputs_raw: np.ndarray,
    reference: Reference,
) -> dict[str, float | int]:
    inputs_raw = _raw_vector(inputs_raw, "inputs")
    outputs_raw = _raw_vector(outputs_raw, "outputs")
    if inputs_raw.shape != outputs_raw.shape:
        raise ValueError("input and output arrays have different shapes")
    if np.any((inputs_raw < INT16_MIN) | (inputs_raw > INT16_MAX)):
        raise ValueError("inputs are outside signed int16")
    if np.any((outputs_raw < INT16_MIN) | (outputs_raw > INT16_MAX)):
        raise ValueError("outputs are outside signed int16")

    inputs = inputs_raw.astype(np.float64) / FIXED_POINT_SCALE
    outputs = outputs_raw.astype(np.float64) / FIXED_POINT_SCALE
    expected = np.asarray(reference(inputs), dtype=np.float64)
    if expected.shape != inputs.shape:
        raise ValueError("reference output shape does not match simulation inputs")
    if not np.all(np.isfinite(expected)):
        raise ValueError("reference output must be finite FP64")

    active = (inputs >= ACTIVE_RANGE[0]) & (inputs <= ACTIVE_RANGE[1])
    if not np.any(active):
        raise ValueError("active range contains no simulation inputs")
    full_error = outputs - expected
    active_error = full_error[active]
    active_inputs = inputs[active]
    squared_error = np.square(full_error)
    pdf_weights = np.exp(-0.5 * np.square(active_inputs / DWMSE_SIGMA))
    weight_sum = float(np.sum(pdf_weights, dtype=np.float64))
    if not math.isfinite(weight_sum) or weight_sum <= 0:
        raise ValueError("Gaussian DWMSE weights must have a positive finite sum")
    return {
        "vectors": int(inputs.size),
        "active_vectors": int(np.count_nonzero(active)),
        "active_MSE": float(np.mean(np.square(active_error), dtype=np.float64)),
        "full_MSE": float(np.mean(squared_error, dtype=np.float64)),
        "active_max_abs_error": float(np.max(np.abs(active_error))),
        "full_max_abs_error": float(np.max(np.abs(full_error))),
        "active_DWMSE": float(
            np.sum(np.square(active_error) * pdf_weights, dtype=np.float64)
            / weight_sum
        ),
        "dwmse_sigma": DWMSE_SIGMA,
    }


def load_reference(path: Path) -> Reference:
    if not path.is_file():
        raise ValueError(f"missing reference model: {path}")
    spec = importlib.util.spec_from_file_location("q88_experiment_reference", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load reference model: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = getattr(module, "reference", None)
    if not callable(reference):
        raise ValueError(f"{path} must define reference(values)")
    return reference


def parse_simulation(
    trace_path: Path, expected_vectors: int = VECTOR_COUNT
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if expected_vectors <= 0:
        raise ValueError("expected vector count must be positive")
    inputs: list[int] = []
    outputs: list[int] = []
    latencies: list[int] = []
    seen: set[int] = set()

    with trace_path.open("r", encoding="utf-8") as trace:
        for line_number, line in enumerate(trace, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 3:
                raise ValueError(
                    f"trace line {line_number} must contain input, output, latency"
                )
            try:
                input_value, output_value, latency = map(int, fields)
            except ValueError as error:
                raise ValueError(f"trace line {line_number} is not integer TSV") from error
            _int16(input_value, f"trace line {line_number} input")
            _int16(output_value, f"trace line {line_number} output")
            if not (0 <= latency <= MAX_LATENCY):
                raise ValueError(f"trace line {line_number} has invalid latency")
            if input_value in seen:
                raise ValueError(f"trace contains duplicate input {input_value}")
            seen.add(input_value)
            inputs.append(input_value)
            outputs.append(output_value)
            latencies.append(latency)

    if len(inputs) != expected_vectors:
        raise ValueError(
            f"expected {expected_vectors} simulation vectors, received {len(inputs)}"
        )
    if expected_vectors == VECTOR_COUNT and seen != set(range(INT16_MIN, INT16_MAX + 1)):
        raise ValueError("trace does not cover every signed 16-bit input")
    return (
        np.asarray(inputs, dtype=np.int64),
        np.asarray(outputs, dtype=np.int64),
        np.asarray(latencies, dtype=np.int64),
    )


def _required(mapping: dict, key: str, context: str):
    if key not in mapping:
        raise ValueError(f"{context} is missing required field {key!r}")
    return mapping[key]


def _integer(value, name: str, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"stream {name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"stream {name} must be at least {minimum}")
    return value


def parse_stream_report(
    report_path: Path, expected_vectors: int = VECTOR_COUNT
) -> dict:
    if expected_vectors <= 0:
        raise ValueError("expected stream vector count must be positive")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("stream report must be a JSON object")
    required = {
        "schema_version",
        "input_count",
        "first_accept_cycle",
        "last_accept_cycle",
        "input_interval_cycles",
        "input_valid_cycles",
        "latency_cycles",
        "probe_end_cycle",
        "valid_cycles",
        "records",
        "reset",
    }
    missing = sorted(required.difference(report))
    if missing:
        raise ValueError(f"stream report is missing required fields: {missing}")
    if _integer(report["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported stream report schema_version")

    count = _integer(report["input_count"], "input_count", 1)
    if count != expected_vectors:
        raise ValueError(f"expected {expected_vectors} stream vectors, received {count}")
    first_cycle = _integer(report["first_accept_cycle"], "first_accept_cycle", 0)
    last_cycle = _integer(report["last_accept_cycle"], "last_accept_cycle", 0)
    interval = _integer(report["input_interval_cycles"], "input_interval_cycles", 1)
    latency = _integer(report["latency_cycles"], "latency_cycles", 0)
    probe_end = _integer(report["probe_end_cycle"], "probe_end_cycle", 0)
    if interval != 1:
        raise ValueError(f"stream input interval {interval} does not prove II=1")
    if last_cycle != first_cycle + count - 1:
        raise ValueError("stream accept cycles are gapped or inconsistent with II=1")

    raw_input_valid = report["input_valid_cycles"]
    if not isinstance(raw_input_valid, list):
        raise ValueError("stream input_valid_cycles must be a list")
    input_valid_cycles = [
        _integer(value, "input-valid cycle", 0) for value in raw_input_valid
    ]
    expected_accept_cycles = list(range(first_cycle, last_cycle + 1))
    if input_valid_cycles != expected_accept_cycles:
        raise ValueError(
            "stream input-valid cycles have gaps or extras; burst does not prove "
            "II=1 without idle draining"
        )

    reset = report["reset"]
    if not isinstance(reset, dict):
        raise ValueError("stream reset evidence must be an object")
    reset_fields = {
        "active_low": True,
        "synchronous": True,
        "valid_out_low_after_assertion": True,
        "valid_out_low_after_release": True,
        "cleared_inflight_valid": True,
    }
    for key, expected in reset_fields.items():
        if _required(reset, key, "stream reset evidence") is not expected:
            raise ValueError(f"stream reset evidence does not prove {key}")

    raw_records = report["records"]
    if not isinstance(raw_records, list) or len(raw_records) != count:
        raise ValueError(f"stream records count must equal input_count {count}")
    records: list[tuple[int, int, int, int]] = []
    seen_inputs: set[int] = set()
    for index, raw_record in enumerate(raw_records):
        if not isinstance(raw_record, list) or len(raw_record) != 4:
            raise ValueError(f"stream record {index} must contain four integers")
        accept_cycle, input_value, output_cycle, output_value = (
            _integer(
                value,
                f"record {index} field {field}",
                0 if field in {0, 2} else None,
            )
            for field, value in enumerate(raw_record)
        )
        if accept_cycle != first_cycle + index:
            raise ValueError(
                f"stream accept cycles are duplicated, gapped, or out of order at record {index}"
            )
        if output_cycle != accept_cycle + latency:
            raise ValueError(f"stream record {index} is misaligned with its latency")
        _int16(input_value, f"stream record {index} input")
        _int16(output_value, f"stream record {index} output")
        if input_value in seen_inputs:
            raise ValueError(f"stream contains duplicate input {input_value}")
        seen_inputs.add(input_value)
        records.append((accept_cycle, input_value, output_cycle, output_value))

    if (
        expected_vectors == VECTOR_COUNT
        and seen_inputs != set(range(INT16_MIN, INT16_MAX + 1))
    ):
        raise ValueError("stream does not cover every signed 16-bit input")

    raw_valid_cycles = report["valid_cycles"]
    if not isinstance(raw_valid_cycles, list):
        raise ValueError("stream valid_cycles must be a list")
    valid_cycles = [_integer(value, "valid cycle", 0) for value in raw_valid_cycles]
    expected_valid_cycles = [record[2] for record in records]
    if valid_cycles != expected_valid_cycles:
        missing_valid = sorted(set(expected_valid_cycles).difference(valid_cycles))
        extra_valid = sorted(set(valid_cycles).difference(expected_valid_cycles))
        raise ValueError(
            "stream valid-cycle evidence has gaps or extras; "
            f"missing={missing_valid[:8]} extra={extra_valid[:8]}"
        )
    expected_probe_end = max(last_cycle, expected_valid_cycles[-1])
    if probe_end != expected_probe_end:
        raise ValueError("stream probe_end_cycle does not match the observed burst")

    return {
        "schema_version": SCHEMA_VERSION,
        "stream_vectors": count,
        "unique_stream_inputs": len(seen_inputs),
        "first_accept_cycle": first_cycle,
        "last_accept_cycle": last_cycle,
        "input_interval_cycles": interval,
        "input_valid_cycles": input_valid_cycles,
        "idle_input_cycles": 0,
        "latency_cycles": latency,
        "probe_end_cycle": probe_end,
        "valid_cycles": valid_cycles,
        "valid_gaps": 0,
        "reset_clears_valid_out": True,
        "records": records,
    }


def validate_stream_against_accuracy(
    stream: dict,
    inputs_raw: np.ndarray,
    outputs_raw: np.ndarray,
    latencies_raw: np.ndarray,
) -> None:
    inputs_raw = _raw_vector(inputs_raw, "accuracy inputs")
    outputs_raw = _raw_vector(outputs_raw, "accuracy outputs")
    latencies_raw = _raw_vector(latencies_raw, "accuracy latencies")
    if not (inputs_raw.shape == outputs_raw.shape == latencies_raw.shape):
        raise ValueError("accuracy input, output, and latency arrays have different shapes")
    if inputs_raw.size != stream["stream_vectors"]:
        raise ValueError("stream and accuracy vector counts differ")
    if np.any((inputs_raw < INT16_MIN) | (inputs_raw > INT16_MAX)):
        raise ValueError("accuracy inputs are outside signed int16")
    if np.any((outputs_raw < INT16_MIN) | (outputs_raw > INT16_MAX)):
        raise ValueError("accuracy outputs are outside signed int16")
    if np.any((latencies_raw < 0) | (latencies_raw > MAX_LATENCY)):
        raise ValueError("accuracy latencies are outside the valid range")
    unique_latencies = np.unique(latencies_raw)
    if unique_latencies.size != 1 or int(unique_latencies[0]) != stream["latency_cycles"]:
        raise ValueError("stream latency does not match accuracy trace latency")

    expected_outputs: dict[int, int] = {}
    for input_value, output_value in zip(inputs_raw, outputs_raw):
        key = int(input_value)
        if key in expected_outputs:
            raise ValueError(f"accuracy trace contains duplicate input {key}")
        expected_outputs[key] = int(output_value)
    if set(expected_outputs) != {record[1] for record in stream["records"]}:
        raise ValueError("stream and accuracy input domains differ")
    for _, input_value, _, output_value in stream["records"]:
        if output_value != expected_outputs[input_value]:
            raise ValueError(
                f"stream output for input {input_value} is misaligned with accuracy trace"
            )


def write_metrics(path: Path, metrics: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cleanup_artifacts(experiment: Path, build: Path) -> None:
    if build.exists():
        shutil.rmtree(build)
    for vcd in experiment.rglob("*.vcd"):
        vcd.unlink()
    for cache in sorted(experiment.rglob("__pycache__"), reverse=True):
        if cache.is_dir():
            shutil.rmtree(cache)


def make_nextpnr_command(
    args: argparse.Namespace,
    synth_json: Path,
    textcfg: Path,
    report_path: Path,
    seed: int | None = None,
) -> list[str]:
    selected_seed = args.seeds[0] if seed is None else seed
    return [
        "nextpnr-ecp5",
        "--25k",
        "--package",
        args.package,
        "--json",
        str(synth_json),
        "--textcfg",
        str(textcfg),
        "--report",
        str(report_path),
        "--freq",
        str(args.freq),
        "--timing-allow-fail",
        "--seed",
        str(selected_seed),
        "--lpf-allow-unconstrained",
    ]


def _source_key(path: Path, experiment: Path) -> str:
    try:
        return str(path.relative_to(experiment))
    except ValueError:
        return str(path.resolve())


def _apply_accuracy_limits(accuracy: dict, args: argparse.Namespace) -> None:
    for metric_name, limit in (
        ("active_MSE", args.max_active_mse),
        ("full_MSE", args.max_full_mse),
        ("active_max_abs_error", args.max_active_max_abs_error),
    ):
        if limit is not None and accuracy[metric_name] > limit:
            raise ValueError(
                f"{metric_name}={accuracy[metric_name]} exceeds limit {limit}"
            )


def measure(args: argparse.Namespace) -> dict:
    experiment = args.experiment.resolve()
    if not experiment.is_dir():
        raise ValueError(f"experiment directory does not exist: {experiment}")

    metrics_path = experiment / "metrics.json"
    metrics_path.unlink(missing_ok=True)
    metrics_path.with_suffix(".json.tmp").unlink(missing_ok=True)
    oracle_digest = sha256(PROFILE_PATH)

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", args.top):
        raise ValueError("top must be a Verilog identifier")
    raw_seeds = getattr(args, "seeds", (1,))
    if isinstance(raw_seeds, str):
        seeds = parse_seed_list(raw_seeds)
    elif isinstance(raw_seeds, (tuple, list)) and raw_seeds and all(
        isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0
        for seed in raw_seeds
    ):
        seeds = tuple(raw_seeds)
        if len(set(seeds)) != len(seeds):
            raise ValueError("seed list must contain unique seeds")
    else:
        raise ValueError("seed list must be a nonempty sequence of nonnegative integers")
    if not math.isfinite(args.freq) or args.freq <= 0:
        raise ValueError("frequency must be finite and positive")
    if args.min_fmax is not None and (
        not math.isfinite(args.min_fmax) or args.min_fmax <= 0
    ):
        raise ValueError("minimum Fmax must be finite and positive")
    for name in ("max_active_mse", "max_full_mse", "max_active_max_abs_error"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")

    rtl_files = sorted(
        path
        for path in (experiment / "rtl").glob("*")
        if path.is_file() and path.suffix in {".sv", ".v"}
    )
    tb_files = sorted(
        path
        for path in (experiment / "tb").glob("*")
        if path.is_file() and path.suffix in {".cpp", ".cc", ".cxx"}
    )
    if not rtl_files:
        raise ValueError(f"no RTL files under {experiment / 'rtl'}")
    if not tb_files:
        raise ValueError(f"no C++ testbench files under {experiment / 'tb'}")
    reference_path = args.reference.resolve()
    reference = load_reference(reference_path)
    for tool in ("verilator", "yosys", "nextpnr-ecp5"):
        require_tool(tool)

    build = experiment / "obj_dir"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir()
    versions = {
        "verilator": tool_version("verilator", build / "version-verilator.log"),
        "yosys": tool_version("yosys", build / "version-yosys.log"),
        "nextpnr-ecp5": tool_version(
            "nextpnr-ecp5", build / "version-nextpnr-ecp5.log"
        ),
    }

    verilator_dir = build / "verilator"
    verilator_command = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "--build-jobs",
        "1",
        "--assert",
        "--top-module",
        args.top,
        "--prefix",
        "Vdut",
        "--Mdir",
        str(verilator_dir),
        "-CFLAGS",
        "-std=c++17 -O2",
        "-o",
        "dut_sim",
        *(str(path.resolve()) for path in rtl_files),
        *(str(path.resolve()) for path in tb_files),
    ]
    run_eda(verilator_command, build / "verilator.log", cwd=experiment)

    trace_path = build / "trace.tsv"
    stream_report_path = build / "stream-report.json"
    simulation_command = [
        str(verilator_dir / "dut_sim"),
        f"+stream_report={stream_report_path}",
    ]
    run_simulation(
        simulation_command,
        build / "simulation.log",
        trace_path,
        cwd=experiment,
    )
    if not stream_report_path.is_file():
        raise ValueError("simulation did not emit the required stream report")

    inputs_raw, outputs_raw, latencies = parse_simulation(trace_path)
    stream = parse_stream_report(stream_report_path)
    validate_stream_against_accuracy(stream, inputs_raw, outputs_raw, latencies)
    accuracy = compute_error_metrics(inputs_raw, outputs_raw, reference)
    _apply_accuracy_limits(accuracy, args)

    synth_json = build / "synth.json"
    synth_script = build / "synth.ys"
    read_commands = "\n".join(
        f"read_verilog -sv {json.dumps(str(path.resolve()))}" for path in rtl_files
    )
    synth_script.write_text(
        f"{read_commands}\n"
        f"hierarchy -check -top {args.top}\n"
        "check -assert\n"
        f"synth_ecp5 -top {args.top} -json {json.dumps(str(synth_json))}\n"
        "stat\n"
        "check -assert\n",
        encoding="utf-8",
    )
    yosys_command = ["yosys", "-s", str(synth_script)]
    run_eda(yosys_command, build / "yosys.log", cwd=experiment)
    resources = parse_yosys_resources(build / "yosys.log")
    synth_digest = sha256(synth_json)

    seed_fmax: list[tuple[int, float]] = []
    nextpnr_commands: dict[str, str] = {}
    routing_evidence: dict[str, dict[str, str]] = {}
    for seed in seeds:
        textcfg = build / f"seed-{seed}.config"
        pnr_report = build / f"nextpnr-seed-{seed}-report.json"
        pnr_log = build / f"nextpnr-seed-{seed}.log"
        nextpnr_command = make_nextpnr_command(
            args, synth_json, textcfg, pnr_report, seed=seed
        )
        run_eda(nextpnr_command, pnr_log, cwd=experiment)
        fmax = parse_nextpnr_fmax(pnr_report, pnr_log, args.min_fmax)
        seed_fmax.append((seed, fmax))
        nextpnr_commands[str(seed)] = shlex.join(nextpnr_command)
        routing_evidence[str(seed)] = {
            "report_sha256": sha256(pnr_report),
            "log_sha256": sha256(pnr_log),
            "textcfg_sha256": sha256(textcfg),
        }
    timing = aggregate_fmax(seed_fmax)

    source_paths = [*rtl_files, *tb_files, reference_path]
    latency = int(stream["latency_cycles"])
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "oracle_sha256": oracle_digest,
        "experiment": experiment.name,
        "top": args.top,
        "status": "pass",
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "target": {
            "device": "ECP5-25K",
            "package": args.package,
            "frequency_mhz": args.freq,
            "seeds": list(seeds),
            "min_fmax_mhz": args.min_fmax,
        },
        "input": {
            "encoding": "signed Q8.8",
            "width": INPUT_WIDTH,
            "scale": FIXED_POINT_SCALE,
            "vectors": VECTOR_COUNT,
            "exhaustive": True,
            "active_range": list(ACTIVE_RANGE),
            "active_vectors": accuracy["active_vectors"],
        },
        "verification": {
            "simulation_returncode": 0,
            "accuracy_records": int(inputs_raw.size),
            "unique_inputs": int(np.unique(inputs_raw).size),
            "unique_outputs": int(np.unique(outputs_raw).size),
            "output_min_raw": int(outputs_raw.min()),
            "output_max_raw": int(outputs_raw.max()),
            "stream_vectors": stream["stream_vectors"],
            "unique_stream_inputs": stream["unique_stream_inputs"],
            "stream_first_accept_cycle": stream["first_accept_cycle"],
            "stream_last_accept_cycle": stream["last_accept_cycle"],
            "input_interval_cycles": stream["input_interval_cycles"],
            "ii": 1,
            "back_to_back": True,
            "idle_input_cycles": stream["idle_input_cycles"],
            "valid_gaps": stream["valid_gaps"],
            "reset_clears_valid_out": stream["reset_clears_valid_out"],
            "stream_report_sha256": sha256(stream_report_path),
        },
        "reference": {
            "kind": "explicit_fp64_single_input_reference",
            "path": _source_key(reference_path, experiment),
            "sha256": sha256(reference_path),
        },
        "tool_versions": versions,
        "source_sha256": {
            _source_key(path, experiment): sha256(path) for path in source_paths
        },
        "commands": {
            "verilator": shlex.join(verilator_command),
            "simulation": shlex.join(simulation_command),
            "yosys": shlex.join(yosys_command),
            "nextpnr-ecp5": nextpnr_commands,
        },
        "reuse": {
            "simulation_runs": 1,
            "synthesis_runs": 1,
            "route_runs": len(seeds),
            "simulation_trace_sha256": sha256(trace_path),
            "synth_netlist_sha256": synth_digest,
        },
        "routing_evidence": routing_evidence,
        "timing": timing,
        "eda_timeout_seconds": EDA_TIMEOUT_SECONDS,
        "LUT": resources["LUT"],
        "FF": resources["FF"],
        "DSP": resources["DSP"],
        "Fmax": timing["median"],
        "latency": latency,
        "latency_cycles_min": int(latencies.min()),
        "latency_cycles_max": int(latencies.max()),
        **accuracy,
    }

    cleanup_artifacts(experiment, build)
    write_metrics(metrics_path, metrics)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="experiment directory")
    parser.add_argument("--top", required=True, help="RTL top module name")
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="reference.py path, defaults to EXPERIMENT/reference.py",
    )
    parser.add_argument("--package", default="CABGA381", help="ECP5 package")
    parser.add_argument(
        "--freq",
        type=float,
        default=100.0,
        help="nextpnr clock constraint in MHz (default: 100.0)",
    )
    parser.add_argument(
        "--seeds",
        type=parse_seed_list,
        default=(1,),
        metavar="SEEDS",
        help="predeclared comma-separated nextpnr seeds (default: 1)",
    )
    parser.add_argument(
        "--min-fmax",
        type=float,
        default=None,
        help="optional explicit achieved-Fmax predicate applied to every seed",
    )
    parser.add_argument("--max-active-mse", type=float, default=None)
    parser.add_argument("--max-full-mse", type=float, default=None)
    parser.add_argument("--max-active-max-abs-error", type=float, default=None)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.reference is None:
        args.reference = args.experiment / "reference.py"
    try:
        metrics = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"q88_single_stream.py: {error}", file=sys.stderr)
        return 1
    timing = metrics["timing"]
    print(
        f"pass {metrics['experiment']} "
        f"LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
        f"Fmax_median={timing['median']}MHz Fmax_min={timing['min']} "
        f"Fmax_max={timing['max']} Fmax_spread={timing['spread']} "
        f"latency={metrics['latency']} "
        f"active_MSE={metrics['active_MSE']} full_MSE={metrics['full_MSE']} "
        f"active_DWMSE={metrics['active_DWMSE']} "
        f"active_MaxAE={metrics['active_max_abs_error']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
