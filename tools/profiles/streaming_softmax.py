#!/usr/bin/env python3
"""Immutable streaming attention-row Softmax ECP5 oracle.

The built-in research reference is stable FP64 Softmax. The only reference
override is a SHA-256-bound uniform fixture reserved for plumbing proof.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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


PROFILE_NAME = "streaming_softmax"
PROFILE_PATH = Path(__file__).resolve()
EDA_TIMEOUT_SECONDS = 60
INPUT_WIDTH = 16
FIXED_POINT_SCALE = 256.0
PROBABILITY_MAX_CODE = 256
ROW_LENGTHS = (64, 256)
REGIMES = ("normal", "near_zero", "outlier")
VECTOR_SEEDS = {
    64: {"normal": 6401, "near_zero": 6402, "outlier": 6403},
    256: {"normal": 25601, "near_zero": 25602, "outlier": 25603},
}
SELF_TEST_REFERENCE_SHA256 = (
    "6666822b287e45dd4e6433f19015aa410483103cfe8836faf4aee41d60feb1fa"
)
INT16_MIN = -32768
INT16_MAX = 32767
MAX_LATENCY = 1_000_000
KL_EPSILON = 1e-12
SCHEMA_VERSION = 1
Reference = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class RowVector:
    index: int
    length: int
    regime: str
    seed: int
    logits: tuple[int, ...]


@dataclass(frozen=True)
class AccuracyTrace:
    outputs_raw: np.ndarray
    latencies: np.ndarray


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
        text = text[stat_markers[-1].end():]
    cell_counts = {"LUT4": 0, "TRELLIS_COMB": 0, "TRELLIS_FF": 0, "MULT18X18D": 0}
    found = False
    for match in re.finditer(
        r"^[ \t]*(\d+)[ \t]+(LUT4|TRELLIS_COMB|TRELLIS_FF|MULT18X18D)[ \t]*$",
        text,
        flags=re.MULTILINE,
    ):
        cell_counts[match.group(2)] = int(match.group(1))
        found = True
    if not found:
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
        achieved = [
            float(value)
            for value in re.findall(
                r"Max frequency for clock\s+'[^']+':\s*([0-9]+(?:\.[0-9]+)?)\s*MHz",
                log_path.read_text(encoding="utf-8"),
            )
        ]
    if not achieved or any(value <= 0 for value in achieved):
        raise ValueError(f"nextpnr output has no positive achieved frequency: {report_path}")
    fmax = min(achieved)
    if minimum is not None and fmax < minimum:
        raise ValueError(
            f"achieved Fmax {fmax}MHz is below explicit minimum Fmax {minimum:g}MHz"
        )
    return fmax


def aggregate_fmax(results: list[tuple[int, float]]) -> dict:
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
        "results": [{"seed": seed, "Fmax": fmax} for seed, fmax in normalized],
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


def _quantize(values: np.ndarray) -> tuple[int, ...]:
    raw = np.clip(np.rint(values * FIXED_POINT_SCALE), INT16_MIN, INT16_MAX)
    return tuple(int(value) for value in raw.astype(np.int64))


def generate_vectors() -> tuple[RowVector, ...]:
    rows: list[RowVector] = []
    for length in ROW_LENGTHS:
        for regime in REGIMES:
            seed = VECTOR_SEEDS[length][regime]
            rng = np.random.default_rng(seed)
            if regime == "normal":
                values = rng.normal(0.0, 1.5, length)
            elif regime == "near_zero":
                values = np.clip(
                    rng.normal(0.0, 1.0 / FIXED_POINT_SCALE, length),
                    -2.0 / FIXED_POINT_SCALE,
                    2.0 / FIXED_POINT_SCALE,
                )
                logits = list(_quantize(values))
                logits[:8] = [0, 1, -1, 2, -2, 0, 1, -1]
                rows.append(RowVector(len(rows), length, regime, seed, tuple(logits)))
                continue
            else:
                values = rng.normal(0.0, 1.5, length)
                values[length // 2] = 32.0
            logits = list(_quantize(values))
            if regime == "outlier":
                logits[:8] = [2048, -2048, 4096, -4096, 1024, -1024, 0, 256]
            rows.append(RowVector(len(rows), length, regime, seed, tuple(logits)))
    return tuple(rows)


def write_vectors(path: Path, rows: tuple[RowVector, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        output.write("row_index\trow_length\tregime\tseed\telement\tlogit\n")
        for row in rows:
            for element, logit in enumerate(row.logits):
                output.write(
                    f"{row.index}\t{row.length}\t{row.regime}\t{row.seed}\t"
                    f"{element}\t{logit}\n"
                )


def _integer(value, name: str, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _int16(value: int, context: str) -> int:
    if not INT16_MIN <= value <= INT16_MAX:
        raise ValueError(f"{context} is outside int16")
    return value


def _probability_code(value: int, context: str) -> int:
    if not 0 <= value <= PROBABILITY_MAX_CODE:
        raise ValueError(f"{context} probability code must be in [0,256]")
    return value


def read_vectors(path: Path) -> tuple[RowVector, ...]:
    grouped: dict[int, list[int]] = {}
    metadata: dict[int, tuple[int, str, int]] = {}
    with path.open("r", encoding="utf-8") as source:
        header = source.readline().rstrip("\n").split("\t")
        if header != ["row_index", "row_length", "regime", "seed", "element", "logit"]:
            raise ValueError("vector file has an invalid header")
        for line_number, line in enumerate(source, start=2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                raise ValueError(f"vector line {line_number} must contain six TSV fields")
            try:
                row_index, length, regime, seed, element, logit = fields
                row_index, length, seed, element, logit = map(
                    int, (row_index, length, seed, element, logit)
                )
            except ValueError as error:
                raise ValueError(f"vector line {line_number} is not valid TSV") from error
            if length not in ROW_LENGTHS or regime not in REGIMES:
                raise ValueError(f"vector line {line_number} has invalid row metadata")
            if seed != VECTOR_SEEDS[length][regime]:
                raise ValueError(f"vector line {line_number} has an unexpected seed")
            if row_index < 0 or row_index > len(metadata):
                raise ValueError(f"vector line {line_number} has a duplicate or out-of-order row")
            if element != len(grouped.setdefault(row_index, [])):
                raise ValueError(f"vector line {line_number} has a duplicate or dropped element")
            metadata[row_index] = (length, regime, seed)
            grouped[row_index].append(_int16(logit, f"vector line {line_number} logit"))
    expected = generate_vectors()
    if len(grouped) != len(expected):
        raise ValueError(f"vector file must contain {len(expected)} rows")
    rows: list[RowVector] = []
    for row in expected:
        length, regime, seed = metadata[row.index]
        if (length, regime, seed) != (row.length, row.regime, row.seed):
            raise ValueError(f"vector row {row.index} metadata does not match the profile")
        if tuple(grouped[row.index]) != row.logits:
            raise ValueError(f"vector row {row.index} logits do not match the profile")
        rows.append(row)
    return tuple(rows)


def stable_softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Softmax logits must be a nonempty vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("Softmax logits must be finite FP64 values")
    with np.errstate(over="ignore", under="ignore"):
        shifted = values - np.max(values)
        exponentials = np.exp(shifted)
    denominator = np.sum(exponentials, dtype=np.float64)
    if not math.isfinite(float(denominator)) or denominator <= 0:
        raise ValueError("Softmax exponential sum must be finite and positive")
    probabilities = exponentials / denominator
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Softmax reference produced nonfinite probabilities")
    return probabilities


def load_reference(path: Path) -> Reference:
    if not path.is_file():
        raise ValueError(f"missing reference model: {path}")
    spec = importlib.util.spec_from_file_location("streaming_softmax_fixture_reference", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load reference model: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = getattr(module, "reference", None)
    if not callable(reference):
        raise ValueError(f"{path} must define reference(logits)")
    return reference


def load_fixture_reference(path: Path) -> Reference:
    if sha256(path) != SELF_TEST_REFERENCE_SHA256:
        raise ValueError(
            "fixture reference SHA-256 does not match the immutable uniform self-test"
        )
    return load_reference(path)


def _raw_outputs(outputs_raw) -> np.ndarray:
    raw = np.asarray(outputs_raw)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("outputs must be a nonempty vector")
    if raw.dtype.kind not in {"i", "u"}:
        raise ValueError("outputs must contain integer probability codes")
    outputs = raw.astype(np.int64)
    if np.any((outputs < 0) | (outputs > PROBABILITY_MAX_CODE)):
        raise ValueError("output probability codes must be in [0,256]")
    return outputs


def _row_metrics(expected: np.ndarray, actual: np.ndarray) -> dict:
    error = actual - expected
    positive = expected > 0
    kl = float(
        np.sum(
            expected[positive]
            * np.log(expected[positive] / np.maximum(actual[positive], KL_EPSILON)),
            dtype=np.float64,
        )
    )
    return {
        "probabilities": int(expected.size),
        "KL_divergence": kl,
        "max_probability_error": float(np.max(np.abs(error))),
        "probability_MSE": float(np.mean(np.square(error), dtype=np.float64)),
        "probability_sum": float(np.sum(actual, dtype=np.float64)),
        "max_abs_probability_sum_error": abs(float(np.sum(actual, dtype=np.float64)) - 1.0),
        "zero_probability_count": int(np.count_nonzero(actual == 0)),
    }


def _combine_metrics(row_metrics: list[dict]) -> dict:
    count = sum(row["probabilities"] for row in row_metrics)
    return {
        "rows": len(row_metrics),
        "probabilities": count,
        "KL_divergence": float(sum(row["KL_divergence"] for row in row_metrics)),
        "max_probability_error": float(
            max(row["max_probability_error"] for row in row_metrics)
        ),
        "probability_MSE": float(
            sum(
                row["probability_MSE"] * row["probabilities"] for row in row_metrics
            )
            / count
        ),
        "max_abs_probability_sum_error": float(
            max(row["max_abs_probability_sum_error"] for row in row_metrics)
        ),
        "zero_probability_count": int(sum(row["zero_probability_count"] for row in row_metrics)),
    }


def compute_probability_metrics(
    outputs_raw,
    rows: tuple[RowVector, ...],
    reference: Reference | None = None,
) -> dict:
    outputs = _raw_outputs(outputs_raw)
    selected_reference = stable_softmax if reference is None else reference
    expected_count = sum(row.length for row in rows)
    if outputs.size != expected_count:
        raise ValueError(f"expected {expected_count} probability records, received {outputs.size}")
    per_row: list[dict] = []
    offset = 0
    for row in rows:
        logits = np.asarray(row.logits, dtype=np.float64) / FIXED_POINT_SCALE
        expected = np.asarray(selected_reference(logits), dtype=np.float64)
        if expected.shape != logits.shape:
            raise ValueError(f"reference output shape does not match row {row.index}")
        if not np.all(np.isfinite(expected)) or np.any((expected < 0) | (expected > 1)):
            raise ValueError(f"reference row {row.index} probabilities must be finite and in [0,1]")
        if not math.isclose(float(np.sum(expected, dtype=np.float64)), 1.0, abs_tol=1e-9):
            raise ValueError(f"reference row {row.index} probabilities must sum to one")
        actual = outputs[offset:offset + row.length].astype(np.float64) / FIXED_POINT_SCALE
        metrics = _row_metrics(expected, actual)
        metrics.update(
            {
                "row_index": row.index,
                "row_length": row.length,
                "regime": row.regime,
                "seed": row.seed,
            }
        )
        per_row.append(metrics)
        offset += row.length
    per_length = {
        str(length): _combine_metrics(
            [metrics for metrics in per_row if metrics["row_length"] == length]
        )
        for length in sorted({row.length for row in rows})
    }
    return {
        "kl_base": "natural_log",
        "kl_epsilon": KL_EPSILON,
        "per_row": per_row,
        "per_length": per_length,
        "aggregate": _combine_metrics(per_row),
    }


def apply_accuracy_limits(accuracy: dict, args: argparse.Namespace) -> None:
    groups = [("aggregate", accuracy["aggregate"])]
    groups.extend(
        (f"length {length}", metrics)
        for length, metrics in accuracy["per_length"].items()
    )
    for group_name, metrics in groups:
        for metric_name, limit_name in (
            ("KL_divergence", "max_kl_divergence"),
            ("max_probability_error", "max_probability_error"),
            ("probability_MSE", "max_probability_mse"),
        ):
            limit = getattr(args, limit_name, None)
            if limit is not None and metrics[metric_name] > limit:
                raise ValueError(
                    f"{group_name} {metric_name}={metrics[metric_name]} "
                    f"exceeds limit {limit}"
                )


def parse_simulation(trace_path: Path, rows: tuple[RowVector, ...]) -> AccuracyTrace:
    expected_count = sum(row.length for row in rows)
    outputs: list[int] = []
    latencies: list[int] = []
    with trace_path.open("r", encoding="utf-8") as trace:
        for line_number, line in enumerate(trace, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5:
                raise ValueError(
                    f"trace line {line_number} must contain row, element, logit, probability, latency"
                )
            try:
                row_index, element, logit, probability, latency = map(int, fields)
            except ValueError as error:
                raise ValueError(f"trace line {line_number} is not integer TSV") from error
            flat_index = len(outputs)
            if flat_index >= expected_count:
                raise ValueError(f"expected {expected_count} accuracy records, received more")
            expected_row = rows[0]
            for row in rows:
                if flat_index < row.length:
                    expected_row = row
                    break
                flat_index -= row.length
            if row_index != expected_row.index or element != flat_index:
                raise ValueError(
                    f"trace line {line_number} has a dropped, duplicate, or misaligned element"
                )
            if logit != expected_row.logits[flat_index]:
                raise ValueError(f"trace line {line_number} logit does not match the vector file")
            _probability_code(probability, f"trace line {line_number}")
            if not 0 <= latency <= MAX_LATENCY:
                raise ValueError(f"trace line {line_number} has invalid row latency")
            if outputs and flat_index != 0 and latencies[-1] != latency:
                raise ValueError(f"trace row {row_index} has inconsistent latency evidence")
            outputs.append(probability)
            latencies.append(latency)
    if len(outputs) != expected_count:
        raise ValueError(f"expected {expected_count} accuracy records, received {len(outputs)}")
    return AccuracyTrace(
        outputs_raw=np.asarray(outputs, dtype=np.int64),
        latencies=np.asarray(latencies, dtype=np.int64),
    )


def _required(mapping: dict, key: str, context: str):
    if key not in mapping:
        raise ValueError(f"{context} is missing required field {key!r}")
    return mapping[key]


def parse_stream_report(report_path: Path, rows: tuple[RowVector, ...]) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("stream report must be a JSON object")
    required = {
        "schema_version", "input_count", "first_accept_cycle", "last_accept_cycle",
        "input_interval_cycles", "input_valid_cycles", "row_lengths", "rows",
        "valid_cycles", "records", "probe_end_cycle", "reset",
    }
    missing = sorted(required.difference(report))
    if missing:
        raise ValueError(f"stream report is missing required fields: {missing}")
    if _integer(report["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported stream report schema_version")
    count = sum(row.length for row in rows)
    if _integer(report["input_count"], "input_count", 1) != count:
        raise ValueError(f"expected {count} stream inputs, received {report['input_count']}")
    first_cycle = _integer(report["first_accept_cycle"], "first_accept_cycle", 0)
    last_cycle = _integer(report["last_accept_cycle"], "last_accept_cycle", 0)
    if _integer(report["input_interval_cycles"], "input_interval_cycles", 1) != 1:
        raise ValueError("stream input interval does not prove II=1")
    if last_cycle != first_cycle + count - 1:
        raise ValueError("stream accept cycles are gapped or inconsistent with II=1")
    raw_input_valid = report["input_valid_cycles"]
    if not isinstance(raw_input_valid, list):
        raise ValueError("input_valid_cycles must be a list")
    input_valid_cycles = [
        _integer(value, "input-valid cycle", 0) for value in raw_input_valid
    ]
    if input_valid_cycles != list(range(first_cycle, last_cycle + 1)):
        raise ValueError("input-valid cycles have gaps or extras; burst does not prove II=1")
    raw_row_lengths = report["row_lengths"]
    if (
        not isinstance(raw_row_lengths, list)
        or any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in raw_row_lengths
        )
        or raw_row_lengths != [row.length for row in rows]
    ):
        raise ValueError("stream row length sequence does not match the vector file")

    raw_rows = report["rows"]
    if not isinstance(raw_rows, list) or len(raw_rows) != len(rows):
        raise ValueError("stream rows must contain one summary per vector row")
    normalized_rows: list[dict] = []
    input_offset = 0
    previous_last_output = -1
    for index, (row, raw_summary) in enumerate(zip(rows, raw_rows)):
        if not isinstance(raw_summary, dict):
            raise ValueError(f"stream row {index} summary must be an object")
        for key in (
            "row_index", "row_length", "regime", "seed", "first_accept_cycle",
            "last_accept_cycle", "first_output_cycle", "last_output_cycle",
            "latency_cycles", "output_interval_cycles",
        ):
            _required(raw_summary, key, f"stream row {index}")
        summary_row_index = _integer(raw_summary["row_index"], "row index", 0)
        summary_row_length = _integer(raw_summary["row_length"], "row length", 1)
        summary_seed = _integer(raw_summary["seed"], "row seed", 0)
        if (
            summary_row_index != row.index
            or summary_row_length != row.length
            or raw_summary["regime"] != row.regime
            or summary_seed != row.seed
        ):
            raise ValueError(f"stream row {index} metadata or row length is wrong")
        expected_first_accept = first_cycle + input_offset
        expected_last_accept = expected_first_accept + row.length - 1
        if (
            _integer(raw_summary["first_accept_cycle"], "row first accept", 0)
            != expected_first_accept
            or _integer(raw_summary["last_accept_cycle"], "row last accept", 0)
            != expected_last_accept
        ):
            raise ValueError(f"stream row {index} has dropped, duplicate, or gapped inputs")
        first_output = _integer(raw_summary["first_output_cycle"], "row first output", 0)
        last_output = _integer(raw_summary["last_output_cycle"], "row last output", 0)
        latency = _integer(raw_summary["latency_cycles"], "row latency", 0)
        if latency > MAX_LATENCY:
            raise ValueError(f"stream row {index} latency is outside the valid range")
        if first_output < expected_last_accept:
            raise ValueError(f"stream row {index} has a premature output before row completion")
        if first_output != expected_last_accept + latency:
            raise ValueError(f"stream row {index} latency is inconsistent with output cycles")
        if last_output != first_output + row.length - 1:
            raise ValueError(f"stream row {index} has an output gap or wrong element count")
        if _integer(raw_summary["output_interval_cycles"], "row output interval", 1) != 1:
            raise ValueError(f"stream row {index} output interval does not prove II=1")
        if first_output <= previous_last_output:
            raise ValueError("stream probability rows overlap or are out of order")
        previous_last_output = last_output
        normalized_rows.append(dict(raw_summary))
        input_offset += row.length

    raw_records = report["records"]
    if not isinstance(raw_records, list) or len(raw_records) != count:
        raise ValueError(f"stream records count must equal input_count {count}")
    records: list[tuple[int, int, int, int, int, int]] = []
    for index, raw_record in enumerate(raw_records):
        if not isinstance(raw_record, list) or len(raw_record) != 6:
            raise ValueError(f"stream record {index} must contain six integers")
        accept_cycle, row_index, element, logit, output_cycle, probability = (
            _integer(
                value,
                f"record {index} field {field}",
                0 if field in {0, 1, 2, 4} else None,
            )
            for field, value in enumerate(raw_record)
        )
        remaining = index
        expected_row = rows[0]
        for row in rows:
            if remaining < row.length:
                expected_row = row
                break
            remaining -= row.length
        if accept_cycle != first_cycle + index:
            raise ValueError(f"stream record {index} accept cycle is duplicated, gapped, or out of order")
        if row_index != expected_row.index or element != remaining:
            raise ValueError(f"stream record {index} has a dropped, duplicate, or misaligned element")
        if logit != expected_row.logits[remaining]:
            raise ValueError(f"stream record {index} logit does not match the vector file")
        expected_output = normalized_rows[row_index]["first_output_cycle"] + remaining
        if output_cycle != expected_output:
            raise ValueError(f"stream record {index} output cycle is misaligned")
        _probability_code(probability, f"stream record {index}")
        records.append((accept_cycle, row_index, element, logit, output_cycle, probability))

    raw_valid_cycles = report["valid_cycles"]
    if not isinstance(raw_valid_cycles, list):
        raise ValueError("valid_cycles must be a list")
    valid_cycles = [_integer(value, "valid cycle", 0) for value in raw_valid_cycles]
    expected_valid_cycles = [record[4] for record in records]
    if valid_cycles != expected_valid_cycles:
        missing_valid = sorted(set(expected_valid_cycles).difference(valid_cycles))
        extra_valid = sorted(set(valid_cycles).difference(expected_valid_cycles))
        raise ValueError(
            "stream valid-cycle evidence has gaps or extras; "
            f"missing={missing_valid[:8]} extra={extra_valid[:8]}"
        )
    expected_probe_end = max(last_cycle, expected_valid_cycles[-1])
    if _integer(report["probe_end_cycle"], "probe_end_cycle", 0) != expected_probe_end:
        raise ValueError("probe_end_cycle does not match the observed burst")

    reset = report["reset"]
    if not isinstance(reset, dict):
        raise ValueError("stream reset evidence must be an object")
    for key in (
        "active_low", "synchronous", "valid_out_low_after_assertion",
        "valid_out_low_after_release", "cleared_inflight_valid",
        "valid_before_assertion",
    ):
        if _required(reset, key, "stream reset evidence") is not True:
            raise ValueError(f"stream reset evidence does not prove {key}")
    assertion = _integer(
        _required(reset, "assertion_cycle", "stream reset evidence"),
        "reset assertion cycle", 0,
    )
    clearing = _integer(
        _required(reset, "clearing_cycle", "stream reset evidence"),
        "reset clearing cycle", 0,
    )
    release = _integer(
        _required(reset, "release_cycle", "stream reset evidence"),
        "reset release cycle", 0,
    )
    if clearing != assertion + 1 or release < clearing + 1:
        raise ValueError("reset cycle evidence does not prove synchronous clearing and release")

    latencies = [row["latency_cycles"] for row in normalized_rows]
    return {
        "schema_version": SCHEMA_VERSION,
        "stream_vectors": count,
        "input_count": count,
        "first_accept_cycle": first_cycle,
        "last_accept_cycle": last_cycle,
        "input_interval_cycles": 1,
        "input_valid_cycles": input_valid_cycles,
        "idle_input_cycles": 0,
        "input_throughput_elements_per_cycle": 1.0,
        "output_throughput_elements_per_cycle": 1.0,
        "output_duty_cycle": count / (expected_probe_end - first_cycle + 1),
        "latency_cycles_min": min(latencies),
        "latency_cycles_max": max(latencies),
        "valid_cycles": valid_cycles,
        "valid_gaps": 0,
        "reset_clears_valid_out": True,
        "reset_assertion_cycle": assertion,
        "reset_clearing_cycle": clearing,
        "reset_release_cycle": release,
        "rows": normalized_rows,
        "records": records,
    }


def validate_stream_against_accuracy(
    stream: dict, trace: AccuracyTrace, rows: tuple[RowVector, ...]
) -> None:
    count = sum(row.length for row in rows)
    if trace.outputs_raw.size != count or len(stream["records"]) != count:
        raise ValueError("stream and accuracy record counts differ")
    stream_outputs = np.asarray([record[5] for record in stream["records"]], dtype=np.int64)
    if not np.array_equal(stream_outputs, trace.outputs_raw):
        raise ValueError("stream probability is misaligned with the accuracy trace")
    stream_latencies: list[int] = []
    for row, summary in zip(rows, stream["rows"]):
        stream_latencies.extend([summary["latency_cycles"]] * row.length)
    if not np.array_equal(np.asarray(stream_latencies, dtype=np.int64), trace.latencies):
        raise ValueError("stream row latency is misaligned with the accuracy trace")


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
        "nextpnr-ecp5", "--25k", "--package", args.package,
        "--json", str(synth_json), "--textcfg", str(textcfg),
        "--report", str(report_path), "--freq", str(args.freq),
        "--timing-allow-fail", "--seed", str(selected_seed),
        "--lpf-allow-unconstrained",
    ]


def _source_key(path: Path, experiment: Path) -> str:
    try:
        return str(path.relative_to(experiment))
    except ValueError:
        return str(path.resolve())


def _validated_seeds(raw_seeds) -> tuple[int, ...]:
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
    return seeds


def measure(args: argparse.Namespace) -> dict:
    experiment = args.experiment.resolve()
    if not experiment.is_dir():
        raise ValueError(f"experiment directory does not exist: {experiment}")
    metrics_path = experiment / "metrics.json"
    metrics_path.unlink(missing_ok=True)
    metrics_path.with_suffix(".json.tmp").unlink(missing_ok=True)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", args.top):
        raise ValueError("top must be a Verilog identifier")
    seeds = _validated_seeds(getattr(args, "seeds", (1,)))
    if not math.isfinite(args.freq) or args.freq <= 0:
        raise ValueError("frequency must be finite and positive")
    if args.min_fmax is not None and (
        not math.isfinite(args.min_fmax) or args.min_fmax <= 0
    ):
        raise ValueError("minimum Fmax must be finite and positive")
    for name in (
        "max_kl_divergence", "max_probability_error", "max_probability_mse"
    ):
        value = getattr(args, name, None)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")

    rtl_files = sorted(
        path for path in (experiment / "rtl").glob("*")
        if path.is_file() and path.suffix in {".sv", ".v"}
    )
    tb_files = sorted(
        path for path in (experiment / "tb").glob("*")
        if path.is_file() and path.suffix in {".cpp", ".cc", ".cxx"}
    )
    if not rtl_files:
        raise ValueError(f"no RTL files under {experiment / 'rtl'}")
    if not tb_files:
        raise ValueError(f"no C++ testbench files under {experiment / 'tb'}")
    rows = generate_vectors()
    fixture_reference = getattr(args, "fixture_reference", None)
    if fixture_reference is None:
        reference = stable_softmax
        reference_metadata = {
            "kind": "builtin_fp64_stable_softmax",
            "research_use": True,
            "path": None,
            "sha256": sha256(PROFILE_PATH),
            "kl_base": "natural_log",
            "kl_epsilon": KL_EPSILON,
        }
        reference_path = None
    else:
        reference_path = fixture_reference.resolve()
        reference = load_fixture_reference(reference_path)
        reference_metadata = {
            "kind": "explicit_fixture_override",
            "research_use": False,
            "path": _source_key(reference_path, experiment),
            "sha256": sha256(reference_path),
            "kl_base": "natural_log",
            "kl_epsilon": KL_EPSILON,
        }
    for tool in ("verilator", "yosys", "nextpnr-ecp5"):
        require_tool(tool)

    build = experiment / "obj_dir"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir()
    versions = {
        "verilator": tool_version("verilator", build / "version-verilator.log"),
        "yosys": tool_version("yosys", build / "version-yosys.log"),
        "nextpnr-ecp5": tool_version("nextpnr-ecp5", build / "version-nextpnr-ecp5.log"),
    }
    vector_path = build / "vectors.tsv"
    write_vectors(vector_path, rows)
    if read_vectors(vector_path) != rows:
        raise ValueError("generated vector file failed its round-trip check")

    verilator_dir = build / "verilator"
    verilator_command = [
        "verilator", "--cc", "--exe", "--build", "--build-jobs", "1",
        "--assert", "--top-module", args.top, "--prefix", "Vdut",
        "--Mdir", str(verilator_dir), "-CFLAGS", "-std=c++17 -O2",
        "-o", "dut_sim",
        *(str(path.resolve()) for path in rtl_files),
        *(str(path.resolve()) for path in tb_files),
    ]
    run_eda(verilator_command, build / "verilator.log", cwd=experiment)
    trace_path = build / "accuracy-trace.tsv"
    stream_report_path = build / "stream-report.json"
    simulation_command = [
        str(verilator_dir / "dut_sim"),
        f"+vectors={vector_path}",
        f"+stream_report={stream_report_path}",
    ]
    run_simulation(
        simulation_command, build / "simulation.log", trace_path, cwd=experiment
    )
    if not stream_report_path.is_file():
        raise ValueError("simulation did not emit the required stream report")
    trace = parse_simulation(trace_path, rows)
    stream = parse_stream_report(stream_report_path, rows)
    validate_stream_against_accuracy(stream, trace, rows)
    accuracy = compute_probability_metrics(trace.outputs_raw, rows, reference=reference)
    apply_accuracy_limits(accuracy, args)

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
        "stat\ncheck -assert\n",
        encoding="utf-8",
    )
    yosys_command = ["yosys", "-s", str(synth_script)]
    run_eda(yosys_command, build / "yosys.log", cwd=experiment)
    resources = parse_yosys_resources(build / "yosys.log")

    seed_fmax: list[tuple[int, float]] = []
    nextpnr_commands: dict[str, str] = {}
    routing_evidence: dict[str, dict[str, str]] = {}
    for seed in seeds:
        textcfg = build / f"seed-{seed}.config"
        pnr_report = build / f"nextpnr-seed-{seed}-report.json"
        pnr_log = build / f"nextpnr-seed-{seed}.log"
        command = make_nextpnr_command(args, synth_json, textcfg, pnr_report, seed=seed)
        run_eda(command, pnr_log, cwd=experiment)
        seed_fmax.append((seed, parse_nextpnr_fmax(pnr_report, pnr_log, args.min_fmax)))
        nextpnr_commands[str(seed)] = shlex.join(command)
        routing_evidence[str(seed)] = {
            "report_sha256": sha256(pnr_report),
            "log_sha256": sha256(pnr_log),
            "textcfg_sha256": sha256(textcfg),
        }
    timing = aggregate_fmax(seed_fmax)

    source_paths = [*rtl_files, *tb_files]
    if reference_path is not None:
        source_paths.append(reference_path)
    latency = stream["latency_cycles_max"]
    fmax = timing["median"]
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "oracle_sha256": sha256(PROFILE_PATH),
        "experiment": experiment.name,
        "top": args.top,
        "status": "pass",
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds").replace("+00:00", "Z"),
        "target": {
            "device": "ECP5-25K",
            "package": args.package,
            "frequency_mhz": args.freq,
            "seeds": list(seeds),
            "min_fmax_mhz": args.min_fmax,
        },
        "input": {
            "logit_encoding": "signed Q8.8",
            "probability_encoding": "unsigned Q8.8",
            "width": INPUT_WIDTH,
            "scale": FIXED_POINT_SCALE,
            "row_lengths": list(ROW_LENGTHS),
            "row_length_sequence": [row.length for row in rows],
            "regimes": list(REGIMES),
            "regime_sequence": [row.regime for row in rows],
            "seeds": [row.seed for row in rows],
            "rows": len(rows),
            "logits": sum(row.length for row in rows),
            "vectors_sha256": sha256(vector_path),
        },
        "verification": {
            "simulation_returncode": 0,
            "accuracy_records": int(trace.outputs_raw.size),
            "stream_records": len(stream["records"]),
            "row_lengths": [row.length for row in rows],
            "ii": 1,
            "back_to_back": True,
            "input_interval_cycles": stream["input_interval_cycles"],
            "idle_input_cycles": stream["idle_input_cycles"],
            "valid_gaps": stream["valid_gaps"],
            "reset_clears_valid_out": stream["reset_clears_valid_out"],
            "reset_assertion_cycle": stream["reset_assertion_cycle"],
            "reset_clearing_cycle": stream["reset_clearing_cycle"],
            "reset_release_cycle": stream["reset_release_cycle"],
            "input_throughput_elements_per_cycle": stream[
                "input_throughput_elements_per_cycle"
            ],
            "output_throughput_elements_per_cycle": stream[
                "output_throughput_elements_per_cycle"
            ],
            "output_duty_cycle": stream["output_duty_cycle"],
            "stream_report_sha256": sha256(stream_report_path),
            "rows": stream["rows"],
        },
        "accuracy": accuracy,
        "reference": reference_metadata,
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
            "stream_report_sha256": sha256(stream_report_path),
            "vectors_sha256": sha256(vector_path),
            "synth_netlist_sha256": sha256(synth_json),
        },
        "routing_evidence": routing_evidence,
        "timing": timing,
        "eda_timeout_seconds": EDA_TIMEOUT_SECONDS,
        "LUT": resources["LUT"],
        "FF": resources["FF"],
        "DSP": resources["DSP"],
        "Fmax": fmax,
        "latency": latency,
        "latency_cycles_min": stream["latency_cycles_min"],
        "latency_cycles_max": stream["latency_cycles_max"],
        "throughput": {
            "input_elements_per_cycle": 1.0,
            "output_elements_per_cycle": 1.0,
            "input_melements_per_second": fmax,
            "output_melements_per_second": fmax * stream["output_duty_cycle"],
            "output_duty_cycle": stream["output_duty_cycle"],
        },
    }
    cleanup_artifacts(experiment, build)
    write_metrics(metrics_path, metrics)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="experiment directory")
    parser.add_argument("--top", required=True, help="RTL top module name")
    parser.add_argument(
        "--fixture-reference", type=Path, default=None,
        help="SHA-256-bound uniform self-test reference; never for research",
    )
    parser.add_argument("--package", default="CABGA381", help="ECP5 package")
    parser.add_argument(
        "--freq", type=float, default=100.0,
        help="nextpnr clock constraint in MHz (default: 100.0)",
    )
    parser.add_argument(
        "--seeds", type=parse_seed_list, default=(1,), metavar="SEEDS",
        help="predeclared comma-separated nextpnr seeds (default: 1)",
    )
    parser.add_argument(
        "--min-fmax", type=float, default=None,
        help="optional explicit achieved-Fmax predicate applied to every seed",
    )
    parser.add_argument("--max-kl-divergence", type=float, default=None)
    parser.add_argument("--max-probability-error", type=float, default=None)
    parser.add_argument("--max-probability-mse", type=float, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        metrics = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"streaming_softmax.py: {error}", file=sys.stderr)
        return 1
    aggregate = metrics["accuracy"]["aggregate"]
    print(
        f"pass {metrics['experiment']} "
        f"LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
        f"Fmax_median={metrics['timing']['median']}MHz "
        f"latency_max={metrics['latency_cycles_max']} II=1 "
        f"KL={aggregate['KL_divergence']} "
        f"MaxProbErr={aggregate['max_probability_error']} "
        f"ProbMSE={aggregate['probability_MSE']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
