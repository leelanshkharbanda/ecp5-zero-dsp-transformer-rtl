#!/usr/bin/env python3
"""Immutable 64-element streaming RMSNorm ECP5 oracle.

The built-in research reference is stable FP64 RMSNorm with epsilon 1e-6.
The only reference override is a SHA-256-bound identity fixture reserved for
plumbing proof; its metrics are marked research_use=false.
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


PROFILE_NAME = "streaming_rmsnorm"
PROFILE_PATH = Path(__file__).resolve()
EDA_TIMEOUT_SECONDS = 60
INPUT_WIDTH = 16
FIXED_POINT_SCALE = 256.0
VECTOR_LENGTH = 64
REGIMES = ("normal", "outlier", "near_zero", "low_variance")
VECTOR_SEEDS = {
    "normal": 6401,
    "outlier": 6402,
    "near_zero": 6403,
    "low_variance": 6404,
}
OUTLIER_SCALE = 10.0
OUTLIER_CHANNELS = (0, 7, 15, 23, 31, 39, 47, 55)
EPSILON = 1e-6
SELF_TEST_REFERENCE_SHA256 = (
    "ce942ff4a1c1554b8b80099c6c70ffd38fd0bb6ba6647263c63c53c20dca710d"
)
INT16_MIN = -32768
INT16_MAX = 32767
MAX_LATENCY = 1_000_000
SCHEMA_VERSION = 1
Reference = Callable[..., np.ndarray]


@dataclass(frozen=True)
class RmsVector:
    index: int
    length: int
    regime: str
    seed: int
    inputs: tuple[int, ...]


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


def generate_vectors() -> tuple[RmsVector, ...]:
    normal_rng = np.random.default_rng(VECTOR_SEEDS["normal"])
    normal = list(_quantize(normal_rng.normal(0.0, 1.0, VECTOR_LENGTH)))
    outlier_rng = np.random.default_rng(VECTOR_SEEDS["outlier"])
    outlier_base = _quantize(outlier_rng.normal(0.0, 1.0, VECTOR_LENGTH))
    outlier = list(outlier_base)
    for channel in OUTLIER_CHANNELS:
        scaled = outlier_base[channel] * int(OUTLIER_SCALE)
        if not INT16_MIN <= scaled <= INT16_MAX:
            raise ValueError("generated 10x outlier channel exceeds signed Q8.8")
        outlier[channel] = scaled

    near_zero_rng = np.random.default_rng(VECTOR_SEEDS["near_zero"])
    near_zero_values = np.clip(
        near_zero_rng.normal(0.0, 1.0 / FIXED_POINT_SCALE, VECTOR_LENGTH),
        -2.0 / FIXED_POINT_SCALE,
        2.0 / FIXED_POINT_SCALE,
    )
    near_zero = list(_quantize(near_zero_values))
    near_zero[:8] = [0, 1, -1, 2, -2, 0, 1, -1]

    low_variance_rng = np.random.default_rng(VECTOR_SEEDS["low_variance"])
    low_variance_values = 2.0 / FIXED_POINT_SCALE + low_variance_rng.normal(
        0.0, 0.125 / FIXED_POINT_SCALE, VECTOR_LENGTH
    )
    low_variance = list(_quantize(low_variance_values))
    low_variance[:8] = [2, 2, 3, 2, 2, 2, 3, 2]

    vectors: list[RmsVector] = []
    for regime, inputs in (
        ("normal", normal),
        ("outlier", outlier),
        ("near_zero", near_zero),
        ("low_variance", low_variance),
    ):
        vectors.append(
            RmsVector(
                index=len(vectors),
                length=VECTOR_LENGTH,
                regime=regime,
                seed=VECTOR_SEEDS[regime],
                inputs=tuple(inputs),
            )
        )
    return tuple(vectors)


def write_vectors(path: Path, vectors: tuple[RmsVector, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        output.write("vector_index\tvector_length\tregime\tseed\telement\tinput\n")
        for vector in vectors:
            for element, value in enumerate(vector.inputs):
                output.write(
                    f"{vector.index}\t{vector.length}\t{vector.regime}\t{vector.seed}\t"
                    f"{element}\t{value}\n"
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


def read_vectors(path: Path) -> tuple[RmsVector, ...]:
    grouped: dict[int, list[int]] = {}
    metadata: dict[int, tuple[int, str, int]] = {}
    with path.open("r", encoding="utf-8") as source:
        header = source.readline().rstrip("\n").split("\t")
        if header != ["vector_index", "vector_length", "regime", "seed", "element", "input"]:
            raise ValueError("vector file has an invalid header")
        for line_number, line in enumerate(source, start=2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                raise ValueError(f"vector line {line_number} must contain six TSV fields")
            try:
                vector_index, length, regime, seed, element, value = fields
                vector_index, length, seed, element, value = map(
                    int, (vector_index, length, seed, element, value)
                )
            except ValueError as error:
                raise ValueError(f"vector line {line_number} is not valid TSV") from error
            if length != VECTOR_LENGTH or regime not in REGIMES:
                raise ValueError(f"vector line {line_number} has invalid vector metadata")
            if seed != VECTOR_SEEDS[regime]:
                raise ValueError(f"vector line {line_number} has an unexpected seed")
            if vector_index < 0 or vector_index > len(metadata):
                raise ValueError(f"vector line {line_number} has a duplicate or out-of-order vector")
            if element != len(grouped.setdefault(vector_index, [])):
                raise ValueError(f"vector line {line_number} has a duplicate or dropped element")
            metadata[vector_index] = (length, regime, seed)
            grouped[vector_index].append(_int16(value, f"vector line {line_number} input"))
    expected = generate_vectors()
    if len(grouped) != len(expected):
        raise ValueError(f"vector file must contain {len(expected)} vectors")
    vectors: list[RmsVector] = []
    for vector in expected:
        length, regime, seed = metadata[vector.index]
        if (length, regime, seed) != (vector.length, vector.regime, vector.seed):
            raise ValueError(f"vector {vector.index} metadata does not match the profile")
        if tuple(grouped[vector.index]) != vector.inputs:
            raise ValueError(f"vector {vector.index} inputs do not match the profile")
        vectors.append(vector)
    return tuple(vectors)


def stable_rmsnorm(values: np.ndarray, epsilon: float = EPSILON) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size != VECTOR_LENGTH:
        raise ValueError(f"RMSNorm input must be a {VECTOR_LENGTH}-element vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("RMSNorm input must contain finite FP64 values")
    if (
        not isinstance(epsilon, (int, float))
        or isinstance(epsilon, bool)
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("RMSNorm epsilon must be finite and positive")
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        return np.zeros(VECTOR_LENGTH, dtype=np.float64)
    root_epsilon = math.sqrt(epsilon)
    if scale >= root_epsilon:
        scaled = values / scale
        mean_square = float(np.mean(np.square(scaled), dtype=np.float64))
        denominator = math.sqrt(mean_square + (root_epsilon / scale) ** 2)
        normalized = scaled / denominator
    else:
        scaled = values / root_epsilon
        mean_square = float(np.mean(np.square(scaled), dtype=np.float64))
        normalized = scaled / math.sqrt(1.0 + mean_square)
    if not np.all(np.isfinite(normalized)):
        raise ValueError("RMSNorm reference produced nonfinite values")
    return normalized.astype(np.float64, copy=False)


def load_reference(path: Path) -> Reference:
    if not path.is_file():
        raise ValueError(f"missing reference model: {path}")
    spec = importlib.util.spec_from_file_location("streaming_rmsnorm_fixture_reference", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load reference model: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = getattr(module, "reference", None)
    if not callable(reference):
        raise ValueError(f"{path} must define reference(values, epsilon)")
    return reference


def load_fixture_reference(path: Path) -> Reference:
    if sha256(path) != SELF_TEST_REFERENCE_SHA256:
        raise ValueError(
            "fixture reference SHA-256 does not match the immutable identity self-test"
        )
    return load_reference(path)


def cosine_similarity(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if expected.shape != actual.shape or expected.ndim != 1 or expected.size == 0:
        raise ValueError("cosine similarity inputs must be matching nonempty vectors")
    if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(actual)):
        raise ValueError("cosine similarity inputs must be finite")
    expected_scale = float(np.max(np.abs(expected)))
    actual_scale = float(np.max(np.abs(actual)))
    if expected_scale == 0.0 and actual_scale == 0.0:
        return 1.0
    if expected_scale == 0.0 or actual_scale == 0.0:
        return 0.0
    expected_scaled = expected / expected_scale
    actual_scaled = actual / actual_scale
    denominator = math.sqrt(
        float(np.dot(expected_scaled, expected_scaled))
        * float(np.dot(actual_scaled, actual_scaled))
    )
    cosine = float(np.dot(expected_scaled, actual_scaled)) / denominator
    return max(-1.0, min(1.0, cosine))


def _raw_outputs(outputs_raw) -> np.ndarray:
    raw = np.asarray(outputs_raw)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("outputs must be a nonempty vector")
    if raw.dtype.kind not in {"i", "u"}:
        raise ValueError("outputs must contain signed Q8.8 integer codes")
    outputs = raw.astype(np.int64)
    if np.any((outputs < INT16_MIN) | (outputs > INT16_MAX)):
        raise ValueError("output RMSNorm codes must be within signed int16")
    return outputs


def compute_vector_metrics(
    outputs_raw,
    vectors: tuple[RmsVector, ...],
    reference: Reference | None = None,
    epsilon: float = EPSILON,
) -> dict:
    outputs = _raw_outputs(outputs_raw)
    selected_reference = stable_rmsnorm if reference is None else reference
    expected_count = sum(vector.length for vector in vectors)
    if outputs.size != expected_count:
        raise ValueError(f"expected {expected_count} output records, received {outputs.size}")
    if not vectors:
        raise ValueError("at least one RMSNorm vector is required")
    per_vector: list[dict] = []
    squared_errors: list[np.ndarray] = []
    absolute_errors: list[np.ndarray] = []
    offset = 0
    for vector in vectors:
        values = np.asarray(vector.inputs, dtype=np.float64) / FIXED_POINT_SCALE
        expected = np.asarray(selected_reference(values, epsilon=epsilon), dtype=np.float64)
        if expected.shape != values.shape:
            raise ValueError(f"reference output shape does not match vector {vector.index}")
        if not np.all(np.isfinite(expected)):
            raise ValueError(f"reference vector {vector.index} outputs must be finite")
        actual = outputs[offset:offset + vector.length].astype(np.float64) / FIXED_POINT_SCALE
        error = actual - expected
        squared_errors.append(np.square(error, dtype=np.float64))
        absolute_errors.append(np.abs(error))
        metrics = {
            "vector_index": vector.index,
            "vector_length": vector.length,
            "regime": vector.regime,
            "seed": vector.seed,
            "elements": int(expected.size),
            "vector_MSE": float(np.mean(np.square(error), dtype=np.float64)),
            "vector_max_abs_error": float(np.max(np.abs(error))),
            "cosine_similarity": cosine_similarity(expected, actual),
        }
        per_vector.append(metrics)
        offset += vector.length
    count = sum(vector.length for vector in vectors)
    squared_error = np.concatenate(squared_errors)
    absolute_error = np.concatenate(absolute_errors)
    worst_mse_index = max(
        range(len(per_vector)), key=lambda index: per_vector[index]["vector_MSE"]
    )
    worst_max_index = max(
        range(len(per_vector)),
        key=lambda index: per_vector[index]["vector_max_abs_error"],
    )
    worst_cosine_index = min(
        range(len(per_vector)), key=lambda index: per_vector[index]["cosine_similarity"]
    )
    aggregate = {
        "vectors": len(vectors),
        "elements": count,
        "MSE": float(np.sum(squared_error, dtype=np.float64) / count),
        "max_abs_error": float(np.max(absolute_error)),
        "mean_vector_MSE": float(
            np.mean([metrics["vector_MSE"] for metrics in per_vector], dtype=np.float64)
        ),
        "minimum_cosine_similarity": min(
            metrics["cosine_similarity"] for metrics in per_vector
        ),
        "worst_vector_MSE": per_vector[worst_mse_index]["vector_MSE"],
        "worst_vector_max_abs_error": per_vector[worst_max_index]["vector_max_abs_error"],
        "worst_cosine_similarity": per_vector[worst_cosine_index]["cosine_similarity"],
        "worst_mse_vector_index": worst_mse_index,
        "worst_max_abs_error_vector_index": worst_max_index,
        "worst_cosine_vector_index": worst_cosine_index,
    }
    return {
        "epsilon": epsilon,
        "per_vector": per_vector,
        "aggregate": aggregate,
    }


def apply_accuracy_limits(accuracy: dict, args: argparse.Namespace) -> None:
    groups = [("aggregate", accuracy["aggregate"])]
    groups.extend(
        (f"vector {metrics['vector_index']}", metrics)
        for metrics in accuracy["per_vector"]
    )
    for group_name, metrics in groups:
        mse_name = "MSE" if group_name == "aggregate" else "vector_MSE"
        max_name = "max_abs_error" if group_name == "aggregate" else "vector_max_abs_error"
        cosine_name = (
            "minimum_cosine_similarity"
            if group_name == "aggregate"
            else "cosine_similarity"
        )
        for metric_name, limit_name, comparison in (
            (mse_name, "max_vector_mse", "max"),
            (max_name, "max_vector_max_abs_error", "max"),
            (cosine_name, "min_cosine_similarity", "min"),
        ):
            limit = getattr(args, limit_name, None)
            if limit is None:
                continue
            failed = metrics[metric_name] > limit if comparison == "max" else metrics[metric_name] < limit
            if failed:
                relation = "exceeds" if comparison == "max" else "is below"
                raise ValueError(
                    f"{group_name} {metric_name}={metrics[metric_name]} "
                    f"{relation} limit {limit}"
                )


def parse_simulation(trace_path: Path, vectors: tuple[RmsVector, ...]) -> AccuracyTrace:
    expected_count = sum(vector.length for vector in vectors)
    outputs: list[int] = []
    latencies: list[int] = []
    with trace_path.open("r", encoding="utf-8") as trace:
        for line_number, line in enumerate(trace, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5:
                raise ValueError(
                    f"trace line {line_number} must contain vector, element, input, output, latency"
                )
            try:
                vector_index, element, value, output, latency = map(int, fields)
            except ValueError as error:
                raise ValueError(f"trace line {line_number} is not integer TSV") from error
            flat_index = len(outputs)
            if flat_index >= expected_count:
                raise ValueError(f"expected {expected_count} accuracy records, received more")
            remaining = flat_index
            expected_vector = vectors[0]
            for vector in vectors:
                if remaining < vector.length:
                    expected_vector = vector
                    break
                remaining -= vector.length
            if vector_index != expected_vector.index or element != remaining:
                raise ValueError(
                    f"trace line {line_number} has a dropped, duplicate, or misaligned element"
                )
            if value != expected_vector.inputs[remaining]:
                raise ValueError(f"trace line {line_number} input does not match the vector file")
            _int16(output, f"trace line {line_number} output")
            if not 0 <= latency <= MAX_LATENCY:
                raise ValueError(f"trace line {line_number} has invalid element latency")
            outputs.append(output)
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


def parse_stream_report(report_path: Path, vectors: tuple[RmsVector, ...]) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("stream report must be a JSON object")
    required = {
        "schema_version", "input_count", "first_accept_cycle", "last_accept_cycle",
        "input_interval_cycles", "input_valid_cycles", "vector_lengths", "vectors",
        "valid_cycles", "records", "probe_end_cycle", "reset",
    }
    missing = sorted(required.difference(report))
    if missing:
        raise ValueError(f"stream report is missing required fields: {missing}")
    if _integer(report["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported stream report schema_version")
    count = sum(vector.length for vector in vectors)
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
    raw_vector_lengths = report["vector_lengths"]
    if (
        not isinstance(raw_vector_lengths, list)
        or any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in raw_vector_lengths
        )
        or raw_vector_lengths != [vector.length for vector in vectors]
    ):
        raise ValueError("stream vector length sequence does not match the vector file")

    raw_vectors = report["vectors"]
    if not isinstance(raw_vectors, list) or len(raw_vectors) != len(vectors):
        raise ValueError("stream vectors must contain one summary per input vector")
    normalized_vectors: list[dict] = []
    input_offset = 0
    previous_last_output = -1
    for index, (vector, raw_summary) in enumerate(zip(vectors, raw_vectors)):
        if not isinstance(raw_summary, dict):
            raise ValueError(f"stream vector {index} summary must be an object")
        for key in (
            "vector_index", "vector_length", "regime", "seed", "first_accept_cycle",
            "last_accept_cycle", "first_output_cycle", "last_output_cycle",
            "latency_cycles_min", "latency_cycles_max", "output_interval_cycles",
        ):
            _required(raw_summary, key, f"stream vector {index}")
        summary_index = _integer(raw_summary["vector_index"], "vector index", 0)
        summary_length = _integer(raw_summary["vector_length"], "vector length", 1)
        summary_seed = _integer(raw_summary["seed"], "vector seed", 0)
        if (
            summary_index != vector.index
            or summary_length != vector.length
            or raw_summary["regime"] != vector.regime
            or summary_seed != vector.seed
        ):
            raise ValueError(f"stream vector {index} metadata or vector length is wrong")
        expected_first_accept = first_cycle + input_offset
        expected_last_accept = expected_first_accept + vector.length - 1
        if (
            _integer(raw_summary["first_accept_cycle"], "vector first accept", 0)
            != expected_first_accept
            or _integer(raw_summary["last_accept_cycle"], "vector last accept", 0)
            != expected_last_accept
        ):
            raise ValueError(f"stream vector {index} has dropped, duplicate, or gapped inputs")
        first_output = _integer(raw_summary["first_output_cycle"], "vector first output", 0)
        last_output = _integer(raw_summary["last_output_cycle"], "vector last output", 0)
        latency_min = _integer(raw_summary["latency_cycles_min"], "vector minimum latency", 0)
        latency_max = _integer(raw_summary["latency_cycles_max"], "vector maximum latency", 0)
        if latency_max > MAX_LATENCY or latency_min > latency_max:
            raise ValueError(f"stream vector {index} latency is outside the valid range")
        if last_output != first_output + vector.length - 1:
            raise ValueError(f"stream vector {index} has an output gap or wrong element count")
        if _integer(raw_summary["output_interval_cycles"], "vector output interval", 1) != 1:
            raise ValueError(f"stream vector {index} output interval does not prove II=1")
        if first_output <= previous_last_output:
            raise ValueError("stream output vectors overlap or are out of order")
        previous_last_output = last_output
        normalized_vectors.append(dict(raw_summary))
        input_offset += vector.length

    raw_records = report["records"]
    if not isinstance(raw_records, list) or len(raw_records) != count:
        raise ValueError(f"stream records count must equal input_count {count}")
    records: list[tuple[int, int, int, int, int, int]] = []
    observed_latencies: list[list[int]] = [[] for _ in vectors]
    for index, raw_record in enumerate(raw_records):
        if not isinstance(raw_record, list) or len(raw_record) != 6:
            raise ValueError(f"stream record {index} must contain six integers")
        accept_cycle, vector_index, element, value, output_cycle, output = (
            _integer(
                item,
                f"record {index} field {field}",
                0 if field in {0, 1, 2, 4} else None,
            )
            for field, item in enumerate(raw_record)
        )
        remaining = index
        expected_vector = vectors[0]
        for vector in vectors:
            if remaining < vector.length:
                expected_vector = vector
                break
            remaining -= vector.length
        if accept_cycle != first_cycle + index:
            raise ValueError(f"stream record {index} accept cycle is duplicated, gapped, or out of order")
        if vector_index != expected_vector.index or element != remaining:
            raise ValueError(f"stream record {index} has a dropped, duplicate, or misaligned element")
        if value != expected_vector.inputs[remaining]:
            raise ValueError(f"stream record {index} input does not match the vector file")
        if output_cycle < accept_cycle:
            raise ValueError(f"stream record {index} has a premature output before input acceptance")
        expected_output = normalized_vectors[vector_index]["first_output_cycle"] + remaining
        if output_cycle != expected_output:
            raise ValueError(f"stream record {index} output cycle is misaligned")
        _int16(output, f"stream record {index} output")
        observed_latencies[vector_index].append(output_cycle - accept_cycle)
        records.append((accept_cycle, vector_index, element, value, output_cycle, output))
    for index, (summary, latencies) in enumerate(zip(normalized_vectors, observed_latencies)):
        if summary["latency_cycles_min"] != min(latencies):
            raise ValueError(f"stream vector {index} minimum latency is inconsistent with records")
        if summary["latency_cycles_max"] != max(latencies):
            raise ValueError(f"stream vector {index} maximum latency is inconsistent with records")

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

    latencies = [record[4] - record[0] for record in records]
    probe_span = expected_probe_end - first_cycle + 1
    output_span = expected_valid_cycles[-1] - expected_valid_cycles[0] + 1
    output_throughput = count / output_span
    burst_throughput = count / probe_span
    return {
        "schema_version": SCHEMA_VERSION,
        "stream_vectors": len(vectors),
        "input_count": count,
        "first_accept_cycle": first_cycle,
        "last_accept_cycle": last_cycle,
        "input_interval_cycles": 1,
        "input_valid_cycles": input_valid_cycles,
        "idle_input_cycles": 0,
        "input_throughput_elements_per_cycle": 1.0,
        "output_throughput_elements_per_cycle": output_throughput,
        "output_duty_cycle": output_throughput,
        "burst_throughput_elements_per_cycle": burst_throughput,
        "latency_cycles_min": min(latencies),
        "latency_cycles_max": max(latencies),
        "valid_cycles": valid_cycles,
        "valid_gaps": 0,
        "reset_clears_valid_out": True,
        "reset_assertion_cycle": assertion,
        "reset_clearing_cycle": clearing,
        "reset_release_cycle": release,
        "vectors": normalized_vectors,
        "records": records,
    }


def validate_stream_against_accuracy(
    stream: dict, trace: AccuracyTrace, vectors: tuple[RmsVector, ...]
) -> None:
    count = sum(vector.length for vector in vectors)
    if trace.outputs_raw.size != count or len(stream["records"]) != count:
        raise ValueError("stream and accuracy record counts differ")
    stream_outputs = np.asarray([record[5] for record in stream["records"]], dtype=np.int64)
    if not np.array_equal(stream_outputs, trace.outputs_raw):
        raise ValueError("stream RMSNorm output is misaligned with the accuracy trace")
    stream_latencies = np.asarray(
        [record[4] - record[0] for record in stream["records"]], dtype=np.int64
    )
    if not np.array_equal(stream_latencies, trace.latencies):
        raise ValueError("stream element latency is misaligned with the accuracy trace")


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
    for name in ("max_vector_mse", "max_vector_max_abs_error"):
        value = getattr(args, name, None)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    min_cosine = getattr(args, "min_cosine_similarity", None)
    if min_cosine is not None and (
        not math.isfinite(min_cosine) or not -1.0 <= min_cosine <= 1.0
    ):
        raise ValueError("min_cosine_similarity must be finite and in [-1,1]")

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
    vectors = generate_vectors()
    fixture_reference = getattr(args, "fixture_reference", None)
    if fixture_reference is None:
        reference = stable_rmsnorm
        reference_metadata = {
            "kind": "builtin_fp64_stable_rmsnorm",
            "research_use": True,
            "path": None,
            "sha256": sha256(PROFILE_PATH),
            "epsilon": EPSILON,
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
            "epsilon": EPSILON,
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
    write_vectors(vector_path, vectors)
    if read_vectors(vector_path) != vectors:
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
    trace = parse_simulation(trace_path, vectors)
    stream = parse_stream_report(stream_report_path, vectors)
    validate_stream_against_accuracy(stream, trace, vectors)
    accuracy = compute_vector_metrics(trace.outputs_raw, vectors, reference=reference)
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
        "epsilon": EPSILON,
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
            "vector_lengths": [VECTOR_LENGTH],
            "vector_length_sequence": [vector.length for vector in vectors],
            "regimes": list(REGIMES),
            "regime_sequence": [vector.regime for vector in vectors],
            "seeds": [vector.seed for vector in vectors],
            "outlier_scale": OUTLIER_SCALE,
            "outlier_channels": list(OUTLIER_CHANNELS),
            "vectors": len(vectors),
            "elements": sum(vector.length for vector in vectors),
            "vectors_sha256": sha256(vector_path),
        },
        "verification": {
            "simulation_returncode": 0,
            "accuracy_records": int(trace.outputs_raw.size),
            "stream_records": len(stream["records"]),
            "vector_lengths": [vector.length for vector in vectors],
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
            "burst_throughput_elements_per_cycle": stream[
                "burst_throughput_elements_per_cycle"
            ],
            "output_duty_cycle": stream["output_duty_cycle"],
            "stream_report_sha256": sha256(stream_report_path),
            "vectors": stream["vectors"],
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
            "output_elements_per_cycle": stream["output_throughput_elements_per_cycle"],
            "input_melements_per_second": fmax,
            "output_melements_per_second": fmax * stream["output_duty_cycle"],
            "burst_elements_per_cycle": stream["burst_throughput_elements_per_cycle"],
            "burst_melements_per_second": (
                fmax * stream["burst_throughput_elements_per_cycle"]
            ),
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
        help="SHA-256-bound identity self-test reference; never for research",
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
    parser.add_argument("--max-vector-mse", type=float, default=None)
    parser.add_argument("--max-vector-max-abs-error", type=float, default=None)
    parser.add_argument("--min-cosine-similarity", type=float, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        metrics = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"streaming_rmsnorm.py: {error}", file=sys.stderr)
        return 1
    aggregate = metrics["accuracy"]["aggregate"]
    print(
        f"pass {metrics['experiment']} "
        f"LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
        f"Fmax_median={metrics['timing']['median']}MHz "
        f"latency_max={metrics['latency_cycles_max']} II=1 "
        f"MSE={aggregate['MSE']} MaxAE={aggregate['max_abs_error']} "
        f"min_cosine={aggregate['minimum_cosine_similarity']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
