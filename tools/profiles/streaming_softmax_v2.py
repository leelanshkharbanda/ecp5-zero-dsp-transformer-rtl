#!/usr/bin/env python3
"""E2Softmax v2 oracle with EBR gates and a pre-RTL model gate.

The immutable v1 profile remains the behavioral contract. This version defers
accuracy predicates until after measurement, records DP16KD as EBR, and always
publishes diagnostics. Probability codes remain unsigned Q8.8 at the DUT
boundary. Accuracy metrics normalize each row by its integer code sum and gate
zero-safe JSD, optional TV, MaxProbErr, and probability MSE. KL is diagnostic
only. metrics.json is published only after every gate passes.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.profiles import streaming_softmax as behavioral


PROFILE_NAME = "streaming_softmax_v2"
PROFILE_PATH = Path(__file__).resolve()
EDA_TIMEOUT_SECONDS = 60
SCHEMA_VERSION = 2
KL_NONNEGATIVE_TOLERANCE = 1e-12
JSD_NONNEGATIVE_TOLERANCE = 1e-12
ToolTimeout = behavioral.ToolTimeout
run_tool = behavioral.run_tool
sha256 = behavioral.sha256


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_yosys_cell_counts(log_path: Path) -> dict[str, int]:
    text = log_path.read_text(encoding="utf-8")
    markers = list(
        re.finditer(
            r"^[ \t]*(?:\d+(?:\.\d+)*\.[ \t]+)?Printing statistics\.[ \t]*$",
            text,
            flags=re.MULTILINE,
        )
    )
    if markers:
        text = text[markers[-1].end():]
    names = ("LUT4", "TRELLIS_COMB", "TRELLIS_FF", "MULT18X18D", "DP16KD")
    counts = {name: 0 for name in names}
    found = False
    for match in re.finditer(
        r"^[ \t]*(\d+)[ \t]+(LUT4|TRELLIS_COMB|TRELLIS_FF|MULT18X18D|DP16KD)[ \t]*$",
        text,
        flags=re.MULTILINE,
    ):
        counts[match.group(2)] = int(match.group(1))
        found = True
    if not found:
        raise ValueError(f"Yosys log has no final mapped cell counts: {log_path}")
    return counts


def parse_yosys_resources(log_path: Path) -> dict[str, int]:
    counts = parse_yosys_cell_counts(log_path)
    return {
        "LUT": counts["LUT4"] + counts["TRELLIS_COMB"],
        "FF": counts["TRELLIS_FF"],
        "DSP": counts["MULT18X18D"],
        "EBR": counts["DP16KD"],
    }


def _optional_nonnegative(name, value, integer=False):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and nonnegative")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _distribution_metrics(
    expected: np.ndarray, actual: np.ndarray, row_index: int
) -> tuple[float, float, float]:
    midpoint = (expected + actual) / 2.0
    expected_positive = expected > 0
    actual_positive = actual > 0
    jsd = float(
        np.sum(
            0.5
            * expected[expected_positive]
            * np.log(expected[expected_positive] / midpoint[expected_positive]),
            dtype=np.float64,
        )
        + np.sum(
            0.5
            * actual[actual_positive]
            * np.log(actual[actual_positive] / midpoint[actual_positive]),
            dtype=np.float64,
        )
    )
    if not math.isfinite(jsd):
        raise ValueError(f"row {row_index} JSD must be finite")
    if jsd < -JSD_NONNEGATIVE_TOLERANCE:
        raise ValueError(f"row {row_index} JSD must be nonnegative")
    jsd = max(0.0, jsd)
    tv = float(0.5 * np.sum(np.abs(expected - actual), dtype=np.float64))
    if not math.isfinite(tv) or not 0.0 <= tv <= 1.0:
        raise ValueError(f"row {row_index} TV distance must be finite and in [0,1]")
    kl = float(
        np.sum(
            expected[expected_positive]
            * (
                np.log(expected[expected_positive])
                - np.log(np.maximum(actual[expected_positive], behavioral.KL_EPSILON))
            ),
            dtype=np.float64,
        )
    )
    if not math.isfinite(kl):
        raise ValueError(f"row {row_index} KL divergence must be finite")
    if kl < -KL_NONNEGATIVE_TOLERANCE:
        raise ValueError(f"row {row_index} KL divergence must be nonnegative")
    return jsd, tv, max(0.0, kl)


def _row_metrics(expected: np.ndarray, codes: np.ndarray, row_index: int) -> dict:
    raw_code_sum = int(np.sum(codes, dtype=np.int64))
    if raw_code_sum == 0:
        raise ValueError(f"row {row_index} has zero total probability code mass")
    raw_probability_mass = raw_code_sum / behavioral.FIXED_POINT_SCALE
    normalization_factor = 1.0 / raw_probability_mass
    actual = codes.astype(np.float64) / raw_code_sum
    error = actual - expected
    jsd, tv, kl = _distribution_metrics(expected, actual, row_index)
    probability_sum = float(np.sum(actual, dtype=np.float64))
    return {
        "probabilities": int(expected.size),
        "JSD": jsd,
        "TV_distance": tv,
        "KL_divergence": kl,
        "kl_role": "diagnostic_only",
        "max_probability_error": float(np.max(np.abs(error))),
        "probability_MSE": float(np.mean(np.square(error), dtype=np.float64)),
        "probability_sum": probability_sum,
        "max_abs_probability_sum_error": abs(probability_sum - 1.0),
        "raw_code_sum": raw_code_sum,
        "raw_probability_mass": raw_probability_mass,
        "max_abs_raw_probability_mass_error": abs(raw_probability_mass - 1.0),
        "normalization_factor": normalization_factor,
        "normalized": True,
        "zero_probability_count": int(np.count_nonzero(actual == 0)),
    }


def _combine_metrics(row_metrics: list[dict]) -> dict:
    count = sum(row["probabilities"] for row in row_metrics)
    return {
        "rows": len(row_metrics),
        "probabilities": count,
        "JSD": float(sum(row["JSD"] for row in row_metrics)),
        "TV_distance": float(sum(row["TV_distance"] for row in row_metrics)),
        "KL_divergence": float(sum(row["KL_divergence"] for row in row_metrics)),
        "kl_role": "diagnostic_only",
        "max_probability_error": float(
            max(row["max_probability_error"] for row in row_metrics)
        ),
        "probability_MSE": float(
            sum(
                row["probability_MSE"] * row["probabilities"] for row in row_metrics
            )
            / count
        ),
        "probability_sum": float(sum(row["probability_sum"] for row in row_metrics)),
        "max_abs_probability_sum_error": float(
            max(row["max_abs_probability_sum_error"] for row in row_metrics)
        ),
        "raw_code_sum": int(sum(row["raw_code_sum"] for row in row_metrics)),
        "raw_probability_mass": float(
            sum(row["raw_probability_mass"] for row in row_metrics)
        ),
        "max_abs_raw_probability_mass_error": float(
            max(row["max_abs_raw_probability_mass_error"] for row in row_metrics)
        ),
        "normalized": all(row["normalized"] for row in row_metrics),
        "zero_probability_count": int(sum(row["zero_probability_count"] for row in row_metrics)),
    }


def compute_probability_metrics(
    outputs_raw,
    rows: tuple[behavioral.RowVector, ...],
    reference: behavioral.Reference | None = None,
) -> dict:
    outputs = behavioral._raw_outputs(outputs_raw)
    selected_reference = behavioral.stable_softmax if reference is None else reference
    expected_count = sum(row.length for row in rows)
    if outputs.size != expected_count:
        raise ValueError(f"expected {expected_count} probability records, received {outputs.size}")
    per_row: list[dict] = []
    offset = 0
    for row in rows:
        logits = np.asarray(row.logits, dtype=np.float64) / behavioral.FIXED_POINT_SCALE
        expected = np.asarray(selected_reference(logits), dtype=np.float64)
        if expected.shape != logits.shape:
            raise ValueError(f"reference output shape does not match row {row.index}")
        if not np.all(np.isfinite(expected)) or np.any((expected < 0) | (expected > 1)):
            raise ValueError(f"reference row {row.index} probabilities must be finite and in [0,1]")
        if not math.isclose(float(np.sum(expected, dtype=np.float64)), 1.0, abs_tol=1e-9):
            raise ValueError(f"reference row {row.index} probabilities must sum to one")
        codes = outputs[offset:offset + row.length]
        metrics = _row_metrics(expected, codes, row.index)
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
        "kl_epsilon": behavioral.KL_EPSILON,
        "kl_role": "diagnostic_only",
        "jsd_base": "natural_log",
        "jsd_midpoint": "(p+q)/2",
        "jsd_zero_safe": True,
        "tv_formula": "0.5*sum(abs(p-q))",
        "probability_encoding": "unsigned Q8.8",
        "accuracy_normalization": "per_row_integer_code_sum",
        "per_row": per_row,
        "per_length": per_length,
        "aggregate": _combine_metrics(per_row),
    }


def validate_gate_args(args: argparse.Namespace) -> None:
    for name in ("max_lut", "max_ff", "max_ebr", "max_dsp", "max_latency"):
        _optional_nonnegative(name, getattr(args, name, None), integer=True)
    for name in (
        "max_js_divergence", "max_tv_distance",
        "max_probability_error", "max_probability_mse",
    ):
        _optional_nonnegative(name, getattr(args, name, None))
    minimum_fmax = getattr(args, "min_fmax", None)
    if minimum_fmax is not None and (
        isinstance(minimum_fmax, bool)
        or not isinstance(minimum_fmax, (int, float))
        or not math.isfinite(minimum_fmax)
        or minimum_fmax <= 0
    ):
        raise ValueError("min_fmax must be finite and positive")


def accuracy_failures(accuracy: dict, args: argparse.Namespace) -> list[str]:
    groups = [("aggregate", accuracy["aggregate"])]
    groups.extend(
        (f"length_{length}", values)
        for length, values in accuracy["per_length"].items()
    )
    failures = []
    for scope, values in groups:
        for metric, argument in (
            ("JSD", "max_js_divergence"),
            ("TV_distance", "max_tv_distance"),
            ("max_probability_error", "max_probability_error"),
            ("probability_MSE", "max_probability_mse"),
        ):
            limit = getattr(args, argument, None)
            if limit is not None and values[metric] > limit:
                failures.append(f"accuracy.{scope}.{metric}")
    return failures


def evaluate_gates(metrics: dict, args: argparse.Namespace) -> tuple[list[str], list[dict]]:
    validate_gate_args(args)
    failures = []
    results = []

    def record(gate, measured, comparison, limit):
        passed = measured <= limit if comparison == "<=" else measured >= limit
        results.append(
            {
                "gate": gate,
                "measured": measured,
                "comparison": comparison,
                "limit": limit,
                "pass": passed,
            }
        )
        if not passed:
            failures.append(gate)

    for scope, values in [("aggregate", metrics["accuracy"]["aggregate"])] + [
        (f"length_{length}", values)
        for length, values in metrics["accuracy"]["per_length"].items()
    ]:
        for metric, argument in (
            ("JSD", "max_js_divergence"),
            ("TV_distance", "max_tv_distance"),
            ("max_probability_error", "max_probability_error"),
            ("probability_MSE", "max_probability_mse"),
        ):
            limit = getattr(args, argument, None)
            if limit is not None:
                record(f"accuracy.{scope}.{metric}", values[metric], "<=", limit)
    for resource in ("LUT", "FF", "DSP", "EBR"):
        limit = getattr(args, f"max_{resource.lower()}", None)
        if limit is not None:
            record(f"resources.{resource}", metrics[resource], "<=", limit)
    latency_limit = getattr(args, "max_latency", None)
    if latency_limit is not None:
        record("latency.max_cycles", metrics["latency"], "<=", latency_limit)
    minimum_fmax = getattr(args, "min_fmax", None)
    if minimum_fmax is not None:
        for result in metrics["timing"]["results"]:
            record(
                f"timing.seed_{result['seed']}.Fmax",
                result["Fmax"],
                ">=",
                minimum_fmax,
            )
    return failures, results


def finalize_rtl_result(experiment: Path, metrics: dict, args: argparse.Namespace) -> dict:
    failures, gate_results = evaluate_gates(metrics, args)
    status = "fail" if failures else "pass"
    diagnostics = dict(metrics)
    diagnostics.update(
        {
            "status": status,
            "stage": "rtl",
            "failed_gates": failures,
            "gate_results": gate_results,
            "metrics_published": not failures,
            "evidence": {
                "behavioral_contract_sha256": sha256(behavioral.PROFILE_PATH),
                "profile_sha256": sha256(PROFILE_PATH),
                "metrics_sha256": None,
            },
        }
    )
    metrics_path = experiment / "metrics.json"
    if failures:
        write_json_atomic(experiment / "diagnostics.json", diagnostics)
        metrics_path.unlink(missing_ok=True)
        raise ValueError("failed gates: " + ", ".join(failures))
    published = dict(metrics)
    published["failed_gates"] = []
    published["gate_results"] = gate_results
    try:
        write_json_atomic(metrics_path, published)
        diagnostics["evidence"]["metrics_sha256"] = sha256(metrics_path)
        write_json_atomic(experiment / "diagnostics.json", diagnostics)
    except BaseException:
        metrics_path.unlink(missing_ok=True)
        diagnostics["status"] = "fail"
        diagnostics["failed_gates"] = ["publication"]
        diagnostics["metrics_published"] = False
        write_json_atomic(experiment / "diagnostics.json", diagnostics)
        raise
    return published


def _load_model(path: Path):
    if not path.is_file():
        raise ValueError(f"missing integer model script: {path}")
    spec = importlib.util.spec_from_file_location("streaming_softmax_v2_model", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load integer model script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    function = getattr(module, "softmax_row", None)
    if not callable(function):
        raise ValueError(f"{path} must define softmax_row(logits,row_len)")
    return function


def model_worker_main(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    model_path = Path(request["model"])
    function = _load_model(model_path)
    vectors = json.loads(Path(request["vectors"]).read_text(encoding="utf-8"))
    outputs = []
    for row in vectors:
        values = function(list(row["logits"]), int(row["row_length"]))
        if not isinstance(values, list) or len(values) != row["row_length"]:
            raise ValueError("softmax_row must return one probability code per logit")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError("softmax_row must return integer probability codes")
        if any(not 0 <= value <= behavioral.PROBABILITY_MAX_CODE for value in values):
            raise ValueError("softmax_row returned a probability outside [0,256]")
        outputs.append(values)
    response = {
        "schema_version": SCHEMA_VERSION,
        "model_sha256": sha256(model_path),
        "function": "softmax_row",
        "outputs": outputs,
    }
    write_json_atomic(
        request_path.with_name("model-response.json"),
        response,
    )
    return 0


def run_model_worker(request: dict, run_dir: Path) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    request_path = run_dir / "model-request.json"
    write_json_atomic(request_path, request)
    command = [sys.executable, str(PROFILE_PATH), "--_model-worker", str(request_path)]
    run_tool(command, run_dir / "model.log", timeout=EDA_TIMEOUT_SECONDS)
    response_path = run_dir / "model-response.json"
    if not response_path.is_file():
        raise ValueError("integer model worker did not publish a response")
    response = json.loads(response_path.read_text(encoding="utf-8"))
    if response.get("model_sha256") != sha256(Path(request["model"])):
        raise ValueError("integer model response hash does not match the requested script")
    return response


def run_model_gate(args: argparse.Namespace, rows) -> dict:
    model = args.model_check.resolve()
    output = args.model_output.resolve()
    with tempfile.TemporaryDirectory(prefix="softmax-v2-model-") as temporary:
        run_dir = Path(temporary)
        vector_path = run_dir / "vectors.tsv"
        behavioral.write_vectors(vector_path, rows)
        vectors_sha256 = sha256(vector_path)
        request_vectors = [
            {"row_index": row.index, "row_length": row.length, "logits": list(row.logits)}
            for row in rows
        ]
        vectors_path = run_dir / "vectors.json"
        write_json_atomic(vectors_path, request_vectors)
        response = run_model_worker(
            {"model": str(model), "vectors": str(vectors_path)}, run_dir
        )
    outputs = np.asarray(
        [value for row in response["outputs"] for value in row], dtype=np.int64
    )
    accuracy = compute_probability_metrics(outputs, rows)
    failures = accuracy_failures(accuracy, args)
    per_row = []
    for row, values, measured in zip(rows, response["outputs"], accuracy["per_row"]):
        expected = behavioral.stable_softmax(
            np.asarray(row.logits, dtype=np.float64) / behavioral.FIXED_POINT_SCALE
        )
        per_row.append(
            {
                "row_index": row.index,
                "row_length": row.length,
                "regime": row.regime,
                "seed": row.seed,
                "inputs": list(row.logits),
                "outputs": values,
                "reference_probability_codes": [
                    int(value)
                    for value in np.clip(
                        np.rint(expected * behavioral.PROBABILITY_MAX_CODE),
                        0,
                        behavioral.PROBABILITY_MAX_CODE,
                    )
                ],
                "metrics": measured,
            }
        )
    result = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "oracle_sha256": sha256(PROFILE_PATH),
        "behavioral_contract_sha256": sha256(behavioral.PROFILE_PATH),
        "stage": "model",
        "status": "fail" if failures else "pass",
        "failed_gates": failures,
        "metrics_published": False,
        "timestamp_utc": timestamp(),
        "model": {
            "path": str(model),
            "sha256": sha256(model),
            "function": "softmax_row",
            "subprocess_timeout_seconds": EDA_TIMEOUT_SECONDS,
        },
        "input": {
            "row_lengths": list(behavioral.ROW_LENGTHS),
            "regime_sequence": [row.regime for row in rows],
            "seeds": [row.seed for row in rows],
            "logits": sum(row.length for row in rows),
            "vectors_sha256": vectors_sha256,
        },
        "accuracy": accuracy,
        "per_row": per_row,
        "evidence": {
            "profile_sha256": sha256(PROFILE_PATH),
            "behavioral_contract_sha256": sha256(behavioral.PROFILE_PATH),
            "model_sha256": sha256(model),
            "vectors_sha256": vectors_sha256,
        },
    }
    write_json_atomic(output, result)
    write_json_atomic(args.experiment.resolve() / "diagnostics.json", result)
    if failures:
        raise ValueError("failed gates: " + ", ".join(failures))
    return result


@contextmanager
def _measurement_overrides(args: argparse.Namespace):
    captured = {}

    def collect_accuracy(_accuracy, _args):
        return None

    def parse_resources(path):
        resources = parse_yosys_resources(path)
        captured["resources"] = resources
        captured["resource_cells"] = parse_yosys_cell_counts(path)
        return resources

    def capture_metrics(_path, metrics):
        captured["metrics"] = metrics

    originals = (
        behavioral.apply_accuracy_limits,
        behavioral.compute_probability_metrics,
        behavioral.parse_yosys_resources,
        behavioral.write_metrics,
    )
    behavioral.apply_accuracy_limits = collect_accuracy
    behavioral.compute_probability_metrics = compute_probability_metrics
    behavioral.parse_yosys_resources = parse_resources
    behavioral.write_metrics = capture_metrics
    try:
        yield captured
    finally:
        (
            behavioral.apply_accuracy_limits,
            behavioral.compute_probability_metrics,
            behavioral.parse_yosys_resources,
            behavioral.write_metrics,
        ) = originals


def _execution_failure(experiment: Path, error: BaseException) -> None:
    behavioral.cleanup_artifacts(experiment, experiment / "obj_dir")
    diagnostics = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "oracle_sha256": sha256(PROFILE_PATH),
        "behavioral_contract_sha256": sha256(behavioral.PROFILE_PATH),
        "stage": "rtl",
        "status": "fail",
        "failed_gates": ["execution"],
        "metrics_published": False,
        "timestamp_utc": timestamp(),
        "error": str(error),
        "evidence": {"profile_sha256": sha256(PROFILE_PATH)},
    }
    write_json_atomic(experiment / "diagnostics.json", diagnostics)


def measure(args: argparse.Namespace) -> dict:
    if args.experiment is None:
        if args.model_output is None:
            raise ValueError("experiment or --model-output is required")
        args = argparse.Namespace(
            **{**vars(args), "experiment": args.model_output.resolve().parent}
        )
    experiment = args.experiment.resolve()
    if not experiment.is_dir():
        if args.model_check is not None and args.top is None:
            experiment.mkdir(parents=True, exist_ok=True)
        else:
            raise ValueError(f"experiment directory does not exist: {experiment}")
    metrics_path = experiment / "metrics.json"
    diagnostics_path = experiment / "diagnostics.json"
    for path in (metrics_path, diagnostics_path):
        path.unlink(missing_ok=True)
        path.with_suffix(path.suffix + ".tmp").unlink(missing_ok=True)
    if args.model_output is not None:
        model_output = args.model_output.resolve()
        model_output.unlink(missing_ok=True)
        model_output.with_suffix(model_output.suffix + ".tmp").unlink(missing_ok=True)
    validate_gate_args(args)
    if args.model_output is not None:
        model_output = args.model_output.resolve()
        if model_output in {metrics_path.resolve(), diagnostics_path.resolve()}:
            raise ValueError("--model-output must not alias metrics.json or diagnostics.json")
    rows = behavioral.generate_vectors()
    if args.model_check is not None:
        if args.model_output is None:
            raise ValueError("--model-output is required with --model-check")
        try:
            run_model_gate(args, rows)
        except BaseException as error:
            if not diagnostics_path.exists():
                if args.model_output is not None:
                    write_json_atomic(
                        args.model_output.resolve(),
                        {
                            "schema_version": SCHEMA_VERSION,
                            "profile_name": PROFILE_NAME,
                            "stage": "model",
                            "status": "fail",
                            "failed_gates": ["execution"],
                            "error": str(error),
                        },
                    )
                write_json_atomic(
                    diagnostics_path,
                    {
                        "schema_version": SCHEMA_VERSION,
                        "profile_name": PROFILE_NAME,
                        "oracle_sha256": sha256(PROFILE_PATH),
                        "stage": "model",
                        "status": "fail",
                        "failed_gates": ["execution"],
                        "metrics_published": False,
                        "timestamp_utc": timestamp(),
                        "error": str(error),
                    },
                )
            raise
        if args.top is None:
            return json.loads(args.model_output.read_text(encoding="utf-8"))
    if args.top is None:
        raise ValueError("--top is required for an RTL run")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", args.top):
        raise ValueError("top must be a Verilog identifier")
    if args.rtl is not None:
        rtl = args.rtl.resolve()
        allowed = {
            path.resolve()
            for path in (experiment / "rtl").glob("*")
            if path.is_file() and path.suffix in {".sv", ".v"}
        }
        if rtl not in allowed:
            raise ValueError("--rtl must name a source under EXPERIMENT/rtl")
    rtl_args = args
    if args.min_fmax is not None:
        rtl_args = argparse.Namespace(**{**vars(args), "min_fmax": None})
    try:
        with _measurement_overrides(rtl_args) as captured:
            behavioral.measure(rtl_args)
        metrics = captured["metrics"]
    except BaseException as error:
        metrics_path.unlink(missing_ok=True)
        _execution_failure(experiment, error)
        raise
    metrics["schema_version"] = SCHEMA_VERSION
    metrics["profile_name"] = PROFILE_NAME
    metrics["oracle_sha256"] = sha256(PROFILE_PATH)
    metrics["behavioral_contract_sha256"] = sha256(behavioral.PROFILE_PATH)
    metrics["stage"] = "rtl"
    metrics["EBR"] = captured["resources"]["EBR"]
    metrics["resources"] = captured["resources"]
    metrics["resource_cells"] = captured["resource_cells"]
    metrics["target"]["min_fmax_mhz"] = args.min_fmax
    metrics["resource_gates"] = {
        name: getattr(args, name, None)
        for name in ("max_lut", "max_ff", "max_ebr", "max_dsp", "max_latency")
    }
    return finalize_rtl_result(experiment, metrics, args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, nargs="?", help="artifact directory")
    parser.add_argument("--top", default=None, help="RTL top; optional for model-only runs")
    parser.add_argument("--rtl", type=Path, default=None, help="optional source under EXPERIMENT/rtl")
    parser.add_argument("--model-check", type=Path, default=None, help="standalone integer model script")
    parser.add_argument("--model-output", type=Path, default=None, help="model_check.json path")
    parser.add_argument(
        "--fixture-reference", type=Path, default=None,
        help="SHA-256-bound uniform self-test reference; never for research",
    )
    parser.add_argument("--package", default="CABGA381")
    parser.add_argument("--freq", type=float, default=100.0)
    parser.add_argument("--seeds", type=behavioral.parse_seed_list, default=(1,))
    parser.add_argument("--min-fmax", type=float, default=None)
    parser.add_argument("--max-js-divergence", type=float, default=None)
    parser.add_argument("--max-tv-distance", type=float, default=None)
    parser.add_argument("--max-probability-error", type=float, default=None)
    parser.add_argument("--max-probability-mse", type=float, default=None)
    parser.add_argument("--max-lut", type=int, default=None)
    parser.add_argument("--max-ff", type=int, default=None)
    parser.add_argument("--max-ebr", type=int, default=None)
    parser.add_argument("--max-dsp", type=int, default=None)
    parser.add_argument("--max-latency", type=int, default=None)
    parser.add_argument("--_model-worker", type=Path, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    if "--_model-worker" in sys.argv:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--_model-worker", required=True, type=Path)
        args = parser.parse_args()
        try:
            return model_worker_main(args._model_worker)
        except (OSError, RuntimeError, ValueError, ImportError, KeyError) as error:
            print(f"streaming_softmax_v2 model: {error}", file=sys.stderr)
            return 1
    args = build_parser().parse_args()
    if args.experiment is None:
        if args.model_output is None:
            print("streaming_softmax_v2.py: experiment or --model-output is required", file=sys.stderr)
            return 2
        args.experiment = args.model_output.resolve().parent
    try:
        result = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError, KeyError) as error:
        print(f"streaming_softmax_v2.py: {error}", file=sys.stderr)
        return 1
    aggregate = result["accuracy"]["aggregate"]
    print(
        f"pass {PROFILE_NAME} stage={result['stage']} "
        f"JSD={aggregate['JSD']} "
        f"TV={aggregate['TV_distance']} "
        f"KL_diagnostic={aggregate['KL_divergence']} "
        f"MaxProbErr={aggregate['max_probability_error']} "
        f"ProbMSE={aggregate['probability_MSE']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
