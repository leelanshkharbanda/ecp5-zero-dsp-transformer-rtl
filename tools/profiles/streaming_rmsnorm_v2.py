#!/usr/bin/env python3
"""Immutable RMSNorm v2 oracle with EBR gates and a pre-RTL model gate.

The immutable v1 profile remains the four-regime behavioral contract. This
version defers predicates until after measurement, records DP16KD as EBR, and
publishes diagnostics on every completed run or failure.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.profiles import streaming_rmsnorm as behavioral


PROFILE_NAME = "streaming_rmsnorm_v2"
PROFILE_PATH = Path(__file__).resolve()
EDA_TIMEOUT_SECONDS = 60
SCHEMA_VERSION = 2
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


def validate_gate_args(args: argparse.Namespace) -> None:
    for name in ("max_lut", "max_ff", "max_ebr", "max_dsp", "max_latency"):
        _optional_nonnegative(name, getattr(args, name, None), integer=True)
    for name in ("max_vector_mse", "max_vector_max_abs_error"):
        _optional_nonnegative(name, getattr(args, name, None))
    minimum_fmax = getattr(args, "min_fmax", None)
    if minimum_fmax is not None and (
        isinstance(minimum_fmax, bool)
        or not isinstance(minimum_fmax, (int, float))
        or not math.isfinite(minimum_fmax)
        or minimum_fmax <= 0
    ):
        raise ValueError("min_fmax must be finite and positive")
    cosine = getattr(args, "min_cosine_similarity", None)
    if cosine is not None and (
        isinstance(cosine, bool)
        or not isinstance(cosine, (int, float))
        or not math.isfinite(cosine)
        or not -1.0 <= cosine <= 1.0
    ):
        raise ValueError("min_cosine_similarity must be finite and in [-1,1]")


def _accuracy_groups(accuracy: dict):
    yield "aggregate", accuracy["aggregate"], (
        ("MSE", "max_vector_mse"),
        ("max_abs_error", "max_vector_max_abs_error"),
        ("minimum_cosine_similarity", "min_cosine_similarity"),
    )
    for values in accuracy["per_vector"]:
        yield f"vector_{values['vector_index']}", values, (
            ("vector_MSE", "max_vector_mse"),
            ("vector_max_abs_error", "max_vector_max_abs_error"),
            ("cosine_similarity", "min_cosine_similarity"),
        )


def accuracy_failures(accuracy: dict, args: argparse.Namespace) -> list[str]:
    failures = []
    for scope, values, checks in _accuracy_groups(accuracy):
        for metric, argument in checks:
            limit = getattr(args, argument, None)
            if limit is None:
                continue
            failed = values[metric] < limit if argument == "min_cosine_similarity" else values[metric] > limit
            if failed:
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

    for scope, values, checks in _accuracy_groups(metrics["accuracy"]):
        for metric, argument in checks:
            limit = getattr(args, argument, None)
            if limit is not None:
                record(
                    f"accuracy.{scope}.{metric}",
                    values[metric],
                    ">=" if argument == "min_cosine_similarity" else "<=",
                    limit,
                )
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
    diagnostics = dict(metrics)
    diagnostics.update(
        {
            "status": "fail" if failures else "pass",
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
    spec = importlib.util.spec_from_file_location("streaming_rmsnorm_v2_model", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load integer model script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    function = getattr(module, "rmsnorm_vector", None)
    if not callable(function):
        raise ValueError(f"{path} must define rmsnorm_vector(x)")
    return function


def model_worker_main(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    model_path = Path(request["model"])
    function = _load_model(model_path)
    vectors = json.loads(Path(request["vectors"]).read_text(encoding="utf-8"))
    outputs = []
    for vector in vectors:
        values = function(list(vector["inputs"]))
        if not isinstance(values, list) or len(values) != behavioral.VECTOR_LENGTH:
            raise ValueError("rmsnorm_vector must return 64 signed Q8.8 codes")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError("rmsnorm_vector must return integer codes")
        if any(not behavioral.INT16_MIN <= value <= behavioral.INT16_MAX for value in values):
            raise ValueError("rmsnorm_vector returned a code outside signed int16")
        outputs.append(values)
    write_json_atomic(
        request_path.with_name("model-response.json"),
        {
            "schema_version": SCHEMA_VERSION,
            "model_sha256": sha256(model_path),
            "function": "rmsnorm_vector",
            "outputs": outputs,
        },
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


def run_model_gate(args: argparse.Namespace, vectors) -> dict:
    model = args.model_check.resolve()
    output = args.model_output.resolve()
    with tempfile.TemporaryDirectory(prefix="rmsnorm-v2-model-") as temporary:
        run_dir = Path(temporary)
        vector_path = run_dir / "vectors.tsv"
        behavioral.write_vectors(vector_path, vectors)
        vectors_sha256 = sha256(vector_path)
        request_vectors = [
            {"vector_index": vector.index, "inputs": list(vector.inputs)}
            for vector in vectors
        ]
        vectors_path = run_dir / "vectors.json"
        write_json_atomic(vectors_path, request_vectors)
        response = run_model_worker(
            {"model": str(model), "vectors": str(vectors_path)}, run_dir
        )
    outputs = np.asarray(
        [value for vector in response["outputs"] for value in vector], dtype=np.int64
    )
    accuracy = behavioral.compute_vector_metrics(outputs, vectors)
    failures = accuracy_failures(accuracy, args)
    per_vector = []
    for vector, values, measured in zip(vectors, response["outputs"], accuracy["per_vector"]):
        reference = behavioral.stable_rmsnorm(
            np.asarray(vector.inputs, dtype=np.float64) / behavioral.FIXED_POINT_SCALE
        )
        per_vector.append(
            {
                "vector_index": vector.index,
                "vector_length": vector.length,
                "regime": vector.regime,
                "seed": vector.seed,
                "inputs": list(vector.inputs),
                "outputs": values,
                "reference_codes": [
                    int(value)
                    for value in np.clip(
                        np.rint(reference * behavioral.FIXED_POINT_SCALE),
                        behavioral.INT16_MIN,
                        behavioral.INT16_MAX,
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
            "function": "rmsnorm_vector",
            "subprocess_timeout_seconds": EDA_TIMEOUT_SECONDS,
        },
        "input": {
            "vector_lengths": [behavioral.VECTOR_LENGTH],
            "regime_sequence": [vector.regime for vector in vectors],
            "seeds": [vector.seed for vector in vectors],
            "elements": sum(vector.length for vector in vectors),
            "vectors_sha256": vectors_sha256,
        },
        "accuracy": accuracy,
        "per_vector": per_vector,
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
        behavioral.parse_yosys_resources,
        behavioral.write_metrics,
    )
    behavioral.apply_accuracy_limits = collect_accuracy
    behavioral.parse_yosys_resources = parse_resources
    behavioral.write_metrics = capture_metrics
    try:
        yield captured
    finally:
        (
            behavioral.apply_accuracy_limits,
            behavioral.parse_yosys_resources,
            behavioral.write_metrics,
        ) = originals


def _execution_failure(experiment: Path, error: BaseException) -> None:
    behavioral.cleanup_artifacts(experiment, experiment / "obj_dir")
    write_json_atomic(
        experiment / "diagnostics.json",
        {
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
        },
    )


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
    vectors = behavioral.generate_vectors()
    if args.model_check is not None:
        if args.model_output is None:
            raise ValueError("--model-output is required with --model-check")
        try:
            run_model_gate(args, vectors)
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
    parser.add_argument("--top", default=None, help="RTL top; optional for model-only mode")
    parser.add_argument("--rtl", type=Path, default=None, help="optional source under EXPERIMENT/rtl")
    parser.add_argument("--model-check", type=Path, default=None, help="standalone integer model script")
    parser.add_argument("--model-output", type=Path, default=None, help="model_check.json path")
    parser.add_argument(
        "--fixture-reference", type=Path, default=None,
        help="SHA-256-bound identity self-test reference; never for research",
    )
    parser.add_argument("--package", default="CABGA381")
    parser.add_argument("--freq", type=float, default=100.0)
    parser.add_argument("--seeds", type=behavioral.parse_seed_list, default=(1,))
    parser.add_argument("--min-fmax", type=float, default=None)
    parser.add_argument("--max-vector-mse", type=float, default=None)
    parser.add_argument("--max-vector-max-abs-error", type=float, default=None)
    parser.add_argument("--min-cosine-similarity", type=float, default=None)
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
            print(f"streaming_rmsnorm_v2 model: {error}", file=sys.stderr)
            return 1
    args = build_parser().parse_args()
    if args.experiment is None:
        if args.model_output is None:
            print("streaming_rmsnorm_v2.py: experiment or --model-output is required", file=sys.stderr)
            return 2
        args.experiment = args.model_output.resolve().parent
    try:
        result = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError, KeyError) as error:
        print(f"streaming_rmsnorm_v2.py: {error}", file=sys.stderr)
        return 1
    aggregate = result["accuracy"]["aggregate"]
    print(
        f"pass {PROFILE_NAME} stage={result['stage']} "
        f"MSE={aggregate['MSE']} MaxAE={aggregate['max_abs_error']} "
        f"min_cosine={aggregate['minimum_cosine_similarity']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
