#!/usr/bin/env python3
"""Export exact Q6.10 activation tables and measure compact Transformer sensitivity."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy as np


PROFILE_NAME = "track_d_activation"
PROFILE_PATH = Path(__file__).resolve()
ROOT = PROFILE_PATH.parents[2]
EXPORT_HARNESS_PATH = Path(__file__).with_name("track_d_activation_export.cpp")
IDENTITY_RTL_PATH = (
    ROOT
    / "tests"
    / "fixtures"
    / "track_d_activation_identity"
    / "rtl"
    / "track_d_identity_q610.sv"
)
TORCH_PYTHON = ROOT / ".tools" / "track-d-venv" / "bin" / "python"
TOOL_TIMEOUT_SECONDS = 60
INPUT_WIDTH = 16
VECTOR_COUNT = 1 << INPUT_WIDTH
TOTAL_VECTORS = 2 * VECTOR_COUNT
FIXED_POINT_SCALE = 1024.0
INT16_MIN = -32768
INT16_MAX = 32767
ACTIVE_RANGE = (-8.0, 8.0)
DWMSE_SIGMA = 1.5
MODE_NAMES = {0: "gelu", 1: "silu"}
SCHEMA_VERSION = 1
IDENTITY_RTL_SHA256 = "3ffd1c3c5372fc689485e565584bb2b8c4bac981ef5eadb3dcdf45197215c967"
IDENTITY_TABLE_SHA256 = "697df5e3231fd569f25e5826e4aab08fe4526bb6730a7489aabeb4708e6efe5d"
MODEL_CONFIG_KEYS = {
    "vocab_size",
    "d_model",
    "n_layers",
    "n_heads",
    "d_ff",
    "seq_len",
    "batch_size",
    "dropout",
    "init_std",
}
SENSITIVITY_METRICS = (
    "final_hidden_state_cosine_similarity",
    "reference_perplexity",
    "quantized_perplexity",
    "perplexity_delta",
    "top1_agreement",
    "activation_MSE",
    "activation_MaxAE",
    "token_count",
)


class ToolTimeout(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def run_tool(
    command: list[str],
    log_path: Path,
    timeout: float = TOOL_TIMEOUT_SECONDS,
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
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise ToolTimeout(
                    f"{Path(command[0]).name} exceeded {timeout:g}s; see {log_path}"
                ) from error
            except BaseException:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                raise
        finally:
            if stdout is not None:
                stdout.close()

    if returncode != 0:
        raise RuntimeError(
            f"{Path(command[0]).name} exited {returncode}; see {log_path}"
        )


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"missing tool {name!r}; source tools/env.sh first")
    return path


def tool_version(name: str, log_path: Path) -> str:
    run_tool([name, "--version"], log_path, timeout=TOOL_TIMEOUT_SECONDS)
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("$ ") and line.strip():
            return line.strip()
    raise ValueError(f"{name} produced no version string")


def parse_table_export(text: str, expected_vectors: int = VECTOR_COUNT) -> dict[int, np.ndarray]:
    if expected_vectors <= 0:
        raise ValueError("expected per-mode vector count must be positive")
    tables = {
        mode: np.empty(expected_vectors, dtype=np.int16) for mode in (0, 1)
    }
    record_count = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(
                f"table line {line_number} must contain mode, input, and output"
            )
        try:
            mode, input_value, output_value = map(int, fields)
        except ValueError as error:
            raise ValueError(f"table line {line_number} is not integer TSV") from error
        expected_index = record_count % expected_vectors
        expected_mode = record_count // expected_vectors
        if record_count >= 2 * expected_vectors:
            raise ValueError("table export has more than the required records")
        if mode != expected_mode:
            raise ValueError(
                f"table line {line_number} mode {mode} breaks ordered mode coverage"
            )
        expected_input = expected_index + INT16_MIN
        if input_value != expected_input:
            raise ValueError(
                f"table line {line_number} input {input_value} is missing, duplicated, "
                f"or reordered; expected {expected_input}"
            )
        if not INT16_MIN <= output_value <= INT16_MAX:
            raise ValueError(f"table line {line_number} output is outside int16")
        tables[mode][expected_index] = output_value
        record_count += 1

    if record_count != 2 * expected_vectors:
        raise ValueError(
            f"expected {2 * expected_vectors} ordered table records, received {record_count}"
        )
    return tables


def table_sha256(table: np.ndarray) -> str:
    values = np.asarray(table)
    if values.dtype != np.int16 or values.ndim != 1 or values.size == 0:
        raise ValueError("table hash requires a nonempty signed int16 vector")
    return sha256_bytes(values.astype("<i2", copy=False).tobytes())


def identity_table() -> np.ndarray:
    return np.arange(INT16_MIN, INT16_MAX + 1, dtype=np.int16)


def perturb_identity_table(table: np.ndarray) -> np.ndarray:
    values = np.asarray(table)
    if values.dtype != np.int16 or values.shape != (VECTOR_COUNT,):
        raise ValueError("perturbation requires one signed int16[65536] table")
    return np.clip(values.astype(np.int32) + 1024, INT16_MIN, INT16_MAX).astype(np.int16)


def quantize_codes(values):
    import torch

    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise ValueError("Q6.10 quantization requires a floating Torch tensor")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Q6.10 quantization input must be finite")
    return torch.round(values * FIXED_POINT_SCALE).clamp(INT16_MIN, INT16_MAX).to(torch.int16)


def lookup_table(table: np.ndarray, values):
    import torch

    if not isinstance(table, np.ndarray) or table.dtype != np.int16 or table.shape != (VECTOR_COUNT,):
        raise ValueError("activation lookup requires signed int16[65536]")
    codes = quantize_codes(values)
    indices = codes.to(torch.int64) - INT16_MIN
    decoded = torch.from_numpy(table.astype(np.float32) / FIXED_POINT_SCALE)
    return decoded[indices]


def _finite_float(value, name: str, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return result


def compute_sensitivity_metrics(
    reference_logits,
    quantized_logits,
    targets,
    reference_hidden,
    quantized_hidden,
    reference_activations,
    quantized_activations,
) -> dict[str, float | int]:
    import torch
    import torch.nn.functional as F

    tensors = (
        reference_logits,
        quantized_logits,
        targets,
        reference_hidden,
        quantized_hidden,
    )
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise ValueError("sensitivity inputs must be Torch tensors")
    if any(value.dtype != torch.float32 for value in tensors if value is not targets):
        raise ValueError("model outputs must be float32")
    if targets.dtype != torch.int64:
        raise ValueError("targets must be int64")
    if reference_logits.shape != quantized_logits.shape or reference_logits.ndim != 3:
        raise ValueError("reference and quantized logits must have identical [batch,time,vocab] shapes")
    if reference_hidden.shape != quantized_hidden.shape or reference_hidden.ndim != 3:
        raise ValueError("reference and quantized hidden states must have identical [batch,time,width] shapes")
    expected_targets = reference_logits.shape[:2]
    if targets.shape != expected_targets:
        raise ValueError("targets must match the shifted logits sequence shape")
    if targets.numel() == 0:
        raise ValueError("sensitivity requires at least one next-token target")
    for value in tensors:
        if not bool(torch.isfinite(value).all()):
            raise ValueError("sensitivity inputs must be finite")
    if len(reference_activations) != len(quantized_activations) or not reference_activations:
        raise ValueError("activation comparisons must be paired and nonempty")

    errors = []
    for reference_values, quantized_values in zip(reference_activations, quantized_activations):
        if reference_values.shape != quantized_values.shape:
            raise ValueError("paired activation tables must have identical shapes")
        if reference_values.dtype != torch.float32 or quantized_values.dtype != torch.float32:
            raise ValueError("activation comparisons must use float32")
        if not bool(torch.isfinite(reference_values).all()) or not bool(torch.isfinite(quantized_values).all()):
            raise ValueError("activation comparisons must be finite")
        errors.append((quantized_values - reference_values).reshape(-1))
    activation_error = torch.cat(errors)

    bitwise_hidden = torch.equal(reference_hidden, quantized_hidden)
    if bitwise_hidden:
        cosine = 1.0
    else:
        cosine = float(
            F.cosine_similarity(
                reference_hidden.reshape(-1), quantized_hidden.reshape(-1), dim=0
            ).item()
        )
        cosine = min(1.0, max(-1.0, cosine))
    vocab_size = reference_logits.shape[-1]
    reference_nll = F.cross_entropy(
        reference_logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="mean",
    )
    quantized_nll = F.cross_entropy(
        quantized_logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="mean",
    )
    reference_perplexity = math.exp(float(reference_nll.item()))
    quantized_perplexity = math.exp(float(quantized_nll.item()))
    metrics = {
        "final_hidden_state_cosine_similarity": cosine,
        "reference_perplexity": reference_perplexity,
        "quantized_perplexity": quantized_perplexity,
        "perplexity_delta": quantized_perplexity - reference_perplexity,
        "top1_agreement": float(
            (reference_logits.argmax(dim=-1) == quantized_logits.argmax(dim=-1))
            .to(torch.float32)
            .mean()
            .item()
        ),
        "activation_MSE": float(torch.mean(activation_error.square()).item()),
        "activation_MaxAE": float(torch.max(torch.abs(activation_error)).item()),
        "token_count": int(targets.numel()),
    }
    for name, value in metrics.items():
        if name != "token_count":
            _finite_float(value, name)
    return metrics


def aggregate_sensitivity(per_activation: dict[str, dict]) -> dict[str, float | int]:
    if set(per_activation) != {"gelu", "silu"}:
        raise ValueError("sensitivity aggregation requires GELU and SiLU")
    values = list(per_activation.values())
    token_count = values[0]["token_count"]
    if any(value["token_count"] != token_count for value in values):
        raise ValueError("per-activation token counts differ")
    aggregate = {
        "final_hidden_state_cosine_similarity": sum(
            value["final_hidden_state_cosine_similarity"] for value in values
        ) / len(values),
        "reference_perplexity": sum(value["reference_perplexity"] for value in values) / len(values),
        "quantized_perplexity": sum(value["quantized_perplexity"] for value in values) / len(values),
        "perplexity_delta": sum(value["perplexity_delta"] for value in values) / len(values),
        "top1_agreement": sum(value["top1_agreement"] for value in values) / len(values),
        "activation_MSE": sum(value["activation_MSE"] for value in values) / len(values),
        "activation_MaxAE": max(value["activation_MaxAE"] for value in values),
        "token_count": token_count,
    }
    return aggregate


def _validate_hash(value, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def validate_worker_report(report: dict) -> dict:
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("worker report has an unsupported schema")
    if not isinstance(report.get("torch_version"), str) or not report["torch_version"]:
        raise ValueError("worker report requires a Torch version")
    if report.get("num_threads") != 1 or report.get("deterministic_algorithms") is not True:
        raise ValueError("worker report must prove one thread and deterministic algorithms")
    if report.get("model_training") is not False:
        raise ValueError("worker report must prove eval mode")
    _validate_hash(report.get("weights_sha256"), "weights_sha256")
    _validate_hash(report.get("tokens_sha256"), "tokens_sha256")
    if report.get("token_count") != 14:
        raise ValueError("worker report must contain exactly 14 next-token targets")
    per_activation = report.get("per_activation")
    if not isinstance(per_activation, dict) or set(per_activation) != {"gelu", "silu"}:
        raise ValueError("worker report requires per-activation GELU and SiLU metrics")

    for scope, values in (("aggregate", report.get("aggregate")), *per_activation.items()):
        if not isinstance(values, dict):
            raise ValueError(f"{scope} sensitivity metrics must be an object")
        for name in SENSITIVITY_METRICS:
            if name not in values:
                raise ValueError(f"{scope} is missing {name}")
        _finite_float(values["final_hidden_state_cosine_similarity"], f"{scope}.cosine", -1.0, 1.0)
        _finite_float(values["reference_perplexity"], f"{scope}.reference_perplexity", 0.0)
        _finite_float(values["quantized_perplexity"], f"{scope}.quantized_perplexity", 0.0)
        _finite_float(values["perplexity_delta"], f"{scope}.perplexity_delta")
        _finite_float(values["top1_agreement"], f"{scope}.top1_agreement", 0.0, 1.0)
        _finite_float(values["activation_MSE"], f"{scope}.activation_MSE", 0.0)
        _finite_float(values["activation_MaxAE"], f"{scope}.activation_MaxAE", 0.0)
        if values["token_count"] != 14:
            raise ValueError(f"{scope}.token_count must equal 14")
        expected_delta = values["quantized_perplexity"] - values["reference_perplexity"]
        if not math.isclose(values["perplexity_delta"], expected_delta, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{scope}.perplexity_delta is inconsistent with mean cross-entropy")

    for name, values in per_activation.items():
        hidden_hash = _validate_hash(values.get("final_hidden_state_sha256"), f"{name}.hidden hash")
        reference_hidden_hash = _validate_hash(
            values.get("reference_final_hidden_state_sha256"), f"{name}.reference hidden hash"
        )
        logits_hash = _validate_hash(values.get("logits_sha256"), f"{name}.logits hash")
        reference_logits_hash = _validate_hash(
            values.get("reference_logits_sha256"), f"{name}.reference logits hash"
        )
        bitwise = values.get("bitwise_identical")
        if not isinstance(bitwise, bool):
            raise ValueError(f"{name}.bitwise_identical must be boolean")
        for shape_name in ("final_hidden_state_shape", "logits_shape"):
            shape = values.get(shape_name)
            if (
                not isinstance(shape, list)
                or len(shape) != 3
                or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in shape)
            ):
                raise ValueError(f"{name}.{shape_name} must be a positive rank-three shape")
        equal_hashes = hidden_hash == reference_hidden_hash and logits_hash == reference_logits_hash
        if bitwise != equal_hashes:
            raise ValueError(f"{name} bitwise claim and output hashes disagree")
        if bitwise and (
            values["final_hidden_state_cosine_similarity"] != 1.0
            or values["perplexity_delta"] != 0.0
            or values["top1_agreement"] != 1.0
        ):
            raise ValueError(f"{name} bitwise equality requires zero downstream delta")

    expected_aggregate = aggregate_sensitivity(per_activation)
    for name, expected in expected_aggregate.items():
        actual = report["aggregate"][name]
        if isinstance(expected, int):
            if actual != expected:
                raise ValueError(f"aggregate.{name} is inconsistent with per-activation metrics")
        elif not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"aggregate.{name} is inconsistent with per-activation metrics")
    return report


@dataclass(frozen=True)
class AcceptanceThresholds:
    max_activation_mse: float
    max_activation_max_ae: float
    max_perplexity_delta: float
    min_final_hidden_cosine: float
    min_top1_agreement: float

    def __post_init__(self) -> None:
        for name in ("max_activation_mse", "max_activation_max_ae", "max_perplexity_delta"):
            _finite_float(getattr(self, name), name, 0.0)
        _finite_float(self.min_final_hidden_cosine, "min_final_hidden_cosine", -1.0, 1.0)
        _finite_float(self.min_top1_agreement, "min_top1_agreement", 0.0, 1.0)


def evaluate_thresholds(sensitivity: dict, thresholds: AcceptanceThresholds) -> list[str]:
    if not isinstance(sensitivity, dict) or not isinstance(sensitivity.get("per_activation"), dict):
        raise ValueError("sensitivity thresholds require aggregate and per-activation metrics")
    scopes = [("aggregate", sensitivity["aggregate"])]
    scopes.extend(sensitivity["per_activation"].items())
    failures = []
    for scope, values in scopes:
        checks = (
            ("activation_MSE", values["activation_MSE"], thresholds.max_activation_mse, "<="),
            ("activation_MaxAE", values["activation_MaxAE"], thresholds.max_activation_max_ae, "<="),
            ("perplexity_delta", abs(values["perplexity_delta"]), thresholds.max_perplexity_delta, "<="),
            ("final_hidden_state_cosine_similarity", values["final_hidden_state_cosine_similarity"], thresholds.min_final_hidden_cosine, ">="),
            ("top1_agreement", values["top1_agreement"], thresholds.min_top1_agreement, ">="),
        )
        for metric, value, limit, comparison in checks:
            _finite_float(value, f"{scope}.{metric}")
            failed = value > limit if comparison == "<=" else value < limit
            if failed:
                failures.append(f"{scope}.{metric}={value} violates {comparison} {limit}")
    return failures


def parse_model_config(value) -> dict:
    if isinstance(value, Path):
        value = value.read_text(encoding="utf-8")
    config = json.loads(value) if isinstance(value, str) else value
    if not isinstance(config, dict):
        raise ValueError("model config must be a JSON object")
    missing = sorted(MODEL_CONFIG_KEYS.difference(config).difference({"dropout", "init_std"}))
    extra = sorted(set(config).difference(MODEL_CONFIG_KEYS))
    if missing or extra:
        raise ValueError(f"model config fields are invalid; missing={missing} extra={extra}")
    normalized = dict(config)
    normalized["dropout"] = config.get("dropout", 0.0)
    normalized["init_std"] = config.get("init_std", 0.02)
    for name in MODEL_CONFIG_KEYS.difference({"dropout", "init_std"}):
        if isinstance(normalized[name], bool) or not isinstance(normalized[name], int):
            raise ValueError(f"model config {name} must be an integer")
    minimums = {
        "vocab_size": 2,
        "d_model": 2,
        "n_layers": 1,
        "n_heads": 1,
        "d_ff": 1,
        "seq_len": 2,
        "batch_size": 1,
    }
    for name, minimum in minimums.items():
        if normalized[name] < minimum:
            raise ValueError(f"model config {name} must be at least {minimum}")
    if normalized["d_model"] % normalized["n_heads"]:
        raise ValueError("model config d_model must be divisible by n_heads")
    if normalized["dropout"] != 0.0:
        raise ValueError("model config dropout must be 0.0")
    _finite_float(normalized["init_std"], "model config init_std", 0.0)
    if normalized["init_std"] != 0.02:
        raise ValueError("model config init_std must be fixed at 0.02")
    return normalized


def model_config_sha256(config: dict) -> str:
    normalized = parse_model_config(config)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canonical)


def parse_seeds(value: str | dict) -> dict[str, int]:
    if isinstance(value, dict):
        if set(value) != {"weights", "tokens", "torch"}:
            raise ValueError("seed mapping must contain weights,tokens,torch")
        raw_seeds = [value[name] for name in ("weights", "tokens", "torch")]
    else:
        fields = value.split(",")
        if len(fields) != 3:
            raise ValueError("seeds must contain weights,tokens,torch")
        try:
            raw_seeds = [int(field) for field in fields]
        except ValueError as error:
            raise ValueError("seeds must be three nonnegative integers") from error
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in raw_seeds):
        raise ValueError("seeds must be three nonnegative integers")
    seeds = raw_seeds
    if any(seed < 0 or seed >= 2**63 for seed in seeds) or len(set(seeds)) != 3:
        raise ValueError("seeds must be unique nonnegative integers below 2**63")
    return dict(zip(("weights", "tokens", "torch"), seeds))


def make_track_d_wrapper(top: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", top) is None:
        raise ValueError("top must be a Verilog identifier")
    if top == "track_d_activation_top":
        raise ValueError("top must not reuse the generated wrapper name")
    return f"""`timescale 1ns/1ps
module track_d_activation_top (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic        mode,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic        valid_out
);
    {top} dut (.*);
endmodule
"""


def validate_identity_self_test(rtl: Path, top: str, enabled: bool) -> bool:
    if not enabled:
        return False
    if top != "track_d_identity_q610" or not rtl.is_file():
        raise ValueError("identity self-test requires the registered identity RTL and top")
    if sha256(rtl) != IDENTITY_RTL_SHA256:
        raise ValueError("identity RTL SHA-256 does not match the registered fixture")
    return True


def reference_kind(identity: bool) -> str:
    return "identity_q610_self_test" if identity else "builtin_fp32_activation_reference"


def _integer(value, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def parse_export_report(path: Path | str, expected_vectors: int = TOTAL_VECTORS) -> dict:
    report = json.loads(path.read_text(encoding="utf-8") if isinstance(path, Path) else path)
    if not isinstance(report, dict):
        raise ValueError("export report must be a JSON object")
    required = {
        "schema_version",
        "input_count",
        "first_accept_cycle",
        "last_accept_cycle",
        "input_interval_cycles",
        "input_valid_cycles",
        "output_count",
        "first_output_cycle",
        "last_output_cycle",
        "output_interval_cycles",
        "latency_cycles_min",
        "latency_cycles_max",
        "probe_end_cycle",
        "valid_cycles",
        "records",
        "reset",
    }
    missing = sorted(required.difference(report))
    if missing:
        raise ValueError(f"export report is missing required fields: {missing}")
    if _integer(report["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported export report schema")
    count = _integer(report["input_count"], "input_count", 1)
    if count != expected_vectors:
        raise ValueError(f"input record count mismatch: expected {expected_vectors}, received {count}")
    if _integer(report["output_count"], "output_count", 1) != count:
        raise ValueError("input and output record counts differ")
    first_accept = _integer(report["first_accept_cycle"], "first_accept_cycle", 0)
    last_accept = _integer(report["last_accept_cycle"], "last_accept_cycle", 0)
    if first_accept != 0 or last_accept != count - 1:
        raise ValueError("accept cycles must be contiguous from zero through the final input")
    if _integer(report["input_interval_cycles"], "input_interval_cycles", 1) != 1:
        raise ValueError("input interval does not prove II=1")
    input_valid_cycles = report["input_valid_cycles"]
    if not isinstance(input_valid_cycles, list):
        raise ValueError("input_valid_cycles must be a list")
    parsed_input_cycles = [
        _integer(value, "input-valid cycle", 0) for value in input_valid_cycles
    ]
    if parsed_input_cycles != list(range(count)):
        raise ValueError("input-valid cycles have gaps or extras")

    latency_min = _integer(report["latency_cycles_min"], "latency_cycles_min", 1)
    latency_max = _integer(report["latency_cycles_max"], "latency_cycles_max", 1)
    if latency_min != latency_max:
        raise ValueError("latency must be constant for a back-to-back II=1 stream")
    latency = latency_min
    first_output = _integer(report["first_output_cycle"], "first_output_cycle", 0)
    last_output = _integer(report["last_output_cycle"], "last_output_cycle", 0)
    if first_output != latency or last_output != count - 1 + latency:
        raise ValueError(
            "output cycle range is gapped or inconsistent with latency: "
            f"first={first_output} last={last_output} latency={latency} count={count}"
        )
    if _integer(report["output_interval_cycles"], "output_interval_cycles", 1) != 1:
        raise ValueError("output interval does not prove contiguous valid cycles")
    valid_cycles = report["valid_cycles"]
    if not isinstance(valid_cycles, list):
        raise ValueError("valid_cycles must be a list")
    parsed_valid_cycles = [_integer(value, "valid cycle", 0) for value in valid_cycles]
    expected_valid_cycles = list(range(latency, latency + count))
    if parsed_valid_cycles != expected_valid_cycles:
        raise ValueError("valid-cycle evidence has gaps or extras")
    if _integer(report["probe_end_cycle"], "probe_end_cycle", 0) != max(last_accept, last_output):
        raise ValueError("probe_end_cycle does not match the observed stream")

    reset = report["reset"]
    if not isinstance(reset, dict):
        raise ValueError("reset evidence must be an object")
    for key in (
        "active_low",
        "synchronous",
        "valid_before_assertion",
        "valid_out_low_after_assertion",
        "valid_out_low_after_release",
        "cleared_inflight_valid",
    ):
        if reset.get(key) is not True:
            raise ValueError(f"reset evidence does not prove {key}")

    raw_records = report["records"]
    if not isinstance(raw_records, list) or len(raw_records) != count:
        raise ValueError("export records count must equal input_count")
    records = []
    seen = set()
    mode_counts = {0: 0, 1: 0}
    for index, raw_record in enumerate(raw_records):
        if not isinstance(raw_record, list) or len(raw_record) != 5:
            raise ValueError(f"export record {index} must contain five fields")
        accept_cycle, mode, input_value, output_cycle, output_value = (
            _integer(value, f"record {index} field {field}", 0 if field in {0, 1, 3} else None)
            for field, value in enumerate(raw_record)
        )
        if accept_cycle != index:
            raise ValueError(f"record {index} accept cycle is misaligned")
        if mode != index % 2:
            raise ValueError(f"record {index} breaks alternating mode selection")
        if output_cycle != index + latency:
            raise ValueError(f"record {index} output cycle is misaligned with latency")
        if not INT16_MIN <= input_value <= INT16_MAX or not INT16_MIN <= output_value <= INT16_MAX:
            raise ValueError(f"record {index} input or output is outside int16")
        key = (mode, input_value)
        if key in seen:
            raise ValueError(f"duplicate mode/input record {key}")
        seen.add(key)
        mode_counts[mode] += 1
        records.append([accept_cycle, mode, input_value, output_cycle, output_value])

    if expected_vectors == TOTAL_VECTORS:
        exhaustive = set(range(INT16_MIN, INT16_MAX + 1))
        for mode in (0, 1):
            inputs = {input_value for record_mode, input_value in seen if record_mode == mode}
            if inputs != exhaustive:
                raise ValueError(f"mode {mode} does not cover every signed Q6.10 code")
    return {
        "schema_version": SCHEMA_VERSION,
        "input_count": count,
        "output_count": count,
        "unique_mode_inputs": len(seen),
        "mode_counts": mode_counts,
        "first_accept_cycle": first_accept,
        "last_accept_cycle": last_accept,
        "first_output_cycle": first_output,
        "last_output_cycle": last_output,
        "input_interval_cycles": 1,
        "output_interval_cycles": 1,
        "latency_cycles_min": latency,
        "latency_cycles_max": latency,
        "probe_end_cycle": report["probe_end_cycle"],
        "input_valid_cycles": parsed_input_cycles,
        "valid_cycles": parsed_valid_cycles,
        "records": records,
        "reset": reset,
        "ii": 1,
        "back_to_back": True,
        "idle_input_cycles": 0,
        "valid_gaps": 0,
        "interleaved": True,
        "reset_clears_valid_out": True,
    }


def validate_export_against_tables(tables: dict[int, np.ndarray], report: dict) -> None:
    if set(tables) != {0, 1}:
        raise ValueError("accuracy evidence requires exactly two mode tables")
    for mode in (0, 1):
        table = np.asarray(tables[mode])
        records = [record for record in report["records"] if record[1] == mode]
        if table.dtype != np.int16 or table.shape != (len(records),):
            raise ValueError(f"mode {mode} accuracy table shape or dtype is invalid")
        inputs = np.asarray([record[2] for record in records], dtype=np.int16)
        outputs = np.asarray([record[4] for record in records], dtype=np.int16)
        if len(inputs) > 1 and not np.array_equal(np.diff(inputs.astype(np.int32)), np.ones(len(inputs) - 1, dtype=np.int32)):
            raise ValueError(f"mode {mode} accuracy table inputs are not ordered")
        if not np.array_equal(outputs, table):
            raise ValueError(f"mode {mode} accuracy/stream output mismatch")


def table_artifact_paths(metrics_path: Path) -> dict[str, Path]:
    return {
        name: metrics_path.with_suffix(f".{name}.i2") for name in ("gelu", "silu")
    }


def remove_stale_metrics(metrics_path: Path) -> None:
    paths = [metrics_path, metrics_path.with_suffix(".json.tmp")]
    for path in table_artifact_paths(metrics_path).values():
        paths.extend((path, path.with_suffix(path.suffix + ".tmp")))
    for path in paths:
        path.unlink(missing_ok=True)


def write_bytes_atomic(path: Path, value: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_bytes(value)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_metrics(path: Path, metrics: dict) -> None:
    write_bytes_atomic(path, (json.dumps(metrics, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def run_torch_worker(request: dict, run_dir: Path) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    request_path = run_dir / "worker-request.json"
    response_path = run_dir / "worker-response.json"
    request_path.write_text(json.dumps(request, sort_keys=True, allow_nan=False), encoding="utf-8")
    command = [
        str(TORCH_PYTHON),
        str(PROFILE_PATH),
        "--_worker-request",
        str(request_path),
    ]
    try:
        run_tool(command, run_dir / "worker.log", timeout=TOOL_TIMEOUT_SECONDS, cwd=ROOT)
    except ToolTimeout:
        raise
    except RuntimeError as error:
        log_lines = (run_dir / "worker.log").read_text(encoding="utf-8").splitlines()
        detail = next((line for line in reversed(log_lines) if line.strip()), "no diagnostic")
        raise RuntimeError(f"Torch worker failed: {detail}") from error
    if not response_path.is_file():
        raise ValueError("Torch worker did not publish a response")
    report = json.loads(response_path.read_text(encoding="utf-8"))
    return validate_worker_report(report)


def _tensor_sha256(tensor) -> str:
    return sha256_bytes(tensor.detach().cpu().contiguous().numpy().tobytes())


def _weights_sha256(model) -> str:
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def torch_worker_main(request_path: Path) -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    request = json.loads(request_path.read_text(encoding="utf-8"))
    config = parse_model_config(request["model_config"])
    seeds = parse_seeds(request["seeds"])
    identity = request["identity"]
    if not isinstance(identity, bool):
        raise ValueError("worker identity flag must be boolean")
    table_paths = request["tables"]
    if not isinstance(table_paths, dict) or set(table_paths) != {"gelu", "silu"}:
        raise ValueError("worker requires GELU and SiLU table paths")
    tables = {}
    for name in ("gelu", "silu"):
        path = Path(table_paths[name])
        value = np.fromfile(path, dtype="<i2")
        if value.shape != (VECTOR_COUNT,):
            raise ValueError(f"worker {name} table must contain exactly 65,536 int16 values")
        tables[name] = value

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seeds["torch"])

    class CausalSelfAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config["d_model"], 3 * config["d_model"])
            self.projection = nn.Linear(config["d_model"], config["d_model"])

        def forward(self, values):
            batch_size, sequence_length, width = values.shape
            heads = config["n_heads"]
            head_width = width // heads
            qkv = self.qkv(values).reshape(batch_size, sequence_length, 3, heads, head_width)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            query, key, value = qkv.unbind(0)
            scores = (query @ key.transpose(-2, -1)) / math.sqrt(head_width)
            causal_mask = torch.triu(
                torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=values.device),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))
            attention = F.softmax(scores, dim=-1)
            attended = (attention @ value).transpose(1, 2).reshape(batch_size, sequence_length, width)
            return self.projection(attended)

    class FeedForward(nn.Module):
        def __init__(self, activation):
            super().__init__()
            self.expand = nn.Linear(config["d_model"], config["d_ff"])
            self.activation = activation
            self.contract = nn.Linear(config["d_ff"], config["d_model"])

        def forward(self, values):
            return self.contract(self.activation(self.expand(values)))

    class TransformerBlock(nn.Module):
        def __init__(self, activation):
            super().__init__()
            self.attention_norm = nn.LayerNorm(config["d_model"])
            self.attention = CausalSelfAttention()
            self.feed_forward_norm = nn.LayerNorm(config["d_model"])
            self.feed_forward = FeedForward(activation)

        def forward(self, values):
            values = values + self.attention(self.attention_norm(values))
            return values + self.feed_forward(self.feed_forward_norm(values))

    class CompactTransformer(nn.Module):
        def __init__(self, activation):
            super().__init__()
            self.embedding = nn.Embedding(config["vocab_size"], config["d_model"])
            self.blocks = nn.ModuleList(
                [TransformerBlock(activation) for _ in range(config["n_layers"])]
            )
            self.final_norm = nn.LayerNorm(config["d_model"])
            self.lm_head = nn.Linear(config["d_model"], config["vocab_size"])

        def forward(self, tokens):
            hidden = self.embedding(tokens)
            for block in self.blocks:
                hidden = block(hidden)
            hidden = self.final_norm(hidden)
            return hidden, self.lm_head(hidden)

    def build_model(activation):
        torch.manual_seed(seeds["weights"])
        model = CompactTransformer(activation)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    module.weight.normal_(mean=0.0, std=config["init_std"])
                if isinstance(module, nn.Linear) and module.bias is not None:
                    module.bias.zero_()
                elif isinstance(module, nn.LayerNorm):
                    module.weight.fill_(1.0)
                    module.bias.zero_()
        model.eval()
        return model

    generator = torch.Generator(device="cpu").manual_seed(seeds["tokens"])
    tokens = torch.randint(
        0,
        config["vocab_size"],
        (config["batch_size"], config["seq_len"]),
        generator=generator,
        dtype=torch.int64,
    )
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]
    exhaustive_inputs = torch.from_numpy(
        np.arange(INT16_MIN, INT16_MAX + 1, dtype=np.int16).astype(np.float32) / FIXED_POINT_SCALE
    )
    active_slice = slice(
        int(ACTIVE_RANGE[0] * FIXED_POINT_SCALE) - INT16_MIN,
        int(ACTIVE_RANGE[1] * FIXED_POINT_SCALE) - INT16_MIN + 1,
    )
    active_inputs = exhaustive_inputs[active_slice]
    active_weights = torch.exp(-0.5 * (active_inputs / DWMSE_SIGMA).square())

    def identity_reference(values):
        return quantize_codes(values).to(torch.float32) / FIXED_POINT_SCALE

    def table_activation(table):
        return lambda values: lookup_table(table, values)

    reference_activations = {
        "gelu": identity_reference if identity else lambda values: F.gelu(values, approximate="none"),
        "silu": identity_reference if identity else F.silu,
    }
    quantized_activations = {
        name: torch.from_numpy(table.astype(np.float32) / FIXED_POINT_SCALE)
        for name, table in tables.items()
    }
    per_activation = {}
    weight_hashes = set()
    for name in ("gelu", "silu"):
        reference_model = build_model(reference_activations[name])
        quantized_model = build_model(table_activation(tables[name]))
        weight_hashes.add(_weights_sha256(reference_model))
        weight_hashes.add(_weights_sha256(quantized_model))
        with torch.inference_mode():
            reference_hidden, reference_logits = reference_model(inputs)
            quantized_hidden, quantized_logits = quantized_model(inputs)
            reference_table = reference_activations[name](exhaustive_inputs)
            metrics = compute_sensitivity_metrics(
                reference_logits,
                quantized_logits,
                targets,
                reference_hidden,
                quantized_hidden,
                [reference_table],
                [quantized_activations[name]],
            )
        metrics.update(
            {
                "final_hidden_state_sha256": _tensor_sha256(quantized_hidden),
                "reference_final_hidden_state_sha256": _tensor_sha256(reference_hidden),
                "logits_sha256": _tensor_sha256(quantized_logits),
                "reference_logits_sha256": _tensor_sha256(reference_logits),
                "bitwise_identical": torch.equal(reference_hidden, quantized_hidden)
                and torch.equal(reference_logits, quantized_logits),
                "final_hidden_state_shape": list(reference_hidden.shape),
                "logits_shape": list(reference_logits.shape),
                "active_MSE": float(
                    (quantized_activations[name][active_slice] - reference_table[active_slice])
                    .square()
                    .mean()
                    .item()
                ),
                "active_max_abs_error": float(
                    torch.max(
                        torch.abs(
                            quantized_activations[name][active_slice] - reference_table[active_slice]
                        )
                    ).item()
                ),
                "active_DWMSE": float(
                    (
                        torch.sum(
                            (quantized_activations[name][active_slice] - reference_table[active_slice]).square()
                            * active_weights
                        )
                        / torch.sum(active_weights)
                    ).item()
                ),
                "dwmse_sigma": DWMSE_SIGMA,
                "activation_vectors": VECTOR_COUNT,
            }
        )
        per_activation[name] = metrics
    if len(weight_hashes) != 1:
        raise ValueError("reference and quantized model weights differ")

    report = {
        "schema_version": SCHEMA_VERSION,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "num_threads": torch.get_num_threads(),
        "deterministic_algorithms": True,
        "model_training": False,
        "dropout": config["dropout"],
        "weights_sha256": next(iter(weight_hashes)),
        "tokens_sha256": _tensor_sha256(tokens),
        "token_count": int(targets.numel()),
        "aggregate": aggregate_sensitivity(per_activation),
        "per_activation": per_activation,
    }
    response_path = request_path.with_name("worker-response.json")
    write_bytes_atomic(
        response_path,
        (json.dumps(validate_worker_report(report), indent=2, allow_nan=False) + "\n").encode("utf-8"),
    )
    return 0


def _measure_into(args: argparse.Namespace, output_path: Path) -> dict:
    rtl = args.rtl.resolve()
    if not rtl.is_file():
        raise ValueError(f"RTL source does not exist: {rtl}")
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", args.top) is None:
        raise ValueError("top must be a Verilog identifier")
    config = parse_model_config(args.model_config)
    seeds = parse_seeds(args.seeds)
    thresholds = AcceptanceThresholds(
        max_activation_mse=args.max_activation_mse,
        max_activation_max_ae=args.max_activation_max_ae,
        max_perplexity_delta=args.max_perplexity_delta,
        min_final_hidden_cosine=args.min_final_hidden_cosine,
        min_top1_agreement=args.min_top1_agreement,
    )
    identity = validate_identity_self_test(rtl, args.top, args.identity_self_test)
    if args.identity_negative_control and not identity:
        raise ValueError("identity negative control requires --identity-self-test")
    verilator = require_tool("verilator")
    if not TORCH_PYTHON.is_file():
        raise ValueError(f"missing Track D Torch runtime: {TORCH_PYTHON}")
    oracle_digest = sha256(PROFILE_PATH)
    exporter_digest = sha256(EXPORT_HARNESS_PATH)
    source_digest = sha256(rtl)
    config_digest = model_config_sha256(config)

    with tempfile.TemporaryDirectory(prefix="track-d-activation-") as temporary:
        run_dir = Path(temporary)
        wrapper_path = run_dir / "track_d_activation_top.sv"
        wrapper = make_track_d_wrapper(args.top)
        wrapper_path.write_text(wrapper, encoding="utf-8")
        version = tool_version(verilator, run_dir / "verilator-version.log")
        build_dir = run_dir / "obj_dir"
        verilator_command = [
            verilator,
            "--cc",
            "--exe",
            "--build",
            "--build-jobs",
            "1",
            "--assert",
            "--top-module",
            "track_d_activation_top",
            "--prefix",
            "Vtrack_d_activation_top",
            "--Mdir",
            str(build_dir),
            "-CFLAGS",
            "-std=c++17 -O2",
            "-o",
            "track_d_activation_sim",
            str(wrapper_path),
            str(rtl),
            str(EXPORT_HARNESS_PATH),
        ]
        run_tool(verilator_command, run_dir / "verilator.log", timeout=TOOL_TIMEOUT_SECONDS, cwd=ROOT)
        table_path = run_dir / "table.tsv"
        report_path = run_dir / "export-report.json"
        simulator = build_dir / "track_d_activation_sim"
        simulation_command = [
            str(simulator),
            f"+table={table_path}",
            f"+report={report_path}",
        ]
        run_tool(simulation_command, run_dir / "simulation.log", timeout=TOOL_TIMEOUT_SECONDS, cwd=ROOT)
        if not table_path.is_file() or not report_path.is_file():
            raise ValueError("simulator did not publish the table and export report")
        tables = parse_table_export(table_path.read_text(encoding="utf-8"))
        export_report = parse_export_report(report_path)
        validate_export_against_tables(tables, export_report)
        if identity:
            for table in tables.values():
                if table_sha256(table) != IDENTITY_TABLE_SHA256:
                    raise ValueError("identity table SHA-256 does not match the literal Q6.10 identity")
        elif np.array_equal(tables[0], tables[1]):
            raise ValueError("research tables ignore runtime mode selection")
        if args.identity_negative_control:
            tables = {mode: perturb_identity_table(table) for mode, table in tables.items()}

        worker_tables = {}
        for mode, name in MODE_NAMES.items():
            path = run_dir / f"{name}.i2"
            path.write_bytes(tables[mode].astype("<i2").tobytes())
            worker_tables[name] = str(path)
        sensitivity = run_torch_worker(
            {
                "model_config": config,
                "seeds": seeds,
                "tables": worker_tables,
                "identity": identity,
            },
            run_dir / "torch",
        )
        failures = evaluate_thresholds(sensitivity, thresholds)
        if failures:
            raise ValueError("acceptance thresholds failed: " + "; ".join(failures))

        table_evidence = {}
        for mode, name in MODE_NAMES.items():
            artifact = table_artifact_paths(output_path)[name]
            table_evidence[name] = {
                "artifact": artifact.name,
                "encoding": "signed Q6.10",
                "dtype": "<i2",
                "index": "code+32768",
                "input_count": VECTOR_COUNT,
                "sha256": table_sha256(tables[mode]),
                "output_min_raw": int(tables[mode].min()),
                "output_max_raw": int(tables[mode].max()),
            }
        metrics = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "oracle_sha256": oracle_digest,
            "exporter_sha256": exporter_digest,
            "status": "pass",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "top": args.top,
            "source_sha256": {str(rtl): source_digest},
            "model_config": config,
            "model_config_sha256": config_digest,
            "seeds": seeds,
            "input": {
                "encoding": "signed Q6.10",
                "width": INPUT_WIDTH,
                "scale": FIXED_POINT_SCALE,
                "vectors_per_mode": VECTOR_COUNT,
                "total_vectors": TOTAL_VECTORS,
                "exhaustive_per_mode": True,
                "modes": {"0": "gelu", "1": "silu"},
                "active_range": list(ACTIVE_RANGE),
            },
            "verification": {
                "input_count": export_report["input_count"],
                "output_count": export_report["output_count"],
                "unique_mode_inputs": export_report["unique_mode_inputs"],
                "accuracy_records": export_report["input_count"],
                "stream_vectors": export_report["input_count"],
                "records_per_mode": {
                    MODE_NAMES[mode]: count for mode, count in export_report["mode_counts"].items()
                },
                "accuracy_stream_equal": True,
                "mixed_mode": True,
                "interleaved": True,
                "ii": 1,
                "back_to_back": True,
                "input_interval_cycles": 1,
                "idle_input_cycles": 0,
                "output_interval_cycles": 1,
                "valid_gaps": 0,
                "first_accept_cycle": export_report["first_accept_cycle"],
                "last_accept_cycle": export_report["last_accept_cycle"],
                "first_output_cycle": export_report["first_output_cycle"],
                "last_output_cycle": export_report["last_output_cycle"],
                "latency_cycles_min": export_report["latency_cycles_min"],
                "latency_cycles_max": export_report["latency_cycles_max"],
                "reset_clears_valid_out": True,
                "reset_evidence": export_report["reset"],
                "export_report_sha256": sha256(report_path),
                "generated_wrapper_sha256": sha256(wrapper_path),
            },
            "reference": {
                "kind": reference_kind(identity),
                "research_use": not identity,
                "mode_0": "Q6.10 identity self-test" if identity else "F.gelu(x, approximate='none')",
                "mode_1": "Q6.10 identity self-test" if identity else "F.silu(x)",
                "identity_table_sha256": IDENTITY_TABLE_SHA256 if identity else None,
            },
            "tables": table_evidence,
            "sensitivity": sensitivity,
            "token_count": sensitivity["token_count"],
            "torch_version": sensitivity["torch_version"],
            "tool_versions": {"verilator": version, "torch": sensitivity["torch_version"]},
            "thresholds": asdict(thresholds),
            "measurement": {
                "run_count": 1,
                "spread": None,
                "limiter": "compact fixed-weight CPU float32 sensitivity probe, not a research benchmark",
                "weights_sha256": sensitivity["weights_sha256"],
                "tokens_sha256": sensitivity["tokens_sha256"],
                "num_threads": sensitivity["num_threads"],
                "deterministic_algorithms": sensitivity["deterministic_algorithms"],
                "dropout": sensitivity["dropout"],
                "model_training": sensitivity["model_training"],
            },
            "commands": {
                "verilator": shlex.join(verilator_command),
                "simulation": shlex.join(simulation_command),
                "torch_worker": f"{shlex.join([str(TORCH_PYTHON), str(PROFILE_PATH)])} --_worker-request REQUEST.json",
            },
            "eda_timeout_seconds": TOOL_TIMEOUT_SECONDS,
            "subprocess_timeout_seconds": TOOL_TIMEOUT_SECONDS,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        for mode, name in MODE_NAMES.items():
            write_bytes_atomic(
                table_artifact_paths(output_path)[name],
                tables[mode].astype("<i2").tobytes(),
            )
        write_metrics(output_path, metrics)
        return metrics


def measure(args: argparse.Namespace) -> dict:
    output_path = args.output_metrics.resolve()
    remove_stale_metrics(output_path)
    try:
        return _measure_into(args, output_path)
    except BaseException:
        remove_stale_metrics(output_path)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtl", required=True, type=Path, help="single mode-selected Q6.10 RTL source")
    parser.add_argument("--top", required=True, help="RTL top module name")
    parser.add_argument("--output-metrics", required=True, type=Path, help="fresh metrics.json path")
    parser.add_argument("--model-config", required=True, help="compact model config JSON or file")
    parser.add_argument("--seeds", required=True, help="weights,tokens,torch seeds")
    parser.add_argument("--max-activation-mse", required=True, type=float)
    parser.add_argument("--max-activation-max-ae", required=True, type=float)
    parser.add_argument("--max-perplexity-delta", required=True, type=float)
    parser.add_argument("--min-final-hidden-cosine", required=True, type=float)
    parser.add_argument("--min-top1-agreement", required=True, type=float)
    parser.add_argument("--identity-self-test", action="store_true")
    parser.add_argument("--identity-negative-control", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-request", type=Path, help=argparse.SUPPRESS)
    parser.set_defaults(torch_python=TORCH_PYTHON)
    return parser


def main() -> int:
    if "--_worker-request" in sys.argv:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--_worker-request", required=True, type=Path)
        args = parser.parse_args()
        try:
            return torch_worker_main(args._worker_request)
        except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
            print(f"track_d_activation worker: {error}", file=sys.stderr)
            return 1

    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--output-metrics", type=Path)
    known, _ = preliminary.parse_known_args()
    if known.output_metrics is not None:
        remove_stale_metrics(known.output_metrics)
    args = build_parser().parse_args()
    try:
        metrics = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"track_d_activation.py: {error}", file=sys.stderr)
        return 1
    aggregate = metrics["sensitivity"]["aggregate"]
    print(
        f"pass {PROFILE_NAME} records={metrics['verification']['input_count']} "
        f"cosine={aggregate['final_hidden_state_cosine_similarity']} "
        f"perplexity_delta={aggregate['perplexity_delta']} "
        f"top1_agreement={aggregate['top1_agreement']} "
        f"activation_MSE={aggregate['activation_MSE']} "
        f"activation_MaxAE={aggregate['activation_MaxAE']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
