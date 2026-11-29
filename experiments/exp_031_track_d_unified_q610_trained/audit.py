#!/usr/bin/env python3
"""Audit exp_031 diagnostics, checkpoint, publication, provenance, and cleanup."""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


sys.dont_write_bytecode = True

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
PROFILE = ROOT / "tools/profiles/track_d_activation_v2.py"
BEHAVIORAL_PROFILE = ROOT / "tools/profiles/track_d_activation.py"
EXPORTER = ROOT / "tools/profiles/track_d_activation_export.cpp"
RTL = ROOT / "experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv"
BASELINE = RTL.parent.parent
BASELINE_RECORDS = BASELINE / "controls/accuracy_records.i16"
BASELINE_METRICS = BASELINE / "metrics.json"
DIAGNOSTICS = EXPERIMENT / "diagnostics.json"
METRICS = EXPERIMENT / "metrics.json"
CHECKPOINT = EXPERIMENT / "metrics.checkpoint.pt"
AUDIT = EXPERIMENT / "audit.json"
TOP = "unified_gelu_silu_q610"
BASE_COMMIT = "b291110c94fbf108f4bd640a19707dc1c8b1fd61"

HASHES = {
    "profile": "861c9180f33ae86c9e2ff124729e0cb37062b4360be4c39b3b9f06d6f6edfd2c",
    "behavioral_profile": "14ee5f1dc46bc774ed9bfd290ebea69a338fba42c5eaf7b49ee2777277bbd9f6",
    "exporter": "4c66082124a79d1f035ae0d754c73e1fa1ce6e052d7e5c54101e429282254abe",
    "rtl": "2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7",
    "baseline_metrics": "0065b4bbcd9e429ae457b645179eb248b6a24d45751893060ac4ea03c2c1da63",
    "baseline_records": "ac280556fb6b45ae8ad0c1dfa1648fdb9be14ae986c44a8c10fb154efa7a5404",
    "wrapper": "b7162d055eb04b1b6b6f7a620b14a3de7132ecc4dbc19800bd4020071a094e23",
    "ledger_baseline": "9e2b0dbff152b2d4d2de090b064dc82f48d2e72f3f26735bd422e3a3322a4f74",
    "dead_ends_baseline": "80ed2db8b8ec734551e068c5c1f5e1258c40cd5dd5a388d78a828cdda151dc2a",
}
V1_HASHES = {
    "tools/measure_hw.py": "28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812",
    "tools/profiles/q88_single_stream.py": "193101d3f036f9a6694f8e679263eb62ee38b064398ba6a737cc11c8cf5538d1",
    "tools/profiles/multi_mode_16b.py": "14f4c3c2fcdbf00dbe7b4d2334b5ade5d12a553e9240a7c75f4eeb02ab691ff6",
    "tools/profiles/q610_single.py": "8cfe41067a8da73b961a7ba92c3465f68fd3acfc796df2e9357c1ce192c637fa",
    "tools/profiles/multi_mode_q610.py": "b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef",
    "tools/profiles/streaming_softmax.py": "0bd14d5fcfd48a5fd9a54955661eb906c92ad7865195f5d1faef58730de8aaf4",
    "tools/profiles/streaming_rmsnorm.py": "f593a52a0ef181da7dbd0b617bd616faadd34c63651899b2a4436d1f74c4f6a9",
    "tools/profiles/track_d_activation.py": "14ee5f1dc46bc774ed9bfd290ebea69a338fba42c5eaf7b49ee2777277bbd9f6",
}
CONFIG = {
    "vocab_size": 32,
    "d_model": 16,
    "n_layers": 2,
    "n_heads": 2,
    "d_ff": 32,
    "seq_len": 8,
    "batch_size": 2,
    "dropout": 0.0,
    "init_std": 0.02,
}
CONFIG_SHA256 = "db8b313d862c54ac40a4d5ba1b37cf244b5549c7c1e70921d07ec70f5e08d857"
SEEDS = {"weights": 11, "tokens": 22, "torch": 33}
THRESHOLDS = {
    "max_abs_perplexity_delta": 0.15,
    "min_top1_agreement": 0.98,
    "min_final_hidden_cosine": 0.995,
}
RESET_FIELDS = {
    "active_low",
    "synchronous",
    "valid_before_assertion",
    "valid_out_low_after_assertion",
    "valid_out_low_after_release",
    "cleared_inflight_valid",
}
SENSITIVITY_FIELDS = {
    "final_hidden_state_cosine_similarity",
    "reference_perplexity",
    "quantized_perplexity",
    "perplexity_delta",
    "top1_agreement",
    "activation_MSE",
    "activation_MaxAE",
    "token_count",
}
PER_ACTIVATION_FIELDS = SENSITIVITY_FIELDS | {
    "final_hidden_state_sha256",
    "reference_final_hidden_state_sha256",
    "logits_sha256",
    "reference_logits_sha256",
    "repeat_hidden_state_sha256",
    "repeat_logits_sha256",
    "repeat_inference_identical",
    "bitwise_identical",
    "final_hidden_state_shape",
    "logits_shape",
    "active_MSE",
    "active_max_abs_error",
    "active_DWMSE",
    "dwmse_sigma",
    "activation_vectors",
}
WORKER_FIELDS = {
    "schema_version",
    "torch_version",
    "python_version",
    "numpy_version",
    "num_threads",
    "deterministic_algorithms",
    "device",
    "model_training",
    "dropout",
    "repeat_inference_identical",
    "model_config",
    "model_config_sha256",
    "weights_sha256",
    "tokens_sha256",
    "token_count",
    "training",
    "checkpoint",
    "aggregate",
    "per_activation",
}
TRAINING_FIELDS = {
    "source_kind",
    "optimizer",
    "optimizer_steps",
    "initial_loss",
    "final_loss",
    "retraining_during_quantized_evaluation",
    "research_use",
    "task_sha256",
    "source_sha256",
}
CHECKPOINT_FIELDS = {
    "artifact",
    "sha256",
    "research_use",
    "weights_sha256",
    "backend",
}
EVIDENCE_FIELDS = {
    "profile_sha256",
    "behavioral_contract_sha256",
    "exporter_sha256",
    "checkpoint_sha256",
    "table_sha256",
    "model_config_sha256",
    "seeds",
    "training",
    "repeat_inference_identical",
    "metrics_sha256",
}
FIXED_COMMAND = (
    "PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python "
    "tools/profiles/track_d_activation_v2.py --rtl "
    "experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv "
    "--top unified_gelu_silu_q610 --output-metrics "
    "experiments/exp_031_track_d_unified_q610_trained/metrics.json "
    "--model-config '{\"vocab_size\":32,\"d_model\":16,\"n_layers\":2,\"n_heads\":2,"
    "\"d_ff\":32,\"seq_len\":8,\"batch_size\":2}' --seeds 11,22,33 --training-steps 400"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def expect_equal(actual, expected, context: str) -> None:
    require(actual == expected, f"{context}: expected {expected!r}, received {actual!r}")


def require_number(value, context: str, minimum=None, maximum=None) -> float:
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{context} must be numeric",
    )
    result = float(value)
    require(math.isfinite(result), f"{context} must be finite")
    if minimum is not None:
        require(result >= minimum, f"{context} must be at least {minimum}")
    if maximum is not None:
        require(result <= maximum, f"{context} must be at most {maximum}")
    return result


def require_digest(value, context: str) -> str:
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        f"{context} must be a lowercase SHA-256",
    )
    return value


def reject_constant(value: str):
    raise ValueError(f"non-finite JSON constant {value}")


def load_json(path: Path) -> dict:
    require(path.is_file(), f"missing {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    require(isinstance(value, dict), f"{path.name} must contain an object")
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def table_paths() -> dict[str, Path]:
    return {"gelu": METRICS.with_suffix(".gelu.i2"), "silu": METRICS.with_suffix(".silu.i2")}


def baseline_tables() -> dict[str, np.ndarray]:
    require(sha256(BASELINE_RECORDS) == HASHES["baseline_records"], "exp_030 record hash changed")
    records = np.fromfile(BASELINE_RECORDS, dtype="<i2").reshape(-1, 4)
    expect_equal(records.shape, (131072, 4), "exp_030 record shape")
    modes = records[:, 0].astype(np.int64)
    inputs = records[:, 1].astype(np.int64)
    outputs = records[:, 2].astype(np.int64)
    latencies = records[:, 3].astype(np.int64)
    expect_equal(sorted(int(value) for value in np.unique(modes)), [0, 1], "exp_030 modes")
    require(np.all(latencies == 2), "exp_030 record latency changed")
    tables = {}
    for mode, name in ((0, "gelu"), (1, "silu")):
        selected = records[modes == mode]
        selected = selected[np.argsort(selected[:, 1])]
        require(
            np.array_equal(selected[:, 1].astype(np.int64), np.arange(-32768, 32768, dtype=np.int64)),
            f"exp_030 {name} inputs are not exhaustive",
        )
        tables[name] = selected[:, 2].astype("<i2")
    return tables


def validate_frozen_hashes() -> dict[str, str]:
    for relative, expected in V1_HASHES.items():
        expect_equal(sha256(ROOT / relative), expected, f"frozen hash {relative}")
    expect_equal(sha256(PROFILE), HASHES["profile"], "profile file hash")
    expect_equal(sha256(BEHAVIORAL_PROFILE), HASHES["behavioral_profile"], "behavioral profile file hash")
    expect_equal(sha256(EXPORTER), HASHES["exporter"], "exporter file hash")
    expect_equal(sha256(RTL), HASHES["rtl"], "exp_030 RTL file hash")
    expect_equal(sha256(BASELINE_METRICS), HASHES["baseline_metrics"], "exp_030 metrics file hash")
    return {**V1_HASHES, "tools/profiles/track_d_activation_v2.py": HASHES["profile"], "exp_030_rtl": HASHES["rtl"]}


def validate_history_baseline() -> dict:
    baseline_bytes = {}
    for relative in ("LEDGER.csv", "DEAD_ENDS.md"):
        result = subprocess.run(
            ["git", "show", f"{BASE_COMMIT}:{relative}"],
            cwd=ROOT,
            capture_output=True,
            timeout=30,
            check=False,
        )
        require(result.returncode == 0, f"cannot read baseline {relative}")
        baseline_bytes[relative] = result.stdout

    ledger_hash = sha256(ROOT / "LEDGER.csv")
    dead_ends_hash = sha256(ROOT / "DEAD_ENDS.md")
    expect_equal(hashlib.sha256(baseline_bytes["LEDGER.csv"]).hexdigest(), HASHES["ledger_baseline"], "LEDGER.csv baseline hash")
    expect_equal(hashlib.sha256(baseline_bytes["DEAD_ENDS.md"]).hexdigest(), HASHES["dead_ends_baseline"], "DEAD_ENDS.md baseline hash")
    if ledger_hash == HASHES["ledger_baseline"]:
        ledger_state = "unchanged"
    else:
        baseline_reader = csv.DictReader(io.StringIO(baseline_bytes["LEDGER.csv"].decode("utf-8"), newline=""))
        with (ROOT / "LEDGER.csv").open(encoding="utf-8", newline="") as stream:
            current_reader = csv.DictReader(stream)
            current_fields = current_reader.fieldnames
            current_rows = list(current_reader)
        expect_equal(current_fields, baseline_reader.fieldnames, "LEDGER.csv schema")
        baseline_rows = list(baseline_reader)
        for row in current_rows:
            require(None not in row and all(value is not None for value in row.values()), "LEDGER.csv row does not match the 21-column schema")
        expect_equal(current_rows[:len(baseline_rows)], baseline_rows, "historical LEDGER.csv rows")
        require(len(current_rows) == len(baseline_rows) + 1, "LEDGER.csv must contain exactly one appended exp_031 row")
        row = current_rows[-1]
        expect_equal(row["exp_id"], EXPERIMENT.name, "new ledger exp_id")
        expect_equal(row["status"], "pass", "new ledger status")
        expect_equal(row["profile_name"], "track_d_activation_v2", "new ledger profile_name")
        expect_equal(row["metrics"], f"experiments/{EXPERIMENT.name}/metrics.json", "new ledger metrics path")
        expect_equal(row["oracle_sha256"], HASHES["profile"], "new ledger oracle hash")
        require(row["commit"] == "none" or re.fullmatch(r"[0-9a-f]{4,64}", row["commit"]), "new ledger commit must be none or a real SHA")
        for field in ("LUT", "FF", "DSP", "Fmax_MHz", "latency_cycles", "active_MSE", "full_MSE", "active_max_abs_error", "active_DWMSE", "probability_MSE", "KL_divergence", "max_probability_error", "vector_MSE", "vector_max_abs_error", "cosine_similarity"):
            expect_equal(row[field], "", f"new ledger {field}")
        ledger_state = "one_appended_row"
    if dead_ends_hash != HASHES["dead_ends_baseline"]:
        expect_equal((ROOT / "DEAD_ENDS.md").read_bytes()[:len(baseline_bytes["DEAD_ENDS.md"])], baseline_bytes["DEAD_ENDS.md"], "historical DEAD_ENDS.md bytes")
    return {
        "base_commit": BASE_COMMIT,
        "ledger_baseline_sha256": HASHES["ledger_baseline"],
        "ledger_state": ledger_state,
        "dead_ends_baseline_sha256": HASHES["dead_ends_baseline"],
        "dead_ends_unchanged": dead_ends_hash == HASHES["dead_ends_baseline"],
    }


def validate_fixed_scripts() -> None:
    run_text = (EXPERIMENT / "run.sh").read_text(encoding="utf-8")
    notes_text = (EXPERIMENT / "notes.md").read_text(encoding="utf-8")
    expect_equal(run_text.count(FIXED_COMMAND), 1, "fixed command occurrences in run.sh")
    expect_equal(notes_text.count(FIXED_COMMAND), 1, "fixed command occurrences in notes.md")


def validate_common(diagnostics: dict, started_ns: int) -> dict:
    expect_equal(diagnostics["schema_version"], 2, "schema_version")
    expect_equal(diagnostics["profile_name"], "track_d_activation_v2", "profile_name")
    expect_equal(diagnostics["oracle_sha256"], HASHES["profile"], "oracle_sha256")
    expect_equal(diagnostics["behavioral_contract_sha256"], HASHES["behavioral_profile"], "behavioral_contract_sha256")
    expect_equal(diagnostics["exporter_sha256"], HASHES["exporter"], "exporter_sha256")
    expect_equal(diagnostics["top"], TOP, "top")
    expect_equal(diagnostics["source_sha256"], {str(RTL.resolve()): HASHES["rtl"]}, "source_sha256")
    expect_equal(diagnostics["model_config"], CONFIG, "model_config")
    expect_equal(diagnostics["model_config_sha256"], CONFIG_SHA256, "model_config_sha256")
    expect_equal(diagnostics["seeds"], SEEDS, "seeds")
    expect_equal(
        diagnostics["input"],
        {
            "encoding": "signed Q6.10",
            "width": 16,
            "scale": 1024.0,
            "vectors_per_mode": 65536,
            "total_vectors": 131072,
            "exhaustive_per_mode": True,
            "modes": {"0": "gelu", "1": "silu"},
            "active_range": [-8.0, 8.0],
        },
        "input",
    )
    expect_equal(
        diagnostics["reference"],
        {
            "kind": "builtin_fp32_activation_reference",
            "research_use": True,
            "mode_0": "F.gelu(x, approximate='none')",
            "mode_1": "F.silu(x)",
            "identity_table_sha256": None,
        },
        "reference",
    )
    expect_equal(diagnostics["thresholds"], THRESHOLDS, "thresholds")
    expect_equal(diagnostics["network_used"], False, "network_used")
    expect_equal(diagnostics["eda_timeout_seconds"], 60, "eda_timeout_seconds")
    expect_equal(diagnostics["subprocess_timeout_seconds"], 60, "subprocess_timeout_seconds")
    expect_equal(set(diagnostics["tool_versions"]), {"verilator", "torch"}, "tool_versions")
    for tool, version in diagnostics["tool_versions"].items():
        require(isinstance(version, str) and version, f"tool_versions.{tool} is empty")
    expect_equal(set(diagnostics["commands"]), {"verilator", "simulation", "torch_worker"}, "commands")

    timestamp = datetime.strptime(diagnostics["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    require(timestamp.timestamp() >= started_ns // 1_000_000_000, "diagnostics timestamp predates RUN_STARTED_NS")
    require(DIAGNOSTICS.stat().st_mtime_ns >= started_ns, "diagnostics.json predates RUN_STARTED_NS")

    verification = diagnostics["verification"]
    expected_verification = {
        "input_count": 131072,
        "output_count": 131072,
        "unique_mode_inputs": 131072,
        "accuracy_records": 131072,
        "stream_vectors": 131072,
        "records_per_mode": {"gelu": 65536, "silu": 65536},
        "accuracy_stream_equal": True,
        "mixed_mode": True,
        "interleaved": True,
        "ii": 1,
        "back_to_back": True,
        "input_interval_cycles": 1,
        "idle_input_cycles": 0,
        "output_interval_cycles": 1,
        "valid_gaps": 0,
        "latency_cycles_min": 2,
        "latency_cycles_max": 2,
        "reset_clears_valid_out": True,
    }
    for key, expected in expected_verification.items():
        expect_equal(verification[key], expected, f"verification.{key}")
    expect_equal(verification["reset_evidence"], {key: True for key in RESET_FIELDS}, "verification.reset_evidence")
    require_digest(verification["export_report_sha256"], "verification.export_report_sha256")
    expect_equal(verification["generated_wrapper_sha256"], HASHES["wrapper"], "verification.generated_wrapper_sha256")
    return verification


def validate_tables(diagnostics: dict, expected_tables: dict[str, np.ndarray], published: bool) -> dict:
    expect_equal(set(diagnostics["tables"]), {"gelu", "silu"}, "table scopes")
    result = {}
    for name, expected in expected_tables.items():
        values = diagnostics["tables"][name]
        expected_hash = hashlib.sha256(expected.tobytes()).hexdigest()
        expect_equal(
            values,
            {
                "artifact": f"metrics.{name}.i2",
                "encoding": "signed Q6.10",
                "dtype": "<i2",
                "index": "code+32768",
                "input_count": 65536,
                "sha256": expected_hash,
                "output_min_raw": int(expected.min()),
                "output_max_raw": int(expected.max()),
            },
            f"tables.{name}",
        )
        path = table_paths()[name]
        if published:
            require(path.is_file(), f"missing {name} table sidecar")
            require(path.stat().st_size == 131072, f"{name} table sidecar has wrong byte count")
            require(path.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"]), f"{name} table predates RUN_STARTED_NS")
            actual = np.fromfile(path, dtype="<i2")
            expect_equal(actual.shape, (65536,), f"{name} table sidecar shape")
            require(np.array_equal(actual, expected), f"{name} table sidecar differs from exp_030")
            expect_equal(sha256(path), expected_hash, f"{name} table sidecar hash")
        else:
            require(not path.exists(), f"failed run published {name} table sidecar")
        result[name] = {"sha256": expected_hash, "input_count": 65536, "published": published}
    require(not np.array_equal(expected_tables["gelu"], expected_tables["silu"]), "research tables ignore mode")
    return result


def validate_sensitivity(sensitivity: dict) -> tuple[list[str], dict]:
    expect_equal(set(sensitivity), WORKER_FIELDS, "sensitivity worker fields")
    expect_equal(sensitivity["schema_version"], 2, "sensitivity.schema_version")
    for key in ("torch_version", "python_version", "numpy_version"):
        require(isinstance(sensitivity[key], str) and sensitivity[key], f"sensitivity.{key} is empty")
    expect_equal(sensitivity["num_threads"], 1, "sensitivity.num_threads")
    expect_equal(sensitivity["deterministic_algorithms"], True, "sensitivity.deterministic_algorithms")
    expect_equal(sensitivity["device"], "cpu", "sensitivity.device")
    expect_equal(sensitivity["model_training"], False, "sensitivity.model_training")
    expect_equal(sensitivity["dropout"], 0.0, "sensitivity.dropout")
    expect_equal(sensitivity["repeat_inference_identical"], True, "sensitivity.repeat_inference_identical")
    expect_equal(sensitivity["model_config"], CONFIG, "sensitivity.model_config")
    expect_equal(sensitivity["model_config_sha256"], CONFIG_SHA256, "sensitivity.model_config_sha256")
    require_digest(sensitivity["weights_sha256"], "sensitivity.weights_sha256")
    require_digest(sensitivity["tokens_sha256"], "sensitivity.tokens_sha256")
    expect_equal(sensitivity["token_count"], 14, "sensitivity.token_count")

    training = sensitivity["training"]
    expect_equal(set(training), TRAINING_FIELDS, "training fields")
    expect_equal(training["source_kind"], "trained_compact_transformer", "training.source_kind")
    expect_equal(training["optimizer"], "Adam", "training.optimizer")
    expect_equal(training["optimizer_steps"], 400, "training.optimizer_steps")
    expect_equal(training["retraining_during_quantized_evaluation"], False, "training.retraining_during_quantized_evaluation")
    expect_equal(training["research_use"], True, "training.research_use")
    expect_equal(training["source_sha256"], None, "training.source_sha256")
    require_digest(training["task_sha256"], "training.task_sha256")
    initial_loss = require_number(training["initial_loss"], "training.initial_loss", 0.0)
    final_loss = require_number(training["final_loss"], "training.final_loss", 0.0)
    require(final_loss < initial_loss, "400-step training did not reduce the recorded loss")

    checkpoint = sensitivity["checkpoint"]
    expect_equal(set(checkpoint), CHECKPOINT_FIELDS, "sensitivity.checkpoint fields")
    expect_equal(checkpoint["artifact"], CHECKPOINT.name, "checkpoint.artifact")
    expect_equal(checkpoint["research_use"], True, "checkpoint.research_use")
    expect_equal(checkpoint["backend"], "compact", "checkpoint.backend")
    require_digest(checkpoint["sha256"], "checkpoint.sha256")
    expect_equal(checkpoint["weights_sha256"], sensitivity["weights_sha256"], "checkpoint weights hash")

    per_activation = sensitivity["per_activation"]
    expect_equal(set(per_activation), {"gelu", "silu"}, "per_activation scopes")
    expect_equal(set(sensitivity["aggregate"]), SENSITIVITY_FIELDS, "aggregate fields")
    for scope, values in [("aggregate", sensitivity["aggregate"]), *per_activation.items()]:
        expected_fields = SENSITIVITY_FIELDS if scope == "aggregate" else PER_ACTIVATION_FIELDS
        expect_equal(set(values), expected_fields, f"{scope} sensitivity fields")
        require_number(values["final_hidden_state_cosine_similarity"], f"{scope}.cosine", -1.0, 1.0)
        require_number(values["reference_perplexity"], f"{scope}.reference_perplexity", 0.0)
        require_number(values["quantized_perplexity"], f"{scope}.quantized_perplexity", 0.0)
        require_number(values["perplexity_delta"], f"{scope}.perplexity_delta")
        require_number(values["top1_agreement"], f"{scope}.top1_agreement", 0.0, 1.0)
        require_number(values["activation_MSE"], f"{scope}.activation_MSE", 0.0)
        require_number(values["activation_MaxAE"], f"{scope}.activation_MaxAE", 0.0)
        expect_equal(values["token_count"], 14, f"{scope}.token_count")
        expected_delta = values["quantized_perplexity"] - values["reference_perplexity"]
        require(
            math.isclose(values["perplexity_delta"], expected_delta, rel_tol=1e-12, abs_tol=1e-12),
            f"{scope}.perplexity_delta is inconsistent",
        )

    for name, values in per_activation.items():
        for field in (
            "final_hidden_state_sha256",
            "reference_final_hidden_state_sha256",
            "logits_sha256",
            "reference_logits_sha256",
            "repeat_hidden_state_sha256",
            "repeat_logits_sha256",
        ):
            require_digest(values[field], f"{name}.{field}")
        expect_equal(values["repeat_inference_identical"], True, f"{name}.repeat_inference_identical")
        expect_equal(values["repeat_hidden_state_sha256"], values["final_hidden_state_sha256"], f"{name}.repeat hidden hash")
        expect_equal(values["repeat_logits_sha256"], values["logits_sha256"], f"{name}.repeat logits hash")
        equal_hashes = (
            values["final_hidden_state_sha256"] == values["reference_final_hidden_state_sha256"]
            and values["logits_sha256"] == values["reference_logits_sha256"]
        )
        expect_equal(values["bitwise_identical"], equal_hashes, f"{name}.bitwise_identical")
        if equal_hashes:
            expect_equal(values["final_hidden_state_cosine_similarity"], 1.0, f"{name}.bitwise cosine")
            expect_equal(values["perplexity_delta"], 0.0, f"{name}.bitwise perplexity delta")
            expect_equal(values["top1_agreement"], 1.0, f"{name}.bitwise top1")
        expect_equal(values["final_hidden_state_shape"], [2, 7, 16], f"{name}.hidden shape")
        expect_equal(values["logits_shape"], [2, 7, 32], f"{name}.logits shape")
        require_number(values["active_MSE"], f"{name}.active_MSE", 0.0)
        require_number(values["active_max_abs_error"], f"{name}.active_max_abs_error", 0.0)
        require_number(values["active_DWMSE"], f"{name}.active_DWMSE", 0.0)
        expect_equal(values["dwmse_sigma"], 1.5, f"{name}.dwmse_sigma")
        expect_equal(values["activation_vectors"], 65536, f"{name}.activation_vectors")
        require(values["active_max_abs_error"] <= values["activation_MaxAE"], f"{name}.active MaxAE exceeds full MaxAE")

    aggregate = sensitivity["aggregate"]
    for field in SENSITIVITY_FIELDS - {"activation_MaxAE"}:
        expected = sum(values[field] for values in per_activation.values()) / 2
        if field == "token_count":
            expect_equal(aggregate[field], expected, f"aggregate.{field}")
        else:
            require(math.isclose(aggregate[field], expected, rel_tol=1e-12, abs_tol=1e-12), f"aggregate.{field} is inconsistent")
    expect_equal(aggregate["activation_MaxAE"], max(values["activation_MaxAE"] for values in per_activation.values()), "aggregate.activation_MaxAE")

    failures = []
    for scope, values in [("aggregate", aggregate), *per_activation.items()]:
        if abs(values["perplexity_delta"]) > THRESHOLDS["max_abs_perplexity_delta"]:
            failures.append(f"{scope}.perplexity_delta")
        if values["top1_agreement"] < THRESHOLDS["min_top1_agreement"]:
            failures.append(f"{scope}.top1_agreement")
        if values["final_hidden_state_cosine_similarity"] < THRESHOLDS["min_final_hidden_cosine"]:
            failures.append(f"{scope}.final_hidden_state_cosine_similarity")
    return failures, {"training": training, "checkpoint": checkpoint}


def validate_checkpoint_payload(sensitivity: dict) -> dict:
    import torch

    require(CHECKPOINT.is_file(), "metrics.checkpoint.pt is missing")
    require(CHECKPOINT.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"]), "checkpoint predates RUN_STARTED_NS")
    expect_equal(sha256(CHECKPOINT), sensitivity["checkpoint"]["sha256"], "checkpoint file hash")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict), "checkpoint payload must be an object")
    expect_equal(
        set(payload),
        {"format", "backend", "model_config", "hf_config", "state_dict", "seeds", "training"},
        "checkpoint payload fields",
    )
    expect_equal(payload["format"], "track_d_activation_v2", "checkpoint format")
    expect_equal(payload["backend"], "compact", "checkpoint backend")
    expect_equal(payload["model_config"], CONFIG, "checkpoint model_config")
    expect_equal(payload["hf_config"], None, "checkpoint hf_config")
    expect_equal(payload["seeds"], SEEDS, "checkpoint seeds")
    expected_checkpoint_training = {
        key: value
        for key, value in sensitivity["training"].items()
        if key != "retraining_during_quantized_evaluation"
    }
    expect_equal(payload["training"], expected_checkpoint_training, "checkpoint training evidence")
    require(
        payload["training"].get("retraining_during_quantized_evaluation", False) is False,
        "checkpoint claims retraining during quantized evaluation",
    )
    state_dict = payload["state_dict"]
    require(isinstance(state_dict, dict) and state_dict, "checkpoint state_dict is empty")
    digest = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        require(isinstance(name, str) and isinstance(value, torch.Tensor), f"invalid state_dict entry {name!r}")
        tensor = value.detach().cpu().contiguous()
        if tensor.is_floating_point():
            require(bool(torch.isfinite(tensor).all()), f"non-finite checkpoint tensor {name}")
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    expect_equal(digest.hexdigest(), sensitivity["weights_sha256"], "checkpoint state_dict weights hash")
    return {
        "sha256": sha256(CHECKPOINT),
        "weights_sha256": digest.hexdigest(),
        "backend": payload["backend"],
        "state_dict_tensors": len(state_dict),
        "research_use": payload["training"]["research_use"],
    }


def validate_publication(diagnostics: dict, expected_failures: list[str]) -> tuple[bool, str | None]:
    measured_status = "fail" if expected_failures else "pass"
    expect_equal(diagnostics["status"], measured_status, "diagnostics status")
    expect_equal(diagnostics["failed_gates"], expected_failures, "diagnostics failed_gates")
    expect_equal(diagnostics["metrics_published"], not expected_failures, "diagnostics metrics_published")
    evidence = diagnostics["evidence"]
    expect_equal(set(evidence), EVIDENCE_FIELDS, "evidence fields")
    expect_equal(evidence["profile_sha256"], HASHES["profile"], "evidence.profile_sha256")
    expect_equal(evidence["behavioral_contract_sha256"], HASHES["behavioral_profile"], "evidence.behavioral_contract_sha256")
    expect_equal(evidence["exporter_sha256"], HASHES["exporter"], "evidence.exporter_sha256")
    expect_equal(evidence["model_config_sha256"], CONFIG_SHA256, "evidence.model_config_sha256")
    expect_equal(evidence["seeds"], SEEDS, "evidence.seeds")
    expect_equal(evidence["training"], diagnostics["sensitivity"]["training"], "evidence.training")
    expect_equal(evidence["repeat_inference_identical"], True, "evidence.repeat_inference_identical")
    expect_equal(evidence["checkpoint_sha256"], sha256(CHECKPOINT), "evidence.checkpoint_sha256")
    expected_table_hashes = {
        name: hashlib.sha256(values.tobytes()).hexdigest()
        for name, values in baseline_tables().items()
    }
    expect_equal(evidence["table_sha256"], expected_table_hashes, "evidence.table_sha256")

    if expected_failures:
        require(not METRICS.exists(), "measured failure published metrics.json")
        for path in table_paths().values():
            require(not path.exists(), f"measured failure published {path.name}")
        expect_equal(evidence["metrics_sha256"], None, "failed evidence.metrics_sha256")
        return False, None

    require(METRICS.is_file(), "passing diagnostics has no metrics.json")
    require(METRICS.stat().st_mtime_ns >= int(os.environ["RUN_STARTED_NS"]), "metrics.json predates RUN_STARTED_NS")
    metrics = load_json(METRICS)
    expect_equal(metrics["status"], "pass", "metrics.status")
    for key, value in metrics.items():
        expect_equal(diagnostics[key], value, f"metrics/diagnostics mismatch {key}")
    metrics_hash = sha256(METRICS)
    expect_equal(evidence["metrics_sha256"], metrics_hash, "evidence.metrics_sha256")
    return True, metrics_hash


def validate_cleanup() -> dict:
    require(not any(path.is_dir() for path in EXPERIMENT.rglob("obj_dir*")), "generated obj_dir remains")
    for pattern in ("*.vcd", "*.pyc", "*.log", "*.tmp"):
        require(not any(EXPERIMENT.rglob(pattern)), f"generated {pattern} remains")
    require(not any(path.is_dir() for path in EXPERIMENT.rglob("__pycache__")), "Python cache remains")
    return {"obj_dir": 0, "vcd": 0, "pyc": 0, "log": 0, "tmp": 0, "pycache": 0}


def audit_execution_failure(diagnostics: dict, started_ns: int, profile_exit_code: int) -> dict:
    expect_equal(diagnostics["schema_version"], 2, "execution schema_version")
    expect_equal(diagnostics["profile_name"], "track_d_activation_v2", "execution profile_name")
    expect_equal(diagnostics["oracle_sha256"], HASHES["profile"], "execution oracle_sha256")
    expect_equal(diagnostics["status"], "fail", "execution status")
    expect_equal(diagnostics["failed_gates"], ["execution"], "execution failed_gates")
    expect_equal(diagnostics["metrics_published"], False, "execution metrics_published")
    require(isinstance(diagnostics.get("error"), str) and diagnostics["error"], "execution diagnostics has no error")
    require(profile_exit_code != 0, "execution diagnostics has a zero profile exit")
    require(not METRICS.exists(), "execution failure published metrics.json")
    for path in table_paths().values():
        require(not path.exists(), f"execution failure published {path.name}")
    require(DIAGNOSTICS.stat().st_mtime_ns >= started_ns, "execution diagnostics predates RUN_STARTED_NS")
    require(diagnostics["evidence"]["profile_sha256"] == HASHES["profile"], "execution evidence profile hash")
    require(diagnostics["evidence"]["exporter_sha256"] == HASHES["exporter"], "execution evidence exporter hash")
    require(diagnostics["evidence"]["network_used"] is False, "execution evidence network_used")
    return {
        "schema_version": 1,
        "experiment": EXPERIMENT.name,
        "status": "blocked",
        "experiment_status": "blocked",
        "run_started_ns": started_ns,
        "profile_exit_code": profile_exit_code,
        "error": diagnostics["error"],
        "diagnostics_sha256": sha256(DIAGNOSTICS),
        "checkpoint_present": CHECKPOINT.is_file(),
        "cleanup": validate_cleanup(),
    }


def run_audit() -> dict:
    started_ns = int(os.environ["RUN_STARTED_NS"])
    profile_exit_code = int(os.environ["PROFILE_EXIT_CODE"])
    require(started_ns > 0, "RUN_STARTED_NS is missing")
    diagnostics = load_json(DIAGNOSTICS)
    if diagnostics.get("failed_gates") == ["execution"]:
        return audit_execution_failure(diagnostics, started_ns, profile_exit_code)

    frozen_hashes = validate_frozen_hashes()
    history = validate_history_baseline()
    validate_fixed_scripts()
    verification = validate_common(diagnostics, started_ns)
    expected_tables = baseline_tables()
    sensitivity = diagnostics["sensitivity"]
    expected_failures, training_checkpoint = validate_sensitivity(sensitivity)
    checkpoint = validate_checkpoint_payload(sensitivity)
    published, metrics_hash = validate_publication(diagnostics, expected_failures)
    tables = validate_tables(diagnostics, expected_tables, published)
    expected_exit = 0 if published else 1
    expect_equal(profile_exit_code, expected_exit, "profile exit code")
    cleanup = validate_cleanup()
    return {
        "schema_version": 1,
        "experiment": EXPERIMENT.name,
        "status": "pass",
        "experiment_status": "pass" if published else "fail",
        "run_started_ns": started_ns,
        "profile_exit_code": profile_exit_code,
        "fixed_command_once": True,
        "frozen_hashes": frozen_hashes,
        "history_baseline": history,
        "source_sha256": diagnostics["source_sha256"],
        "model_config_sha256": CONFIG_SHA256,
        "seeds": SEEDS,
        "verification": verification,
        "tables": tables,
        "checkpoint": checkpoint,
        "training": training_checkpoint["training"],
        "sensitivity": sensitivity,
        "thresholds": THRESHOLDS,
        "failed_gates": expected_failures,
        "metrics_published": published,
        "metrics_sha256": metrics_hash,
        "diagnostics_sha256": sha256(DIAGNOSTICS),
        "cleanup": cleanup,
    }


def main() -> int:
    try:
        audit = run_audit()
    except Exception as error:
        failure = {
            "schema_version": 1,
            "experiment": EXPERIMENT.name,
            "status": "fail",
            "run_started_ns": os.environ.get("RUN_STARTED_NS"),
            "profile_exit_code": os.environ.get("PROFILE_EXIT_CODE"),
            "error": str(error),
        }
        write_json(AUDIT, failure)
        print(f"audit fail: {error}", file=sys.stderr)
        return 1
    write_json(AUDIT, audit)
    aggregate = audit.get("sensitivity", {}).get("aggregate", {})
    print(
        f"audit {audit['status']} verdict={audit['experiment_status']} "
        f"exit={audit['profile_exit_code']} records={audit.get('verification', {}).get('input_count', 0)} "
        f"perplexity_delta={aggregate.get('perplexity_delta')} "
        f"top1={aggregate.get('top1_agreement')} cosine={aggregate.get('final_hidden_state_cosine_similarity')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
