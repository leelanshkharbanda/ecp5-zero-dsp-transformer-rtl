#!/usr/bin/env python3
"""Audit the fixed-checkpoint exp_033 token-batch sweep without rerunning inference."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True

import numpy as np


EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
PROFILE = ROOT / "tools/profiles/track_d_activation_v2.py"
BEHAVIORAL_PROFILE = ROOT / "tools/profiles/track_d_activation.py"
EXPORTER = ROOT / "tools/profiles/track_d_activation_export.cpp"
RTL = ROOT / "experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv"
BASELINE = RTL.parent.parent
BASELINE_RECORDS = BASELINE / "controls/accuracy_records.i16"
BASELINE_METRICS = BASELINE / "metrics.json"
SOURCE_EXPERIMENT = ROOT / "experiments/exp_031_track_d_unified_q610_trained"
SOURCE_CHECKPOINT = SOURCE_EXPERIMENT / "metrics.checkpoint.pt"
AUDIT = EXPERIMENT / "audit.json"
SUMMARY = EXPERIMENT / "summary.json"
TOP = "unified_gelu_silu_q610"
BASE_COMMIT = "b07e44b6f520491c8799eba433f1f1982f025c78"

HASHES = {
    "profile": "861c9180f33ae86c9e2ff124729e0cb37062b4360be4c39b3b9f06d6f6edfd2c",
    "behavioral_profile": "14ee5f1dc46bc774ed9bfd290ebea69a338fba42c5eaf7b49ee2777277bbd9f6",
    "exporter": "4c66082124a79d1f035ae0d754c73e1fa1ce6e052d7e5c54101e429282254abe",
    "rtl": "2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7",
    "source_checkpoint": "b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0",
    "source_weights": "687a8b91e8e6ad23ede297462ebe5ea8842ae17029b4d8bddb9917901e466d42",
    "baseline_metrics": "0065b4bbcd9e429ae457b645179eb248b6a24d45751893060ac4ea03c2c1da63",
    "baseline_records": "ac280556fb6b45ae8ad0c1dfa1648fdb9be14ae986c44a8c10fb154efa7a5404",
    "wrapper": "b7162d055eb04b1b6b6f7a620b14a3de7132ecc4dbc19800bd4020071a094e23",
    "source_metrics": "318c43983d25d600782fcbbf095016bacc561938b89e4e88a9524baf9fd86b5a",
    "source_diagnostics": "f68867691ac48a35af43822772a9372c9ea5de307e666c42f8d5e81cd7b51aa0",
    "gelu_table": "335520fda2ab2e1ef36ee42e19cb119d91a17e846fdd7b52a01fb1697bc66b18",
    "silu_table": "2307235e87d12b0bf291299273ba1f8eb344e36374799dfefbac098b660e98ab",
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
LEDGER_FIELDS = [
    "exp_id", "status", "profile_name", "commit", "LUT", "FF", "DSP", "Fmax_MHz",
    "latency_cycles", "active_MSE", "full_MSE", "active_max_abs_error", "active_DWMSE",
    "metrics", "oracle_sha256", "probability_MSE", "KL_divergence",
    "max_probability_error", "vector_MSE", "vector_max_abs_error", "cosine_similarity",
]
LEDGER_BASELINE_SHA256 = "cf1ec6cb9bc11fe454ab6129e45c1f536461e7786ccc6675b43694ae573d5390"
DEAD_ENDS_BASELINE_SHA256 = "a084def4932698595d5ba7a032c6791f46b9fb1b2e0492bf020033496dd66071"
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
BATCHES = (("batch_47", 47), ("batch_83", 83), ("batch_109", 109))
THRESHOLDS = {
    "max_abs_perplexity_delta": 0.15,
    "min_top1_agreement": 0.98,
    "min_final_hidden_cosine": 0.995,
}
STRETCH = {"max_median_abs_perplexity_delta": 0.01, "min_median_cosine": 0.9999}
RESET_FIELDS = {
    "active_low", "synchronous", "valid_before_assertion", "valid_out_low_after_assertion",
    "valid_out_low_after_release", "cleared_inflight_valid",
}
SENSITIVITY_FIELDS = {
    "final_hidden_state_cosine_similarity", "reference_perplexity", "quantized_perplexity",
    "perplexity_delta", "top1_agreement", "activation_MSE", "activation_MaxAE", "token_count",
}
PER_ACTIVATION_FIELDS = SENSITIVITY_FIELDS | {
    "final_hidden_state_sha256", "reference_final_hidden_state_sha256", "logits_sha256",
    "reference_logits_sha256", "repeat_hidden_state_sha256", "repeat_logits_sha256",
    "repeat_inference_identical", "bitwise_identical", "final_hidden_state_shape", "logits_shape",
    "active_MSE", "active_max_abs_error", "active_DWMSE", "dwmse_sigma", "activation_vectors",
}
WORKER_FIELDS = {
    "schema_version", "torch_version", "python_version", "numpy_version", "num_threads",
    "deterministic_algorithms", "device", "model_training", "dropout", "repeat_inference_identical",
    "model_config", "model_config_sha256", "weights_sha256", "tokens_sha256", "token_count",
    "training", "checkpoint", "aggregate", "per_activation",
}
TRAINING_FIELDS = {
    "source_kind", "optimizer", "optimizer_steps", "initial_loss", "final_loss",
    "retraining_during_quantized_evaluation", "research_use", "task_sha256", "source_sha256",
}
CHECKPOINT_FIELDS = {"artifact", "sha256", "research_use", "weights_sha256", "backend"}
EVIDENCE_FIELDS = {
    "profile_sha256", "behavioral_contract_sha256", "exporter_sha256", "checkpoint_sha256",
    "table_sha256", "model_config_sha256", "seeds", "training", "repeat_inference_identical",
    "metrics_sha256",
}
CONFIG_ARGUMENT = "'{\"vocab_size\":32,\"d_model\":16,\"n_layers\":2,\"n_heads\":2,\"d_ff\":32,\"seq_len\":8,\"batch_size\":2}'"
PROTECTED_PATHS = (
    "experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue",
    "experiments/exp_031_track_d_unified_q610_trained",
    "tools/profiles", "tests", "skills", "RESEARCH_BRIEF.md", "AGENTS.md",
    "orchestrate/zero-dsp-transformer/preferences.md",
)
OWNED_PATHS = (
    f"experiments/{EXPERIMENT.name}/", "AGENDA.md", "decisions.tsv", "INSIGHTS.md",
    "orchestrate/zero-dsp-transformer/handoff.md", "LEDGER.csv", "DEAD_ENDS.md",
)


def fixed_command(batch: str, token_seed: int) -> str:
    return (
        "source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python "
        "tools/profiles/track_d_activation_v2.py --rtl "
        "experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv "
        "--top unified_gelu_silu_q610 --output-metrics "
        f"experiments/{EXPERIMENT.name}/{batch}/metrics.json "
        "--checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt "
        f"--model-config {CONFIG_ARGUMENT} --seeds 11,{token_seed},33 --training-steps 0"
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
    require(path.is_file(), f"missing {path}")
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    require(isinstance(value, dict), f"{path.name} must contain an object")
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT), *arguments], capture_output=True, text=True, timeout=30, check=False,
    )
    require(result.returncode == 0, f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result.stdout


def git_bytes(path: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:{path}"],
        capture_output=True, timeout=30, check=False,
    )
    require(result.returncode == 0, f"cannot read baseline {path}")
    return result.stdout


def validate_scope() -> dict:
    git_output("merge-base", "--is-ancestor", BASE_COMMIT, "HEAD")
    head = git_output("rev-parse", "HEAD").strip()
    status = git_output("status", "--porcelain=v1", "--untracked-files=all")
    changed = []
    for line in status.splitlines():
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        require(any(path == owned or path.startswith(owned) for owned in OWNED_PATHS), f"out-of-scope path: {path}")
        changed.append(path)
    protected_diff = git_output("diff", "--name-only", BASE_COMMIT, "--", *PROTECTED_PATHS)
    protected_untracked = git_output("ls-files", "--others", "--exclude-standard", "--", *PROTECTED_PATHS)
    require(not protected_diff.strip(), f"protected tracked paths changed: {protected_diff.strip()}")
    require(not protected_untracked.strip(), f"protected untracked paths found: {protected_untracked.strip()}")
    return {
        "head": head, "base_commit": BASE_COMMIT, "changed_paths": changed,
        "protected_paths_unchanged": True,
    }


def validate_frozen_hashes() -> dict[str, str]:
    for relative, expected in V1_HASHES.items():
        expect_equal(sha256(ROOT / relative), expected, f"frozen hash {relative}")
    checks = {
        PROFILE: HASHES["profile"], BEHAVIORAL_PROFILE: HASHES["behavioral_profile"],
        EXPORTER: HASHES["exporter"], RTL: HASHES["rtl"], SOURCE_CHECKPOINT: HASHES["source_checkpoint"],
        BASELINE_METRICS: HASHES["baseline_metrics"], BASELINE_RECORDS: HASHES["baseline_records"],
        SOURCE_EXPERIMENT / "metrics.json": HASHES["source_metrics"],
        SOURCE_EXPERIMENT / "diagnostics.json": HASHES["source_diagnostics"],
        SOURCE_EXPERIMENT / "metrics.gelu.i2": HASHES["gelu_table"],
        SOURCE_EXPERIMENT / "metrics.silu.i2": HASHES["silu_table"],
    }
    for path, expected in checks.items():
        expect_equal(sha256(path), expected, f"fixed hash {path.name}")
    return {**V1_HASHES, "tools/profiles/track_d_activation_v2.py": HASHES["profile"], "exp_030_rtl": HASHES["rtl"]}


def validate_history_baseline() -> dict:
    ledger_baseline = git_bytes("LEDGER.csv")
    dead_ends_baseline = git_bytes("DEAD_ENDS.md")
    expect_equal(hashlib.sha256(ledger_baseline).hexdigest(), LEDGER_BASELINE_SHA256, "LEDGER baseline hash")
    expect_equal(hashlib.sha256(dead_ends_baseline).hexdigest(), DEAD_ENDS_BASELINE_SHA256, "DEAD_ENDS baseline hash")
    baseline_reader = csv.DictReader(io.StringIO(ledger_baseline.decode("utf-8"), newline=""))
    baseline_rows = list(baseline_reader)
    expect_equal(baseline_reader.fieldnames, LEDGER_FIELDS, "LEDGER schema")
    expect_equal(len(baseline_rows), 19, "historical ledger row count")
    require(all(row["status"] == "pass" for row in baseline_rows), "historical ledger contains a non-pass row")
    require(len({row["exp_id"] for row in baseline_rows}) == 19, "historical ledger experiment IDs are not unique")

    with (ROOT / "LEDGER.csv").open(encoding="utf-8", newline="") as stream:
        current_reader = csv.DictReader(stream)
        current_fields = current_reader.fieldnames
        current_rows = list(current_reader)
    expect_equal(current_fields, LEDGER_FIELDS, "current LEDGER schema")
    for row in current_rows:
        require(None not in row and all(value is not None for value in row.values()), "LEDGER row does not match the 21-column schema")
    expect_equal(current_rows[:19], baseline_rows, "historical LEDGER rows")
    require(len(current_rows) in (19, 20), "LEDGER must contain 19 historical rows and at most one exp_033 row")
    if len(current_rows) == 20:
        row = current_rows[-1]
        expect_equal(row["exp_id"], EXPERIMENT.name, "new ledger exp_id")
        expect_equal(row["status"], "pass", "new ledger status")
        expect_equal(row["profile_name"], "track_d_activation_v2", "new ledger profile_name")
        expect_equal(row["oracle_sha256"], HASHES["profile"], "new ledger oracle hash")
        accepted_metrics = {
            f"experiments/{EXPERIMENT.name}/summary.json",
            f"experiments/{EXPERIMENT.name}/batch_47/metrics.json",
        }
        require(row["metrics"] in accepted_metrics, "new ledger metrics path is outside the accepted sweep artifacts")
        require(row["commit"] == "none" or re.fullmatch(r"[0-9a-f]{4,64}", row["commit"]), "new ledger commit is not none or a SHA")
        for field in LEDGER_FIELDS[4:13] + LEDGER_FIELDS[15:]:
            expect_equal(row[field], "", f"new ledger {field}")

    current_dead_ends = (ROOT / "DEAD_ENDS.md").read_bytes()
    require(current_dead_ends.startswith(dead_ends_baseline), "historical DEAD_ENDS.md bytes changed")
    return {
        "base_commit": BASE_COMMIT,
        "ledger_baseline_sha256": LEDGER_BASELINE_SHA256,
        "historical_ledger_rows": 19,
        "ledger_state": "unchanged" if len(current_rows) == 19 else "one_appended_row",
        "dead_ends_baseline_sha256": DEAD_ENDS_BASELINE_SHA256,
        "dead_ends_append_only": True,
        "dead_ends_appended_bytes": len(current_dead_ends) - len(dead_ends_baseline),
    }


def validate_fixed_scripts() -> None:
    run_text = (EXPERIMENT / "run.sh").read_text(encoding="utf-8")
    notes_text = (EXPERIMENT / "notes.md").read_text(encoding="utf-8")
    for batch, token_seed in BATCHES:
        command = fixed_command(batch, token_seed)
        expect_equal(run_text.count(command), 1, f"fixed command occurrences in run.sh for {batch}")
        expect_equal(notes_text.count(command), 1, f"fixed command occurrences in notes.md for {batch}")
    expect_equal(run_text.count("tools/profiles/track_d_activation_v2.py --rtl"), 3, "profile invocation count")
    expect_equal(run_text.count("--training-steps 0"), 3, "zero-training command count")
    require("--training-steps 400" not in run_text, "run.sh contains a training command")
    for phrase in ("## Predeclared hard gates", "## Predeclared stretch summary", "## Question and evidence boundary"):
        require(phrase in notes_text, f"notes.md lacks {phrase}")


def baseline_tables() -> dict[str, np.ndarray]:
    records = np.fromfile(BASELINE_RECORDS, dtype="<i2").reshape(-1, 4)
    expect_equal(records.shape, (131072, 4), "exp_030 record shape")
    modes = records[:, 0].astype(np.int64)
    inputs = records[:, 1].astype(np.int64)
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
        source_path = SOURCE_EXPERIMENT / f"metrics.{name}.i2"
        source_values = np.fromfile(source_path, dtype="<i2")
        expect_equal(source_values.shape, (65536,), f"exp_031 {name} table shape")
        require(np.array_equal(source_values, tables[name]), f"exp_031 {name} table differs from exp_030")
        expect_equal(hashlib.sha256(tables[name].tobytes()).hexdigest(), HASHES[f"{name}_table"], f"{name} table hash")
    require(not np.array_equal(tables["gelu"], tables["silu"]), "research tables ignore mode")
    return tables


def weights_sha256(state_dict: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def source_checkpoint_payload() -> tuple[dict, dict]:
    import torch

    payload = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict), "source checkpoint payload must be an object")
    expect_equal(set(payload), {"format", "backend", "model_config", "hf_config", "state_dict", "seeds", "training"}, "source checkpoint fields")
    expect_equal(payload["format"], "track_d_activation_v2", "source checkpoint format")
    expect_equal(payload["backend"], "compact", "source checkpoint backend")
    expect_equal(payload["model_config"], CONFIG, "source checkpoint config")
    expect_equal(payload["hf_config"], None, "source checkpoint hf_config")
    expect_equal(payload["seeds"], {"weights": 11, "tokens": 22, "torch": 33}, "source checkpoint seeds")
    training = payload["training"]
    expect_equal(training["source_kind"], "trained_compact_transformer", "source training kind")
    expect_equal(training["optimizer"], "Adam", "source optimizer")
    expect_equal(training["optimizer_steps"], 400, "source optimizer steps")
    expect_equal(training["research_use"], True, "source research_use")
    expect_equal(training["source_sha256"], None, "source source_sha256")
    require_number(training["initial_loss"], "source initial loss", 0.0)
    require_number(training["final_loss"], "source final loss", 0.0)
    require(training["final_loss"] < training["initial_loss"], "source training loss did not decrease")
    state_dict = payload["state_dict"]
    require(isinstance(state_dict, dict) and state_dict, "source state_dict is empty")
    expect_equal(weights_sha256(state_dict), HASHES["source_weights"], "source weights hash")
    return payload, state_dict


def token_evidence(token_seed: int) -> tuple[str, str]:
    import torch

    generator = torch.Generator(device="cpu").manual_seed(token_seed)
    tokens = torch.randint(0, 32, (2, 8), generator=generator, dtype=torch.int64)
    tokens_hash = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
    task_bytes = json.dumps(
        {"kind": "seeded_next_token", "tokens": tokens.tolist(), "vocab_size": 32},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return tokens_hash, hashlib.sha256(task_bytes).hexdigest()


def artifact_paths(batch: str) -> dict[str, Path]:
    directory = EXPERIMENT / batch
    return {
        "diagnostics": directory / "diagnostics.json",
        "metrics": directory / "metrics.json",
        "checkpoint": directory / "metrics.checkpoint.pt",
        "gelu_table": directory / "metrics.gelu.i2",
        "silu_table": directory / "metrics.silu.i2",
    }


def validate_common(diagnostics: dict, batch: str, token_seed: int, started_ns: int) -> dict:
    seeds = {"weights": 11, "tokens": token_seed, "torch": 33}
    expect_equal(diagnostics["schema_version"], 2, "schema_version")
    expect_equal(diagnostics["profile_name"], "track_d_activation_v2", "profile_name")
    expect_equal(diagnostics["oracle_sha256"], HASHES["profile"], "oracle_sha256")
    expect_equal(diagnostics["behavioral_contract_sha256"], HASHES["behavioral_profile"], "behavioral_contract_sha256")
    expect_equal(diagnostics["exporter_sha256"], HASHES["exporter"], "exporter_sha256")
    expect_equal(diagnostics["top"], TOP, "top")
    expect_equal(diagnostics["source_sha256"], {str(RTL.resolve()): HASHES["rtl"]}, "source_sha256")
    expect_equal(diagnostics["model_config"], CONFIG, "model_config")
    expect_equal(diagnostics["model_config_sha256"], CONFIG_SHA256, "model_config_sha256")
    expect_equal(diagnostics["seeds"], seeds, "seeds")
    expect_equal(
        diagnostics["input"],
        {
            "encoding": "signed Q6.10", "width": 16, "scale": 1024.0, "vectors_per_mode": 65536,
            "total_vectors": 131072, "exhaustive_per_mode": True, "modes": {"0": "gelu", "1": "silu"},
            "active_range": [-8.0, 8.0],
        },
        "input",
    )
    expect_equal(
        diagnostics["reference"],
        {
            "kind": "builtin_fp32_activation_reference", "research_use": True,
            "mode_0": "F.gelu(x, approximate='none')", "mode_1": "F.silu(x)", "identity_table_sha256": None,
        },
        "reference",
    )
    expect_equal(diagnostics["thresholds"], THRESHOLDS, "thresholds")
    expect_equal(diagnostics["network_used"], False, "network_used")
    expect_equal(diagnostics["token_count"], 14, "top-level token_count")
    expect_equal(diagnostics["checkpoint"], diagnostics["sensitivity"]["checkpoint"], "top-level checkpoint evidence")
    expect_equal(diagnostics["torch_version"], diagnostics["sensitivity"]["torch_version"], "top-level Torch version")
    expect_equal(diagnostics["eda_timeout_seconds"], 60, "eda_timeout_seconds")
    expect_equal(diagnostics["subprocess_timeout_seconds"], 60, "subprocess_timeout_seconds")
    expect_equal(set(diagnostics["tool_versions"]), {"verilator", "torch"}, "tool_versions")
    for tool, version in diagnostics["tool_versions"].items():
        require(isinstance(version, str) and version, f"tool_versions.{tool} is empty")
    expect_equal(set(diagnostics["commands"]), {"verilator", "simulation", "torch_worker"}, "commands")
    timestamp = datetime.strptime(diagnostics["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    require(timestamp.timestamp() >= started_ns // 1_000_000_000, f"{batch} diagnostics predate the run")
    paths = artifact_paths(batch)
    require(paths["diagnostics"].stat().st_mtime_ns >= started_ns, f"{batch} diagnostics file predates the run")

    expected_verification = {
        "input_count": 131072, "output_count": 131072, "unique_mode_inputs": 131072,
        "accuracy_records": 131072, "stream_vectors": 131072,
        "records_per_mode": {"gelu": 65536, "silu": 65536}, "accuracy_stream_equal": True,
        "mixed_mode": True, "interleaved": True, "ii": 1, "back_to_back": True,
        "input_interval_cycles": 1, "idle_input_cycles": 0, "output_interval_cycles": 1,
        "valid_gaps": 0, "latency_cycles_min": 2, "latency_cycles_max": 2,
        "reset_clears_valid_out": True,
    }
    verification = diagnostics["verification"]
    for key, expected in expected_verification.items():
        expect_equal(verification[key], expected, f"verification.{key}")
    expect_equal(verification["reset_evidence"], {key: True for key in RESET_FIELDS}, "verification.reset_evidence")
    require_digest(verification["export_report_sha256"], "verification.export_report_sha256")
    expect_equal(verification["generated_wrapper_sha256"], HASHES["wrapper"], "verification.generated_wrapper_sha256")
    return verification


def validate_tables_metadata(diagnostics: dict, expected_tables: dict[str, np.ndarray]) -> dict:
    expect_equal(set(diagnostics["tables"]), {"gelu", "silu"}, "table scopes")
    result = {}
    for name, expected in expected_tables.items():
        expected_hash = hashlib.sha256(expected.tobytes()).hexdigest()
        expect_equal(
            diagnostics["tables"][name],
            {
                "artifact": f"metrics.{name}.i2", "encoding": "signed Q6.10", "dtype": "<i2",
                "index": "code+32768", "input_count": 65536, "sha256": expected_hash,
                "output_min_raw": int(expected.min()), "output_max_raw": int(expected.max()),
            },
            f"tables.{name}",
        )
        result[name] = {"sha256": expected_hash, "input_count": 65536}
    return result


def expected_training(task_sha256: str) -> dict:
    return {
        "source_kind": "pretrained_torch_checkpoint", "optimizer": None, "optimizer_steps": 0,
        "initial_loss": None, "final_loss": None, "retraining_during_quantized_evaluation": False,
        "research_use": True, "task_sha256": task_sha256, "source_sha256": HASHES["source_checkpoint"],
    }


def validate_sensitivity(sensitivity: dict, task_sha256: str, tokens_sha256: str) -> tuple[list[str], dict]:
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
    expect_equal(sensitivity["weights_sha256"], HASHES["source_weights"], "sensitivity.weights_sha256")
    expect_equal(sensitivity["tokens_sha256"], tokens_sha256, "sensitivity.tokens_sha256")
    expect_equal(sensitivity["token_count"], 14, "sensitivity.token_count")
    training = expected_training(task_sha256)
    expect_equal(set(sensitivity["training"]), TRAINING_FIELDS, "training fields")
    expect_equal(sensitivity["training"], training, "zero-retraining checkpoint evidence")
    checkpoint = sensitivity["checkpoint"]
    expect_equal(set(checkpoint), CHECKPOINT_FIELDS, "checkpoint fields")
    expect_equal(checkpoint["artifact"], "metrics.checkpoint.pt", "checkpoint.artifact")
    expect_equal(checkpoint["research_use"], True, "checkpoint.research_use")
    expect_equal(checkpoint["backend"], "compact", "checkpoint.backend")
    require_digest(checkpoint["sha256"], "checkpoint.sha256")
    expect_equal(checkpoint["weights_sha256"], HASHES["source_weights"], "checkpoint.weights_sha256")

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
            "final_hidden_state_sha256", "reference_final_hidden_state_sha256", "logits_sha256",
            "reference_logits_sha256", "repeat_hidden_state_sha256", "repeat_logits_sha256",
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

    gates = {}
    failures = []
    for scope, values in [("aggregate", aggregate), *per_activation.items()]:
        checks = {
            "perplexity_delta": abs(values["perplexity_delta"]) <= THRESHOLDS["max_abs_perplexity_delta"],
            "top1_agreement": values["top1_agreement"] >= THRESHOLDS["min_top1_agreement"],
            "final_hidden_state_cosine_similarity": values["final_hidden_state_cosine_similarity"] >= THRESHOLDS["min_final_hidden_cosine"],
        }
        gates[scope] = {
            "perplexity_delta": values["perplexity_delta"],
            "abs_perplexity_delta": abs(values["perplexity_delta"]),
            "top1_agreement": values["top1_agreement"],
            "final_hidden_state_cosine_similarity": values["final_hidden_state_cosine_similarity"],
            "passed": checks,
        }
        for metric, passed in checks.items():
            if not passed:
                failures.append(f"{scope}.{metric}")
    return failures, gates


def validate_checkpoint_payload(path: Path, sensitivity: dict, token_seed: int, task_sha256: str, started_ns: int, source_state_dict: dict) -> dict:
    import torch

    require(path.is_file(), "metrics.checkpoint.pt is missing")
    require(path.stat().st_mtime_ns >= started_ns, "checkpoint predates the run")
    checkpoint_hash = sha256(path)
    expect_equal(checkpoint_hash, sensitivity["checkpoint"]["sha256"], "checkpoint file hash")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict), "checkpoint payload must be an object")
    expect_equal(set(payload), {"format", "backend", "model_config", "hf_config", "state_dict", "seeds", "training"}, "checkpoint payload fields")
    expect_equal(payload["format"], "track_d_activation_v2", "checkpoint format")
    expect_equal(payload["backend"], "compact", "checkpoint backend")
    expect_equal(payload["model_config"], CONFIG, "checkpoint model_config")
    expect_equal(payload["hf_config"], None, "checkpoint hf_config")
    expect_equal(payload["seeds"], {"weights": 11, "tokens": token_seed, "torch": 33}, "checkpoint seeds")
    expected_checkpoint_training = {key: value for key, value in expected_training(task_sha256).items() if key != "retraining_during_quantized_evaluation"}
    expect_equal(payload["training"], expected_checkpoint_training, "checkpoint zero-training provenance")
    state_dict = payload["state_dict"]
    expect_equal(set(state_dict), set(source_state_dict), "checkpoint state_dict names")
    for name, source_value in source_state_dict.items():
        value = state_dict[name]
        require(isinstance(value, torch.Tensor), f"checkpoint tensor {name} is invalid")
        expect_equal(value.dtype, source_value.dtype, f"checkpoint tensor {name} dtype")
        expect_equal(tuple(value.shape), tuple(source_value.shape), f"checkpoint tensor {name} shape")
        require(torch.equal(value, source_value), f"checkpoint tensor {name} differs from the fixed source")
    expect_equal(weights_sha256(state_dict), HASHES["source_weights"], "checkpoint weights hash")
    return {
        "sha256": checkpoint_hash, "weights_sha256": HASHES["source_weights"], "backend": "compact",
        "state_dict_tensors": len(state_dict), "source_checkpoint_sha256": HASHES["source_checkpoint"],
        "tensor_identity_to_source": True, "optimizer_steps": 0,
    }


def validate_publication(diagnostics: dict, failures: list[str], batch: str, started_ns: int, expected_tables: dict[str, np.ndarray], checkpoint_hash: str) -> tuple[bool, str | None]:
    measured_status = "fail" if failures else "pass"
    expect_equal(diagnostics["status"], measured_status, "diagnostics status")
    expect_equal(diagnostics["failed_gates"], failures, "diagnostics failed_gates")
    expect_equal(diagnostics["metrics_published"], not failures, "diagnostics metrics_published")
    evidence = diagnostics["evidence"]
    expect_equal(set(evidence), EVIDENCE_FIELDS, "evidence fields")
    expect_equal(evidence["profile_sha256"], HASHES["profile"], "evidence.profile_sha256")
    expect_equal(evidence["behavioral_contract_sha256"], HASHES["behavioral_profile"], "evidence.behavioral_contract_sha256")
    expect_equal(evidence["exporter_sha256"], HASHES["exporter"], "evidence.exporter_sha256")
    expect_equal(evidence["model_config_sha256"], CONFIG_SHA256, "evidence.model_config_sha256")
    expect_equal(evidence["seeds"], diagnostics["seeds"], "evidence.seeds")
    expect_equal(evidence["training"], diagnostics["sensitivity"]["training"], "evidence.training")
    expect_equal(evidence["repeat_inference_identical"], True, "evidence.repeat_inference_identical")
    expect_equal(evidence["checkpoint_sha256"], checkpoint_hash, "evidence.checkpoint_sha256")
    expect_equal(evidence["table_sha256"], {name: hashlib.sha256(values.tobytes()).hexdigest() for name, values in expected_tables.items()}, "evidence.table_sha256")
    paths = artifact_paths(batch)
    if failures:
        require(not paths["metrics"].exists(), "measured failure published metrics.json")
        for name in ("gelu_table", "silu_table"):
            require(not paths[name].exists(), f"measured failure published {paths[name].name}")
        expect_equal(evidence["metrics_sha256"], None, "failed evidence.metrics_sha256")
        return False, None

    require(paths["metrics"].is_file(), "passing diagnostics has no metrics.json")
    require(paths["metrics"].stat().st_mtime_ns >= started_ns, "metrics.json predates the run")
    metrics = load_json(paths["metrics"])
    expect_equal(metrics["status"], "pass", "metrics.status")
    for key, value in metrics.items():
        expect_equal(diagnostics[key], value, f"metrics/diagnostics mismatch {key}")
    metrics_hash = sha256(paths["metrics"])
    expect_equal(evidence["metrics_sha256"], metrics_hash, "evidence.metrics_sha256")
    for name in ("gelu", "silu"):
        path = paths[f"{name}_table"]
        require(path.is_file(), f"missing {name} table sidecar")
        expect_equal(path.stat().st_size, 131072, f"{name} table byte count")
        require(path.stat().st_mtime_ns >= started_ns, f"{name} table predates the run")
        values = np.fromfile(path, dtype="<i2")
        expect_equal(values.shape, (65536,), f"{name} table shape")
        require(np.array_equal(values, expected_tables[name]), f"{name} table differs from exp_030 and exp_031")
        expect_equal(sha256(path), HASHES[f"{name}_table"], f"{name} table sidecar hash")
    return True, metrics_hash


def validate_cleanup() -> dict:
    require(not any(path.is_dir() for path in EXPERIMENT.rglob("obj_dir*")), "generated obj_dir remains")
    for pattern in ("*.vcd", "*.pyc", "*.log", "*.tmp"):
        require(not any(EXPERIMENT.rglob(pattern)), f"generated {pattern} remains")
    require(not any(path.is_dir() for path in EXPERIMENT.rglob("__pycache__")), "Python cache remains")
    return {"obj_dir": 0, "vcd": 0, "pyc": 0, "log": 0, "tmp": 0, "pycache": 0}


def summarize(records: list[dict]) -> dict:
    require(len(records) == 3 and all(record["status"] == "pass" for record in records), "summary requires three passing batches")
    abs_deltas = [record["gates"]["aggregate"]["abs_perplexity_delta"] for record in records]
    cosines = [record["gates"]["aggregate"]["final_hidden_state_cosine_similarity"] for record in records]
    delta_stats = {"min": min(abs_deltas), "median": statistics.median(abs_deltas), "max": max(abs_deltas)}
    cosine_stats = {"min": min(cosines), "median": statistics.median(cosines), "max": max(cosines)}
    worst_per_mode = {}
    for mode in ("gelu", "silu"):
        candidates = [(record, record["gates"][mode]) for record in records]
        worst_delta_record, worst_delta = max(candidates, key=lambda item: item[1]["abs_perplexity_delta"])
        worst_top1_record, worst_top1 = min(candidates, key=lambda item: item[1]["top1_agreement"])
        worst_cosine_record, worst_cosine = min(candidates, key=lambda item: item[1]["final_hidden_state_cosine_similarity"])
        worst_per_mode[mode] = {
            "max_abs_perplexity_delta": worst_delta["abs_perplexity_delta"],
            "max_abs_perplexity_delta_batch": worst_delta_record["batch"],
            "min_top1_agreement": worst_top1["top1_agreement"],
            "min_top1_agreement_batch": worst_top1_record["batch"],
            "min_final_hidden_state_cosine_similarity": worst_cosine["final_hidden_state_cosine_similarity"],
            "min_cosine_batch": worst_cosine_record["batch"],
        }
    stretch_passed = (
        delta_stats["median"] <= STRETCH["max_median_abs_perplexity_delta"]
        and cosine_stats["median"] >= STRETCH["min_median_cosine"]
    )
    return {
        "schema_version": 1,
        "experiment": EXPERIMENT.name,
        "status": "pass",
        "evidence_boundary": "Three token batches from one checkpoint on one compact synthetic next-token task. Not three independent training runs and not production-model evidence.",
        "profile_name": "track_d_activation_v2",
        "profile_sha256": HASHES["profile"],
        "rtl_sha256": HASHES["rtl"],
        "source_checkpoint": {
            "artifact": "experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt",
            "sha256": HASHES["source_checkpoint"], "weights_sha256": HASHES["source_weights"],
            "training_steps": 400,
        },
        "training_steps_per_batch": 0,
        "model_config": CONFIG,
        "model_config_sha256": CONFIG_SHA256,
        "seed_order": ["weights", "tokens", "torch"],
        "fixed_seeds": {"weights": 11, "torch": 33},
        "token_seeds": [record["token_seed"] for record in records],
        "hard_gates": THRESHOLDS,
        "all_nine_gates_per_batch_passed": True,
        "batches": records,
        "aggregate_abs_perplexity_delta": delta_stats,
        "aggregate_final_hidden_state_cosine_similarity": cosine_stats,
        "worst_per_mode": worst_per_mode,
        "stretch": {
            **STRETCH,
            "median_abs_perplexity_delta": delta_stats["median"],
            "median_final_hidden_state_cosine_similarity": cosine_stats["median"],
            "passed": stretch_passed,
        },
    }


def prior_records() -> dict[str, dict]:
    if not AUDIT.is_file():
        return {}
    previous = load_json(AUDIT)
    require(previous.get("experiment") == EXPERIMENT.name, "existing audit belongs to another experiment")
    records = previous.get("batches", [])
    require(isinstance(records, list), "existing audit batches must be a list")
    return {record["batch"]: record for record in records}


def execution_record(batch: str, token_seed: int, started_ns: int, finished_ns: int, profile_exit_code: int, diagnostics: dict) -> dict:
    expect_equal(diagnostics["schema_version"], 2, "execution schema_version")
    expect_equal(diagnostics["profile_name"], "track_d_activation_v2", "execution profile_name")
    expect_equal(diagnostics["oracle_sha256"], HASHES["profile"], "execution oracle_sha256")
    expect_equal(diagnostics["status"], "fail", "execution status")
    expect_equal(diagnostics["failed_gates"], ["execution"], "execution failed_gates")
    expect_equal(diagnostics["metrics_published"], False, "execution metrics_published")
    require(isinstance(diagnostics.get("error"), str) and diagnostics["error"], "execution diagnostics has no error")
    require(profile_exit_code != 0, "execution diagnostics has a zero profile exit")
    require(diagnostics["evidence"]["network_used"] is False, "execution evidence network_used")
    paths = artifact_paths(batch)
    require(not paths["metrics"].exists(), "execution failure published metrics.json")
    for name in ("gelu_table", "silu_table"):
        require(not paths[name].exists(), f"execution failure published {paths[name].name}")
    return {
        "batch": batch, "token_seed": token_seed, "command": fixed_command(batch, token_seed),
        "started_ns": started_ns, "finished_ns": finished_ns, "profile_exit_code": profile_exit_code,
        "status": "blocked", "diagnostics_sha256": sha256(paths["diagnostics"]),
        "checkpoint_present": paths["checkpoint"].is_file(), "error": diagnostics["error"],
    }


def run_audit(target_batch: str | None) -> dict:
    scope = validate_scope()
    frozen_hashes = validate_frozen_hashes()
    history = validate_history_baseline()
    validate_fixed_scripts()
    expected_tables = baseline_tables()
    _, source_state_dict = source_checkpoint_payload()
    previous = prior_records()
    batch_names = [name for name, _ in BATCHES]
    if target_batch is not None:
        require(target_batch in batch_names, f"unknown batch {target_batch}")
        expected_index = len(previous)
        require(expected_index < len(batch_names), "all batches already have audit records")
        expect_equal(target_batch, batch_names[expected_index], "batch order")
    else:
        require(previous, "no batch artifacts have been audited")

    records = []
    blocked = None
    for batch, token_seed in BATCHES:
        if batch not in previous and batch != target_batch:
            break
        prior = previous.get(batch)
        if prior is not None:
            started_ns = int(prior["started_ns"])
            finished_ns = int(prior["finished_ns"])
            profile_exit_code = int(prior["profile_exit_code"])
        else:
            expect_equal(os.environ.get("AUDIT_BATCH"), batch, "AUDIT_BATCH")
            started_ns = int(os.environ["RUN_STARTED_NS"])
            finished_ns = int(os.environ["RUN_FINISHED_NS"])
            profile_exit_code = int(os.environ["PROFILE_EXIT_CODE"])
            require(finished_ns >= started_ns > 0, f"{batch} run timestamps are invalid")
        paths = artifact_paths(batch)
        if prior is not None:
            require(prior["status"] in ("pass", "fail"), f"{batch} prior audit status is invalid")
            expect_equal(sha256(paths["diagnostics"]), prior["diagnostics_sha256"], f"{batch} preserved diagnostics hash")
            expect_equal(sha256(paths["checkpoint"]), prior["checkpoint"]["sha256"], f"{batch} preserved checkpoint hash")
            if prior["status"] == "pass":
                expect_equal(sha256(paths["gelu_table"]), prior["tables"]["gelu"]["sha256"], f"{batch} preserved GELU table hash")
                expect_equal(sha256(paths["silu_table"]), prior["tables"]["silu"]["sha256"], f"{batch} preserved SiLU table hash")
                if prior["metrics_sha256"] is not None:
                    expect_equal(sha256(paths["metrics"]), prior["metrics_sha256"], f"{batch} preserved metrics hash")
            else:
                require(not paths["metrics"].exists(), f"{batch} failed run has metrics")
                require(not paths["gelu_table"].exists() and not paths["silu_table"].exists(), f"{batch} failed run has table sidecars")
                expect_equal(prior["metrics_sha256"], None, f"{batch} failed prior metrics hash")
        diagnostics = load_json(paths["diagnostics"])
        if diagnostics.get("failed_gates") == ["execution"]:
            record = execution_record(batch, token_seed, started_ns, finished_ns, profile_exit_code, diagnostics)
            records.append(record)
            blocked = record
            break

        verification = validate_common(diagnostics, batch, token_seed, started_ns)
        tables = validate_tables_metadata(diagnostics, expected_tables)
        tokens_hash, task_hash = token_evidence(token_seed)
        sensitivity = diagnostics["sensitivity"]
        failures, gates = validate_sensitivity(sensitivity, task_hash, tokens_hash)
        checkpoint = validate_checkpoint_payload(paths["checkpoint"], sensitivity, token_seed, task_hash, started_ns, source_state_dict)
        published, metrics_hash = validate_publication(diagnostics, failures, batch, started_ns, expected_tables, checkpoint["sha256"])
        expected_exit = 0 if published else 1
        expect_equal(profile_exit_code, expected_exit, f"{batch} profile exit code")
        record = {
            "batch": batch, "token_seed": token_seed, "command": fixed_command(batch, token_seed),
            "started_ns": started_ns, "finished_ns": finished_ns, "profile_exit_code": profile_exit_code,
            "run_metadata_basis": prior.get("run_metadata_basis", "exact_run_environment") if prior else os.environ.get("RUN_METADATA_BASIS", "exact_run_environment"),
            "finished_ns_basis": prior.get("finished_ns_basis", "profile_process_exit") if prior else os.environ.get("RUN_FINISHED_BASIS", "profile_process_exit"),
            "status": "pass" if published else "fail",
            "metrics": f"experiments/{EXPERIMENT.name}/{batch}/metrics.json" if published else None,
            "metrics_sha256": metrics_hash, "diagnostics_sha256": sha256(paths["diagnostics"]),
            "checkpoint": checkpoint, "tokens_sha256": tokens_hash, "task_sha256": task_hash,
            "verification": verification, "tables": tables, "sensitivity": sensitivity,
            "gates": gates, "failed_gates": failures, "metrics_published": published,
        }
        records.append(record)
        if failures:
            break

    measured_records = [record for record in records if "tokens_sha256" in record]
    require(len({record["tokens_sha256"] for record in measured_records}) == len(measured_records), "token batches are not distinct")
    require(len({record["task_sha256"] for record in measured_records}) == len(measured_records), "task batches are not distinct")
    if blocked is not None or (records and records[-1]["status"] == "fail"):
        for batch, _ in BATCHES[len(records):]:
            for path in artifact_paths(batch).values():
                require(not path.exists(), f"later batch artifact exists after stop: {path}")
    cleanup = validate_cleanup()
    complete = len(records) == 3 and all(record["status"] == "pass" for record in records)
    experiment_status = "blocked" if blocked else ("fail" if records and records[-1]["status"] == "fail" else "pass")
    audit = {
        "schema_version": 1, "experiment": EXPERIMENT.name,
        "status": "blocked" if blocked else "pass", "experiment_status": experiment_status,
        "complete": complete, "batches_verified": len(records), "scope": scope,
        "frozen_hashes": frozen_hashes, "history_baseline": history,
        "source_checkpoint_sha256": HASHES["source_checkpoint"], "source_weights_sha256": HASHES["source_weights"],
        "model_config_sha256": CONFIG_SHA256, "thresholds": THRESHOLDS, "stretch_thresholds": STRETCH,
        "batches": records, "cleanup": cleanup,
    }
    metadata_bases = {record.get("run_metadata_basis", "exact_run_environment") for record in records}
    if metadata_bases != {"exact_run_environment"}:
        audit["run_metadata_bases"] = sorted(metadata_bases)
    if complete:
        summary = summarize(records)
        write_json(SUMMARY, summary)
        audit["summary_sha256"] = sha256(SUMMARY)
        audit["stretch_passed"] = summary["stretch"]["passed"]
    else:
        require(not SUMMARY.exists(), "partial or failed sweep published summary.json")
    write_json(AUDIT, audit)
    return audit


def preflight() -> dict:
    scope = validate_scope()
    frozen_hashes = validate_frozen_hashes()
    history = validate_history_baseline()
    validate_fixed_scripts()
    baseline_tables()
    source_checkpoint_payload()
    for batch, _ in BATCHES:
        require(not any(path.exists() for path in artifact_paths(batch).values()), f"stale generated artifact in {batch}")
    require(not AUDIT.exists() and not SUMMARY.exists(), "stale audit or summary exists")
    return {"scope": scope, "frozen_hashes": frozen_hashes, "history_baseline": history}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--batch")
    arguments = parser.parse_args()
    try:
        if arguments.preflight:
            preflight()
            print("audit preflight pass")
            return 0
        audit = run_audit(arguments.batch)
    except Exception as error:
        if AUDIT.exists():
            try:
                previous = load_json(AUDIT)
            except Exception:
                previous = None
            if isinstance(previous, dict) and previous.get("experiment") == EXPERIMENT.name and previous.get("batches"):
                previous["last_audit_error"] = str(error)
                write_json(AUDIT, previous)
                print(f"audit fail: {error}; prior batch audit preserved", file=sys.stderr)
                return 1
        failure = {
            "schema_version": 1, "experiment": EXPERIMENT.name, "status": "fail",
            "experiment_status": "blocked", "error": str(error),
            "run_started_ns": os.environ.get("RUN_STARTED_NS"),
            "profile_exit_code": os.environ.get("PROFILE_EXIT_CODE"),
        }
        write_json(AUDIT, failure)
        print(f"audit fail: {error}", file=sys.stderr)
        return 1
    if audit["status"] == "blocked":
        print(f"audit blocked: {audit['batches'][-1].get('error')}", file=sys.stderr)
        return 1
    aggregate = audit["batches"][-1]["gates"]["aggregate"]
    print(
        f"audit pass verdict={audit['experiment_status']} complete={audit['complete']} "
        f"batches={audit['batches_verified']} perplexity_delta={aggregate['perplexity_delta']} "
        f"top1={aggregate['top1_agreement']} cosine={aggregate['final_hidden_state_cosine_similarity']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
