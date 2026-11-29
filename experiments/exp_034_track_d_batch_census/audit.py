#!/usr/bin/env python3
"""Audit the no-stop exp_034 Track D census without rerunning inference."""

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
PRIOR_EXPERIMENT = ROOT / "experiments/exp_033_track_d_unified_q610_token_sweep"
PRIOR_DIAGNOSTICS = PRIOR_EXPERIMENT / "batch_47/diagnostics.json"
AUDIT = EXPERIMENT / "audit.json"
CENSUS = EXPERIMENT / "census.json"
EXECUTION = EXPERIMENT / "execution.json"
TOP = "unified_gelu_silu_q610"
BASE_COMMIT = "645e4b3f61150874c65ac04d7e115b4d480b081d"
EVIDENCE_COMMIT = "fb9e8a9323a0f37c250bb6efc00de98e43eaacef"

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
    "prior_diagnostics": "6cffc09a7b16635ae04e9aa1af08974441c5688f058b6cb4991c818a65b01b77",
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
BATCHES = (("batch_83", 83), ("batch_109", 109))
SCOPES = ("aggregate", "gelu", "silu")
THRESHOLDS = {
    "max_abs_perplexity_delta": 0.15,
    "min_top1_agreement": 0.98,
    "min_final_hidden_cosine": 0.995,
}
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
    "experiments/exp_033_track_d_unified_q610_token_sweep",
    "tools/profiles", "tests", "skills", "RESEARCH_BRIEF.md", "AGENTS.md",
    "orchestrate/zero-dsp-transformer/preferences.md", "LEDGER.csv", "DEAD_ENDS.md",
)
OWNED_PATHS = (
    f"experiments/{EXPERIMENT.name}/", "AGENDA.md", "decisions.tsv", "INSIGHTS.md",
    "orchestrate/zero-dsp-transformer/handoff.md",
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


def git_bytes(path: str, commit: str = BASE_COMMIT) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{commit}:{path}"],
        capture_output=True, timeout=30, check=False,
    )
    require(result.returncode == 0, f"cannot read {commit}:{path}")
    return result.stdout


def validate_scope() -> dict:
    expect_equal(git_output("branch", "--show-current").strip(), "research", "branch")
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
        PRIOR_DIAGNOSTICS: HASHES["prior_diagnostics"],
    }
    for path, expected in checks.items():
        expect_equal(sha256(path), expected, f"fixed hash {path}")
    return {
        **V1_HASHES,
        "tools/profiles/track_d_activation_v2.py": HASHES["profile"],
        "exp_030_rtl": HASHES["rtl"],
        "exp_031_checkpoint": HASHES["source_checkpoint"],
    }


def validate_history_baseline() -> dict:
    ledger_baseline = git_bytes("LEDGER.csv")
    dead_ends_baseline = git_bytes("DEAD_ENDS.md")
    expect_equal(hashlib.sha256(ledger_baseline).hexdigest(), LEDGER_BASELINE_SHA256, "LEDGER baseline hash")
    expect_equal(hashlib.sha256(dead_ends_baseline).hexdigest(), DEAD_ENDS_BASELINE_SHA256, "DEAD_ENDS baseline hash")
    expect_equal((ROOT / "LEDGER.csv").read_bytes(), ledger_baseline, "LEDGER bytes")
    expect_equal((ROOT / "DEAD_ENDS.md").read_bytes(), dead_ends_baseline, "DEAD_ENDS bytes")
    baseline_reader = csv.DictReader(io.StringIO(ledger_baseline.decode("utf-8"), newline=""))
    baseline_rows = list(baseline_reader)
    expect_equal(baseline_reader.fieldnames, LEDGER_FIELDS, "LEDGER schema")
    expect_equal(len(baseline_rows), 19, "historical ledger row count")
    require(all(row["status"] == "pass" for row in baseline_rows), "historical ledger contains a non-pass row")
    require(len({row["exp_id"] for row in baseline_rows}) == 19, "historical ledger experiment IDs are not unique")
    return {
        "base_commit": BASE_COMMIT,
        "ledger_baseline_sha256": LEDGER_BASELINE_SHA256,
        "historical_ledger_rows": 19,
        "ledger_state": "unchanged",
        "dead_ends_baseline_sha256": DEAD_ENDS_BASELINE_SHA256,
        "dead_ends_state": "unchanged",
    }


def validate_fixed_scripts() -> None:
    run_text = (EXPERIMENT / "run.sh").read_text(encoding="utf-8")
    notes_text = (EXPERIMENT / "notes.md").read_text(encoding="utf-8")
    for batch, token_seed in BATCHES:
        command = fixed_command(batch, token_seed)
        expect_equal(run_text.count(command), 1, f"fixed command occurrences in run.sh for {batch}")
        expect_equal(notes_text.count(command), 1, f"fixed command occurrences in notes.md for {batch}")
    invocation_prefix = "source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl"
    expect_equal(run_text.count(invocation_prefix), 2, "profile invocation count")
    require("--training-steps 400" not in run_text, "run.sh contains a training command")
    require("batch_47" not in run_text, "run.sh contains a batch-47 invocation")
    require(os.access(EXPERIMENT / "run.sh", os.X_OK), "run.sh is not executable")
    for phrase in ("## Predeclared hard evidence gates", "## Fixed sensitivity gates", "## Fixed commands"):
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
        "log": directory / "run.log",
    }


def validate_execution() -> dict[str, dict]:
    execution = load_json(EXECUTION)
    expect_equal(execution["schema_version"], 1, "execution.schema_version")
    expect_equal(execution["experiment"], EXPERIMENT.name, "execution.experiment")
    expect_equal(execution["base_commit"], BASE_COMMIT, "execution.base_commit")
    expect_equal(execution["seed_order"], ["weights", "tokens", "torch"], "execution.seed_order")
    expect_equal(execution["fixed_seeds"], {"weights": 11, "torch": 33}, "execution.fixed_seeds")
    expect_equal(
        execution["run_script_sha256"],
        hashlib.sha256(git_bytes(f"experiments/{EXPERIMENT.name}/run.sh", EVIDENCE_COMMIT)).hexdigest(),
        "execution run script hash",
    )
    expect_equal(
        execution["audit_script_sha256"],
        hashlib.sha256(git_bytes(f"experiments/{EXPERIMENT.name}/audit.py", EVIDENCE_COMMIT)).hexdigest(),
        "execution audit script hash",
    )
    expect_equal(set(execution), {
        "schema_version", "experiment", "base_commit", "seed_order", "fixed_seeds",
        "run_script_sha256", "audit_script_sha256", "batches",
    }, "execution fields")
    records = execution["batches"]
    expect_equal(len(records), 2, "execution batch count")
    result = {}
    previous_finished = 0
    for record, (batch, token_seed) in zip(records, BATCHES, strict=True):
        expect_equal(set(record), {
            "batch", "token_seed", "command", "attempt_count", "started_ns", "finished_ns",
            "profile_exit_code", "training_steps", "log", "log_sha256",
        }, f"execution {batch} fields")
        expect_equal(record["batch"], batch, "execution batch order")
        expect_equal(record["token_seed"], token_seed, "execution token seed")
        expect_equal(record["command"], fixed_command(batch, token_seed), f"execution {batch} command")
        expect_equal(record["attempt_count"], 1, f"execution {batch} attempt count")
        expect_equal(record["training_steps"], 0, f"execution {batch} training steps")
        for field in ("started_ns", "finished_ns", "profile_exit_code"):
            require(isinstance(record[field], int) and not isinstance(record[field], bool), f"execution {batch}.{field} must be an integer")
        require(record["started_ns"] > 0, f"execution {batch} start must be positive")
        require(record["finished_ns"] >= record["started_ns"], f"execution {batch} finish precedes start")
        require(record["started_ns"] >= previous_finished, f"execution {batch} overlaps the prior command")
        require(0 <= record["profile_exit_code"] <= 255, f"execution {batch} exit code is invalid")
        expect_equal(record["log"], f"experiments/{EXPERIMENT.name}/{batch}/run.log", f"execution {batch} log path")
        log_path = ROOT / record["log"]
        require(log_path.is_file(), f"execution {batch} log is missing")
        require(log_path.stat().st_size > 0, f"execution {batch} log is empty")
        require(log_path.stat().st_mtime_ns >= record["started_ns"], f"execution {batch} log predates the run")
        expect_equal(sha256(log_path), record["log_sha256"], f"execution {batch} log hash")
        previous_finished = record["finished_ns"]
        result[batch] = record
    require(EXECUTION.stat().st_mtime_ns >= previous_finished, "execution.json predates command completion")
    return result


def validate_common(diagnostics: dict, batch: str, token_seed: int, started_ns: int, diagnostics_path: Path | None = None) -> dict:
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
    path = diagnostics_path if diagnostics_path is not None else artifact_paths(batch)["diagnostics"]
    require(path.stat().st_mtime_ns >= started_ns, f"{batch} diagnostics file predates the run")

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
    scope_values = [("aggregate", sensitivity["aggregate"])] + [(name, per_activation[name]) for name in ("gelu", "silu")]
    for scope, values in scope_values:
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
    for name in ("gelu", "silu"):
        values = per_activation[name]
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
        expected = sum(per_activation[name][field] for name in ("gelu", "silu")) / 2
        if field == "token_count":
            expect_equal(aggregate[field], expected, f"aggregate.{field}")
        else:
            require(math.isclose(aggregate[field], expected, rel_tol=1e-12, abs_tol=1e-12), f"aggregate.{field} is inconsistent")
    expect_equal(aggregate["activation_MaxAE"], max(per_activation[name]["activation_MaxAE"] for name in ("gelu", "silu")), "aggregate.activation_MaxAE")

    gates = {}
    failures = []
    for scope, values in scope_values:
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


def blocked_record(batch: str, token_seed: int, execution: dict, diagnostics: dict | None, error: str) -> dict:
    paths = artifact_paths(batch)
    record = {
        "batch": batch, "token_seed": token_seed, "command": execution["command"],
        "attempt_count": 1, "started_ns": execution["started_ns"], "finished_ns": execution["finished_ns"],
        "profile_exit_code": execution["profile_exit_code"], "status": "blocked",
        "log": execution["log"], "log_sha256": execution["log_sha256"], "error": error,
        "diagnostics_sha256": sha256(paths["diagnostics"]) if paths["diagnostics"].is_file() else None,
        "checkpoint_sha256": sha256(paths["checkpoint"]) if paths["checkpoint"].is_file() else None,
        "metrics_published": False,
    }
    if diagnostics is not None:
        record["diagnostics_failed_gates"] = diagnostics.get("failed_gates")
    return record


def validate_batch(batch: str, token_seed: int, execution: dict, expected_tables: dict[str, np.ndarray], source_state_dict: dict) -> dict:
    paths = artifact_paths(batch)
    started_ns = execution["started_ns"]
    if not paths["diagnostics"].is_file():
        return blocked_record(batch, token_seed, execution, None, "diagnostics.json is missing")
    diagnostics = load_json(paths["diagnostics"])
    if diagnostics.get("failed_gates") == ["execution"]:
        require(execution["profile_exit_code"] != 0, "execution diagnostics has a zero profile exit")
        expect_equal(diagnostics["metrics_published"], False, "execution metrics_published")
        require(isinstance(diagnostics.get("error"), str) and diagnostics["error"], "execution diagnostics has no error")
        require(diagnostics.get("evidence", {}).get("network_used") is False, "execution evidence network_used")
        require(not paths["metrics"].exists(), "execution failure published metrics.json")
        for name in ("gelu_table", "silu_table"):
            require(not paths[name].exists(), f"execution failure published {paths[name].name}")
        return blocked_record(batch, token_seed, execution, diagnostics, diagnostics["error"])

    verification = validate_common(diagnostics, batch, token_seed, started_ns)
    tables = validate_tables_metadata(diagnostics, expected_tables)
    tokens_hash, task_hash = token_evidence(token_seed)
    sensitivity = diagnostics["sensitivity"]
    failures, gates = validate_sensitivity(sensitivity, task_hash, tokens_hash)
    checkpoint = validate_checkpoint_payload(paths["checkpoint"], sensitivity, token_seed, task_hash, started_ns, source_state_dict)
    published, metrics_hash = validate_publication(diagnostics, failures, batch, started_ns, expected_tables, checkpoint["sha256"])
    expected_exit = 0 if published else 1
    expect_equal(execution["profile_exit_code"], expected_exit, f"{batch} profile exit code")
    return {
        "batch": batch, "token_seed": token_seed, "command": execution["command"],
        "attempt_count": 1, "started_ns": started_ns, "finished_ns": execution["finished_ns"],
        "profile_exit_code": execution["profile_exit_code"], "status": "pass" if published else "fail",
        "log": execution["log"], "log_sha256": execution["log_sha256"],
        "metrics": f"experiments/{EXPERIMENT.name}/{batch}/metrics.json" if published else None,
        "metrics_sha256": metrics_hash, "diagnostics_sha256": sha256(paths["diagnostics"]),
        "diagnostics_timestamp_utc": diagnostics["timestamp_utc"], "network_used": diagnostics["network_used"],
        "checkpoint": checkpoint, "tokens_sha256": tokens_hash, "task_sha256": task_hash,
        "verification": verification, "tables": tables, "sensitivity": sensitivity,
        "gates": gates, "failed_gates": failures, "failed_gate_count": len(failures),
        "metrics_published": published,
    }


def validate_prior_batch_47(expected_tables: dict[str, np.ndarray], source_state_dict: dict) -> dict:
    expect_equal(sha256(PRIOR_DIAGNOSTICS), HASHES["prior_diagnostics"], "prior batch-47 diagnostics hash")
    diagnostics = load_json(PRIOR_DIAGNOSTICS)
    expect_equal(diagnostics["seeds"], {"weights": 11, "tokens": 47, "torch": 33}, "prior batch-47 seeds")
    verification = validate_common(diagnostics, "batch_47", 47, 0, PRIOR_DIAGNOSTICS)
    tables = validate_tables_metadata(diagnostics, expected_tables)
    tokens_hash, task_hash = token_evidence(47)
    sensitivity = diagnostics["sensitivity"]
    failures, gates = validate_sensitivity(sensitivity, task_hash, tokens_hash)
    checkpoint = validate_checkpoint_payload(
        PRIOR_EXPERIMENT / "batch_47/metrics.checkpoint.pt", sensitivity, 47, task_hash, 0, source_state_dict,
    )
    expect_equal(diagnostics["status"], "fail", "prior batch-47 status")
    expect_equal(diagnostics["failed_gates"], failures, "prior batch-47 failed gates")
    expect_equal(diagnostics["metrics_published"], False, "prior batch-47 metrics_published")
    expect_equal(diagnostics["evidence"]["metrics_sha256"], None, "prior batch-47 metrics hash")
    require(not (PRIOR_EXPERIMENT / "batch_47/metrics.json").exists(), "prior batch-47 has metrics")
    require(not (PRIOR_EXPERIMENT / "batch_47/metrics.gelu.i2").exists(), "prior batch-47 has GELU sidecar")
    require(not (PRIOR_EXPERIMENT / "batch_47/metrics.silu.i2").exists(), "prior batch-47 has SiLU sidecar")
    return {
        "batch": "batch_47", "token_seed": 47, "status": "fail", "attempt_count": 1,
        "profile_exit_code": 1, "log_sha256": None,
        "source": "experiments/exp_033_track_d_unified_q610_token_sweep/batch_47/diagnostics.json",
        "diagnostics_sha256": HASHES["prior_diagnostics"], "checkpoint_sha256": checkpoint["sha256"],
        "diagnostics_timestamp_utc": diagnostics["timestamp_utc"], "network_used": diagnostics["network_used"],
        "tokens_sha256": tokens_hash, "task_sha256": task_hash, "verification": verification,
        "tables": tables, "sensitivity": sensitivity, "gates": gates,
        "failed_gates": failures, "failed_gate_count": len(failures), "metrics_published": False,
    }


def measured_sensitivity(sensitivity: dict) -> dict:
    fields = (
        "reference_perplexity", "quantized_perplexity", "perplexity_delta", "top1_agreement",
        "final_hidden_state_cosine_similarity", "activation_MSE", "activation_MaxAE", "token_count",
    )
    values = {
        "aggregate": sensitivity["aggregate"],
        "gelu": sensitivity["per_activation"]["gelu"],
        "silu": sensitivity["per_activation"]["silu"],
    }
    return {
        scope: {field: values[scope][field] for field in fields}
        for scope in SCOPES
    }


def concise_record(record: dict) -> dict:
    result = {
        "batch": record["batch"], "token_seed": record["token_seed"],
        "profile_exit_code": record["profile_exit_code"], "attempt_count": record["attempt_count"],
        "diagnostics_sha256": record["diagnostics_sha256"],
        "diagnostics_timestamp_utc": record.get("diagnostics_timestamp_utc"),
        "checkpoint_sha256": record["checkpoint"]["sha256"] if "checkpoint" in record else record.get("checkpoint_sha256"),
        "metrics_sha256": record.get("metrics_sha256"),
        "log_sha256": record["log_sha256"], "failed_gate_count": record.get("failed_gate_count"),
        "failed_gates": record.get("failed_gates"),
    }
    if record["status"] == "blocked":
        result["status"] = "blocked"
        result["error"] = record["error"]
        return result
    verification = record["verification"]
    sensitivity = record["sensitivity"]
    result.update({
        "records_per_mode": verification["records_per_mode"],
        "interleaved_ii1_records": verification["stream_vectors"],
        "ii": verification["ii"], "idle_input_cycles": verification["idle_input_cycles"],
        "valid_gaps": verification["valid_gaps"],
        "latency_cycles_min": verification["latency_cycles_min"],
        "latency_cycles_max": verification["latency_cycles_max"],
        "reset_evidence": verification["reset_evidence"],
        "table_sha256": {name: values["sha256"] for name, values in record["tables"].items()},
        "optimizer_steps": sensitivity["training"]["optimizer_steps"],
        "retraining_during_quantized_evaluation": sensitivity["training"]["retraining_during_quantized_evaluation"],
        "repeat_inference_identical": sensitivity["repeat_inference_identical"],
        "network_used": record["network_used"],
        "sensitivity": measured_sensitivity(sensitivity),
    })
    return result


def worst_per_mode(records: list[dict]) -> dict:
    require(records, "worst per-mode values require measured records")
    result = {}
    for mode in ("gelu", "silu"):
        delta_record = max(records, key=lambda item: abs(item["sensitivity"]["per_activation"][mode]["perplexity_delta"]))
        top1_record = min(records, key=lambda item: item["sensitivity"]["per_activation"][mode]["top1_agreement"])
        cosine_record = min(records, key=lambda item: item["sensitivity"]["per_activation"][mode]["final_hidden_state_cosine_similarity"])
        result[mode] = {
            "max_abs_perplexity_delta": abs(delta_record["sensitivity"]["per_activation"][mode]["perplexity_delta"]),
            "max_abs_perplexity_delta_batch": delta_record["batch"],
            "min_top1_agreement": top1_record["sensitivity"]["per_activation"][mode]["top1_agreement"],
            "min_top1_agreement_batch": top1_record["batch"],
            "min_final_hidden_state_cosine_similarity": cosine_record["sensitivity"]["per_activation"][mode]["final_hidden_state_cosine_similarity"],
            "min_cosine_batch": cosine_record["batch"],
        }
    return result


def build_census(records: list[dict], prior: dict) -> dict:
    measured = [record for record in records if record["status"] in ("pass", "fail")]
    blocked = [record["batch"] for record in records if record["status"] == "blocked"]
    census = {
        "schema_version": 1,
        "experiment": EXPERIMENT.name,
        "evidence_verdict": "complete" if len(measured) == 2 and not blocked else "blocked",
        "profile_sha256": HASHES["profile"],
        "rtl_sha256": HASHES["rtl"],
        "source_checkpoint_sha256": HASHES["source_checkpoint"],
        "source_weights_sha256": HASHES["source_weights"],
        "model_config_sha256": CONFIG_SHA256,
        "seed_order": ["weights", "tokens", "torch"],
        "fixed_seeds": {"weights": 11, "torch": 33},
        "training_steps_per_batch": 0,
        "batches": [concise_record(record) for record in records],
        "failed_gate_counts": {record["batch"]: record.get("failed_gate_count") for record in records},
        "prior_batch_47": concise_record(prior),
    }
    if measured:
        census["worst_per_mode_batches_83_109"] = worst_per_mode(measured)
    if len(measured) == 2:
        three_batch = [prior, *measured]
        census["three_batch_worst_per_mode"] = worst_per_mode(three_batch)
        census["three_batch_failed_gate_count"] = sum(record["failed_gate_count"] for record in three_batch)
    return census


def validate_cleanup() -> dict:
    require(not any(path.is_dir() for path in EXPERIMENT.rglob("obj_dir*")), "generated obj_dir remains")
    for pattern in ("*.vcd", "*.pyc", "*.tmp"):
        require(not any(EXPERIMENT.rglob(pattern)), f"generated {pattern} remains")
    require(not any(path.is_dir() for path in EXPERIMENT.rglob("__pycache__")), "Python cache remains")
    require(not (EXPERIMENT / "summary.json").exists(), "census created a pass summary")
    return {"obj_dir": 0, "vcd": 0, "pyc": 0, "tmp": 0, "pycache": 0, "pass_summary": 0}


def run_audit(write_audit: bool = False) -> dict:
    scope = validate_scope()
    frozen_hashes = validate_frozen_hashes()
    history = validate_history_baseline()
    validate_fixed_scripts()
    expected_tables = baseline_tables()
    _, source_state_dict = source_checkpoint_payload()
    prior = validate_prior_batch_47(expected_tables, source_state_dict)
    executions = validate_execution()
    records = [
        validate_batch(batch, token_seed, executions[batch], expected_tables, source_state_dict)
        for batch, token_seed in BATCHES
    ]
    cleanup = validate_cleanup()
    census = build_census(records, prior)
    census_text = json.dumps(census, indent=2, allow_nan=False) + "\n"
    blocked = [record["batch"] for record in records if record["status"] == "blocked"]
    measured_count = sum(record["status"] in ("pass", "fail") for record in records)
    audit = {
        "schema_version": 1, "experiment": EXPERIMENT.name,
        "audit_status": "blocked" if blocked else "pass",
        "census_complete": measured_count == 2 and not blocked,
        "batches_verified": measured_count, "blocked_batches": blocked,
        "scope": scope, "frozen_hashes": frozen_hashes, "history_baseline": history,
        "execution_sha256": sha256(EXECUTION), "census_sha256": hashlib.sha256(census_text.encode("utf-8")).hexdigest(),
        "prior_batch_47_sha256": HASHES["prior_diagnostics"],
        "source_checkpoint_sha256": HASHES["source_checkpoint"],
        "source_weights_sha256": HASHES["source_weights"],
        "model_config_sha256": CONFIG_SHA256, "thresholds": THRESHOLDS,
        "batches": records, "cleanup": cleanup,
    }
    if write_audit:
        write_json(CENSUS, census)
        write_json(AUDIT, audit)
    return audit


def preflight() -> dict:
    scope = validate_scope()
    frozen_hashes = validate_frozen_hashes()
    history = validate_history_baseline()
    validate_fixed_scripts()
    expected_tables = baseline_tables()
    _, source_state_dict = source_checkpoint_payload()
    validate_prior_batch_47(expected_tables, source_state_dict)
    for batch, _ in BATCHES:
        require(not any(path.exists() for path in artifact_paths(batch).values()), f"stale generated artifact in {batch}")
    for path in (EXECUTION, AUDIT, CENSUS, EXPERIMENT / "summary.json"):
        require(not path.exists(), f"stale {path.name} exists")
    return {"scope": scope, "frozen_hashes": frozen_hashes, "history_baseline": history}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--write-audit", action="store_true", help="publish census.json and audit.json after validation")
    arguments = parser.parse_args()
    try:
        if arguments.preflight:
            preflight()
            print("audit preflight pass")
            return 0
        audit = run_audit(write_audit=arguments.write_audit)
    except Exception as error:
        if AUDIT.is_file() and CENSUS.is_file():
            try:
                previous = load_json(AUDIT)
            except Exception:
                previous = None
            if isinstance(previous, dict) and previous.get("experiment") == EXPERIMENT.name and "census_sha256" in previous:
                print(f"audit fail: {error}; prior audit and census preserved", file=sys.stderr)
                return 1
        failure = {
            "schema_version": 1, "experiment": EXPERIMENT.name, "audit_status": "fail",
            "census_complete": False, "error": str(error),
        }
        if arguments.write_audit:
            write_json(AUDIT, failure)
        print(f"audit fail: {error}", file=sys.stderr)
        return 1
    for record in audit["batches"]:
        if record["status"] == "blocked":
            print(f"audit blocked batch={record['batch']} error={record['error']}", file=sys.stderr)
            continue
        aggregate = record["gates"]["aggregate"]
        print(
            f"audit batch={record['batch']} sensitivity={record['status']} "
            f"failed_gates={record['failed_gate_count']} "
            f"perplexity_delta={aggregate['perplexity_delta']} "
            f"top1={aggregate['top1_agreement']} cosine={aggregate['final_hidden_state_cosine_similarity']}"
        )
    print(f"audit verdict={audit['audit_status']} census_complete={audit['census_complete']} batches={audit['batches_verified']}")
    return 0 if audit["audit_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
