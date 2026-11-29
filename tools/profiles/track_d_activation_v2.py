#!/usr/bin/env python3
"""Track D v2 exhaustive RTL export with trained or offline checkpoint inference.

Research runs use a deterministic compact Transformer trained for 400 Adam
steps, or a local pretrained Torch/HuggingFace GPT-2 checkpoint. No network is
used. Identity self-tests are plumbing only and are marked research_use=false.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.profiles import track_d_activation as behavioral


PROFILE_NAME = "track_d_activation_v2"
PROFILE_PATH = Path(__file__).resolve()
EXPORT_HARNESS_PATH = behavioral.EXPORT_HARNESS_PATH
TORCH_PYTHON = behavioral.TORCH_PYTHON
TOOL_TIMEOUT_SECONDS = 60
SCHEMA_VERSION = 2
VECTOR_COUNT = behavioral.VECTOR_COUNT
TOTAL_VECTORS = behavioral.TOTAL_VECTORS
DEFAULT_TRAINING_STEPS = 400
DEFAULT_MODEL_CONFIG = {
    "vocab_size": 32,
    "d_model": 16,
    "n_layers": 2,
    "n_heads": 2,
    "d_ff": 32,
    "seq_len": 8,
    "batch_size": 2,
}
RESEARCH_THRESHOLDS = {
    "max_abs_perplexity_delta": 0.15,
    "min_top1_agreement": 0.98,
    "min_final_hidden_cosine": 0.995,
}
IDENTITY_THRESHOLDS = {
    "max_activation_mse": 0.0,
    "max_activation_max_ae": 0.0,
    "max_abs_perplexity_delta": 0.0,
    "min_top1_agreement": 1.0,
    "min_final_hidden_cosine": 1.0,
}
ToolTimeout = behavioral.ToolTimeout
run_tool = behavioral.run_tool
sha256 = behavioral.sha256
sha256_bytes = behavioral.sha256_bytes
table_artifact_paths = behavioral.table_artifact_paths
parse_model_config = behavioral.parse_model_config
parse_seeds = behavioral.parse_seeds
model_config_sha256 = behavioral.model_config_sha256
validate_identity_self_test = behavioral.validate_identity_self_test
make_track_d_wrapper = behavioral.make_track_d_wrapper
compute_sensitivity_metrics = behavioral.compute_sensitivity_metrics
aggregate_sensitivity = behavioral.aggregate_sensitivity


class GateFailure(ValueError):
    pass


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def checkpoint_path(metrics_path: Path) -> Path:
    return metrics_path.with_suffix(".checkpoint.pt")


def diagnostics_path(metrics_path: Path) -> Path:
    return metrics_path.with_name("diagnostics.json")


def write_bytes_atomic(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_bytes(value)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_atomic(path: Path, value: dict) -> None:
    write_bytes_atomic(
        path,
        (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    )


def remove_stale_artifacts(metrics_path: Path) -> None:
    paths = [
        metrics_path,
        metrics_path.with_suffix(".json.tmp"),
        checkpoint_path(metrics_path),
        checkpoint_path(metrics_path).with_suffix(".pt.tmp"),
        diagnostics_path(metrics_path),
        diagnostics_path(metrics_path).with_suffix(".json.tmp"),
    ]
    for path in table_artifact_paths(metrics_path).values():
        paths.extend((path, path.with_suffix(path.suffix + ".tmp")))
    for path in paths:
        path.unlink(missing_ok=True)


def _checkpoint_directory_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for file in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(file.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(file.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def validate_checkpoint_source(path: Path | None) -> Path | None:
    if path is None:
        return None
    path = path.resolve()
    if not path.exists():
        raise ValueError(f"checkpoint does not exist: {path}")
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError(f"checkpoint must be a local file or directory: {path}")
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ValueError("HuggingFace checkpoint directory requires config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "gpt2":
        raise ValueError("offline HuggingFace checkpoint supports only local GPT-2")
    if not any((path / name).is_file() for name in ("pytorch_model.bin", "model.safetensors")):
        raise ValueError("HuggingFace checkpoint has no local GPT-2 weights")
    return path


def validate_training_config(steps: int, checkpoint: Path | None, test_only: bool) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise ValueError("training_steps must be an integer")
    if checkpoint is not None:
        if steps != 0:
            raise ValueError("a pretrained checkpoint requires --training-steps 0")
        return 0
    if test_only:
        if not 0 <= steps <= 500:
            raise ValueError("test-only training_steps must be in [0,500]")
        return steps
    if not 300 <= steps <= 500:
        raise ValueError("research training_steps must be in [300,500]")
    return steps


def evaluate_thresholds(sensitivity: dict, identity: bool) -> list[str]:
    thresholds = IDENTITY_THRESHOLDS if identity else RESEARCH_THRESHOLDS
    failures = []
    if "sensitivity" in sensitivity:
        sensitivity = sensitivity["sensitivity"]
    scopes = [("aggregate", sensitivity["aggregate"])]
    scopes.extend(sensitivity["per_activation"].items())
    for scope, values in scopes:
        checks = []
        if identity:
            checks.extend(
                (
                    ("activation_MSE", values["activation_MSE"], thresholds["max_activation_mse"], "<="),
                    ("activation_MaxAE", values["activation_MaxAE"], thresholds["max_activation_max_ae"], "<="),
                )
            )
        checks.extend(
            (
                (
                    "perplexity_delta",
                    abs(values["perplexity_delta"]),
                    thresholds["max_abs_perplexity_delta"],
                    "<=",
                ),
                (
                    "top1_agreement",
                    values["top1_agreement"],
                    thresholds["min_top1_agreement"],
                    ">=",
                ),
                (
                    "final_hidden_state_cosine_similarity",
                    values["final_hidden_state_cosine_similarity"],
                    thresholds["min_final_hidden_cosine"],
                    ">=",
                ),
            )
        )
        for metric, measured, limit, comparison in checks:
            failed = measured > limit if comparison == "<=" else measured < limit
            if failed:
                failures.append(f"{scope}.{metric}")
    return failures


def _finite(value, name: str, minimum=None, maximum=None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return result


def _hash(value, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def validate_worker_report(report: dict) -> dict:
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("worker report has an unsupported schema")
    for key in ("torch_version", "python_version", "numpy_version"):
        if not isinstance(report.get(key), str) or not report[key]:
            raise ValueError(f"worker report requires {key}")
    if report.get("num_threads") != 1 or report.get("device") != "cpu":
        raise ValueError("worker report must prove one CPU thread")
    if report.get("deterministic_algorithms") is not True:
        raise ValueError("worker report must prove deterministic algorithms")
    if report.get("model_training") is not False or report.get("dropout") != 0.0:
        raise ValueError("worker report must prove eval mode and zero dropout")
    _hash(report.get("weights_sha256"), "weights_sha256")
    _hash(report.get("tokens_sha256"), "tokens_sha256")
    token_count = report.get("token_count")
    if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count <= 0:
        raise ValueError("worker report requires a positive token_count")
    training = report.get("training")
    if not isinstance(training, dict):
        raise ValueError("worker report requires training evidence")
    if training.get("retraining_during_quantized_evaluation") is not False:
        raise ValueError("retraining during quantized evaluation is forbidden")
    if report.get("repeat_inference_identical") is not True:
        raise ValueError("worker repeat_inference_identical must be true")
    if not isinstance(training.get("research_use"), bool):
        raise ValueError("training evidence requires research_use")
    _hash(training.get("task_sha256"), "training.task_sha256")
    steps = training.get("optimizer_steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("training optimizer_steps must be a nonnegative integer")
    source = training.get("source_kind")
    if source not in {
        "trained_compact_transformer", "pretrained_torch_checkpoint",
        "pretrained_hf_gpt2", "identity_plumbing",
    }:
        raise ValueError("training source_kind is unsupported")
    if source == "trained_compact_transformer" and training.get("optimizer") != "Adam":
        raise ValueError("trained compact models require Adam evidence")
    if source != "trained_compact_transformer" and steps != 0:
        raise ValueError("pretrained and identity checkpoints must not train")
    checkpoint = report.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("worker report requires checkpoint evidence")
    _hash(checkpoint.get("sha256"), "checkpoint.sha256")
    if not isinstance(checkpoint.get("research_use"), bool):
        raise ValueError("checkpoint evidence requires research_use")
    if checkpoint.get("research_use") != training.get("research_use"):
        raise ValueError("checkpoint and training research_use disagree")
    if checkpoint.get("weights_sha256") != report.get("weights_sha256"):
        raise ValueError("checkpoint weights hash disagrees with inference")
    sensitivity = report.get("sensitivity", report)
    if not isinstance(sensitivity, dict):
        raise ValueError("worker report requires sensitivity metrics")
    per_activation = sensitivity.get("per_activation")
    if not isinstance(per_activation, dict) or set(per_activation) != {"gelu", "silu"}:
        raise ValueError("sensitivity requires GELU and SiLU")
    for scope, values in [
        ("aggregate", sensitivity.get("aggregate")),
        *per_activation.items(),
    ]:
        if not isinstance(values, dict):
            raise ValueError(f"{scope} sensitivity must be an object")
        for name in behavioral.SENSITIVITY_METRICS:
            if name not in values:
                raise ValueError(f"{scope} is missing {name}")
        _finite(values["final_hidden_state_cosine_similarity"], f"{scope}.cosine", -1.0, 1.0)
        _finite(values["reference_perplexity"], f"{scope}.reference_perplexity", 0.0)
        _finite(values["quantized_perplexity"], f"{scope}.quantized_perplexity", 0.0)
        _finite(values["perplexity_delta"], f"{scope}.perplexity_delta")
        _finite(values["top1_agreement"], f"{scope}.top1_agreement", 0.0, 1.0)
        _finite(values["activation_MSE"], f"{scope}.activation_MSE", 0.0)
        _finite(values["activation_MaxAE"], f"{scope}.activation_MaxAE", 0.0)
        if values["token_count"] != token_count:
            raise ValueError(f"{scope}.token_count disagrees with worker token_count")
        expected_delta = values["quantized_perplexity"] - values["reference_perplexity"]
        if not math.isclose(values["perplexity_delta"], expected_delta, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{scope}.perplexity_delta is inconsistent")
    for name, values in per_activation.items():
        for field in (
            "final_hidden_state_sha256", "reference_final_hidden_state_sha256",
            "logits_sha256", "reference_logits_sha256",
            "repeat_hidden_state_sha256", "repeat_logits_sha256",
        ):
            _hash(values.get(field), f"{name}.{field}")
        if values.get("repeat_inference_identical") is not True:
            raise ValueError(f"{name} repeated inference is not bitwise identical")
        if values["repeat_hidden_state_sha256"] != values["final_hidden_state_sha256"]:
            raise ValueError(f"{name} repeated hidden hash differs")
        if values["repeat_logits_sha256"] != values["logits_sha256"]:
            raise ValueError(f"{name} repeated logits hash differs")
        if not isinstance(values.get("bitwise_identical"), bool):
            raise ValueError(f"{name}.bitwise_identical must be boolean")
        equal_hashes = (
            values["final_hidden_state_sha256"] == values["reference_final_hidden_state_sha256"]
            and values["logits_sha256"] == values["reference_logits_sha256"]
        )
        if values["bitwise_identical"] != equal_hashes:
            raise ValueError(f"{name} bitwise claim and hashes disagree")
        if values["bitwise_identical"] and (
            values["final_hidden_state_cosine_similarity"] != 1.0
            or values["perplexity_delta"] != 0.0
            or values["top1_agreement"] != 1.0
        ):
            raise ValueError(f"{name} bitwise equality requires zero downstream delta")
        _finite(values["active_MSE"], f"{name}.active_MSE", 0.0)
        _finite(values["active_max_abs_error"], f"{name}.active_max_abs_error", 0.0)
        _finite(values["active_DWMSE"], f"{name}.active_DWMSE", 0.0)
        if values["activation_vectors"] != behavioral.VECTOR_COUNT:
            raise ValueError(f"{name} activation coverage must be exhaustive")
    expected = behavioral.aggregate_sensitivity(
        {name: {key: values[key] for key in behavioral.SENSITIVITY_METRICS} for name, values in per_activation.items()}
    )
    for name, value in expected.items():
        actual = sensitivity["aggregate"][name]
        if isinstance(value, int):
            if actual != value:
                raise ValueError(f"aggregate.{name} is inconsistent")
        elif not math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"aggregate.{name} is inconsistent")
    return report


def run_torch_worker(request: dict, run_dir: Path) -> dict:
    checkpoint = validate_checkpoint_source(
        Path(request["checkpoint"]) if request.get("checkpoint") else None
    )
    validate_training_config(
        request.get("training_steps", DEFAULT_TRAINING_STEPS),
        checkpoint,
        request.get("test_only", False),
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    request_path = run_dir / "worker-request.json"
    write_json_atomic(request_path, request)
    command = [str(TORCH_PYTHON), str(PROFILE_PATH), "--_worker-request", str(request_path)]
    try:
        run_tool(command, run_dir / "worker.log", timeout=TOOL_TIMEOUT_SECONDS, cwd=ROOT)
    except ToolTimeout:
        raise
    except RuntimeError as error:
        lines = (run_dir / "worker.log").read_text(encoding="utf-8").splitlines()
        detail = next((line for line in reversed(lines) if line.strip()), "no diagnostic")
        raise RuntimeError(f"Torch worker failed: {detail}") from error
    response_path = run_dir / "worker-response.json"
    if not response_path.is_file():
        raise ValueError("Torch worker did not publish a response")
    return validate_worker_report(json.loads(response_path.read_text(encoding="utf-8")))


def _tensor_sha256(tensor) -> str:
    return sha256_bytes(tensor.detach().cpu().contiguous().numpy().tobytes())


def _weights_sha256(model) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _save_checkpoint(path: Path, payload: dict) -> str:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256(path)


def _hf_config(config: dict) -> dict:
    return {
        "vocab_size": int(config["vocab_size"]),
        "d_model": int(config["n_embd"]),
        "n_layers": int(config["n_layer"]),
        "n_heads": int(config["n_head"]),
        "d_ff": int(config.get("n_inner") or 4 * config["n_embd"]),
        "seq_len": min(int(config.get("n_positions", 32)), 32),
        "batch_size": 1,
        "dropout": 0.0,
        "init_std": 0.02,
    }


def torch_worker_main(request_path: Path) -> int:
    import copy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    request = json.loads(request_path.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = parse_seeds(request["seeds"])
    torch.manual_seed(seeds["torch"])
    identity = request["identity"]
    if not isinstance(identity, bool):
        raise ValueError("identity flag must be boolean")
    test_only = request.get("test_only", False)
    checkpoint_source = validate_checkpoint_source(
        Path(request["checkpoint"]) if request.get("checkpoint") else None
    )
    steps = validate_training_config(
        request.get("training_steps", DEFAULT_TRAINING_STEPS), checkpoint_source, test_only
    )
    tables = {}
    for name in ("gelu", "silu"):
        values = np.fromfile(request["tables"][name], dtype="<i2")
        if values.shape != (behavioral.VECTOR_COUNT,):
            raise ValueError(f"{name} table must contain 65,536 int16 values")
        tables[name] = values

    class CausalSelfAttention(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.qkv = nn.Linear(config["d_model"], 3 * config["d_model"])
            self.projection = nn.Linear(config["d_model"], config["d_model"])

        def forward(self, values):
            batch, length, width = values.shape
            heads = self.config["n_heads"]
            qkv = self.qkv(values).reshape(batch, length, 3, heads, width // heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            query, key, value = qkv.unbind(0)
            scores = (query @ key.transpose(-2, -1)) / math.sqrt(width // heads)
            mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            attended = (F.softmax(scores, dim=-1) @ value).transpose(1, 2).reshape(batch, length, width)
            return self.projection(attended)

    class FeedForward(nn.Module):
        def __init__(self, config, activation):
            super().__init__()
            self.expand = nn.Linear(config["d_model"], config["d_ff"])
            self.activation = activation
            self.contract = nn.Linear(config["d_ff"], config["d_model"])

        def forward(self, values):
            return self.contract(self.activation(self.expand(values)))

    class TransformerBlock(nn.Module):
        def __init__(self, config, activation):
            super().__init__()
            self.attention_norm = nn.LayerNorm(config["d_model"])
            self.attention = CausalSelfAttention(config)
            self.feed_forward_norm = nn.LayerNorm(config["d_model"])
            self.feed_forward = FeedForward(config, activation)

        def forward(self, values):
            values = values + self.attention(self.attention_norm(values))
            return values + self.feed_forward(self.feed_forward_norm(values))

    class CompactTransformer(nn.Module):
        def __init__(self, config, activation):
            super().__init__()
            self.embedding = nn.Embedding(config["vocab_size"], config["d_model"])
            self.blocks = nn.ModuleList([TransformerBlock(config, activation) for _ in range(config["n_layers"])])
            self.final_norm = nn.LayerNorm(config["d_model"])
            self.lm_head = nn.Linear(config["d_model"], config["vocab_size"])

        def forward(self, tokens):
            hidden = self.embedding(tokens)
            for block in self.blocks:
                hidden = block(hidden)
            hidden = self.final_norm(hidden)
            return hidden, self.lm_head(hidden)

    class ExactGELU(nn.Module):
        def forward(self, values):
            return F.gelu(values, approximate="none")

    class ExactSiLU(nn.Module):
        def forward(self, values):
            return F.silu(values)

    class IdentityActivation(nn.Module):
        def forward(self, values):
            return behavioral.quantize_codes(values).to(torch.float32) / behavioral.FIXED_POINT_SCALE

    class TableActivation(nn.Module):
        def __init__(self, table):
            super().__init__()
            self.table = torch.from_numpy(table.astype(np.float32) / behavioral.FIXED_POINT_SCALE)

        def forward(self, values):
            codes = behavioral.quantize_codes(values)
            return self.table[codes.to(torch.int64) - behavioral.INT16_MIN]

    def build_compact(config, activation):
        torch.manual_seed(seeds["weights"])
        model = CompactTransformer(config, activation)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    module.weight.normal_(mean=0.0, std=config["init_std"])
                if isinstance(module, nn.Linear) and module.bias is not None:
                    module.bias.zero_()
                elif isinstance(module, nn.LayerNorm):
                    module.weight.fill_(1.0)
                    module.bias.zero_()
        return model

    backend = "compact"
    hf_config = None
    source_hash = None
    optimizer_steps = 0
    initial_loss = None
    final_loss = None
    research_use = not identity and not test_only
    checkpoint_research_use = None
    if checkpoint_source is not None and checkpoint_source.is_dir():
        from transformers import AutoConfig, AutoModelForCausalLM

        hf_config = json.loads((checkpoint_source / "config.json").read_text(encoding="utf-8"))
        config = _hf_config(hf_config)
        backend = "hf_gpt2"
        source_hash = _checkpoint_directory_sha256(checkpoint_source)
        base_model = AutoModelForCausalLM.from_pretrained(
            str(checkpoint_source), local_files_only=True
        ).to("cpu").eval()
        for module in base_model.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
        source_kind = "pretrained_hf_gpt2"
    elif checkpoint_source is not None:
        payload = torch.load(checkpoint_source, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("Torch checkpoint must be a state dict or track_d_activation_v2 payload")
        if isinstance(payload.get("format"), str) and payload.get("format") == "track_d_activation_v2":
            config = payload["model_config"]
            parse_model_config(config)
            state_dict = payload["state_dict"]
            saved_hf_config = payload.get("hf_config")
            if saved_hf_config is None and config != parse_model_config(request["model_config"]):
                raise ValueError("checkpoint model_config does not match --model-config")
            checkpoint_research_use = payload.get("training", {}).get("research_use")
            if not isinstance(checkpoint_research_use, bool):
                raise ValueError("checkpoint training evidence requires research_use")
        else:
            config = parse_model_config(request["model_config"])
            state_dict = payload
            saved_hf_config = None
        source_hash = sha256(checkpoint_source)
        if saved_hf_config is not None:
            from transformers import AutoConfig, AutoModelForCausalLM

            hf_config = saved_hf_config
            backend = "hf_gpt2"
            base_model = AutoModelForCausalLM.from_config(AutoConfig.from_dict(hf_config)).to("cpu").eval()
        else:
            base_model = build_compact(config, ExactGELU())
        base_model.load_state_dict(state_dict, strict=True)
        base_model.eval()
        source_kind = "pretrained_torch_checkpoint"
    else:
        config = parse_model_config(request["model_config"])
        base_model = build_compact(config, ExactGELU())
        source_kind = "identity_plumbing" if identity else "trained_compact_transformer"
    if checkpoint_research_use is False:
        research_use = False

    generator = torch.Generator(device="cpu").manual_seed(seeds["tokens"])
    tokens = torch.randint(
        0, config["vocab_size"],
        (config["batch_size"], config["seq_len"]),
        generator=generator,
        dtype=torch.int64,
    )
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]
    task_sha256 = sha256_bytes(
        json.dumps(
            {"kind": "seeded_next_token", "tokens": tokens.tolist(), "vocab_size": config["vocab_size"]},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    if source_kind == "trained_compact_transformer":
        base_model.train()
        optimizer = torch.optim.Adam(base_model.parameters(), lr=3e-3)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            logits = base_model(inputs)[1]
            loss = F.cross_entropy(logits.reshape(-1, config["vocab_size"]), targets.reshape(-1))
            if initial_loss is None:
                initial_loss = float(loss.detach())
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach())
        optimizer_steps = steps
        base_model.eval()

    checkpoint_payload = {
        "format": "track_d_activation_v2",
        "backend": backend,
        "model_config": config,
        "hf_config": hf_config,
        "state_dict": base_model.state_dict(),
        "seeds": seeds,
        "training": {
            "source_kind": source_kind,
            "optimizer": "Adam" if optimizer_steps else None,
            "optimizer_steps": optimizer_steps,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "task_sha256": task_sha256,
            "research_use": research_use,
            "source_sha256": source_hash,
        },
    }
    checkpoint_output = Path(request["checkpoint_output"])
    checkpoint_hash = _save_checkpoint(checkpoint_output, checkpoint_payload)
    weights_hash = _weights_sha256(base_model)

    def replace_hf_activation(model, activation):
        for block in model.transformer.h:
            block.act = activation
        return model

    def inference(model):
        if backend == "hf_gpt2":
            output = model(inputs, output_hidden_states=True, use_cache=False)
            return output.hidden_states[-1], output.logits
        return model(inputs)

    exhaustive_inputs = torch.from_numpy(
        np.arange(behavioral.INT16_MIN, behavioral.INT16_MAX + 1, dtype=np.int16).astype(np.float32)
        / behavioral.FIXED_POINT_SCALE
    )
    active_slice = slice(
        int(behavioral.ACTIVE_RANGE[0] * behavioral.FIXED_POINT_SCALE) - behavioral.INT16_MIN,
        int(behavioral.ACTIVE_RANGE[1] * behavioral.FIXED_POINT_SCALE) - behavioral.INT16_MIN + 1,
    )
    active_inputs = exhaustive_inputs[active_slice]
    active_weights = torch.exp(-0.5 * (active_inputs / behavioral.DWMSE_SIGMA).square())
    reference_activations = {
        "gelu": IdentityActivation() if identity else ExactGELU(),
        "silu": IdentityActivation() if identity else ExactSiLU(),
    }
    quantized_activations = {name: TableActivation(table) for name, table in tables.items()}
    per_activation = {}
    weight_hashes = set()
    for name in ("gelu", "silu"):
        if backend == "hf_gpt2":
            reference_model = replace_hf_activation(copy.deepcopy(base_model), reference_activations[name]).eval()
            quantized_model = replace_hf_activation(copy.deepcopy(base_model), quantized_activations[name]).eval()
        else:
            reference_model = build_compact(config, reference_activations[name])
            quantized_model = build_compact(config, quantized_activations[name])
            reference_model.load_state_dict(base_model.state_dict(), strict=True)
            quantized_model.load_state_dict(base_model.state_dict(), strict=True)
            reference_model.eval()
            quantized_model.eval()
        weight_hashes.update((_weights_sha256(reference_model), _weights_sha256(quantized_model)))
        with torch.inference_mode():
            reference_hidden, reference_logits = inference(reference_model)
            quantized_hidden, quantized_logits = inference(quantized_model)
            repeat_hidden, repeat_logits = inference(quantized_model)
            reference_table = reference_activations[name](exhaustive_inputs)
            quantized_table = quantized_activations[name].table
            metrics = compute_sensitivity_metrics(
                reference_logits,
                quantized_logits,
                targets,
                reference_hidden,
                quantized_hidden,
                [reference_table],
                [quantized_table],
            )
        metrics.update(
            {
                "final_hidden_state_sha256": _tensor_sha256(quantized_hidden),
                "reference_final_hidden_state_sha256": _tensor_sha256(reference_hidden),
                "logits_sha256": _tensor_sha256(quantized_logits),
                "reference_logits_sha256": _tensor_sha256(reference_logits),
                "repeat_hidden_state_sha256": _tensor_sha256(repeat_hidden),
                "repeat_logits_sha256": _tensor_sha256(repeat_logits),
                "repeat_inference_identical": torch.equal(quantized_hidden, repeat_hidden)
                and torch.equal(quantized_logits, repeat_logits),
                "bitwise_identical": torch.equal(reference_hidden, quantized_hidden)
                and torch.equal(reference_logits, quantized_logits),
                "final_hidden_state_shape": list(reference_hidden.shape),
                "logits_shape": list(reference_logits.shape),
                "active_MSE": float((quantized_table[active_slice] - reference_table[active_slice]).square().mean().item()),
                "active_max_abs_error": float(torch.max(torch.abs(quantized_table[active_slice] - reference_table[active_slice])).item()),
                "active_DWMSE": float(
                    (
                        torch.sum(
                            (quantized_table[active_slice] - reference_table[active_slice]).square()
                            * active_weights
                        )
                        / torch.sum(active_weights)
                    ).item()
                ),
                "dwmse_sigma": behavioral.DWMSE_SIGMA,
                "activation_vectors": behavioral.VECTOR_COUNT,
            }
        )
        per_activation[name] = metrics
    if len(weight_hashes) != 1 or weights_hash not in weight_hashes:
        raise ValueError("reference, quantized, and checkpoint weights differ")

    report = {
        "schema_version": SCHEMA_VERSION,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "num_threads": torch.get_num_threads(),
        "deterministic_algorithms": True,
        "device": "cpu",
        "model_training": False,
        "dropout": 0.0,
        "repeat_inference_identical": all(
            values["repeat_inference_identical"] for values in per_activation.values()
        ),
        "model_config": config,
        "model_config_sha256": model_config_sha256(config),
        "weights_sha256": weights_hash,
        "tokens_sha256": _tensor_sha256(tokens),
        "token_count": int(targets.numel()),
        "training": {
            "source_kind": source_kind,
            "optimizer": "Adam" if optimizer_steps else None,
            "optimizer_steps": optimizer_steps,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "retraining_during_quantized_evaluation": False,
            "research_use": research_use,
            "task_sha256": task_sha256,
            "source_sha256": source_hash,
        },
        "checkpoint": {
            "artifact": checkpoint_output.name,
            "sha256": checkpoint_hash,
            "research_use": research_use,
            "weights_sha256": weights_hash,
            "backend": backend,
        },
        "aggregate": aggregate_sensitivity(per_activation),
        "per_activation": per_activation,
    }
    write_json_atomic(
        request_path.with_name("worker-response.json"),
        validate_worker_report(report),
    )
    return 0


def finalize_result(metrics_path: Path, metrics: dict, args: argparse.Namespace) -> dict:
    failures = evaluate_thresholds(metrics["sensitivity"], args.identity_self_test)
    diagnostics = dict(metrics)
    diagnostics.update(
        {
            "status": "fail" if failures else "pass",
            "failed_gates": failures,
            "metrics_published": not failures,
            "evidence": {
                "profile_sha256": sha256(PROFILE_PATH),
                "behavioral_contract_sha256": sha256(behavioral.PROFILE_PATH),
                "exporter_sha256": sha256(EXPORT_HARNESS_PATH),
                "checkpoint_sha256": metrics["checkpoint"]["sha256"],
                "table_sha256": {
                    name: values["sha256"] for name, values in metrics["tables"].items()
                },
                "model_config_sha256": metrics["model_config_sha256"],
                "seeds": metrics["seeds"],
                "training": metrics["sensitivity"]["training"],
                "repeat_inference_identical": all(
                    values["repeat_inference_identical"]
                    for values in metrics["sensitivity"]["per_activation"].values()
                ),
                "metrics_sha256": None,
            },
        }
    )
    if failures:
        write_json_atomic(diagnostics_path(metrics_path), diagnostics)
        metrics_path.unlink(missing_ok=True)
        for path in table_artifact_paths(metrics_path).values():
            path.unlink(missing_ok=True)
        raise GateFailure("failed gates: " + "; ".join(failures))
    return metrics


def _measure_into(args: argparse.Namespace, output_path: Path, evidence: dict) -> dict:
    rtl = args.rtl.resolve()
    if not rtl.is_file():
        raise ValueError(f"RTL source does not exist: {rtl}")
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", args.top) is None:
        raise ValueError("top must be a Verilog identifier")
    config = parse_model_config(args.model_config)
    seeds = parse_seeds(args.seeds)
    evidence.update(
        {
            "source_sha256": {str(rtl): sha256(rtl)},
            "model_config": config,
            "model_config_sha256": model_config_sha256(config),
            "seeds": seeds,
            "tables": {},
            "checkpoint": None,
        }
    )
    checkpoint = validate_checkpoint_source(args.checkpoint)
    validate_training_config(args.training_steps, checkpoint, args.test_only)
    identity = validate_identity_self_test(rtl, args.top, args.identity_self_test)
    if args.identity_negative_control and not identity:
        raise ValueError("identity negative control requires --identity-self-test")
    verilator = behavioral.require_tool("verilator")
    if not TORCH_PYTHON.is_file():
        raise ValueError(f"missing Track D Torch runtime: {TORCH_PYTHON}")
    with tempfile.TemporaryDirectory(prefix="track-d-activation-v2-") as temporary:
        run_dir = Path(temporary)
        wrapper_path = run_dir / "track_d_activation_top.sv"
        wrapper_path.write_text(make_track_d_wrapper(args.top), encoding="utf-8")
        version = behavioral.tool_version(verilator, run_dir / "verilator-version.log")
        build_dir = run_dir / "obj_dir"
        verilator_command = [
            verilator, "--cc", "--exe", "--build", "--build-jobs", "1", "--assert",
            "--top-module", "track_d_activation_top", "--prefix", "Vtrack_d_activation_top",
            "--Mdir", str(build_dir), "-CFLAGS", "-std=c++17 -O2",
            "-o", "track_d_activation_sim", str(wrapper_path), str(rtl),
            str(EXPORT_HARNESS_PATH),
        ]
        run_tool(verilator_command, run_dir / "verilator.log", timeout=TOOL_TIMEOUT_SECONDS, cwd=ROOT)
        table_path = run_dir / "table.tsv"
        report_path = run_dir / "export-report.json"
        simulation_command = [
            str(build_dir / "track_d_activation_sim"),
            f"+table={table_path}", f"+report={report_path}",
        ]
        run_tool(simulation_command, run_dir / "simulation.log", timeout=TOOL_TIMEOUT_SECONDS, cwd=ROOT)
        tables = behavioral.parse_table_export(table_path.read_text(encoding="utf-8"))
        export_report = behavioral.parse_export_report(report_path)
        behavioral.validate_export_against_tables(tables, export_report)
        evidence["verification"] = {
            "input_count": export_report["input_count"],
            "output_count": export_report["output_count"],
            "unique_mode_inputs": export_report["unique_mode_inputs"],
            "accuracy_stream_equal": True,
            "ii": 1,
            "back_to_back": True,
            "idle_input_cycles": 0,
            "valid_gaps": 0,
            "reset_clears_valid_out": True,
            "export_report_sha256": sha256(report_path),
        }
        evidence["tables"] = {
            name: {"sha256": behavioral.table_sha256(tables[mode]), "input_count": behavioral.VECTOR_COUNT}
            for mode, name in behavioral.MODE_NAMES.items()
        }
        if identity:
            for table in tables.values():
                if behavioral.table_sha256(table) != behavioral.IDENTITY_TABLE_SHA256:
                    raise ValueError("identity table hash does not match literal Q6.10 identity")
        elif np.array_equal(tables[0], tables[1]):
            raise ValueError("research tables ignore runtime mode selection")
        if args.identity_negative_control:
            tables = {mode: behavioral.perturb_identity_table(table) for mode, table in tables.items()}
            evidence["tables"] = {
                name: {"sha256": behavioral.table_sha256(tables[mode]), "input_count": behavioral.VECTOR_COUNT}
                for mode, name in behavioral.MODE_NAMES.items()
            }
        worker_tables = {}
        for mode, name in behavioral.MODE_NAMES.items():
            path = run_dir / f"{name}.i2"
            path.write_bytes(tables[mode].astype("<i2").tobytes())
            worker_tables[name] = str(path)
        evidence["checkpoint"] = {
            "artifact": checkpoint_path(output_path).name,
            "sha256": sha256(checkpoint_path(output_path)) if checkpoint_path(output_path).is_file() else None,
        }
        sensitivity = run_torch_worker(
            {
                "model_config": config,
                "seeds": seeds,
                "tables": worker_tables,
                "identity": identity,
                "checkpoint": str(checkpoint) if checkpoint else None,
                "checkpoint_output": str(checkpoint_path(output_path)),
                "training_steps": args.training_steps,
                "test_only": args.test_only,
            },
            run_dir / "torch",
        )
        evidence["checkpoint"] = sensitivity["checkpoint"]
        evidence["sensitivity"] = sensitivity
        evidence["model_config"] = sensitivity["model_config"]
        evidence["model_config_sha256"] = sensitivity["model_config_sha256"]
        config = sensitivity["model_config"]
        table_evidence = {}
        for mode, name in behavioral.MODE_NAMES.items():
            table_evidence[name] = {
                "artifact": table_artifact_paths(output_path)[name].name,
                "encoding": "signed Q6.10",
                "dtype": "<i2",
                "index": "code+32768",
                "input_count": behavioral.VECTOR_COUNT,
                "sha256": behavioral.table_sha256(tables[mode]),
                "output_min_raw": int(tables[mode].min()),
                "output_max_raw": int(tables[mode].max()),
            }
        metrics = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "oracle_sha256": sha256(PROFILE_PATH),
            "behavioral_contract_sha256": sha256(behavioral.PROFILE_PATH),
            "exporter_sha256": sha256(EXPORT_HARNESS_PATH),
            "status": "pass",
            "timestamp_utc": timestamp(),
            "top": args.top,
            "source_sha256": {str(rtl): sha256(rtl)},
            "model_config": config,
            "model_config_sha256": sensitivity["model_config_sha256"],
            "seeds": seeds,
            "input": {
                "encoding": "signed Q6.10",
                "width": behavioral.INPUT_WIDTH,
                "scale": behavioral.FIXED_POINT_SCALE,
                "vectors_per_mode": behavioral.VECTOR_COUNT,
                "total_vectors": behavioral.TOTAL_VECTORS,
                "exhaustive_per_mode": True,
                "modes": {"0": "gelu", "1": "silu"},
                "active_range": list(behavioral.ACTIVE_RANGE),
            },
            "verification": {
                "input_count": export_report["input_count"],
                "output_count": export_report["output_count"],
                "unique_mode_inputs": export_report["unique_mode_inputs"],
                "accuracy_records": export_report["input_count"],
                "stream_vectors": export_report["input_count"],
                "records_per_mode": {
                    behavioral.MODE_NAMES[mode]: count
                    for mode, count in export_report["mode_counts"].items()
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
                "latency_cycles_min": export_report["latency_cycles_min"],
                "latency_cycles_max": export_report["latency_cycles_max"],
                "reset_clears_valid_out": True,
                "reset_evidence": export_report["reset"],
                "export_report_sha256": sha256(report_path),
                "generated_wrapper_sha256": sha256(wrapper_path),
            },
            "reference": {
                "kind": "identity_q610_self_test" if identity else "builtin_fp32_activation_reference",
                "research_use": sensitivity["checkpoint"]["research_use"],
                "mode_0": "Q6.10 identity self-test" if identity else "F.gelu(x, approximate='none')",
                "mode_1": "Q6.10 identity self-test" if identity else "F.silu(x)",
                "identity_table_sha256": behavioral.IDENTITY_TABLE_SHA256 if identity else None,
            },
            "tables": table_evidence,
            "sensitivity": sensitivity,
            "token_count": sensitivity["token_count"],
            "checkpoint": sensitivity["checkpoint"],
            "torch_version": sensitivity["torch_version"],
            "tool_versions": {"verilator": version, "torch": sensitivity["torch_version"]},
            "thresholds": IDENTITY_THRESHOLDS if identity else RESEARCH_THRESHOLDS,
            "commands": {
                "verilator": shlex.join(verilator_command),
                "simulation": shlex.join(simulation_command),
                "torch_worker": f"{shlex.join([str(TORCH_PYTHON), str(PROFILE_PATH)])} --_worker-request REQUEST.json",
            },
            "eda_timeout_seconds": TOOL_TIMEOUT_SECONDS,
            "subprocess_timeout_seconds": TOOL_TIMEOUT_SECONDS,
            "network_used": False,
        }
        finalized = finalize_result(output_path, metrics, args)
        for mode, name in behavioral.MODE_NAMES.items():
            write_bytes_atomic(
                table_artifact_paths(output_path)[name],
                tables[mode].astype("<i2").tobytes(),
            )
        write_json_atomic(output_path, finalized)
        diagnostics = dict(finalized)
        diagnostics.update(
            {
                "status": "pass",
                "failed_gates": [],
                "metrics_published": True,
                "evidence": {
                    "profile_sha256": sha256(PROFILE_PATH),
                    "behavioral_contract_sha256": sha256(behavioral.PROFILE_PATH),
                    "exporter_sha256": sha256(EXPORT_HARNESS_PATH),
                    "checkpoint_sha256": finalized["checkpoint"]["sha256"],
                    "table_sha256": {
                        name: values["sha256"] for name, values in finalized["tables"].items()
                    },
                    "model_config_sha256": finalized["model_config_sha256"],
                    "seeds": finalized["seeds"],
                    "training": finalized["sensitivity"]["training"],
                    "repeat_inference_identical": all(
                        values["repeat_inference_identical"]
                        for values in finalized["sensitivity"]["per_activation"].values()
                    ),
                    "metrics_sha256": sha256(output_path),
                },
            }
        )
        write_json_atomic(diagnostics_path(output_path), diagnostics)
        return finalized


def measure(args: argparse.Namespace) -> dict:
    output_path = args.output_metrics.resolve()
    if args.checkpoint is not None and args.checkpoint.resolve() == checkpoint_path(output_path):
        output_path.unlink(missing_ok=True)
        for path in table_artifact_paths(output_path).values():
            path.unlink(missing_ok=True)
        write_json_atomic(
            diagnostics_path(output_path),
            {
                "schema_version": SCHEMA_VERSION,
                "profile_name": PROFILE_NAME,
                "status": "fail",
                "failed_gates": ["configuration.checkpoint_alias"],
                "metrics_published": False,
                "error": "--checkpoint must not alias the output checkpoint artifact",
            },
        )
        raise ValueError("--checkpoint must not alias the output checkpoint artifact")
    remove_stale_artifacts(output_path)
    evidence = {}
    try:
        return _measure_into(args, output_path, evidence)
    except BaseException as error:
        output_path.unlink(missing_ok=True)
        for path in table_artifact_paths(output_path).values():
            path.unlink(missing_ok=True)
        if isinstance(error, GateFailure):
            raise
        checkpoint = checkpoint_path(output_path)
        if checkpoint.is_file() and isinstance(evidence.get("checkpoint"), dict):
            evidence["checkpoint"]["artifact"] = checkpoint.name
            evidence["checkpoint"]["sha256"] = sha256(checkpoint)
        try:
            failure_config = parse_model_config(args.model_config)
        except (ValueError, OSError):
            failure_config = None
        try:
            failure_seeds = parse_seeds(args.seeds)
        except (ValueError, TypeError):
            failure_seeds = None
        diagnostics = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "oracle_sha256": sha256(PROFILE_PATH),
            "behavioral_contract_sha256": sha256(behavioral.PROFILE_PATH),
            "status": "fail",
            "failed_gates": ["execution"],
            "metrics_published": False,
            "timestamp_utc": timestamp(),
            "error": str(error),
            "model_config": evidence.get("model_config", failure_config),
            "model_config_sha256": evidence.get("model_config_sha256") or (model_config_sha256(failure_config) if failure_config else None),
            "seeds": evidence.get("seeds", failure_seeds),
            "tables": evidence.get("tables", {}),
            "verification": evidence.get("verification"),
            "sensitivity": evidence.get("sensitivity"),
            "checkpoint": evidence.get("checkpoint") or ({
                "artifact": checkpoint.name,
                "sha256": sha256(checkpoint) if checkpoint.is_file() else None,
            } if checkpoint.is_file() else None),
            "evidence": {
                **evidence,
                "profile_sha256": sha256(PROFILE_PATH),
                "exporter_sha256": sha256(EXPORT_HARNESS_PATH),
                "network_used": False,
            },
        }
        write_json_atomic(diagnostics_path(output_path), diagnostics)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtl", required=True, type=Path)
    parser.add_argument("--top", required=True)
    parser.add_argument("--output-metrics", required=True, type=Path)
    parser.add_argument("--model-config", default=json.dumps(DEFAULT_MODEL_CONFIG))
    parser.add_argument("--seeds", default="11,22,33")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--training-steps", type=int, default=DEFAULT_TRAINING_STEPS)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--identity-self-test", action="store_true")
    parser.add_argument("--identity-negative-control", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-request", type=Path, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    if "--_worker-request" in sys.argv:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--_worker-request", required=True, type=Path)
        args = parser.parse_args()
        try:
            return torch_worker_main(args._worker_request)
        except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
            print(f"track_d_activation_v2 worker: {error}", file=sys.stderr)
            return 1
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--output-metrics", type=Path)
    preliminary.add_argument("--checkpoint", type=Path)
    known, _ = preliminary.parse_known_args()
    if known.output_metrics is not None:
        output_path = known.output_metrics.resolve()
        if known.checkpoint is not None and known.checkpoint.resolve() == checkpoint_path(output_path):
            output_path.unlink(missing_ok=True)
            for path in table_artifact_paths(output_path).values():
                path.unlink(missing_ok=True)
            diagnostics_path(output_path).unlink(missing_ok=True)
        else:
            remove_stale_artifacts(output_path)
    args = build_parser().parse_args()
    try:
        metrics = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError, KeyError) as error:
        print(f"track_d_activation_v2.py: {error}", file=sys.stderr)
        return 1
    aggregate = metrics["sensitivity"]["aggregate"]
    print(
        f"pass {PROFILE_NAME} records={metrics['verification']['input_count']} "
        f"checkpoint={metrics['checkpoint']['sha256']} "
        f"cosine={aggregate['final_hidden_state_cosine_similarity']} "
        f"perplexity_delta={aggregate['perplexity_delta']} "
        f"top1_agreement={aggregate['top1_agreement']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
