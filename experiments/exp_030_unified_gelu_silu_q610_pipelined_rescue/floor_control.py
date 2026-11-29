#!/usr/bin/env python3
"""Deterministic Rule A floor and exp_023 bit-exact controls for exp_030."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
BASELINE = ROOT / "experiments" / "exp_023_unified_gelu_silu_q610"
PROFILE = ROOT / "tools" / "profiles" / "multi_mode_q610_stream.py"
BEHAVIORAL_PROFILE = ROOT / "tools" / "profiles" / "multi_mode_q610.py"
ARTIFACT = EXPERIMENT / "model_control.json"

PROFILE_SHA256 = "3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49"
BEHAVIORAL_SHA256 = "b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef"
BASELINE_REFERENCE_SHA256 = "7c8dcad1b167804200ae0c6c80ca165d343ef9760a2aba8e3391bc98a8f9310e"
BASELINE_OUTPUT_SHA256 = "79a5e0782e7628e4f286b301acee6ec428417798ed0faf22e10923850b155f8c"

GATES = {
    "aggregate": {
        "active_MSE": 1.173643018944515e-06,
        "full_MSE": 4.207454387702731e-07,
        "active_max_abs_error": 0.0044251087806624345,
        "full_max_abs_error": 0.0044251087806624345,
        "active_DWMSE": 2.031681253174662e-06,
        "rescue_max_abs_error": 0.0045,
    },
    "per_mode": {
        "gelu": {
            "active_MSE": 5.643250445141283e-07,
            "full_MSE": 1.41089872045349e-07,
            "active_max_abs_error": 0.004028964062792,
            "full_max_abs_error": 0.004028964062792,
            "active_DWMSE": 1.4614000705802626e-06,
            "rescue_max_abs_error": 0.0045,
        },
        "silu": {
            "active_MSE": 1.173643018944515e-06,
            "full_MSE": 4.207454387702731e-07,
            "active_max_abs_error": 0.0044251087806624345,
            "full_max_abs_error": 0.0044251087806624345,
            "active_DWMSE": 2.031681253174662e-06,
            "rescue_max_abs_error": 0.0045,
        },
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def packed_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i2").tobytes()).hexdigest()


def gate_report(metrics: dict) -> dict:
    report = {}
    for scope, values in (
        ("aggregate", metrics["aggregate"]),
        ("per_mode.gelu", metrics["per_mode"]["gelu"]),
        ("per_mode.silu", metrics["per_mode"]["silu"]),
    ):
        limits = GATES["aggregate"] if scope == "aggregate" else GATES["per_mode"][scope.split(".")[1]]
        checks = {}
        for metric, limit in limits.items():
            if metric == "rescue_max_abs_error":
                observed = max(values["active_max_abs_error"], values["full_max_abs_error"])
            else:
                observed = values[metric]
            checks[metric] = {
                "observed": observed,
                "limit": limit,
                "headroom": limit - observed,
                "pass": observed <= limit,
            }
        if not all(check["pass"] for check in checks.values()):
            raise AssertionError(f"Rule A floor failed {scope}: {checks}")
        report[scope] = checks
    return report


def build_artifact(behavioral, baseline_reference) -> dict:
    codes = np.arange(-32768, 32768, dtype=np.int64)
    inputs = np.concatenate((codes, codes))
    modes = np.concatenate((np.zeros(codes.size, dtype=np.int64), np.ones(codes.size, dtype=np.int64)))
    real_inputs = inputs.astype(np.float64) / 1024.0
    truth = behavioral.reference(real_inputs, modes)
    rounded_floor = np.clip(np.rint(truth * 1024.0), -32768, 32767).astype(np.int64)
    floor_metrics = behavioral.compute_error_metrics(inputs, modes, rounded_floor)
    baseline_outputs = baseline_reference.rtl_model(inputs, modes)
    baseline_metrics = behavioral.compute_error_metrics(inputs, modes, baseline_outputs)
    gate_report(floor_metrics)

    if packed_sha256(baseline_outputs) != BASELINE_OUTPUT_SHA256:
        raise AssertionError("exp_023 model output hash changed")
    if sha256(BASELINE / "reference.py") != BASELINE_REFERENCE_SHA256:
        raise AssertionError("exp_023 reference hash changed")
    if sha256(PROFILE) != PROFILE_SHA256 or sha256(BEHAVIORAL_PROFILE) != BEHAVIORAL_SHA256:
        raise AssertionError("immutable profile hash changed")

    controls = {}
    for name, outputs in (
        ("passthrough", inputs),
        ("latency_only", np.concatenate((np.zeros(2, dtype=np.int64), inputs[:-2]))),
    ):
        metrics = behavioral.compute_error_metrics(inputs, modes, outputs)
        mismatches = int(np.count_nonzero(outputs != baseline_outputs))
        failed_scope = next(
            scope
            for scope, values in (
                ("aggregate", metrics["aggregate"]),
                ("per_mode.gelu", metrics["per_mode"]["gelu"]),
                ("per_mode.silu", metrics["per_mode"]["silu"]),
            )
            if any(
                values[metric] > limit
                for metric, limit in (
                    GATES["aggregate"]
                    if scope == "aggregate"
                    else GATES["per_mode"][scope.split(".")[1]]
                ).items()
                if metric != "rescue_max_abs_error"
            )
        )
        controls[name] = {
            "rejected": True,
            "mismatches_vs_exp023": mismatches,
            "first_failed_scope": failed_scope,
            "output_sha256": packed_sha256(outputs),
            "aggregate": metrics["aggregate"],
        }

    return {
        "schema_version": 1,
        "experiment": EXPERIMENT.name,
        "status": "pass",
        "scale": 1024.0,
        "rounding": "round-to-nearest-even with signed Q6.10 saturation",
        "profile_name": "multi_mode_q610_stream",
        "oracle_sha256": PROFILE_SHA256,
        "behavioral_profile_sha256": BEHAVIORAL_SHA256,
        "baseline_reference_sha256": BASELINE_REFERENCE_SHA256,
        "input_sha256": packed_sha256(inputs),
        "ground_truth_fp64_sha256": hashlib.sha256(truth.astype("<f8").tobytes()).hexdigest(),
        "rounded_floor_output_sha256": packed_sha256(rounded_floor),
        "floor_metrics": floor_metrics,
        "floor_gates": gate_report(floor_metrics),
        "baseline_model": {
            "output_sha256": packed_sha256(baseline_outputs),
            "gelu_output_sha256": packed_sha256(baseline_outputs[:65536]),
            "silu_output_sha256": packed_sha256(baseline_outputs[65536:]),
            "metrics": baseline_metrics,
        },
        "negative_controls": controls,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    behavioral = load_module("exp030_behavioral", BEHAVIORAL_PROFILE)
    baseline_reference = load_module("exp030_baseline_reference", BASELINE / "reference.py")
    artifact = build_artifact(behavioral, baseline_reference)
    rendered = json.dumps(artifact, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not ARTIFACT.is_file() or ARTIFACT.read_text(encoding="utf-8") != rendered:
            raise AssertionError("model_control.json is missing, stale, or changed")
    else:
        temporary = ARTIFACT.with_suffix(".json.tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(ARTIFACT)
    aggregate = artifact["floor_metrics"]["aggregate"]
    print(
        "Rule A floor pass "
        f"MaxAE={aggregate['active_max_abs_error']} "
        f"DWMSE={aggregate['active_DWMSE']} "
        f"baseline_sha256={artifact['baseline_model']['output_sha256']} "
        "controls=passthrough,latency_only rejected"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
