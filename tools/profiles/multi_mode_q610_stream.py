#!/usr/bin/env python3
"""Immutable signed-Q6.10 multi-mode exhaustive multi-seed ECP5 oracle.

The established Q6.10 mode, accuracy, stream, and reset contract is reused.
One Verilator build, one simulation, and one Yosys netlist serve every route.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import statistics
import sys

import numpy as np

sys.dont_write_bytecode = True

if __package__:
    from . import multi_mode_q610 as behavioral
else:
    import multi_mode_q610 as behavioral


PROFILE_NAME = "multi_mode_q610_stream"
PROFILE_PATH = Path(__file__).resolve()
BEHAVIORAL_PROFILE_NAME = behavioral.PROFILE_NAME
BEHAVIORAL_PROFILE_PATH = behavioral.PROFILE_PATH
EDA_TIMEOUT_SECONDS = behavioral.EDA_TIMEOUT_SECONDS
INPUT_WIDTH = behavioral.INPUT_WIDTH
VECTOR_COUNT = behavioral.VECTOR_COUNT
TOTAL_VECTORS = behavioral.TOTAL_VECTORS
FIXED_POINT_SCALE = behavioral.FIXED_POINT_SCALE
ACTIVE_RANGE = behavioral.ACTIVE_RANGE
DWMSE_SIGMA = behavioral.DWMSE_SIGMA
INT16_MIN = behavioral.INT16_MIN
INT16_MAX = behavioral.INT16_MAX
MAX_LATENCY = behavioral.MAX_LATENCY
MODE_NAMES = behavioral.MODE_NAMES
SCHEMA_VERSION = behavioral.SCHEMA_VERSION
SELF_TEST_REFERENCE_SHA256 = behavioral.SELF_TEST_REFERENCE_SHA256
EVIDENCE_CODES = behavioral.EVIDENCE_CODES

ToolTimeout = behavioral.ToolTimeout
sha256 = behavioral.sha256
run_tool = behavioral.run_tool
run_eda = behavioral.run_eda
run_simulation = behavioral.run_simulation
require_tool = behavioral.require_tool
tool_version = behavioral.tool_version
parse_yosys_resources = behavioral.parse_yosys_resources
parse_nextpnr_fmax = behavioral.parse_nextpnr_fmax
reference_gelu = behavioral.reference_gelu
reference_silu = behavioral.reference_silu
reference = behavioral.reference
load_fixture_reference = behavioral.load_fixture_reference
validate_mode_dispatch = behavioral.validate_mode_dispatch
compute_error_metrics = behavioral.compute_error_metrics
parse_simulation = behavioral.parse_simulation
parse_stream_report = behavioral.parse_stream_report
validate_stream_against_accuracy = behavioral.validate_stream_against_accuracy
write_metrics = behavioral.write_metrics
cleanup_artifacts = behavioral.cleanup_artifacts
_source_key = behavioral._source_key
_apply_accuracy_limits = behavioral._apply_accuracy_limits


def aggregate_fmax(results: list[tuple[int, float]]) -> dict:
    """Aggregate ordered positive-seed results without hiding any route."""
    if not isinstance(results, list) or not results:
        raise ValueError("at least one seed Fmax result is required")
    normalized: list[tuple[int, float]] = []
    seen: set[int] = set()
    for result in results:
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise ValueError("each seed Fmax result must contain seed and Fmax")
        seed, fmax = result
        if not isinstance(seed, int) or isinstance(seed, bool) or seed <= 0:
            raise ValueError("seed Fmax result seed must be a positive integer")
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
        raise ValueError("seed list must be a comma-separated list of positive integers")
    seeds: list[int] = []
    for field in value.split(","):
        field = field.strip()
        if not re.fullmatch(r"[0-9]+", field):
            raise ValueError(f"invalid seed {field!r}; use comma-separated positive integers")
        seed = int(field)
        if seed <= 0:
            raise ValueError(f"invalid seed {seed}; seeds must be positive integers")
        seeds.append(seed)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seed list must be nonempty and contain unique seeds")
    return tuple(seeds)


def _normalize_seeds(raw_seeds) -> tuple[int, ...]:
    if isinstance(raw_seeds, str):
        return parse_seed_list(raw_seeds)
    if isinstance(raw_seeds, (tuple, list)) and raw_seeds and all(
        isinstance(seed, int) and not isinstance(seed, bool) and seed > 0
        for seed in raw_seeds
    ):
        seeds = tuple(raw_seeds)
        if len(set(seeds)) != len(seeds):
            raise ValueError("seed list must contain unique seeds")
        return seeds
    raise ValueError("seed list must be a nonempty sequence of positive integers")


def make_nextpnr_command(
    args: argparse.Namespace,
    synth_json: Path,
    textcfg: Path,
    report_path: Path,
    seed: int | None = None,
) -> list[str]:
    selected_seed = args.seeds[0] if seed is None else seed
    return [
        "nextpnr-ecp5",
        "--25k",
        "--package",
        args.package,
        "--json",
        str(synth_json),
        "--textcfg",
        str(textcfg),
        "--report",
        str(report_path),
        "--freq",
        str(args.freq),
        "--timing-allow-fail",
        "--seed",
        str(selected_seed),
        "--lpf-allow-unconstrained",
    ]


def _remove_stale_metrics_from_argv(argv: list[str]) -> None:
    options_with_values = {
        "--top",
        "--fixture-reference",
        "--package",
        "--freq",
        "--seeds",
        "--seed",
        "--min-fmax",
        "--max-active-mse",
        "--max-full-mse",
        "--max-active-max-abs-error",
    }
    skip_value = False
    experiment_arg = None
    for token in argv:
        if skip_value:
            skip_value = False
            continue
        if token in options_with_values:
            skip_value = True
            continue
        if token.startswith("--") and "=" in token:
            if token.split("=", 1)[0] in options_with_values:
                continue
            return
        if token.startswith("-"):
            return
        experiment_arg = token
        break
    if experiment_arg is None:
        return
    experiment = Path(experiment_arg).resolve()
    if experiment.is_dir():
        (experiment / "metrics.json").unlink(missing_ok=True)
        (experiment / "metrics.json.tmp").unlink(missing_ok=True)


def measure(args: argparse.Namespace) -> dict:
    experiment = args.experiment.resolve()
    if not experiment.is_dir():
        raise ValueError(f"experiment directory does not exist: {experiment}")

    metrics_path = experiment / "metrics.json"
    metrics_path.unlink(missing_ok=True)
    metrics_path.with_suffix(".json.tmp").unlink(missing_ok=True)
    oracle_digest = sha256(PROFILE_PATH)
    behavioral_digest = sha256(BEHAVIORAL_PROFILE_PATH)

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", args.top):
        raise ValueError("top must be a Verilog identifier")
    seeds = _normalize_seeds(getattr(args, "seeds", (1,)))
    if not math.isfinite(args.freq) or args.freq <= 0:
        raise ValueError("frequency must be finite and positive")
    if args.min_fmax is not None and (
        not math.isfinite(args.min_fmax) or args.min_fmax <= 0
    ):
        raise ValueError("minimum Fmax must be finite and positive")
    for name in ("max_active_mse", "max_full_mse", "max_active_max_abs_error"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")

    rtl_files = sorted(
        path
        for path in (experiment / "rtl").glob("*")
        if path.is_file() and path.suffix in {".sv", ".v"}
    )
    tb_files = sorted(
        path
        for path in (experiment / "tb").glob("*")
        if path.is_file() and path.suffix in {".cpp", ".cc", ".cxx"}
    )
    if not rtl_files:
        raise ValueError(f"no RTL files under {experiment / 'rtl'}")
    if not tb_files:
        raise ValueError(f"no C++ testbench files under {experiment / 'tb'}")

    reference_path = (
        args.fixture_reference.resolve() if args.fixture_reference is not None else None
    )
    reference_fn = load_fixture_reference(reference_path) if reference_path else reference
    for tool in ("verilator", "yosys", "nextpnr-ecp5"):
        require_tool(tool)

    build = experiment / "obj_dir"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir()
    versions = {
        "verilator": tool_version("verilator", build / "version-verilator.log"),
        "yosys": tool_version("yosys", build / "version-yosys.log"),
        "nextpnr-ecp5": tool_version(
            "nextpnr-ecp5", build / "version-nextpnr-ecp5.log"
        ),
    }

    verilator_dir = build / "verilator"
    verilator_command = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "--build-jobs",
        "1",
        "--assert",
        "--top-module",
        args.top,
        "--prefix",
        "Vdut",
        "--Mdir",
        str(verilator_dir),
        "-CFLAGS",
        "-std=c++17 -O2",
        "-o",
        "dut_sim",
        *(str(path.resolve()) for path in rtl_files),
        *(str(path.resolve()) for path in tb_files),
    ]
    run_eda(verilator_command, build / "verilator.log", cwd=experiment)

    trace_path = build / "trace.tsv"
    stream_report_path = build / "stream-report.json"
    simulation_command = [
        str(verilator_dir / "dut_sim"),
        f"+stream_report={stream_report_path}",
    ]
    run_simulation(
        simulation_command,
        build / "simulation.log",
        trace_path,
        cwd=experiment,
    )
    if not stream_report_path.is_file():
        raise ValueError("simulation did not emit the required stream report")

    inputs_raw, modes_raw, outputs_raw, latencies = parse_simulation(trace_path)
    validate_mode_dispatch(inputs_raw, modes_raw, outputs_raw)
    stream = parse_stream_report(stream_report_path)
    validate_stream_against_accuracy(
        stream, inputs_raw, modes_raw, outputs_raw, latencies
    )
    accuracy = compute_error_metrics(
        inputs_raw, modes_raw, outputs_raw, reference_fn=reference_fn
    )
    _apply_accuracy_limits(accuracy, args)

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
        "stat\n"
        "check -assert\n",
        encoding="utf-8",
    )
    yosys_command = ["yosys", "-s", str(synth_script)]
    run_eda(yosys_command, build / "yosys.log", cwd=experiment)
    resources = parse_yosys_resources(build / "yosys.log")
    synth_digest = sha256(synth_json)

    seed_fmax: list[tuple[int, float]] = []
    nextpnr_commands: dict[str, str] = {}
    routing_evidence: dict[str, dict[str, str]] = {}
    for seed in seeds:
        textcfg = build / f"seed-{seed}.config"
        pnr_report = build / f"nextpnr-seed-{seed}-report.json"
        pnr_log = build / f"nextpnr-seed-{seed}.log"
        nextpnr_command = make_nextpnr_command(
            args, synth_json, textcfg, pnr_report, seed=seed
        )
        run_eda(nextpnr_command, pnr_log, cwd=experiment)
        fmax = parse_nextpnr_fmax(pnr_report, pnr_log, args.min_fmax)
        seed_fmax.append((seed, fmax))
        nextpnr_commands[str(seed)] = shlex.join(nextpnr_command)
        routing_evidence[str(seed)] = {
            "report_sha256": sha256(pnr_report),
            "log_sha256": sha256(pnr_log),
            "textcfg_sha256": sha256(textcfg),
        }
    timing = aggregate_fmax(seed_fmax)

    source_paths = [*rtl_files, *tb_files]
    if reference_path is not None:
        source_paths.append(reference_path)
        reference_evidence = {
            "kind": "explicit_fixture_override",
            "research_use": False,
            "path": _source_key(reference_path, experiment),
            "sha256": sha256(reference_path),
        }
    else:
        reference_evidence = {
            "kind": "builtin_fp64_activation_reference",
            "research_use": True,
            "mode_0": "GELU(x)=x*Phi(x)",
            "mode_1": "SiLU(x)=x*sigmoid(x)",
        }

    latency = int(stream["latency_cycles"])
    stream_records = stream["records"]
    mode_switch_count = sum(
        previous[1] != current[1]
        for previous, current in zip(stream_records, stream_records[1:])
    )
    regime_coverage = {
        regime: {
            MODE_NAMES[mode]: sum(
                record[1] == mode and record[2] in codes
                for record in stream_records
            )
            for mode in (0, 1)
        }
        for regime, codes in EVIDENCE_CODES.items()
    }
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "oracle_sha256": oracle_digest,
        "behavioral_contract": {
            "profile_name": BEHAVIORAL_PROFILE_NAME,
            "sha256": behavioral_digest,
        },
        "experiment": experiment.name,
        "top": args.top,
        "status": "pass",
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "target": {
            "device": "ECP5-25K",
            "package": args.package,
            "frequency_mhz": args.freq,
            "seeds": list(seeds),
            "min_fmax_mhz": args.min_fmax,
        },
        "input": {
            "encoding": "signed Q6.10",
            "width": INPUT_WIDTH,
            "scale": FIXED_POINT_SCALE,
            "vectors": VECTOR_COUNT,
            "total_vectors": TOTAL_VECTORS,
            "exhaustive_per_mode": True,
            "modes": {"0": "gelu", "1": "silu"},
            "active_range": list(ACTIVE_RANGE),
            "active_vectors_per_mode": {
                name: values["active_vectors"]
                for name, values in accuracy["per_mode"].items()
            },
        },
        "verification": {
            "simulation_returncode": 0,
            "accuracy_records": int(inputs_raw.size),
            "accuracy_records_per_mode": {
                name: int(np.count_nonzero(modes_raw == mode))
                for mode, name in MODE_NAMES.items()
            },
            "unique_mode_inputs": int(
                np.unique(np.column_stack((modes_raw, inputs_raw)), axis=0).shape[0]
            ),
            "unique_outputs": int(np.unique(outputs_raw).size),
            "output_min_raw": int(outputs_raw.min()),
            "output_max_raw": int(outputs_raw.max()),
            "stream_vectors": stream["stream_vectors"],
            "stream_records_per_mode": {
                MODE_NAMES[mode]: count for mode, count in stream["mode_counts"].items()
            },
            "mixed_mode": True,
            "interleaved": stream["interleaved"],
            "accuracy_stream_equal": True,
            "ii": 1,
            "back_to_back": stream["back_to_back"],
            "input_interval_cycles": stream["input_interval_cycles"],
            "idle_input_cycles": stream["idle_input_cycles"],
            "valid_gaps": stream["valid_gaps"],
            "reset_clears_valid_out": stream["reset_clears_valid_out"],
            "reset_evidence": stream["reset"],
            "mode_dispatch_differs": True,
            "mode_switch_count": mode_switch_count,
            "regime_coverage": regime_coverage,
            "stream_first_accept_cycle": stream["first_accept_cycle"],
            "stream_last_accept_cycle": stream["last_accept_cycle"],
            "stream_report_sha256": sha256(stream_report_path),
        },
        "reference": reference_evidence,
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
            "verilator_builds": 1,
            "simulation_runs": 1,
            "synthesis_runs": 1,
            "route_runs": len(seeds),
            "simulation_trace_sha256": sha256(trace_path),
            "synth_netlist_sha256": synth_digest,
        },
        "routing_evidence": routing_evidence,
        "timing": timing,
        "eda_timeout_seconds": EDA_TIMEOUT_SECONDS,
        "LUT": resources["LUT"],
        "FF": resources["FF"],
        "DSP": resources["DSP"],
        "Fmax": timing["median"],
        "latency": latency,
        "latency_cycles_min": int(latencies.min()),
        "latency_cycles_max": int(latencies.max()),
        "accuracy": accuracy,
    }

    cleanup_artifacts(experiment, build)
    write_metrics(metrics_path, metrics)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="experiment directory")
    parser.add_argument("--top", required=True, help="RTL top module name")
    parser.add_argument(
        "--fixture-reference",
        type=Path,
        default=None,
        help=(
            "SHA-256-bound passthrough self-test reference(values, modes); "
            "research runs omit it"
        ),
    )
    parser.add_argument("--package", default="CABGA381", help="ECP5 package")
    parser.add_argument(
        "--freq",
        type=float,
        default=100.0,
        help="nextpnr clock constraint in MHz (default: 100.0)",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--seeds",
        "--seed",
        type=parse_seed_list,
        default=(1,),
        metavar="SEEDS",
        help="predeclared ordered unique positive nextpnr seeds (default: 1)",
    )
    parser.add_argument(
        "--min-fmax",
        type=float,
        default=None,
        help="optional explicit achieved-Fmax predicate applied to every seed",
    )
    parser.add_argument("--max-active-mse", type=float, default=None)
    parser.add_argument("--max-full-mse", type=float, default=None)
    parser.add_argument("--max-active-max-abs-error", type=float, default=None)
    return parser


def main() -> int:
    argv = sys.argv[1:]
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as error:
        if error.code != 0:
            _remove_stale_metrics_from_argv(argv)
        raise
    try:
        metrics = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"multi_mode_q610_stream.py: {error}", file=sys.stderr)
        return 1
    timing = metrics["timing"]
    aggregate = metrics["accuracy"]["aggregate"]
    print(
        f"pass {metrics['experiment']} "
        f"LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
        f"Fmax_median={timing['median']}MHz Fmax_min={timing['min']} "
        f"Fmax_max={timing['max']} Fmax_spread={timing['spread']} "
        f"latency={metrics['latency']} "
        f"aggregate_active_MSE={aggregate['active_MSE']} "
        f"aggregate_full_MSE={aggregate['full_MSE']} "
        f"aggregate_active_DWMSE={aggregate['active_DWMSE']} "
        f"aggregate_active_MaxAE={aggregate['active_max_abs_error']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
