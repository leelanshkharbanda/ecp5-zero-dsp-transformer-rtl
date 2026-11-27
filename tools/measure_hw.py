#!/usr/bin/env python3
"""Measure a 16-bit single-input RTL experiment on an ECP5 25k device."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
from typing import Callable

import numpy as np


EDA_TIMEOUT_SECONDS = 60
INPUT_WIDTH = 16
VECTOR_COUNT = 1 << INPUT_WIDTH
FIXED_POINT_SCALE = 256.0
ACTIVE_RANGE = (-8.0, 8.0)
SCHEMA_VERSION = 1


class ToolTimeout(RuntimeError):
    pass


def run_tool(
    command: list[str],
    log_path: Path,
    timeout: float = EDA_TIMEOUT_SECONDS,
    cwd: Path | None = None,
    stdout_path: Path | None = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if stdout_path is not None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=stdout_path.open("w", encoding="utf-8") if stdout_path else log,
                stderr=subprocess.STDOUT if stdout_path is None else log,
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

    if returncode != 0:
        raise RuntimeError(
            f"{Path(command[0]).name} exited {returncode}; see {log_path}"
        )


def run_eda(command: list[str], log_path: Path, cwd: Path | None = None) -> None:
    run_tool(command, log_path, timeout=EDA_TIMEOUT_SECONDS, cwd=cwd)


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
        text = text[stat_markers[-1].end() :]

    cell_counts = {
        "LUT4": 0,
        "TRELLIS_COMB": 0,
        "TRELLIS_FF": 0,
        "MULT18X18D": 0,
    }
    found_cell_count = False
    for match in re.finditer(
        r"^[ \t]*(\d+)[ \t]+(LUT4|TRELLIS_COMB|TRELLIS_FF|MULT18X18D)[ \t]*$",
        text,
        flags=re.MULTILINE,
    ):
        cell_counts[match.group(2)] = int(match.group(1))
        found_cell_count = True
    if not found_cell_count:
        raise ValueError(f"Yosys log has no final mapped cell counts: {log_path}")
    return {
        "LUT": cell_counts["LUT4"] + cell_counts["TRELLIS_COMB"],
        "FF": cell_counts["TRELLIS_FF"],
        "DSP": cell_counts["MULT18X18D"],
    }


def parse_nextpnr_fmax(report_path: Path, log_path: Path | None = None) -> float:
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        achieved: list[float] = []
        fmax = report.get("fmax", {})
        if isinstance(fmax, dict):
            for clock in fmax.values():
                if isinstance(clock, dict):
                    value = clock.get("achieved")
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        achieved.append(float(value))
        if achieved:
            return min(achieved)

    if log_path is not None and log_path.exists():
        text = log_path.read_text(encoding="utf-8")
        matches = re.findall(
            r"Max frequency for clock\s+'[^']+':\s*([0-9]+(?:\.[0-9]+)?)\s*MHz",
            text,
        )
        if matches:
            return min(float(value) for value in matches)

    raise ValueError(f"nextpnr output has no achieved frequency: {report_path}")


def parse_simulation(
    trace_path: Path, expected_vectors: int = VECTOR_COUNT
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inputs: list[int] = []
    outputs: list[int] = []
    latencies: list[int] = []
    seen: set[int] = set()

    with trace_path.open("r", encoding="utf-8") as trace:
        for line_number, line in enumerate(trace, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 3:
                raise ValueError(
                    f"trace line {line_number} must contain input, output, latency"
                )
            try:
                input_value, output_value, latency = map(int, fields)
            except ValueError as error:
                raise ValueError(f"trace line {line_number} is not integer TSV") from error
            if not (-32768 <= input_value <= 32767):
                raise ValueError(f"trace line {line_number} input is outside int16")
            if not (-32768 <= output_value <= 32767):
                raise ValueError(f"trace line {line_number} output is outside int16")
            if not (0 <= latency <= 1_000_000):
                raise ValueError(f"trace line {line_number} has invalid latency")
            if input_value in seen:
                raise ValueError(f"trace contains duplicate input {input_value}")
            seen.add(input_value)
            inputs.append(input_value)
            outputs.append(output_value)
            latencies.append(latency)

    if len(inputs) != expected_vectors:
        raise ValueError(
            f"expected {expected_vectors} simulation vectors, received {len(inputs)}"
        )
    if expected_vectors == VECTOR_COUNT and seen != set(range(-32768, 32768)):
        raise ValueError("trace does not cover every signed 16-bit input")

    return (
        np.asarray(inputs, dtype=np.int64),
        np.asarray(outputs, dtype=np.int64),
        np.asarray(latencies, dtype=np.int64),
    )


def compute_error_metrics(
    inputs_raw: np.ndarray,
    outputs_raw: np.ndarray,
    reference: Callable[[np.ndarray], np.ndarray],
) -> dict[str, float | int]:
    if inputs_raw.shape != outputs_raw.shape:
        raise ValueError("input and output arrays have different shapes")
    inputs = inputs_raw.astype(np.float64) / FIXED_POINT_SCALE
    outputs = outputs_raw.astype(np.float64) / FIXED_POINT_SCALE
    expected = np.asarray(reference(inputs), dtype=np.float64)
    if expected.shape != inputs.shape:
        raise ValueError("reference output shape does not match simulation inputs")
    if not np.all(np.isfinite(expected)):
        raise ValueError("reference output must be finite FP64")

    active = (inputs >= ACTIVE_RANGE[0]) & (inputs <= ACTIVE_RANGE[1])
    if not np.any(active):
        raise ValueError("active range contains no simulation inputs")
    full_error = outputs - expected
    active_error = full_error[active]
    return {
        "vectors": int(inputs.size),
        "active_vectors": int(np.count_nonzero(active)),
        "active_MSE": float(np.mean(np.square(active_error), dtype=np.float64)),
        "full_MSE": float(np.mean(np.square(full_error), dtype=np.float64)),
        "active_max_abs_error": float(np.max(np.abs(active_error))),
        "full_max_abs_error": float(np.max(np.abs(full_error))),
    }


def load_reference(path: Path) -> Callable[[np.ndarray], np.ndarray]:
    if not path.is_file():
        raise ValueError(f"missing reference model: {path}")
    spec = importlib.util.spec_from_file_location("experiment_reference", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load reference model: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = getattr(module, "reference", None)
    if not callable(reference):
        raise ValueError(f"{path} must define reference(values)")
    return reference


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"missing tool {name!r}; source tools/env.sh first")
    return path


def tool_version(name: str, log_path: Path) -> str:
    flag = "-V" if name == "yosys" else "--version"
    run_eda([name, flag], log_path)
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("$ "):
            continue
        if line.strip():
            return line.strip()
    raise ValueError(f"{name} produced no version string")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_metrics(path: Path, metrics: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def measure(args: argparse.Namespace) -> dict:
    experiment = args.experiment.resolve()
    if not experiment.is_dir():
        raise ValueError(f"experiment directory does not exist: {experiment}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", args.top):
        raise ValueError("top must be a Verilog identifier")
    if args.freq <= 0 or args.seed < 0:
        raise ValueError("frequency must be positive and seed must be nonnegative")
    if args.max_active_mse is not None and args.max_active_mse < 0:
        raise ValueError("active MSE limit must be nonnegative")
    if args.max_full_mse is not None and args.max_full_mse < 0:
        raise ValueError("full MSE limit must be nonnegative")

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
    reference_path = args.reference.resolve()
    reference = load_reference(reference_path)

    for tool in ("verilator", "yosys", "nextpnr-ecp5"):
        require_tool(tool)

    metrics_path = experiment / "metrics.json"
    metrics_path.unlink(missing_ok=True)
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
    run_tool(
        [str(verilator_dir / "dut_sim")],
        build / "simulation.log",
        timeout=EDA_TIMEOUT_SECONDS,
        cwd=experiment,
        stdout_path=trace_path,
    )
    inputs_raw, outputs_raw, latencies = parse_simulation(trace_path)
    accuracy = compute_error_metrics(inputs_raw, outputs_raw, reference)
    for metric_name, limit in (
        ("active_MSE", args.max_active_mse),
        ("full_MSE", args.max_full_mse),
    ):
        if limit is not None and accuracy[metric_name] > limit:
            raise ValueError(
                f"{metric_name}={accuracy[metric_name]} exceeds limit {limit}; "
                f"see {build / 'trace.tsv'}"
            )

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

    textcfg = build / "baseline.config"
    pnr_report = build / "nextpnr-report.json"
    nextpnr_command = [
        "nextpnr-ecp5",
        "--25k",
        "--package",
        args.package,
        "--json",
        str(synth_json),
        "--textcfg",
        str(textcfg),
        "--report",
        str(pnr_report),
        "--freq",
        str(args.freq),
        "--seed",
        str(args.seed),
        "--lpf-allow-unconstrained",
    ]
    run_eda(nextpnr_command, build / "nextpnr.log", cwd=experiment)
    fmax = parse_nextpnr_fmax(pnr_report, build / "nextpnr.log")

    source_paths = [*rtl_files, *tb_files, reference_path]
    metrics = {
        "schema_version": SCHEMA_VERSION,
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
            "seed": args.seed,
        },
        "input": {
            "encoding": "signed Q8.8",
            "width": INPUT_WIDTH,
            "scale": FIXED_POINT_SCALE,
            "vectors": VECTOR_COUNT,
            "exhaustive": True,
            "active_range": list(ACTIVE_RANGE),
            "active_vectors": accuracy["active_vectors"],
        },
        "verification": {
            "simulation_returncode": 0,
            "unique_inputs": int(np.unique(inputs_raw).size),
            "unique_outputs": int(np.unique(outputs_raw).size),
            "output_min_raw": int(outputs_raw.min()),
            "output_max_raw": int(outputs_raw.max()),
        },
        "tool_versions": versions,
        "source_sha256": {
            str(path.relative_to(experiment)): sha256(path) for path in source_paths
        },
        "commands": {
            "verilator": shlex.join(verilator_command),
            "yosys": shlex.join(yosys_command),
            "nextpnr-ecp5": shlex.join(nextpnr_command),
        },
        "eda_timeout_seconds": EDA_TIMEOUT_SECONDS,
        "LUT": resources["LUT"],
        "FF": resources["FF"],
        "DSP": resources["DSP"],
        "Fmax": fmax,
        "latency": int(latencies.max()),
        "latency_cycles_min": int(latencies.min()),
        "latency_cycles_max": int(latencies.max()),
        **accuracy,
    }
    write_metrics(metrics_path, metrics)
    shutil.rmtree(build)
    for vcd in experiment.rglob("*.vcd"):
        vcd.unlink()
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="experiment directory")
    parser.add_argument("--top", required=True, help="RTL top module name")
    parser.add_argument(
        "--reference", type=Path, help="reference.py path, defaults to EXPERIMENT/reference.py"
    )
    parser.add_argument("--package", default="CABGA381", help="ECP5 package")
    parser.add_argument("--freq", type=float, default=25.0, help="clock constraint in MHz")
    parser.add_argument("--seed", type=int, default=1, help="nextpnr seed")
    parser.add_argument("--max-active-mse", type=float, default=None)
    parser.add_argument("--max-full-mse", type=float, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.reference is None:
        args.reference = args.experiment / "reference.py"
    try:
        metrics = measure(args)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"measure_hw.py: {error}", file=sys.stderr)
        return 1
    print(
        f"pass {metrics['experiment']} "
        f"LUT={metrics['LUT']} FF={metrics['FF']} DSP={metrics['DSP']} "
        f"Fmax={metrics['Fmax']}MHz latency={metrics['latency']} "
        f"active_MSE={metrics['active_MSE']} full_MSE={metrics['full_MSE']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
