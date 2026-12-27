#!/usr/bin/env python3
"""Immutable v3 ShiftFlash-Former hardware + formal verification oracle for Lattice ECP5.

Supports any SystemVerilog module directory containing:
  - rtl/*.sv (or *.v)
  - tb/tb_main.cpp (or *.cc / *.cxx) emitting a JSON report on stdout
  - optional formal/*.sby (SymbiYosys formal proofs)

Reports BOTH legacy LUT count (LUT4 + TRELLIS_COMB) AND honest 4-LUT equivalent
area (LUT4_eq = LUT4 + TRELLIS_COMB + 2 * CCU2C) parsed directly from Yosys
`stat -json`, alongside CCU2C, FF, DSP (MULT18X18D), EBR (DP16KD), full
cell_counts, formal proof summary, and 3-seed nextpnr-ecp5 timing statistics.
"""

from __future__ import annotations

import argparse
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
import statistics
import subprocess
import sys
from typing import Any

sys.dont_write_bytecode = True

PROFILE_NAME = "shiftflash_hw_v1"
PROFILE_PATH = Path(__file__).resolve()
SCHEMA_VERSION = 3
EDA_TIMEOUT_SECONDS = 60
SUPPORTED_DEVICES = {"25k": ("--25k", "ECP5-25K"), "85k": ("--85k", "ECP5-85K")}

REQUIRED_SIM_KEYS = (
    "bit_exact",
    "ii1_pass",
    "reset_1cycle_pass",
    "latency",
    "vectors_tested",
    "max_abs_err",
    "mse",
    "cosine",
)


class ToolTimeout(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_rtl_bundle(rtl_files: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(rtl_files):
        rel = str(path.relative_to(root))
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def require_tool(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise RuntimeError(f"missing tool {name!r}; source tools/env.sh first")
    return found


def run_tool(
    command: list[str],
    log_path: Path,
    timeout: float = EDA_TIMEOUT_SECONDS,
    cwd: Path | None = None,
    stdout_path: Path | None = None,
    allow_nonzero: bool = False,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if stdout_path is not None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        out_handle = stdout_path.open("w", encoding="utf-8") if stdout_path else None
        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=out_handle if out_handle is not None else log,
                stderr=log if out_handle is not None else subprocess.STDOUT,
                start_new_session=True,
            )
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
        except FileNotFoundError as error:
            raise RuntimeError(
                f"missing tool {command[0]!r}; source tools/env.sh first"
            ) from error
        finally:
            if out_handle is not None:
                out_handle.close()

    if returncode != 0 and not allow_nonzero:
        raise RuntimeError(
            f"{Path(command[0]).name} exited {returncode}; see {log_path}"
        )
    return returncode


def tool_version(name: str, log_path: Path, timeout: float = EDA_TIMEOUT_SECONDS) -> str:
    flag = "-V" if name == "yosys" else "--version"
    run_tool([name, flag], log_path, timeout=timeout)
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("$ "):
            continue
        if line.strip():
            return line.strip()
    raise ValueError(f"{name} produced no version string")


def parse_seed_list(value: str) -> tuple[int, ...]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("seed list must be a comma-separated list of positive integers")
    seeds: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not re.fullmatch(r"[0-9]+", token):
            raise ValueError(f"invalid seed {token!r}; use comma-separated positive integers")
        seed = int(token)
        if seed <= 0:
            raise ValueError(f"invalid seed {seed}; seeds must be positive integers")
        seeds.append(seed)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seed list must be nonempty and contain unique seeds")
    return tuple(seeds)


def parse_yosys_stat_json(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse Yosys `stat -json` output with honest ECP5 LUT4_eq accounting.

    ECP5 carry-chain primitive CCU2C occupies two 4-LUT equivalents per cell:
      - LUT_legacy = LUT4 + TRELLIS_COMB
      - LUT4_eq    = LUT4 + TRELLIS_COMB + 2 * CCU2C
      - FF         = TRELLIS_FF + any unmapped $_DFF* / $sdff* cells
      - DSP        = MULT18X18D
      - EBR        = DP16KD
    """
    if not isinstance(payload, dict):
        raise ValueError("Yosys stat JSON must be a JSON object")

    raw_cells: dict[str, Any] | None = None
    design = payload.get("design")
    if isinstance(design, dict) and isinstance(design.get("num_cells_by_type"), dict):
        raw_cells = design["num_cells_by_type"]
    else:
        modules = payload.get("modules")
        if isinstance(modules, dict) and len(modules) == 1:
            only_mod = next(iter(modules.values()))
            if isinstance(only_mod, dict) and isinstance(
                only_mod.get("num_cells_by_type"), dict
            ):
                raw_cells = only_mod["num_cells_by_type"]

    if raw_cells is None:
        raise ValueError("Yosys stat JSON missing num_cells_by_type")

    cell_counts: dict[str, int] = {}
    for cell_type, count in sorted(raw_cells.items()):
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"invalid cell count for {cell_type!r}: {count!r}")
        cell_counts[str(cell_type)] = count

    lut4 = cell_counts.get("LUT4", 0)
    trellis_comb = cell_counts.get("TRELLIS_COMB", 0)
    ccu2c = cell_counts.get("CCU2C", 0)
    dsp = cell_counts.get("MULT18X18D", 0)
    ebr = cell_counts.get("DP16KD", 0)

    ff = cell_counts.get("TRELLIS_FF", 0)
    for cell_type, count in cell_counts.items():
        if cell_type.startswith("$_DFF") or cell_type.startswith("$sdff"):
            ff += count

    lut_legacy = lut4 + trellis_comb
    lut4_eq = lut4 + trellis_comb + 2 * ccu2c

    return {
        "LUT_legacy": lut_legacy,
        "LUT4_eq": lut4_eq,
        "CCU2C": ccu2c,
        "FF": ff,
        "DSP": dsp,
        "EBR": ebr,
        "cell_counts": cell_counts,
    }


def parse_simulation_json(stdout_text: str) -> dict[str, Any]:
    text = stdout_text.strip()
    if not text:
        raise ValueError("Verilator simulation produced empty stdout")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Allow a single JSON object emitted on the final line(s)
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError(f"Verilator stdout is not valid JSON: {text[:200]!r}")
        data = json.loads(text[start : end + 1])

    if not isinstance(data, dict):
        raise ValueError("Verilator JSON report must be an object")

    missing = [key for key in REQUIRED_SIM_KEYS if key not in data]
    if missing:
        raise ValueError(f"Verilator JSON report missing required keys: {missing}")

    for bool_key in ("bit_exact", "ii1_pass", "reset_1cycle_pass"):
        if not isinstance(data[bool_key], bool):
            raise ValueError(f"simulation field {bool_key!r} must be boolean")

    for int_key in ("latency", "vectors_tested"):
        val = data[int_key]
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ValueError(f"simulation field {int_key!r} must be a nonnegative integer")

    for float_key in ("max_abs_err", "mse", "cosine"):
        val = data[float_key]
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"simulation field {float_key!r} must be a finite number")

    return data


def parse_sby_metadata(sby_path: Path) -> dict[str, Any]:
    text = sby_path.read_text(encoding="utf-8")
    section: str | None = None
    mode = "unknown"
    depth: int | None = None
    engines: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section == "options":
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "mode":
                mode = parts[1]
            elif len(parts) >= 2 and parts[0] == "depth":
                try:
                    depth = int(parts[1])
                except ValueError:
                    pass
        elif section == "engines":
            engines.append(line)

    return {
        "file": sby_path.name,
        "mode": mode,
        "depth": depth,
        "engine": "; ".join(engines) if engines else "unknown",
    }


def parse_nextpnr_report(report_path: Path, log_path: Path | None = None) -> tuple[float, dict[str, Any]]:
    utilization: dict[str, Any] = {}
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if isinstance(report.get("utilization"), dict):
            utilization = report["utilization"]
        achieved: list[float] = []
        fmax_map = report.get("fmax", {})
        if isinstance(fmax_map, dict):
            for clock_info in fmax_map.values():
                if isinstance(clock_info, dict):
                    val = clock_info.get("achieved")
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        achieved.append(float(val))
        if achieved:
            return min(achieved), utilization

    if log_path is not None and log_path.exists():
        text = log_path.read_text(encoding="utf-8")
        matches = re.findall(
            r"Max frequency for clock\s+'[^']+':\s*([0-9]+(?:\.[0-9]+)?)\s*MHz",
            text,
        )
        if matches:
            return min(float(m) for m in matches), utilization

    raise ValueError(f"nextpnr output has no achieved frequency: {report_path}")


def aggregate_fmax(seed_results: list[tuple[int, float]]) -> dict[str, Any]:
    if not seed_results:
        raise ValueError("at least one seed result is required")
    values = [float(fmax) for _, fmax in seed_results]
    for val in values:
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"invalid achieved Fmax: {val}")
    return {
        "unit": "MHz",
        "per_seed": [{"seed": int(seed), "Fmax": float(fmax)} for seed, fmax in seed_results],
        "Fmax_median": float(statistics.median(values)),
        "Fmax_min": float(min(values)),
        "Fmax_max": float(max(values)),
        "Fmax_spread": float(max(values) - min(values)),
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def cleanup_artifacts(experiment: Path, build_dir: Path) -> None:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    for vcd in experiment.rglob("*.vcd"):
        vcd.unlink(missing_ok=True)
    (experiment / "netlist.json").unlink(missing_ok=True)


def run_formal_suite(
    experiment: Path,
    sby_files: list[Path],
    build_dir: Path,
    timeout: float,
) -> tuple[dict[str, Any], list[str]]:
    if not sby_files:
        return {
            "formal_status": "SKIPPED",
            "engine": None,
            "mode": None,
            "specs": [],
        }, []

    require_tool("sby")
    formal_dir = build_dir / "formal"
    formal_dir.mkdir(parents=True, exist_ok=True)

    spec_results: list[dict[str, Any]] = []
    commands: list[str] = []
    all_passed = True

    for sby_file in sby_files:
        meta = parse_sby_metadata(sby_file)
        workdir = formal_dir / sby_file.stem
        log_path = formal_dir / f"{sby_file.stem}.log"
        cmd = ["sby", "-f", "-d", str(workdir), str(sby_file.resolve())]
        commands.append(shlex.join(cmd))
        rc = run_tool(cmd, log_path, timeout=timeout, cwd=sby_file.parent, allow_nonzero=True)
        passed = rc == 0
        if not passed:
            all_passed = False

        status_line = ""
        log_text = log_path.read_text(encoding="utf-8")
        for line in reversed(log_text.splitlines()):
            if "DONE (" in line:
                status_line = line.strip()
                break

        spec_results.append(
            {
                "file": str(sby_file.relative_to(experiment)),
                "sha256": sha256_file(sby_file),
                "mode": meta["mode"],
                "depth": meta["depth"],
                "engine": meta["engine"],
                "status": "PASS" if passed else "FAIL",
                "returncode": rc,
                "summary": status_line,
            }
        )

    summary = {
        "formal_status": "PASS" if all_passed else "FAIL",
        "engine": spec_results[0]["engine"] if len(spec_results) == 1 else ", ".join(s["engine"] for s in spec_results),
        "mode": spec_results[0]["mode"] if len(spec_results) == 1 else ", ".join(s["mode"] for s in spec_results),
        "specs": spec_results,
    }

    write_json_atomic(experiment / "formal" / "formal_summary.json", summary)
    return summary, commands


def measure(args: argparse.Namespace) -> dict[str, Any]:
    experiment = args.experiment.resolve()
    if not experiment.is_dir():
        raise ValueError(f"experiment directory does not exist: {experiment}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", args.top):
        raise ValueError(f"invalid Verilog top module name: {args.top!r}")
    if args.device not in SUPPORTED_DEVICES:
        raise ValueError(f"unsupported device {args.device!r}; choose from {sorted(SUPPORTED_DEVICES)}")
    if not math.isfinite(args.freq) or args.freq <= 0:
        raise ValueError("frequency must be finite and positive")

    seeds = parse_seed_list(args.seeds) if isinstance(args.seeds, str) else tuple(args.seeds)
    device_flag, device_label = SUPPORTED_DEVICES[args.device]

    rtl_files = sorted(
        p for p in (experiment / "rtl").glob("*") if p.is_file() and p.suffix in {".sv", ".v"}
    )
    tb_files = sorted(
        p
        for p in (experiment / "tb").glob("*")
        if p.is_file() and p.suffix in {".cpp", ".cc", ".cxx"}
    )
    sby_files = (
        sorted(p for p in (experiment / "formal").glob("*.sby") if p.is_file())
        if (experiment / "formal").is_dir()
        else []
    )

    if not rtl_files:
        raise ValueError(f"no RTL files under {experiment / 'rtl'}")
    if not tb_files:
        raise ValueError(f"no C++ testbench files under {experiment / 'tb'}")

    for tool in ("verilator", "yosys", "nextpnr-ecp5"):
        require_tool(tool)

    metrics_path = experiment / "metrics.json"
    metrics_path.unlink(missing_ok=True)
    build = experiment / "obj_dir"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir()

    versions = {
        "verilator": tool_version("verilator", build / "version-verilator.log", timeout=args.timeout),
        "yosys": tool_version("yosys", build / "version-yosys.log", timeout=args.timeout),
        "nextpnr-ecp5": tool_version("nextpnr-ecp5", build / "version-nextpnr.log", timeout=args.timeout),
    }
    if sby_files:
        versions["sby"] = tool_version("sby", build / "version-sby.log", timeout=args.timeout)

    # 1. Verilator compilation and simulation
    verilator_dir = build / "verilator"
    verilator_cmd = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "--build-jobs",
        "1",
        "--assert",
        "-O3",
        "-Wall",
        "--Wno-UNUSED",
        "--top-module",
        args.top,
        "--prefix",
        "Vdut",
        "--Mdir",
        str(verilator_dir),
        "-CFLAGS",
        "-std=c++17 -O3",
        "-o",
        "dut_sim",
        *(str(p.resolve()) for p in rtl_files),
        *(str(p.resolve()) for p in tb_files),
    ]
    run_tool(verilator_cmd, build / "verilator.log", timeout=args.timeout, cwd=experiment)

    sim_stdout = build / "sim_stdout.json"
    sim_cmd = [str(verilator_dir / "dut_sim")]
    run_tool(sim_cmd, build / "simulation.log", timeout=args.timeout, cwd=experiment, stdout_path=sim_stdout)
    sim_report = parse_simulation_json(sim_stdout.read_text(encoding="utf-8"))

    if not sim_report["bit_exact"]:
        raise RuntimeError(f"Verilator simulation failed bit_exact gate: {sim_report}")
    if not sim_report["ii1_pass"]:
        raise RuntimeError(f"Verilator simulation failed ii1_pass gate: {sim_report}")
    if not sim_report["reset_1cycle_pass"]:
        raise RuntimeError(f"Verilator simulation failed reset_1cycle_pass gate: {sim_report}")

    # 2. Formal verification (SymbiYosys) if formal/*.sby exists
    formal_summary, formal_cmds = run_formal_suite(experiment, sby_files, build, timeout=args.timeout)
    if formal_summary["formal_status"] == "FAIL":
        raise RuntimeError(f"Formal verification FAILED: {formal_summary}")

    # 3. Yosys synthesis to ECP5 + honest stat -json accounting
    netlist_json = build / "netlist.json"
    stat_json = build / "stat.json"
    synth_ys = build / "synth.ys"
    read_cmds = "\n".join(
        f"read_verilog -sv {json.dumps(str(p.resolve()))}" for p in rtl_files
    )
    synth_ys.write_text(
        f"{read_cmds}\n"
        f"hierarchy -check -top {args.top}\n"
        "check -assert\n"
        f"synth_ecp5 -top {args.top} -json {json.dumps(str(netlist_json))}\n"
        f"tee -q -o {json.dumps(str(stat_json))} stat -json\n"
        "check -assert\n",
        encoding="utf-8",
    )
    yosys_cmd = ["yosys", "-s", str(synth_ys)]
    run_tool(yosys_cmd, build / "yosys.log", timeout=args.timeout, cwd=experiment)
    resources = parse_yosys_stat_json(json.loads(stat_json.read_text(encoding="utf-8")))

    if args.max_dsp is not None and resources["DSP"] > args.max_dsp:
        raise RuntimeError(
            f"DSP count {resources['DSP']} exceeds --max-dsp {args.max_dsp}"
        )

    # 4. Multi-seed nextpnr-ecp5 timing sweep
    seed_fmax: list[tuple[int, float]] = []
    nextpnr_cmds: dict[str, str] = {}
    pnr_utilization: dict[str, Any] = {}
    for seed in seeds:
        textcfg = build / f"seed_{seed}.config"
        report_path = build / f"nextpnr_seed_{seed}_report.json"
        log_path = build / f"nextpnr_seed_{seed}.log"
        pnr_cmd = [
            "nextpnr-ecp5",
            device_flag,
            "--package",
            args.package,
            "--json",
            str(netlist_json),
            "--textcfg",
            str(textcfg),
            "--report",
            str(report_path),
            "--freq",
            str(args.freq),
            "--timing-allow-fail",
            "--seed",
            str(seed),
            "--lpf-allow-unconstrained",
        ]
        run_tool(pnr_cmd, log_path, timeout=args.timeout, cwd=experiment)
        fmax, util = parse_nextpnr_report(report_path, log_path)
        seed_fmax.append((seed, fmax))
        nextpnr_cmds[str(seed)] = shlex.join(pnr_cmd)
        if not pnr_utilization and util:
            pnr_utilization = util

    timing = aggregate_fmax(seed_fmax)

    source_files = [*rtl_files, *tb_files, *sby_files]
    ref_py = experiment / "reference.py"
    if ref_py.is_file():
        source_files.append(ref_py)

    metrics: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "profile_sha256": sha256_file(PROFILE_PATH),
        "rtl_sha256": sha256_rtl_bundle(rtl_files, experiment),
        "experiment": experiment.name,
        "top": args.top,
        "status": "pass",
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "target": {
            "device": device_label,
            "device_flag": device_flag,
            "package": args.package,
            "frequency_mhz": args.freq,
            "seeds": list(seeds),
            "timing_allow_fail": True,
        },
        "tool_versions": versions,
        "source_sha256": {
            str(p.relative_to(experiment)): sha256_file(p) for p in source_files
        },
        "simulation": sim_report,
        "formal": formal_summary,
        "resources": resources,
        "pnr_utilization": pnr_utilization,
        "timing": timing,
        "LUT_legacy": resources["LUT_legacy"],
        "LUT4_eq": resources["LUT4_eq"],
        "CCU2C": resources["CCU2C"],
        "FF": resources["FF"],
        "DSP": resources["DSP"],
        "EBR": resources["EBR"],
        "Fmax_median": timing["Fmax_median"],
        "Fmax_min": timing["Fmax_min"],
        "Fmax_max": timing["Fmax_max"],
        "latency": sim_report["latency"],
        "commands": {
            "verilator": shlex.join(verilator_cmd),
            "simulation": shlex.join(sim_cmd),
            "formal": formal_cmds,
            "yosys": shlex.join(yosys_cmd),
            "nextpnr-ecp5": nextpnr_cmds,
        },
    }

    cleanup_artifacts(experiment, build)
    write_json_atomic(metrics_path, metrics)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="experiment directory")
    parser.add_argument("--top", required=True, help="RTL top module name")
    parser.add_argument(
        "--device",
        choices=sorted(SUPPORTED_DEVICES),
        default="25k",
        help="ECP5 device density (default: 25k)",
    )
    parser.add_argument("--package", default="CABGA381", help="ECP5 package (default: CABGA381)")
    parser.add_argument(
        "--freq",
        type=float,
        default=100.0,
        help="nextpnr target clock frequency in MHz (default: 100.0)",
    )
    parser.add_argument(
        "--seeds",
        default="1,2,3",
        help="comma-separated positive nextpnr seeds (default: 1,2,3)",
    )
    parser.add_argument(
        "--max-dsp",
        type=int,
        default=None,
        help="optional hard maximum MULT18X18D DSP count",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=EDA_TIMEOUT_SECONDS,
        help=f"per-EDA-tool timeout in seconds (default: {EDA_TIMEOUT_SECONDS})",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        metrics = measure(args)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"shiftflash_hw_v1.py: {error}", file=sys.stderr)
        return 1

    t = metrics["timing"]
    print(
        f"PASS {metrics['experiment']} ({metrics['top']}) | "
        f"LUT_legacy={metrics['LUT_legacy']} LUT4_eq={metrics['LUT4_eq']} "
        f"CCU2C={metrics['CCU2C']} FF={metrics['FF']} DSP={metrics['DSP']} EBR={metrics['EBR']} | "
        f"Fmax={t['Fmax_median']:.2f} MHz [{t['Fmax_min']:.2f}, {t['Fmax_max']:.2f}] | "
        f"lat={metrics['latency']} | formal={metrics['formal']['formal_status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
