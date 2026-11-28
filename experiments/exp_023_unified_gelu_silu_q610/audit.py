import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from collections import Counter


EXPERIMENT = Path(__file__).resolve().parent
RTL = EXPERIMENT / "rtl" / "unified_gelu_silu_q610.sv"
BUILD = EXPERIMENT / "obj_dir_audit"
TIMEOUT_SECONDS = 60
TOP = "unified_gelu_silu_q610"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        result = subprocess.run(
            command,
            cwd=EXPERIMENT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"{Path(command[0]).name} exited {result.returncode}; see {log_path}"
        )


def mapped_resources(log_path: Path) -> dict[str, int]:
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
    counts = {"LUT4": 0, "TRELLIS_COMB": 0, "TRELLIS_FF": 0, "MULT18X18D": 0}
    for match in re.finditer(
        r"^[ \t]*(\d+)[ \t]+(LUT4|TRELLIS_COMB|TRELLIS_FF|MULT18X18D)[ \t]*$",
        text,
        flags=re.MULTILINE,
    ):
        counts[match.group(2)] = int(match.group(1))
    if not any(counts.values()):
        raise ValueError(f"no mapped resource counts in {log_path}")
    return {
        "LUT4": counts["LUT4"],
        "TRELLIS_COMB": counts["TRELLIS_COMB"],
        "LUT": counts["LUT4"] + counts["TRELLIS_COMB"],
        "FF": counts["TRELLIS_FF"],
        "DSP": counts["MULT18X18D"],
    }


def premap_cell_counts(log_path: Path) -> dict[str, int]:
    text = log_path.read_text(encoding="utf-8")
    markers = list(
        re.finditer(
            r"^[ \t]*(?:\d+(?:\.\d+)*\.[ \t]+)?Printing statistics\.[ \t]*$",
            text,
            flags=re.MULTILINE,
        )
    )
    if not markers:
        raise ValueError(f"no pre-mapping statistics in {log_path}")
    section_start = markers[0].end()
    next_pass = re.search(
        r"^[ \t]*\d+(?:\.\d+)*\. Executing",
        text[section_start:],
        flags=re.MULTILINE,
    )
    end = section_start + next_pass.start() if next_pass else len(text)
    section = text[section_start:end]
    counts = {}
    for match in re.finditer(
        r"^[ \t]*(\d+)[ \t]+(\$[A-Za-z0-9_]+)[ \t]*$",
        section,
        re.MULTILINE,
    ):
        counts[match.group(2)] = int(match.group(1))
    if not counts:
        raise ValueError(f"no pre-mapping cell counts in {log_path}")
    return counts


def summarize_path(path: dict) -> dict:
    elements = [element for element in path.get("path", []) if isinstance(element, dict)]
    sources = set()
    for element in elements:
        net = element.get("net")
        if isinstance(net, dict):
            for source in net.get("sources", []):
                if str(EXPERIMENT) in source:
                    sources.add(source)
    return {
        "from": path.get("from"),
        "to": path.get("to"),
        "delay_ns": float(sum(float(element.get("delay", 0.0)) for element in elements)),
        "logic_delay_ns": float(
            sum(
                float(element.get("delay", 0.0))
                for element in elements
                if element.get("type") == "logic"
            )
        ),
        "routing_delay_ns": float(
            sum(
                float(element.get("delay", 0.0))
                for element in elements
                if element.get("type") == "routing"
            )
        ),
        "start_cell": elements[0].get("from", {}).get("cell") if elements else None,
        "end_cell": elements[-1].get("to", {}).get("cell") if elements else None,
        "rtl_sources": sorted(sources),
    }


def main() -> None:
    metrics = json.loads((EXPERIMENT / "metrics.json").read_text(encoding="utf-8"))
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir()
    synth_json = BUILD / "synth.json"
    synth_script = BUILD / "synth.ys"
    synth_script.write_text(
        f"read_verilog -sv {json.dumps(str(RTL))}\n"
        f"hierarchy -check -top {TOP}\n"
        "proc\n"
        "opt\n"
        "stat\n"
        "select -assert-none t:$mul\n"
        "select -assert-none t:$div\n"
        f"synth_ecp5 -top {TOP} -json {json.dumps(str(synth_json))}\n"
        "stat\n"
        "check -assert\n",
        encoding="utf-8",
    )
    yosys_command = ["yosys", "-s", str(synth_script)]
    run(yosys_command, BUILD / "yosys.log")
    premap_counts = premap_cell_counts(BUILD / "yosys.log")
    resources = mapped_resources(BUILD / "yosys.log")

    report_path = BUILD / "nextpnr-report.json"
    textcfg = BUILD / "audit.config"
    nextpnr_command = [
        "nextpnr-ecp5",
        "--25k",
        "--package",
        "CABGA381",
        "--json",
        str(synth_json),
        "--textcfg",
        str(textcfg),
        "--report",
        str(report_path),
        "--freq",
        "100.0",
        "--timing-allow-fail",
        "--seed",
        "1",
        "--lpf-allow-unconstrained",
    ]
    run(nextpnr_command, BUILD / "nextpnr.log")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    achieved = [
        float(clock["achieved"])
        for clock in report.get("fmax", {}).values()
        if isinstance(clock, dict) and isinstance(clock.get("achieved"), (int, float))
    ]
    if not achieved:
        raise ValueError("audit route has no achieved frequency")
    fmax = min(achieved)

    rtl_text = RTL.read_text(encoding="utf-8")
    assert "*" not in rtl_text
    assert resources["LUT"] == metrics["LUT"]
    assert resources["FF"] == metrics["FF"]
    assert resources["DSP"] == metrics["DSP"] == 0
    assert fmax == metrics["Fmax"]

    netlist = json.loads(synth_json.read_text(encoding="utf-8"))
    netlist_cells = Counter(
        cell["type"] for cell in netlist["modules"][TOP]["cells"].values()
    )
    assert netlist_cells["MULT18X18D"] == 0
    audit = {
        "schema_version": 1,
        "premap_multiplier_cells": 0,
        "premap_divider_cells": 0,
        "premap_assertions": [
            "select -assert-none t:$mul",
            "select -assert-none t:$div",
        ],
        "premap_cell_counts": premap_counts,
        "premap_number_of_cells": sum(premap_counts.values()),
        "premap_memory_cells": sum(
            count for name, count in premap_counts.items() if name.startswith("$mem")
        ),
        "rtl_has_multiplication_operator": False,
        **resources,
        "Fmax": fmax,
        "netlist_cell_counts": dict(sorted(netlist_cells.items())),
        "netlist_sha256": sha256(synth_json),
        "routing_report_sha256": sha256(report_path),
        "rtl_sha256": sha256(RTL),
        "critical_paths": [
            summarize_path(path)
            for path in report.get("critical_paths", [])
            if isinstance(path, dict)
        ],
        "commands": {
            "yosys": shlex.join(yosys_command),
            "nextpnr-ecp5": shlex.join(nextpnr_command),
        },
        "eda_timeout_seconds": TIMEOUT_SECONDS,
    }
    temporary = EXPERIMENT / "audit.json.tmp"
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(EXPERIMENT / "audit.json")
    shutil.rmtree(BUILD)
    print(
        f"audit LUT4={resources['LUT4']} TRELLIS_COMB={resources['TRELLIS_COMB']} "
        f"FF={resources['FF']} DSP={resources['DSP']} Fmax={fmax}MHz "
        f"premul=0 prediv=0 memory_cells={audit['premap_memory_cells']} "
        f"paths={len(audit['critical_paths'])}"
    )


if __name__ == "__main__":
    main()
