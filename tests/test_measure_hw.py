import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from tools.measure_hw import (
    ToolTimeout,
    compute_error_metrics,
    parse_nextpnr_fmax,
    parse_simulation,
    parse_yosys_resources,
    run_tool,
)


class YosysParsingTests(unittest.TestCase):
    def test_uses_final_synth_ecp5_cell_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synth.log"
            log.write_text(
                "2. Executing PROC pass.\n"
                "   Number of cells:                 9 $_DFF_P_\n"
                "3. Executing synth_ecp5 pass.\n"
                "   Number of cells:                 23\n"
                "     7   TRELLIS_COMB\n"
                "     9   TRELLIS_FF\n",
                encoding="utf-8",
            )
            self.assertEqual(
                parse_yosys_resources(log),
                {"LUT": 7, "FF": 9, "DSP": 0},
            )

    def test_counts_generic_lut4_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synth.log"
            log.write_text(
                "5. Printing statistics.\n"
                "=== combinational ===\n"
                "       7 cells\n"
                "       5   LUT4\n"
                "       2   TRELLIS_FF\n",
                encoding="utf-8",
            )
            self.assertEqual(
                parse_yosys_resources(log),
                {"LUT": 5, "FF": 2, "DSP": 0},
            )

    def test_adds_generic_and_ecp5_luts_in_final_stat(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synth.log"
            log.write_text(
                "5. Printing statistics.\n"
                "=== mixed ===\n"
                "       17 cells\n"
                "       5   LUT4\n"
                "       7   TRELLIS_COMB\n"
                "       4   TRELLIS_FF\n"
                "       1   MULT18X18D\n",
                encoding="utf-8",
            )
            self.assertEqual(
                parse_yosys_resources(log),
                {"LUT": 12, "FF": 4, "DSP": 1},
            )

    def test_uses_only_final_stat_lut_representation(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synth.log"
            for earlier_cell, final_cell, final_count in (
                ("LUT4", "TRELLIS_COMB", 7),
                ("TRELLIS_COMB", "LUT4", 5),
            ):
                with self.subTest(earlier_cell=earlier_cell, final_cell=final_cell):
                    log.write_text(
                        "4. Printing statistics.\n"
                        "=== intermediate ===\n"
                        f"       5   {earlier_cell}\n"
                        "5. Printing statistics.\n"
                        "=== final ===\n"
                        f"       {final_count}   {final_cell}\n"
                        "       2   TRELLIS_FF\n",
                        encoding="utf-8",
                    )
                    self.assertEqual(
                        parse_yosys_resources(log),
                        {"LUT": final_count, "FF": 2, "DSP": 0},
                    )

    def test_counts_mapped_multipliers(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synth.log"
            log.write_text(
                "   Number of cells:                 5\n"
                "     2   TRELLIS_COMB\n"
                "     2   TRELLIS_FF\n"
                "     1   MULT18X18D\n",
                encoding="utf-8",
            )
            self.assertEqual(
                parse_yosys_resources(log),
                {"LUT": 2, "FF": 2, "DSP": 1},
            )

    def test_accepts_zero_lut_when_logic_maps_to_ff_control(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synth.log"
            log.write_text(
                "5. Printing statistics.\n"
                "=== baseline_relu ===\n"
                "       15 cells\n"
                "       15   TRELLIS_FF\n",
                encoding="utf-8",
            )
            self.assertEqual(
                parse_yosys_resources(log),
                {"LUT": 0, "FF": 15, "DSP": 0},
            )

    def test_accepts_zero_ff_for_combinational_design(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synth.log"
            log.write_text(
                "5. Printing statistics.\n"
                "=== combinational ===\n"
                "       4 cells\n"
                "       4   TRELLIS_COMB\n",
                encoding="utf-8",
            )
            self.assertEqual(
                parse_yosys_resources(log),
                {"LUT": 4, "FF": 0, "DSP": 0},
            )

    def test_rejects_log_without_mapped_cell_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synth.log"
            log.write_text("End of script.\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mapped cell counts"):
                parse_yosys_resources(log)


class NextpnrParsingTests(unittest.TestCase):
    def test_reads_achieved_frequency_from_json_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.json"
            report.write_text(
                json.dumps({"fmax": {"clk": {"achieved": 123.456, "constraint": 25.0}}}),
                encoding="utf-8",
            )
            self.assertEqual(parse_nextpnr_fmax(report), 123.456)

    def test_uses_lowest_achieved_frequency_across_clocks(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.json"
            report.write_text(
                json.dumps(
                    {
                        "fmax": {
                            "clk": {"achieved": 140.0},
                            "slow": {"achieved": 90.0},
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(parse_nextpnr_fmax(report), 90.0)

    def test_falls_back_to_nextpnr_log(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "missing.json"
            log = Path(directory) / "pnr.log"
            log.write_text(
                "Info: Max frequency for clock 'clk': 98.75 MHz (PASS at 25.00 MHz)\n",
                encoding="utf-8",
            )
            self.assertEqual(parse_nextpnr_fmax(report, log), 98.75)

    def test_rejects_report_without_achieved_frequency(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.json"
            report.write_text(json.dumps({"fmax": {"clk": {"constraint": 25.0}}}))
            with self.assertRaisesRegex(ValueError, "achieved"):
                parse_nextpnr_fmax(report)


class SimulationParsingTests(unittest.TestCase):
    def test_parses_signed_inputs_outputs_and_latency(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            trace.write_text("-2\t0\t1\n0\t0\t1\n2\t2\t1\n", encoding="utf-8")
            x, y, latency = parse_simulation(trace, expected_vectors=3)
            np.testing.assert_array_equal(x, [-2, 0, 2])
            np.testing.assert_array_equal(y, [0, 0, 2])
            np.testing.assert_array_equal(latency, [1, 1, 1])

    def test_rejects_duplicate_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            trace.write_text("1\t1\t1\n1\t1\t1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_simulation(trace, expected_vectors=2)

    def test_rejects_incomplete_exhaustive_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            trace.write_text("0\t0\t1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected 65536"):
                parse_simulation(trace)

    def test_rejects_out_of_range_latency(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            trace.write_text("0\t0\t1000001\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "latency"):
                parse_simulation(trace, expected_vectors=1)


class AccuracyTests(unittest.TestCase):
    def test_reports_active_and_full_range_fp64_mse_separately(self):
        x = np.array([-2304, -2048, 0, 2048, 2304], dtype=np.int64)
        y = np.array([256, 256, 0, 512, 256], dtype=np.int64)
        metrics = compute_error_metrics(x, y, lambda values: np.zeros_like(values))
        self.assertEqual(metrics["vectors"], 5)
        self.assertEqual(metrics["active_vectors"], 3)
        self.assertAlmostEqual(metrics["active_MSE"], 5.0 / 3.0, places=15)
        self.assertAlmostEqual(metrics["full_MSE"], 7.0 / 5.0, places=15)

    def test_rejects_non_finite_reference_output(self):
        x = np.array([0], dtype=np.int64)
        y = np.array([0], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "finite"):
            compute_error_metrics(x, y, lambda values: np.array([np.inf]))


class EnvironmentTests(unittest.TestCase):
    def test_env_script_locates_local_tools_from_bash_and_zsh(self):
        project = Path(__file__).resolve().parents[1]
        env_script = project / "tools" / "env.sh"
        command = (
            'source "$1"; '
            'printf "%s\\n" "$RESEARCH_ROOT"; '
            'command -v verilator; '
            'command -v python'
        )
        with tempfile.TemporaryDirectory() as directory:
            for shell in ("bash", "zsh"):
                if shutil.which(shell) is None:
                    continue
                with self.subTest(shell=shell):
                    result = subprocess.run(
                        [shell, "-c", command, "hw-env-test", str(env_script)],
                        cwd=directory,
                        text=True,
                        capture_output=True,
                        timeout=10,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    lines = result.stdout.splitlines()
                    self.assertEqual(lines[0], str(project))
                    self.assertEqual(
                        Path(lines[1]).resolve(),
                        (project / ".tools" / "oss-cad-suite" / "bin" / "verilator").resolve(),
                    )
                    self.assertEqual(
                        Path(lines[2]).resolve(),
                        (project / ".tools" / "venv" / "bin" / "python").resolve(),
                    )


class ToolTimeoutTests(unittest.TestCase):
    def test_kills_command_that_exceeds_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ToolTimeout):
                run_tool(
                    [sys.executable, "-c", "import time; time.sleep(5)"],
                    Path(directory) / "tool.log",
                    timeout=0.1,
                )


if __name__ == "__main__":
    unittest.main()
