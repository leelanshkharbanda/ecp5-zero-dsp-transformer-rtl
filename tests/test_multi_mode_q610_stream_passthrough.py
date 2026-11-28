"""Real-EDA proof and negative controls for the Q6.10 multi-mode multi-seed oracle."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from tools.profiles import multi_mode_q610_stream as stream


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "multi_mode_q610_stream_passthrough"
TOOLS_AVAILABLE = all(
    shutil.which(name) is not None for name in ("verilator", "yosys", "nextpnr-ecp5")
)


@unittest.skipUnless(TOOLS_AVAILABLE, "local ECP5 CAD tools are required")
class PassthroughIntegrationTests(unittest.TestCase):
    def run_profile(
        self,
        experiment: Path,
        negative_control: str | None = None,
        top: str = "multi_mode_q610_stream_passthrough",
        seeds: str = "1,2,3",
        frequency: float = 100.0,
        min_fmax: float | None = None,
    ):
        env = os.environ.copy()
        env.pop("MULTI_MODE_Q610_STREAM_NEGATIVE_CONTROL", None)
        if negative_control is not None:
            env["MULTI_MODE_Q610_STREAM_NEGATIVE_CONTROL"] = negative_control
        command = [
            "bash",
            "-c",
            'source "$1"; shift; exec python "$@"',
            "multi-mode-q610-stream-integration",
            str(ROOT / "tools" / "env.sh"),
            str(stream.PROFILE_PATH),
            str(experiment),
            "--top",
            top,
            "--fixture-reference",
            str(experiment / "reference.py"),
            "--seeds",
            seeds,
            "--freq",
            str(frequency),
            "--max-active-mse",
            "0",
            "--max-full-mse",
            "0",
            "--max-active-max-abs-error",
            "0",
        ]
        if min_fmax is not None:
            command.extend(["--min-fmax", str(min_fmax)])
        return subprocess.run(
            command,
            cwd=experiment,
            env=env,
            text=True,
            capture_output=True,
            timeout=300,
        )

    def copy_fixture(self, destination: Path):
        shutil.copytree(
            FIXTURE,
            destination,
            ignore=shutil.ignore_patterns("metrics.json", "obj_dir", "__pycache__", "*.vcd"),
        )

    def test_registered_passthrough_passes_fresh_hashed_three_seed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_stream_passthrough"
            self.copy_fixture(experiment)
            started = time.time_ns()
            result = self.run_profile(experiment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics_path = experiment / "metrics.json"
            self.assertGreaterEqual(metrics_path.stat().st_mtime_ns, started)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

            self.assertEqual(metrics["status"], "pass")
            self.assertEqual(metrics["profile_name"], "multi_mode_q610_stream")
            self.assertEqual(metrics["oracle_sha256"], stream.sha256(stream.PROFILE_PATH))
            self.assertEqual(metrics["behavioral_contract"]["profile_name"], "multi_mode_q610")
            self.assertEqual(
                metrics["behavioral_contract"]["sha256"],
                stream.sha256(stream.BEHAVIORAL_PROFILE_PATH),
            )
            self.assertEqual(metrics["reference"]["kind"], "explicit_fixture_override")
            self.assertFalse(metrics["reference"]["research_use"])
            self.assertEqual(metrics["input"]["encoding"], "signed Q6.10")
            self.assertEqual(metrics["input"]["width"], 16)
            self.assertEqual(metrics["input"]["scale"], 1024.0)
            self.assertEqual(metrics["input"]["vectors"], 65536)
            self.assertEqual(metrics["input"]["total_vectors"], 131072)
            self.assertTrue(metrics["input"]["exhaustive_per_mode"])
            self.assertEqual(metrics["input"]["modes"], {"0": "gelu", "1": "silu"})
            self.assertEqual(metrics["input"]["active_range"], [-8.0, 8.0])
            self.assertEqual(
                metrics["input"]["active_vectors_per_mode"],
                {"gelu": 16385, "silu": 16385},
            )

            verification = metrics["verification"]
            self.assertEqual(verification["accuracy_records"], 131072)
            self.assertEqual(
                verification["accuracy_records_per_mode"],
                {"gelu": 65536, "silu": 65536},
            )
            self.assertEqual(verification["unique_mode_inputs"], 131072)
            self.assertEqual(verification["stream_vectors"], 131072)
            self.assertEqual(
                verification["stream_records_per_mode"],
                {"gelu": 65536, "silu": 65536},
            )
            self.assertTrue(verification["mixed_mode"])
            self.assertTrue(verification["interleaved"])
            self.assertTrue(verification["accuracy_stream_equal"])
            self.assertEqual(verification["ii"], 1)
            self.assertTrue(verification["back_to_back"])
            self.assertEqual(verification["input_interval_cycles"], 1)
            self.assertEqual(verification["idle_input_cycles"], 0)
            self.assertEqual(verification["valid_gaps"], 0)
            self.assertTrue(verification["reset_clears_valid_out"])
            self.assertTrue(verification["reset_evidence"]["valid_before_assertion"])
            self.assertTrue(verification["mode_dispatch_differs"])
            self.assertEqual(verification["mode_switch_count"], 131071)
            self.assertEqual(len(verification["stream_report_sha256"]), 64)
            self.assertEqual(
                verification["regime_coverage"],
                {
                    "near_zero": {"gelu": 5, "silu": 5},
                    "tail": {"gelu": 2, "silu": 2},
                    "outlier": {"gelu": 4, "silu": 4},
                },
            )

            for name in ("aggregate", "gelu", "silu"):
                accuracy = (
                    metrics["accuracy"][name]
                    if name == "aggregate"
                    else metrics["accuracy"]["per_mode"][name]
                )
                self.assertEqual(accuracy["vectors"], 131072 if name == "aggregate" else 65536)
                self.assertEqual(accuracy["active_MSE"], 0, name)
                self.assertEqual(accuracy["full_MSE"], 0, name)
                self.assertEqual(accuracy["active_max_abs_error"], 0, name)
                self.assertEqual(accuracy["full_max_abs_error"], 0, name)
                self.assertEqual(accuracy["active_DWMSE"], 0, name)
                self.assertEqual(accuracy["dwmse_sigma"], 1.5, name)

            self.assertEqual(metrics["eda_timeout_seconds"], 60)
            self.assertEqual(metrics["target"]["frequency_mhz"], 100.0)
            self.assertEqual(metrics["target"]["seeds"], [1, 2, 3])
            self.assertIsNone(metrics["target"]["min_fmax_mhz"])
            self.assertEqual(sorted(metrics["commands"]["nextpnr-ecp5"]), ["1", "2", "3"])
            for seed in ("1", "2", "3"):
                command = metrics["commands"]["nextpnr-ecp5"][seed]
                self.assertIn("--freq 100.0", command)
                self.assertIn("--timing-allow-fail", command)
                self.assertIn(f"--seed {seed}", command)
            self.assertEqual(metrics["reuse"]["verilator_builds"], 1)
            self.assertEqual(metrics["reuse"]["simulation_runs"], 1)
            self.assertEqual(metrics["reuse"]["synthesis_runs"], 1)
            self.assertEqual(metrics["reuse"]["route_runs"], 3)
            self.assertEqual(len(metrics["reuse"]["simulation_trace_sha256"]), 64)
            self.assertEqual(len(metrics["reuse"]["synth_netlist_sha256"]), 64)
            self.assertEqual(sorted(metrics["routing_evidence"]), ["1", "2", "3"])
            for evidence in metrics["routing_evidence"].values():
                self.assertEqual(
                    set(evidence), {"report_sha256", "log_sha256", "textcfg_sha256"}
                )
                self.assertTrue(all(len(value) == 64 for value in evidence.values()))

            self.assertEqual(
                [record["seed"] for record in metrics["timing"]["results"]], [1, 2, 3]
            )
            fmax_values = [record["Fmax"] for record in metrics["timing"]["results"]]
            self.assertEqual(metrics["timing"]["median"], sorted(fmax_values)[1])
            self.assertEqual(metrics["timing"]["min"], min(fmax_values))
            self.assertEqual(metrics["timing"]["max"], max(fmax_values))
            self.assertEqual(metrics["timing"]["spread"], max(fmax_values) - min(fmax_values))
            self.assertEqual(metrics["Fmax"], metrics["timing"]["median"])
            self.assertEqual(metrics["latency"], 1)
            self.assertEqual(metrics["latency_cycles_min"], 1)
            self.assertEqual(metrics["latency_cycles_max"], 1)
            self.assertEqual(metrics["DSP"], 0)
            self.assertGreater(metrics["FF"], 0)
            self.assertGreater(metrics["Fmax"], 0)
            self.assertEqual(
                set(metrics["tool_versions"]), {"verilator", "yosys", "nextpnr-ecp5"}
            )

            expected_sources = {
                "rtl/multi_mode_q610_stream_passthrough.sv",
                "tb/tb_multi_mode_q610_stream_passthrough.cpp",
                "reference.py",
            }
            self.assertEqual(set(metrics["source_sha256"]), expected_sources)
            for relative_path, expected in metrics["source_sha256"].items():
                self.assertEqual(
                    hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest(),
                    expected,
                )
            self.assertFalse((experiment / "obj_dir").exists())
            self.assertFalse(any(experiment.rglob("*.vcd")))
            self.assertFalse(any(experiment.rglob("__pycache__")))

    def test_timing_miss_is_reportable_without_relaxing_frequency(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_stream_passthrough"
            self.copy_fixture(experiment)
            result = self.run_profile(experiment, frequency=2000.0)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics = json.loads((experiment / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["target"]["frequency_mhz"], 2000.0)
            self.assertIsNone(metrics["target"]["min_fmax_mhz"])
            self.assertLess(metrics["Fmax"], 2000.0)
            self.assertTrue(
                all(
                    "--timing-allow-fail" in command
                    for command in metrics["commands"]["nextpnr-ecp5"].values()
                )
            )

    def test_explicit_min_fmax_rejects_timing_miss_and_removes_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_stream_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, frequency=2000.0, min_fmax=2000.0)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("below explicit minimum Fmax", result.stderr)
            self.assertFalse(stale.exists())

    def test_duplicate_and_invalid_seeds_are_rejected(self):
        for seeds in ("1,1", "0", "-1", "1,,2", "a"):
            with self.subTest(seeds=seeds), tempfile.TemporaryDirectory() as directory:
                experiment = Path(directory) / "multi_mode_q610_stream_passthrough"
                self.copy_fixture(experiment)
                stale = experiment / "metrics.json"
                stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
                result = self.run_profile(experiment, seeds=seeds)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("seed", result.stderr)
                self.assertFalse(stale.exists())

    def assert_negative_control(self, control: str, message: str | None = None):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_stream_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, negative_control=control)
            self.assertNotEqual(result.returncode, 0)
            if message is not None:
                self.assertIn(message, result.stderr)
            self.assertFalse(stale.exists())
            self.assertFalse((experiment / "metrics.json.tmp").exists())

    def test_deliberately_gapped_stream_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("gap", "valid-cycle")

    def test_deliberately_misaligned_mixed_stream_fails(self):
        self.assert_negative_control("misaligned", "misaligned")

    def test_false_reset_report_evidence_fails(self):
        self.assert_negative_control("reset_report", "reset")

    def test_mode_ignoring_rtl_fails_without_reusing_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_stream_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, top="multi_mode_q610_stream_mode_broken")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(stale.exists())

    def test_reset_not_clearing_rtl_fails_without_reusing_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_stream_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, top="multi_mode_q610_stream_reset_broken")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(stale.exists())

    def test_altered_fixture_reference_is_rejected_before_eda(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_stream_passthrough"
            self.copy_fixture(experiment)
            reference = experiment / "reference.py"
            reference.write_text(
                reference.read_text(encoding="utf-8") + "\n# altered\n", encoding="utf-8"
            )
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256", result.stderr)
            self.assertFalse(stale.exists())
            self.assertFalse((experiment / "obj_dir").exists())


if __name__ == "__main__":
    unittest.main()
