"""Real-EDA proof and negative controls for the Q6.10 multi-mode self-test."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from tools.profiles import multi_mode_q610 as multi


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "multi_mode_q610_passthrough"
TOOLS_AVAILABLE = all(
    shutil.which(name) is not None
    for name in ("verilator", "yosys", "nextpnr-ecp5")
)


@unittest.skipUnless(TOOLS_AVAILABLE, "local ECP5 CAD tools are required")
class PassthroughIntegrationTests(unittest.TestCase):
    def run_profile(
        self,
        experiment: Path,
        negative_control: str | None = None,
        top: str = "multi_mode_q610_passthrough",
        frequency: float = 100.0,
        min_fmax: float | None = None,
    ):
        env = os.environ.copy()
        env.pop("MULTI_MODE_Q610_NEGATIVE_CONTROL", None)
        if negative_control is not None:
            env["MULTI_MODE_Q610_NEGATIVE_CONTROL"] = negative_control
        command = [
            "bash",
            "-c",
            'source "$1"; shift; exec python "$@"',
            "multi-mode-q610-integration",
            str(ROOT / "tools" / "env.sh"),
            str(multi.PROFILE_PATH),
            str(experiment),
            "--top",
            top,
            "--fixture-reference",
            str(experiment / "reference.py"),
            "--max-active-mse",
            "0",
            "--max-full-mse",
            "0",
            "--max-active-max-abs-error",
            "0",
            "--freq",
            str(frequency),
        ]
        if min_fmax is not None:
            command.extend(["--min-fmax", str(min_fmax)])
        return subprocess.run(
            command,
            cwd=experiment,
            env=env,
            text=True,
            capture_output=True,
            timeout=240,
        )

    def copy_fixture(self, destination: Path):
        shutil.copytree(
            FIXTURE,
            destination,
            ignore=shutil.ignore_patterns(
                "metrics.json", "obj_dir", "__pycache__", "*.vcd"
            ),
        )

    def test_registered_passthrough_passes_fresh_hashed_exhaustive_mixed_mode_run(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_passthrough"
            self.copy_fixture(experiment)
            started = time.time_ns()
            result = self.run_profile(experiment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics_path = experiment / "metrics.json"
            self.assertGreaterEqual(metrics_path.stat().st_mtime_ns, started)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

            self.assertEqual(metrics["status"], "pass")
            self.assertEqual(metrics["profile_name"], "multi_mode_q610")
            self.assertEqual(metrics["oracle_sha256"], multi.sha256(multi.PROFILE_PATH))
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
            self.assertEqual(verification["stream_vectors"], 131072)
            self.assertEqual(
                verification["stream_records_per_mode"],
                {"gelu": 65536, "silu": 65536},
            )
            self.assertTrue(verification["mixed_mode"])
            self.assertTrue(verification["interleaved"])
            self.assertEqual(verification["ii"], 1)
            self.assertTrue(verification["back_to_back"])
            self.assertEqual(verification["input_interval_cycles"], 1)
            self.assertEqual(verification["idle_input_cycles"], 0)
            self.assertEqual(verification["valid_gaps"], 0)
            self.assertTrue(verification["reset_clears_valid_out"])
            self.assertTrue(verification["mode_dispatch_differs"])
            self.assertEqual(verification["mode_switch_count"], 131071)
            self.assertEqual(len(verification["stream_report_sha256"]), 64)
            for regime in ("near_zero", "tail", "outlier"):
                self.assertEqual(
                    verification["regime_coverage"][regime],
                    {"gelu": len(multi.EVIDENCE_CODES[regime]), "silu": len(multi.EVIDENCE_CODES[regime])},
                )

            for name in ("aggregate", "gelu", "silu"):
                accuracy = (
                    metrics["accuracy"][name]
                    if name == "aggregate"
                    else metrics["accuracy"]["per_mode"][name]
                )
                self.assertEqual(accuracy["active_MSE"], 0, name)
                self.assertEqual(accuracy["full_MSE"], 0, name)
                self.assertEqual(accuracy["active_DWMSE"], 0, name)
                self.assertEqual(accuracy["active_max_abs_error"], 0, name)
                self.assertEqual(accuracy["dwmse_sigma"], 1.5, name)

            self.assertEqual(metrics["eda_timeout_seconds"], 60)
            self.assertEqual(metrics["target"]["frequency_mhz"], 100.0)
            self.assertIsNone(metrics["target"]["min_fmax_mhz"])
            self.assertIn("--freq 100.0", metrics["commands"]["nextpnr-ecp5"])
            self.assertGreaterEqual(metrics["LUT"], 0)
            self.assertGreater(metrics["FF"], 0)
            self.assertEqual(metrics["DSP"], 0)
            self.assertGreater(metrics["Fmax"], 0)
            self.assertEqual(metrics["latency"], 1)

            expected_sources = {
                "rtl/multi_mode_q610_passthrough.sv",
                "tb/tb_multi_mode_q610_passthrough.cpp",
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

    def test_timing_miss_is_reported_without_relaxing_frequency(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_passthrough"
            self.copy_fixture(experiment)
            started = time.time_ns()
            result = self.run_profile(experiment, frequency=2000.0)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics_path = experiment / "metrics.json"
            self.assertGreaterEqual(metrics_path.stat().st_mtime_ns, started)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["target"]["frequency_mhz"], 2000.0)
            self.assertIsNone(metrics["target"]["min_fmax_mhz"])
            self.assertLess(metrics["Fmax"], 2000.0)
            command = metrics["commands"]["nextpnr-ecp5"]
            self.assertIn("--freq 2000.0", command)
            self.assertIn("--timing-allow-fail", command)

    def test_explicit_min_fmax_rejects_timing_miss_without_reusing_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(
                experiment, frequency=2000.0, min_fmax=2000.0
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("below explicit minimum Fmax", result.stderr)
            self.assertFalse(stale.exists())

    def test_deliberately_gapped_stream_fails_without_reusing_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, negative_control="gap")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("valid-cycle", result.stderr)
            self.assertFalse(stale.exists())

    def test_deliberately_misaligned_mixed_stream_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, negative_control="misaligned")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("misaligned", result.stderr)
            self.assertFalse(stale.exists())

    def test_mode_ignoring_rtl_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(
                experiment, top="multi_mode_q610_mode_broken"
            )
            self.assertNotEqual(result.returncode, 0)
            simulation_log = (experiment / "obj_dir" / "simulation.log").read_text(
                encoding="utf-8"
            )
            self.assertIn("ignored mode", simulation_log)
            self.assertFalse(stale.exists())

    def test_reset_not_clearing_rtl_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(
                experiment, top="multi_mode_q610_reset_broken"
            )
            self.assertNotEqual(result.returncode, 0)
            simulation_log = (experiment / "obj_dir" / "simulation.log").read_text(
                encoding="utf-8"
            )
            self.assertIn("reset", simulation_log)
            self.assertFalse(stale.exists())

    def test_altered_fixture_reference_is_rejected_before_eda(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "multi_mode_q610_passthrough"
            self.copy_fixture(experiment)
            reference = experiment / "reference.py"
            reference.write_text(
                reference.read_text(encoding="utf-8") + "\n# altered\n",
                encoding="utf-8",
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
