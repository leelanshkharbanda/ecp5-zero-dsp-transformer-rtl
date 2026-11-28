"""Real-EDA proof for the Q8.8 exhaustive reset/II=1 multi-seed profile."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from tools.profiles import q88_single_stream as q88


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "q88_single_stream_passthrough"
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
        frequency: float = 100.0,
    ):
        env = os.environ.copy()
        env.pop("Q88_SINGLE_STREAM_NEGATIVE_CONTROL", None)
        if negative_control is not None:
            env["Q88_SINGLE_STREAM_NEGATIVE_CONTROL"] = negative_control
        command = [
            "bash",
            "-c",
            'source "$1"; shift; exec python "$@"',
            "q88-stream-integration",
            str(ROOT / "tools" / "env.sh"),
            str(q88.PROFILE_PATH),
            str(experiment),
            "--top",
            "q88_single_stream_passthrough",
            "--seeds",
            "1,2,3",
            "--freq",
            str(frequency),
            "--max-active-mse",
            "0",
            "--max-full-mse",
            "0",
            "--max-active-max-abs-error",
            "0",
        ]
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
            experiment = Path(directory) / "q88_single_stream_passthrough"
            self.copy_fixture(experiment)
            started = time.time_ns()
            result = self.run_profile(experiment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics_path = experiment / "metrics.json"
            self.assertGreaterEqual(metrics_path.stat().st_mtime_ns, started)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

            self.assertEqual(metrics["status"], "pass")
            self.assertEqual(metrics["profile_name"], "q88_single_stream")
            self.assertEqual(metrics["oracle_sha256"], q88.sha256(q88.PROFILE_PATH))
            self.assertEqual(metrics["input"]["encoding"], "signed Q8.8")
            self.assertEqual(metrics["input"]["width"], 16)
            self.assertEqual(metrics["input"]["scale"], 256.0)
            self.assertEqual(metrics["input"]["vectors"], 65536)
            self.assertTrue(metrics["input"]["exhaustive"])
            self.assertEqual(metrics["input"]["active_range"], [-8.0, 8.0])
            self.assertEqual(metrics["input"]["active_vectors"], 4097)

            verification = metrics["verification"]
            self.assertEqual(verification["accuracy_records"], 65536)
            self.assertEqual(verification["unique_inputs"], 65536)
            self.assertEqual(verification["stream_vectors"], 65536)
            self.assertEqual(verification["unique_stream_inputs"], 65536)
            self.assertEqual(verification["ii"], 1)
            self.assertTrue(verification["back_to_back"])
            self.assertEqual(verification["input_interval_cycles"], 1)
            self.assertEqual(verification["idle_input_cycles"], 0)
            self.assertEqual(verification["valid_gaps"], 0)
            self.assertTrue(verification["reset_clears_valid_out"])
            self.assertEqual(len(verification["stream_report_sha256"]), 64)

            self.assertEqual(metrics["eda_timeout_seconds"], 60)
            self.assertEqual(metrics["target"]["frequency_mhz"], 100.0)
            self.assertEqual(metrics["target"]["seeds"], [1, 2, 3])
            self.assertIsNone(metrics["target"]["min_fmax_mhz"])
            self.assertIn("--freq 100.0", metrics["commands"]["nextpnr-ecp5"]["1"])
            self.assertEqual(
                sorted(metrics["commands"]["nextpnr-ecp5"]), ["1", "2", "3"]
            )
            self.assertEqual(metrics["reuse"]["simulation_runs"], 1)
            self.assertEqual(metrics["reuse"]["synthesis_runs"], 1)
            self.assertEqual(metrics["reuse"]["route_runs"], 3)
            self.assertEqual(len(metrics["reuse"]["synth_netlist_sha256"]), 64)
            self.assertEqual(
                [record["seed"] for record in metrics["timing"]["results"]], [1, 2, 3]
            )
            fmax_values = [record["Fmax"] for record in metrics["timing"]["results"]]
            self.assertEqual(metrics["timing"]["median"], sorted(fmax_values)[1])
            self.assertEqual(metrics["timing"]["min"], min(fmax_values))
            self.assertEqual(metrics["timing"]["max"], max(fmax_values))
            self.assertEqual(metrics["timing"]["spread"], max(fmax_values) - min(fmax_values))
            self.assertEqual(metrics["Fmax"], metrics["timing"]["median"])

            self.assertEqual(metrics["active_MSE"], 0)
            self.assertEqual(metrics["full_MSE"], 0)
            self.assertEqual(metrics["active_DWMSE"], 0)
            self.assertEqual(metrics["active_max_abs_error"], 0)
            self.assertEqual(metrics["latency"], 1)
            self.assertGreater(metrics["FF"], 0)
            self.assertEqual(metrics["DSP"], 0)
            self.assertGreater(metrics["Fmax"], 0)
            self.assertEqual(
                set(metrics["tool_versions"]), {"verilator", "yosys", "nextpnr-ecp5"}
            )

            expected_sources = {
                "rtl/q88_single_stream_passthrough.sv",
                "tb/tb_q88_single_stream_passthrough.cpp",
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
            experiment = Path(directory) / "q88_single_stream_passthrough"
            self.copy_fixture(experiment)
            result = self.run_profile(experiment, frequency=1000.0)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics = json.loads(
                (experiment / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metrics["target"]["frequency_mhz"], 1000.0)
            self.assertIsNone(metrics["target"]["min_fmax_mhz"])
            self.assertLess(metrics["Fmax"], 1000.0)
            self.assertTrue(
                all("--timing-allow-fail" in command
                    for command in metrics["commands"]["nextpnr-ecp5"].values())
            )

    def test_deliberately_gapped_stream_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("gap", "valid-cycle")

    def test_deliberately_misaligned_stream_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("misaligned", "misaligned")

    def assert_negative_control(self, control: str, message: str):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "q88_single_stream_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, negative_control=control)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)
            self.assertFalse(stale.exists())


if __name__ == "__main__":
    unittest.main()
