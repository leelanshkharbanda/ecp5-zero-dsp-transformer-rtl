"""Real-EDA proof and negative controls for the streaming RMSNorm oracle."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from tools.profiles import streaming_rmsnorm as rmsnorm


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "streaming_rmsnorm_passthrough"
TOOLS_AVAILABLE = all(
    shutil.which(name) is not None
    for name in ("verilator", "yosys", "nextpnr-ecp5")
)


@unittest.skipUnless(TOOLS_AVAILABLE, "local ECP5 CAD tools are required")
class StreamingRmsnormIntegrationTests(unittest.TestCase):
    def run_profile(
        self,
        experiment: Path,
        negative_control: str | None = None,
        frequency: float = 100.0,
        min_fmax: float | None = None,
    ):
        env = os.environ.copy()
        env.pop("STREAMING_RMSNORM_NEGATIVE_CONTROL", None)
        if negative_control is not None:
            env["STREAMING_RMSNORM_NEGATIVE_CONTROL"] = negative_control
        command = [
            "bash",
            "-c",
            'source "$1"; shift; exec python "$@"',
            "streaming-rmsnorm-integration",
            str(ROOT / "tools" / "env.sh"),
            str(rmsnorm.PROFILE_PATH),
            str(experiment),
            "--top",
            "streaming_rmsnorm_passthrough",
            "--fixture-reference",
            str(experiment / "reference.py"),
            "--freq",
            str(frequency),
            "--max-vector-mse",
            "0",
            "--max-vector-max-abs-error",
            "0",
            "--min-cosine-similarity",
            "1",
        ]
        if min_fmax is not None:
            command.extend(["--min-fmax", str(min_fmax)])
        return subprocess.run(
            command,
            cwd=experiment,
            env=env,
            text=True,
            capture_output=True,
            timeout=180,
        )

    def copy_fixture(self, destination: Path):
        shutil.copytree(
            FIXTURE,
            destination,
            ignore=shutil.ignore_patterns("metrics.json", "obj_dir", "__pycache__", "*.vcd"),
        )

    def test_registered_passthrough_baseline_passes_fresh_64_element_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "streaming_rmsnorm_passthrough"
            self.copy_fixture(experiment)
            started = time.time_ns()
            result = self.run_profile(experiment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics_path = experiment / "metrics.json"
            self.assertGreaterEqual(metrics_path.stat().st_mtime_ns, started)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

            self.assertEqual(metrics["status"], "pass")
            self.assertEqual(metrics["profile_name"], "streaming_rmsnorm")
            self.assertEqual(metrics["oracle_sha256"], rmsnorm.sha256(rmsnorm.PROFILE_PATH))
            self.assertEqual(metrics["reference"]["kind"], "explicit_fixture_override")
            self.assertFalse(metrics["reference"]["research_use"])
            self.assertEqual(metrics["reference"]["epsilon"], rmsnorm.EPSILON)
            self.assertEqual(metrics["epsilon"], rmsnorm.EPSILON)
            self.assertEqual(metrics["input"]["encoding"], "signed Q8.8")
            self.assertEqual(metrics["input"]["scale"], 256.0)
            self.assertEqual(metrics["input"]["vector_lengths"], [64])
            self.assertEqual(metrics["input"]["vector_length_sequence"], [64] * 4)
            self.assertEqual(metrics["input"]["regimes"], list(rmsnorm.REGIMES))
            self.assertEqual(metrics["input"]["regime_sequence"], list(rmsnorm.REGIMES))
            self.assertEqual(metrics["input"]["seeds"], [6401, 6402, 6403, 6404])
            self.assertEqual(metrics["input"]["outlier_scale"], 10.0)
            self.assertEqual(metrics["input"]["outlier_channels"], list(rmsnorm.OUTLIER_CHANNELS))
            self.assertEqual(metrics["input"]["vectors"], 4)
            self.assertEqual(metrics["input"]["elements"], 256)
            self.assertEqual(len(metrics["input"]["vectors_sha256"]), 64)

            verification = metrics["verification"]
            self.assertEqual(verification["accuracy_records"], 256)
            self.assertEqual(verification["stream_records"], 256)
            self.assertEqual(verification["vector_lengths"], [64] * 4)
            self.assertEqual(verification["ii"], 1)
            self.assertTrue(verification["back_to_back"])
            self.assertEqual(verification["input_interval_cycles"], 1)
            self.assertEqual(verification["idle_input_cycles"], 0)
            self.assertEqual(verification["valid_gaps"], 0)
            self.assertTrue(verification["reset_clears_valid_out"])
            self.assertEqual(
                verification["reset_clearing_cycle"], verification["reset_assertion_cycle"] + 1
            )
            self.assertGreaterEqual(
                verification["reset_release_cycle"], verification["reset_clearing_cycle"] + 1
            )
            self.assertEqual(verification["input_throughput_elements_per_cycle"], 1.0)
            self.assertEqual(verification["output_throughput_elements_per_cycle"], 1.0)
            self.assertEqual(
                verification["burst_throughput_elements_per_cycle"], 256 / 257
            )
            self.assertEqual(metrics["latency"], 1)
            self.assertEqual(metrics["latency_cycles_min"], 1)
            self.assertEqual(metrics["latency_cycles_max"], 1)

            self.assertEqual(len(metrics["accuracy"]["per_vector"]), 4)
            for group in (
                metrics["accuracy"]["aggregate"],
                *metrics["accuracy"]["per_vector"],
            ):
                if "vector_MSE" in group:
                    self.assertEqual(group["vector_MSE"], 0.0)
                    self.assertEqual(group["vector_max_abs_error"], 0.0)
                    self.assertEqual(group["cosine_similarity"], 1.0)
                else:
                    self.assertEqual(group["MSE"], 0.0)
                    self.assertEqual(group["max_abs_error"], 0.0)
                    self.assertEqual(group["minimum_cosine_similarity"], 1.0)
            self.assertEqual(metrics["accuracy"]["aggregate"]["minimum_cosine_similarity"], 1.0)
            self.assertEqual(metrics["accuracy"]["aggregate"]["worst_vector_MSE"], 0.0)
            self.assertEqual(metrics["accuracy"]["aggregate"]["worst_vector_max_abs_error"], 0.0)

            self.assertEqual(metrics["eda_timeout_seconds"], 60)
            self.assertEqual(metrics["target"]["frequency_mhz"], 100.0)
            self.assertEqual(metrics["target"]["seeds"], [1])
            self.assertIsNone(metrics["target"]["min_fmax_mhz"])
            self.assertIn("--freq 100.0", metrics["commands"]["nextpnr-ecp5"]["1"])
            self.assertIn("--timing-allow-fail", metrics["commands"]["nextpnr-ecp5"]["1"])
            self.assertEqual(metrics["reuse"]["simulation_runs"], 1)
            self.assertEqual(metrics["reuse"]["synthesis_runs"], 1)
            self.assertEqual(metrics["reuse"]["route_runs"], 1)
            self.assertGreater(metrics["LUT"], 0)
            self.assertGreater(metrics["FF"], 0)
            self.assertEqual(metrics["DSP"], 0)
            self.assertGreater(metrics["Fmax"], 0)
            self.assertEqual(metrics["throughput"]["input_melements_per_second"], metrics["Fmax"])
            self.assertEqual(metrics["throughput"]["output_melements_per_second"], metrics["Fmax"])
            self.assertEqual(metrics["throughput"]["burst_elements_per_cycle"], 256 / 257)
            self.assertEqual(
                metrics["throughput"]["burst_melements_per_second"],
                metrics["Fmax"] * 256 / 257,
            )

            expected_sources = {
                "rtl/streaming_rmsnorm_passthrough.sv",
                "tb/tb_streaming_rmsnorm_passthrough.cpp",
                "reference.py",
            }
            self.assertEqual(set(metrics["source_sha256"]), expected_sources)
            for relative_path, expected in metrics["source_sha256"].items():
                self.assertEqual(
                    hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest(),
                    expected,
                )
            self.assertEqual(
                set(metrics["tool_versions"]), {"verilator", "yosys", "nextpnr-ecp5"}
            )
            self.assertFalse((experiment / "obj_dir").exists())
            self.assertFalse(any(experiment.rglob("*.vcd")))
            self.assertFalse(any(experiment.rglob("__pycache__")))

    def test_sub_constraint_route_is_reported_without_relaxing_frequency(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "streaming_rmsnorm_passthrough"
            self.copy_fixture(experiment)
            result = self.run_profile(experiment, frequency=2000.0)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics = json.loads((experiment / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["target"]["frequency_mhz"], 2000.0)
            self.assertLess(metrics["Fmax"], 2000.0)
            self.assertIn("--freq 2000.0", metrics["commands"]["nextpnr-ecp5"]["1"])
            self.assertIn("--timing-allow-fail", metrics["commands"]["nextpnr-ecp5"]["1"])

    def test_explicit_min_fmax_rejects_timing_miss_without_reusing_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "streaming_rmsnorm_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, frequency=2000.0, min_fmax=2000.0)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("below explicit minimum Fmax", result.stderr)
            self.assertFalse(stale.exists())

    def test_deliberately_gapped_stream_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("gap", "valid gaps|valid-cycle")

    def test_deliberately_misaligned_stream_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("misaligned", "misaligned|accuracy")

    def test_dropped_element_control_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("dropped", "records|dropped")

    def test_duplicate_element_control_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("duplicate", "duplicate|element|records")

    def test_reset_not_clearing_control_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("reset", "reset")

    def test_wrong_vector_length_control_fails_without_reusing_stale_metrics(self):
        self.assert_negative_control("vector_length", "vector length|vector-length")

    def assert_negative_control(self, control: str, message: str):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "streaming_rmsnorm_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, negative_control=control)
            self.assertNotEqual(result.returncode, 0)
            self.assertRegex(result.stderr, message)
            self.assertFalse(stale.exists())


if __name__ == "__main__":
    unittest.main()
