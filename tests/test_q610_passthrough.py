import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from tools.profiles import q610_single as q610


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "q610_passthrough"
TOOLS_AVAILABLE = all(
    shutil.which(name) is not None
    for name in ("verilator", "yosys", "nextpnr-ecp5")
)


@unittest.skipUnless(TOOLS_AVAILABLE, "local ECP5 CAD tools are required")
class PassthroughIntegrationTests(unittest.TestCase):
    def run_profile(
        self,
        experiment: Path,
        negative_gap: bool = False,
        frequency: float = 100.0,
        min_fmax: float | None = None,
    ):
        env = os.environ.copy()
        if negative_gap:
            env["Q610_NEGATIVE_CONTROL"] = "gap"
        else:
            env.pop("Q610_NEGATIVE_CONTROL", None)
        command = [
            "bash",
            "-c",
            'source "$1"; shift; exec python "$@"',
            "q610-integration",
            str(ROOT / "tools" / "env.sh"),
            str(q610.PROFILE_PATH),
            str(experiment),
            "--top",
            "q610_passthrough",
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
            timeout=180,
        )

    def copy_fixture(self, destination: Path):
        shutil.copytree(
            FIXTURE,
            destination,
            ignore=shutil.ignore_patterns("metrics.json", "obj_dir", "__pycache__"),
        )

    def test_registered_passthrough_passes_real_exhaustive_ii1_run(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "q610_passthrough"
            self.copy_fixture(experiment)
            started = time.time_ns()
            result = self.run_profile(experiment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics_path = experiment / "metrics.json"
            self.assertGreaterEqual(metrics_path.stat().st_mtime_ns, started)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["profile_name"], "q610_single")
            self.assertEqual(metrics["oracle_sha256"], q610.sha256(q610.PROFILE_PATH))
            self.assertEqual(metrics["input"]["scale"], 1024.0)
            self.assertEqual(metrics["verification"]["accuracy_records"], 65536)
            self.assertEqual(metrics["verification"]["stream_vectors"], 65536)
            self.assertEqual(metrics["verification"]["ii"], 1)
            self.assertEqual(metrics["verification"]["valid_gaps"], 0)
            self.assertTrue(metrics["verification"]["reset_clears_valid_out"])
            self.assertEqual(metrics["active_MSE"], 0)
            self.assertEqual(metrics["full_MSE"], 0)
            self.assertEqual(metrics["active_DWMSE"], 0)
            self.assertEqual(metrics["active_max_abs_error"], 0)
            self.assertEqual(metrics["latency"], 1)
            self.assertGreater(metrics["FF"], 0)
            self.assertGreater(metrics["Fmax"], 0)
            self.assertFalse((experiment / "obj_dir").exists())
            self.assertFalse(any(experiment.rglob("*.vcd")))
            self.assertFalse(any(experiment.rglob("__pycache__")))
            for relative_path, expected in metrics["source_sha256"].items():
                self.assertEqual(
                    hashlib.sha256((experiment / relative_path).read_bytes()).hexdigest(),
                    expected,
                )

    def test_timing_miss_is_reported_without_relaxing_frequency(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "q610_passthrough"
            self.copy_fixture(experiment)
            started = time.time_ns()
            result = self.run_profile(experiment, frequency=1000.0)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics_path = experiment / "metrics.json"
            self.assertGreaterEqual(metrics_path.stat().st_mtime_ns, started)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["target"]["frequency_mhz"], 1000.0)
            self.assertIsNone(metrics["target"]["min_fmax_mhz"])
            self.assertLess(metrics["Fmax"], 1000.0)
            command = metrics["commands"]["nextpnr-ecp5"]
            self.assertIn("--freq 1000.0", command)
            self.assertIn("--timing-allow-fail", command)

    def test_explicit_min_fmax_rejects_timing_miss_without_reusing_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "q610_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(
                experiment, frequency=1000.0, min_fmax=1000.0
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("below explicit minimum Fmax", result.stderr)
            self.assertFalse(stale.exists())

    def test_deliberately_gapped_stream_fails_without_reusing_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "q610_passthrough"
            self.copy_fixture(experiment)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            result = self.run_profile(experiment, negative_gap=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("valid-cycle", result.stderr)
            self.assertFalse(stale.exists())


if __name__ == "__main__":
    unittest.main()
