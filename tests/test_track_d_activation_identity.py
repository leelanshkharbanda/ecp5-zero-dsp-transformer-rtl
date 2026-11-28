"""Real Verilator and PyTorch proof for the Track D identity contract."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest

import numpy as np

from tools.profiles import track_d_activation as track_d


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "track_d_activation_identity"
IDENTITY_RTL = FIXTURE / "rtl" / "track_d_identity_q610.sv"
EXP_023_RTL = (
    ROOT
    / "experiments"
    / "exp_023_unified_gelu_silu_q610"
    / "rtl"
    / "unified_gelu_silu_q610.sv"
)
TORCH_PYTHON = ROOT / ".tools" / "track-d-venv" / "bin" / "python"
VERILATOR = ROOT / ".tools" / "oss-cad-suite" / "bin" / "verilator"
MODEL_CONFIG = json.dumps(
    {
        "vocab_size": 32,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 2,
        "d_ff": 32,
        "seq_len": 8,
        "batch_size": 2,
    }
)


def run_bounded(command, cwd=ROOT, env=None):
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=60)
    except subprocess.TimeoutExpired as error:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise subprocess.TimeoutExpired(command, 60, output=error.output, stderr=error.stderr) from error
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


@unittest.skipUnless(
    VERILATOR.is_file() and TORCH_PYTHON.is_file(),
    "local Verilator and Track D PyTorch runtime are required",
)
class TrackDIntegrationTests(unittest.TestCase):
    def run_profile(
        self,
        output: Path,
        rtl: Path = IDENTITY_RTL,
        top: str = "track_d_identity_q610",
        identity: bool = True,
        negative_control: bool = False,
        stale: bool = False,
    ):
        if stale:
            output.write_text('{"status":"pass","stale":true}', encoding="utf-8")
            for path in track_d.table_artifact_paths(output).values():
                path.write_text("stale", encoding="utf-8")
        command = [
            str(TORCH_PYTHON),
            str(track_d.PROFILE_PATH),
            "--rtl",
            str(rtl),
            "--top",
            top,
            "--output-metrics",
            str(output),
            "--model-config",
            MODEL_CONFIG,
            "--seeds",
            "11,22,33",
            "--max-activation-mse",
            "0" if identity else "5e-6",
            "--max-activation-max-ae",
            "0" if identity else "0.005",
            "--max-perplexity-delta",
            "0" if identity else "0.05",
            "--min-final-hidden-cosine",
            "1" if identity else "0.999",
            "--min-top1-agreement",
            "1" if identity else "0.95",
        ]
        if identity:
            command.append("--identity-self-test")
        if negative_control:
            command.append("--identity-negative-control")
        env = os.environ.copy()
        env["PATH"] = str(VERILATOR.parent) + os.pathsep + env.get("PATH", "")
        env["PYTHONNOUSERSITE"] = "1"
        return run_bounded(command, cwd=ROOT, env=env)

    def write_identity_tables(self, directory, perturbed=False):
        identity = np.arange(-32768, 32768, dtype=np.int16)
        tables = {
            name: track_d.perturb_identity_table(identity) if perturbed else identity
            for name in ("gelu", "silu")
        }
        paths = {}
        for name, values in tables.items():
            path = Path(directory) / f"{name}.i2"
            path.write_bytes(values.astype("<i2").tobytes())
            paths[name] = str(path)
        return paths

    def worker_request(self, tables):
        return {
            "model_config": json.loads(MODEL_CONFIG),
            "seeds": {"weights": 11, "tokens": 22, "torch": 33},
            "tables": tables,
            "identity": True,
        }

    def test_worker_is_deterministic_and_identity_outputs_are_bitwise_equal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tables = self.write_identity_tables(root)
            request = self.worker_request(tables)
            first = track_d.run_torch_worker(request, root / "first")
            second = track_d.run_torch_worker(request, root / "second")
            self.assertEqual(first, second)
            track_d.validate_worker_report(first)
            self.assertEqual(first["token_count"], 14)
            for name in ("gelu", "silu"):
                values = first["per_activation"][name]
                self.assertTrue(values["bitwise_identical"])
                self.assertEqual(values["final_hidden_state_sha256"], values["reference_final_hidden_state_sha256"])
                self.assertEqual(values["logits_sha256"], values["reference_logits_sha256"])
                self.assertEqual(values["final_hidden_state_shape"], [2, 7, 16])
                self.assertEqual(values["logits_shape"], [2, 7, 32])
                self.assertEqual(values["final_hidden_state_cosine_similarity"], 1.0)
                self.assertEqual(values["perplexity_delta"], 0.0)
                self.assertEqual(values["top1_agreement"], 1.0)
                self.assertEqual(values["activation_MSE"], 0.0)
                self.assertEqual(values["activation_MaxAE"], 0.0)
            self.assertEqual(
                first["per_activation"]["gelu"]["final_hidden_state_sha256"],
                first["per_activation"]["silu"]["final_hidden_state_sha256"],
            )
            self.assertEqual(
                first["per_activation"]["gelu"]["logits_sha256"],
                first["per_activation"]["silu"]["logits_sha256"],
            )

    def test_table_wide_perturbation_changes_downstream_metrics_and_fails_every_zero_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tables = self.write_identity_tables(root, perturbed=True)
            report = track_d.run_torch_worker(self.worker_request(tables), root / "worker")
            thresholds = track_d.AcceptanceThresholds(0.0, 0.0, 0.0, 1.0, 1.0)
            failures = track_d.evaluate_thresholds(report, thresholds)
            for name in ("gelu", "silu"):
                values = report["per_activation"][name]
                self.assertFalse(values["bitwise_identical"])
                self.assertLess(values["final_hidden_state_cosine_similarity"], 1.0)
                self.assertNotEqual(values["perplexity_delta"], 0.0)
                self.assertLess(values["top1_agreement"], 1.0)
                self.assertGreater(values["activation_MSE"], 0.0)
                self.assertGreater(values["activation_MaxAE"], 0.0)
            for scope in ("aggregate", "gelu", "silu"):
                for metric in (
                    "activation_MSE",
                    "activation_MaxAE",
                    "perplexity_delta",
                    "final_hidden_state_cosine_similarity",
                    "top1_agreement",
                ):
                    self.assertTrue(any(f"{scope}.{metric}" in failure for failure in failures))

    def test_registered_identity_baseline_has_zero_delta(self):
        result = run_bounded(["bash", str(FIXTURE / "run.sh")], cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["status"], "pass")
        self.assertEqual(summary["reference"], "identity_q610_self_test")
        self.assertEqual(summary["sensitivity"]["activation_MSE"], 0.0)
        self.assertEqual(summary["sensitivity"]["activation_MaxAE"], 0.0)
        self.assertEqual(summary["sensitivity"]["perplexity_delta"], 0.0)
        self.assertEqual(summary["sensitivity"]["top1_agreement"], 1.0)
        self.assertEqual(summary["sensitivity"]["final_hidden_state_cosine_similarity"], 1.0)
        self.assertEqual(set(summary["tables"]), {"gelu", "silu"})
        self.assertEqual(
            set(summary["tables"].values()),
            {"697df5e3231fd569f25e5826e4aab08fe4526bb6730a7489aabeb4708e6efe5d"},
        )
        self.assertTrue(summary["bitwise_identical"])
        self.assertFalse(summary["research_use"])
        self.assertFalse((FIXTURE / "metrics.json").exists())
        self.assertFalse((FIXTURE / "obj_dir").exists())

    def test_perturbed_identity_table_fails_without_reusing_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            result = self.run_profile(output, negative_control=True, stale=True)
            self.assertNotEqual(result.returncode, 0)
            for metric in (
                "activation_MSE",
                "activation_MaxAE",
                "perplexity_delta",
                "final_hidden_state_cosine_similarity",
                "top1_agreement",
            ):
                self.assertIn(metric, result.stderr)
            self.assertFalse(output.exists())
            self.assertTrue(all(not path.exists() for path in track_d.table_artifact_paths(output).values()))

    def test_altered_identity_fixture_is_rejected_before_compilation(self):
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory) / "altered.sv"
            altered.write_text(
                IDENTITY_RTL.read_text(encoding="utf-8") + "\n// altered\n",
                encoding="utf-8",
            )
            output = Path(directory) / "metrics.json"
            result = self.run_profile(output, rtl=altered)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("identity", result.stderr.lower())
            self.assertFalse(output.exists())

    def test_missing_rtl_removes_stale_metrics_and_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            result = self.run_profile(
                output,
                rtl=Path(directory) / "missing.sv",
                identity=False,
                stale=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
            self.assertTrue(all(not path.exists() for path in track_d.table_artifact_paths(output).values()))

    @unittest.skipUnless(EXP_023_RTL.is_file(), "verified exp_023 RTL is required")
    def test_exp_023_research_mode_uses_real_fp32_references_and_exact_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            result = self.run_profile(
                output,
                rtl=EXP_023_RTL,
                top="unified_gelu_silu_q610",
                identity=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(metrics["status"], "pass")
            self.assertEqual(metrics["reference"]["kind"], "builtin_fp32_activation_reference")
            self.assertTrue(metrics["reference"]["research_use"])
            self.assertEqual(metrics["oracle_sha256"], track_d.sha256(track_d.PROFILE_PATH))
            self.assertEqual(metrics["exporter_sha256"], track_d.sha256(track_d.EXPORT_HARNESS_PATH))
            self.assertEqual(
                metrics["model_config_sha256"],
                track_d.model_config_sha256(json.loads(MODEL_CONFIG)),
            )
            self.assertEqual(
                metrics["source_sha256"][str(EXP_023_RTL.resolve())],
                hashlib.sha256(EXP_023_RTL.read_bytes()).hexdigest(),
            )
            self.assertEqual(metrics["verification"]["input_count"], 131072)
            self.assertEqual(metrics["verification"]["unique_mode_inputs"], 131072)
            self.assertTrue(metrics["verification"]["accuracy_stream_equal"])
            self.assertEqual(metrics["verification"]["ii"], 1)
            self.assertTrue(metrics["verification"]["back_to_back"])
            self.assertEqual(metrics["verification"]["idle_input_cycles"], 0)
            self.assertTrue(metrics["verification"]["reset_clears_valid_out"])
            self.assertEqual(metrics["token_count"], 14)
            self.assertRegex(metrics["torch_version"], r"^\d+\.\d+\.\d+")
            self.assertNotEqual(metrics["tables"]["gelu"]["sha256"], metrics["tables"]["silu"]["sha256"])
            for name in ("gelu", "silu"):
                table = metrics["tables"][name]
                artifact = output.parent / table["artifact"]
                self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), table["sha256"])
                self.assertEqual(artifact.stat().st_size, 65536 * 2)
            self.assertEqual(metrics["measurement"]["run_count"], 1)
            self.assertIsNone(metrics["measurement"]["spread"])
            self.assertIn("compact", metrics["measurement"]["limiter"])


if __name__ == "__main__":
    unittest.main()
