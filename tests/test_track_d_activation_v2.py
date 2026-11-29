"""Focused contract and negative controls for track_d_activation_v2."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from tools.profiles import track_d_activation_v2 as track_d


ROOT = Path(__file__).resolve().parents[1]
IDENTITY_RTL = ROOT / "tests/fixtures/track_d_activation_identity/rtl/track_d_identity_q610.sv"
FIXTURE_GENERATOR = ROOT / "tests/fixtures/track_d_activation_v2/make_fixture_checkpoint.py"
TORCH_PYTHON = ROOT / ".tools/track-d-venv/bin/python"
TINY_CONFIG = {
    "vocab_size": 16,
    "d_model": 8,
    "n_layers": 1,
    "n_heads": 2,
    "d_ff": 16,
    "seq_len": 4,
    "batch_size": 2,
}
DEFAULT_CONFIG = {
    "vocab_size": 32,
    "d_model": 16,
    "n_layers": 2,
    "n_heads": 2,
    "d_ff": 32,
    "seq_len": 8,
    "batch_size": 2,
}


def sensitivity_fixture():
    values = {
        "final_hidden_state_cosine_similarity": 0.999,
        "reference_perplexity": 10.0,
        "quantized_perplexity": 10.1,
        "perplexity_delta": 0.1,
        "top1_agreement": 0.99,
        "activation_MSE": 1e-6,
        "activation_MaxAE": 0.001,
        "token_count": 6,
        "final_hidden_state_sha256": "a" * 64,
        "reference_final_hidden_state_sha256": "c" * 64,
        "logits_sha256": "b" * 64,
        "reference_logits_sha256": "d" * 64,
        "bitwise_identical": False,
        "final_hidden_state_shape": [2, 3, 8],
        "logits_shape": [2, 3, 16],
        "repeat_hidden_state_sha256": "a" * 64,
        "repeat_logits_sha256": "b" * 64,
        "repeat_inference_identical": True,
        "active_MSE": 1e-6,
        "active_max_abs_error": 0.001,
        "active_DWMSE": 1e-6,
        "dwmse_sigma": 1.5,
        "activation_vectors": 65536,
    }
    return {
        "aggregate": dict(values),
        "per_activation": {"gelu": dict(values), "silu": dict(values)},
    }


def worker_fixture():
    return {
        "schema_version": 2,
        "torch_version": "2.15.0",
        "python_version": "3.14.6",
        "numpy_version": "2.5.4",
        "num_threads": 1,
        "deterministic_algorithms": True,
        "device": "cpu",
        "model_training": False,
        "dropout": 0.0,
        "repeat_inference_identical": True,
        "weights_sha256": "e" * 64,
        "tokens_sha256": "f" * 64,
        "token_count": 6,
        "training": {
            "source_kind": "trained_compact_transformer",
            "optimizer": "Adam",
            "optimizer_steps": 2,
            "retraining_during_quantized_evaluation": False,
            "research_use": False,
            "task_sha256": "1" * 64,
        },
        "checkpoint": {
            "artifact": "checkpoint.pt",
            "sha256": "2" * 64,
            "research_use": False,
            "weights_sha256": "e" * 64,
        },
        **sensitivity_fixture(),
    }


class ContractTests(unittest.TestCase):
    def test_constants_and_fixed_literature_gates(self):
        self.assertEqual(track_d.PROFILE_NAME, "track_d_activation_v2")
        self.assertEqual(track_d.TOTAL_VECTORS, 131072)
        self.assertEqual(track_d.VECTOR_COUNT, 65536)
        self.assertEqual(track_d.TOOL_TIMEOUT_SECONDS, 60)
        self.assertEqual(track_d.DEFAULT_TRAINING_STEPS, 400)
        self.assertEqual(
            track_d.RESEARCH_THRESHOLDS,
            {
                "max_abs_perplexity_delta": 0.15,
                "min_top1_agreement": 0.98,
                "min_final_hidden_cosine": 0.995,
            },
        )
        self.assertEqual(track_d.IDENTITY_THRESHOLDS["min_final_hidden_cosine"], 1.0)

    def test_cli_defaults_to_400_adam_steps_and_has_no_weakenable_gates(self):
        parser = track_d.build_parser()
        args = parser.parse_args(
            [
                "--rtl", str(IDENTITY_RTL),
                "--top", "track_d_identity_q610",
                "--output-metrics", "/tmp/metrics.json",
            ]
        )
        self.assertEqual(args.training_steps, 400)
        self.assertIsNone(args.checkpoint)
        self.assertFalse(args.test_only)
        help_text = parser.format_help()
        for flag in (
            "--max-perplexity-delta", "--min-final-hidden-cosine",
            "--min-top1-agreement", "--max-activation-mse",
        ):
            self.assertNotIn(flag, help_text)
        self.assertNotIn("--identity-negative-control", help_text)

    def test_training_steps_require_research_range_or_explicit_test_only(self):
        self.assertEqual(track_d.validate_training_config(300, None, False), 300)
        self.assertEqual(track_d.validate_training_config(500, None, False), 500)
        self.assertEqual(track_d.validate_training_config(2, None, True), 2)
        for steps, checkpoint, test_only in (
            (299, None, False), (501, None, False), (0, None, False),
            (400, Path("checkpoint.pt"), False), (-1, None, True),
        ):
            with self.subTest(steps=steps, checkpoint=checkpoint), self.assertRaises(ValueError):
                track_d.validate_training_config(steps, checkpoint, test_only)

    def test_checkpoint_path_must_be_an_offline_file_or_supported_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                track_d.validate_checkpoint_source(root / "missing.pt")
            unsupported = root / "hf"
            unsupported.mkdir()
            (unsupported / "config.json").write_text('{"model_type":"unsupported"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint|HuggingFace|model_type"):
                track_d.validate_checkpoint_source(unsupported)
            file = root / "weights.pt"
            file.write_bytes(b"fixture")
            self.assertEqual(track_d.validate_checkpoint_source(file), file.resolve())

    def test_local_gpt2_checkpoint_directory_is_accepted_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"model_type": "gpt2", "vocab_size": 16, "n_embd": 8, "n_layer": 1, "n_head": 2, "n_positions": 64}),
                encoding="utf-8",
            )
            (root / "pytorch_model.bin").write_bytes(b"local weights")
            self.assertEqual(track_d.validate_checkpoint_source(root), root.resolve())
            config = track_d._hf_config(json.loads((root / "config.json").read_text()))
            self.assertEqual(config["d_model"], 8)
            self.assertEqual(config["d_ff"], 32)
            self.assertEqual(config["seq_len"], 32)

    def test_identity_override_remains_hash_bound(self):
        self.assertTrue(track_d.validate_identity_self_test(IDENTITY_RTL, "track_d_identity_q610", True))
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory) / "altered.sv"
            altered.write_text(IDENTITY_RTL.read_text() + "\n// altered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity|SHA-256"):
                track_d.validate_identity_self_test(altered, "track_d_identity_q610", True)


class GateAndReportTests(unittest.TestCase):
    def test_research_gates_apply_to_aggregate_and_each_activation(self):
        self.assertEqual(track_d.evaluate_thresholds(sensitivity_fixture(), identity=False), [])
        cases = [
            ("gelu", "perplexity_delta", -0.16),
            ("silu", "top1_agreement", 0.979),
            ("aggregate", "final_hidden_state_cosine_similarity", 0.994),
        ]
        for scope, metric, value in cases:
            report = sensitivity_fixture()
            target = report["aggregate"] if scope == "aggregate" else report["per_activation"][scope]
            target[metric] = value
            failures = track_d.evaluate_thresholds(report, identity=False)
            self.assertTrue(any(f"{scope}.{metric}" in failure for failure in failures))

    def test_perplexity_gate_is_absolute_and_boundaries_are_inclusive(self):
        report = sensitivity_fixture()
        for values in report["per_activation"].values():
            values["perplexity_delta"] = 0.15
        report["aggregate"]["perplexity_delta"] = 0.15
        self.assertEqual(track_d.evaluate_thresholds(report, identity=False), [])
        report["aggregate"]["perplexity_delta"] = -0.150001
        self.assertEqual(
            track_d.evaluate_thresholds(report, identity=False),
            ["aggregate.perplexity_delta"],
        )

    def test_worker_report_requires_training_checkpoint_and_repeat_evidence(self):
        report = worker_fixture()
        self.assertEqual(track_d.validate_worker_report(report), report)
        mutations = [
            ("num_threads", 2),
            ("model_training", True),
            ("dropout", 0.1),
            ("repeat_inference_identical", False),
        ]
        for key, value in mutations:
            altered = copy.deepcopy(report)
            altered[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                track_d.validate_worker_report(altered)
        altered = copy.deepcopy(report)
        altered["training"]["retraining_during_quantized_evaluation"] = True
        with self.assertRaisesRegex(ValueError, "retraining"):
            track_d.validate_worker_report(altered)
        altered = copy.deepcopy(report)
        del altered["checkpoint"]["sha256"]
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            track_d.validate_worker_report(altered)

    def test_worker_report_rejects_nonfinite_and_inconsistent_aggregate(self):
        report = worker_fixture()
        report["aggregate"]["activation_MSE"] = math.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            track_d.validate_worker_report(report)
        report = worker_fixture()
        report["aggregate"]["activation_MSE"] = 2e-6
        with self.assertRaisesRegex(ValueError, "aggregate"):
            track_d.validate_worker_report(report)

    def test_exhaustive_export_parser_rejects_ignored_mode(self):
        identity = track_d.behavioral.identity_table()
        lines = [
            f"{mode}\t{code}\t{identity[code + 32768]}"
            for mode in (0, 1) for code in range(-32768, 32768)
        ]
        tables = track_d.behavioral.parse_table_export("\n".join(lines) + "\n")
        self.assertEqual(track_d.behavioral.table_sha256(tables[0]), track_d.behavioral.IDENTITY_TABLE_SHA256)
        lines[65536] = lines[0]
        with self.assertRaisesRegex(ValueError, "mode|reordered|duplicate"):
            track_d.behavioral.parse_table_export("\n".join(lines) + "\n")


class ArtifactTests(unittest.TestCase):
    def test_fail_diagnostics_keep_exact_metrics_checkpoint_and_table_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "metrics.checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            report = worker_fixture()
            report["checkpoint"]["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            report["aggregate"]["final_hidden_state_cosine_similarity"] = 0.994
            for values in report["per_activation"].values():
                values["final_hidden_state_cosine_similarity"] = 0.994
            metrics = {
                "schema_version": 2,
                "profile_name": track_d.PROFILE_NAME,
                "oracle_sha256": track_d.sha256(track_d.PROFILE_PATH),
                "status": "pass",
                "model_config": track_d.parse_model_config(TINY_CONFIG),
                "model_config_sha256": track_d.model_config_sha256(TINY_CONFIG),
                "seeds": {"weights": 11, "tokens": 22, "torch": 33},
                "tables": {
                    "gelu": {"sha256": "3" * 64},
                    "silu": {"sha256": "4" * 64},
                },
                "sensitivity": report,
                "checkpoint": report["checkpoint"],
                "verification": {"input_count": 131072, "ii": 1},
            }
            args = argparse.Namespace(identity_self_test=False)
            (root / "metrics.json").write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cosine"):
                track_d.finalize_result(root / "metrics.json", metrics, args)
            diagnostics = json.loads((root / "diagnostics.json").read_text())
            self.assertEqual(diagnostics["status"], "fail")
            self.assertIn("aggregate.final_hidden_state_cosine_similarity", diagnostics["failed_gates"])
            self.assertEqual(diagnostics["sensitivity"]["aggregate"]["final_hidden_state_cosine_similarity"], 0.994)
            self.assertEqual(diagnostics["checkpoint"]["sha256"], report["checkpoint"]["sha256"])
            self.assertEqual(diagnostics["tables"]["gelu"]["sha256"], "3" * 64)
            self.assertTrue(checkpoint.exists())
            self.assertFalse((root / "metrics.json").exists())
            self.assertFalse(track_d.table_artifact_paths(root / "metrics.json")["gelu"].exists())

    def test_checkpoint_input_cannot_alias_output_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "metrics.json"
            checkpoint = track_d.checkpoint_path(output)
            checkpoint.write_bytes(b"input checkpoint")
            args = argparse.Namespace(
                output_metrics=output,
                checkpoint=checkpoint,
                model_config=json.dumps(TINY_CONFIG),
                seeds="11,22,33",
            )
            with self.assertRaisesRegex(ValueError, "alias"):
                track_d.measure(args)
            self.assertEqual(checkpoint.read_bytes(), b"input checkpoint")
            self.assertEqual(json.loads(track_d.diagnostics_path(output).read_text())["status"], "fail")
            self.assertFalse(output.exists())

    def test_stale_public_artifacts_are_removed_together(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            paths = [
                output,
                output.with_suffix(".checkpoint.pt"),
                output.with_name("diagnostics.json"),
                *track_d.table_artifact_paths(output).values(),
            ]
            for path in paths:
                path.write_bytes(b"stale")
            track_d.remove_stale_artifacts(output)
            self.assertTrue(all(not path.exists() for path in paths))

    def test_json_and_checkpoint_publication_are_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            track_d.write_json_atomic(output, {"status": "pass"})
            self.assertEqual(json.loads(output.read_text())["status"], "pass")
            self.assertFalse(output.with_suffix(".json.tmp").exists())
            with mock.patch.object(Path, "replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    track_d.write_json_atomic(output, {"status": "fail"})
            self.assertEqual(json.loads(output.read_text())["status"], "pass")
            self.assertFalse(output.with_suffix(".json.tmp").exists())
            checkpoint = output.with_suffix(".checkpoint.pt")
            track_d.write_bytes_atomic(checkpoint, b"checkpoint")
            self.assertEqual(checkpoint.read_bytes(), b"checkpoint")
            self.assertFalse(checkpoint.with_suffix(".pt.tmp").exists())

    def test_real_timeout_kills_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            started = time.monotonic()
            with self.assertRaisesRegex(track_d.ToolTimeout, "0.05s"):
                track_d.run_tool(
                    [sys.executable, "-c", "import time; time.sleep(2)"],
                    Path(directory) / "timeout.log",
                    timeout=0.05,
                )
            self.assertLess(time.monotonic() - started, 2.0)

    def test_torch_worker_uses_hard_60_second_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(track_d, "run_tool", side_effect=track_d.ToolTimeout("worker exceeded 60s")) as run:
                with self.assertRaisesRegex(track_d.ToolTimeout, "60s"):
                    track_d.run_torch_worker({}, Path(directory))
            self.assertEqual(run.call_args.kwargs["timeout"], 60)


@unittest.skipUnless(TORCH_PYTHON.is_file(), "local Track D Torch runtime is required")
class TinyTrainingTests(unittest.TestCase):
    def request(self, root, checkpoint=None, identity=True):
        identity_table = np.arange(-32768, 32768, dtype=np.int16)
        tables = {}
        for name in ("gelu", "silu"):
            path = root / f"{name}.i2"
            path.write_bytes(identity_table.astype("<i2").tobytes())
            tables[name] = str(path)
        return {
            "model_config": TINY_CONFIG,
            "seeds": {"weights": 11, "tokens": 22, "torch": 33},
            "tables": tables,
            "identity": identity,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "checkpoint_output": str(root / "checkpoint.pt"),
            "training_steps": 0 if identity or checkpoint else 2,
            "test_only": True,
        }

    def test_tiny_training_saves_checkpoint_and_never_retrains_during_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = track_d.run_torch_worker(self.request(root, identity=False), root / "worker")
            track_d.validate_worker_report(report)
            checkpoint = root / "checkpoint.pt"
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(report["checkpoint"]["sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            self.assertEqual(report["training"]["optimizer"], "Adam")
            self.assertEqual(report["training"]["optimizer_steps"], 2)
            self.assertFalse(report["training"]["retraining_during_quantized_evaluation"])
            self.assertFalse(report["checkpoint"]["research_use"])
            self.assertEqual(report["num_threads"], 1)
            self.assertEqual(report["device"], "cpu")
            self.assertTrue(report["deterministic_algorithms"])
            self.assertFalse(report["model_training"])
            for values in report["per_activation"].values():
                self.assertTrue(values["repeat_inference_identical"])
                self.assertEqual(values["repeat_hidden_state_sha256"], values["final_hidden_state_sha256"])
                self.assertEqual(values["repeat_logits_sha256"], values["logits_sha256"])

    @unittest.skipIf(torch is None, "Torch is required to inspect the fixture checkpoint")
    def test_raw_compatible_torch_state_dict_is_an_offline_pretrained_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = track_d.run_torch_worker(self.request(root, identity=False), root / "first")
            payload = torch.load(root / "checkpoint.pt", map_location="cpu", weights_only=True)
            raw = root / "raw-state.pt"
            torch.save(payload["state_dict"], raw)
            report = track_d.run_torch_worker(
                self.request(root, checkpoint=raw, identity=False), root / "raw-worker"
            )
            self.assertEqual(report["training"]["source_kind"], "pretrained_torch_checkpoint")
            self.assertEqual(report["training"]["optimizer_steps"], 0)
            self.assertEqual(report["weights_sha256"], first["weights_sha256"])
            self.assertEqual(report["aggregate"], first["aggregate"])

    def test_saved_checkpoint_reload_is_deterministic_and_performs_no_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = track_d.run_torch_worker(self.request(root, identity=False), root / "first")
            checkpoint = root / "checkpoint.pt"
            second = track_d.run_torch_worker(
                self.request(root, checkpoint=checkpoint, identity=False), root / "second"
            )
            self.assertEqual(first["aggregate"], second["aggregate"])
            self.assertEqual(first["per_activation"], second["per_activation"])
            self.assertEqual(first["training"]["optimizer_steps"], 2)
            self.assertEqual(second["training"]["optimizer_steps"], 0)
            self.assertEqual(second["training"]["source_kind"], "pretrained_torch_checkpoint")
            self.assertEqual(first["weights_sha256"], second["weights_sha256"])

    def test_invalid_checkpoint_and_training_configuration_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalid = root / "invalid.pt"
            invalid.write_bytes(b"not a torch checkpoint")
            request = self.request(root, checkpoint=invalid, identity=False)
            with self.assertRaisesRegex(RuntimeError, "Torch worker failed"):
                track_d.run_torch_worker(request, root / "invalid-worker")
            request = self.request(root, identity=False)
            request["training_steps"] = 299
            request["test_only"] = False
            with self.assertRaisesRegex(ValueError, "300"):
                track_d.run_torch_worker(request, root / "invalid-training")

    def test_identity_tables_are_bitwise_and_negative_control_changes_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = track_d.run_torch_worker(self.request(root, identity=True), root / "identity")
            for values in identity["per_activation"].values():
                self.assertTrue(values["bitwise_identical"])
                self.assertEqual(values["activation_MSE"], 0.0)
                self.assertEqual(values["activation_MaxAE"], 0.0)
                self.assertEqual(values["perplexity_delta"], 0.0)
                self.assertEqual(values["top1_agreement"], 1.0)
                self.assertEqual(values["final_hidden_state_cosine_similarity"], 1.0)
            request = self.request(root, identity=True)
            for name in ("gelu", "silu"):
                path = Path(request["tables"][name])
                values = track_d.behavioral.perturb_identity_table(np.fromfile(path, dtype="<i2"))
                path.write_bytes(values.astype("<i2").tobytes())
            perturbed = track_d.run_torch_worker(request, root / "perturbed")
            failures = track_d.evaluate_thresholds(perturbed, identity=True)
            for scope in ("aggregate", "gelu", "silu"):
                for metric in (
                    "activation_MSE", "activation_MaxAE", "perplexity_delta",
                    "final_hidden_state_cosine_similarity", "top1_agreement",
                ):
                    self.assertTrue(any(f"{scope}.{metric}" in failure for failure in failures))


@unittest.skipUnless(shutil.which("verilator") and TORCH_PYTHON.is_file(), "local Verilator and Torch are required")
class RealExportTests(unittest.TestCase):
    def args(self, output, **overrides):
        values = dict(
            rtl=IDENTITY_RTL,
            top="track_d_identity_q610",
            output_metrics=output,
            model_config=json.dumps(TINY_CONFIG),
            seeds="11,22,33",
            checkpoint=None,
            training_steps=2,
            test_only=True,
            identity_self_test=True,
            identity_negative_control=False,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_real_identity_export_publishes_metrics_diagnostics_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            metrics = track_d.measure(self.args(output))
            self.assertEqual(metrics["status"], "pass")
            self.assertFalse(metrics["reference"]["research_use"])
            self.assertEqual(metrics["verification"]["input_count"], 131072)
            self.assertEqual(metrics["checkpoint"]["sha256"], hashlib.sha256(output.with_suffix(".checkpoint.pt").read_bytes()).hexdigest())
            self.assertEqual(json.loads(output.with_name("diagnostics.json").read_text())["status"], "pass")
            self.assertFalse(output.with_suffix(".checkpoint.pt.tmp").exists())

    def test_real_perturbed_identity_fails_without_metrics_or_tables_but_keeps_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            output.write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "failed gates"):
                track_d.measure(self.args(output, identity_negative_control=True))
            diagnostics = json.loads(output.with_name("diagnostics.json").read_text())
            self.assertEqual(diagnostics["status"], "fail")
            self.assertTrue(diagnostics["failed_gates"])
            self.assertIn("sensitivity", diagnostics)
            self.assertIn("aggregate", diagnostics["sensitivity"])
            self.assertEqual(diagnostics["tables"]["gelu"]["input_count"], 65536)
            self.assertTrue(output.with_suffix(".checkpoint.pt").exists())
            self.assertFalse(output.exists())
            self.assertTrue(all(not path.exists() for path in track_d.table_artifact_paths(output).values()))

    def test_invalid_checkpoint_writes_diagnostics_and_removes_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "metrics.json"
            output.write_text("stale", encoding="utf-8")
            invalid = root / "invalid.pt"
            invalid.write_bytes(b"invalid")
            with self.assertRaises(RuntimeError):
                track_d.measure(self.args(output, checkpoint=invalid, training_steps=0))
            diagnostics = json.loads(output.with_name("diagnostics.json").read_text())
            self.assertEqual(diagnostics["status"], "fail")
            self.assertEqual(diagnostics["failed_gates"], ["execution"])
            self.assertEqual(diagnostics["tables"]["gelu"]["input_count"], 65536)
            self.assertTrue(diagnostics["verification"]["accuracy_stream_equal"])
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
