"""Executable contract for the immutable Track D activation oracle."""

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from tools.profiles import track_d_activation as track_d


ROOT = Path(__file__).resolve().parents[1]
IDENTITY_RTL = (
    ROOT
    / "tests"
    / "fixtures"
    / "track_d_activation_identity"
    / "rtl"
    / "track_d_identity_q610.sv"
)
MODEL_CONFIG = {
    "vocab_size": 32,
    "d_model": 16,
    "n_layers": 2,
    "n_heads": 2,
    "d_ff": 32,
    "seq_len": 8,
    "batch_size": 2,
}


def table_text(outputs):
    lines = []
    for mode in (0, 1):
        for index, output in enumerate(outputs):
            lines.append(f"{mode}\t{index - 32768}\t{int(output)}")
    return "\n".join(lines) + "\n"


def report_text(count=131072, **overrides):
    records = []
    for index in range(count):
        mode = index % 2
        input_value = index // 2 - 32768 if count == 131072 else index // 2 - 2
        records.append([index, mode, input_value, index + 1, input_value ^ mode])
    report = {
        "schema_version": 1,
        "input_count": count,
        "first_accept_cycle": 0,
        "last_accept_cycle": count - 1,
        "input_interval_cycles": 1,
        "input_valid_cycles": list(range(count)),
        "output_count": count,
        "first_output_cycle": 1,
        "last_output_cycle": count,
        "output_interval_cycles": 1,
        "latency_cycles_min": 1,
        "latency_cycles_max": 1,
        "probe_end_cycle": count,
        "valid_cycles": list(range(1, count + 1)),
        "records": records,
        "reset": {
            "active_low": True,
            "synchronous": True,
            "valid_before_assertion": True,
            "valid_out_low_after_assertion": True,
            "valid_out_low_after_release": True,
            "cleared_inflight_valid": True,
        },
    }
    report.update(overrides)
    return json.dumps(report)


def sensitivity_fixture():
    aggregate = {
        "final_hidden_state_cosine_similarity": 0.999,
        "reference_perplexity": 10.0,
        "quantized_perplexity": 10.1,
        "perplexity_delta": 0.1,
        "top1_agreement": 0.98,
        "activation_MSE": 1e-6,
        "activation_MaxAE": 0.001,
        "token_count": 14,
    }
    return {
        "aggregate": aggregate,
        "per_activation": {
            "gelu": dict(aggregate),
            "silu": dict(aggregate),
        },
    }


def worker_report_fixture():
    report = {
        "schema_version": 1,
        "torch_version": "2.15.0",
        "num_threads": 1,
        "deterministic_algorithms": True,
        "model_training": False,
        "weights_sha256": "e" * 64,
        "tokens_sha256": "f" * 64,
        "token_count": 14,
        **sensitivity_fixture(),
    }
    for values in report["per_activation"].values():
        values.update(
            {
                "final_hidden_state_sha256": "a" * 64,
                "reference_final_hidden_state_sha256": "c" * 64,
                "logits_sha256": "b" * 64,
                "reference_logits_sha256": "d" * 64,
                "bitwise_identical": False,
                "final_hidden_state_shape": [2, 7, 16],
                "logits_shape": [2, 7, 32],
            }
        )
    return report


class ProfileContractTests(unittest.TestCase):
    def test_constants_and_owned_harness(self):
        self.assertEqual(track_d.PROFILE_NAME, "track_d_activation")
        self.assertEqual(track_d.INPUT_WIDTH, 16)
        self.assertEqual(track_d.VECTOR_COUNT, 65536)
        self.assertEqual(track_d.TOTAL_VECTORS, 131072)
        self.assertEqual(track_d.FIXED_POINT_SCALE, 1024.0)
        self.assertEqual(track_d.MODE_NAMES, {0: "gelu", 1: "silu"})
        self.assertEqual(track_d.TOOL_TIMEOUT_SECONDS, 60)
        self.assertEqual(
            track_d.IDENTITY_RTL_SHA256,
            "3ffd1c3c5372fc689485e565584bb2b8c4bac981ef5eadb3dcdf45197215c967",
        )
        self.assertEqual(
            track_d.IDENTITY_TABLE_SHA256,
            "697df5e3231fd569f25e5826e4aab08fe4526bb6730a7489aabeb4708e6efe5d",
        )
        self.assertTrue(track_d.EXPORT_HARNESS_PATH.is_file())
        self.assertEqual(
            track_d.sha256(track_d.PROFILE_PATH),
            hashlib.sha256(track_d.PROFILE_PATH.read_bytes()).hexdigest(),
        )

    def test_temporary_wrapper_has_the_exporters_fixed_class_name(self):
        wrapper = track_d.make_track_d_wrapper("unified_gelu_silu_q610")
        self.assertIn("module track_d_activation_top", wrapper)
        self.assertIn("unified_gelu_silu_q610 dut", wrapper)
        self.assertNotIn("track_d_identity_q610", wrapper)
        with self.assertRaises(ValueError):
            track_d.make_track_d_wrapper("not a top")
        with self.assertRaises(ValueError):
            track_d.make_track_d_wrapper("track_d_activation_top")

    def test_cli_requires_explicit_research_inputs_and_thresholds(self):
        parser = track_d.build_parser()
        args = parser.parse_args(
            [
                "--rtl",
                str(IDENTITY_RTL),
                "--top",
                "track_d_identity_q610",
                "--output-metrics",
                "/tmp/track_d_metrics.json",
                "--model-config",
                json.dumps(MODEL_CONFIG),
                "--seeds",
                "11,22,33",
                "--max-activation-mse",
                "0",
                "--max-activation-max-ae",
                "0",
                "--max-perplexity-delta",
                "0",
                "--min-final-hidden-cosine",
                "1",
                "--min-top1-agreement",
                "1",
                "--identity-self-test",
            ]
        )
        self.assertEqual(args.rtl, IDENTITY_RTL)
        self.assertEqual(args.top, "track_d_identity_q610")
        self.assertEqual(args.max_activation_mse, 0.0)
        self.assertEqual(args.min_top1_agreement, 1.0)
        self.assertTrue(args.identity_self_test)
        self.assertEqual(
            args.torch_python,
            ROOT / ".tools" / "track-d-venv" / "bin" / "python",
        )
        help_text = parser.format_help()
        self.assertNotIn("--identity-negative-control", help_text)
        self.assertNotIn("--_worker-request", help_text)

    def test_cli_rejects_missing_explicit_threshold(self):
        with self.assertRaises(SystemExit):
            track_d.build_parser().parse_args(
                [
                    "--rtl",
                    str(IDENTITY_RTL),
                    "--top",
                    "track_d_identity_q610",
                    "--output-metrics",
                    "/tmp/track_d_metrics.json",
                    "--model-config",
                    json.dumps(MODEL_CONFIG),
                    "--seeds",
                    "11,22,33",
                ]
            )

    def test_seeds_are_ordered_unique_and_named(self):
        self.assertEqual(
            track_d.parse_seeds("11,22,33"),
            {"weights": 11, "tokens": 22, "torch": 33},
        )
        for value in ("1,2", "1,2,3,4", "1,1,3", "-1,2,3", "1,2,x"):
            with self.subTest(seeds=value), self.assertRaises(ValueError):
                track_d.parse_seeds(value)

    def test_model_config_is_validated_and_normalized(self):
        expected = dict(MODEL_CONFIG, dropout=0.0, init_std=0.02)
        self.assertEqual(track_d.parse_model_config(json.dumps(MODEL_CONFIG)), expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text(json.dumps(MODEL_CONFIG), encoding="utf-8")
            self.assertEqual(track_d.parse_model_config(path), expected)
        invalid = [
            dict(MODEL_CONFIG, d_model=15),
            dict(MODEL_CONFIG, n_heads=0),
            dict(MODEL_CONFIG, dropout=0.1),
            dict(MODEL_CONFIG, seq_len=1),
            dict(MODEL_CONFIG, extra=True),
        ]
        for config in invalid:
            with self.subTest(config=config), self.assertRaises(ValueError):
                track_d.parse_model_config(json.dumps(config))

    def test_identity_override_is_hash_bound_and_research_reference_is_real(self):
        self.assertTrue(track_d.validate_identity_self_test(IDENTITY_RTL, "track_d_identity_q610", True))
        self.assertEqual(
            track_d.reference_kind(True), "identity_q610_self_test"
        )
        self.assertEqual(
            track_d.reference_kind(False), "builtin_fp32_activation_reference"
        )
        with self.assertRaises(ValueError):
            track_d.validate_identity_self_test(IDENTITY_RTL, "other_top", True)
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory) / "altered.sv"
            altered.write_text(
                IDENTITY_RTL.read_text(encoding="utf-8") + "\n// altered\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256|identity"):
                track_d.validate_identity_self_test(altered, "track_d_identity_q610", True)


class TableAndQuantizationTests(unittest.TestCase):
    def test_parse_exhaustive_ordered_tables_and_hash_exact_codes(self):
        outputs = np.arange(-4, 0, dtype=np.int16)
        parsed = track_d.parse_table_export(table_text(outputs), expected_vectors=4)
        self.assertEqual(set(parsed), {0, 1})
        for mode in (0, 1):
            np.testing.assert_array_equal(parsed[mode], outputs)
            self.assertEqual(
                track_d.table_sha256(parsed[mode]),
                hashlib.sha256(outputs.astype("<i2").tobytes()).hexdigest(),
            )

    def test_parser_rejects_missing_duplicate_reordered_and_invalid_records(self):
        valid = table_text(np.zeros(4, dtype=np.int16)).splitlines()
        cases = {
            "missing": "\n".join(valid[:-1]) + "\n",
            "duplicate": "\n".join(valid + [valid[0]]) + "\n",
            "reordered": "\n".join([valid[1], valid[0], *valid[2:]]) + "\n",
            "bad_mode": "\n".join(["2\t-32768\t0", *valid[1:]]) + "\n",
            "bad_input": "\n".join(["0\t0\t0", *valid[1:]]) + "\n",
            "bad_output": "\n".join(["0\t-32768\t32768", *valid[1:]]) + "\n",
        }
        for name, text in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                track_d.parse_table_export(text, expected_vectors=4)

    def test_export_report_proves_contiguous_ii_one_and_synchronous_reset(self):
        report = track_d.parse_export_report(report_text())
        self.assertEqual(report["input_count"], 131072)
        self.assertEqual(report["latency_cycles_min"], 1)
        self.assertEqual(report["latency_cycles_max"], 1)
        self.assertEqual(report["mode_counts"], {0: 65536, 1: 65536})
        self.assertTrue(report["reset"]["synchronous"])
        cases = [
            (4, {"input_count": 3}, "count"),
            (4, {"last_accept_cycle": 4}, "accept"),
            (4, {"first_output_cycle": 2, "last_output_cycle": 5}, "output"),
            (4, {"latency_cycles_min": 0}, "latency"),
            (4, {"latency_cycles_max": 2}, "latency"),
            (4, {"reset": {"active_low": True, "synchronous": False}}, "reset"),
        ]
        for count, override, message in cases:
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, message):
                track_d.parse_export_report(report_text(count, **override), expected_vectors=count)

    def test_export_report_rejects_gaps_misalignment_and_mode_rejection(self):
        cases = []
        gapped_inputs = json.loads(report_text(4))
        del gapped_inputs["input_valid_cycles"][1]
        cases.append((gapped_inputs, "input-valid|input cycles"))
        gapped_valid = json.loads(report_text(4))
        del gapped_valid["valid_cycles"][1]
        cases.append((gapped_valid, "valid-cycle|valid gaps"))
        misaligned = json.loads(report_text(4))
        misaligned["records"][1][3] = 3
        cases.append((misaligned, "misaligned|latency"))
        wrong_mode = json.loads(report_text(4))
        wrong_mode["records"][1][1] = 2
        cases.append((wrong_mode, "mode"))
        ignored_mode = json.loads(report_text(4))
        ignored_mode["records"][1][1] = 0
        cases.append((ignored_mode, "mode|interleaved|duplicate"))
        for report, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                track_d.parse_export_report(json.dumps(report), expected_vectors=4)

    def test_stream_outputs_must_equal_the_ordered_accuracy_tables(self):
        inputs = np.arange(-2, 0, dtype=np.int16)
        tables = {
            mode: np.bitwise_xor(inputs, np.int16(mode)).astype(np.int16)
            for mode in (0, 1)
        }
        report = track_d.parse_export_report(report_text(4), expected_vectors=4)
        track_d.validate_export_against_tables(tables, report)
        tables[1][1] += 1
        with self.assertRaisesRegex(ValueError, "accuracy/stream|mismatch"):
            track_d.validate_export_against_tables(tables, report)

    def test_q6_10_quantization_uses_round_to_even_and_saturates(self):
        values = torch.tensor(
            [-33.0, -32.0, -0.5 / 1024, 0.5 / 1024, 1.5 / 1024, 32.0, 33.0],
            dtype=torch.float32,
        )
        codes = track_d.quantize_codes(values)
        expected = torch.tensor(
            [-32768, -32768, 0, 0, 2, 32767, 32767], dtype=torch.int16
        )
        torch.testing.assert_close(codes, expected)
        identity = np.arange(-32768, 32768, dtype=np.int16)
        restored = track_d.lookup_table(identity, values)
        torch.testing.assert_close(restored, codes.to(torch.float32) / 1024.0)

    def test_table_lookup_rejects_wrong_shape_or_noninteger_codes(self):
        with self.assertRaises(ValueError):
            track_d.lookup_table(np.zeros(3, dtype=np.int16), torch.zeros(2))
        with self.assertRaises(ValueError):
            track_d.lookup_table(np.zeros(65536, dtype=np.float32), torch.zeros(2))


class MetricAndThresholdTests(unittest.TestCase):
    def test_sensitivity_metrics_match_literal_values(self):
        reference_logits = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
        quantized_logits = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 0.0, 2.0]]])
        targets = torch.tensor([[0, 0]])
        reference_hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        quantized_hidden = torch.tensor([[[1.0, 1.0], [0.0, 1.0]]])
        metrics = track_d.compute_sensitivity_metrics(
            reference_logits,
            quantized_logits,
            targets,
            reference_hidden,
            quantized_hidden,
            [torch.tensor([0.0, 1.0])],
            [torch.tensor([0.0, 0.0])],
        )
        self.assertEqual(metrics["token_count"], 2)
        self.assertAlmostEqual(
            metrics["final_hidden_state_cosine_similarity"], 2.0 / math.sqrt(6.0), places=6
        )
        self.assertAlmostEqual(metrics["top1_agreement"], 0.5, places=7)
        self.assertEqual(metrics["activation_MSE"], 0.5)
        self.assertEqual(metrics["activation_MaxAE"], 1.0)
        self.assertAlmostEqual(
            metrics["reference_perplexity"], math.exp(1.2395447662218846), places=6
        )
        self.assertAlmostEqual(
            metrics["quantized_perplexity"], math.exp(1.2395447662218846), places=6
        )
        self.assertAlmostEqual(metrics["perplexity_delta"], 0.0, places=6)

    def test_thresholds_apply_to_aggregate_and_each_activation(self):
        thresholds = track_d.AcceptanceThresholds(
            max_activation_mse=1e-6,
            max_activation_max_ae=0.001,
            max_perplexity_delta=0.1,
            min_final_hidden_cosine=0.999,
            min_top1_agreement=0.98,
        )
        self.assertEqual(track_d.evaluate_thresholds(sensitivity_fixture(), thresholds), [])
        metrics = sensitivity_fixture()
        metrics["per_activation"]["silu"]["activation_MaxAE"] = 0.002
        failures = track_d.evaluate_thresholds(sensitivity_fixture(), thresholds)
        self.assertEqual(failures, [])
        failures = track_d.evaluate_thresholds(metrics, thresholds)
        self.assertEqual(len(failures), 1)
        self.assertIn("silu.activation_MaxAE", failures[0])

    def test_perplexity_gate_uses_absolute_signed_delta(self):
        metrics = sensitivity_fixture()
        metrics["aggregate"]["perplexity_delta"] = -0.2
        failures = track_d.evaluate_thresholds(
            metrics, track_d.AcceptanceThresholds(1e-6, 0.001, 0.1, 0.999, 0.98)
        )
        self.assertEqual(len(failures), 1)
        self.assertIn("aggregate.perplexity_delta", failures[0])

    def test_aggregate_averages_distinct_matching_fp32_references(self):
        per_activation = sensitivity_fixture()["per_activation"]
        per_activation["silu"].update(
            {
                "reference_perplexity": 12.0,
                "quantized_perplexity": 12.2,
                "perplexity_delta": 0.2,
            }
        )
        aggregate = track_d.aggregate_sensitivity(per_activation)
        self.assertAlmostEqual(aggregate["reference_perplexity"], 11.0)
        self.assertAlmostEqual(aggregate["quantized_perplexity"], 11.15)
        self.assertAlmostEqual(aggregate["perplexity_delta"], 0.15)

    def test_threshold_values_are_finite_and_in_range(self):
        invalid = [
            {"max_activation_mse": -1.0},
            {"max_activation_max_ae": math.nan},
            {"max_perplexity_delta": math.inf},
            {"min_final_hidden_cosine": 1.01},
            {"min_top1_agreement": -0.01},
        ]
        for override in invalid:
            values = {
                "max_activation_mse": 0.0,
                "max_activation_max_ae": 0.0,
                "max_perplexity_delta": 0.0,
                "min_final_hidden_cosine": 1.0,
                "min_top1_agreement": 1.0,
            }
            values.update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                track_d.AcceptanceThresholds(**values)

    def test_perturbed_identity_table_fails_zero_baseline(self):
        identity = np.arange(-32768, 32768, dtype=np.int16)
        perturbed = track_d.perturb_identity_table(identity)
        self.assertFalse(np.array_equal(identity, perturbed))
        reference = torch.from_numpy(identity.astype(np.float32) / 1024.0)
        quantized = track_d.lookup_table(perturbed, reference)
        metrics = track_d.compute_sensitivity_metrics(
            torch.tensor([[[2.0, 0.0]]]),
            torch.tensor([[[2.0, 0.0]]]),
            torch.tensor([[0]]),
            torch.ones(1, 1, 2),
            torch.ones(1, 1, 2),
            [reference],
            [quantized],
        )
        thresholds = track_d.AcceptanceThresholds(0.0, 0.0, 0.0, 1.0, 1.0)
        failures = track_d.evaluate_thresholds(
            {"aggregate": metrics, "per_activation": {"gelu": metrics, "silu": metrics}},
            thresholds,
        )
        self.assertTrue(any("activation_MSE" in failure for failure in failures))
        self.assertTrue(any("activation_MaxAE" in failure for failure in failures))


class WorkerReportTests(unittest.TestCase):
    def test_worker_schema_accepts_finite_consistent_metrics(self):
        report = worker_report_fixture()
        self.assertEqual(track_d.validate_worker_report(report), report)

    def test_worker_schema_rejects_nonfinite_out_of_range_and_inconsistent_hashes(self):
        cases = []
        nonfinite = worker_report_fixture()
        nonfinite["per_activation"]["gelu"]["activation_MSE"] = math.nan
        cases.append((nonfinite, "finite"))
        out_of_range = worker_report_fixture()
        out_of_range["aggregate"]["top1_agreement"] = 1.1
        cases.append((out_of_range, "top1|range"))
        inconsistent = worker_report_fixture()
        inconsistent["per_activation"]["silu"]["bitwise_identical"] = True
        cases.append((inconsistent, "bitwise|hash|cosine|perplexity|top1"))
        aggregate = worker_report_fixture()
        aggregate["aggregate"]["activation_MSE"] = 2e-6
        cases.append((aggregate, "aggregate|consistent"))
        for report, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                track_d.validate_worker_report(report)


class SubprocessAndArtifactTests(unittest.TestCase):
    def test_real_timeout_kills_the_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(track_d.ToolTimeout, "exceeded 0.05s"):
                track_d.run_tool(
                    [sys.executable, "-c", "import time; time.sleep(2)"],
                    Path(directory) / "tool.log",
                    timeout=0.05,
                )

    def test_torch_worker_uses_the_hard_timeout(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            track_d, "run_tool", side_effect=track_d.ToolTimeout("worker exceeded 60s")
        ) as run_tool:
            with self.assertRaisesRegex(track_d.ToolTimeout, "worker exceeded 60s"):
                track_d.run_torch_worker({}, Path(directory))
        self.assertEqual(run_tool.call_args.kwargs["timeout"], 60)

    def test_timeout_kills_process_group_and_raises_distinct_error(self):
        process = mock.Mock()
        process.pid = 4321
        process.wait.side_effect = [subprocess.TimeoutExpired("verilator", 60), 0]
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "tool.log"
            with mock.patch.object(track_d.subprocess, "Popen", return_value=process), mock.patch.object(
                track_d.os, "killpg"
            ) as killpg:
                with self.assertRaisesRegex(track_d.ToolTimeout, "exceeded 60s"):
                    track_d.run_tool(["verilator", "--version"], log_path)
            killpg.assert_called_once_with(4321, track_d.signal.SIGKILL)

    def test_nonzero_tool_exit_propagates_without_raw_log_in_exception(self):
        process = mock.Mock()
        process.pid = 4322
        process.wait.return_value = 7
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "tool.log"
            with mock.patch.object(track_d.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(RuntimeError, "exited 7"):
                    track_d.run_tool(["verilator", "--cc"], log_path)

    def test_stale_metrics_and_table_sidecars_are_removed_together(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            paths = [output, *track_d.table_artifact_paths(output).values()]
            for path in paths:
                path.write_text("stale", encoding="utf-8")
            track_d.remove_stale_metrics(output)
            self.assertTrue(all(not path.exists() for path in paths))

    def test_cli_parse_failure_also_removes_stale_public_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            paths = [output, *track_d.table_artifact_paths(output).values()]
            for path in paths:
                path.write_text("stale", encoding="utf-8")
            argv = [
                "track_d_activation.py",
                "--rtl",
                str(IDENTITY_RTL),
                "--top",
                "track_d_identity_q610",
                "--output-metrics",
                str(output),
                "--model-config",
                json.dumps(MODEL_CONFIG),
                "--seeds",
                "11,22,33",
            ]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    track_d.main()
            self.assertEqual(error.exception.code, 2)
            self.assertTrue(all(not path.exists() for path in paths))

    def test_metrics_write_is_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            track_d.write_metrics(output, {"status": "pass"})
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"status": "pass"})
            self.assertFalse(output.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
