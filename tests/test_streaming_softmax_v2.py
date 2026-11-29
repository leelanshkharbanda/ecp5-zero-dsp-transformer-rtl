"""Focused contract and negative controls for streaming_softmax_v2."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from tools.profiles import streaming_softmax_v2 as softmax_v2


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "tests/fixtures/streaming_softmax_v2/model.py"
PERTURBED_MODEL = ROOT / "tests/fixtures/streaming_softmax_v2/model_perturbed.py"
V1_FIXTURE = ROOT / "tests/fixtures/streaming_softmax_uniform"
V1_REFERENCE = V1_FIXTURE / "reference.py"


RESCUE_JSD_LIMIT = 0.08
RESCUE_MAX_PROBABILITY_ERROR = 0.05
RESCUE_PROBABILITY_MSE_LIMIT = 5e-5


def model_args(directory, model=MODEL, **overrides):
    values = dict(
        experiment=directory,
        top=None,
        rtl=None,
        model_check=model,
        model_output=directory / "model_check.json",
        max_js_divergence=RESCUE_JSD_LIMIT,
        max_tv_distance=None,
        max_probability_error=RESCUE_MAX_PROBABILITY_ERROR,
        max_probability_mse=RESCUE_PROBABILITY_MSE_LIMIT,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def uniform_row(index, length):
    return softmax_v2.behavioral.RowVector(
        index=index,
        length=length,
        regime="normal",
        seed=index + 1,
        logits=(0,) * length,
    )


def rounded_softmax_outputs(rows):
    outputs = []
    for row in rows:
        expected = softmax_v2.behavioral.stable_softmax(
            np.asarray(row.logits, dtype=np.float64)
            / softmax_v2.behavioral.FIXED_POINT_SCALE
        )
        outputs.append(
            np.clip(
                np.rint(expected * softmax_v2.behavioral.PROBABILITY_MAX_CODE),
                0,
                softmax_v2.behavioral.PROBABILITY_MAX_CODE,
            ).astype(np.int64)
        )
    return np.concatenate(outputs)


class QuantizationFloorTests(unittest.TestCase):
    def test_exact_rounded_q88_passes_rescue_gates_with_headroom(self):
        rows = softmax_v2.behavioral.generate_vectors()
        metrics = softmax_v2.compute_probability_metrics(rounded_softmax_outputs(rows), rows)
        args = argparse.Namespace(
            max_js_divergence=RESCUE_JSD_LIMIT,
            max_tv_distance=None,
            max_probability_error=RESCUE_MAX_PROBABILITY_ERROR,
            max_probability_mse=RESCUE_PROBABILITY_MSE_LIMIT,
        )
        self.assertEqual(softmax_v2.accuracy_failures(metrics, args), [])

        by_length = metrics["per_length"]
        self.assertAlmostEqual(by_length["64"]["JSD"], 0.0066, delta=5e-5)
        self.assertAlmostEqual(by_length["256"]["JSD"], 0.0462, delta=5e-5)
        self.assertEqual(metrics["per_row"][0]["zero_probability_count"], 15)
        self.assertEqual(metrics["per_row"][3]["zero_probability_count"], 157)
        self.assertEqual(by_length["64"]["zero_probability_count"], 78)
        self.assertEqual(by_length["256"]["zero_probability_count"], 412)
        self.assertEqual(metrics["per_row"][0]["raw_probability_mass"], 254.0 / 256.0)
        self.assertEqual(metrics["per_row"][3]["raw_probability_mass"], 236.0 / 256.0)
        self.assertEqual(by_length["64"]["raw_probability_mass"], 766.0 / 256.0)
        self.assertEqual(by_length["256"]["raw_probability_mass"], 748.0 / 256.0)
        self.assertEqual(metrics["aggregate"]["raw_probability_mass"], 1514.0 / 256.0)
        self.assertAlmostEqual(metrics["per_row"][0]["KL_divergence"], 0.32231133836335857, places=15)
        self.assertAlmostEqual(metrics["per_row"][3]["KL_divergence"], 2.342206142020639, places=15)
        self.assertAlmostEqual(by_length["64"]["KL_divergence"], 0.322, delta=1e-3)
        self.assertAlmostEqual(by_length["256"]["KL_divergence"], 2.342, delta=1e-3)

        aggregate = metrics["aggregate"]
        self.assertAlmostEqual(aggregate["JSD"], 0.05278391128521495, places=15)
        self.assertAlmostEqual(aggregate["TV_distance"], 0.16520695736612256, places=15)
        self.assertAlmostEqual(aggregate["KL_divergence"], 2.6645352387347274, places=15)
        self.assertAlmostEqual(aggregate["max_probability_error"], 0.007964806111684333, places=15)
        self.assertAlmostEqual(aggregate["probability_MSE"], 5.67517180578096e-07, places=15)
        self.assertAlmostEqual(
            RESCUE_JSD_LIMIT - aggregate["JSD"], 0.02721608871478505, places=15
        )
        self.assertAlmostEqual(
            RESCUE_MAX_PROBABILITY_ERROR - aggregate["max_probability_error"],
            0.04203519388831567,
            places=15,
        )
        self.assertAlmostEqual(
            RESCUE_PROBABILITY_MSE_LIMIT - aggregate["probability_MSE"],
            4.9432482819421905e-05,
            places=15,
        )

        groups = [*metrics["per_row"], *by_length.values(), aggregate]
        for measured in groups:
            self.assertTrue(math.isfinite(measured["JSD"]))
            self.assertGreaterEqual(measured["JSD"], 0.0)
            self.assertTrue(math.isfinite(measured["TV_distance"]))
            self.assertGreaterEqual(measured["TV_distance"], 0.0)
            self.assertEqual(measured["kl_role"], "diagnostic_only")
            self.assertIn("raw_probability_mass", measured)
            self.assertIn("max_abs_raw_probability_mass_error", measured)
            self.assertIs(measured["normalized"], True)
            self.assertLessEqual(measured["max_abs_probability_sum_error"], 1e-15)
        for measured in metrics["per_row"]:
            self.assertAlmostEqual(measured["probability_sum"], 1.0, places=15)
            self.assertLessEqual(measured["TV_distance"], 1.0)

    def test_jsd_and_tv_gate_limits_must_be_finite_and_nonnegative(self):
        for name in ("max_js_divergence", "max_tv_distance"):
            for value in (-0.01, float("inf"), float("nan"), True):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        softmax_v2.validate_gate_args(argparse.Namespace(**{name: value}))

    def test_legacy_kl_limit_cannot_reject_exact_rounded_floor(self):
        rows = softmax_v2.behavioral.generate_vectors()
        metrics = softmax_v2.compute_probability_metrics(rounded_softmax_outputs(rows), rows)
        args = argparse.Namespace(
            max_js_divergence=RESCUE_JSD_LIMIT,
            max_tv_distance=None,
            max_probability_error=RESCUE_MAX_PROBABILITY_ERROR,
            max_probability_mse=RESCUE_PROBABILITY_MSE_LIMIT,
            max_kl_divergence=0.05,
        )
        self.assertGreater(metrics["aggregate"]["KL_divergence"], 0.05)
        self.assertEqual(softmax_v2.accuracy_failures(metrics, args), [])

    def test_perturbed_distribution_fails_jsd_and_tv(self):
        row = uniform_row(0, 4)
        metrics = softmax_v2.compute_probability_metrics(
            np.asarray([256, 0, 0, 0], dtype=np.int64), (row,)
        )
        measured = metrics["aggregate"]
        self.assertAlmostEqual(measured["JSD"], 0.3803956658485779, places=15)
        self.assertAlmostEqual(measured["TV_distance"], 0.75, places=15)
        args = argparse.Namespace(
            max_js_divergence=RESCUE_JSD_LIMIT,
            max_tv_distance=0.0,
            max_probability_error=RESCUE_MAX_PROBABILITY_ERROR,
            max_probability_mse=RESCUE_PROBABILITY_MSE_LIMIT,
        )
        failures = softmax_v2.accuracy_failures(metrics, args)
        for scope in ("aggregate", "length_4"):
            self.assertIn(f"accuracy.{scope}.JSD", failures)
            self.assertIn(f"accuracy.{scope}.TV_distance", failures)

    def test_zero_mass_floor_control_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "row 0.*zero.*code mass"):
            softmax_v2.compute_probability_metrics(
                np.asarray([0, 0, 0, 0], dtype=np.int64), (uniform_row(0, 4),)
            )

    def test_legacy_kl_cli_gate_is_removed(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            softmax_v2.build_parser().parse_args(["--max-kl-divergence", "0.05"])


class ProbabilityNormalizationTests(unittest.TestCase):
    def test_overnormalized_valid_codes_use_a_normalized_distribution(self):
        row = uniform_row(0, 2)
        metrics = softmax_v2.compute_probability_metrics(
            np.asarray([256, 128], dtype=np.int64), (row,)
        )
        measured = metrics["per_row"][0]
        self.assertEqual(measured["raw_code_sum"], 384)
        self.assertEqual(measured["raw_probability_mass"], 1.5)
        self.assertEqual(measured["max_abs_raw_probability_mass_error"], 0.5)
        self.assertIs(measured["normalized"], True)
        self.assertEqual(measured["normalization_factor"], 2.0 / 3.0)
        self.assertEqual(measured["probability_sum"], 1.0)
        self.assertEqual(measured["max_abs_probability_sum_error"], 0.0)
        self.assertAlmostEqual(measured["KL_divergence"], 0.05889151782819174, places=15)
        self.assertAlmostEqual(measured["JSD"], 0.014362591564146779, places=15)
        self.assertAlmostEqual(measured["TV_distance"], 1.0 / 6.0, places=15)
        self.assertAlmostEqual(measured["max_probability_error"], 1.0 / 6.0, places=15)
        self.assertAlmostEqual(measured["probability_MSE"], 1.0 / 36.0, places=15)
        for group in (measured, metrics["per_length"]["2"], metrics["aggregate"]):
            self.assertTrue(math.isfinite(group["KL_divergence"]))
            self.assertGreaterEqual(group["KL_divergence"], 0.0)
            self.assertTrue(math.isfinite(group["JSD"]))
            self.assertGreaterEqual(group["JSD"], 0.0)
            self.assertTrue(math.isfinite(group["TV_distance"]))
            self.assertGreaterEqual(group["TV_distance"], 0.0)
            self.assertEqual(group["kl_role"], "diagnostic_only")

    def test_overnormalized_negative_control_exposes_legacy_negative_kl(self):
        row = uniform_row(0, 2)
        outputs = np.asarray([256, 128], dtype=np.int64)
        legacy = softmax_v2.behavioral.compute_probability_metrics(outputs, (row,))
        self.assertAlmostEqual(
            legacy["per_row"][0]["KL_divergence"], -0.34657359027997264, places=15
        )
        self.assertEqual(legacy["per_row"][0]["probability_sum"], 1.5)
        corrected = softmax_v2.compute_probability_metrics(outputs, (row,))
        self.assertAlmostEqual(
            corrected["per_row"][0]["KL_divergence"], 0.05889151782819174, places=15
        )

    def test_zero_mass_row_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "row 0.*zero.*code mass"):
            softmax_v2.compute_probability_metrics(
                np.asarray([0, 0], dtype=np.int64), (uniform_row(0, 2),)
            )

    def test_invalid_codes_fail_before_normalization(self):
        for outputs in (
            np.asarray([-1, 384], dtype=np.int64),
            np.asarray([257, 0], dtype=np.int64),
            np.asarray([1.5, 2.5], dtype=np.float64),
        ):
            with self.subTest(outputs=outputs.tolist()), self.assertRaises(ValueError):
                softmax_v2.compute_probability_metrics(outputs, (uniform_row(0, 2),))

    def test_literal_normalized_row_and_aggregates(self):
        rows = (uniform_row(0, 2), uniform_row(1, 2), uniform_row(2, 4))
        outputs = np.asarray([1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)
        metrics = softmax_v2.compute_probability_metrics(outputs, rows)
        for measured in metrics["per_row"]:
            self.assertEqual(measured["raw_code_sum"], measured["row_length"])
            self.assertEqual(measured["raw_probability_mass"], measured["row_length"] / 256.0)
            self.assertEqual(measured["normalization_factor"], 256.0 / measured["row_length"])
            self.assertIs(measured["normalized"], True)
            self.assertEqual(measured["probability_sum"], 1.0)
            self.assertEqual(measured["KL_divergence"], 0.0)
            self.assertEqual(measured["JSD"], 0.0)
            self.assertEqual(measured["TV_distance"], 0.0)
            self.assertEqual(measured["max_probability_error"], 0.0)
            self.assertEqual(measured["probability_MSE"], 0.0)
        self.assertEqual(metrics["aggregate"]["raw_code_sum"], 8)
        self.assertEqual(metrics["aggregate"]["raw_probability_mass"], 8.0 / 256.0)
        self.assertEqual(metrics["aggregate"]["max_abs_raw_probability_mass_error"], 0.9921875)
        self.assertEqual(metrics["aggregate"]["probability_sum"], 3.0)
        self.assertEqual(metrics["aggregate"]["KL_divergence"], 0.0)
        self.assertEqual(metrics["per_length"]["2"]["raw_code_sum"], 4)
        self.assertEqual(metrics["per_length"]["4"]["raw_code_sum"], 4)

    def test_aggregates_sum_jsd_tv_and_diagnostic_kl_from_normalized_rows(self):
        rows = (uniform_row(0, 2), uniform_row(1, 2), uniform_row(2, 4))
        outputs = np.asarray([256, 128, 128, 128, 256, 256, 0, 0], dtype=np.int64)
        metrics = softmax_v2.compute_probability_metrics(outputs, rows)
        length_two = metrics["per_length"]["2"]
        length_four = metrics["per_length"]["4"]
        aggregate = metrics["aggregate"]
        self.assertAlmostEqual(length_two["KL_divergence"], 0.05889151782819174, places=15)
        self.assertAlmostEqual(length_four["KL_divergence"], 12.775789787124356, places=15)
        self.assertAlmostEqual(aggregate["KL_divergence"], 12.834681304952548, places=15)
        self.assertAlmostEqual(length_two["JSD"], 0.014362591564146779, places=15)
        self.assertAlmostEqual(length_four["JSD"], 0.21576155433883565, places=15)
        self.assertAlmostEqual(aggregate["JSD"], 0.23012414590298243, places=15)
        self.assertAlmostEqual(length_two["TV_distance"], 1.0 / 6.0, places=15)
        self.assertEqual(length_four["TV_distance"], 0.5)
        self.assertAlmostEqual(aggregate["TV_distance"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(length_two["probability_MSE"], 1.0 / 72.0, places=15)
        self.assertEqual(length_four["probability_MSE"], 0.0625)
        self.assertAlmostEqual(aggregate["probability_MSE"], 11.0 / 288.0, places=15)
        self.assertEqual(aggregate["max_probability_error"], 0.25)
        self.assertEqual(aggregate["raw_code_sum"], 1152)
        self.assertEqual(aggregate["raw_probability_mass"], 4.5)
        self.assertEqual(aggregate["max_abs_raw_probability_mass_error"], 1.0)
        self.assertEqual(aggregate["probability_sum"], 3.0)


class ResourceAndGateTests(unittest.TestCase):
    def test_dp16kd_is_counted_from_final_yosys_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "yosys.log"
            log.write_text(
                "=== early ===\n99 LUT4\n9 DP16KD\n"
                "4. Printing statistics.\n=== final ===\n"
                "5 LUT4\n7 TRELLIS_COMB\n4 TRELLIS_FF\n1 MULT18X18D\n2 DP16KD\n",
                encoding="utf-8",
            )
            self.assertEqual(
                softmax_v2.parse_yosys_resources(log),
                {"LUT": 12, "FF": 4, "DSP": 1, "EBR": 2},
            )

    def test_absent_dp16kd_is_zero_not_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "yosys.log"
            log.write_text("=== final ===\n3 LUT4\n2 TRELLIS_FF\n", encoding="utf-8")
            self.assertEqual(
                softmax_v2.parse_yosys_resources(log),
                {"LUT": 3, "FF": 2, "DSP": 0, "EBR": 0},
            )

    def test_all_resource_latency_and_accuracy_gates_report_exact_values(self):
        metrics = {
            "LUT": 321,
            "FF": 201,
            "DSP": 1,
            "EBR": 2,
            "latency": 65,
            "timing": {"results": [{"seed": 1, "Fmax": 42.5}]},
            "accuracy": {
                "aggregate": {
                    "JSD": 0.2,
                    "TV_distance": 0.3,
                    "KL_divergence": 10.0,
                    "max_probability_error": 0.03,
                    "probability_MSE": 0.002,
                },
                "per_length": {
                    "64": {
                        "JSD": 0.01,
                        "TV_distance": 0.02,
                        "KL_divergence": 10.0,
                        "max_probability_error": 0.01,
                        "probability_MSE": 0.001,
                    },
                    "256": {
                        "JSD": 0.01,
                        "TV_distance": 0.02,
                        "KL_divergence": 10.0,
                        "max_probability_error": 0.01,
                        "probability_MSE": 0.001,
                    },
                },
            },
        }
        args = argparse.Namespace(
            max_lut=320,
            max_ff=200,
            max_ebr=1,
            max_dsp=0,
            max_latency=64,
            min_fmax=None,
            max_js_divergence=0.1,
            max_tv_distance=0.1,
            max_probability_error=0.01,
            max_probability_mse=0.001,
        )
        failures, results = softmax_v2.evaluate_gates(metrics, args)
        self.assertEqual(
            failures,
            [
                "accuracy.aggregate.JSD",
                "accuracy.aggregate.TV_distance",
                "accuracy.aggregate.max_probability_error",
                "accuracy.aggregate.probability_MSE",
                "resources.LUT",
                "resources.FF",
                "resources.DSP",
                "resources.EBR",
                "latency.max_cycles",
            ],
        )
        by_name = {row["gate"]: row for row in results}
        self.assertEqual(by_name["resources.EBR"]["measured"], 2)
        self.assertEqual(by_name["resources.EBR"]["limit"], 1)
        self.assertEqual(by_name["latency.max_cycles"]["measured"], 65)

    def test_explicit_fmax_gate_rejects_nonpositive_limit(self):
        args = argparse.Namespace(min_fmax=0.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            softmax_v2.validate_gate_args(args)

    def test_explicit_fmax_gate_uses_every_seed(self):
        metrics = {
            "LUT": 1,
            "FF": 1,
            "DSP": 0,
            "EBR": 0,
            "latency": 1,
            "timing": {"results": [{"seed": 1, "Fmax": 101.0}, {"seed": 2, "Fmax": 99.0}]},
            "accuracy": {
                "aggregate": {"JSD": 0.0, "TV_distance": 0.0, "KL_divergence": 10.0, "max_probability_error": 0.0, "probability_MSE": 0.0},
                "per_length": {},
            },
        }
        args = argparse.Namespace(
            max_lut=None, max_ff=None, max_ebr=None, max_dsp=None,
            max_latency=None, min_fmax=100.0,
            max_js_divergence=None, max_tv_distance=None,
            max_probability_error=None, max_probability_mse=None,
        )
        failures, _ = softmax_v2.evaluate_gates(metrics, args)
        self.assertEqual(failures, ["timing.seed_2.Fmax"])


class ModelGateTests(unittest.TestCase):
    def test_model_only_cli_can_derive_artifact_directory_from_model_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "model_check.json"
            args = softmax_v2.build_parser().parse_args(
                [
                    "--model-check", str(MODEL), "--model-output", str(output),
                    "--max-js-divergence", "0.08", "--max-probability-error", "0.05",
                    "--max-probability-mse", "5e-5",
                ]
            )
            self.assertIsNone(args.experiment)
            self.assertIsNone(args.top)
            result = softmax_v2.measure(args)
            self.assertEqual(result["status"], "pass")
            self.assertTrue(output.is_file())
            self.assertTrue((output.parent / "diagnostics.json").is_file())

    def test_model_output_cannot_alias_public_metrics_or_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("metrics.json", "diagnostics.json"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "alias"):
                    softmax_v2.measure(model_args(root, model_output=root / name))

    def test_correct_literal_model_passes_without_rtl_or_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metrics.json").write_text("stale", encoding="utf-8")
            (root / "diagnostics.json").write_text("stale", encoding="utf-8")
            metrics = softmax_v2.measure(model_args(root))
            self.assertEqual(metrics["stage"], "model")
            self.assertEqual(metrics["status"], "pass")
            self.assertEqual(metrics["failed_gates"], [])
            self.assertFalse((root / "metrics.json").exists())
            self.assertFalse((root / "obj_dir").exists())
            check = json.loads((root / "model_check.json").read_text(encoding="utf-8"))
            diagnostics = json.loads((root / "diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(check["status"], "pass")
            self.assertEqual(diagnostics["status"], "pass")
            self.assertEqual(len(check["per_row"]), 6)
            self.assertEqual(check["input"]["logits"], 960)
            self.assertEqual(check["per_row"][0]["inputs"], list(softmax_v2.behavioral.generate_vectors()[0].logits))
            self.assertTrue(all(len(row["outputs"]) == row["row_length"] for row in check["per_row"]))
            self.assertEqual(check["oracle_sha256"], softmax_v2.sha256(softmax_v2.PROFILE_PATH))

    def test_perturbed_model_fails_accuracy_gate_and_removes_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metrics.json").write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "accuracy"):
                softmax_v2.measure(model_args(root, model=PERTURBED_MODEL, max_tv_distance=0.0))
            diagnostics = json.loads((root / "diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(diagnostics["status"], "fail")
            self.assertIn("accuracy.aggregate.JSD", diagnostics["failed_gates"])
            self.assertIn("accuracy.aggregate.TV_distance", diagnostics["failed_gates"])
            self.assertIn("accuracy.aggregate.max_probability_error", diagnostics["failed_gates"])
            self.assertGreater(diagnostics["accuracy"]["aggregate"]["max_probability_error"], 0.05)
            self.assertGreater(diagnostics["accuracy"]["aggregate"]["JSD"], 0.08)
            self.assertGreater(diagnostics["accuracy"]["aggregate"]["TV_distance"], 0.0)
            self.assertFalse((root / "metrics.json").exists())
            self.assertEqual(json.loads((root / "model_check.json").read_text())["status"], "fail")

    def test_overnormalized_model_diagnostics_expose_normalization_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "accuracy"):
                softmax_v2.measure(model_args(root, model=PERTURBED_MODEL))
            diagnostics = json.loads((root / "diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(diagnostics["status"], "fail")
            measured_rows = diagnostics["accuracy"]["per_row"]
            for measured in measured_rows:
                self.assertTrue(math.isfinite(measured["KL_divergence"]))
                self.assertGreaterEqual(measured["KL_divergence"], 0.0)
                self.assertTrue(math.isfinite(measured["JSD"]))
                self.assertGreaterEqual(measured["JSD"], 0.0)
                self.assertTrue(math.isfinite(measured["TV_distance"]))
                self.assertGreaterEqual(measured["TV_distance"], 0.0)
                self.assertEqual(measured["kl_role"], "diagnostic_only")
            for measured in (
                *measured_rows,
                *diagnostics["accuracy"]["per_length"].values(),
                diagnostics["accuracy"]["aggregate"],
            ):
                self.assertIn("raw_probability_mass", measured)
                self.assertIn("max_abs_raw_probability_mass_error", measured)
                self.assertIs(measured["normalized"], True)
                self.assertIn("JSD", measured)
                self.assertIn("TV_distance", measured)
                self.assertIn("KL_divergence", measured)
            for measured in measured_rows:
                self.assertGreater(measured["raw_probability_mass"], 1.0)
                self.assertEqual(
                    measured["max_abs_raw_probability_mass_error"],
                    measured["raw_probability_mass"] - 1.0,
                )
                self.assertIs(measured["normalized"], True)
                self.assertEqual(measured["normalization_factor"], 1.0 / measured["raw_probability_mass"])
                self.assertAlmostEqual(measured["probability_sum"], 1.0, places=15)
                self.assertLessEqual(measured["max_abs_probability_sum_error"], 1e-15)
            self.assertEqual(diagnostics["accuracy"]["aggregate"]["raw_probability_mass"], 7.4140625)
            self.assertEqual(
                diagnostics["accuracy"]["aggregate"]["max_abs_raw_probability_mass_error"], 0.25
            )
            self.assertFalse((root / "metrics.json").exists())

    def test_model_worker_has_hard_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(softmax_v2, "run_tool", side_effect=softmax_v2.ToolTimeout("model exceeded 60s")) as run:
                with self.assertRaisesRegex(softmax_v2.ToolTimeout, "60s"):
                    softmax_v2.run_model_worker({"model": str(MODEL)}, Path(directory))
            self.assertEqual(run.call_args.kwargs["timeout"], 60)


class PublicationTests(unittest.TestCase):
    def test_clean_gate_failure_publishes_exact_diagnostics_not_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = {
                "schema_version": 2,
                "profile_name": softmax_v2.PROFILE_NAME,
                "oracle_sha256": softmax_v2.sha256(softmax_v2.PROFILE_PATH),
                "status": "pass",
                "LUT": 321,
                "FF": 35,
                "DSP": 0,
                "EBR": 1,
                "latency": 64,
                "Fmax": 55.5,
                "timing": {"median": 55.5, "results": [{"seed": 1, "Fmax": 55.5}]},
                "accuracy": {
                    "aggregate": {"JSD": 0.0, "TV_distance": 0.0, "KL_divergence": 0.0, "max_probability_error": 0.0, "probability_MSE": 0.0},
                    "per_length": {},
                },
            }
            args = argparse.Namespace(
                max_lut=320, max_ff=None, max_ebr=None, max_dsp=None,
                max_latency=None, min_fmax=None,
                max_js_divergence=None, max_tv_distance=None,
                max_probability_error=None, max_probability_mse=None,
            )
            (root / "metrics.json").write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "resources.LUT"):
                softmax_v2.finalize_rtl_result(root, metrics, args)
            diagnostics = json.loads((root / "diagnostics.json").read_text())
            self.assertEqual(diagnostics["status"], "fail")
            self.assertEqual(diagnostics["failed_gates"], ["resources.LUT"])
            self.assertEqual(diagnostics["LUT"], 321)
            self.assertEqual(diagnostics["EBR"], 1)
            self.assertEqual(diagnostics["Fmax"], 55.5)
            self.assertFalse((root / "metrics.json").exists())

    def test_json_publication_is_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diagnostics.json"
            softmax_v2.write_json_atomic(path, {"status": "fail", "failed_gates": []})
            self.assertEqual(json.loads(path.read_text())["status"], "fail")
            self.assertFalse(path.with_suffix(".json.tmp").exists())
            with mock.patch.object(Path, "replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    softmax_v2.write_json_atomic(path, {"status": "pass"})
            self.assertEqual(json.loads(path.read_text())["status"], "fail")
            self.assertFalse(path.with_suffix(".json.tmp").exists())


@unittest.skipUnless(shutil.which("verilator"), "local EDA tools are required")
class RealEdaTests(unittest.TestCase):
    def copy_fixture(self, root):
        experiment = root / "experiment"
        shutil.copytree(V1_FIXTURE, experiment)
        (experiment / "metrics.json").unlink(missing_ok=True)
        return experiment

    def args(self, experiment, **overrides):
        values = dict(
            experiment=experiment,
            top="streaming_softmax_uniform",
            rtl=None,
            model_check=None,
            model_output=None,
            fixture_reference=V1_REFERENCE,
            package="CABGA381",
            freq=100.0,
            seeds=(1,),
            min_fmax=None,
            max_lut=320,
            max_ff=None,
            max_ebr=1,
            max_dsp=0,
            max_latency=None,
            max_js_divergence=0.0,
            max_tv_distance=0.0,
            max_probability_error=0.0,
            max_probability_mse=0.0,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_registered_uniform_baseline_passes_with_ebr_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = self.copy_fixture(Path(directory))
            metrics = softmax_v2.measure(self.args(experiment))
            self.assertEqual(metrics["status"], "pass")
            self.assertIn("EBR", metrics)
            self.assertEqual(metrics["EBR"], metrics["resources"]["EBR"])
            self.assertEqual(metrics["behavioral_contract_sha256"], hashlib.sha256(softmax_v2.behavioral.PROFILE_PATH.read_bytes()).hexdigest())
            self.assertFalse(metrics["reference"]["research_use"])
            self.assertEqual(metrics["accuracy"]["accuracy_normalization"], "per_row_integer_code_sum")
            for measured in metrics["accuracy"]["per_row"]:
                self.assertEqual(measured["raw_code_sum"], 256)
                self.assertEqual(measured["raw_probability_mass"], 1.0)
                self.assertEqual(measured["normalization_factor"], 1.0)
                self.assertIs(measured["normalized"], True)
            diagnostics = json.loads((experiment / "diagnostics.json").read_text())
            self.assertEqual(
                diagnostics["accuracy"]["aggregate"]["raw_probability_mass"], 6.0
            )
            self.assertTrue((experiment / "diagnostics.json").exists())
            self.assertFalse((experiment / "obj_dir").exists())

    def test_real_accuracy_miss_keeps_measured_resources_and_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = self.copy_fixture(Path(directory))
            args = self.args(experiment, fixture_reference=None, max_probability_error=0.0)
            with self.assertRaisesRegex(ValueError, "accuracy"):
                softmax_v2.measure(args)
            diagnostics = json.loads((experiment / "diagnostics.json").read_text())
            self.assertEqual(diagnostics["status"], "fail")
            self.assertGreater(diagnostics["accuracy"]["aggregate"]["max_probability_error"], 0.0)
            for key in ("LUT", "FF", "DSP", "EBR", "Fmax", "latency"):
                self.assertIn(key, diagnostics)
            self.assertFalse((experiment / "metrics.json").exists())
            self.assertFalse((experiment / "obj_dir").exists())


if __name__ == "__main__":
    unittest.main()
