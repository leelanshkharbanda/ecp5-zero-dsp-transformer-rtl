"""Focused contract and negative controls for streaming_rmsnorm_v2."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from tools.profiles import streaming_rmsnorm_v2 as rmsnorm_v2


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "tests/fixtures/streaming_rmsnorm_v2/model.py"
PERTURBED_MODEL = ROOT / "tests/fixtures/streaming_rmsnorm_v2/model_perturbed.py"
V1_FIXTURE = ROOT / "tests/fixtures/streaming_rmsnorm_passthrough"
V1_REFERENCE = V1_FIXTURE / "reference.py"
RESCUE_VECTOR_MSE_LIMIT = 0.02
RESCUE_VECTOR_MAX_ABS_ERROR_LIMIT = 0.1
RESCUE_MIN_COSINE_SIMILARITY = 0.99


def model_args(directory, model=MODEL, **overrides):
    values = dict(
        experiment=directory,
        top=None,
        rtl=None,
        model_check=model,
        model_output=directory / "model_check.json",
        max_vector_mse=RESCUE_VECTOR_MSE_LIMIT,
        max_vector_max_abs_error=RESCUE_VECTOR_MAX_ABS_ERROR_LIMIT,
        min_cosine_similarity=RESCUE_MIN_COSINE_SIMILARITY,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def rounded_rmsnorm_outputs(vectors):
    outputs = []
    for vector in vectors:
        expected = rmsnorm_v2.behavioral.stable_rmsnorm(
            np.asarray(vector.inputs, dtype=np.float64)
            / rmsnorm_v2.behavioral.FIXED_POINT_SCALE
        )
        outputs.append(
            np.clip(
                np.rint(expected * rmsnorm_v2.behavioral.FIXED_POINT_SCALE),
                rmsnorm_v2.behavioral.INT16_MIN,
                rmsnorm_v2.behavioral.INT16_MAX,
            ).astype(np.int64)
        )
    return np.concatenate(outputs)


class QuantizationFloorTests(unittest.TestCase):
    def test_exact_rounded_q88_passes_declared_vector_gates_with_headroom(self):
        vectors = rmsnorm_v2.behavioral.generate_vectors()
        outputs = rounded_rmsnorm_outputs(vectors)
        self.assertEqual(outputs.size, 256)
        self.assertTrue(np.all(outputs >= rmsnorm_v2.behavioral.INT16_MIN))
        self.assertTrue(np.all(outputs <= rmsnorm_v2.behavioral.INT16_MAX))
        accuracy = rmsnorm_v2.behavioral.compute_vector_metrics(outputs, vectors)
        args = argparse.Namespace(
            max_vector_mse=RESCUE_VECTOR_MSE_LIMIT,
            max_vector_max_abs_error=RESCUE_VECTOR_MAX_ABS_ERROR_LIMIT,
            min_cosine_similarity=RESCUE_MIN_COSINE_SIMILARITY,
        )
        self.assertEqual(rmsnorm_v2.accuracy_failures(accuracy, args), [])

        expected_floors = [
            (1.2998228003893628e-06, 0.00191900458906491, 0.9999993502724691),
            (1.1651878989243184e-06, 0.0019058791445106527, 0.9999994175621139),
            (5.299330748509625e-07, 0.0013822968595469387, 1.0),
            (5.293928447183897e-07, 0.000869283824692868, 0.999999943478849),
        ]
        for measured, expected in zip(accuracy["per_vector"], expected_floors):
            self.assertAlmostEqual(measured["vector_MSE"], expected[0], places=15)
            self.assertAlmostEqual(measured["vector_max_abs_error"], expected[1], places=15)
            self.assertAlmostEqual(measured["cosine_similarity"], expected[2], places=15)
            self.assertLess(measured["vector_MSE"], RESCUE_VECTOR_MSE_LIMIT)
            self.assertLess(measured["vector_max_abs_error"], RESCUE_VECTOR_MAX_ABS_ERROR_LIMIT)
            self.assertGreater(measured["cosine_similarity"], RESCUE_MIN_COSINE_SIMILARITY)

        aggregate = accuracy["aggregate"]
        self.assertAlmostEqual(aggregate["MSE"], 8.810841547207584e-07, places=15)
        self.assertAlmostEqual(aggregate["max_abs_error"], 0.00191900458906491, places=15)
        self.assertAlmostEqual(aggregate["minimum_cosine_similarity"], 0.9999993502724691, places=15)
        self.assertAlmostEqual(
            RESCUE_VECTOR_MSE_LIMIT - aggregate["worst_vector_MSE"],
            0.01999870017719961,
            places=15,
        )
        self.assertAlmostEqual(
            RESCUE_VECTOR_MAX_ABS_ERROR_LIMIT - aggregate["worst_vector_max_abs_error"],
            0.09808099541093509,
            places=15,
        )
        self.assertAlmostEqual(
            aggregate["worst_cosine_similarity"] - RESCUE_MIN_COSINE_SIMILARITY,
            0.0099993502724691,
            places=15,
        )
        self.assertNotIn("JSD", aggregate)
        self.assertNotIn("TV_distance", aggregate)


class ResourceAndGateTests(unittest.TestCase):
    def test_dp16kd_is_transparent_and_absent_means_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "yosys.log"
            log.write_text(
                "=== final ===\n5 LUT4\n7 TRELLIS_COMB\n4 TRELLIS_FF\n"
                "1 MULT18X18D\n2 DP16KD\n",
                encoding="utf-8",
            )
            self.assertEqual(
                rmsnorm_v2.parse_yosys_resources(log),
                {"LUT": 12, "FF": 4, "DSP": 1, "EBR": 2},
            )
            log.write_text("=== final ===\n3 LUT4\n", encoding="utf-8")
            self.assertEqual(rmsnorm_v2.parse_yosys_resources(log)["EBR"], 0)

    def test_explicit_fmax_gate_rejects_nonpositive_limit(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            rmsnorm_v2.validate_gate_args(argparse.Namespace(min_fmax=0.0))

    def test_gates_cover_every_vector_and_all_resources(self):
        metrics = {
            "LUT": 341,
            "FF": 10,
            "DSP": 0,
            "EBR": 2,
            "latency": 65,
            "timing": {"results": [{"seed": 1, "Fmax": 50.0}]},
            "accuracy": {
                "aggregate": {"MSE": 0.02, "max_abs_error": 0.2, "minimum_cosine_similarity": 0.99},
                "per_vector": [
                    {"vector_index": 0, "vector_MSE": 0.01, "vector_max_abs_error": 0.1, "cosine_similarity": 1.0},
                    {"vector_index": 1, "vector_MSE": 0.03, "vector_max_abs_error": 0.3, "cosine_similarity": 0.98},
                ],
            },
        }
        args = argparse.Namespace(
            max_lut=340, max_ff=None, max_ebr=1, max_dsp=0,
            max_latency=64, min_fmax=None,
            max_vector_mse=0.02, max_vector_max_abs_error=0.1,
            min_cosine_similarity=0.99,
        )
        failures, results = rmsnorm_v2.evaluate_gates(metrics, args)
        self.assertEqual(
            failures,
            [
                "accuracy.aggregate.max_abs_error",
                "accuracy.vector_1.vector_MSE",
                "accuracy.vector_1.vector_max_abs_error",
                "accuracy.vector_1.cosine_similarity",
                "resources.LUT",
                "resources.EBR",
                "latency.max_cycles",
            ],
        )
        self.assertEqual({row["gate"]: row["measured"] for row in results}["resources.EBR"], 2)


class ModelGateTests(unittest.TestCase):
    def test_model_only_cli_can_derive_artifact_directory_from_model_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "model_check.json"
            args = rmsnorm_v2.build_parser().parse_args(
                [
                    "--model-check", str(MODEL), "--model-output", str(output),
                    "--max-vector-mse", "0.02", "--max-vector-max-abs-error", "0.1",
                    "--min-cosine-similarity", "0.99",
                ]
            )
            self.assertIsNone(args.experiment)
            self.assertIsNone(args.top)
            result = rmsnorm_v2.measure(args)
            self.assertEqual(result["status"], "pass")
            self.assertTrue(output.is_file())
            self.assertTrue((output.parent / "diagnostics.json").is_file())

    def test_model_output_cannot_alias_public_metrics_or_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("metrics.json", "diagnostics.json"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "alias"):
                    rmsnorm_v2.measure(model_args(root, model_output=root / name))

    def test_correct_model_preserves_all_four_regimes_without_rtl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "diagnostics.json").write_text("stale", encoding="utf-8")
            metrics = rmsnorm_v2.measure(model_args(root))
            self.assertEqual(metrics["status"], "pass")
            self.assertFalse((root / "metrics.json").exists())
            self.assertFalse((root / "obj_dir").exists())
            check = json.loads((root / "model_check.json").read_text())
            self.assertEqual(check["input"]["regime_sequence"], ["normal", "outlier", "near_zero", "low_variance"])
            self.assertEqual(len(check["per_vector"]), 4)
            self.assertEqual(check["per_vector"][0]["inputs"], list(rmsnorm_v2.behavioral.generate_vectors()[0].inputs))
            self.assertEqual(check["accuracy"]["aggregate"]["elements"], 256)
            self.assertEqual(json.loads((root / "diagnostics.json").read_text())["status"], "pass")

    def test_perturbed_model_fails_intended_gate_and_cleans_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metrics.json").write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "accuracy"):
                rmsnorm_v2.measure(model_args(root, model=PERTURBED_MODEL))
            diagnostics = json.loads((root / "diagnostics.json").read_text())
            self.assertEqual(diagnostics["status"], "fail")
            self.assertIn("accuracy.aggregate.max_abs_error", diagnostics["failed_gates"])
            self.assertGreater(diagnostics["accuracy"]["aggregate"]["max_abs_error"], 0.1)
            self.assertFalse((root / "metrics.json").exists())

    def test_model_subprocess_uses_60_second_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(rmsnorm_v2, "run_tool", side_effect=rmsnorm_v2.ToolTimeout("model exceeded 60s")) as run:
                with self.assertRaisesRegex(rmsnorm_v2.ToolTimeout, "60s"):
                    rmsnorm_v2.run_model_worker({"model": str(MODEL)}, Path(directory))
            self.assertEqual(run.call_args.kwargs["timeout"], 60)


class PublicationTests(unittest.TestCase):
    def test_json_publication_is_atomic_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diagnostics.json"
            rmsnorm_v2.write_json_atomic(path, {"status": "fail"})
            with mock.patch.object(Path, "replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    rmsnorm_v2.write_json_atomic(path, {"status": "pass"})
            self.assertEqual(json.loads(path.read_text())["status"], "fail")
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_resource_and_cosine_misses_publish_full_fail_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = {
                "schema_version": 2,
                "profile_name": rmsnorm_v2.PROFILE_NAME,
                "oracle_sha256": rmsnorm_v2.sha256(rmsnorm_v2.PROFILE_PATH),
                "status": "pass",
                "LUT": 341,
                "FF": 20,
                "DSP": 0,
                "EBR": 2,
                "latency": 64,
                "Fmax": 44.25,
                "timing": {"median": 44.25, "results": [{"seed": 1, "Fmax": 44.25}]},
                "accuracy": {
                    "aggregate": {"MSE": 0.0, "max_abs_error": 0.0, "minimum_cosine_similarity": 0.994},
                    "per_vector": [],
                },
            }
            args = argparse.Namespace(
                max_lut=340, max_ff=None, max_ebr=1, max_dsp=None,
                max_latency=None, min_fmax=None,
                max_vector_mse=None, max_vector_max_abs_error=None,
                min_cosine_similarity=0.995,
            )
            (root / "metrics.json").write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "resources.LUT"):
                rmsnorm_v2.finalize_rtl_result(root, metrics, args)
            diagnostics = json.loads((root / "diagnostics.json").read_text())
            self.assertEqual(diagnostics["status"], "fail")
            self.assertEqual(diagnostics["failed_gates"], ["accuracy.aggregate.minimum_cosine_similarity", "resources.LUT", "resources.EBR"])
            self.assertEqual(diagnostics["accuracy"]["aggregate"]["minimum_cosine_similarity"], 0.994)
            self.assertEqual(diagnostics["EBR"], 2)
            self.assertEqual(diagnostics["Fmax"], 44.25)
            self.assertFalse((root / "metrics.json").exists())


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
            top="streaming_rmsnorm_passthrough",
            rtl=None,
            model_check=None,
            model_output=None,
            fixture_reference=V1_REFERENCE,
            package="CABGA381",
            freq=100.0,
            seeds=(1,),
            min_fmax=None,
            max_lut=340,
            max_ff=None,
            max_ebr=1,
            max_dsp=0,
            max_latency=None,
            max_vector_mse=0.0,
            max_vector_max_abs_error=0.0,
            min_cosine_similarity=1.0,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_registered_identity_baseline_passes_with_ebr_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = self.copy_fixture(Path(directory))
            metrics = rmsnorm_v2.measure(self.args(experiment))
            self.assertEqual(metrics["status"], "pass")
            self.assertEqual(metrics["EBR"], metrics["resources"]["EBR"])
            self.assertEqual(metrics["behavioral_contract_sha256"], hashlib.sha256(rmsnorm_v2.behavioral.PROFILE_PATH.read_bytes()).hexdigest())
            self.assertFalse(metrics["reference"]["research_use"])
            self.assertFalse((experiment / "obj_dir").exists())

    def test_real_accuracy_miss_retains_exact_resource_and_timing_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = self.copy_fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "accuracy"):
                rmsnorm_v2.measure(self.args(experiment, fixture_reference=None))
            diagnostics = json.loads((experiment / "diagnostics.json").read_text())
            self.assertEqual(diagnostics["status"], "fail")
            self.assertGreater(diagnostics["accuracy"]["aggregate"]["MSE"], 0.0)
            for key in ("LUT", "FF", "DSP", "EBR", "Fmax", "latency"):
                self.assertIn(key, diagnostics)
            self.assertFalse((experiment / "metrics.json").exists())
            self.assertFalse((experiment / "obj_dir").exists())


if __name__ == "__main__":
    unittest.main()
