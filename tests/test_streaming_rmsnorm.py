"""Test-first contract for the immutable streaming RMSNorm oracle."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from tools.profiles import streaming_rmsnorm as rmsnorm


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_REFERENCE = (
    ROOT / "tests" / "fixtures" / "streaming_rmsnorm_passthrough" / "reference.py"
)


def identity_outputs(vectors):
    return np.asarray(
        [value for vector in vectors for value in vector.inputs], dtype=np.int64
    )


def make_accuracy_trace(vectors, latency=1):
    return "".join(
        f"{vector.index}\t{element}\t{value}\t{value}\t{latency}\n"
        for vector in vectors
        for element, value in enumerate(vector.inputs)
    )


def make_stream_report(vectors, latency=1):
    records = []
    vector_reports = []
    valid_cycles = []
    input_offset = 0
    for vector in vectors:
        first_accept = input_offset + 1
        last_accept = input_offset + vector.length
        first_output = first_accept + latency
        latencies = []
        for element, value in enumerate(vector.inputs):
            accept_cycle = first_accept + element
            output_cycle = accept_cycle + latency
            records.append(
                [accept_cycle, vector.index, element, value, output_cycle, value]
            )
            valid_cycles.append(output_cycle)
            latencies.append(output_cycle - accept_cycle)
        vector_reports.append(
            {
                "vector_index": vector.index,
                "vector_length": vector.length,
                "regime": vector.regime,
                "seed": vector.seed,
                "first_accept_cycle": first_accept,
                "last_accept_cycle": last_accept,
                "first_output_cycle": first_output,
                "last_output_cycle": last_accept + latency,
                "latency_cycles_min": min(latencies),
                "latency_cycles_max": max(latencies),
                "output_interval_cycles": 1,
            }
        )
        input_offset += vector.length
    count = input_offset
    return {
        "schema_version": 1,
        "input_count": count,
        "first_accept_cycle": 1,
        "last_accept_cycle": count,
        "input_interval_cycles": 1,
        "input_valid_cycles": list(range(1, count + 1)),
        "vector_lengths": [vector.length for vector in vectors],
        "vectors": vector_reports,
        "valid_cycles": valid_cycles,
        "records": records,
        "probe_end_cycle": max(count, valid_cycles[-1]),
        "reset": {
            "active_low": True,
            "synchronous": True,
            "valid_out_low_after_assertion": True,
            "valid_out_low_after_release": True,
            "cleared_inflight_valid": True,
            "valid_before_assertion": True,
            "assertion_cycle": 10,
            "clearing_cycle": 11,
            "release_cycle": 12,
        },
    }


class ProfileContractTests(unittest.TestCase):
    def test_constants_and_defaults(self):
        self.assertEqual(rmsnorm.PROFILE_NAME, "streaming_rmsnorm")
        self.assertEqual(rmsnorm.VECTOR_LENGTH, 64)
        self.assertEqual(rmsnorm.REGIMES, ("normal", "outlier", "near_zero", "low_variance"))
        self.assertEqual(rmsnorm.INPUT_WIDTH, 16)
        self.assertEqual(rmsnorm.FIXED_POINT_SCALE, 256.0)
        self.assertEqual(rmsnorm.EDA_TIMEOUT_SECONDS, 60)
        self.assertEqual(rmsnorm.EPSILON, 1e-6)
        self.assertEqual(rmsnorm.OUTLIER_SCALE, 10.0)
        self.assertEqual(
            rmsnorm.sha256(rmsnorm.PROFILE_PATH),
            hashlib.sha256(rmsnorm.PROFILE_PATH.read_bytes()).hexdigest(),
        )
        args = rmsnorm.build_parser().parse_args(["experiment", "--top", "dut"])
        self.assertEqual(args.freq, 100.0)
        self.assertEqual(args.seeds, (1,))
        self.assertIsNone(args.min_fmax)
        self.assertIsNone(args.fixture_reference)
        self.assertIsNone(args.max_vector_mse)
        self.assertIsNone(args.max_vector_max_abs_error)
        self.assertIsNone(args.min_cosine_similarity)

    def test_nextpnr_uses_100_mhz_pressure_and_allows_timing_miss(self):
        args = rmsnorm.build_parser().parse_args(["experiment", "--top", "dut"])
        command = rmsnorm.make_nextpnr_command(
            args,
            Path("/tmp/synth.json"),
            Path("/tmp/route.config"),
            Path("/tmp/report.json"),
        )
        self.assertEqual(command[command.index("--freq") + 1], "100.0")
        self.assertIn("--25k", command)
        self.assertIn("--timing-allow-fail", command)
        self.assertIn("--lpf-allow-unconstrained", command)

    def test_multi_seed_fmax_aggregation_preserves_each_route(self):
        timing = rmsnorm.aggregate_fmax([(1, 90.0), (2, 110.0), (3, 100.0)])
        self.assertEqual(timing["median"], 100.0)
        self.assertEqual(timing["min"], 90.0)
        self.assertEqual(timing["max"], 110.0)
        self.assertEqual(timing["spread"], 20.0)
        self.assertEqual([row["seed"] for row in timing["results"]], [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            rmsnorm.aggregate_fmax([(1, 90.0), (1, 100.0)])

    def test_seed_list_is_ordered_and_unique(self):
        self.assertEqual(rmsnorm.parse_seed_list("1,2,3"), (1, 2, 3))
        for value in ("", "1,1", "1,-2", "1,x"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rmsnorm.parse_seed_list(value)


class VectorAndReferenceTests(unittest.TestCase):
    def test_vectors_are_deterministic_seeded_q8_8_and_cover_all_regimes(self):
        vectors = rmsnorm.generate_vectors()
        self.assertEqual([vector.length for vector in vectors], [64] * 4)
        self.assertEqual([vector.regime for vector in vectors], list(rmsnorm.REGIMES))
        self.assertEqual([vector.index for vector in vectors], list(range(4)))
        self.assertEqual(vectors, rmsnorm.generate_vectors())
        self.assertEqual(sum(vector.length for vector in vectors), 256)
        self.assertEqual(
            rmsnorm.VECTOR_SEEDS,
            {"normal": 6401, "outlier": 6402, "near_zero": 6403, "low_variance": 6404},
        )
        for vector in vectors:
            with self.subTest(regime=vector.regime):
                self.assertEqual(vector.seed, rmsnorm.VECTOR_SEEDS[vector.regime])
                self.assertEqual(len(vector.inputs), 64)
                self.assertTrue(all(-32768 <= value <= 32767 for value in vector.inputs))
        _normal, outlier, near_zero, low_variance = vectors
        outlier_rng = np.random.default_rng(rmsnorm.VECTOR_SEEDS["outlier"])
        outlier_base = tuple(
            int(value)
            for value in np.clip(
                np.rint(outlier_rng.normal(0.0, 1.0, 64) * rmsnorm.FIXED_POINT_SCALE),
                rmsnorm.INT16_MIN,
                rmsnorm.INT16_MAX,
            )
        )
        for channel in rmsnorm.OUTLIER_CHANNELS:
            self.assertEqual(
                outlier.inputs[channel], rmsnorm.OUTLIER_SCALE * outlier_base[channel]
            )
        unchanged = set(range(64)).difference(rmsnorm.OUTLIER_CHANNELS)
        self.assertTrue(
            all(outlier.inputs[channel] == outlier_base[channel] for channel in unchanged)
        )
        self.assertEqual(near_zero.inputs[:8], (0, 1, -1, 2, -2, 0, 1, -1))
        self.assertLessEqual(max(abs(value) for value in near_zero.inputs), 2)
        self.assertEqual(low_variance.inputs[:8], (2, 2, 3, 2, 2, 2, 3, 2))
        self.assertLess(np.ptp(np.asarray(low_variance.inputs, dtype=np.float64)), 2.0)

    def test_vector_file_round_trips_exact_metadata_and_codes(self):
        vectors = rmsnorm.generate_vectors()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.tsv"
            rmsnorm.write_vectors(path, vectors)
            self.assertEqual(rmsnorm.read_vectors(path), vectors)
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 257)

    def test_stable_fp64_rmsnorm_matches_independent_literal_reference(self):
        values = np.random.default_rng(991).normal(0.0, 1.5, 64).astype(np.float64)
        mean_square = math.fsum(float(value) * float(value) for value in values) / 64
        denominator = math.sqrt(mean_square + rmsnorm.EPSILON)
        expected = np.asarray([float(value) / denominator for value in values], dtype=np.float64)
        actual = rmsnorm.stable_rmsnorm(values)
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=1e-16)

        near_zero = np.asarray([0.0, 1e-8, -2e-8, 3e-8] * 16, dtype=np.float64)
        near_zero_mean_square = math.fsum(
            float(value) * float(value) for value in near_zero
        ) / 64
        np.testing.assert_allclose(
            rmsnorm.stable_rmsnorm(near_zero),
            near_zero / math.sqrt(near_zero_mean_square + rmsnorm.EPSILON),
            rtol=2e-15,
            atol=0,
        )

    def test_stable_fp64_rmsnorm_avoids_overflow_and_underflow(self):
        huge = np.resize(np.asarray([1e308, -1e308], dtype=np.float64), 64)
        np.testing.assert_allclose(
            rmsnorm.stable_rmsnorm(huge), np.resize(np.asarray([1.0, -1.0]), 64),
            rtol=2e-15, atol=0,
        )
        tiny = np.resize(np.asarray([1e-200, -1e-200], dtype=np.float64), 64)
        np.testing.assert_allclose(
            rmsnorm.stable_rmsnorm(tiny), tiny / math.sqrt(rmsnorm.EPSILON),
            rtol=2e-15, atol=0,
        )
        np.testing.assert_array_equal(rmsnorm.stable_rmsnorm(np.zeros(64)), np.zeros(64))

    def test_stable_rmsnorm_rejects_bad_shapes_epsilon_and_nonfinite_values(self):
        for values in (np.array([]), np.zeros(63), np.zeros((8, 8)), np.array([np.nan] * 64)):
            with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                rmsnorm.stable_rmsnorm(values)
        for epsilon in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                rmsnorm.stable_rmsnorm(np.zeros(64), epsilon=epsilon)

    def test_default_research_reference_is_stable_fp64_not_identity_fixture(self):
        vectors = rmsnorm.generate_vectors()
        metrics = rmsnorm.compute_vector_metrics(identity_outputs(vectors), vectors)
        self.assertGreater(metrics["aggregate"]["MSE"], 0.0)
        self.assertGreater(metrics["aggregate"]["max_abs_error"], 0.0)
        self.assertAlmostEqual(metrics["aggregate"]["minimum_cosine_similarity"], 1.0)

    def test_fixture_reference_override_is_hash_bound_and_explicitly_identity(self):
        actual = rmsnorm.load_fixture_reference(FIXTURE_REFERENCE)
        expected = rmsnorm.load_reference(FIXTURE_REFERENCE)
        values = np.asarray([-8.0, 0.0, 8.0] * 21 + [1.0], dtype=np.float64)
        np.testing.assert_array_equal(actual(values), expected(values))
        np.testing.assert_array_equal(actual(values), values)
        self.assertFalse(np.allclose(actual(values), rmsnorm.stable_rmsnorm(values)))
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory) / "reference.py"
            altered.write_text(
                FIXTURE_REFERENCE.read_text(encoding="utf-8") + "\n# altered\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fixture reference|SHA-256"):
                rmsnorm.load_fixture_reference(altered)


class AccuracyMetricTests(unittest.TestCase):
    def test_cosine_similarity_handles_orthogonal_opposite_and_zero_vectors(self):
        expected = np.asarray([1.0, 0.0], dtype=np.float64)
        self.assertEqual(rmsnorm.cosine_similarity(expected, expected), 1.0)
        self.assertEqual(rmsnorm.cosine_similarity(expected, np.asarray([0.0, 1.0])), 0.0)
        self.assertEqual(rmsnorm.cosine_similarity(expected, -expected), -1.0)
        zeros = np.zeros(2, dtype=np.float64)
        self.assertEqual(rmsnorm.cosine_similarity(zeros, zeros), 1.0)
        self.assertEqual(rmsnorm.cosine_similarity(zeros, expected), 0.0)

    def test_vector_metrics_match_independent_literal_calculation(self):
        vector = rmsnorm.RmsVector(0, 64, "test", 1, (0,) * 64)
        outputs = np.full(64, 256, dtype=np.int64)
        metrics = rmsnorm.compute_vector_metrics(outputs, (vector,))
        per_vector = metrics["per_vector"][0]
        self.assertEqual(per_vector["vector_MSE"], 1.0)
        self.assertEqual(per_vector["vector_max_abs_error"], 1.0)
        self.assertEqual(per_vector["cosine_similarity"], 0.0)
        self.assertEqual(metrics["aggregate"]["MSE"], 1.0)
        self.assertEqual(metrics["aggregate"]["max_abs_error"], 1.0)
        self.assertEqual(metrics["aggregate"]["worst_vector_MSE"], 1.0)
        self.assertEqual(metrics["aggregate"]["worst_vector_max_abs_error"], 1.0)
        self.assertEqual(metrics["aggregate"]["minimum_cosine_similarity"], 0.0)

    def test_per_vector_and_aggregate_worst_cases_are_reported(self):
        vectors = rmsnorm.generate_vectors()
        outputs = identity_outputs(vectors)
        metrics = rmsnorm.compute_vector_metrics(
            outputs, vectors, reference=lambda values, epsilon: values
        )
        self.assertEqual(len(metrics["per_vector"]), 4)
        self.assertEqual(metrics["aggregate"]["vectors"], 4)
        self.assertEqual(metrics["aggregate"]["elements"], 256)
        for per_vector in metrics["per_vector"]:
            self.assertEqual(per_vector["vector_MSE"], 0.0)
            self.assertEqual(per_vector["vector_max_abs_error"], 0.0)
            self.assertEqual(per_vector["cosine_similarity"], 1.0)
        self.assertEqual(metrics["aggregate"]["MSE"], 0.0)
        self.assertEqual(metrics["aggregate"]["max_abs_error"], 0.0)
        self.assertEqual(metrics["aggregate"]["minimum_cosine_similarity"], 1.0)

    def test_accuracy_limits_apply_to_aggregate_and_every_vector(self):
        metrics = {
            "aggregate": {"MSE": 0.01, "max_abs_error": 0.02,
                          "minimum_cosine_similarity": 0.99},
            "per_vector": [
                {"vector_index": 0, "vector_MSE": 0.001,
                 "vector_max_abs_error": 0.002, "cosine_similarity": 1.0},
                {"vector_index": 1, "vector_MSE": 0.2,
                 "vector_max_abs_error": 0.3, "cosine_similarity": 0.5},
            ],
        }
        args = argparse.Namespace(
            max_vector_mse=0.1,
            max_vector_max_abs_error=0.2,
            min_cosine_similarity=0.9,
        )
        with self.assertRaisesRegex(ValueError, "vector 1.*vector_MSE"):
            rmsnorm.apply_accuracy_limits(metrics, args)
        args.max_vector_mse = 1.0
        with self.assertRaisesRegex(ValueError, "vector 1.*vector_max_abs_error"):
            rmsnorm.apply_accuracy_limits(metrics, args)
        args.max_vector_max_abs_error = 1.0
        with self.assertRaisesRegex(ValueError, "vector 1.*cosine_similarity"):
            rmsnorm.apply_accuracy_limits(metrics, args)

    def test_bad_output_shapes_codes_and_reference_values_are_rejected(self):
        vector = rmsnorm.RmsVector(0, 64, "test", 1, (0,) * 64)
        for outputs in (
            np.zeros(63, dtype=np.int64),
            np.zeros(64, dtype=np.float64),
            np.full(64, 32768, dtype=np.int64),
            np.full(64, -32769, dtype=np.int64),
        ):
            with self.subTest(outputs=outputs[:1]), self.assertRaises(ValueError):
                rmsnorm.compute_vector_metrics(outputs, (vector,))
        with self.assertRaises(ValueError):
            rmsnorm.compute_vector_metrics(
                np.zeros(64, dtype=np.int64), (vector,),
                reference=lambda values, epsilon: np.full(64, np.nan),
            )


class TraceAndStreamProofTests(unittest.TestCase):
    def setUp(self):
        self.vectors = rmsnorm.generate_vectors()

    def parse_report(self, report):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            return rmsnorm.parse_stream_report(path, self.vectors)

    def test_accuracy_trace_accepts_all_vectors_and_exact_q8_8_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(make_accuracy_trace(self.vectors), encoding="utf-8")
            trace = rmsnorm.parse_simulation(path, self.vectors)
        np.testing.assert_array_equal(trace.outputs_raw, identity_outputs(self.vectors))
        np.testing.assert_array_equal(trace.latencies, np.ones(256, dtype=np.int64))

    def test_stream_report_proves_back_to_back_ii1_and_vector_output_ii1(self):
        proof = self.parse_report(make_stream_report(self.vectors))
        self.assertEqual(proof["input_count"], 256)
        self.assertEqual(proof["input_interval_cycles"], 1)
        self.assertEqual(proof["idle_input_cycles"], 0)
        self.assertEqual(proof["valid_gaps"], 0)
        self.assertTrue(proof["reset_clears_valid_out"])
        self.assertEqual([row["vector_length"] for row in proof["vectors"]], [64] * 4)
        self.assertTrue(all(row["output_interval_cycles"] == 1 for row in proof["vectors"]))
        self.assertEqual(proof["latency_cycles_min"], 1)
        self.assertEqual(proof["latency_cycles_max"], 1)
        self.assertEqual(proof["output_duty_cycle"], 1.0)
        self.assertEqual(proof["burst_throughput_elements_per_cycle"], 256 / 257)
        self.assertEqual(proof["reset_assertion_cycle"], 10)
        self.assertEqual(proof["reset_clearing_cycle"], 11)
        self.assertEqual(proof["reset_release_cycle"], 12)

    def test_stream_and_accuracy_outputs_and_latencies_cross_check(self):
        proof = self.parse_report(make_stream_report(self.vectors))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(make_accuracy_trace(self.vectors), encoding="utf-8")
            trace = rmsnorm.parse_simulation(path, self.vectors)
        rmsnorm.validate_stream_against_accuracy(proof, trace, self.vectors)
        stale = copy.deepcopy(proof)
        record = list(stale["records"][0])
        record[5] += 1
        stale["records"][0] = tuple(record)
        with self.assertRaisesRegex(ValueError, "misaligned|accuracy"):
            rmsnorm.validate_stream_against_accuracy(stale, trace, self.vectors)

    def test_rejects_dropped_and_duplicate_elements(self):
        dropped = make_stream_report(self.vectors)
        dropped["records"].pop(3)
        with self.assertRaisesRegex(ValueError, "records|dropped"):
            self.parse_report(dropped)
        duplicate = make_stream_report(self.vectors)
        duplicate["records"][3] = duplicate["records"][2].copy()
        with self.assertRaisesRegex(ValueError, "duplicate|element|misaligned"):
            self.parse_report(duplicate)

    def test_rejects_valid_gap_and_duplicate_valid_cycle(self):
        gap = make_stream_report(self.vectors)
        del gap["valid_cycles"][2]
        with self.assertRaisesRegex(ValueError, "valid gaps|valid-cycle"):
            self.parse_report(gap)
        duplicate = make_stream_report(self.vectors)
        duplicate["valid_cycles"][2] = duplicate["valid_cycles"][1]
        with self.assertRaisesRegex(ValueError, "valid gaps|valid-cycle"):
            self.parse_report(duplicate)

    def test_rejects_idle_inputs_and_non_ii1_claim(self):
        idle = make_stream_report(self.vectors)
        del idle["input_valid_cycles"][2]
        with self.assertRaisesRegex(ValueError, "input-valid|idle|II=1"):
            self.parse_report(idle)
        claim = make_stream_report(self.vectors)
        claim["input_interval_cycles"] = 2
        with self.assertRaisesRegex(ValueError, "II=1"):
            self.parse_report(claim)

    def test_rejects_reset_not_clearing_or_incomplete_reset_evidence(self):
        for key in (
            "active_low", "synchronous", "valid_out_low_after_assertion",
            "valid_out_low_after_release", "cleared_inflight_valid",
            "valid_before_assertion",
        ):
            report = make_stream_report(self.vectors)
            report["reset"][key] = False
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "reset"):
                self.parse_report(report)
        report = make_stream_report(self.vectors)
        del report["reset"]["clearing_cycle"]
        with self.assertRaisesRegex(ValueError, "reset"):
            self.parse_report(report)

    def test_rejects_wrong_vector_length_and_vector_boundary(self):
        wrong = make_stream_report(self.vectors)
        wrong["vector_lengths"][0] = 63
        with self.assertRaisesRegex(ValueError, "vector length|vector-length"):
            self.parse_report(wrong)
        wrong_summary = make_stream_report(self.vectors)
        wrong_summary["vectors"][0]["vector_length"] = 65
        with self.assertRaisesRegex(ValueError, "vector length|vector-length"):
            self.parse_report(wrong_summary)
        boundary = make_stream_report(self.vectors)
        boundary["records"][64][1] = 0
        with self.assertRaisesRegex(ValueError, "vector|element|misaligned"):
            self.parse_report(boundary)
        for path, value in (
            (("vector_lengths", 0), 64.0),
            (("vectors", 0, "vector_length"), 64.0),
            (("vectors", 0, "vector_index"), False),
            (("vectors", 0, "seed"), 6401.0),
        ):
            malformed = make_stream_report(self.vectors)
            target = malformed
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.parse_report(malformed)

    def test_zero_latency_registered_output_is_reportable(self):
        proof = self.parse_report(make_stream_report(self.vectors, latency=0))
        self.assertEqual(proof["latency_cycles_min"], 0)
        self.assertEqual(proof["latency_cycles_max"], 0)

    def test_rejects_output_gap_premature_output_and_stale_vector_order(self):
        gap = make_stream_report(self.vectors)
        gap["records"][2][4] += 1
        gap["vectors"][0]["last_output_cycle"] += 1
        gap["valid_cycles"][2] += 1
        with self.assertRaisesRegex(ValueError, "output gap|contiguous"):
            self.parse_report(gap)
        premature = make_stream_report(self.vectors, latency=-1)
        with self.assertRaisesRegex(ValueError, "premature|output|latency"):
            self.parse_report(premature)
        stale = make_stream_report(self.vectors)
        stale["records"][64][4] = stale["records"][63][4]
        with self.assertRaisesRegex(ValueError, "order|overlap|misaligned"):
            self.parse_report(stale)

    def test_rejects_inconsistent_latency_summary(self):
        report = make_stream_report(self.vectors)
        report["vectors"][0]["latency_cycles_max"] = 2
        with self.assertRaisesRegex(ValueError, "latency"):
            self.parse_report(report)

    def test_rejects_reset_cycle_order_that_does_not_prove_synchronous_edge(self):
        for assertion, clearing, release in ((10, 12, 13), (10, 11, 11), (11, 10, 12)):
            report = make_stream_report(self.vectors)
            report["reset"].update(
                assertion_cycle=assertion, clearing_cycle=clearing, release_cycle=release
            )
            with self.subTest(cycles=(assertion, clearing, release)):
                with self.assertRaisesRegex(ValueError, "reset"):
                    self.parse_report(report)

    def test_accuracy_trace_rejects_dropped_duplicate_and_bad_codes(self):
        first_value = self.vectors[0].inputs[0]
        cases = (
            (f"0\t0\t{first_value}\t{first_value}\t1\n", "expected 256"),
            (
                f"0\t0\t{first_value}\t{first_value}\t1\n"
                f"0\t0\t{first_value}\t{first_value}\t1\n",
                "dropped|duplicate|expected 256",
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            for text, message in cases:
                path.write_text(text, encoding="utf-8")
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    rmsnorm.parse_simulation(path, self.vectors)
            lines = make_accuracy_trace(self.vectors).splitlines()
            lines[0] = f"0\t0\t{first_value}\t32768\t1"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "int16|output"):
                rmsnorm.parse_simulation(path, self.vectors)


class ToolAndPublicationTests(unittest.TestCase):
    def test_eda_simulation_and_version_calls_propagate_60_second_timeout(self):
        with mock.patch.object(rmsnorm, "run_tool") as run_tool:
            rmsnorm.run_eda(["yosys", "-V"], Path("/tmp/yosys.log"))
        run_tool.assert_called_once_with(
            ["yosys", "-V"], Path("/tmp/yosys.log"), timeout=60, cwd=None
        )
        with mock.patch.object(rmsnorm, "run_tool") as run_tool:
            rmsnorm.run_simulation(
                ["dut_sim"], Path("/tmp/sim.log"), Path("/tmp/trace.tsv"),
                cwd=Path("/tmp/experiment"),
            )
        run_tool.assert_called_once_with(
            ["dut_sim"], Path("/tmp/sim.log"), timeout=60,
            cwd=Path("/tmp/experiment"), stdout_path=Path("/tmp/trace.tsv"),
        )
        with mock.patch.object(
            rmsnorm, "run_tool",
            side_effect=lambda command, path, **kwargs: path.write_text(
                "Verilator 5.000\n", encoding="utf-8"
            ),
        ):
            rmsnorm.tool_version("verilator", Path("/tmp/version.log"))
        self.assertEqual(run_tool.call_args.kwargs["timeout"], 60)

    def test_run_tool_kills_timed_out_process_and_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            started = time.monotonic()
            with self.assertRaises(rmsnorm.ToolTimeout):
                rmsnorm.run_tool(
                    [sys.executable, "-c", "import time; time.sleep(5)"],
                    Path(directory) / "timeout.log",
                    timeout=0.05,
                )
            self.assertLess(time.monotonic() - started, 2.0)

    def test_lut_is_lut4_plus_trellis_comb_and_sub_100_is_reportable(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "yosys.log"
            log.write_text(
                "5. Printing statistics.\n=== final ===\n"
                "5 LUT4\n7 TRELLIS_COMB\n4 TRELLIS_FF\n1 MULT18X18D\n",
                encoding="utf-8",
            )
            self.assertEqual(
                rmsnorm.parse_yosys_resources(log), {"LUT": 12, "FF": 4, "DSP": 1}
            )
            report = Path(directory) / "nextpnr.json"
            report.write_text(
                json.dumps({"fmax": {"clk": {"achieved": 42.5}}}), encoding="utf-8"
            )
            self.assertEqual(rmsnorm.parse_nextpnr_fmax(report), 42.5)
            with self.assertRaisesRegex(ValueError, "minimum Fmax"):
                rmsnorm.parse_nextpnr_fmax(report, minimum=50.0)

    def test_failed_measure_removes_stale_metrics_before_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            args = argparse.Namespace(experiment=experiment, top="not a top")
            with self.assertRaises(ValueError):
                rmsnorm.measure(args)
            self.assertFalse(stale.exists())

    def test_metrics_publication_is_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            path.write_text("old\n", encoding="utf-8")
            rmsnorm.write_metrics(path, {"status": "pass"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"status": "pass"})
            self.assertFalse(path.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
