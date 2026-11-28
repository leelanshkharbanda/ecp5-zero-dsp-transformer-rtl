"""Test-first contract for the immutable streaming Softmax oracle."""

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

from tools.profiles import streaming_softmax as softmax


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_REFERENCE = (
    ROOT / "tests" / "fixtures" / "streaming_softmax_uniform" / "reference.py"
)


def uniform_outputs(rows):
    return np.asarray(
        [round(256 / row.length) for row in rows for _ in row.logits],
        dtype=np.int64,
    )


def make_accuracy_trace(rows, latency=2):
    return "".join(
        f"{row.index}\t{element}\t{logit}\t{round(256 / row.length)}\t{latency}\n"
        for row in rows
        for element, logit in enumerate(row.logits)
    )


def make_stream_report(rows, latency=2):
    records = []
    row_reports = []
    valid_cycles = []
    input_offset = 0
    for row in rows:
        first_accept = input_offset
        last_accept = input_offset + row.length - 1
        first_output = last_accept + latency
        for element, logit in enumerate(row.logits):
            output_cycle = first_output + element
            probability = round(256 / row.length)
            records.append(
                [input_offset + element, row.index, element, logit,
                 output_cycle, probability]
            )
            valid_cycles.append(output_cycle)
        row_reports.append(
            {
                "row_index": row.index,
                "row_length": row.length,
                "regime": row.regime,
                "seed": row.seed,
                "first_accept_cycle": first_accept,
                "last_accept_cycle": last_accept,
                "first_output_cycle": first_output,
                "last_output_cycle": first_output + row.length - 1,
                "latency_cycles": latency,
                "output_interval_cycles": 1,
            }
        )
        input_offset += row.length
    count = input_offset
    return {
        "schema_version": 1,
        "input_count": count,
        "first_accept_cycle": 0,
        "last_accept_cycle": count - 1,
        "input_interval_cycles": 1,
        "input_valid_cycles": list(range(count)),
        "row_lengths": [row.length for row in rows],
        "rows": row_reports,
        "valid_cycles": valid_cycles,
        "records": records,
        "probe_end_cycle": max(count - 1, valid_cycles[-1]),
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
        self.assertEqual(softmax.PROFILE_NAME, "streaming_softmax")
        self.assertEqual(softmax.ROW_LENGTHS, (64, 256))
        self.assertEqual(softmax.REGIMES, ("normal", "near_zero", "outlier"))
        self.assertEqual(softmax.INPUT_WIDTH, 16)
        self.assertEqual(softmax.FIXED_POINT_SCALE, 256.0)
        self.assertEqual(softmax.EDA_TIMEOUT_SECONDS, 60)
        self.assertEqual(softmax.KL_EPSILON, 1e-12)
        self.assertEqual(
            softmax.sha256(softmax.PROFILE_PATH),
            hashlib.sha256(softmax.PROFILE_PATH.read_bytes()).hexdigest(),
        )
        args = softmax.build_parser().parse_args(["experiment", "--top", "dut"])
        self.assertEqual(args.freq, 100.0)
        self.assertEqual(args.seeds, (1,))
        self.assertIsNone(args.min_fmax)
        self.assertIsNone(args.fixture_reference)
        self.assertIsNone(args.max_kl_divergence)

    def test_nextpnr_uses_100_mhz_pressure_and_allows_timing_miss(self):
        args = softmax.build_parser().parse_args(["experiment", "--top", "dut"])
        command = softmax.make_nextpnr_command(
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
        timing = softmax.aggregate_fmax([(1, 90.0), (2, 110.0), (3, 100.0)])
        self.assertEqual(timing["median"], 100.0)
        self.assertEqual(timing["min"], 90.0)
        self.assertEqual(timing["max"], 110.0)
        self.assertEqual(timing["spread"], 20.0)
        self.assertEqual([row["seed"] for row in timing["results"]], [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            softmax.aggregate_fmax([(1, 90.0), (1, 100.0)])

    def test_seed_list_is_ordered_and_unique(self):
        self.assertEqual(softmax.parse_seed_list("1,2,3"), (1, 2, 3))
        for value in ("", "1,1", "1,-2", "1,x"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                softmax.parse_seed_list(value)


class VectorAndReferenceTests(unittest.TestCase):
    def test_vectors_are_deterministic_seeded_q8_8_and_cover_both_lengths(self):
        rows = softmax.generate_vectors()
        self.assertEqual([row.length for row in rows], [64, 64, 64, 256, 256, 256])
        self.assertEqual([row.regime for row in rows], list(softmax.REGIMES) * 2)
        self.assertEqual([row.index for row in rows], list(range(6)))
        self.assertEqual(rows, softmax.generate_vectors())
        self.assertEqual(sum(row.length for row in rows), 960)
        self.assertEqual(
            softmax.VECTOR_SEEDS,
            {
                64: {"normal": 6401, "near_zero": 6402, "outlier": 6403},
                256: {"normal": 25601, "near_zero": 25602, "outlier": 25603},
            },
        )
        for row in rows:
            with self.subTest(length=row.length, regime=row.regime):
                self.assertEqual(row.seed, softmax.VECTOR_SEEDS[row.length][row.regime])
                self.assertEqual(len(row.logits), row.length)
                self.assertTrue(all(-32768 <= value <= 32767 for value in row.logits))
        near_zero = rows[1].logits
        self.assertEqual(near_zero[:8], (0, 1, -1, 2, -2, 0, 1, -1))
        self.assertLessEqual(max(abs(value) for value in near_zero), 2)
        self.assertEqual(rows[2].logits[:8], (2048, -2048, 4096, -4096, 1024, -1024, 0, 256))
        self.assertGreater(max(abs(value) for value in rows[5].logits), 2048)

    def test_vector_file_round_trips_exact_metadata_and_codes(self):
        rows = softmax.generate_vectors()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.tsv"
            softmax.write_vectors(path, rows)
            self.assertEqual(softmax.read_vectors(path), rows)
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 961)

    def test_stable_fp64_softmax_is_shift_invariant_and_avoids_overflow(self):
        values = np.array([1000.0, 1001.0, 999.0], dtype=np.float64)
        expected = np.asarray(
            [math.exp(value - 1001.0) for value in values], dtype=np.float64
        )
        expected /= expected.sum(dtype=np.float64)
        actual = softmax.stable_softmax(values)
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=0)
        np.testing.assert_allclose(
            softmax.stable_softmax(values + 10000.0), actual, rtol=1e-15, atol=0
        )
        np.testing.assert_array_equal(softmax.stable_softmax(np.zeros(4)), np.full(4, 0.25))
        self.assertAlmostEqual(float(actual.sum(dtype=np.float64)), 1.0, places=15)

    def test_stable_softmax_rejects_bad_shapes_and_nonfinite_values(self):
        for values in (np.array([]), np.zeros((2, 2)), np.array([0.0, np.nan])):
            with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                softmax.stable_softmax(values)

    def test_default_research_reference_is_stable_fp64_not_uniform_fixture(self):
        rows = softmax.generate_vectors()
        metrics = softmax.compute_probability_metrics(uniform_outputs(rows), rows)
        for group in (
            metrics["aggregate"],
            metrics["per_length"]["64"],
            metrics["per_length"]["256"],
        ):
            self.assertGreater(group["KL_divergence"], 0.0)
            self.assertGreater(group["max_probability_error"], 0.0)
            self.assertGreater(group["probability_MSE"], 0.0)
            self.assertTrue(math.isfinite(group["KL_divergence"]))

    def test_fixture_reference_override_is_hash_bound(self):
        actual = softmax.load_fixture_reference(FIXTURE_REFERENCE)
        expected = softmax.load_reference(FIXTURE_REFERENCE)
        logits = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        np.testing.assert_array_equal(actual(logits), expected(logits))
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory) / "reference.py"
            altered.write_text(
                FIXTURE_REFERENCE.read_text(encoding="utf-8") + "\n# altered\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fixture reference|SHA-256"):
                softmax.load_fixture_reference(altered)

    def test_fixture_reference_is_explicitly_uniform_and_not_research_softmax(self):
        reference = softmax.load_reference(FIXTURE_REFERENCE)
        logits = np.array([-8.0, 0.0, 8.0], dtype=np.float64)
        np.testing.assert_array_equal(reference(logits), np.full(3, 1.0 / 3.0))
        self.assertFalse(np.allclose(reference(logits), softmax.stable_softmax(logits)))


class AccuracyMetricTests(unittest.TestCase):
    def test_kl_max_error_and_mse_match_independent_literal_calculation(self):
        row = softmax.RowVector(0, 2, "test", 1, (0, 0))
        reference = lambda values: np.array([0.25, 0.75], dtype=np.float64)
        metrics = softmax.compute_probability_metrics(
            np.array([128, 128], dtype=np.int64), (row,), reference=reference
        )
        expected_kl = 0.25 * math.log(0.25 / 0.5) + 0.75 * math.log(0.75 / 0.5)
        self.assertAlmostEqual(metrics["aggregate"]["KL_divergence"], expected_kl, places=15)
        self.assertEqual(metrics["aggregate"]["max_probability_error"], 0.25)
        self.assertEqual(metrics["aggregate"]["probability_MSE"], 0.0625)
        self.assertEqual(metrics["aggregate"]["probabilities"], 2)

    def test_per_length_and_aggregate_metrics_are_reported(self):
        rows = softmax.generate_vectors()
        outputs = uniform_outputs(rows)
        reference = softmax.load_reference(FIXTURE_REFERENCE)
        metrics = softmax.compute_probability_metrics(outputs, rows, reference=reference)
        self.assertEqual(set(metrics["per_length"]), {"64", "256"})
        self.assertEqual(metrics["per_length"]["64"]["rows"], 3)
        self.assertEqual(metrics["per_length"]["64"]["probabilities"], 192)
        self.assertEqual(metrics["per_length"]["256"]["probabilities"], 768)
        self.assertEqual(metrics["aggregate"]["rows"], 6)
        self.assertEqual(metrics["aggregate"]["probabilities"], 960)
        for group in (metrics["aggregate"], *metrics["per_length"].values()):
            self.assertEqual(group["KL_divergence"], 0.0)
            self.assertEqual(group["max_probability_error"], 0.0)
            self.assertEqual(group["probability_MSE"], 0.0)

    def test_zero_output_probability_uses_declared_finite_kl_floor(self):
        row = softmax.RowVector(0, 2, "test", 1, (0, 0))
        reference = lambda values: np.array([0.5, 0.5], dtype=np.float64)
        metrics = softmax.compute_probability_metrics(
            np.array([0, 256], dtype=np.int64), (row,), reference=reference
        )
        expected = 0.5 * math.log(0.5 / softmax.KL_EPSILON) + 0.5 * math.log(0.5)
        self.assertAlmostEqual(metrics["aggregate"]["KL_divergence"], expected, places=10)
        self.assertEqual(metrics["aggregate"]["zero_probability_count"], 1)

    def test_accuracy_limits_apply_to_aggregate_and_each_length(self):
        metrics = {
            "aggregate": {"KL_divergence": 0.1, "max_probability_error": 0.2,
                          "probability_MSE": 0.3},
            "per_length": {
                "64": {"KL_divergence": 0.01, "max_probability_error": 0.02,
                       "probability_MSE": 0.03},
                "256": {"KL_divergence": 0.4, "max_probability_error": 0.02,
                        "probability_MSE": 0.03},
            },
        }
        args = argparse.Namespace(
            max_kl_divergence=0.2,
            max_probability_error=0.2,
            max_probability_mse=0.3,
        )
        with self.assertRaisesRegex(ValueError, "256.*KL_divergence"):
            softmax.apply_accuracy_limits(metrics, args)

    def test_bad_output_codes_shapes_and_reference_values_are_rejected(self):
        row = softmax.RowVector(0, 2, "test", 1, (0, 0))
        for outputs in (np.array([0], dtype=np.int64), np.array([-1, 0]),
                        np.array([0, 257]), np.array([0.5, 1.0])):
            with self.subTest(outputs=outputs), self.assertRaises(ValueError):
                softmax.compute_probability_metrics(outputs, (row,))
        with self.assertRaises(ValueError):
            softmax.compute_probability_metrics(
                np.array([128, 128]), (row,),
                reference=lambda values: np.array([0.5, np.nan]),
            )


class TraceAndStreamProofTests(unittest.TestCase):
    def setUp(self):
        self.rows = softmax.generate_vectors()

    def parse_report(self, report):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            return softmax.parse_stream_report(path, self.rows)

    def test_accuracy_trace_accepts_all_rows_and_exact_q8_8_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(make_accuracy_trace(self.rows), encoding="utf-8")
            trace = softmax.parse_simulation(path, self.rows)
        np.testing.assert_array_equal(trace.outputs_raw, uniform_outputs(self.rows))
        np.testing.assert_array_equal(trace.latencies, np.full(960, 2))

    def test_stream_report_proves_back_to_back_ii1_and_row_output_ii1(self):
        proof = self.parse_report(make_stream_report(self.rows))
        self.assertEqual(proof["input_count"], 960)
        self.assertEqual(proof["input_interval_cycles"], 1)
        self.assertEqual(proof["idle_input_cycles"], 0)
        self.assertEqual(proof["valid_gaps"], 0)
        self.assertTrue(proof["reset_clears_valid_out"])
        self.assertEqual([row["row_length"] for row in proof["rows"]], [64, 64, 64, 256, 256, 256])
        self.assertTrue(all(row["output_interval_cycles"] == 1 for row in proof["rows"]))
        self.assertEqual(proof["latency_cycles_min"], 2)
        self.assertEqual(proof["latency_cycles_max"], 2)
        self.assertEqual(proof["reset_assertion_cycle"], 10)
        self.assertEqual(proof["reset_clearing_cycle"], 11)
        self.assertEqual(proof["reset_release_cycle"], 12)

    def test_stream_and_accuracy_outputs_and_latencies_cross_check(self):
        proof = self.parse_report(make_stream_report(self.rows))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(make_accuracy_trace(self.rows), encoding="utf-8")
            trace = softmax.parse_simulation(path, self.rows)
        softmax.validate_stream_against_accuracy(proof, trace, self.rows)
        stale = copy.deepcopy(proof)
        record = list(stale["records"][0])
        record[5] += 1
        stale["records"][0] = tuple(record)
        with self.assertRaisesRegex(ValueError, "misaligned|accuracy"):
            softmax.validate_stream_against_accuracy(stale, trace, self.rows)

    def test_rejects_dropped_and_duplicate_elements(self):
        dropped = make_stream_report(self.rows)
        dropped["records"].pop(3)
        with self.assertRaisesRegex(ValueError, "records|dropped"):
            self.parse_report(dropped)
        duplicate = make_stream_report(self.rows)
        duplicate["records"][3] = duplicate["records"][2].copy()
        with self.assertRaisesRegex(ValueError, "duplicate|element|misaligned"):
            self.parse_report(duplicate)

    def test_rejects_valid_gap_and_duplicate_valid_cycle(self):
        gap = make_stream_report(self.rows)
        del gap["valid_cycles"][2]
        with self.assertRaisesRegex(ValueError, "valid gaps|valid-cycle"):
            self.parse_report(gap)
        duplicate = make_stream_report(self.rows)
        duplicate["valid_cycles"][2] = duplicate["valid_cycles"][1]
        with self.assertRaisesRegex(ValueError, "valid gaps|valid-cycle"):
            self.parse_report(duplicate)

    def test_rejects_idle_inputs_and_non_ii1_claim(self):
        idle = make_stream_report(self.rows)
        del idle["input_valid_cycles"][2]
        with self.assertRaisesRegex(ValueError, "input-valid|idle|II=1"):
            self.parse_report(idle)
        claim = make_stream_report(self.rows)
        claim["input_interval_cycles"] = 2
        with self.assertRaisesRegex(ValueError, "II=1"):
            self.parse_report(claim)

    def test_rejects_reset_not_clearing_or_incomplete_reset_evidence(self):
        for key in (
            "active_low", "synchronous", "valid_out_low_after_assertion",
            "valid_out_low_after_release", "cleared_inflight_valid",
            "valid_before_assertion",
        ):
            report = make_stream_report(self.rows)
            report["reset"][key] = False
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "reset"):
                self.parse_report(report)
        report = make_stream_report(self.rows)
        del report["reset"]["clearing_cycle"]
        with self.assertRaisesRegex(ValueError, "reset"):
            self.parse_report(report)

    def test_rejects_wrong_row_length_and_row_boundary(self):
        wrong = make_stream_report(self.rows)
        wrong["row_lengths"][0] = 65
        with self.assertRaisesRegex(ValueError, "row length|row-length"):
            self.parse_report(wrong)
        dropped_input = make_stream_report(self.rows)
        dropped_input["records"].pop(0)
        with self.assertRaisesRegex(ValueError, "records|dropped"):
            self.parse_report(dropped_input)
        short_row = make_stream_report(self.rows)
        short_row["rows"][0]["last_accept_cycle"] -= 1
        with self.assertRaisesRegex(ValueError, "row|input|accept"):
            self.parse_report(short_row)
        wrong_summary = make_stream_report(self.rows)
        wrong_summary["rows"][0]["row_length"] = 65
        with self.assertRaisesRegex(ValueError, "row length|row-length"):
            self.parse_report(wrong_summary)
        for path, value in (
            (("row_lengths", 0), 64.0),
            (("rows", 0, "row_length"), 64.0),
            (("rows", 0, "row_index"), False),
            (("rows", 0, "seed"), 6401.0),
        ):
            malformed = make_stream_report(self.rows)
            target = malformed
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.parse_report(malformed)
        boundary = make_stream_report(self.rows)
        boundary["records"][64][1] = 0
        with self.assertRaisesRegex(ValueError, "row|element|misaligned"):
            self.parse_report(boundary)

    def test_zero_latency_registered_row_output_is_reportable(self):
        proof = self.parse_report(make_stream_report(self.rows, latency=0))
        self.assertEqual(proof["latency_cycles_min"], 0)
        self.assertEqual(proof["latency_cycles_max"], 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            path.write_text(make_accuracy_trace(self.rows, latency=0), encoding="utf-8")
            trace = softmax.parse_simulation(path, self.rows)
        np.testing.assert_array_equal(trace.latencies, np.zeros(960, dtype=np.int64))

    def test_rejects_output_gap_premature_output_and_stale_row_order(self):
        gap = make_stream_report(self.rows)
        gap["records"][2][4] += 1
        gap["rows"][0]["last_output_cycle"] += 1
        gap["valid_cycles"][2] += 1
        with self.assertRaisesRegex(ValueError, "output gap|contiguous"):
            self.parse_report(gap)
        premature = make_stream_report(self.rows, latency=-1)
        with self.assertRaisesRegex(ValueError, "premature|before|latency"):
            self.parse_report(premature)
        stale = make_stream_report(self.rows)
        stale["records"][64][4] = stale["records"][63][4]
        with self.assertRaisesRegex(ValueError, "order|overlap|misaligned"):
            self.parse_report(stale)

    def test_rejects_reset_cycle_order_that_does_not_prove_synchronous_edge(self):
        for assertion, clearing, release in ((10, 12, 13), (10, 11, 11), (11, 10, 12)):
            report = make_stream_report(self.rows)
            report["reset"].update(
                assertion_cycle=assertion, clearing_cycle=clearing, release_cycle=release
            )
            with self.subTest(cycles=(assertion, clearing, release)):
                with self.assertRaisesRegex(ValueError, "reset"):
                    self.parse_report(report)

    def test_accuracy_trace_rejects_dropped_duplicate_and_bad_codes(self):
        first_logit = self.rows[0].logits[0]
        cases = (
            (f"0\t0\t{first_logit}\t4\t2\n", "expected 960"),
            (f"0\t0\t{first_logit}\t4\t2\n0\t0\t{first_logit}\t4\t2\n", "dropped|duplicate|expected 960"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.tsv"
            for text, message in cases:
                path.write_text(text, encoding="utf-8")
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    softmax.parse_simulation(path, self.rows)
            lines = make_accuracy_trace(self.rows).splitlines()
            lines[0] = f"0\t0\t{first_logit}\t257\t2"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "probability|output"):
                softmax.parse_simulation(path, self.rows)


class ToolAndPublicationTests(unittest.TestCase):
    def test_eda_simulation_and_version_calls_propagate_60_second_timeout(self):
        with mock.patch.object(softmax, "run_tool") as run_tool:
            softmax.run_eda(["yosys", "-V"], Path("/tmp/yosys.log"))
        run_tool.assert_called_once_with(
            ["yosys", "-V"], Path("/tmp/yosys.log"), timeout=60, cwd=None
        )
        with mock.patch.object(softmax, "run_tool") as run_tool:
            softmax.run_simulation(
                ["dut_sim"], Path("/tmp/sim.log"), Path("/tmp/trace.tsv"),
                cwd=Path("/tmp/experiment"),
            )
        run_tool.assert_called_once_with(
            ["dut_sim"], Path("/tmp/sim.log"), timeout=60,
            cwd=Path("/tmp/experiment"), stdout_path=Path("/tmp/trace.tsv"),
        )
        with mock.patch.object(
            softmax, "run_tool",
            side_effect=lambda command, path, **kwargs: path.write_text(
                "Verilator 5.000\n", encoding="utf-8"
            ),
        ):
            softmax.tool_version("verilator", Path("/tmp/version.log"))
        self.assertEqual(run_tool.call_args.kwargs["timeout"], 60)

    def test_run_tool_kills_timed_out_process_and_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            started = time.monotonic()
            with self.assertRaises(softmax.ToolTimeout):
                softmax.run_tool(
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
                softmax.parse_yosys_resources(log), {"LUT": 12, "FF": 4, "DSP": 1}
            )
            report = Path(directory) / "nextpnr.json"
            report.write_text(
                json.dumps({"fmax": {"clk": {"achieved": 42.5}}}), encoding="utf-8"
            )
            self.assertEqual(softmax.parse_nextpnr_fmax(report), 42.5)
            with self.assertRaisesRegex(ValueError, "minimum Fmax"):
                softmax.parse_nextpnr_fmax(report, minimum=50.0)

    def test_failed_measure_removes_stale_metrics_before_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            args = argparse.Namespace(experiment=experiment, top="not a top")
            with self.assertRaises(ValueError):
                softmax.measure(args)
            self.assertFalse(stale.exists())

    def test_metrics_publication_is_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            path.write_text("old\n", encoding="utf-8")
            softmax.write_metrics(path, {"status": "pass"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"status": "pass"})
            self.assertFalse(path.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
