import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from tools.profiles import q610_single as q610


class ProfileContractTests(unittest.TestCase):
    def test_q610_scale_exhaustive_domain_and_profile_hash(self):
        self.assertEqual(q610.PROFILE_NAME, "q610_single")
        self.assertEqual(q610.FIXED_POINT_SCALE, 1024.0)
        self.assertEqual(q610.VECTOR_COUNT, 65536)
        self.assertEqual(q610.ACTIVE_RANGE, (-8.0, 8.0))
        self.assertEqual(q610.DWMSE_SIGMA, 1.5)
        self.assertEqual(q610.EDA_TIMEOUT_SECONDS, 60)
        self.assertEqual(
            q610.sha256(q610.PROFILE_PATH),
            hashlib.sha256(q610.PROFILE_PATH.read_bytes()).hexdigest(),
        )

    def test_nextpnr_defaults_to_100_mhz_without_speed_predicate(self):
        args = q610.build_parser().parse_args(["experiment", "--top", "dut"])
        self.assertEqual(args.freq, 100.0)
        self.assertIsNone(args.min_fmax)
        command = q610.make_nextpnr_command(
            args, Path("/tmp/synth.json"), Path("/tmp/baseline.config"),
            Path("/tmp/report.json"),
        )
        self.assertEqual(command[command.index("--freq") + 1], "100.0")
        self.assertIn("--25k", command)

    def test_nextpnr_reports_timing_miss_without_relaxing_frequency(self):
        args = q610.build_parser().parse_args(
            ["experiment", "--top", "dut", "--freq", "100.0"]
        )
        command = q610.make_nextpnr_command(
            args, Path("/tmp/synth.json"), Path("/tmp/baseline.config"),
            Path("/tmp/report.json"),
        )
        self.assertIn("--timing-allow-fail", command)
        self.assertEqual(command[command.index("--freq") + 1], "100.0")
        self.assertIsNone(args.min_fmax)


class AccuracyTests(unittest.TestCase):
    def test_q610_scaling_changes_real_values_by_1024(self):
        inputs = np.array([-1024, 0, 1024], dtype=np.int64)
        metrics = q610.compute_error_metrics(
            inputs, inputs.copy(), lambda values: 2.0 * values
        )
        self.assertEqual(metrics["vectors"], 3)
        self.assertEqual(metrics["active_vectors"], 3)
        self.assertAlmostEqual(metrics["active_MSE"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(metrics["full_MSE"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(metrics["active_max_abs_error"], 1.0, places=15)

    def test_dual_range_maxae_and_gaussian_weighted_dwmse(self):
        inputs = np.array([-16384, -2048, 0, 2048, 16384], dtype=np.int64)
        outputs = np.array([0, -1024, 0, 3072, 0], dtype=np.int64)
        metrics = q610.compute_error_metrics(
            inputs, outputs, lambda values: np.zeros_like(values)
        )
        self.assertEqual(metrics["active_vectors"], 3)
        self.assertAlmostEqual(metrics["active_MSE"], 10.0 / 3.0, places=15)
        self.assertAlmostEqual(metrics["full_MSE"], 2.0, places=15)
        self.assertAlmostEqual(metrics["active_max_abs_error"], 3.0, places=15)
        weight_2 = math.exp(-0.5 * (2.0 / 1.5) ** 2)
        self.assertAlmostEqual(
            metrics["active_DWMSE"], 10.0 * weight_2 / (2.0 * weight_2 + 1.0),
            places=15,
        )

    def test_dwmse_normalizes_pdf_weights_and_downweights_outliers(self):
        inputs = np.array([-3072, -1024, 0, 1024, 3072], dtype=np.int64)
        weight_1 = math.exp(-0.5 * (1.0 / 1.5) ** 2)
        weight_3 = math.exp(-0.5 * (3.0 / 1.5) ** 2)
        expected = (18.0 * weight_3 + 2.0 * weight_1) / (
            2.0 * weight_3 + 2.0 * weight_1 + 1.0
        )
        metrics = q610.compute_error_metrics(
            inputs, inputs.copy(), lambda values: np.zeros_like(values)
        )
        self.assertAlmostEqual(metrics["active_DWMSE"], expected, places=15)
        self.assertLess(metrics["active_DWMSE"], metrics["active_MSE"])

    def test_rejects_nonfinite_reference(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            q610.compute_error_metrics(
                np.array([0]), np.array([0]), lambda values: np.array([np.nan])
            )


class ResourceAndTimingTests(unittest.TestCase):
    def test_lut_is_lut4_plus_trellis_comb_in_final_stat(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "yosys.log"
            log.write_text(
                "4. Printing statistics.\n"
                "=== earlier ===\n"
                "       99   LUT4\n"
                "5. Printing statistics.\n"
                "=== final ===\n"
                "       5   LUT4\n"
                "       7   TRELLIS_COMB\n"
                "       4   TRELLIS_FF\n"
                "       1   MULT18X18D\n",
                encoding="utf-8",
            )
            self.assertEqual(
                q610.parse_yosys_resources(log),
                {"LUT": 12, "FF": 4, "DSP": 1},
            )

    def test_sub_100_fmax_is_accepted_unless_explicitly_required(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "nextpnr.json"
            report.write_text(
                json.dumps({"fmax": {"clk": {"achieved": 42.5}}}),
                encoding="utf-8",
            )
            self.assertEqual(q610.parse_nextpnr_fmax(report), 42.5)
            with self.assertRaisesRegex(ValueError, "minimum Fmax"):
                q610.parse_nextpnr_fmax(report, minimum=50.0)


class ToolFailureTests(unittest.TestCase):
    def test_run_eda_always_uses_hard_60_second_timeout(self):
        with mock.patch.object(q610, "run_tool") as run_tool:
            q610.run_eda(["yosys", "-V"], Path("/tmp/yosys.log"))
        run_tool.assert_called_once_with(
            ["yosys", "-V"], Path("/tmp/yosys.log"),
            timeout=60, cwd=None,
        )

    def test_timeout_kills_tool_and_propagates(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(q610.ToolTimeout):
                q610.run_tool(
                    [sys.executable, "-c", "import time; time.sleep(2)"],
                    Path(directory) / "tool.log",
                    timeout=0.05,
                )

    def test_nonzero_tool_exit_propagates(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "exited 7"):
                q610.run_tool(
                    [sys.executable, "-c", "raise SystemExit(7)"],
                    Path(directory) / "tool.log",
                    timeout=5,
                )

    def test_failed_measure_removes_stale_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            args = argparse.Namespace(experiment=experiment, top="not a top")
            with self.assertRaises(ValueError):
                q610.measure(args)
            self.assertFalse(stale.exists())


class AccuracyTraceTests(unittest.TestCase):
    def test_accepts_signed_records(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            trace.write_text("-2\t-2\t1\n0\t0\t1\n2\t2\t1\n", encoding="utf-8")
            inputs, outputs, latency = q610.parse_simulation(trace, expected_vectors=3)
            np.testing.assert_array_equal(inputs, [-2, 0, 2])
            np.testing.assert_array_equal(outputs, [-2, 0, 2])
            np.testing.assert_array_equal(latency, [1, 1, 1])

    def test_rejects_missing_duplicate_and_out_of_range_records(self):
        cases = (
            ("0\t0\t1\n", "expected 2"),
            ("0\t0\t1\n0\t0\t1\n", "duplicate"),
            ("32768\t0\t1\n1\t0\t1\n", "outside int16"),
            ("0\t0\t1\n1\t32768\t1\n", "outside int16"),
            ("0\t0\t1\n1\t0\t1000001\n", "latency"),
        )
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            for text, message in cases:
                with self.subTest(message=message):
                    trace.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        q610.parse_simulation(trace, expected_vectors=2)


class StreamProofTests(unittest.TestCase):
    @staticmethod
    def make_report(count=4, latency=1):
        records = []
        for index in range(count):
            value = index - 2
            records.append([index, value, index + latency, value])
        return {
            "schema_version": 1,
            "input_count": count,
            "first_accept_cycle": 0,
            "last_accept_cycle": count - 1,
            "input_interval_cycles": 1,
            "latency_cycles": latency,
            "probe_end_cycle": count - 1 + latency,
            "valid_cycles": [record[2] for record in records],
            "records": records,
            "reset": {
                "active_low": True,
                "synchronous": True,
                "valid_out_low_after_assertion": True,
                "valid_out_low_after_release": True,
                "cleared_inflight_valid": True,
            },
        }

    def parse(self, report, expected_vectors=4):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            return q610.parse_stream_report(path, expected_vectors=expected_vectors)

    def test_accepts_real_back_to_back_ii1_proof(self):
        proof = self.parse(self.make_report(latency=2))
        self.assertEqual(proof["stream_vectors"], 4)
        self.assertEqual(proof["input_interval_cycles"], 1)
        self.assertEqual(proof["latency_cycles"], 2)
        self.assertEqual(proof["valid_gaps"], 0)
        self.assertTrue(proof["reset_clears_valid_out"])

    def test_rejects_valid_gap(self):
        report = self.make_report()
        del report["valid_cycles"][1]
        with self.assertRaisesRegex(ValueError, "valid gaps|valid-cycle"):
            self.parse(report)

    def test_rejects_missing_duplicate_and_out_of_range_records(self):
        cases = []
        missing = self.make_report()
        missing["records"].pop()
        cases.append((missing, "records"))
        duplicate = self.make_report()
        duplicate["records"][1] = duplicate["records"][0].copy()
        cases.append((duplicate, "accept cycles|duplicate"))
        outside = self.make_report()
        outside["records"][0][1] = 32768
        cases.append((outside, "outside int16"))
        for report, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.parse(report)

    def test_rejects_misalignment_and_non_ii1_claims(self):
        misaligned = self.make_report()
        misaligned["records"][0][2] += 1
        with self.assertRaisesRegex(ValueError, "misaligned"):
            self.parse(misaligned)
        not_ii1 = self.make_report()
        not_ii1["input_interval_cycles"] = 2
        with self.assertRaisesRegex(ValueError, "II=1"):
            self.parse(not_ii1)
        incomplete = self.make_report()
        del incomplete["valid_cycles"]
        with self.assertRaisesRegex(ValueError, "required"):
            self.parse(incomplete)

    def test_rejects_unproven_or_failed_synchronous_reset(self):
        for key in ("active_low", "synchronous", "cleared_inflight_valid"):
            with self.subTest(key=key):
                report = self.make_report()
                report["reset"][key] = False
                with self.assertRaisesRegex(ValueError, "reset"):
                    self.parse(report)
        report = self.make_report()
        del report["reset"]["valid_out_low_after_assertion"]
        with self.assertRaisesRegex(ValueError, "reset"):
            self.parse(report)

    def test_cross_checks_stream_alignment_against_accuracy_outputs(self):
        report = self.make_report()
        proof = self.parse(report)
        inputs = np.array([-2, -1, 0, 1], dtype=np.int64)
        outputs = inputs.copy()
        latency = np.ones(4, dtype=np.int64)
        q610.validate_stream_against_accuracy(proof, inputs, outputs, latency)
        wrong = outputs.copy()
        wrong[0] = 7
        with self.assertRaisesRegex(ValueError, "misaligned"):
            q610.validate_stream_against_accuracy(proof, inputs, wrong, latency)
        with self.assertRaisesRegex(ValueError, "latency"):
            q610.validate_stream_against_accuracy(
                proof, inputs, outputs, np.full(4, 2, dtype=np.int64)
            )


if __name__ == "__main__":
    unittest.main()
