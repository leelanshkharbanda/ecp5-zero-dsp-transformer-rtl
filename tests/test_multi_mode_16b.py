"""Test-first contract for the future multi_mode_16b oracle.

The contract uses mode 0 for GELU and mode 1 for SiLU, signed Q8.8 inputs and
outputs, 65,536 accuracy inputs per mode, and a 131,072-record mixed-mode burst
that alternates mode on every accepted cycle.  The passthrough fixture is a
plumbing proof only; it is not evidence of GELU or SiLU accuracy.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from tools.profiles import multi_mode_16b as multi


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_REFERENCE = ROOT / "tests" / "fixtures" / "multi_mode_passthrough" / "reference.py"


def expected_activation_metrics(inputs_raw, modes_raw, outputs_raw):
    inputs = np.asarray(inputs_raw, dtype=np.int64).astype(np.float64) / 256.0
    outputs = np.asarray(outputs_raw, dtype=np.int64).astype(np.float64) / 256.0
    modes = np.asarray(modes_raw, dtype=np.int64)
    expected = np.empty(inputs.shape, dtype=np.float64)
    for index, value in enumerate(inputs):
        if modes[index] == 0:
            expected[index] = 0.5 * value * (1.0 + math.erf(value / math.sqrt(2.0)))
        else:
            if value >= 0:
                expected[index] = value / (1.0 + math.exp(-value))
            else:
                exponential = math.exp(value)
                expected[index] = value * exponential / (1.0 + exponential)
    active = (inputs >= -8.0) & (inputs <= 8.0)
    squared_error = np.square(outputs - expected)
    weights = np.exp(-0.5 * np.square(inputs[active] / 1.5))
    return {
        "vectors": int(inputs.size),
        "active_vectors": int(np.count_nonzero(active)),
        "active_MSE": float(np.mean(squared_error[active], dtype=np.float64)),
        "full_MSE": float(np.mean(squared_error, dtype=np.float64)),
        "active_max_abs_error": float(np.max(np.abs((outputs - expected)[active]))),
        "full_max_abs_error": float(np.max(np.abs(outputs - expected))),
        "active_DWMSE": float(
            np.sum(squared_error[active] * weights, dtype=np.float64)
            / np.sum(weights, dtype=np.float64)
        ),
        "dwmse_sigma": 1.5,
    }


class ProfileContractTests(unittest.TestCase):
    def test_mode_scale_domain_hash_and_timeout_constants(self):
        self.assertEqual(multi.PROFILE_NAME, "multi_mode_16b")
        self.assertEqual(multi.INPUT_WIDTH, 16)
        self.assertEqual(multi.VECTOR_COUNT, 65536)
        self.assertEqual(multi.FIXED_POINT_SCALE, 256.0)
        self.assertEqual(multi.ACTIVE_RANGE, (-8.0, 8.0))
        self.assertEqual(multi.DWMSE_SIGMA, 1.5)
        self.assertEqual(multi.EDA_TIMEOUT_SECONDS, 60)
        self.assertEqual(
            multi.sha256(multi.PROFILE_PATH),
            hashlib.sha256(multi.PROFILE_PATH.read_bytes()).hexdigest(),
        )

    def test_nextpnr_defaults_to_100_mhz_without_speed_predicate(self):
        args = multi.build_parser().parse_args(["experiment", "--top", "dut"])
        self.assertEqual(args.freq, 100.0)
        self.assertIsNone(args.min_fmax)
        command = multi.make_nextpnr_command(
            args,
            Path("/tmp/synth.json"),
            Path("/tmp/baseline.config"),
            Path("/tmp/report.json"),
        )
        self.assertEqual(command[command.index("--freq") + 1], "100.0")
        self.assertIn("--25k", command)

    def test_nextpnr_reports_timing_miss_without_relaxing_frequency(self):
        args = multi.build_parser().parse_args(
            ["experiment", "--top", "dut", "--freq", "100.0"]
        )
        command = multi.make_nextpnr_command(
            args, Path("/tmp/synth.json"), Path("/tmp/baseline.config"),
            Path("/tmp/report.json"),
        )
        self.assertIn("--timing-allow-fail", command)
        self.assertEqual(command[command.index("--freq") + 1], "100.0")
        self.assertIsNone(args.min_fmax)


class ReferenceAndAccuracyTests(unittest.TestCase):
    def test_mode_zero_gelu_and_mode_one_silu_are_independent_fp64_references(self):
        values = np.array(
            [-1000.0, -8.0, -1.0, -0.0, 0.0, 0.5, 1.0, 8.0, 1000.0],
            dtype=np.float64,
        )
        expected_gelu = np.array(
            [0.5 * value * (1.0 + math.erf(value / math.sqrt(2.0))) for value in values],
            dtype=np.float64,
        )
        expected_silu = np.array(
            [
                value / (1.0 + math.exp(-value))
                if value >= 0.0
                else value * math.exp(value) / (1.0 + math.exp(value))
                for value in values
            ],
            dtype=np.float64,
        )
        gelu = multi.reference_gelu(values)
        silu = multi.reference_silu(values)
        self.assertEqual(gelu.dtype, np.float64)
        self.assertEqual(silu.dtype, np.float64)
        np.testing.assert_allclose(gelu, expected_gelu, rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(silu, expected_silu, rtol=1e-15, atol=1e-15)
        self.assertTrue(np.all(np.isfinite(silu)))
        self.assertNotAlmostEqual(float(gelu[6]), float(silu[6]), places=3)

        modes = np.array([0, 1, 0, 1], dtype=np.int64)
        selected_inputs = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
        selected = multi.reference(selected_inputs, modes)
        np.testing.assert_allclose(
            selected,
            np.array([expected_gelu[2], expected_silu[2], expected_gelu[6], expected_silu[6]]),
            rtol=1e-15,
            atol=1e-15,
        )

    def test_fixture_reference_is_a_mode_selected_plumbing_reference_only(self):
        reference = multi.load_reference(FIXTURE_REFERENCE)
        values = np.array([-1.0, 1.0], dtype=np.float64)
        modes = np.array([0, 1], dtype=np.int64)
        np.testing.assert_array_equal(reference(values, modes), [-1.0, 257.0 / 256.0])
        self.assertNotEqual(
            float(reference(values, modes)[0]),
            float(multi.reference_gelu(values)[0]),
        )

    def test_q8_8_scaling_and_per_mode_aggregate_accuracy_metrics(self):
        inputs = np.array(
            [-32768, -2048, -256, 0, 256, 2048, 32767, -512, 512, 1024],
            dtype=np.int64,
        )
        modes = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        outputs = np.array(
            [0, 0, 1, 256, -256, 512, 32767, -256, 0, 512],
            dtype=np.int64,
        )
        result = multi.compute_error_metrics(inputs, modes, outputs)
        self.assertEqual(set(result), {"aggregate", "per_mode"})
        self.assertEqual(set(result["per_mode"]), {"gelu", "silu"})

        selections = {
            "aggregate": np.ones(inputs.size, dtype=bool),
            "gelu": modes == 0,
            "silu": modes == 1,
        }
        for name, selection in selections.items():
            with self.subTest(metrics=name):
                expected = expected_activation_metrics(
                    inputs[selection], modes[selection], outputs[selection]
                )
                actual = result["aggregate"] if name == "aggregate" else result["per_mode"][name]
                for key, value in expected.items():
                    if isinstance(value, int):
                        self.assertEqual(actual[key], value, key)
                    else:
                        self.assertAlmostEqual(actual[key], value, places=15, msg=key)

    def test_active_range_is_inclusive_and_dwmse_downweights_outliers(self):
        inputs = np.array([-2048, -256, 0, 256, 2048, 32767], dtype=np.int64)
        modes = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
        outputs = inputs.copy()
        result = multi.compute_error_metrics(inputs, modes, outputs)["aggregate"]
        self.assertEqual(result["active_vectors"], 5)
        self.assertLess(result["active_DWMSE"], result["active_MSE"])

    def test_rejects_ignored_or_invalid_modes_and_bad_shapes(self):
        inputs = np.array([-256, 0, 256, 512], dtype=np.int64)
        outputs = np.zeros(4, dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "mode"):
            multi.compute_error_metrics(inputs, np.zeros(4, dtype=np.int64), outputs)
        with self.assertRaisesRegex(ValueError, "mode"):
            multi.compute_error_metrics(
                inputs, np.array([0, 1, 2, 1], dtype=np.int64), outputs
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            multi.compute_error_metrics(
                inputs, np.array([0, 1, 0, 1], dtype=np.int64), outputs[:-1]
            )
        with self.assertRaisesRegex(ValueError, "nonempty"):
            multi.compute_error_metrics(
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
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
                multi.parse_yosys_resources(log),
                {"LUT": 12, "FF": 4, "DSP": 1},
            )

    def test_sub_100_fmax_is_reportable_unless_explicitly_required(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "nextpnr.json"
            report.write_text(
                json.dumps({"fmax": {"clk": {"achieved": 42.5}}}),
                encoding="utf-8",
            )
            self.assertEqual(multi.parse_nextpnr_fmax(report), 42.5)
            with self.assertRaisesRegex(ValueError, "minimum Fmax"):
                multi.parse_nextpnr_fmax(report, minimum=50.0)

    def test_eda_and_simulation_paths_propagate_hard_60_second_timeout(self):
        with mock.patch.object(multi, "run_tool") as run_tool:
            multi.run_eda(["yosys", "-V"], Path("/tmp/yosys.log"))
        run_tool.assert_called_once_with(
            ["yosys", "-V"], Path("/tmp/yosys.log"), timeout=60, cwd=None
        )

        with mock.patch.object(multi, "run_tool") as run_tool:
            multi.run_simulation(
                ["dut_sim"],
                Path("/tmp/simulation.log"),
                Path("/tmp/trace.tsv"),
                cwd=Path("/tmp/experiment"),
            )
        run_tool.assert_called_once_with(
            ["dut_sim"],
            Path("/tmp/simulation.log"),
            timeout=60,
            cwd=Path("/tmp/experiment"),
            stdout_path=Path("/tmp/trace.tsv"),
        )

    def test_timeout_kills_tool_and_propagates(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(multi.ToolTimeout):
                multi.run_tool(
                    [sys.executable, "-c", "import time; time.sleep(2)"],
                    Path(directory) / "tool.log",
                    timeout=0.05,
                )

    def test_failed_measure_removes_stale_metrics_before_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            args = argparse.Namespace(experiment=experiment, top="not a top")
            with self.assertRaises(ValueError):
                multi.measure(args)
            self.assertFalse(stale.exists())


class AccuracyTraceTests(unittest.TestCase):
    @staticmethod
    def write_trace(path, inputs, modes, outputs, latencies):
        rows = [
            f"{mode}\t{input_value}\t{output_value}\t{latency}\n"
            for mode, input_value, output_value, latency in zip(
                modes, inputs, outputs, latencies
            )
        ]
        path.write_text("".join(rows), encoding="utf-8")

    def test_accepts_signed_mode_input_output_latency_records(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            self.write_trace(
                trace,
                [-2, -2, -1, -1],
                [0, 1, 0, 1],
                [-2, -1, -1, -2],
                [2, 2, 2, 2],
            )
            inputs, modes, outputs, latencies = multi.parse_simulation(
                trace, expected_vectors=4
            )
            np.testing.assert_array_equal(inputs, [-2, -2, -1, -1])
            np.testing.assert_array_equal(modes, [0, 1, 0, 1])
            np.testing.assert_array_equal(outputs, [-2, -1, -1, -2])
            np.testing.assert_array_equal(latencies, [2, 2, 2, 2])

    def test_default_trace_contract_is_exhaustive_for_each_mode(self):
        inputs = np.arange(-32768, 32768, dtype=np.int64)
        modes = np.concatenate(
            [np.zeros(65536, dtype=np.int64), np.ones(65536, dtype=np.int64)]
        )
        all_inputs = np.concatenate([inputs, inputs])
        outputs = np.bitwise_xor(all_inputs, modes)
        latencies = np.zeros(131072, dtype=np.int64)
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            self.write_trace(trace, all_inputs, modes, outputs, latencies)
            parsed_inputs, parsed_modes, parsed_outputs, parsed_latencies = (
                multi.parse_simulation(trace)
            )
        np.testing.assert_array_equal(parsed_inputs, all_inputs)
        np.testing.assert_array_equal(parsed_modes, modes)
        np.testing.assert_array_equal(parsed_outputs, outputs)
        np.testing.assert_array_equal(parsed_latencies, latencies)
        for mode in (0, 1):
            self.assertEqual(int(np.count_nonzero(parsed_modes == mode)), 65536)
            np.testing.assert_array_equal(
                np.sort(parsed_inputs[parsed_modes == mode]), inputs
            )

    def test_rejects_missing_duplicate_ignored_mode_and_invalid_records(self):
        cases = (
            ("0\t0\t0\t2\n1\t1\t1\t2\n0\t2\t2\t2\n", "expected|records|vectors"),
            (
                "0\t0\t0\t2\n1\t1\t1\t2\n0\t0\t0\t2\n1\t1\t1\t2\n",
                "duplicate",
            ),
            ("0\t0\t0\t2\n0\t1\t1\t2\n0\t2\t2\t2\n0\t3\t3\t2\n", "mode"),
            ("0\t0\t0\t2\n2\t1\t1\t2\n0\t2\t2\t2\n1\t3\t3\t2\n", "mode"),
            ("0\t32768\t0\t2\n1\t1\t1\t2\n0\t2\t2\t2\n1\t3\t3\t2\n", "int16"),
            ("0\t0\t0\t-1\n1\t1\t1\t2\n0\t2\t2\t2\n1\t3\t3\t2\n", "latency"),
        )
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            for text, message in cases:
                with self.subTest(message=message):
                    trace.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        multi.parse_simulation(trace, expected_vectors=4)


class StreamProofTests(unittest.TestCase):
    @staticmethod
    def make_report(count=4, latency=2):
        records = []
        for index in range(count):
            mode = index % 2
            input_value = (
                index // 2 - 32768 if count == 131072 else index // 2 - 2
            )
            records.append(
                [index, mode, input_value, index + latency, input_value ^ mode]
            )
        return {
            "schema_version": 1,
            "input_count": count,
            "first_accept_cycle": 0,
            "last_accept_cycle": count - 1,
            "input_interval_cycles": 1,
            "input_valid_cycles": list(range(count)),
            "latency_cycles": latency,
            "probe_end_cycle": count - 1 + latency,
            "valid_cycles": list(range(latency, latency + count)),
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
            return multi.parse_stream_report(path, expected_vectors=expected_vectors)

    def test_accepts_interleaved_back_to_back_ii1_proof(self):
        proof = self.parse(self.make_report())
        self.assertEqual(proof["stream_vectors"], 4)
        self.assertEqual(proof["input_interval_cycles"], 1)
        self.assertEqual(proof["latency_cycles"], 2)
        self.assertEqual(proof["valid_gaps"], 0)
        self.assertEqual(proof["idle_input_cycles"], 0)
        self.assertTrue(proof["interleaved"])
        self.assertTrue(proof["reset_clears_valid_out"])

    def test_default_stream_is_exhaustive_per_mode_with_no_idle_draining(self):
        count = 131072
        latency = 2
        report = self.make_report(count=count, latency=latency)
        proof = self.parse(report, expected_vectors=count)
        self.assertEqual(proof["stream_vectors"], count)
        self.assertEqual(proof["mode_counts"], {0: 65536, 1: 65536})
        self.assertTrue(proof["exhaustive_per_mode"])
        self.assertTrue(proof["interleaved"])
        self.assertTrue(proof["back_to_back"])
        self.assertEqual(proof["input_interval_cycles"], 1)
        self.assertEqual(proof["idle_input_cycles"], 0)
        self.assertEqual(proof["valid_gaps"], 0)
        self.assertEqual(proof["first_accept_cycle"], 0)
        self.assertEqual(proof["last_accept_cycle"], count - 1)
        self.assertEqual(proof["probe_end_cycle"], count - 1 + latency)
        self.assertEqual(proof["input_valid_cycles"], list(range(count)))
        self.assertEqual(proof["valid_cycles"], list(range(latency, latency + count)))
        modes = np.asarray([record[1] for record in proof["records"]], dtype=np.int64)
        inputs = np.asarray([record[2] for record in proof["records"]], dtype=np.int64)
        np.testing.assert_array_equal(modes, np.arange(count, dtype=np.int64) % 2)
        exhaustive = np.arange(-32768, 32768, dtype=np.int64)
        for mode in (0, 1):
            np.testing.assert_array_equal(np.sort(inputs[modes == mode]), exhaustive)

    def test_rejects_valid_gaps(self):
        report = self.make_report()
        del report["valid_cycles"][1]
        with self.assertRaisesRegex(ValueError, "valid gaps|valid-cycle"):
            self.parse(report)

    def test_rejects_missing_and_duplicate_records(self):
        missing = self.make_report()
        missing["records"].pop()
        with self.assertRaisesRegex(ValueError, "records|input_count"):
            self.parse(missing)

        duplicate = self.make_report()
        duplicate["records"][1] = duplicate["records"][0].copy()
        with self.assertRaisesRegex(ValueError, "accept cycles|duplicate|interleav"):
            self.parse(duplicate)

    def test_rejects_ignored_mode_and_non_interleaved_stream(self):
        report = self.make_report()
        report["records"][1][1] = 0
        with self.assertRaisesRegex(ValueError, "mode|interleav|duplicate"):
            self.parse(report)

    def test_rejects_non_ii1_accepts_and_idle_input_evidence(self):
        not_ii1 = self.make_report()
        not_ii1["input_interval_cycles"] = 2
        with self.assertRaisesRegex(ValueError, "II=1"):
            self.parse(not_ii1)

        idle = self.make_report()
        del idle["input_valid_cycles"][1]
        with self.assertRaisesRegex(ValueError, "input-valid|idle|II=1"):
            self.parse(idle)

    def test_rejects_misaligned_output_cycle(self):
        report = self.make_report()
        report["records"][0][3] += 1
        with self.assertRaisesRegex(ValueError, "misaligned"):
            self.parse(report)

    def test_rejects_unproven_or_failed_synchronous_reset(self):
        for key in (
            "active_low",
            "synchronous",
            "valid_out_low_after_assertion",
            "valid_out_low_after_release",
            "cleared_inflight_valid",
        ):
            with self.subTest(key=key):
                report = self.make_report()
                report["reset"][key] = False
                with self.assertRaisesRegex(ValueError, "reset"):
                    self.parse(report)
        report = self.make_report()
        del report["reset"]["cleared_inflight_valid"]
        with self.assertRaisesRegex(ValueError, "reset"):
            self.parse(report)

    def test_cross_checks_mode_output_alignment_and_latency_against_accuracy(self):
        proof = self.parse(self.make_report())
        inputs = np.array([-2, -2, -1, -1], dtype=np.int64)
        modes = np.array([0, 1, 0, 1], dtype=np.int64)
        outputs = np.bitwise_xor(inputs, modes)
        latencies = np.full(4, 2, dtype=np.int64)
        multi.validate_stream_against_accuracy(
            proof, inputs, modes, outputs, latencies
        )

        stale = copy.deepcopy(proof)
        record = list(stale["records"][0])
        record[4] += 1
        stale["records"][0] = tuple(record)
        with self.assertRaisesRegex(ValueError, "misaligned|output"):
            multi.validate_stream_against_accuracy(
                stale, inputs, modes, outputs, latencies
            )

        wrong_mode = copy.deepcopy(proof)
        record = list(wrong_mode["records"][0])
        record[1] = 1
        wrong_mode["records"][0] = tuple(record)
        with self.assertRaisesRegex(ValueError, "mode|domain|misaligned"):
            multi.validate_stream_against_accuracy(
                wrong_mode, inputs, modes, outputs, latencies
            )

        with self.assertRaisesRegex(ValueError, "latency"):
            multi.validate_stream_against_accuracy(
                proof, inputs, modes, outputs, np.full(4, 3, dtype=np.int64)
            )


if __name__ == "__main__":
    unittest.main()
