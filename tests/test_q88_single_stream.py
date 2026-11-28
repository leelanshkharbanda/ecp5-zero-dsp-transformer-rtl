"""Test-first contract for the Q8.8 exhaustive reset/II=1 multi-seed oracle."""

import argparse
from contextlib import contextmanager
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

from tools.profiles import q88_single_stream as q88


class ProfileContractTests(unittest.TestCase):
    def test_q88_scale_exhaustive_domain_profile_hash_and_timeout(self):
        self.assertEqual(q88.PROFILE_NAME, "q88_single_stream")
        self.assertEqual(q88.INPUT_WIDTH, 16)
        self.assertEqual(q88.VECTOR_COUNT, 65536)
        self.assertEqual(q88.FIXED_POINT_SCALE, 256.0)
        self.assertEqual(q88.ACTIVE_RANGE, (-8.0, 8.0))
        self.assertEqual(q88.DWMSE_SIGMA, 1.5)
        self.assertEqual(q88.EDA_TIMEOUT_SECONDS, 60)
        self.assertEqual(
            q88.sha256(q88.PROFILE_PATH),
            hashlib.sha256(q88.PROFILE_PATH.read_bytes()).hexdigest(),
        )

    def test_seed_list_is_predeclared_ordered_unique_and_nonnegative(self):
        self.assertEqual(q88.parse_seed_list("1,2,3"), (1, 2, 3))
        self.assertEqual(q88.parse_seed_list(" 3, 1 "), (3, 1))
        for value in ("", "1,,2", "-1", "1,1", "1.5", "a"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "seed"):
                    q88.parse_seed_list(value)

    def test_nextpnr_defaults_to_100_mhz_without_speed_predicate(self):
        args = q88.build_parser().parse_args(["experiment", "--top", "dut"])
        self.assertEqual(args.freq, 100.0)
        self.assertEqual(args.seeds, (1,))
        self.assertIsNone(args.min_fmax)
        command = q88.make_nextpnr_command(
            args,
            Path("/tmp/synth.json"),
            Path("/tmp/seed-1.config"),
            Path("/tmp/seed-1-report.json"),
        )
        self.assertEqual(command[command.index("--freq") + 1], "100.0")
        self.assertEqual(command[command.index("--seed") + 1], "1")
        self.assertIn("--25k", command)

    def test_nextpnr_command_uses_each_predeclared_seed(self):
        args = q88.build_parser().parse_args(
            ["experiment", "--top", "dut", "--seeds", "1,2,3"]
        )
        for seed in args.seeds:
            command = q88.make_nextpnr_command(
                args,
                Path("/tmp/synth.json"),
                Path(f"/tmp/seed-{seed}.config"),
                Path(f"/tmp/seed-{seed}-report.json"),
                seed=seed,
            )
            self.assertEqual(command[command.index("--seed") + 1], str(seed))
            self.assertEqual(command[command.index("--json") + 1], "/tmp/synth.json")

    def test_nextpnr_reports_timing_miss_without_relaxing_frequency(self):
        args = q88.build_parser().parse_args(
            ["experiment", "--top", "dut", "--freq", "100.0", "--seeds", "1"]
        )
        command = q88.make_nextpnr_command(
            args,
            Path("/tmp/synth.json"),
            Path("/tmp/seed-1.config"),
            Path("/tmp/seed-1-report.json"),
        )
        self.assertIn("--timing-allow-fail", command)
        self.assertEqual(command[command.index("--freq") + 1], "100.0")
        self.assertIsNone(args.min_fmax)


class AccuracyTests(unittest.TestCase):
    def test_q88_scaling_changes_real_values_by_256(self):
        inputs = np.array([-256, 0, 256], dtype=np.int64)
        metrics = q88.compute_error_metrics(
            inputs, inputs.copy(), lambda values: 2.0 * values
        )
        self.assertEqual(metrics["vectors"], 3)
        self.assertEqual(metrics["active_vectors"], 3)
        self.assertAlmostEqual(metrics["active_MSE"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(metrics["full_MSE"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(metrics["active_max_abs_error"], 1.0, places=15)

    def test_dual_range_maxae_and_gaussian_weighted_dwmse(self):
        inputs = np.array([-32768, -2048, -256, 0, 256, 2048, 32767], dtype=np.int64)
        outputs = np.array([0, -256, 0, 0, 512, 0, 0], dtype=np.int64)
        metrics = q88.compute_error_metrics(
            inputs, outputs, lambda values: np.zeros_like(values)
        )
        self.assertEqual(metrics["active_vectors"], 5)
        self.assertAlmostEqual(metrics["active_MSE"], 1.0, places=15)
        expected_full_mse = float(np.mean(np.square(outputs.astype(np.float64) / 256.0)))
        self.assertAlmostEqual(metrics["full_MSE"], expected_full_mse, places=15)
        self.assertAlmostEqual(metrics["active_max_abs_error"], 2.0, places=15)
        weight_1 = math.exp(-0.5 * (1.0 / 1.5) ** 2)
        weight_8 = math.exp(-0.5 * (8.0 / 1.5) ** 2)
        self.assertAlmostEqual(
            metrics["active_DWMSE"],
            (weight_8 + 4.0 * weight_1)
            / (2.0 * weight_8 + 2.0 * weight_1 + 1.0),
            places=15,
        )

    def test_active_range_is_inclusive_and_dwmse_downweights_outliers(self):
        inputs = np.array([-2049, -2048, 0, 2048, 2049], dtype=np.int64)
        metrics = q88.compute_error_metrics(
            inputs, inputs.copy(), lambda values: np.zeros_like(values)
        )
        self.assertEqual(metrics["active_vectors"], 3)
        self.assertLess(metrics["active_DWMSE"], metrics["active_MSE"])

    def test_rejects_nonfinite_reference_and_out_of_range_codes(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            q88.compute_error_metrics(
                np.array([0]), np.array([0]), lambda values: np.array([np.nan])
            )
        with self.assertRaisesRegex(ValueError, "int16"):
            q88.compute_error_metrics(
                np.array([32768]), np.array([0]), lambda values: values
            )


class ResourceAndTimingTests(unittest.TestCase):
    def test_lut_is_lut4_plus_trellis_comb_in_final_stat(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "yosys.log"
            log.write_text(
                "4. Printing statistics.\n=== earlier ===\n"
                "       99   LUT4\n"
                "5. Printing statistics.\n=== final ===\n"
                "       5   LUT4\n"
                "       7   TRELLIS_COMB\n"
                "       4   TRELLIS_FF\n"
                "       1   MULT18X18D\n",
                encoding="utf-8",
            )
            self.assertEqual(
                q88.parse_yosys_resources(log), {"LUT": 12, "FF": 4, "DSP": 1}
            )

    def test_sub_100_fmax_is_reportable_unless_explicitly_required(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "nextpnr.json"
            report.write_text(
                json.dumps({"fmax": {"clk": {"achieved": 42.5}}}),
                encoding="utf-8",
            )
            self.assertEqual(q88.parse_nextpnr_fmax(report), 42.5)
            with self.assertRaisesRegex(ValueError, "minimum Fmax"):
                q88.parse_nextpnr_fmax(report, minimum=50.0)

    def test_seed_aggregation_reports_each_result_median_min_max_and_spread(self):
        timing = q88.aggregate_fmax([(1, 90.0), (2, 110.0), (3, 100.0)])
        self.assertEqual(
            timing,
            {
                "unit": "MHz",
                "results": [
                    {"seed": 1, "Fmax": 90.0},
                    {"seed": 2, "Fmax": 110.0},
                    {"seed": 3, "Fmax": 100.0},
                ],
                "median": 100.0,
                "min": 90.0,
                "max": 110.0,
                "spread": 20.0,
            },
        )

    def test_seed_aggregation_rejects_empty_duplicate_or_invalid_results(self):
        for results in (
            [],
            [(1, 100.0), (1, 101.0)],
            [(1, 0.0)],
            [(1, float("nan"))],
            [(-1, 100.0)],
        ):
            with self.subTest(results=results):
                with self.assertRaises(ValueError):
                    q88.aggregate_fmax(results)


class ToolFailureTests(unittest.TestCase):
    def test_eda_and_simulation_paths_propagate_hard_60_second_timeout(self):
        with mock.patch.object(q88, "run_tool") as run_tool:
            q88.run_eda(["yosys", "-V"], Path("/tmp/yosys.log"))
        run_tool.assert_called_once_with(
            ["yosys", "-V"], Path("/tmp/yosys.log"), timeout=60, cwd=None
        )

        with mock.patch.object(q88, "run_tool") as run_tool:
            q88.run_simulation(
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
            with self.assertRaises(q88.ToolTimeout):
                q88.run_tool(
                    [sys.executable, "-c", "import time; time.sleep(2)"],
                    Path(directory) / "tool.log",
                    timeout=0.05,
                )

    def test_nonzero_tool_exit_propagates(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "exited 7"):
                q88.run_tool(
                    [sys.executable, "-c", "raise SystemExit(7)"],
                    Path(directory) / "tool.log",
                    timeout=5,
                )

    def test_failed_measure_removes_stale_metrics_before_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            args = argparse.Namespace(experiment=experiment, top="not a top")
            with self.assertRaises(ValueError):
                q88.measure(args)
            self.assertFalse(stale.exists())


class MeasureReuseTests(unittest.TestCase):
    def make_experiment(self, root: str):
        experiment = Path(root) / "experiment"
        (experiment / "rtl").mkdir(parents=True)
        (experiment / "tb").mkdir()
        (experiment / "rtl" / "dut.sv").write_text("module dut; endmodule\n", encoding="utf-8")
        (experiment / "tb" / "tb.cpp").write_text("int main() {}\n", encoding="utf-8")
        (experiment / "reference.py").write_text(
            "def reference(values): return values\n", encoding="utf-8"
        )
        args = q88.build_parser().parse_args(
            [str(experiment), "--top", "dut", "--seeds", "1,2,3"]
        )
        args.reference = experiment / "reference.py"
        return experiment, args

    @contextmanager
    def mock_pipeline(self, experiment: Path, fail_seed: int | None = None):
        eda_calls: list[list[str]] = []
        simulation_calls: list[list[str]] = []

        def fake_eda(command, log_path, cwd=None):
            eda_calls.append(command)
            log_path.write_text("$ mocked tool\n", encoding="utf-8")
            if command[0] == "yosys":
                (experiment / "obj_dir" / "synth.json").write_text("{}\n", encoding="utf-8")
            elif command[0] == "nextpnr-ecp5":
                seed = int(command[command.index("--seed") + 1])
                if seed == fail_seed:
                    raise RuntimeError(f"seed {seed} route failed")
                report = Path(command[command.index("--report") + 1])
                report.write_text(
                    json.dumps({"fmax": {"clk": {"achieved": {1: 90.0, 2: 110.0, 3: 100.0}[seed]}}}),
                    encoding="utf-8",
                )
                Path(command[command.index("--textcfg") + 1]).write_text(
                    "mock config\n", encoding="utf-8"
                )

        def fake_simulation(command, log_path, trace_path, cwd=None):
            simulation_calls.append(command)
            log_path.write_text("$ mocked simulation\n", encoding="utf-8")
            trace_path.write_text("0\t0\t1\n", encoding="utf-8")
            (experiment / "obj_dir" / "stream-report.json").write_text("{}\n", encoding="utf-8")

        stream = {
            "stream_vectors": 1,
            "unique_stream_inputs": 1,
            "first_accept_cycle": 0,
            "last_accept_cycle": 0,
            "input_interval_cycles": 1,
            "idle_input_cycles": 0,
            "latency_cycles": 1,
            "valid_gaps": 0,
            "reset_clears_valid_out": True,
        }
        accuracy = {
            "vectors": 1,
            "active_vectors": 1,
            "active_MSE": 0.0,
            "full_MSE": 0.0,
            "active_max_abs_error": 0.0,
            "full_max_abs_error": 0.0,
            "active_DWMSE": 0.0,
            "dwmse_sigma": 1.5,
        }
        with (
            mock.patch.object(q88, "load_reference", return_value=lambda values: values),
            mock.patch.object(q88, "require_tool", side_effect=lambda name: name),
            mock.patch.object(q88, "tool_version", side_effect=lambda name, path: name),
            mock.patch.object(q88, "run_eda", side_effect=fake_eda),
            mock.patch.object(q88, "run_simulation", side_effect=fake_simulation),
            mock.patch.object(
                q88,
                "parse_simulation",
                return_value=(
                    np.array([0], dtype=np.int64),
                    np.array([0], dtype=np.int64),
                    np.array([1], dtype=np.int64),
                ),
            ),
            mock.patch.object(q88, "parse_stream_report", return_value=stream),
            mock.patch.object(q88, "validate_stream_against_accuracy"),
            mock.patch.object(q88, "compute_error_metrics", return_value=accuracy),
            mock.patch.object(
                q88, "parse_yosys_resources", return_value={"LUT": 1, "FF": 2, "DSP": 0}
            ),
        ):
            yield eda_calls, simulation_calls

    def test_measure_reuses_one_simulation_and_netlist_for_each_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment, args = self.make_experiment(directory)
            with self.mock_pipeline(experiment) as (eda_calls, simulation_calls):
                metrics = q88.measure(args)
            self.assertEqual(len(simulation_calls), 1)
            self.assertEqual(sum(call[0] == "yosys" for call in eda_calls), 1)
            routes = [call for call in eda_calls if call[0] == "nextpnr-ecp5"]
            self.assertEqual(len(routes), 3)
            self.assertEqual(len({call[call.index("--json") + 1] for call in routes}), 1)
            self.assertEqual(metrics["reuse"]["simulation_runs"], 1)
            self.assertEqual(metrics["reuse"]["synthesis_runs"], 1)
            self.assertEqual(metrics["reuse"]["route_runs"], 3)
            self.assertEqual(metrics["Fmax"], 100.0)
            self.assertEqual(metrics["timing"]["spread"], 20.0)
            self.assertTrue((experiment / "metrics.json").is_file())
            self.assertFalse((experiment / "obj_dir").exists())

    def test_later_seed_failure_emits_no_metrics_and_stops_routing(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment, args = self.make_experiment(directory)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            with self.mock_pipeline(experiment, fail_seed=2) as (eda_calls, simulation_calls):
                with self.assertRaisesRegex(RuntimeError, "seed 2 route failed"):
                    q88.measure(args)
            self.assertEqual(len(simulation_calls), 1)
            self.assertEqual(sum(call[0] == "yosys" for call in eda_calls), 1)
            routes = [call for call in eda_calls if call[0] == "nextpnr-ecp5"]
            self.assertEqual(
                [call[call.index("--seed") + 1] for call in routes], ["1", "2"]
            )
            self.assertFalse(stale.exists())
            self.assertFalse((experiment / "metrics.json.tmp").exists())


class AccuracyTraceTests(unittest.TestCase):
    def test_accepts_signed_records(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            trace.write_text("-2\t-2\t1\n0\t0\t1\n2\t2\t1\n", encoding="utf-8")
            inputs, outputs, latency = q88.parse_simulation(trace, expected_vectors=3)
            np.testing.assert_array_equal(inputs, [-2, 0, 2])
            np.testing.assert_array_equal(outputs, [-2, 0, 2])
            np.testing.assert_array_equal(latency, [1, 1, 1])

    def test_default_trace_contract_is_exhaustive(self):
        inputs = np.arange(-32768, 32768, dtype=np.int64)
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.tsv"
            trace.write_text(
                "".join(f"{value}\t{value}\t1\n" for value in inputs),
                encoding="utf-8",
            )
            parsed_inputs, parsed_outputs, parsed_latencies = q88.parse_simulation(trace)
        np.testing.assert_array_equal(parsed_inputs, inputs)
        np.testing.assert_array_equal(parsed_outputs, inputs)
        np.testing.assert_array_equal(parsed_latencies, np.ones(65536, dtype=np.int64))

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
                        q88.parse_simulation(trace, expected_vectors=2)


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
            "input_valid_cycles": list(range(count)),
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
            return q88.parse_stream_report(path, expected_vectors=expected_vectors)

    def test_accepts_real_back_to_back_ii1_proof(self):
        proof = self.parse(self.make_report(latency=2))
        self.assertEqual(proof["stream_vectors"], 4)
        self.assertEqual(proof["input_interval_cycles"], 1)
        self.assertEqual(proof["latency_cycles"], 2)
        self.assertEqual(proof["idle_input_cycles"], 0)
        self.assertEqual(proof["valid_gaps"], 0)
        self.assertTrue(proof["reset_clears_valid_out"])

    def test_default_stream_is_exhaustive_with_no_idle_draining(self):
        count = 65536
        report = self.make_report(count=count, latency=1)
        for index, record in enumerate(report["records"]):
            record[1] = index - 32768
            record[3] = index - 32768
        proof = self.parse(report, expected_vectors=count)
        self.assertEqual(proof["unique_stream_inputs"], count)
        self.assertEqual(proof["input_valid_cycles"], list(range(count)))
        self.assertEqual(proof["valid_cycles"], list(range(1, count + 1)))
        self.assertEqual(proof["idle_input_cycles"], 0)

    def test_rejects_valid_gap_and_duplicate_valid_cycle(self):
        gap = self.make_report()
        del gap["valid_cycles"][1]
        with self.assertRaisesRegex(ValueError, "valid gaps|valid-cycle"):
            self.parse(gap)
        duplicate = self.make_report()
        duplicate["valid_cycles"][1] = duplicate["valid_cycles"][0]
        with self.assertRaisesRegex(ValueError, "valid gaps|valid-cycle"):
            self.parse(duplicate)

    def test_rejects_missing_duplicate_and_out_of_range_records(self):
        missing = self.make_report()
        missing["records"].pop()
        cases = [(missing, "records")]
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

    def test_rejects_misalignment_idle_inputs_and_non_ii1_claims(self):
        misaligned = self.make_report()
        misaligned["records"][0][2] += 1
        with self.assertRaisesRegex(ValueError, "misaligned"):
            self.parse(misaligned)
        idle = self.make_report()
        del idle["input_valid_cycles"][1]
        with self.assertRaisesRegex(ValueError, "input-valid|idle|II=1"):
            self.parse(idle)
        not_ii1 = self.make_report()
        not_ii1["input_interval_cycles"] = 2
        with self.assertRaisesRegex(ValueError, "II=1"):
            self.parse(not_ii1)
        incomplete = self.make_report()
        del incomplete["valid_cycles"]
        with self.assertRaisesRegex(ValueError, "required"):
            self.parse(incomplete)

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

    def test_cross_checks_stale_or_misaligned_stream_outputs_against_accuracy(self):
        report = self.make_report()
        proof = self.parse(report)
        inputs = np.array([-2, -1, 0, 1], dtype=np.int64)
        outputs = inputs.copy()
        latency = np.ones(4, dtype=np.int64)
        q88.validate_stream_against_accuracy(proof, inputs, outputs, latency)
        wrong = outputs.copy()
        wrong[0] = 7
        with self.assertRaisesRegex(ValueError, "misaligned"):
            q88.validate_stream_against_accuracy(proof, inputs, wrong, latency)
        stale = copy.deepcopy(proof)
        record = list(stale["records"][0])
        record[3] += 1
        stale["records"][0] = tuple(record)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            q88.validate_stream_against_accuracy(stale, inputs, outputs, latency)
        with self.assertRaisesRegex(ValueError, "latency"):
            q88.validate_stream_against_accuracy(
                proof, inputs, outputs, np.full(4, 2, dtype=np.int64)
            )


if __name__ == "__main__":
    unittest.main()
