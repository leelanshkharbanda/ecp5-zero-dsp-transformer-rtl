"""Behavioral contract for the immutable Q6.10 multi-mode multi-seed oracle."""

import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from tools.profiles import multi_mode_q610_stream as stream


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_REFERENCE = (
    ROOT / "tests" / "fixtures" / "multi_mode_q610_stream_passthrough" / "reference.py"
)


class ProfileContractTests(unittest.TestCase):
    def test_profile_reuses_q610_contract_with_its_own_hash(self):
        self.assertEqual(stream.PROFILE_NAME, "multi_mode_q610_stream")
        self.assertEqual(stream.INPUT_WIDTH, 16)
        self.assertEqual(stream.VECTOR_COUNT, 65536)
        self.assertEqual(stream.TOTAL_VECTORS, 131072)
        self.assertEqual(stream.FIXED_POINT_SCALE, 1024.0)
        self.assertEqual(stream.ACTIVE_RANGE, (-8.0, 8.0))
        self.assertEqual(stream.DWMSE_SIGMA, 1.5)
        self.assertEqual(stream.MODE_NAMES, {0: "gelu", 1: "silu"})
        self.assertEqual(stream.EDA_TIMEOUT_SECONDS, 60)
        self.assertEqual(
            stream.sha256(stream.PROFILE_PATH),
            hashlib.sha256(stream.PROFILE_PATH.read_bytes()).hexdigest(),
        )
        self.assertEqual(stream.BEHAVIORAL_PROFILE_NAME, "multi_mode_q610")

    def test_seed_list_is_ordered_unique_and_positive(self):
        self.assertEqual(stream.parse_seed_list("1,2,3"), (1, 2, 3))
        self.assertEqual(stream.parse_seed_list(" 3, 1 "), (3, 1))
        for value in ("", "1,,2", "0", "-1", "1,1", "01,1", "1.5", "a"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "seed"):
                    stream.parse_seed_list(value)

    def test_parser_defaults_to_seed_one_and_accepts_explicit_min_fmax(self):
        parser = stream.build_parser()
        args = parser.parse_args(["experiment", "--top", "dut"])
        self.assertEqual(args.freq, 100.0)
        self.assertEqual(args.seeds, (1,))
        self.assertIsNone(args.min_fmax)
        self.assertIsNone(args.fixture_reference)
        explicit = parser.parse_args(
            [
                "experiment",
                "--top",
                "dut",
                "--seeds",
                "3,1,2",
                "--min-fmax",
                "42.5",
            ]
        )
        self.assertEqual(explicit.seeds, (3, 1, 2))
        self.assertEqual(explicit.min_fmax, 42.5)
        self.assertNotIn("--reference", parser.format_help())

    def test_single_seed_alias_preserves_the_multi_mode_cli(self):
        args = stream.build_parser().parse_args(
            ["experiment", "--top", "dut", "--seed", "2"]
        )
        self.assertEqual(args.seeds, (2,))

    def test_nextpnr_uses_each_seed_and_one_shared_netlist(self):
        args = stream.build_parser().parse_args(
            ["experiment", "--top", "dut", "--seeds", "1,2,3"]
        )
        for seed in args.seeds:
            command = stream.make_nextpnr_command(
                args,
                Path("/tmp/synth.json"),
                Path(f"/tmp/seed-{seed}.config"),
                Path(f"/tmp/seed-{seed}-report.json"),
                seed=seed,
            )
            self.assertEqual(command[command.index("--seed") + 1], str(seed))
            self.assertEqual(command[command.index("--json") + 1], "/tmp/synth.json")
            self.assertEqual(command[command.index("--freq") + 1], "100.0")
            self.assertIn("--timing-allow-fail", command)
            self.assertIn("--25k", command)
            self.assertIn("--lpf-allow-unconstrained", command)


class AccuracyAndEvidenceTests(unittest.TestCase):
    def test_q610_scaling_and_per_mode_aggregate_metrics_are_preserved(self):
        inputs = np.array([-1024, 1024, 0, 2048, 8192, -8192], dtype=np.int64)
        modes = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
        outputs = np.array([-1024, 1025, 0, 2049, 8192, -8191], dtype=np.int64)

        def identity_with_mode_lsb(values, selected_modes):
            raw = np.rint(values * 1024.0).astype(np.int64)
            return np.where(selected_modes == 0, raw, np.bitwise_xor(raw, 1)) / 1024.0

        result = stream.compute_error_metrics(
            inputs, modes, outputs, reference_fn=identity_with_mode_lsb
        )
        self.assertEqual(set(result), {"aggregate", "per_mode"})
        self.assertEqual(set(result["per_mode"]), {"gelu", "silu"})
        for values in (result["aggregate"], *result["per_mode"].values()):
            self.assertEqual(values["active_MSE"], 0)
            self.assertEqual(values["full_MSE"], 0)
            self.assertEqual(values["active_max_abs_error"], 0)
            self.assertEqual(values["full_max_abs_error"], 0)
            self.assertEqual(values["active_DWMSE"], 0)
            self.assertEqual(values["dwmse_sigma"], 1.5)
        self.assertEqual(result["aggregate"]["active_vectors"], 6)

    def test_fixture_override_is_hash_bound_and_mode_selected(self):
        loaded = stream.load_fixture_reference(FIXTURE_REFERENCE)
        values = np.array([-1.0, 1.0], dtype=np.float64)
        modes = np.array([0, 1], dtype=np.int64)
        np.testing.assert_array_equal(loaded(values, modes), [-1.0, 1025.0 / 1024.0])
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory) / "reference.py"
            altered.write_text(
                FIXTURE_REFERENCE.read_text(encoding="utf-8") + "\n# altered\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fixture reference|SHA-256"):
                stream.load_fixture_reference(altered)

    def test_ignored_mode_is_rejected(self):
        inputs = np.array([-1024, 0, 1024, -1024, 0, 1024], dtype=np.int64)
        modes = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "ignore runtime mode"):
            stream.validate_mode_dispatch(inputs, modes, inputs.copy())
        stream.validate_mode_dispatch(
            inputs, modes, np.array([-1024, 0, 1024, -1023, 1, 1025])
        )

    def test_accuracy_limits_apply_to_aggregate_and_each_mode(self):
        accuracy = {
            "aggregate": {"active_MSE": 0.1, "full_MSE": 0.2, "active_max_abs_error": 0.3},
            "per_mode": {
                "gelu": {"active_MSE": 0.01, "full_MSE": 0.02, "active_max_abs_error": 0.03},
                "silu": {"active_MSE": 0.4, "full_MSE": 0.5, "active_max_abs_error": 0.6},
            },
        }
        args = argparse.Namespace(
            max_active_mse=0.2,
            max_full_mse=0.3,
            max_active_max_abs_error=0.4,
        )
        with self.assertRaisesRegex(ValueError, "per_mode.silu.active_MSE"):
            stream._apply_accuracy_limits(accuracy, args)

    def test_exhaustive_mixed_mode_stream_contract_is_unchanged(self):
        count = stream.TOTAL_VECTORS
        records = []
        for index in range(count):
            mode = index % 2
            input_value = index // 2 - 32768
            records.append([index, mode, input_value, index + 1, input_value ^ mode])
        report = {
            "schema_version": 1,
            "input_count": count,
            "first_accept_cycle": 0,
            "last_accept_cycle": count - 1,
            "input_interval_cycles": 1,
            "input_valid_cycles": list(range(count)),
            "latency_cycles": 1,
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
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            proof = stream.parse_stream_report(path)
        self.assertEqual(proof["stream_vectors"], 131072)
        self.assertEqual(proof["mode_counts"], {0: 65536, 1: 65536})
        self.assertTrue(proof["exhaustive_per_mode"])
        self.assertTrue(proof["interleaved"])
        self.assertTrue(proof["back_to_back"])
        self.assertEqual(proof["idle_input_cycles"], 0)
        self.assertEqual(proof["valid_gaps"], 0)
        self.assertTrue(proof["reset_clears_valid_out"])

    def test_gapped_stream_and_false_reset_evidence_are_rejected(self):
        count = 4
        report = {
            "schema_version": 1,
            "input_count": count,
            "first_accept_cycle": 0,
            "last_accept_cycle": count - 1,
            "input_interval_cycles": 1,
            "input_valid_cycles": list(range(count)),
            "latency_cycles": 1,
            "probe_end_cycle": count,
            "valid_cycles": list(range(1, count + 1)),
            "records": [
                [index, index % 2, index // 2 - 2, index + 1, (index // 2 - 2) ^ (index % 2)]
                for index in range(count)
            ],
            "reset": {
                "active_low": True,
                "synchronous": True,
                "valid_before_assertion": True,
                "valid_out_low_after_assertion": True,
                "valid_out_low_after_release": True,
                "cleared_inflight_valid": True,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream.json"
            gapped = copy.deepcopy(report)
            del gapped["valid_cycles"][1]
            path.write_text(json.dumps(gapped), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "valid-cycle|valid gaps"):
                stream.parse_stream_report(path, expected_vectors=count)
            bad_reset = copy.deepcopy(report)
            bad_reset["reset"]["cleared_inflight_valid"] = False
            path.write_text(json.dumps(bad_reset), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reset"):
                stream.parse_stream_report(path, expected_vectors=count)


class ResourceAndTimingTests(unittest.TestCase):
    def test_lut_count_and_fmax_predicate_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "yosys.log"
            log.write_text(
                "5. Printing statistics.\n"
                "       5   LUT4\n"
                "       7   TRELLIS_COMB\n"
                "       4   TRELLIS_FF\n"
                "       1   MULT18X18D\n",
                encoding="utf-8",
            )
            self.assertEqual(
                stream.parse_yosys_resources(log), {"LUT": 12, "FF": 4, "DSP": 1}
            )
            report = Path(directory) / "nextpnr.json"
            report.write_text(
                json.dumps({"fmax": {"clk": {"achieved": 42.5}}}), encoding="utf-8"
            )
            self.assertEqual(stream.parse_nextpnr_fmax(report), 42.5)
            with self.assertRaisesRegex(ValueError, "minimum Fmax"):
                stream.parse_nextpnr_fmax(report, minimum=50.0)

    def test_timing_aggregation_reports_all_seeds_median_and_spread(self):
        self.assertEqual(
            stream.aggregate_fmax([(1, 90.0), (2, 110.0), (3, 100.0)]),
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

    def test_timing_aggregation_rejects_invalid_or_duplicate_results(self):
        for results in (
            [],
            [(1, 100.0), (1, 101.0)],
            [(0, 100.0)],
            [(1, 0.0)],
            [(1, float("nan"))],
        ):
            with self.subTest(results=results):
                with self.assertRaises(ValueError):
                    stream.aggregate_fmax(results)

    def test_tool_timeout_and_stale_metrics_cleanup_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(stream.ToolTimeout):
                stream.run_tool(
                    [sys.executable, "-c", "import time; time.sleep(2)"],
                    Path(directory) / "tool.log",
                    timeout=0.05,
                )
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            args = argparse.Namespace(experiment=experiment, top="not a top")
            with self.assertRaises(ValueError):
                stream.measure(args)
            self.assertFalse(stale.exists())


class MeasureReuseTests(unittest.TestCase):
    def make_experiment(self, root: str):
        experiment = Path(root) / "experiment"
        (experiment / "rtl").mkdir(parents=True)
        (experiment / "tb").mkdir()
        (experiment / "rtl" / "dut.sv").write_text("module dut; endmodule\n", encoding="utf-8")
        (experiment / "tb" / "tb.cpp").write_text("int main() {}\n", encoding="utf-8")
        (experiment / "reference.py").write_text(
            "def reference(values, modes): return values\n", encoding="utf-8"
        )
        args = stream.build_parser().parse_args(
            [
                str(experiment),
                "--top",
                "dut",
                "--fixture-reference",
                str(experiment / "reference.py"),
                "--seeds",
                "1,2,3",
            ]
        )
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
                self.assertFalse((experiment / "metrics.json").exists())
                seed = int(command[command.index("--seed") + 1])
                if seed == fail_seed:
                    raise RuntimeError(f"seed {seed} route failed")
                report = Path(command[command.index("--report") + 1])
                report.write_text(
                    json.dumps(
                        {"fmax": {"clk": {"achieved": {1: 90.0, 2: 110.0, 3: 100.0}[seed]}}}
                    ),
                    encoding="utf-8",
                )
                Path(command[command.index("--textcfg") + 1]).write_text(
                    "mock config\n", encoding="utf-8"
                )

        def fake_simulation(command, log_path, trace_path, cwd=None):
            simulation_calls.append(command)
            log_path.write_text("$ mocked simulation\n", encoding="utf-8")
            trace_path.write_text("0\t0\t0\t1\n1\t0\t1\t1\n", encoding="utf-8")
            (experiment / "obj_dir" / "stream-report.json").write_text("{}\n", encoding="utf-8")

        proof = {
            "stream_vectors": 2,
            "mode_counts": {0: 1, 1: 1},
            "interleaved": True,
            "back_to_back": True,
            "input_interval_cycles": 1,
            "idle_input_cycles": 0,
            "latency_cycles": 1,
            "valid_gaps": 0,
            "reset_clears_valid_out": True,
            "reset": {
                "active_low": True,
                "synchronous": True,
                "valid_before_assertion": True,
                "valid_out_low_after_assertion": True,
                "valid_out_low_after_release": True,
                "cleared_inflight_valid": True,
            },
            "first_accept_cycle": 0,
            "last_accept_cycle": 1,
            "records": [(0, 0, 0, 1, 0), (1, 1, 0, 2, 1)],
        }
        accuracy = {
            "aggregate": {
                "vectors": 2,
                "active_vectors": 2,
                "active_MSE": 0.0,
                "full_MSE": 0.0,
                "active_max_abs_error": 0.0,
                "full_max_abs_error": 0.0,
                "active_DWMSE": 0.0,
                "dwmse_sigma": 1.5,
            },
            "per_mode": {
                name: {
                    "vectors": 1,
                    "active_vectors": 1,
                    "active_MSE": 0.0,
                    "full_MSE": 0.0,
                    "active_max_abs_error": 0.0,
                    "full_max_abs_error": 0.0,
                    "active_DWMSE": 0.0,
                    "dwmse_sigma": 1.5,
                }
                for name in ("gelu", "silu")
            },
        }
        with (
            mock.patch.object(stream, "load_fixture_reference", return_value=lambda values, modes: values),
            mock.patch.object(stream, "require_tool", side_effect=lambda name: name),
            mock.patch.object(stream, "tool_version", side_effect=lambda name, path: name),
            mock.patch.object(stream, "run_eda", side_effect=fake_eda),
            mock.patch.object(stream, "run_simulation", side_effect=fake_simulation),
            mock.patch.object(
                stream,
                "parse_simulation",
                return_value=(
                    np.array([0, 0], dtype=np.int64),
                    np.array([0, 1], dtype=np.int64),
                    np.array([0, 1], dtype=np.int64),
                    np.array([1, 1], dtype=np.int64),
                ),
            ),
            mock.patch.object(stream, "parse_stream_report", return_value=proof),
            mock.patch.object(stream, "validate_stream_against_accuracy"),
            mock.patch.object(stream, "compute_error_metrics", return_value=accuracy),
            mock.patch.object(
                stream, "parse_yosys_resources", return_value={"LUT": 1, "FF": 2, "DSP": 0}
            ),
        ):
            yield eda_calls, simulation_calls

    def test_measure_reuses_one_build_simulation_and_netlist_for_all_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment, args = self.make_experiment(directory)
            with self.mock_pipeline(experiment) as (eda_calls, simulation_calls):
                metrics = stream.measure(args)
            self.assertEqual(len(simulation_calls), 1)
            self.assertEqual(sum(call[0] == "verilator" for call in eda_calls), 1)
            self.assertEqual(sum(call[0] == "yosys" for call in eda_calls), 1)
            routes = [call for call in eda_calls if call[0] == "nextpnr-ecp5"]
            self.assertEqual(len(routes), 3)
            self.assertEqual(len({call[call.index("--json") + 1] for call in routes}), 1)
            self.assertEqual(metrics["target"]["seeds"], [1, 2, 3])
            self.assertEqual(metrics["reuse"]["verilator_builds"], 1)
            self.assertEqual(metrics["reuse"]["simulation_runs"], 1)
            self.assertEqual(metrics["reuse"]["synthesis_runs"], 1)
            self.assertEqual(metrics["reuse"]["route_runs"], 3)
            self.assertEqual(metrics["Fmax"], 100.0)
            self.assertEqual(metrics["timing"]["spread"], 20.0)
            self.assertEqual(
                [record["seed"] for record in metrics["timing"]["results"]], [1, 2, 3]
            )
            self.assertEqual(sorted(metrics["routing_evidence"]), ["1", "2", "3"])
            self.assertEqual(metrics["verification"]["accuracy_stream_equal"], True)
            self.assertTrue((experiment / "metrics.json").is_file())
            self.assertFalse((experiment / "metrics.json.tmp").exists())
            self.assertFalse((experiment / "obj_dir").exists())

    def test_default_measure_routes_only_seed_one(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment, args = self.make_experiment(directory)
            args.seeds = (1,)
            with self.mock_pipeline(experiment) as (eda_calls, simulation_calls):
                metrics = stream.measure(args)
            routes = [call for call in eda_calls if call[0] == "nextpnr-ecp5"]
            self.assertEqual([call[call.index("--seed") + 1] for call in routes], ["1"])
            self.assertEqual(len(simulation_calls), 1)
            self.assertEqual(metrics["timing"]["results"], [{"seed": 1, "Fmax": 90.0}])
            self.assertEqual(metrics["timing"]["spread"], 0.0)

    def test_later_seed_failure_publishes_no_metrics_and_stops_routing(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment, args = self.make_experiment(directory)
            stale = experiment / "metrics.json"
            stale.write_text('{"status": "pass", "stale": true}', encoding="utf-8")
            with self.mock_pipeline(experiment, fail_seed=2) as (eda_calls, simulation_calls):
                with self.assertRaisesRegex(RuntimeError, "seed 2 route failed"):
                    stream.measure(args)
            self.assertEqual(len(simulation_calls), 1)
            self.assertEqual(sum(call[0] == "yosys" for call in eda_calls), 1)
            routes = [call for call in eda_calls if call[0] == "nextpnr-ecp5"]
            self.assertEqual(
                [call[call.index("--seed") + 1] for call in routes], ["1", "2"]
            )
            self.assertFalse(stale.exists())
            self.assertFalse((experiment / "metrics.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
