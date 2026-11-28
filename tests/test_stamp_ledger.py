import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.stamp_ledger import LedgerStampError, stamp_ledger


PROJECT = Path(__file__).resolve().parents[1]
STAMP_SCRIPT = PROJECT / "tools" / "stamp_ledger.py"
SOFTMAX_METRIC_FIELDS = [
    "probability_MSE",
    "KL_divergence",
    "max_probability_error",
]
RMSNORM_METRIC_FIELDS = [
    "vector_MSE",
    "vector_max_abs_error",
    "cosine_similarity",
]
FIELDS = [
    "metrics",
    "status",
    "exp_id",
    "profile_name",
    "full_MSE",
    "commit",
    "LUT",
    "active_MSE",
    "active_max_abs_error",
    "active_DWMSE",
    "FF",
    "DSP",
    "Fmax_MHz",
    "latency_cycles",
    "oracle_sha256",
    *SOFTMAX_METRIC_FIELDS,
    *RMSNORM_METRIC_FIELDS,
]


class RepositoryLedgerSchemaTests(unittest.TestCase):
    def test_repository_ledger_has_profile_matching_softmax_columns(self):
        with (PROJECT / "LEDGER.csv").open(encoding="utf-8", newline="") as stream:
            fields = csv.DictReader(stream).fieldnames
        self.assertIsNotNone(fields)
        softmax_start = (
            len(fields) - len(SOFTMAX_METRIC_FIELDS) - len(RMSNORM_METRIC_FIELDS)
        )
        self.assertEqual(
            fields[softmax_start:softmax_start + len(SOFTMAX_METRIC_FIELDS)],
            SOFTMAX_METRIC_FIELDS,
        )

    def test_repository_ledger_has_blank_profile_matching_rmsnorm_columns(self):
        with (PROJECT / "LEDGER.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        self.assertIsNotNone(fields)
        self.assertEqual(fields[-len(RMSNORM_METRIC_FIELDS):], RMSNORM_METRIC_FIELDS)
        self.assertTrue(rows)
        for row in rows:
            for field in RMSNORM_METRIC_FIELDS:
                self.assertEqual(row[field], "", f"{row['exp_id']}: {field}")


class StampLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.repo = Path(self.temporary_directory.name) / "repo"
        self.repo.mkdir()
        self.ledger = self.repo / "LEDGER.csv"
        self.git_env = os.environ.copy()
        self.git_env.update(
            {
                "GIT_AUTHOR_NAME": "Ledger Test",
                "GIT_AUTHOR_EMAIL": "ledger-test@example.invalid",
                "GIT_COMMITTER_NAME": "Ledger Test",
                "GIT_COMMITTER_EMAIL": "ledger-test@example.invalid",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_SYSTEM": os.devnull,
            }
        )
        self.git("init", "-q")

    def git(self, *arguments, check=True):
        result = subprocess.run(
            ["git", "-C", str(self.repo), *arguments],
            env=self.git_env,
            text=True,
            capture_output=True,
            timeout=10,
        )
        if check and result.returncode != 0:
            self.fail(result.stderr)
        return result.stdout.strip()

    def row(self, experiment_id, commit="none"):
        return {
            "metrics": f"experiments/{experiment_id}/metrics.json",
            "status": "pass",
            "exp_id": experiment_id,
            "profile_name": "legacy_measure_hw",
            "full_MSE": "5.404762947379886e-06",
            "commit": commit,
            "LUT": "113",
            "active_MSE": "8.594727284559059e-05",
            "active_max_abs_error": "",
            "active_DWMSE": "",
            "FF": "34",
            "DSP": "0",
            "Fmax_MHz": "48.797149658203125",
            "latency_cycles": "2",
            "oracle_sha256": "28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812",
            "probability_MSE": "",
            "KL_divergence": "",
            "max_probability_error": "",
            "vector_MSE": "",
            "vector_max_abs_error": "",
            "cosine_similarity": "",
        }

    def write_ledger(self, rows, trailing_blank_line=True):
        with self.ledger.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            if trailing_blank_line:
                stream.write("\n")

    def read_ledger(self):
        with self.ledger.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            return reader.fieldnames, list(reader)

    def commit_metrics(self, experiment_id, contents):
        metrics = self.repo / "experiments" / experiment_id / "metrics.json"
        metrics.parent.mkdir(parents=True, exist_ok=True)
        metrics.write_text(contents, encoding="utf-8")
        self.git("add", "--", str(metrics.relative_to(self.repo)))
        self.git("commit", "-q", "-m", f"add {experiment_id} metrics")
        return self.git("rev-parse", "--short", "HEAD")

    def test_explicit_experiment_stamps_only_that_row_and_preserves_values(self):
        first_sha = self.commit_metrics("exp_000_baseline", '{"run": 1}\n')
        second_sha = self.commit_metrics("exp_001_test", '{"run": 2}\n')
        rows = [self.row("exp_000_baseline"), self.row("exp_001_test")]
        rows[1].update(
            profile_name="multi_mode_16b",
            active_max_abs_error="0.125",
            active_DWMSE="0.0625",
            probability_MSE="0.0",
            KL_divergence="0.0",
            max_probability_error="0.0",
            vector_MSE="0.0",
            vector_max_abs_error="0.0",
            cosine_similarity="1.0",
        )
        self.write_ledger(rows, trailing_blank_line=False)
        head_before = self.git("rev-parse", "HEAD")

        stamped = stamp_ledger(self.repo, self.ledger, ["exp_001_test"])

        self.assertEqual(stamped, {"exp_001_test": second_sha})
        fields, updated_rows = self.read_ledger()
        self.assertEqual(fields, FIELDS)
        self.assertEqual(updated_rows[0], rows[0])
        expected_second = dict(rows[1], commit=second_sha)
        self.assertEqual(updated_rows[1], expected_second)
        self.assertNotEqual(first_sha, second_sha)
        self.assertEqual(self.git("rev-parse", "HEAD"), head_before)
        self.assertFalse(self.ledger.read_bytes().endswith(b"\n\n"))

    def test_missing_experiment_fails_without_changing_ledger(self):
        self.commit_metrics("exp_000_baseline", "{}\n")
        self.write_ledger([self.row("exp_000_baseline")])
        before = self.ledger.read_bytes()

        with self.assertRaisesRegex(LedgerStampError, "exp_999_missing"):
            stamp_ledger(self.repo, self.ledger, ["exp_999_missing"])

        self.assertEqual(self.ledger.read_bytes(), before)

    def test_missing_metrics_fails_without_changing_ledger(self):
        self.write_ledger([self.row("exp_000_missing_metrics")])
        before = self.ledger.read_bytes()

        with self.assertRaisesRegex(LedgerStampError, "metrics"):
            stamp_ledger(self.repo, self.ledger, ["exp_000_missing_metrics"])

        self.assertEqual(self.ledger.read_bytes(), before)

    def test_already_stamped_row_is_byte_for_byte_unchanged(self):
        sha = self.commit_metrics("exp_000_baseline", "{}\n")
        self.write_ledger([self.row("exp_000_baseline", commit=sha)])
        before = self.ledger.read_bytes()

        stamped = stamp_ledger(self.repo, self.ledger, ["exp_000_baseline"])

        self.assertEqual(stamped, {"exp_000_baseline": sha})
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_backfill_uses_commit_that_introduced_current_metrics(self):
        self.commit_metrics("exp_000_baseline", '{"run": "old"}\n')
        refreshed_sha = self.commit_metrics("exp_000_baseline", '{"run": "fresh"}\n')
        second_sha = self.commit_metrics("exp_001_test", '{"run": 2}\n')
        third_sha = self.commit_metrics("exp_002_test", '{"run": 3}\n')
        rows = [self.row(f"exp_{index:03d}_{name}") for index, name in (
            (0, "baseline"),
            (1, "test"),
            (2, "test"),
        )]
        self.write_ledger(rows)

        stamped = stamp_ledger(self.repo, self.ledger, backfill=True)

        self.assertEqual(
            stamped,
            {
                "exp_000_baseline": refreshed_sha,
                "exp_001_test": second_sha,
                "exp_002_test": third_sha,
            },
        )
        fields, updated_rows = self.read_ledger()
        self.assertEqual(fields, FIELDS)
        for original, updated in zip(rows, updated_rows):
            self.assertEqual(
                {key: value for key, value in updated.items() if key != "commit"},
                {key: value for key, value in original.items() if key != "commit"},
            )
        self.assertTrue(self.ledger.read_bytes().endswith(b"\n\n"))

    def test_uncommitted_metrics_are_not_stamped(self):
        self.commit_metrics("exp_000_baseline", '{"run": 1}\n')
        metrics = self.repo / "experiments" / "exp_000_baseline" / "metrics.json"
        metrics.write_text('{"run": 2}\n', encoding="utf-8")
        self.write_ledger([self.row("exp_000_baseline")])
        before = self.ledger.read_bytes()

        with self.assertRaisesRegex(LedgerStampError, "uncommitted"):
            stamp_ledger(self.repo, self.ledger, ["exp_000_baseline"])

        self.assertEqual(self.ledger.read_bytes(), before)

    def test_cli_supports_backfill(self):
        sha = self.commit_metrics("exp_000_baseline", "{}\n")
        self.write_ledger([self.row("exp_000_baseline")])

        result = subprocess.run(
            [
                sys.executable,
                str(STAMP_SCRIPT),
                "--repo",
                str(self.repo),
                "--ledger",
                str(self.ledger),
                "--backfill",
            ],
            text=True,
            capture_output=True,
            timeout=10,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read_ledger()[1][0]["commit"], sha)


if __name__ == "__main__":
    unittest.main()
