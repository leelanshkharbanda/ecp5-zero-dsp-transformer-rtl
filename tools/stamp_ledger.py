#!/usr/bin/env python3
"""Stamp LEDGER.csv with the Git commits that introduced current metrics files.

This helper only edits the ledger; it never creates a Git commit. After the
experiment commit, run it and commit the ledger edit as a focused follow-up.
A commit cannot contain its own hash, so the ledger commit must follow the
experiment commit whose SHA it records.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence


class LedgerStampError(ValueError):
    """The requested ledger row cannot be stamped safely."""


class GitError(RuntimeError):
    """A Git command failed."""


def _git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    command = ["git", "--literal-pathspecs", "-C", str(repo), *arguments]
    try:
        result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise GitError(f"Git command failed: {error}") from error
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown Git error"
        raise GitError(detail)
    return result


def _repository_root(repo: Path) -> Path:
    try:
        resolved_repo = repo.resolve(strict=True)
    except OSError as error:
        raise LedgerStampError(f"repository does not exist: {repo}") from error
    if not resolved_repo.is_dir():
        raise LedgerStampError(f"repository is not a directory: {repo}")
    result = _git(resolved_repo, "rev-parse", "--show-toplevel", check=False)
    if result.returncode != 0:
        raise LedgerStampError(f"not a Git repository: {repo}")
    return Path(result.stdout.strip()).resolve()


def _read_ledger(ledger: Path) -> tuple[list[str], list[dict[str, str]], str]:
    try:
        with ledger.open(encoding="utf-8", newline="") as stream:
            raw = stream.read()
    except OSError as error:
        raise LedgerStampError(f"cannot read ledger {ledger}: {error}") from error

    reader = csv.DictReader(io.StringIO(raw, newline=""))
    fields = reader.fieldnames
    if not fields:
        raise LedgerStampError("ledger has no CSV header")
    if len(fields) != len(set(fields)):
        raise LedgerStampError("ledger has duplicate CSV column names")
    missing = {"exp_id", "commit", "metrics"} - set(fields)
    if missing:
        raise LedgerStampError(f"ledger is missing columns: {', '.join(sorted(missing))}")

    rows = []
    for line_number, row in enumerate(reader, start=2):
        if None in row or any(value is None for value in row.values()):
            raise LedgerStampError(f"ledger row {line_number} does not match the CSV header")
        rows.append(row)
    return fields, rows, raw


def _commit_for_metrics(repo: Path, metrics_value: str, experiment_id: str) -> str:
    if not metrics_value.strip():
        raise LedgerStampError(f"{experiment_id}: metrics path is empty")

    try:
        metrics_path = (repo / metrics_value).resolve()
        relative_path = metrics_path.relative_to(repo).as_posix()
    except (OSError, ValueError) as error:
        raise LedgerStampError(
            f"{experiment_id}: metrics path must name a file inside the repository: {metrics_value}"
        ) from error
    if not metrics_path.is_file():
        raise LedgerStampError(f"{experiment_id}: metrics file does not exist: {metrics_value}")

    head_blob_result = _git(
        repo,
        "rev-parse",
        "--verify",
        f"HEAD:{relative_path}",
        check=False,
    )
    if head_blob_result.returncode != 0:
        raise LedgerStampError(f"{experiment_id}: metrics file is not committed: {metrics_value}")
    head_blob = head_blob_result.stdout.strip()

    status = _git(
        repo,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--",
        relative_path,
        check=False,
    )
    if status.returncode != 0:
        raise LedgerStampError(f"{experiment_id}: cannot inspect metrics status: {status.stderr.strip()}")
    if status.stdout:
        raise LedgerStampError(
            f"{experiment_id}: metrics file has uncommitted changes: {metrics_value}"
        )

    history = _git(repo, "log", "--format=%H", "--", relative_path)
    for candidate in history.stdout.splitlines():
        if not re.fullmatch(r"[0-9a-f]{40,64}", candidate):
            continue
        blob_result = _git(repo, "rev-parse", "--verify", f"{candidate}:{relative_path}", check=False)
        if blob_result.returncode == 0 and blob_result.stdout.strip() == head_blob:
            short_sha = _git(repo, "rev-parse", "--short", candidate).stdout.strip()
            if not re.fullmatch(r"[0-9a-f]{4,64}", short_sha):
                raise LedgerStampError(f"{experiment_id}: Git returned an invalid short SHA")
            return short_sha

    raise LedgerStampError(
        f"{experiment_id}: no commit in the current history introduced the current metrics file"
    )


def _write_ledger(
    ledger: Path,
    fields: list[str],
    rows: list[dict[str, str]],
    raw: str,
) -> None:
    line_ending = "\r\n" if "\r\n" in raw else "\n"
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator=line_ending)
    writer.writeheader()
    writer.writerows(rows)
    rendered = output.getvalue()

    trailing_newlines = len(raw) - len(raw.rstrip("\r\n"))
    if trailing_newlines == 0:
        rendered = rendered[: -len(line_ending)]
    elif trailing_newlines > 1:
        rendered += line_ending * (trailing_newlines - 1)

    file_mode = ledger.stat().st_mode & 0o777
    descriptor, temporary_name = tempfile.mkstemp(
        dir=ledger.parent,
        prefix=f".{ledger.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(rendered)
        os.chmod(temporary_name, file_mode)
        os.replace(temporary_name, ledger)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def stamp_ledger(
    repo: Path,
    ledger: Path,
    experiment_ids: Sequence[str] | None = None,
    *,
    backfill: bool = False,
) -> dict[str, str]:
    """Update selected rows and return their experiment ID to short SHA mapping.

    Explicit IDs select individual rows. Backfill selects every existing row.
    All rows are validated before the ledger is atomically rewritten. A correct
    existing stamp is left byte-for-byte unchanged. Every other column, including
    blank optional metrics, is preserved. The caller owns the required focused
    follow-up ledger commit.
    """

    if isinstance(experiment_ids, str):
        raise LedgerStampError("experiment IDs must be a sequence, not a string")
    if backfill and experiment_ids:
        raise LedgerStampError("choose explicit experiment IDs or --backfill, not both")
    if not backfill and not experiment_ids:
        raise LedgerStampError("specify at least one experiment ID or use --backfill")

    root = _repository_root(repo)
    try:
        ledger_path = ledger.resolve(strict=True)
    except OSError as error:
        raise LedgerStampError(f"ledger does not exist: {ledger}") from error
    if not ledger_path.is_file():
        raise LedgerStampError(f"ledger is not a file: {ledger}")

    fields, rows, raw = _read_ledger(ledger_path)
    if backfill:
        target_ids = [row["exp_id"] for row in rows]
    else:
        target_ids = list(dict.fromkeys(experiment_ids or []))

    updates: list[tuple[int, str]] = []
    stamped: dict[str, str] = {}
    for experiment_id in target_ids:
        if not experiment_id:
            raise LedgerStampError("ledger contains an empty experiment ID")
        matches = [
            (index, row)
            for index, row in enumerate(rows)
            if row["exp_id"] == experiment_id
        ]
        if not matches:
            raise LedgerStampError(f"experiment not found in ledger: {experiment_id}")
        if len(matches) != 1:
            raise LedgerStampError(f"experiment appears more than once in ledger: {experiment_id}")
        index, row = matches[0]
        short_sha = _commit_for_metrics(root, row["metrics"], experiment_id)
        stamped[experiment_id] = short_sha
        if row["commit"] != short_sha:
            updates.append((index, short_sha))

    if updates:
        for index, short_sha in updates:
            rows[index]["commit"] = short_sha
        _write_ledger(ledger_path, fields, rows, raw)
    return stamped


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stamp LEDGER.csv with commits that introduced current experiment metrics.",
        epilog=(
            "This command only edits LEDGER.csv. Commit the experiment first, then run this "
            "helper and create a focused follow-up ledger commit; a commit cannot contain its "
            "own hash."
        ),
    )
    parser.add_argument("experiment_ids", nargs="*", metavar="EXP_ID")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="stamp every existing ledger row instead of explicit experiment IDs",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Git repository root (default: the repository containing this helper)",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        help="ledger CSV path (default: LEDGER.csv under --repo)",
    )
    arguments = parser.parse_args(argv)
    ledger = arguments.ledger or arguments.repo / "LEDGER.csv"
    try:
        stamped = stamp_ledger(
            arguments.repo,
            ledger,
            arguments.experiment_ids,
            backfill=arguments.backfill,
        )
    except (LedgerStampError, GitError, OSError) as error:
        print(f"stamp_ledger.py: error: {error}", file=sys.stderr)
        return 1
    for experiment_id, short_sha in stamped.items():
        print(f"{experiment_id} {short_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
