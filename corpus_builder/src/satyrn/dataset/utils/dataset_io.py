"""Shared dataset I/O, progress tracking, and CLI output helpers."""

import functools
import hashlib
import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import click


def stable_hash(*fields: object) -> str:
    """Return a short hash of fields that stays the same across runs."""
    joined = "|".join(str(field) for field in fields)
    return hashlib.sha256(joined.encode()).hexdigest()[:10]


def output_options(command: Callable[..., Any]) -> Callable[..., Any]:
    """Add -o/--output, --append, and --overwrite options and prepare the output file."""

    @click.option(
        "-o",
        "--output",
        "output_path",
        type=click.Path(dir_okay=False, path_type=Path),
        required=True,
        help="JSONL file to write the output to.",
    )
    @click.option("--append", is_flag=True, default=False, help="Append to an existing output file without prompting.")
    @click.option(
        "--overwrite", is_flag=True, default=False, help="Overwrite an existing output file without prompting."
    )
    @functools.wraps(command)
    def wrapper(*args: Any, output_path: Path, append: bool, overwrite: bool, **kwargs: Any) -> Any:
        if append and overwrite:
            raise click.UsageError("--append and --overwrite are mutually exclusive")
        if output_path.suffix != ".jsonl":
            raise click.BadParameter("Output file must end with .jsonl", param_hint="--output")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        should_clear = overwrite or (
            not append and output_path.exists() and click.confirm(f"{output_path} already exists. Clear it?")
        )
        if should_clear:
            output_path.unlink(missing_ok=True)
            DatasetOutput(output_path).progress_path.unlink(missing_ok=True)
        return command(*args, output_path=output_path, **kwargs)

    return wrapper


def read_jsonl_file(input_path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON objects from input_path, skipping blank lines."""
    with input_path.open("r", encoding="utf-8") as input_file:
        for line in input_file:
            if line.strip():
                yield json.loads(line)


def write_jsonl_file(output_path: Path, lines: Iterable[dict[str, Any]], append: bool = False) -> None:
    """Write JSON lines to output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with output_path.open(mode, encoding="utf-8") as output_file:
        for line in lines:
            output_file.write(json.dumps(line, ensure_ascii=False) + "\n")


class DatasetOutput:
    """Append JSON lines to output_path and track progress in a companion .progress file."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.progress_path = output_path.with_suffix(".progress")

    def skip_ids(self, retry_failed: bool = False) -> set[str]:
        """Return line IDs to skip on resume: done IDs, plus failed IDs unless retry_failed is True."""
        if not self.progress_path.exists():
            return set()
        return {
            line["id"]
            for line in read_jsonl_file(self.progress_path)
            if not (retry_failed and line["status"] == "failed")
        }

    def write(self, line_id: str, dataset_line: dict | None, reason: str | None = None) -> None:
        """Record line_id as done or failed, and append dataset_line when present."""
        if dataset_line is not None:
            write_jsonl_file(self.output_path, [dataset_line], append=True)
            progress_line: dict[str, Any] = {"id": line_id, "status": "done"}
        else:
            progress_line = {"id": line_id, "status": "failed"}
            if reason is not None:
                progress_line["reason"] = reason
        write_jsonl_file(self.progress_path, [progress_line], append=True)
