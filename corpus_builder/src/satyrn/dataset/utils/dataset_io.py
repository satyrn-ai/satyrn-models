"""Shared dataset I/O, progress tracking, and CLI output helpers."""

import functools
import hashlib
from collections.abc import Callable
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
            output_path.with_suffix(".progress.jsonl").unlink(missing_ok=True)
        return command(*args, output_path=output_path, **kwargs)

    return wrapper
