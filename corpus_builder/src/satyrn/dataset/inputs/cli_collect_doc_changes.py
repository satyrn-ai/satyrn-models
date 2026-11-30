"""CLI entrypoint for collecting CPython documentation sections tied to a version's changes."""

import os
from pathlib import Path

import click

from satyrn.dataset.inputs.docs import CPythonDocs
from satyrn.dataset.inputs.utils import DATASETS_DIRECTORY


@click.command("collect-doc-changes")
@click.argument("target_version")
@click.argument("doc_directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DATASETS_DIRECTORY,
    show_default=os.path.relpath(DATASETS_DIRECTORY),
    help="Base datasets directory to write inputs/docs/ into.",
)
def main(target_version: str, doc_directory: Path, output_dir: Path) -> None:
    """Collect docs tied to a Python version's changes.

    TARGET_VERSION is the Python version to collect changes for, e.g. "3.15".
    DOC_DIRECTORY is the path to a CPython's `cpython/Doc/` directory.
    """
    changes_directory = output_dir / "inputs" / "docs" / f"python{target_version}" / "changes"
    try:
        CPythonDocs(doc_directory).collect_changes(target_version, changes_directory)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
