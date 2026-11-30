"""CLI entrypoint for downloading PEP, whatsnew, and curated GitHub repository inputs."""

import os
from pathlib import Path

import click

from satyrn.dataset.inputs.docs import load_doc_sections
from satyrn.dataset.inputs.repos import load_repo_sections
from satyrn.dataset.inputs.utils import DATASETS_DIRECTORY


@click.command("download-inputs")
@click.argument("target")
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DATASETS_DIRECTORY,
    show_default=os.path.relpath(DATASETS_DIRECTORY),
    help="Base datasets directory to write inputs/ into.",
)
def main(target: str, output_dir: Path) -> None:
    """Download PEP/whatsnew docs (3.14, 3.15) or GitHub code sections (web, datasci, misc)."""
    targets = {**load_doc_sections(), **load_repo_sections()}
    section = targets.get(target)
    if section is None:
        joined_targets = ", ".join(sorted(targets))
        raise click.ClickException(f"Unknown target '{target}'. Choose from: {joined_targets}")

    try:
        section.download(output_dir)
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
