"""Shared paths and manifest loading for dataset input collection."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parents[5]
DATASETS_DIRECTORY = REPO_ROOT / "datasets"


def load_manifest(file_name: str) -> dict:
    """Read a YAML manifest from corpus_builder/configs."""
    manifest_text = (REPO_ROOT / "corpus_builder" / "configs" / file_name).read_text(encoding="utf-8")
    return yaml.safe_load(manifest_text)
