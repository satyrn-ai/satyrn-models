"""Helpers for discovering dataset files in the viewer directory."""

from pathlib import Path


def list_jsonl_files(dataset_path: Path) -> list[str]:
    """Return sorted JSONL filenames in the opened file's directory."""
    directory = dataset_path.resolve().parent
    names = {entry.name for entry in directory.glob("*.jsonl") if entry.is_file()}
    names.add(dataset_path.name)
    return sorted(names)
