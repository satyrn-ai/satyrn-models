"""Shared helpers for agent harnesses."""

import os
from dataclasses import dataclass
from pathlib import Path

from satyrn.dataset.utils.container import docker_available


@dataclass
class File:
    """A text file."""

    name: str
    content: str


def check_prerequisites() -> None:
    """Raise RuntimeError unless Docker is available and the model provider key is set."""
    if not docker_available():
        raise RuntimeError("Docker is not available.")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is not set in the environment.")


def write_workspace(workspace_dir: Path, files: list[File] | None) -> None:
    """Write files into workspace_dir, creating parent directories as needed."""
    for file in files or ():
        file_path = workspace_dir / file.name
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(file.content)
