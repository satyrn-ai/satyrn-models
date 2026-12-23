"""Shared building blocks for generated Python datasets."""

import logging
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Self

from satyrn.dataset.library_sft.idea import LibraryIdea
from satyrn.dataset.utils.concurrency import run_parallel
from satyrn.dataset.utils.container import container_cleanup
from satyrn.dataset.utils.dataset_io import DatasetOutput, read_jsonl_file, stable_hash
from satyrn.dataset.utils.preview import print_dataset_line

logger = logging.getLogger(__name__)

# Kinds of idea that we can generate:
# - `sft`: self-contained code blocks that demonstrate the described feature
# - `rl`: programming tasks in which the solver must use the described feature to produce a result
# - `agentic-sft`
# - `use-case`: practical problems that would benefit from the use of the described feature
IdeaKind = Literal["sft", "rl", "agentic-sft", "use-case", "pr-sft", "library-sft"]

SYSTEM_PROMPT = "You are an expert Python instructor writing teaching material for the newest Python release."

PYTHON_CODE_RULES = """
- The code must be Python source, not a shell command or CLI invocation.
- Use Python API calls (e.g. call a module's functions directly instead of `python -m module ...`).
- The code must run non-interactively to completion without requiring a real terminal.
- The code must terminate within a few seconds; no infinite loops or blocking waits.
- The code must not check the Python version at runtime; it must use the feature directly.
- Only write Python code. Skip anything that cannot be expressed as a Python code example,
  such as C API changes, shell commands and CLI invocations, build configuration, etc.
"""

USE_CASE_RULES = """
- The idea must exercise Python and should not require shell command or CLI invocation.
- The use case should run non-interactively to completion without requiring a real terminal.
- The problem should be solvable with code that terminates within a few seconds; no infinite loops or blocking waits.
- Only propose problems that can be solved with Pure Python. Skip anything that cannot be solved with a Python code
  example, such as requiring C API changes, requiring shell commands or CLI invocations, build configuration, etc.
"""


class DatasetIdea(Protocol):
    """An idea that can be loaded and identified."""

    @classmethod
    def from_dict(cls, record: dict) -> Self:
        """Create an idea from a JSON record."""
        ...

    def identifier(self) -> str:
        """Return the idea identifier."""
        ...


@dataclass
class Idea:
    """A single Python example idea proposed for a documentation change."""

    doc_path: Path
    description: str
    python_version: str
    kind: IdeaKind

    @classmethod
    def from_dict(cls, record: dict) -> Self:
        """Create an idea from a JSON record."""
        record = dict(record)
        record["doc_path"] = Path(record["doc_path"])
        return cls(**record)

    def identifier(self) -> str:
        """Return the idea identifier."""
        return stable_hash(self.doc_path, self.python_version, self.description)


@dataclass(frozen=True)
class PullRequestIdea:
    """A pull request commit selected for generation."""

    target: str
    commit_sha: str
    pull_request_number: int | None

    @classmethod
    def from_dict(cls, record: dict) -> Self:
        """Create an idea from a JSON record."""
        return cls(
            target=record["target"],
            commit_sha=record["commit_sha"],
            pull_request_number=record.get("pull_request_number"),
        )

    def identifier(self) -> str:
        """Return the idea identifier."""
        return self.commit_sha


def find_version_check(code: str) -> str | None:
    """Return a rejection message if code compares the Python version at runtime, else None."""
    version_ref = r"(?:version_info|hexversion|python_version_tuple\(\))(?:\[[^\]]*\]|\.(?:major|minor|micro))?"
    operator = r"(?:<=|>=|<|>|==|!=)"
    version_check = re.compile(rf"(?:\b{version_ref}\s*{operator}|{operator}\s*(?:[\w.]*\.)?{version_ref})")
    if version_check.search(code):
        return "Do not check the Python version at runtime. The code must use the feature directly."
    return None


def pep_identifier(doc_path: Path) -> str | None:
    """Return a normalized PEP identifier when doc_path names a PEP document."""
    match = re.search(r"\bpep[-_ ]?(\d+)\b", doc_path.stem, re.IGNORECASE)
    return f"PEP {int(match.group(1))}" if match else None


def parse_idea(record: dict) -> DatasetIdea:
    """Create an idea instance from a JSON record."""
    if record.get("kind") == "library-sft":
        return LibraryIdea.from_dict(record)
    if record.get("kind") == "pr-sft":
        return PullRequestIdea.from_dict(record)
    return Idea.from_dict(record)


def load_ideas(input_path: Path, kind: IdeaKind | None = None) -> list[DatasetIdea]:
    """Load ideas from input_path, optionally filtered to kind."""
    return [parse_idea(line) for line in read_jsonl_file(input_path) if kind is None or line.get("kind") == kind]


@dataclass(frozen=True)
class GenerationFailure:
    """Optional rejection details to save in the progress file."""

    reason: str


def generate_dataset(
    ideas_path: Path,
    output_path: Path,
    build_line: Callable[[DatasetIdea], dict | GenerationFailure | None],
    *,
    workers: int,
    limit: int | None,
    preview: bool,
    kind: IdeaKind | None = None,
    shuffle: bool = False,
) -> None:
    """Load pending ideas, build dataset lines in parallel, and save progress."""
    output = DatasetOutput(output_path)
    skip = output.skip_ids()
    ideas = [idea for idea in load_ideas(ideas_path, kind) if idea.identifier() not in skip]
    if shuffle:
        random.shuffle(ideas)
    ideas = ideas[:limit]
    logger.info("Loaded %d ideas", len(ideas))

    with container_cleanup():
        try:
            for idea, dataset_line in run_parallel(ideas, build_line, workers):
                if isinstance(dataset_line, GenerationFailure):
                    output.write(idea.identifier(), None, dataset_line.reason)
                    continue
                output.write(idea.identifier(), dataset_line)
                if preview and dataset_line is not None:
                    print_dataset_line(dataset_line)
        except KeyboardInterrupt:
            logger.warning("Interrupted by user")
            raise
