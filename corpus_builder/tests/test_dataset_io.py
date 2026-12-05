"""Tests for shared dataset I/O helpers."""

from pathlib import Path

from satyrn.dataset.utils.dataset_io import stable_hash
from satyrn.dataset.utils.generation import Idea, idea_hash


def test_stable_hash_returns_ten_hex_characters() -> None:
    digest = stable_hash("PEP750.rst", "3.15", "Use t-strings")

    assert len(digest) == 10
    assert all(character in "0123456789abcdef" for character in digest)


def test_stable_hash_is_deterministic_and_sensitive_to_boundaries() -> None:
    assert stable_hash("a", "bc") == stable_hash("a", "bc")
    assert stable_hash("a", "bc") != stable_hash("ab", "c")
    assert stable_hash("a", 1) != stable_hash("a", 2)


def test_stable_hash_matches_idea_hash() -> None:
    idea = Idea(Path("docs/PEP750.rst"), "Use t-strings", "3.15", "sft")

    assert stable_hash(idea.doc_path, idea.python_version, idea.description) == idea_hash(idea)
