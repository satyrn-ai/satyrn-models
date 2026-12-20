"""Tests for PR SFT dataset generation helpers."""

from satyrn.dataset.pr_sft.generate import summarize_test_paths


def test_summarize_test_paths_keeps_short_list() -> None:
    files = [f"tests/server/test_{index}.py" for index in range(10)]
    assert summarize_test_paths(files) == files


def test_summarize_test_paths_deduplicates_short_list() -> None:
    files = ["tests/a/test_1.py", "tests/a/test_2.py", "tests/a/test_1.py"]
    assert summarize_test_paths(files) == ["tests/a/test_1.py", "tests/a/test_2.py"]


def test_summarize_test_paths_groups_by_parent_directory() -> None:
    files = [f"tests/server/test_{index}.py" for index in range(8)]
    files.extend(f"tests/client/test_{index}.py" for index in range(4))
    assert summarize_test_paths(files) == ["tests/server", "tests/client"]


def test_summarize_test_paths_walks_up_multiple_levels() -> None:
    files = [f"tests/group_{index}/test_mod.py" for index in range(11)]
    assert summarize_test_paths(files) == ["tests"]


def test_summarize_test_paths_stops_at_repo_root() -> None:
    files = [f"test_{index}.py" for index in range(11)]
    assert summarize_test_paths(files) == ["."]
