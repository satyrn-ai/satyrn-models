"""Tests for shared dataset I/O helpers."""

from pathlib import Path

import click
from click.testing import CliRunner

from satyrn.dataset.utils.dataset_io import output_options, stable_hash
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


def make_output_command(received: list[Path]) -> click.Command:
    @click.command()
    @output_options
    def command(output_path: Path) -> None:
        received.append(output_path)

    return command


def test_output_options_overwrite_deletes_output_and_progress(tmp_path: Path) -> None:
    output = tmp_path / "nested" / "out.jsonl"
    progress = output.with_suffix(".progress.jsonl")
    output.parent.mkdir(parents=True)
    output.write_text('{"old": 1}\n', encoding="utf-8")
    progress.write_text('{"key": "k", "status": "done"}\n', encoding="utf-8")
    received: list[Path] = []

    result = CliRunner().invoke(make_output_command(received), ["-o", str(output), "--overwrite"])

    assert result.exit_code == 0, result.output
    assert received == [output]
    assert not output.exists()
    assert not progress.exists()


def test_output_options_append_keeps_existing_files_without_prompt(tmp_path: Path) -> None:
    output = tmp_path / "out.jsonl"
    progress = output.with_suffix(".progress.jsonl")
    output.write_text('{"old": 1}\n', encoding="utf-8")
    progress.write_text('{"key": "k", "status": "done"}\n', encoding="utf-8")
    received: list[Path] = []

    result = CliRunner().invoke(make_output_command(received), ["-o", str(output), "--append"])

    assert result.exit_code == 0, result.output
    assert received == [output]
    assert output.exists()
    assert progress.exists()


def test_output_options_prompts_when_file_exists(tmp_path: Path) -> None:
    output = tmp_path / "out.jsonl"
    progress = output.with_suffix(".progress.jsonl")
    output.write_text('{"old": 1}\n', encoding="utf-8")
    progress.write_text('{"key": "k", "status": "done"}\n', encoding="utf-8")
    command = make_output_command([])

    keep_result = CliRunner().invoke(command, ["-o", str(output)], input="n\n")
    assert keep_result.exit_code == 0, keep_result.output
    assert output.exists()
    assert progress.exists()

    clear_result = CliRunner().invoke(command, ["-o", str(output)], input="y\n")
    assert clear_result.exit_code == 0, clear_result.output
    assert not output.exists()
    assert not progress.exists()


def test_output_options_rejects_append_with_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "out.jsonl"

    result = CliRunner().invoke(make_output_command([]), ["-o", str(output), "--append", "--overwrite"])

    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


def test_output_options_rejects_non_jsonl_and_creates_parent(tmp_path: Path) -> None:
    bad_result = CliRunner().invoke(make_output_command([]), ["-o", str(tmp_path / "out.txt")])
    assert bad_result.exit_code == 2
    assert "Output file must end with .jsonl" in bad_result.output

    nested = tmp_path / "sub" / "dir" / "out.jsonl"
    ok_result = CliRunner().invoke(make_output_command([]), ["-o", str(nested)])
    assert ok_result.exit_code == 0, ok_result.output
    assert nested.parent.is_dir()
