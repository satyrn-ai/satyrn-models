"""Tests for shared dataset I/O helpers."""

from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from satyrn.dataset.llm.models import model_option
from satyrn.dataset.utils.concurrency import run_parallel
from satyrn.dataset.utils.container import container_cleanup
from satyrn.dataset.utils.dataset_io import (
    DatasetOutput,
    output_options,
    read_jsonl_file,
    stable_hash,
    write_jsonl_file,
)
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
    progress = output.with_suffix(".progress")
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
    progress = output.with_suffix(".progress")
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
    progress = output.with_suffix(".progress")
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


def test_read_and_write_jsonl_file_round_trips_utf8_and_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "lines.jsonl"
    write_jsonl_file(path, [{"text": "żółć"}, {"text": "second"}])
    write_jsonl_file(path, [{"text": "third"}], append=True)

    # Inject a blank line to verify read_jsonl_file skips it.
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert list(read_jsonl_file(path)) == [{"text": "żółć"}, {"text": "second"}, {"text": "third"}]
    assert "żółć" in path.read_text(encoding="utf-8")

    write_jsonl_file(path, [{"text": "replaced"}])
    assert list(read_jsonl_file(path)) == [{"text": "replaced"}]


def test_dataset_output_tracks_done_and_failed_lines(tmp_path: Path) -> None:
    output_path = tmp_path / "dataset.jsonl"
    output = DatasetOutput(output_path)

    assert output.skip_ids() == set()

    output.write("id-done", {"prompt": "hi"})
    output.write("id-failed", None, reason="timeout")

    assert list(read_jsonl_file(output_path)) == [{"prompt": "hi"}]
    assert list(read_jsonl_file(output_path.with_suffix(".progress"))) == [
        {"id": "id-done", "status": "done"},
        {"id": "id-failed", "status": "failed", "reason": "timeout"},
    ]
    assert output.skip_ids() == {"id-done", "id-failed"}
    assert output.skip_ids(retry_failed=True) == {"id-done"}


@pytest.mark.parametrize("workers", [1, 3])
def test_run_parallel_yields_every_item_with_its_result(workers: int) -> None:
    items = (number for number in range(6))

    results = list(run_parallel(items, lambda value: value * 10, workers=workers))

    assert sorted(results) == [(number, number * 10) for number in range(6)]


def test_container_cleanup_runs_on_normal_exit_and_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_remove() -> int:
        nonlocal calls
        calls += 1
        return 2

    monkeypatch.setattr("satyrn.dataset.utils.container.remove_leftover_containers", fake_remove)

    with container_cleanup():
        pass
    assert calls == 1

    with pytest.raises(RuntimeError), container_cleanup():
        raise RuntimeError("boom")
    assert calls == 2


def test_model_option_uses_default_envvar_and_cli_override(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    @click.command()
    @model_option("deepseek-v4-pro")
    def command(model_name: str) -> None:
        seen.append(model_name)

    monkeypatch.delenv("LLM_MODEL_NAME", raising=False)
    assert CliRunner().invoke(command, []).exit_code == 0

    monkeypatch.setenv("LLM_MODEL_NAME", "env-model")
    assert CliRunner().invoke(command, []).exit_code == 0

    assert CliRunner().invoke(command, ["--model", "cli-model"]).exit_code == 0
    assert seen == ["deepseek-v4-pro", "env-model", "cli-model"]
