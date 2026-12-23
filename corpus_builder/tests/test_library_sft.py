"""Exercise both stages of library SFT without calling a model service."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest
import yaml
from click.testing import CliRunner
from git import Repo

from satyrn.dataset.cli import cli
from satyrn.dataset.library_sft import generate, ideas, manifest, verify
from satyrn.dataset.library_sft.idea import LibraryIdea
from satyrn.dataset.utils.dataset_io import read_jsonl_file, write_jsonl_file
from satyrn.dataset.utils.generation import load_ideas

CONFIG = Path(__file__).parents[1] / "configs" / "fastapi-sft.yaml"
PAGE = "docs/en/docs/tutorial/path-params.md"
REQUEST = "Create a FastAPI app named app with GET /items/{item_id} returning the integer item_id as JSON."
CALLS = ["FastAPI", "get"]
CODE = """from fastapi import FastAPI
app = FastAPI()

@app.get("/items/{item_id}")
def item(item_id: int):
    return {"item_id": item_id}
"""
TEST_CODE = """from fastapi.testclient import TestClient
from solution import app

def test_integer():
    with TestClient(app) as client:
        assert client.get("/items/7").json() == {"item_id": 7}
"""
ANSWER = {"code": CODE, "explanation": "An int annotation parses the path parameter.", "trace": "Use a typed path."}


class StubModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.prompts = []

    def generate(self, prompt, context, **kwargs):
        self.prompts.append(context.render(prompt))
        response = next(self.responses)
        jsonschema.validate(response, context.json_schema)
        return response


@pytest.fixture
def source(tmp_path):
    checkout = tmp_path / "checkout"
    repo = Repo.init(checkout)
    page = checkout / PAGE
    page.parent.mkdir(parents=True)
    page.write_text("Path parameters\n{* ../../docs_src/demo.py *}")
    snippet = checkout / "docs_src/demo.py"
    snippet.parent.mkdir()
    snippet.write_text("# Included snippet")
    repo.index.add([PAGE, "docs_src/demo.py"])
    commit = repo.index.commit("Add documentation")
    config = manifest.load_config(CONFIG)
    config["documentation"]["commit"] = commit.hexsha
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, checkout


def test_ideas_to_dataset_and_resume(tmp_path, source, monkeypatch):
    path, checkout = source
    tasks = [{"description": text, "calls": CALLS} for text in (REQUEST, "Another task")]
    model = StubModel(
        {"ideas": tasks},
        {"test_code": TEST_CODE},
        ANSWER,
        {"passed": True, "judgement": "correct"},
        {"test_code": "def test_empty(): pass"},
    )
    monkeypatch.setattr(ideas, "get_llm", lambda *args: model)
    monkeypatch.setattr(generate, "get_llm", lambda *args: model)
    monkeypatch.setattr(generate, "build_image", lambda _: "image")
    monkeypatch.setattr("satyrn.dataset.utils.container.remove_leftover_containers", lambda: 0)
    verified = []
    monkeypatch.setattr(generate, "verify", lambda *args: verified.append(args))
    runner = CliRunner()
    ideas_file = tmp_path / "ideas.jsonl"
    output = tmp_path / "data.jsonl"
    shared = ["--docs-dir", str(checkout)]
    with runner.isolated_filesystem():
        result = runner.invoke(cli, ["ideas", "library-sft", "-i", str(path), "-o", str(ideas_file), *shared])
        assert result.exit_code == 0, result.output
        loaded = load_ideas(ideas_file, "library-sft")
        assert [idea.description for idea in loaded] == [REQUEST, "Another task"]
        assert loaded[0].doc_path == PAGE
        assert loaded[0].documentation_commit == Repo(checkout).head.commit.hexsha
        assert "Included snippet" in model.prompts[0]
        args = ["library-sft", "--manifest", str(path), "-i", str(ideas_file), "-o", str(output), *shared]
        for flags, count in [(["--limit", "1"], 4), (["--append"], 5), (["--append"], 5)]:
            result = runner.invoke(cli, [*args, *flags])
            assert result.exit_code == 0, result.output
            assert len(model.prompts) == count

    assert verified == [(CODE.strip(), TEST_CODE.strip(), CALLS, "image", 30)]
    assert REQUEST in model.prompts[1] and CODE.strip() not in model.prompts[1]
    assert TEST_CODE.strip() not in model.prompts[2]
    assert TEST_CODE.strip() in model.prompts[3]
    (row,) = read_jsonl_file(output)
    assert row["test_code"] == TEST_CODE.strip()
    assert "test_integer" not in json.dumps([row["prompt"], row["completion"], row["trace"]])
    assert row["documentation_path"] == PAGE
    assert row["task_id"] == loaded[0].identifier()
    done, failed = read_jsonl_file(output.with_suffix(".progress"))
    assert done == {"id": row["task_id"], "status": "done"}
    assert failed == {"id": loaded[1].identifier(), "status": "failed", "reason": "Tests must import and use solution"}


def test_rejects_mismatched_ideas(tmp_path, source, monkeypatch):
    path, checkout = source
    idea = LibraryIdea("fastapi", "0.115.6", "a" * 40, PAGE, REQUEST, CALLS)
    ideas_file = tmp_path / "ideas.jsonl"
    write_jsonl_file(ideas_file, [asdict(idea)])
    monkeypatch.setattr(generate, "get_llm", lambda *args: StubModel())
    monkeypatch.setattr(generate, "build_image", lambda _: "image")
    monkeypatch.setattr("satyrn.dataset.utils.container.remove_leftover_containers", lambda: 0)
    result = CliRunner().invoke(
        generate.main,
        [
            "--manifest",
            str(path),
            "--docs-dir",
            str(checkout),
            "-i",
            str(ideas_file),
            "-o",
            str(tmp_path / "data.jsonl"),
        ],
    )
    assert result.exit_code == 1
    assert "does not match" in result.output
    assert not (tmp_path / "data.progress").exists()


def test_retries_keep_tests_fixed_and_review_can_reject(monkeypatch):
    idea = LibraryIdea("fastapi", "0.115.6", "a" * 40, PAGE, REQUEST, CALLS)
    model = StubModel({"test_code": TEST_CODE}, {**ANSWER, "code": "bad"}, ANSWER)
    reviewer = StubModel({"passed": False, "judgement": "incorrect explanation"})
    attempts = []

    def check(code, tests, *args):
        attempts.append(tests)
        if code == "bad":
            raise ValueError("incorrect behavior")

    monkeypatch.setattr(generate, "verify", check)
    with pytest.raises(ValueError, match="incorrect explanation"):
        generate.build_dataset_line(model, reviewer, idea, "source docs", "image", 30)
    assert attempts == [TEST_CODE.strip()] * 2
    assert "incorrect behavior" in model.prompts[-1]


def test_document_checks(source):
    path, checkout = source
    with pytest.raises(ValueError, match="outside"):
        manifest.document_context(checkout, "../manifest.yaml")
    with pytest.raises(ValueError, match="commit mismatch"):
        manifest.prepare_docs(manifest.load_config(CONFIG), checkout)
    (checkout / PAGE).write_text("changed")
    with pytest.raises(ValueError, match="uncommitted"):
        manifest.prepare_docs(manifest.load_config(path), checkout)


def test_static_checks():
    with pytest.raises(ValueError, match="Query"):
        verify.check_calls(CODE, [*CALLS, "Query"])
    with pytest.raises(ValueError, match="assert"):
        verify.check_tests("from solution import app\ndef test_stub():\n    print(app)\n    assert True")
    with pytest.raises(ValueError, match="import and use"):
        verify.check_tests("import solution\ndef test_unrelated(): assert 1 == 1")


def test_mismatched_library_pin(monkeypatch):
    monkeypatch.setattr(verify, "docker_available", lambda: True)
    monkeypatch.setattr(verify, "gvisor_available", lambda: False)
    with pytest.raises(ValueError, match=r"Expected fastapi==0\.0\.1"):
        verify.build_image({"name": "fastapi", "version": "0.0.1"})


@pytest.mark.parametrize("output", ["1 skipped", "1 passed, 1 skipped", "1 passed, 1 xfailed", ""])
def test_rejects_empty_or_skipped_tests(output, monkeypatch):
    monkeypatch.setattr(verify, "gvisor_available", lambda: False)
    monkeypatch.setattr(verify.DockerContainer, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=output))
    with pytest.raises(ValueError, match="did not execute all tests"):
        verify.verify(CODE, TEST_CODE, CALLS, "image", 30)


def test_docker_runs_supplied_tests_against_solution():
    if not verify.docker_available():
        pytest.skip("Docker daemon is unavailable")
    image = verify.build_image(manifest.load_config(CONFIG))
    verify.verify(CODE, TEST_CODE, CALLS, image, 30)
    with pytest.raises(ValueError, match="Behavioral verification failed"):
        verify.verify(CODE.replace("item_id: int", "item_id: str"), TEST_CODE, CALLS, image, 30)
    with pytest.raises(ValueError, match="Behavioral verification failed"):
        verify.verify(CODE, TEST_CODE.replace('== {"item_id": 7}', "== {}"), CALLS, image, 30)
