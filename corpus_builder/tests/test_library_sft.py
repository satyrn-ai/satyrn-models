"""Checks for documentation-grounded generation and independent FastAPI contracts."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from satyrn.dataset import library_sft
from satyrn.dataset.utils.container import docker_available

CONFIG = Path(__file__).parents[1] / "configs" / "fastapi-sft.yaml"
CONTRACTS = CONFIG.parent / "library-sft" / "fastapi" / "contracts.py"


def load_contracts():
    spec = importlib.util.spec_from_file_location("contracts", CONTRACTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = "from fastapi import FastAPI\napp = FastAPI()\n"
SOLUTIONS = {
    "hello": BASE + '@app.get("/")\ndef root(): return {"message": "Hello World"}\n',
    "path-int": BASE + '@app.get("/items/{item_id}")\ndef item(item_id: int): return {"item_id": item_id}\n',
    "query-default": BASE + '@app.get("/items")\ndef items(limit: int = 10): return {"limit": limit}\n',
    "query-required": BASE + '@app.get("/search")\ndef search(q: str): return {"q": q}\n',
    "query-validation": (
        BASE + 'from fastapi import Query\n@app.get("/search")\ndef search(q: str = Query(min_length=3)):'
        ' return {"q": q}\n'
    ),
    "request-body": (
        BASE + "from pydantic import BaseModel\nclass Item(BaseModel):\n name: str\n price: float\n"
        '@app.post("/items")\ndef create(item: Item): return {"name": item.name, "price": item.price}\n'
    ),
    "status-code": BASE + '@app.post("/items", status_code=201)\ndef create(): return {"created": True}\n',
    "response-model": (
        BASE + "from pydantic import BaseModel\nclass User(BaseModel):\n name: str\n"
        '@app.get("/user", response_model=User)\ndef user(): return {"name": "Ada", "password": "secret"}\n'
    ),
    "http-error": (
        BASE + 'from fastapi import HTTPException\n@app.get("/items/{item_id}")\ndef item(item_id: int):\n'
        ' if item_id != 1: raise HTTPException(status_code=404, detail="Item not found")\n'
        ' return {"item_id": item_id}\n'
    ),
    "header": (
        BASE + 'from fastapi import Header\n@app.get("/agent")\ndef agent(user_agent: str = Header()):'
        ' return {"user_agent": user_agent}\n'
    ),
}


@pytest.mark.parametrize("task_id", SOLUTIONS)
def test_each_contract_accepts_a_correct_application(task_id, tmp_path, monkeypatch):
    solution = tmp_path / "solution.py"
    solution.write_text(SOLUTIONS[task_id], encoding="utf-8")
    monkeypatch.setenv("LIBRARY_SFT_TASK", task_id)
    monkeypatch.setenv("LIBRARY_SFT_SOLUTION", str(solution))
    contracts = load_contracts()
    fixture = contracts.client.__wrapped__()
    try:
        contracts.test_contract(next(fixture))
    finally:
        fixture.close()


@pytest.mark.parametrize(
    ("task_id", "code"),
    [
        ("hello", BASE + '@app.get("/")\ndef root(): return {"message": "wrong"}\n'),
        ("path-int", SOLUTIONS["path-int"].replace("item_id: int", "item_id: str")),
        ("query-validation", SOLUTIONS["query-validation"].replace("min_length=3", "min_length=1")),
        ("status-code", SOLUTIONS["status-code"].replace("status_code=201", "status_code=200")),
        ("response-model", SOLUTIONS["response-model"].replace(", response_model=User", "")),
        ("http-error", SOLUTIONS["http-error"].replace("status_code=404", "status_code=400")),
        ("header", SOLUTIONS["header"].replace("Header()", 'Header(default="unknown")')),
    ],
)
def test_contracts_reject_incorrect_behavior(task_id, code, tmp_path, monkeypatch):
    solution = tmp_path / "solution.py"
    solution.write_text(code, encoding="utf-8")
    monkeypatch.setenv("LIBRARY_SFT_TASK", task_id)
    monkeypatch.setenv("LIBRARY_SFT_SOLUTION", str(solution))
    contracts = load_contracts()
    fixture = contracts.client.__wrapped__()
    try:
        with pytest.raises(AssertionError):
            contracts.test_contract(next(fixture))
    finally:
        fixture.close()


def test_static_check_rejects_missing_api_call():
    with pytest.raises(ValueError, match="Query"):
        library_sft.check_calls(SOLUTIONS["query-required"], ["FastAPI", "get", "Query"])


@pytest.mark.parametrize("output", ["1 skipped in 0.1s", "1 passed, 1 skipped in 0.1s", ""])
def test_verification_rejects_empty_or_skipped_tests(output, monkeypatch):
    class FakeContainer:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *args, **kwargs):
            return SimpleNamespace(returncode=0, stdout=output)

    monkeypatch.setattr(library_sft, "DockerContainer", FakeContainer)
    monkeypatch.setattr(library_sft, "gvisor_available", lambda: False)
    task = {"id": "hello", "calls": ["FastAPI", "get"]}
    with pytest.raises(ValueError, match="did not execute all tests"):
        library_sft.verify(SOLUTIONS["hello"], task, "image", 30)


def test_generation_retries_failed_code_and_review_can_reject(monkeypatch):
    config = library_sft.load_config(CONFIG)
    task = config["tasks"][0]
    attempts = []

    class Generator:
        def generate(self, prompt, context):
            attempts.append(prompt)
            return {"code": "bad" if len(attempts) == 1 else "good", "explanation": "answer", "trace": "trace"}

    class Reviewer:
        def generate(self, prompt, context):
            return {"passed": False, "judgement": "incorrect explanation"}

    def verify(code, task, image, timeout):
        if code == "bad":
            raise ValueError("incorrect behavior")

    monkeypatch.setattr(library_sft, "verify", verify)
    with pytest.raises(ValueError, match="incorrect explanation"):
        library_sft.generate_line(Generator(), Reviewer(), config, task, "source docs", "image")
    assert len(attempts) == 2
    assert "incorrect behavior" in attempts[1]


def test_document_snippets_are_attached(tmp_path):
    page = tmp_path / "docs/en/docs/test.md"
    page.parent.mkdir(parents=True)
    page.write_text("Introduction\n{* ../../docs_src/demo.py *}", encoding="utf-8")
    snippet = tmp_path / "docs_src/demo.py"
    snippet.parent.mkdir()
    snippet.write_text("print('included')", encoding="utf-8")
    assert "print('included')" in library_sft.document_context(tmp_path, "docs/en/docs/test.md")


def test_invalid_examples_are_not_saved(tmp_path, monkeypatch):
    config = library_sft.load_config(CONFIG)
    config["tasks"] = config["tasks"][:2]
    monkeypatch.setattr(library_sft, "load_config", lambda _: config)
    monkeypatch.setattr(library_sft, "get_llm", lambda *args: object())
    monkeypatch.setattr(library_sft, "prepare_docs", lambda *args: tmp_path)
    monkeypatch.setattr(library_sft, "build_image", lambda _: "image")
    monkeypatch.setattr(library_sft, "document_context", lambda *args: "docs")

    def generate(model, reviewer, config, task, source, image):
        if task["id"] == "path-int":
            raise ValueError("invalid behavior")
        return {"prompt": [{"role": "user", "content": "question"}], "completion": []}

    monkeypatch.setattr(library_sft, "generate_line", generate)
    output = tmp_path / "data.jsonl"
    result = CliRunner().invoke(library_sft.main, ["--manifest", str(CONFIG), "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert "Passed: 1; failed: 1" in result.output
    assert len(output.read_text().splitlines()) == 1
    progress = [json.loads(line) for line in output.with_suffix(".progress").read_text().splitlines()]
    assert [item["status"] for item in progress] == ["done", "failed"]
    assert progress[1]["reason"] == "invalid behavior"


def test_docker_rejects_incorrect_application():
    if not docker_available():
        pytest.skip("Docker daemon is unavailable")
    config = library_sft.load_config(CONFIG)
    image = library_sft.build_image(config)
    task = next(task for task in config["tasks"] if task["id"] == "path-int")
    library_sft.verify(SOLUTIONS["path-int"], task, image, 30)
    with pytest.raises(ValueError, match="Behavioral verification failed"):
        library_sft.verify(SOLUTIONS["path-int"].replace("item_id: int", "item_id: str"), task, image, 30)
