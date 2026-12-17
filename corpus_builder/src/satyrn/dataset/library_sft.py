"""Generate documentation-grounded SFT examples with independent contract tests."""

import ast
import hashlib
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import yaml
from git import Repo

from satyrn.dataset.inputs.repos import GitHubRepo
from satyrn.dataset.inputs.utils import DATASETS_DIRECTORY
from satyrn.dataset.llm.context import Context
from satyrn.dataset.llm.models import Model, get_llm, model_option
from satyrn.dataset.utils.concurrency import run_parallel
from satyrn.dataset.utils.container import (
    DockerContainer,
    build_docker_image,
    container_cleanup,
    docker_available,
    gvisor_available,
)
from satyrn.dataset.utils.dataset_io import DatasetOutput, output_options, stable_hash
from satyrn.dataset.utils.preview import print_dataset_line

logger = logging.getLogger(__name__)


def load_config(path: Path) -> dict:
    """Load a manifest and resolve its local assets relative to the manifest."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Manifest must be a mapping")
    for key in ("name", "version", "documentation", "dockerfile", "requirements", "verifier", "tasks"):
        if key not in config:
            raise ValueError(f"Missing manifest field: {key}")
    for key in ("dockerfile", "requirements", "verifier"):
        config[key] = (path.parent / config[key]).resolve(strict=True)
    if not isinstance(config["tasks"], list) or not config["tasks"]:
        raise ValueError("Manifest tasks must be a nonempty list")
    for task in config["tasks"]:
        if not isinstance(task, dict) or not all(task.get(key) for key in ("id", "document", "calls", "prompt")):
            raise ValueError("Each task must have an id, document, calls and prompt")
        if not isinstance(task["calls"], list) or not all(isinstance(call, str) for call in task["calls"]):
            raise ValueError(f"Task {task['id']} calls must be a list of names")
    if len({task["id"] for task in config["tasks"]}) != len(config["tasks"]):
        raise ValueError("Manifest tasks must have unique IDs and cannot be empty")
    if not re.fullmatch(r"[0-9a-f]{40}", str(config["documentation"]["commit"])):
        raise ValueError("Documentation commit must be a full Git SHA")
    return config


def prepare_docs(config: dict, docs_dir: Path | None) -> Path:
    """Fetch the documented release once and check that its commit matches the manifest."""
    docs = config["documentation"]
    repo = GitHubRepo.from_url(docs["repo"])
    if docs_dir is None:
        docs_dir = DATASETS_DIRECTORY / "inputs" / "library-sft" / repo.owner / repo.name / docs["commit"]
        repo.shallow_clone(docs_dir)
    checkout = Repo(docs_dir)
    actual = checkout.head.commit.hexsha
    if actual != docs["commit"]:
        raise ValueError(f"Documentation commit mismatch: expected {docs['commit']}, got {actual}")
    if checkout.is_dirty():
        raise ValueError("Documentation checkout has uncommitted changes")
    return docs_dir


def document_context(docs_dir: Path, document: str) -> str:
    """Read a Markdown page and the FastAPI source snippets it includes."""
    root = docs_dir.resolve()
    page = (root / document).resolve()
    if not page.is_relative_to(root):
        raise ValueError("Documentation path is outside its checkout")
    content = page.read_text(encoding="utf-8")
    snippets = []
    # FastAPI's Markdown embeds Python files relative to docs/en with {* ... *}.
    for reference in dict.fromkeys(re.findall(r"\{\*\s+([^\s]+\.py)\b", content)):
        snippet = (root / "docs/en" / reference).resolve()
        if snippet.is_relative_to(root) and snippet.is_file():
            snippets.append(f"\n--- {snippet.relative_to(root)} ---\n{snippet.read_text(encoding='utf-8')}")
        if len(snippets) == 8:
            break
    return content + "".join(snippets)


def build_image(config: dict) -> str:
    """Build a Docker image whose cache key covers all verification inputs."""
    if not docker_available():
        raise RuntimeError("Docker is not available or its daemon is not running")
    if not gvisor_available():
        logger.warning("gVisor (runsc) is not registered with Docker; running without gVisor isolation.")
    digest = hashlib.sha256()
    for key in ("dockerfile", "requirements", "verifier"):
        digest.update(config[key].read_bytes())
    tag = f"satyrn-library-sft-{config['name'].lower()}:{digest.hexdigest()[:16]}"
    with TemporaryDirectory() as directory:
        context = Path(directory)
        shutil.copyfile(config["requirements"], context / "requirements.txt")
        shutil.copyfile(config["verifier"], context / "test_contracts.py")
        return build_docker_image(tag, config["dockerfile"], context=context)


def check_calls(code: str, calls: list[str]) -> None:
    """Require the requested syntactic calls; runtime tests check actual behavior."""
    tree = ast.parse(code)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                found.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                found.add(node.func.attr)
    missing = set(calls) - found
    if missing:
        raise ValueError(f"Missing required API calls: {', '.join(sorted(missing))}")


def verify(code: str, task: dict, image: str, timeout: int) -> None:
    """Reject code that fails the independent tests in a fresh Docker container."""
    check_calls(code, task["calls"])
    with TemporaryDirectory() as directory:
        path = Path(directory)
        path.chmod(0o755)
        (path / "solution.py").write_text(code, encoding="utf-8")
        container = DockerContainer(
            image,
            workdir="/workspace",
            env={"LIBRARY_SFT_TASK": task["id"], "PYTHONDONTWRITEBYTECODE": "1"},
            volumes={path: "/input:ro"},
            gvisor=gvisor_available(),
            extra_args=[
                "--network=none",
                "--cap-drop=ALL",
                "-u",
                "65534:65534",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev",
            ],
        )
        try:
            result = container.run(
                [
                    "python",
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-W",
                    "error::DeprecationWarning",
                    "/opt/library-sft/test_contracts.py",
                ],
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"Verification timed out after {timeout}s") from error
        if result.returncode:
            raise ValueError(f"Behavioral verification failed (exit {result.returncode}): {result.stdout[-4000:]}")
        if not re.search(r"\b[1-9]\d* passed\b", result.stdout) or re.search(
            r"\b[1-9]\d* (?:skipped|xfailed|xpassed)\b", result.stdout
        ):
            raise ValueError(f"Behavioral verification did not execute all tests: {result.stdout[-4000:]}")


def generate_line(model: Model, reviewer: Model, config: dict, task: dict, source: str, image: str) -> dict:
    """Generate code, verify it, then review the complete answer against the documentation."""
    context = Context()
    context.system_prompt = "You are a Python library instructor. Write accurate, concise teaching examples."
    context.add(task["document"], source)
    context.set_json_schema(
        {
            "type": "object",
            "properties": {key: {"type": "string"} for key in ("code", "explanation", "trace")},
            "required": ["code", "explanation", "trace"],
        }
    )
    prompt = (
        f"{task['prompt']}\nWrite a complete, importable Python module, not a running server. "
        f"Use direct calls named {', '.join(task['calls'])}. Do not write tests. "
        "Return code, a short explanation without code blocks, and a concise reasoning trace."
    )
    last_error = ""
    for _ in range(3):
        generated = model.generate(prompt + (f"\nPrevious attempt failed: {last_error}" if last_error else ""), context)
        try:
            code = generated["code"].strip()
            verify(code, task, image, config.get("timeout", 30))
            break
        except (ValueError, SyntaxError) as error:
            last_error = str(error)
    else:
        raise ValueError(last_error)

    explanation = generated["explanation"].strip()
    if "```" in explanation:
        raise ValueError("Explanation contains an unverified code block")
    response = f"{explanation}\n\n```python\n{code}\n```" if explanation else f"```python\n{code}\n```"
    review = Context()
    review.system_prompt = "Review this training example strictly against the supplied documentation."
    review.add(task["document"], source)
    review.set_json_schema(
        {
            "type": "object",
            "properties": {"passed": {"type": "boolean"}, "judgement": {"type": "string"}},
            "required": ["passed", "judgement"],
        }
    )
    verdict = reviewer.generate(
        f"Question: {task['prompt']}\nAnswer: {response}\nTrace: {generated['trace']}\n"
        "Reject if any part is incorrect, contradicts the documentation, or fails to answer the question.",
        review,
    )
    if not verdict["passed"]:
        raise ValueError(f"Documentation review rejected example: {verdict['judgement']}")
    return {
        "prompt": [{"role": "user", "content": task["prompt"]}],
        "completion": [{"role": "assistant", "content": response}],
        "code": code,
        "trace": generated["trace"],
        "library": config["name"],
        "library_version": config["version"],
        "documentation_repo": config["documentation"]["repo"],
        "documentation_commit": config["documentation"]["commit"],
        "documentation_path": task["document"],
        "task_id": task["id"],
    }


@click.command("library-sft")
@click.option("--manifest", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--docs-dir",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Use a local checkout at the manifest's exact commit.",
)
@output_options
@model_option
@click.option("--review-model", default=None, help="Independent review model (defaults to --model).")
@click.option("--workers", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--limit", type=click.IntRange(min=1), default=None)
@click.option("--preview", is_flag=True, default=False)
def main(
    manifest: Path,
    docs_dir: Path | None,
    output_path: Path,
    model_name: str,
    review_model: str | None,
    workers: int,
    limit: int | None,
    preview: bool,
) -> None:
    """Generate tested SFT examples from library documentation and a YAML manifest."""
    try:
        config = load_config(manifest)
        model = get_llm("deepseek", model_name)
        reviewer = get_llm("deepseek", review_model or model_name)
        checkout = prepare_docs(config, docs_dir)
        image = build_image(config)
        # Fail before generation if any selected source page cannot be read.
        documents = {task["document"]: document_context(checkout, task["document"]) for task in config["tasks"]}
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError, yaml.YAMLError) as error:
        raise click.ClickException(str(error)) from error

    output = DatasetOutput(output_path)
    skip = output.skip_ids()

    def identifier(task: dict) -> str:
        return stable_hash(
            config["name"],
            config["version"],
            config["documentation"]["commit"],
            image,
            json.dumps(task, sort_keys=True),
        )

    tasks = [task for task in config["tasks"] if identifier(task) not in skip][:limit]

    def process(task: dict) -> tuple[dict | None, str | None]:
        try:
            return generate_line(model, reviewer, config, task, documents[task["document"]], image), None
        except Exception as error:
            logger.warning("%s failed: %s", task["id"], error)
            return None, str(error)

    passed = failed = 0
    with container_cleanup():
        for task, (row, reason) in run_parallel(tasks, process, workers):
            output.write(identifier(task), row, reason)
            if row is None:
                failed += 1
            else:
                passed += 1
                if preview:
                    print_dataset_line(row)
    click.echo(f"Passed: {passed}; failed: {failed}")
