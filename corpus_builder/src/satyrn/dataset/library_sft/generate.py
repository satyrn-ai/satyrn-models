"""Generate and review verified SFT examples from a library ideas file."""

import logging
import subprocess
from pathlib import Path

import click

from satyrn.dataset.library_sft.idea import LibraryIdea
from satyrn.dataset.library_sft.manifest import docs_option, document_context, load_source
from satyrn.dataset.library_sft.verify import build_image, check_tests, verify
from satyrn.dataset.llm.context import Context
from satyrn.dataset.llm.models import Model, get_llm, model_option
from satyrn.dataset.utils.dataset_io import output_options
from satyrn.dataset.utils.generation import GenerationFailure, generate_dataset

logger = logging.getLogger(__name__)


def generate_tests(model: Model, idea: LibraryIdea, source: str) -> str:
    """Derive the expected behavior from the request before seeing any solution."""
    context = Context()
    context.system_prompt = "Write independent, deterministic pytest tests for Python library exercises."
    context.add(idea.doc_path, source)
    context.set_json_schema(
        {
            "type": "object",
            "properties": {"test_code": {"type": "string"}},
            "required": ["test_code"],
        }
    )
    result = model.generate(
        f"Request for {idea.library} {idea.library_version}: {idea.description}\n"
        "Return a complete pytest module as plain Python in test_code. Import the requested public "
        "interface from solution. Use assert statements to verify observable behavior, including "
        "edge cases and errors specified by the request. For FastAPI use fastapi.testclient.TestClient "
        "in process. No network, server, mocks of the solution, skipped tests or implementation details.",
        context,
    )
    test_code = result["test_code"].strip()
    check_tests(test_code)
    return test_code


def build_dataset_line(model: Model, reviewer: Model, idea: LibraryIdea, source: str, image: str, timeout: int) -> dict:
    """Verify the solution and review the answer and tests against the same page."""
    test_code = generate_tests(model, idea, source)
    context = Context()
    context.system_prompt = "You are a Python library instructor. Write accurate, concise teaching examples."
    context.add(idea.doc_path, source)
    context.set_json_schema(
        {
            "type": "object",
            "properties": {key: {"type": "string"} for key in ("code", "explanation", "trace")},
            "required": ["code", "explanation", "trace"],
        }
    )
    prompt = (
        f"{idea.description}\nWrite a complete, importable Python module, not a running server. "
        f"Use direct calls named {', '.join(idea.calls)}. Do not write tests. "
        "Return code, a short explanation without code blocks, and a concise reasoning trace."
    )
    last_error = ""
    for _ in range(3):
        generated = model.generate(prompt + (f"\nPrevious attempt failed: {last_error}" if last_error else ""), context)
        try:
            code = generated["code"].strip()
            verify(code, test_code, idea.calls, image, timeout)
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
    review.add(idea.doc_path, source)
    review.set_json_schema(
        {
            "type": "object",
            "properties": {"passed": {"type": "boolean"}, "judgement": {"type": "string"}},
            "required": ["passed", "judgement"],
        }
    )
    verdict = reviewer.generate(
        f"Question: {idea.description}\nAnswer: {response}\nTrace: {generated['trace']}\n"
        f"Verification tests: {test_code}\n"
        "Reject trivial tests, missing coverage, assumptions about unspecified details or copies of the solution. "
        "Reject if any part is incorrect, contradicts the documentation, or fails to answer the question.",
        review,
    )
    if not verdict["passed"]:
        raise ValueError(f"Documentation review rejected example: {verdict['judgement']}")
    return {
        "prompt": [{"role": "user", "content": idea.description}],
        "completion": [{"role": "assistant", "content": response}],
        "code": code,
        "test_code": test_code,
        "trace": generated["trace"],
        "library": idea.library,
        "library_version": idea.library_version,
        "documentation_commit": idea.documentation_commit,
        "documentation_path": idea.doc_path,
        "task_id": idea.identifier(),
    }


@click.command("library-sft")
@click.option("-i", "--ideas-path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--manifest", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@docs_option
@output_options
@model_option
@click.option("--review-model", default=None, help="Independent review model (defaults to --model).")
@click.option("--workers", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--limit", type=click.IntRange(min=1), default=None)
@click.option("--preview", is_flag=True, default=False)
def main(
    ideas_path: Path,
    manifest: Path,
    docs_dir: Path | None,
    output_path: Path,
    model_name: str,
    review_model: str | None,
    workers: int,
    limit: int | None,
    preview: bool,
) -> None:
    """Generate tested SFT examples from library documentation ideas."""
    config, checkout = load_source(manifest, docs_dir)
    try:
        model = get_llm("deepseek", model_name)
        reviewer = get_llm("deepseek", review_model or model_name)
        image = build_image(config)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise click.ClickException(str(error)) from error

    def process_idea(idea: LibraryIdea) -> dict | GenerationFailure:
        if (
            idea.library != config["name"]
            or idea.library_version != config["version"]
            or idea.documentation_commit != config["documentation"]["commit"]
            or not Path(idea.doc_path).full_match(config["documentation"]["pages"])
        ):
            raise click.ClickException(f"Idea {idea.identifier()} does not match {manifest}")
        try:
            source = document_context(checkout, idea.doc_path)
            row = build_dataset_line(model, reviewer, idea, source, image, config.get("timeout", 30))
            row["documentation_repo"] = config["documentation"]["repo"]
            return row
        except Exception as error:
            logger.warning("%s failed: %s", idea.identifier(), error)
            return GenerationFailure(str(error))

    generate_dataset(
        ideas_path, output_path, process_idea, workers=workers, limit=limit, preview=preview, kind="library-sft"
    )
