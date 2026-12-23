"""Propose testable user requests from a library's Markdown pages."""

import logging
from dataclasses import asdict
from pathlib import Path

import click

from satyrn.dataset.library_sft.idea import LibraryIdea
from satyrn.dataset.library_sft.manifest import docs_option, document_context, load_source
from satyrn.dataset.llm.context import Context
from satyrn.dataset.llm.models import Model, SchemaValidationError, get_llm, model_option
from satyrn.dataset.utils.concurrency import run_parallel
from satyrn.dataset.utils.dataset_io import output_options, write_jsonl_file
from satyrn.dataset.utils.preview import print_ideas

logger = logging.getLogger(__name__)


def generate_ideas(model: Model, config: dict, document: str, source: str) -> list[LibraryIdea]:
    """Let the model propose tasks only. Assign provenance from the checkout."""
    context = Context()
    context.system_prompt = "You design practical programming exercises grounded in library documentation."
    context.add(document, source)
    task_schema = {
        "type": "object",
        "properties": {
            "description": {"type": "string", "pattern": r"\S"},
            "calls": {
                "type": "array",
                "items": {"type": "string", "pattern": "^[A-Za-z_][A-Za-z_0-9]*$"},
                "minItems": 1,
                "uniqueItems": True,
            },
        },
        "required": ["description", "calls"],
    }
    context.set_json_schema(
        {
            "type": "object",
            "properties": {"ideas": {"type": "array", "items": task_schema, "maxItems": 5, "uniqueItems": True}},
            "required": ["ideas"],
        }
    )
    result = model.generate(
        f"Propose up to five distinct tasks using {config['name']} {config['version']} from this page. "
        "Return no ideas if there is no suitable feature. Write each description as a standalone user "
        "request for an importable Python module. Specify the public names, inputs, outputs and error "
        "cases precisely enough to test offline. For web APIs specify the app name, routes, status codes "
        "and payloads. Avoid external services, network access and starting servers. List only essential "
        "API calls required by the request in calls, using unqualified names. Omit solutions and tests.",
        context,
        thinking=True,
    )
    return [
        LibraryIdea(
            config["name"],
            config["version"],
            config["documentation"]["commit"],
            document,
            task["description"].strip(),
            task["calls"],
        )
        for task in result["ideas"]
    ]


@click.command("library-sft")
@click.option(
    "-i",
    "--input",
    "--manifest",
    "manifest",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Library YAML manifest.",
)
@docs_option
@output_options
@model_option
@click.option("--workers", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--preview", is_flag=True)
def main(
    manifest: Path, docs_dir: Path | None, output_path: Path, model_name: str, workers: int, preview: bool
) -> None:
    """Generate library SFT ideas from the pinned documentation."""
    config, checkout = load_source(manifest, docs_dir)
    pattern = config["documentation"]["pages"]
    documents = sorted(str(page.relative_to(checkout)) for page in checkout.glob(pattern) if page.is_file())
    if not documents:
        raise click.ClickException(f"No documentation pages matched {pattern}")
    try:
        model = get_llm("deepseek", model_name)
    except KeyError as error:
        raise click.ClickException(f"Missing environment variable: {error}") from error

    def process_doc(document: str) -> list[LibraryIdea]:
        try:
            return generate_ideas(model, config, document, document_context(checkout, document))
        except SchemaValidationError as error:
            logger.warning("Skipping %s: %s", document, error)
            return []

    for _, ideas in run_parallel(documents, process_doc, workers):
        write_jsonl_file(output_path, (asdict(idea) for idea in ideas))
        if preview and ideas:
            print_ideas(ideas)
