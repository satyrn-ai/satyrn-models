"""Generate ideas for dataset examples."""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click

from satyrn.dataset.agentic_sft import MIN_INITIAL_FILE_LENGTH
from satyrn.dataset.library_sft import ideas as library_sft_ideas
from satyrn.dataset.llm.context import Context
from satyrn.dataset.llm.models import Model, SchemaValidationError, get_llm, model_option
from satyrn.dataset.pr_sft import ideas as pr_sft_ideas
from satyrn.dataset.utils.concurrency import run_parallel
from satyrn.dataset.utils.dataset_io import output_options, write_jsonl_file
from satyrn.dataset.utils.generation import (
    PYTHON_CODE_RULES,
    SYSTEM_PROMPT,
    USE_CASE_RULES,
    Idea,
    IdeaKind,
)
from satyrn.dataset.utils.preview import print_ideas

logger = logging.getLogger(__name__)

SFT_IDEAS_PROMPT = """
The attached document describes a change in Python version {python_version}. Describe between 0 and 50
ideas for short, self-contained code blocks that would demonstrate the described features.

- Each idea is a short description of what the example would show, in one of two formats. The idea
  states its format: either a question a user might ask, answered with an example, or a function to write.
  Propose about as many function ideas as question ideas.
- A function idea names the function and its parameters and states what it returns, and where relevant the
  errors it raises and the edge cases it handles, precisely enough to write tests for it.
- Each idea shows behavior introduced in Python {python_version}: running it on the previous Python version
  must give a different result or an error.
- Propose fewer ideas if the document only covers a small change.
- Do not repeat the same idea.
- DO NOT propose ideas for parts of the document that cannot be demonstrated in Python, such as
  C API changes, shell commands and CLI invocations, or build configuration.

{rules}
"""

RL_IDEAS_PROMPT = """
The attached document describes a change in Python version {python_version}. Describe between 0 and 50
ideas for short programming tasks in which the solver must use the described features to produce a result.

- Each idea is one sentence describing, in words, the behavior the solver must produce: no function
  signature, code, dictionary keys, or attribute and method names.
- Each idea requires the solver to create or use the feature itself. Do not propose tasks that only
  read fields of an object handed to the solver.
- Ideas that differ only by input case are one idea; propose one idea per distinct skill.
- Propose fewer ideas if the document only covers a small change.
- Do not repeat the same idea.
- DO NOT propose ideas for parts of the document that cannot be exercised in Python code, such as
  C API changes, shell commands and CLI invocations, or build configuration.

{rules}
"""

AGENTIC_SFT_IDEAS_PROMPT = """
The attached document describes a change in Python version {python_version}. Describe between 0 and 50
ideas for coding tasks in which an agent edits, refactors or creates a single Python file so that it
uses the described features.

- Each idea describes the starting point: the file before the change, written without the described
  features, or no file if the task creates a new one. Name the function or behaviour the file
  provides. The file is a realistic module of at least {min_initial_file_length} lines, and the change
  touches only part of it.
- Each idea describes the end state: the file after the change, using the described features.
- The end state is importable code with defined behaviour: functions or classes, with no demo calls
  or asserts.
- Do not specify imports, private helper names or implementation choices.
- Define the behaviour precisely enough for unit tests to assert on its return values or exceptions.
  Every described behaviour can be triggered through the public interface with valid inputs. If the
  behaviour depends on an exact output format, state that format.
- Each idea says why a user would want the change. A change that only rewrites the syntax, with no
  benefit to the user, is not a task.
- The end state uses only the standard library.
- The file stands alone: it imports nothing from the project, so no sibling modules, packages or
  relative imports.
- At least half of the ideas edit or refactor an existing file, so the solver has to read the
  existing code. The rest create a new file. A refactor does not change the file's behaviour.
- Each task needs non-trivial logic that the solver writes, not only a call to an existing API.
- Each idea is one task with one outcome. Do not offer alternatives within an idea.
- Propose one idea per distinct skill, covering different parts of the document, not only its main
  use case. Write each idea as plain prose, without labels or headings.
- Propose fewer ideas if the document only covers a small change.

{rules}
"""

# Perhaps we should use the phrase 'making it more robust' rather than 'making it more secure'?
USE_CASE_IDEAS_PROMPT = """
The attached document describes a change in Python version {python_version}. Describe between 0 and 50
ideas for short practical Python programming problems that could benefit from the use of the described features.

- Each idea is a short description of a practical situation that can be solved with pure Python where the use
  of the described feature improves the code by simplifying it, making it more robust and/or secure,
  making it more elegant or a combination of the aforementioned.
- Propose fewer ideas if the document only covers a small change.
- Do not repeat the same idea.
- Propose fewer ideas when the ideas start becoming too similar to previous ideas.
- DO NOT propose ideas for parts of the document that cannot be demonstrated in Python, such as
  C API changes, shell commands and CLI invocations, or build configuration.

{rules}
"""

IDEAS_PROMPTS_AND_RULES: dict[IdeaKind, tuple[str, str]] = {
    "sft": (SFT_IDEAS_PROMPT, PYTHON_CODE_RULES),
    "rl": (RL_IDEAS_PROMPT, PYTHON_CODE_RULES),
    "agentic-sft": (AGENTIC_SFT_IDEAS_PROMPT, PYTHON_CODE_RULES),
    "use-case": (USE_CASE_IDEAS_PROMPT, USE_CASE_RULES),
}


def collect_input_docs(input_path: Path) -> list[Path]:
    """Return one input file or every RST document below an input directory."""
    return [input_path] if input_path.is_file() else sorted(input_path.rglob("*.rst"))


def generate_ideas(model: Model, doc_path: Path, python_version: str, kind: IdeaKind) -> list[Idea]:
    """Return distinct ideas of the given kind for features described in doc_path."""
    prompt_template, rules = IDEAS_PROMPTS_AND_RULES[kind]
    prompt = prompt_template.format(
        python_version=python_version,
        rules=rules,
        min_initial_file_length=MIN_INITIAL_FILE_LENGTH,
    )
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "ideas": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["ideas"],
    }
    context = Context()
    context.system_prompt = SYSTEM_PROMPT
    context.add(doc_path.name, doc_path)
    context.set_json_schema(schema)
    response = model.generate(prompt, context, thinking=True)
    return [Idea(doc_path, description, python_version, kind) for description in response["ideas"]]


def make_doc_ideas_command(kind: IdeaKind) -> click.Command:
    """Return a Click command that generates ideas of the given kind."""

    @click.command(kind)
    @click.option(
        "-i",
        "--input",
        "input_path",
        type=click.Path(exists=True, path_type=Path),
        required=True,
        help="Directory of source material to draw from, or a single doc file.",
    )
    @output_options
    @click.option("--python-version", required=True, help='Python version the ideas address, e.g. "3.15".')
    @model_option
    @click.option("--preview", is_flag=True, default=False, help="Print each idea after it is saved.")
    @click.option(
        "--workers", type=click.IntRange(min=1), default=1, help="Number of documents to process in parallel."
    )
    def command(
        input_path: Path,
        output_path: Path,
        python_version: str,
        model_name: str,
        preview: bool,
        workers: int,
    ) -> None:
        """Generate ideas for dataset examples."""
        model = get_llm("deepseek", model_name)
        input_docs = collect_input_docs(input_path)

        def process_doc(doc_path: Path) -> list[Idea]:
            """Generate and return the ideas for one source document."""
            try:
                doc_ideas = generate_ideas(model, doc_path, python_version, kind)
            except SchemaValidationError:
                # After repeated attempts, we did not get a response that satisfied the schema requirements
                logger.warning("Failed to generate schema compliant output for %s", doc_path.name)
                return []
            logger.info("Generated %d ideas for %s", len(doc_ideas), doc_path.name)
            return doc_ideas

        for doc_path, doc_ideas in run_parallel(input_docs, process_doc, workers):
            lines = []
            for idea in doc_ideas:
                idea_dict = asdict(idea)
                idea_dict["doc_path"] = str(doc_path.absolute())
                lines.append(idea_dict)
            if lines:
                write_jsonl_file(output_path, lines)
            if preview and doc_ideas:
                print_ideas(doc_ideas)

    return command


class IdeasGroup(click.Group):
    """Click group exposing one subcommand per doc-idea kind."""

    def list_commands(self, ctx: click.Context) -> list[str]:
        """Return available idea subcommand names."""
        return [*super().list_commands(ctx), *IDEAS_PROMPTS_AND_RULES]

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        """Return the subcommand for cmd_name."""
        if cmd_name in IDEAS_PROMPTS_AND_RULES:
            return make_doc_ideas_command(cmd_name)
        return super().get_command(ctx, cmd_name)


@click.group("ideas", cls=IdeasGroup)
def main() -> None:
    """Generate ideas for dataset examples."""


main.add_command(library_sft_ideas.main)
main.add_command(pr_sft_ideas.main)
