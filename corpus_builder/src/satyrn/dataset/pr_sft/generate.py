"""Generate agentic SFT examples from pull requests."""

import re
from pathlib import Path

import click

from satyrn.dataset.inputs.repos import ClonedRepo
from satyrn.dataset.llm.context import Context
from satyrn.dataset.llm.models import Model, get_llm, model_option
from satyrn.dataset.pr_sft.repos import CommitDiff, PullRequestCommit, RepoConfig, clone_repository
from satyrn.dataset.pr_sft.runner import TddRunner, build_tdd_image
from satyrn.dataset.utils.dataset_io import output_options
from satyrn.dataset.utils.generation import PullRequestIdea, generate_dataset, load_ideas

TDD_SYSTEM_PROMPT = """
You write concise, realistic Test-Driven Development (TDD) task prompts for an autonomous coding
agent working in a repository.

Workspace setup:
- The repository is checked out right before this change, except the PR's test files are already
  in place and are read-only.
- The agent must explore the codebase, implement the fix or feature, and make the tests pass
  without modifying any test files.

Rules for the prompt you write:
- Keep it short and natural: 1-2 concise paragraphs describing the problem and desired behavior in
  domain terms (use a short bullet list only if there are distinct edge cases).
- Do NOT use Markdown headings (`##`, `###`).
- Remember the test changes are ALREADY in place and read-only. Never ask the agent to add or
  update tests or test-side guards; only describe what the application must do to pass them.
- Do NOT spoil exploration: never name internal helper functions, source file paths, internal
  constants/thresholds, implementation steps, or mock/parameter shapes from the tests unless the
  public API requires them.
- Do NOT summarize individual test functions or assertions; the agent can read the test files.
- End with ONE closing sentence listing the exact test file(s) from "Read-only test files" and
  stating that test files are read-only and must not be modified (do not list them twice).
- Never mention PR numbers, diffs, commits, graders, or hidden solutions.
- Return only the task prompt text, with no preamble or surrounding commentary.

Example output:
MLflow AI Gateway endpoints can combine a primary model with ordered fallback models. A fallback
model that uses a provider MLflow serves through LiteLLM currently fails when the endpoint's
provider is created, even though the identical model works as a primary model:

- Providers that are valid LiteLLM providers but are not in MLflow's native provider registry (for
  example `vertex_ai_beta`, `fireworks_ai`, `sap`) fail with `Provider '<name>' not found`.
- Providers that have a legacy native provider class but are configured through LiteLLM (for
  example `togetherai`, `cohere`) fail with an invalid config type because the native class is
  constructed with a LiteLLM-oriented config.

Fallback model provider resolution must match primary model resolution for the same model
configuration. Native-config providers (`anthropic`, `azure`, `amazon-bedrock`,
`databricks-model-serving`) must continue to use their native implementations unchanged, and
fallback ordering, `max_attempts`, and the primary provider must not regress.

Run `tests/server/test_gateway_api.py` and make it pass. Test files are read-only and must not be
modified.
""".strip()


def extract_changed_test_names(test_diff: str) -> str | None:
    """Return a pytest expression for test functions touched in the diff."""
    hunk_pattern = re.compile(r"^@@[^@]*@@\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)")
    def_pattern = re.compile(r"^[+-]\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)")
    names: list[str] = []
    for line in test_diff.splitlines():
        match = hunk_pattern.match(line) or def_pattern.match(line)
        if match is None:
            continue
        test_name = match.group(1)
        if test_name not in names:
            names.append(test_name)
    if not names:
        return None
    expression = " or ".join(names)
    return expression


def generate_tdd_task_prompt(
    model: Model,
    pull_request_description: str,
    commit_diff: CommitDiff,
    pytest_k_expression: str | None,
) -> str:
    """Generate a task prompt from the pull request and its diff."""
    context = Context()
    context.system_prompt = TDD_SYSTEM_PROMPT
    context.add("PR description", pull_request_description)
    context.add("Application diff", commit_diff.code_diff)
    context.add("Test diff", commit_diff.test_diff)
    test_list = "\n".join(f"- {path}" for path in commit_diff.test_files)
    context.add("Read-only test files", test_list)
    if pytest_k_expression is not None:
        filter_instruction = (
            f'Include `-k "{pytest_k_expression}"` in the closing pytest command so the agent '
            "runs only the relevant tests."
        )
        context.add("Pytest filter", filter_instruction)

    generated = model.generate("Write the TDD task prompt for this change.", context)
    generated_prompt = str(generated).strip()
    tdd_rules = (
        "Rules:\n"
        "- Run only a few tests at a time (use `-k` or specific test node IDs); "
        "never run an entire large test file at once."
    )
    task_prompt = f"{generated_prompt}\n\n{tdd_rules}"
    return task_prompt


def build_dataset_line(
    model: Model,
    idea: PullRequestIdea,
    repository: ClonedRepo,
    runner: TddRunner,
) -> dict | None:
    """Generate a task and return the agent's successful session."""
    commit = PullRequestCommit(repository, idea.commit_sha, idea.pull_request_number)
    commit_diff = commit.extract_diffs()
    if not commit_diff.test_files:
        return None
    pytest_k_expression = extract_changed_test_names(commit_diff.test_diff)
    description = commit.fetch_description()
    task_prompt = generate_tdd_task_prompt(model, description, commit_diff, pytest_k_expression)
    return runner.agent_run(commit, task_prompt, commit_diff.test_files, pytest_k_expression)


@click.command("pr-sft")
@click.option("-i", "--ideas-path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@output_options
@model_option
@click.option("--agent-model", default="deepseek/deepseek-v4-pro", show_default=True)
@click.option("--workers", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--limit", type=click.IntRange(min=1), default=None)
@click.option("--preview", is_flag=True, default=False)
@click.option("--max-baseline-seconds", type=click.IntRange(min=5), default=60, show_default=True)
@click.option(
    "--sessions-directory",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
)
def main(
    ideas_path: Path,
    output_path: Path,
    model_name: str,
    agent_model: str,
    workers: int,
    limit: int | None,
    preview: bool,
    max_baseline_seconds: int,
    sessions_directory: Path | None,
) -> None:
    """Generate agentic SFT examples from pull request ideas."""
    model = get_llm("deepseek", model_name)
    targets = {idea.target for idea in load_ideas(ideas_path, "pr-sft") if isinstance(idea, PullRequestIdea)}
    runners: dict[str, tuple[ClonedRepo, TddRunner]] = {}
    for target in sorted(targets):
        config = RepoConfig.get(target)
        repository = clone_repository(config.repo)
        image = build_tdd_image(config, repository)
        runners[target] = (
            repository,
            TddRunner(image, agent_model, config.install_cmd, sessions_directory, max_baseline_seconds),
        )

    def process_idea(idea: PullRequestIdea) -> dict | None:
        repository, runner = runners[idea.target]
        return build_dataset_line(model, idea, repository, runner)

    generate_dataset(
        ideas_path,
        output_path,
        process_idea,
        workers=workers,
        limit=limit,
        preview=preview,
        kind="pr-sft",
    )


if __name__ == "__main__":
    main()
