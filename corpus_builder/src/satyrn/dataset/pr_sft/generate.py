"""Generate agentic SFT examples from pull requests."""

import json
import logging
import os
import re
import subprocess
import traceback
from pathlib import Path

import click

from satyrn.dataset.agentic_sft import extract_session
from satyrn.dataset.inputs.repos import ClonedRepo
from satyrn.dataset.llm.context import Context
from satyrn.dataset.llm.models import Model, get_llm, model_option
from satyrn.dataset.pr_sft.repos import CommitDiff, PullRequestCommit, RepoConfig, clone_repository
from satyrn.dataset.pr_sft.runner import TddContainer, TddPiHarness, build_tdd_image
from satyrn.dataset.utils.dataset_io import output_options
from satyrn.dataset.utils.generation import PullRequestIdea, generate_dataset, load_ideas

logger = logging.getLogger(__name__)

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


def summarize_test_paths(test_files: list[str], max_items: int = 10) -> list[str]:
    """Return test file paths, grouping into parent directories until at most max_items remain."""
    paths = [Path(path) for path in dict.fromkeys(test_files)]
    while len(paths) > max_items:
        parents = [path.parent if path.parent != path else path for path in paths]
        collapsed = list(dict.fromkeys(parents))
        if collapsed == paths:
            break
        paths = collapsed
    summarized = [path.as_posix() for path in paths]
    return summarized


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

    generated = model.generate("Write the TDD task prompt for this change.", context)
    generated_prompt = str(generated).strip()
    summarized_paths = summarize_test_paths(commit_diff.test_files)
    test_files_list = "\n".join(f"- {path}" for path in summarized_paths)
    pytest_hint = f' (filter with `-k "{pytest_k_expression}"`)' if pytest_k_expression is not None else ""
    tdd_rules = (
        f"Read-only test files{pytest_hint}:\n"
        f"{test_files_list}\n\n"
        "Rules:\n"
        "- Test files are read-only and must not be modified.\n"
        "- Run only a few tests at a time (use `-k` or specific test node IDs); "
        "never run an entire large test file at once."
    )
    task_prompt = f"{generated_prompt}\n\n{tdd_rules}"
    return task_prompt


def build_dataset_line(
    model: Model,
    idea: PullRequestIdea,
    repository: ClonedRepo,
    config: RepoConfig,
    agent_model: str,
    sessions_directory: Path | None,
) -> dict | None:
    """Generate a task and return the agent's successful session."""
    commit = PullRequestCommit(repository, idea.commit_sha, idea.pull_request_number)
    commit_diff = commit.extract_diffs()
    test_files = commit_diff.test_files
    if not test_files:
        return None
    pytest_k_expression = extract_changed_test_names(commit_diff.test_diff)
    pr_id = f"#{commit.pull_request_number}" if commit.pull_request_number is not None else commit.commit_sha[:7]
    subject = repository.commit_message(commit.commit_sha).splitlines()[0]
    logger.info("Running %s: %s", pr_id, subject)

    expected_hashes = commit.compute_test_hashes(test_files)
    container = TddContainer(config)
    try:
        with TddPiHarness(container, agent_model) as harness:
            container.prepare(commit, config.install_cmd)
            baseline = container.run_tests(test_files, pytest_k_expression, config.tests_timeout)
            if baseline.returncode == 0:
                logger.info("%s [baseline] tests already pass", pr_id)
                return None
            if baseline.returncode != 1:
                output = baseline.stderr or baseline.stdout
                logger.warning("%s [baseline] failed to run (exit %s)\n%s", pr_id, baseline.returncode, output)
                return None
            description = commit.fetch_description()
            task_prompt = generate_tdd_task_prompt(model, description, commit_diff, pytest_k_expression)
            logger.info("%s [agent] started", pr_id)
            harness.agent_run(task_prompt)
            if not container.verify_test_hashes(expected_hashes):
                logger.warning("%s [verify_tests] test contents changed", pr_id)
                return None
            result = container.run_tests(test_files, pytest_k_expression, config.tests_timeout)
            if result.returncode:
                logger.info(
                    "%s [eval] tests failed (exit %s)\n%s\n%s", pr_id, result.returncode, result.stdout, result.stderr
                )
                return None
            payload = json.loads(harness.render_session())
            if os.environ["DEEPSEEK_API_KEY"] in json.dumps(payload):
                raise ValueError("The agent session contains the API key")
            prompt, completion = extract_session(payload["messages"], task_prompt)
            if sessions_directory is not None:
                prefix = "commit"
                if commit.pull_request_number is not None:
                    prefix = f"pr{commit.pull_request_number}"
                destination = sessions_directory / f"{prefix}_{commit.commit_sha}.jsonl"
                harness.save_session(destination)
            logger.info("%s [done] ok", pr_id)
            return {"prompt": prompt, "completion": completion, "tools": payload["tools"]}
    except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
        call = traceback.extract_tb(error.__traceback__)[0]
        reason = f"timed out after {error.timeout:g}s" if isinstance(error, subprocess.TimeoutExpired) else error
        logger.warning("%s [%s] %s", pr_id, call.line, reason)
        return None


@click.command("pr-sft")
@click.option("-i", "--ideas-path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@output_options
@model_option
@click.option("--agent-model", default="deepseek/deepseek-v4-pro", show_default=True)
@click.option("--workers", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--limit", type=click.IntRange(min=1), default=None)
@click.option("--preview", is_flag=True, default=False)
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
    sessions_directory: Path | None,
) -> None:
    """Generate agentic SFT examples from pull request ideas."""
    model = get_llm("deepseek", model_name)
    targets = {idea.target for idea in load_ideas(ideas_path, "pr-sft") if isinstance(idea, PullRequestIdea)}
    repos_by_target: dict[str, tuple[ClonedRepo, RepoConfig]] = {}
    for target in sorted(targets):
        config = RepoConfig.get(target)
        repository = clone_repository(config.repo)
        build_tdd_image(config, repository)
        repos_by_target[target] = (repository, config)

    def process_idea(idea: PullRequestIdea) -> dict | None:
        repository, config = repos_by_target[idea.target]
        return build_dataset_line(model, idea, repository, config, agent_model, sessions_directory)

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
