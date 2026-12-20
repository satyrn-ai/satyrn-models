"""Scan a configured repository for squashed PRs suitable as SFT ideas."""

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self

import click
from git import NULL_TREE, Commit
from rich import box
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from satyrn.dataset.inputs.repos import ClonedRepo
from satyrn.dataset.pr_sft.repos import RepoConfig, clone_repository
from satyrn.dataset.utils.dataset_io import output_options, write_jsonl_file


@dataclass
class CommitDiffStats:
    """Line-change counts for a single squashed commit."""

    target: str
    commit_sha: str
    pull_request_number: int | None
    commit_date: str
    author_name: str
    author_email: str
    subject: str
    code_lines: int
    test_lines: int
    other_lines: int

    @property
    def code_percent(self) -> float:
        """Return code share of non-test changed lines as a percentage."""
        non_test_lines = self.code_lines + self.other_lines
        if non_test_lines == 0:
            return 0.0
        return (self.code_lines / non_test_lines) * 100.0

    @property
    def is_bot_author(self) -> bool:
        """Return whether the author is a bot or automation account."""
        name = self.author_name.strip().lower()
        email = self.author_email.strip().lower()
        return "[bot]" in name or "[bot]" in email or name.endswith(("-bot", "-automation")) or name == "copilot"

    @classmethod
    def from_commit(cls, commit: Commit, repo_config: RepoConfig) -> Self:
        """Count the code, test, and other lines changed by commit."""
        lines_by_category: Counter[str] = Counter()
        parent = commit.parents[0] if commit.parents else NULL_TREE
        for file_diff in commit.diff(parent, create_patch=True, R=True):
            changed_path = file_diff.b_path or file_diff.a_path
            category = repo_config.classify_changed_path(changed_path)
            lines_by_category[category] += count_changed_lines(file_diff.diff)

        return cls(
            target=repo_config.name,
            commit_sha=commit.hexsha,
            pull_request_number=extract_pull_request_number(commit.summary),
            commit_date=commit.authored_datetime.date().isoformat(),
            author_name=commit.author.name,
            author_email=commit.author.email,
            subject=commit.summary,
            code_lines=lines_by_category["code"],
            test_lines=lines_by_category["test"],
            other_lines=lines_by_category["other"],
        )

    def to_dict(self) -> dict[str, object]:
        """Return the JSONL record for this commit."""
        record = asdict(self)
        record["kind"] = "pr-sft"
        record["code_percent"] = round(self.code_percent, 1)
        return record


@dataclass
class IdeaFilter:
    """Thresholds a commit must meet to become an idea."""

    min_code_lines: int
    max_code_lines: int
    min_test_lines: int
    min_code_percent: float
    total: int = field(default=0, init=False)
    accepted: int = field(default=0, init=False)
    rejected_by_reason: Counter[str] = field(default_factory=Counter, init=False)

    def matches(self, commit: CommitDiffStats) -> bool:
        """Return True for non-bot commits within thresholds and record filter stats."""
        checks = {
            "bot author": commit.is_bot_author,
            f"code < {self.min_code_lines}": commit.code_lines < self.min_code_lines,
            f"code > {self.max_code_lines}": commit.code_lines > self.max_code_lines,
            f"tests < {self.min_test_lines}": commit.test_lines < self.min_test_lines,
            f"code % < {self.min_code_percent:.0f}": commit.code_percent < self.min_code_percent,
        }
        reasons = [reason for reason, failed in checks.items() if failed]
        self.total += 1
        self.accepted += not reasons
        self.rejected_by_reason.update(reasons)
        return not reasons

    def filter(self, commits: list[CommitDiffStats]) -> list[CommitDiffStats]:
        """Return the commits that match."""
        matching_commits = [commit for commit in commits if self.matches(commit)]
        return matching_commits

    def print_stats(self) -> None:
        """Print rejected commit percentages as a Rich table."""
        rejected = self.total - self.accepted
        if not rejected:
            return
        table = Table(title=f"Rejected commits ({rejected}/{self.total})", box=box.SIMPLE)
        table.add_column("Reason")
        table.add_column("Count", justify="right")
        table.add_column("%", justify="right")
        for reason, count in self.rejected_by_reason.most_common():
            table.add_row(reason, str(count), f"{count / rejected * 100:.0f}%")
        Console().print(table)


def count_changed_lines(patch: bytes) -> int:
    """Return the number of added and deleted lines in a unified diff."""
    changed_lines = 0
    for line in patch.decode("utf-8", errors="replace").splitlines():
        is_change = line.startswith(("+", "-"))
        is_file_header = line.startswith(("+++", "---"))
        if is_change and not is_file_header:
            changed_lines += 1
    return changed_lines


def extract_pull_request_number(subject: str) -> int | None:
    """Return the trailing (#12345) PR number from a commit subject if present."""
    match = re.search(r"\(#(\d+)\)\s*$", subject)
    if match is None:
        return None
    return int(match.group(1))


def render_ideas_table(ideas: list[CommitDiffStats], target: str, repository: ClonedRepo) -> None:
    """Print ideas as a Rich table."""
    github_url = f"https://github.com/{repository.origin.slug}"
    table = Table(title=f"{target} PR ideas ({len(ideas)})", box=box.SIMPLE)
    table.add_column("PR", justify="right", style="cyan", no_wrap=True)
    table.add_column("SHA", style="dim", no_wrap=True)
    table.add_column("Date", no_wrap=True)
    table.add_column("Code", justify="right", style="green", no_wrap=True)
    table.add_column("Tests", justify="right", style="blue", no_wrap=True)
    table.add_column("Other", justify="right", style="yellow", no_wrap=True)
    table.add_column("Code %", justify="right", no_wrap=True)
    table.add_column("Subject")

    for idea in ideas:
        if idea.pull_request_number is None:
            pr_label = "-"
        else:
            pr_url = f"{github_url}/pull/{idea.pull_request_number}"
            pr_label = f"[link={pr_url}]#{idea.pull_request_number}[/link]"
        table.add_row(
            pr_label,
            idea.commit_sha[:7],
            idea.commit_date,
            str(idea.code_lines),
            str(idea.test_lines),
            str(idea.other_lines),
            f"{idea.code_percent:.0f}%",
            idea.subject,
        )

    Console().print(table)


@click.command("pr-sft")
@click.option(
    "-i",
    "--input",
    "target",
    type=click.Choice(RepoConfig.load_manifest()),
    required=True,
    help="Target repository name from repos.yaml.",
)
@output_options
@click.option(
    "--max-commits",
    default=10_000,
    show_default=True,
    help="Maximum number of recent non-merge commits to scan.",
)
@click.option(
    "--since",
    default=None,
    help="Only scan commits after this git date (e.g. 2026-01-01).",
)
@click.option(
    "--min-code-lines",
    default=10,
    show_default=True,
    help="Minimum code lines changed (added + deleted).",
)
@click.option(
    "--max-code-lines",
    default=500,
    show_default=True,
    help="Maximum code lines changed (added + deleted).",
)
@click.option(
    "--min-test-lines",
    default=10,
    show_default=True,
    help="Minimum test lines changed (added + deleted).",
)
@click.option(
    "--min-code-percent",
    default=50.0,
    show_default=True,
    help="Minimum percentage of non-test changed lines in code.",
)
def main(
    target: str,
    output_path: Path,
    max_commits: int,
    since: str | None,
    min_code_lines: int,
    max_code_lines: int,
    min_test_lines: int,
    min_code_percent: float,
) -> None:
    """Scan a configured repository for squashed PRs and print the ideas."""
    repo_config = RepoConfig.get(target)
    repository = clone_repository(repo_config.repo)
    total_repo_commits = repository.commit_count()
    since_commits = repository.commit_count(since=since) if since is not None else total_repo_commits
    scan_total = min(since_commits, max_commits)

    commits = []
    for commit in tqdm(repository.commits(max_commits, since), total=scan_total, desc="Scanning repository"):
        commits.append(CommitDiffStats.from_commit(commit, repo_config))
    idea_filter = IdeaFilter(min_code_lines, max_code_lines, min_test_lines, min_code_percent)
    ideas = idea_filter.filter(commits)
    render_ideas_table(ideas, target, repository)
    Console().print(
        f"Scanned {len(commits)}/{total_repo_commits} non-merge commits, accepted {len(ideas)} "
        f"(skipped: {total_repo_commits - since_commits} by --since, {since_commits - scan_total} by --max-commits)"
    )
    idea_filter.print_stats()

    records = [idea.to_dict() for idea in ideas]
    write_jsonl_file(output_path, records)


if __name__ == "__main__":
    main()
