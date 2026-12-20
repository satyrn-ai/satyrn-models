"""PR SFT repository manifest, TDD commit helpers, and path filtering."""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import click
from git import Repo

from satyrn.dataset.harness.pi.harness import PI_IMAGE
from satyrn.dataset.inputs.repos import ClonedRepo, GitHubRepo
from satyrn.dataset.inputs.utils import DATASETS_DIRECTORY, load_manifest

DEFAULT_CLONE_DIRECTORY = DATASETS_DIRECTORY / "inputs" / "pr_sft"


@dataclass(frozen=True)
class CommitDiff:
    """Code diff, test diff, and active test file paths for one commit."""

    code_diff: str
    test_diff: str
    test_files: list[str]


@dataclass(frozen=True)
class RepoConfig:
    """Repository URL, install command, and path filters loaded from repos.yaml."""

    name: str
    repo: str
    install_cmd: str
    code: tuple[str, ...]
    excluded_code: tuple[str, ...]
    tests: tuple[str, ...]
    dockerfile: str | None = None
    base_image: str | None = None
    tests_timeout: int = 60
    env: dict[str, str] = field(default_factory=dict)

    @property
    def image(self) -> str:
        """Return the Docker image tag for this repository."""
        base_image = self.base_image or PI_IMAGE
        _, tag = base_image.split(":")
        return f"satyrn-pr-sft-{self.name}:{tag}"

    @classmethod
    def load_manifest(cls) -> dict[str, Self]:
        """Load repository configurations from pr-sft-repos.yaml."""
        raw_configs = load_manifest("pr-sft-repos.yaml")
        configs: dict[str, Self] = {}
        for name, entry in raw_configs.items():
            configs[name] = cls(
                name=name,
                repo=entry["repo"],
                install_cmd=entry["install_cmd"],
                code=tuple(entry["code"]),
                excluded_code=tuple(entry.get("excluded_code") or ()),
                tests=tuple(entry["tests"]),
                dockerfile=entry.get("dockerfile"),
                base_image=entry.get("base_image"),
                tests_timeout=entry.get("tests_timeout", 60),
                env=entry.get("env") or {},
            )
        return configs

    @classmethod
    def get(cls, target: str) -> Self:
        """Return the configuration for target, raising ClickException if unknown."""
        configs = cls.load_manifest()
        repo_config = configs.get(target)
        if repo_config is None:
            valid_targets = ", ".join(sorted(configs))
            raise click.ClickException(f"Unknown target '{target}'. Choose from: {valid_targets}")
        return repo_config

    def classify_changed_path(self, file_path: str) -> str:
        """Classify a changed repository path as code, test, or other."""
        normalized = file_path.strip()
        if not normalized.endswith(".py"):
            return "other"
        if matches_path(normalized, self.tests):
            return "test"
        if matches_path(normalized, self.code) and not matches_path(normalized, self.excluded_code):
            return "code"
        return "other"


@dataclass(frozen=True)
class PullRequestCommit:
    """A candidate commit in a cloned repository evaluated as a TDD task."""

    repository: ClonedRepo
    commit_sha: str
    pull_request_number: int | None = None

    def fetch_description(self) -> str:
        """Return the GitHub PR title and body when available, falling back to the commit message."""
        if self.pull_request_number is not None:
            description = self.repository.origin.fetch_pull_request_description(self.pull_request_number)
            if description:
                return description
        return self.repository.commit_message(self.commit_sha)

    def extract_diffs(self) -> CommitDiff:
        """Return the code diff, test diff, and active test file paths for this commit."""
        git = Repo(self.repository.path).git
        changed_paths_output = git.show("--name-only", "--format=", self.commit_sha)
        active_test_paths_output = git.diff_tree(
            "--no-commit-id", "--name-only", "--diff-filter=ACMR", "-r", self.commit_sha, "--", "tests/"
        )
        test_paths = [line.strip() for line in active_test_paths_output.splitlines() if line.strip().endswith(".py")]
        test_path_set = set(test_paths)
        code_paths: list[str] = []
        for raw_path in changed_paths_output.splitlines():
            file_path = raw_path.strip()
            if not file_path or file_path in test_path_set:
                continue
            if file_path.startswith("tests/") and file_path.endswith(".py"):
                continue
            code_paths.append(file_path)

        code_diff = ""
        if code_paths:
            code_diff = git.show("--format=", self.commit_sha, "--", *code_paths)

        test_diff = ""
        if test_paths:
            test_diff = git.show("--format=", self.commit_sha, "--", *test_paths)

        return CommitDiff(code_diff=code_diff.strip(), test_diff=test_diff.strip(), test_files=test_paths)

    def compute_test_hashes(self, test_files: list[str]) -> dict[str, str]:
        """Return SHA-256 hex digests for each test file at this commit."""
        commit = Repo(self.repository.path).commit(self.commit_sha)
        expected_hashes: dict[str, str] = {}
        for test_file in test_files:
            file_bytes = commit.tree[test_file].data_stream.read()
            expected_hashes[test_file] = hashlib.sha256(file_bytes).hexdigest()
        return expected_hashes


def clone_repository(github_url: str, base_dir: Path = DEFAULT_CLONE_DIRECTORY) -> ClonedRepo:
    """Clone github_url into base_dir/<owner>/<name> if needed and return a ClonedRepo."""
    remote = GitHubRepo.from_url(github_url)
    return remote.clone(base_dir / remote.owner / remote.name)


def matches_path(file_path: str, patterns: tuple[str, ...]) -> bool:
    """Return True if file_path matches any exact path or trailing-slash prefix in patterns."""
    for pattern in patterns:
        if pattern.endswith("/"):
            if file_path.startswith(pattern):
                return True
        elif file_path == pattern:
            return True
    return False
