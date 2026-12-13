"""GitHub repository reference parsing, shallow cloning, and file filtering."""

import logging
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from git import Commit, GitCommandError, Repo
from github import Auth, Github, GithubException

from satyrn.dataset.inputs.utils import load_manifest

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GitHubRepo:
    """Represent a GitHub repository, optional git ref, and curation filters."""

    owner: str
    name: str
    ref: str | None = None
    includes: tuple[str, ...] = (".",)
    excludes: frozenset[str] = frozenset()

    @classmethod
    def from_url(cls, spec: str) -> "GitHubRepo":
        """Parse https://github.com/<owner>/<name>[@<ref>] into a GitHubRepo."""
        match = re.fullmatch(r"https://github\.com/([^/@]+)/([^/@]+?)(?:\.git)?(?:@([^/]+))?", spec)
        if match is None:
            raise ValueError(f"Expected https://github.com/<owner>/<repo>[@<ref>], got: {spec}")
        owner, name, ref = match.groups()
        return cls(owner=owner, name=name, ref=ref)

    @classmethod
    def from_manifest_entry(cls, entry: dict) -> "GitHubRepo":
        """Build a GitHubRepo from a YAML manifest mapping."""
        repo = cls.from_url(entry["repo"])
        includes = tuple(entry.get("include") or ["."])
        excludes = frozenset(entry.get("exclude") or [])
        return replace(repo, includes=includes, excludes=excludes)

    @property
    def slug(self) -> str:
        """Return owner/name."""
        return f"{self.owner}/{self.name}"

    @property
    def clone_url(self) -> str:
        """Return the HTTPS git clone URL."""
        return f"https://github.com/{self.slug}.git"

    def clone(self, destination: Path) -> "ClonedRepo":
        """Clone this repository into destination if needed and return a ClonedRepo."""
        if (destination / ".git").exists():
            return ClonedRepo(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        Repo.clone_from(self.clone_url, destination)
        return ClonedRepo(destination)

    @contextmanager
    def github_client(self) -> Iterator[Github]:
        """Yield an authenticated PyGithub client, suppressing GithubException."""
        token = os.environ.get("GITHUB_TOKEN")
        auth = Auth.Token(token) if token else None
        with Github(auth=auth, retry=None) as client:
            try:
                yield client
            except GithubException:
                return

    def fetch_pull_request_description(self, pull_request_number: int) -> str | None:
        """Return the GitHub PR title and body, or None if unavailable."""
        with self.github_client() as client:
            pull_request = client.get_repo(self.slug, lazy=True).get_pull(pull_request_number)
            title = (pull_request.title or "").strip()
            body = (pull_request.body or "").strip()
            if body:
                return f"{title}\n\n{body}"
            return title or None
        return None

    def shallow_clone(self, destination: Path) -> "ClonedRepo | None":
        """Shallow-clone this repository at ref into destination; return None if already present."""
        if destination.exists():
            logger.info("Skipping existing %s/%s", self.owner, self.name)
            return None

        target = self.ref or "HEAD"
        logger.info("Cloning %s/%s (%s)", self.owner, self.name, target)
        repo = Repo.init(destination)
        try:
            remote = repo.create_remote("origin", self.clone_url)
            try:
                # Preserve tag refs locally so `git describe --tags` resolves the tag name instead of a short SHA
                remote.fetch(f"refs/tags/{target}:refs/tags/{target}", depth=1)
            except GitCommandError:
                remote.fetch(target, depth=1)
            repo.git.checkout("FETCH_HEAD")
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise
        return ClonedRepo(destination)


def is_source_file(file_path: Path, max_line_chars: int = 4096) -> bool:
    """Return True if file_path is usable source text, excluding non-UTF-8, empty, short, and >4096-char-line files."""
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return False
    stripped = content.strip()
    if not stripped:
        return False
    if len(stripped) < 200 or file_path.name == "__init__.py":
        has_definition = file_path.suffix in {".py", ".pyi"} and re.search(
            r"^[ \t]*(?:async[ \t]+)?(?:def|class)\s", content, re.MULTILINE
        )
        if not has_definition:
            return False
    usable = all(len(line) <= max_line_chars for line in content.splitlines())
    return usable


@dataclass(frozen=True, slots=True)
class ClonedRepo:
    """Local shallow-cloned git repository on disk."""

    path: Path

    @classmethod
    def discover(cls, input_directory: Path) -> list["ClonedRepo"]:
        """Return cloned git repositories inside input_directory."""
        if (input_directory / ".git").is_dir():
            return [cls(input_directory)]
        repositories = [cls(git_dir.parent) for git_dir in sorted(input_directory.glob("*/*/.git")) if git_dir.is_dir()]
        return repositories

    @property
    def origin(self) -> GitHubRepo:
        """Return the GitHubRepo parsed from this repository's origin remote."""
        remote_url = Repo(self.path).remotes.origin.url
        return GitHubRepo.from_url(remote_url)

    @property
    def version(self) -> str:
        """Return the tag or short commit SHA describing HEAD."""
        return Repo(self.path).git.describe("--tags", "--always")

    def stage_local_clone(self, destination: Path) -> None:
        """Create an isolated local git clone at destination without hardlinks."""
        Repo.clone_from(str(self.path), destination, no_hardlinks=True)

    def commits(self, max_commits: int, since: str | None = None) -> Iterator[Commit]:
        """Yield recent non-merge commits, newest first."""
        yield from Repo(self.path).iter_commits(max_count=max_commits, no_merges=True, since=since)

    def commit_count(self, since: str | None = None) -> int:
        """Count non-merge commits."""
        arguments = ["--count", "--no-merges"]
        if since is not None:
            arguments.append(f"--since={since}")
        arguments.append("HEAD")
        return int(Repo(self.path).git.rev_list(*arguments))

    def commit_message(self, commit_sha: str) -> str:
        """Return the stripped commit message for commit_sha."""
        return str(Repo(self.path).commit(commit_sha).message).strip()

    def files(self) -> Iterator[Path]:
        """Yield non-.git files under this repository in sorted order."""
        for root_path, directory_names, file_names in os.walk(self.path):
            directory_names[:] = sorted(name for name in directory_names if name != ".git")
            root = Path(root_path)
            for file_name in sorted(file_names):
                yield root / file_name

    def should_exclude(self, path: Path, excludes: frozenset[str]) -> bool:
        """Return True if path matches any basename or repository-relative entry in excludes."""
        relative_path = path.relative_to(self.path).as_posix()
        excluded = path.name in excludes or relative_path in excludes
        return excluded

    def is_included_source(self, file_path: Path, excludes: frozenset[str]) -> bool:
        """Return True if file_path has a source extension, is not a symlink, and is not excluded."""
        extensions = {".py", ".pyi", ".md"}
        return (
            file_path.suffix in extensions
            and not file_path.is_symlink()
            and not self.should_exclude(file_path, excludes)
        )

    def walk_source_files(self, include_path: Path, excludes: frozenset[str]) -> Iterator[Path]:
        """Yield source files under include_path in sorted order."""
        ignored_directories = {
            ".git",
            "__pycache__",
            "node_modules",
            "build",
            "dist",
            ".venv",
            "migrations",
            "locale",
            "NEWS.d",
            "test",
            "tests",
            "testing",
            "benchmarks",
            "asv_bench",
        }

        if include_path.is_file():
            if self.is_included_source(include_path, excludes):
                yield include_path
            return

        for root_path, directory_names, file_names in os.walk(include_path):
            root = Path(root_path)
            kept_directories = [
                name
                for name in directory_names
                if name not in ignored_directories and not self.should_exclude(root / name, excludes)
            ]
            directory_names[:] = sorted(kept_directories)

            for file_name in sorted(file_names):
                file_path = root / file_name
                if self.is_included_source(file_path, excludes):
                    yield file_path

    def prune(self, includes: tuple[str, ...], excludes: frozenset[str]) -> None:
        """Delete files outside the curated include/exclude set while preserving .git."""
        kept_files: set[Path] = set()
        for include_item in includes:
            include_path = self.path / include_item
            if not include_path.exists():
                raise FileNotFoundError(f"Configured include path not found: {include_path}")
            for file_path in self.walk_source_files(include_path, excludes):
                if is_source_file(file_path):
                    kept_files.add(file_path)

        for root_path, directory_names, file_names in os.walk(self.path, topdown=False):
            root = Path(root_path)
            if ".git" in root.relative_to(self.path).parts:
                continue
            for file_name in file_names:
                file_path = root / file_name
                if file_path not in kept_files:
                    file_path.unlink()
            for directory_name in directory_names:
                if directory_name == ".git":
                    continue
                directory_path = root / directory_name
                if directory_path.is_symlink():
                    directory_path.unlink()
                elif not any(directory_path.iterdir()):
                    directory_path.rmdir()


@dataclass(frozen=True, slots=True)
class RepoSection:
    """Curated group of GitHub repositories from cpt-repos.yaml."""

    name: str
    repos: tuple[GitHubRepo, ...]

    def download(self, datasets_directory: Path) -> None:
        """Shallow-clone and prune each repository under datasets_directory/inputs/repos/<name>."""
        section_directory = datasets_directory / "inputs" / "repos" / self.name
        logger.info("Downloading %s repositories to %s", self.name, section_directory)
        for repo in self.repos:
            destination = section_directory / repo.owner / repo.name
            cloned_repo = repo.shallow_clone(destination)
            if cloned_repo is not None:
                cloned_repo.prune(repo.includes, repo.excludes)


def load_repo_sections() -> dict[str, RepoSection]:
    """Load curated repository sections from cpt-repos.yaml."""
    raw_sections = load_manifest("cpt-repos.yaml")
    sections = {
        section_name: RepoSection(
            name=section_name,
            repos=tuple(GitHubRepo.from_manifest_entry(entry) for entry in entries),
        )
        for section_name, entries in raw_sections.items()
    }
    return sections
