"""Load a library manifest and its pinned documentation."""

import re
from pathlib import Path

import click
import yaml
from git import GitError, Repo

from satyrn.dataset.inputs.repos import GitHubRepo
from satyrn.dataset.inputs.utils import DATASETS_DIRECTORY


def load_config(path: Path) -> dict:
    """Validate the library and documentation source shared by both stages."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("documentation"), dict):
        raise ValueError("Expected a library manifest with a documentation section")
    if "tasks" in config or "verifier" in config:
        raise ValueError("Generate tasks with 'ideas library-sft' and remove tasks and verifier from the manifest")
    name = config.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or not config.get("version"):
        raise ValueError("Expected a library name and version")
    config["version"] = str(config["version"])
    docs = config["documentation"]
    if not all(isinstance(docs.get(key), str) and docs[key] for key in ("repo", "pages")):
        raise ValueError("Expected documentation.repo and documentation.pages")
    pattern = Path(docs["pages"])
    if pattern.is_absolute() or ".." in pattern.parts:
        raise ValueError("documentation.pages must be relative to the checkout")
    if not isinstance(docs.get("commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", docs["commit"]):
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


def load_source(manifest: Path, docs_dir: Path | None) -> tuple[dict, Path]:
    """Resolve a manifest and checkout for either CLI command."""
    try:
        config = load_config(manifest)
        return config, prepare_docs(config, docs_dir)
    except (OSError, ValueError, GitError, yaml.YAMLError) as error:
        raise click.ClickException(str(error)) from error


docs_option = click.option(
    "--docs-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Use a local checkout at the manifest's exact commit.",
)
