"""Tests for YAML-driven download-inputs and decoupled repo CPT generation."""

import json
import urllib.request
from pathlib import Path

import pytest
from click.testing import CliRunner
from git import Repo

from satyrn.dataset import cpt
from satyrn.dataset.inputs import cli_collect_doc_changes, cli_download_inputs, docs
from satyrn.dataset.inputs.docs import DocSection, load_doc_sections
from satyrn.dataset.inputs.repos import ClonedRepo, GitHubRepo, RepoSection, load_repo_sections


def test_manifests_load_and_entries_are_valid() -> None:
    doc_sections = load_doc_sections()
    repo_sections = load_repo_sections()

    assert {"3.14", "3.15"} <= set(doc_sections)
    assert set(repo_sections) == {"web", "datasci", "misc"}

    for section in repo_sections.values():
        for repo in section.repos:
            assert repo.owner
            assert repo.name
            assert repo.ref
            assert repo.includes


def test_github_repo_from_url_validates_format() -> None:
    repo = GitHubRepo.from_url("https://github.com/django/django@6.1.3")
    assert repo == GitHubRepo("django", "django", "6.1.3")
    assert repo.clone_url == "https://github.com/django/django.git"
    assert GitHubRepo.from_url("https://github.com/pallets/flask") == GitHubRepo("pallets", "flask", None)

    with pytest.raises(ValueError):
        GitHubRepo.from_url("github://django/django")


def test_shallow_clone_preserves_tag_and_supports_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upstream_dir = tmp_path / "upstream"
    upstream = Repo.init(upstream_dir)
    (upstream_dir / "app.py").write_text("v1\n", encoding="utf-8")
    upstream.index.add(["app.py"])
    first_sha = upstream.index.commit("v1").hexsha
    upstream.create_tag("3.1.3")

    (upstream_dir / "app.py").write_text("v2\n", encoding="utf-8")
    upstream.index.add(["app.py"])
    upstream.index.commit("v2")

    monkeypatch.setattr(GitHubRepo, "clone_url", property(lambda self: str(upstream_dir)))

    tag_dest = tmp_path / "tag_clone"
    cloned_tag = GitHubRepo("pallets", "flask", "3.1.3").shallow_clone(tag_dest)
    assert cloned_tag == ClonedRepo(tag_dest)
    assert GitHubRepo("pallets", "flask", "3.1.3").shallow_clone(tag_dest) is None
    assert cloned_tag.version == "3.1.3"
    assert (tag_dest / "app.py").read_text(encoding="utf-8") == "v1\n"

    sha_dest = tmp_path / "sha_clone"
    assert GitHubRepo("ansible", "awx", first_sha).shallow_clone(sha_dest) == ClonedRepo(sha_dest)
    assert (sha_dest / "app.py").read_text(encoding="utf-8") == "v1\n"


def test_repo_section_download_prunes_unwanted_files_and_keeps_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream_dir = tmp_path / "upstream"
    upstream = Repo.init(upstream_dir)
    (upstream_dir / "pydantic" / "_internal").mkdir(parents=True)
    (upstream_dir / "pydantic" / "tests").mkdir(parents=True)
    (upstream_dir / "docs" / "en").mkdir(parents=True)
    (upstream_dir / "docs" / "zh").mkdir(parents=True)

    (upstream_dir / "README.md").write_text("# Pydantic\n\n" + ("Validation.\n" * 20), encoding="utf-8")
    reexports = "# Copyright\n" + ("from .main import BaseModel\n" * 10)
    (upstream_dir / "pydantic" / "__init__.py").write_text(reexports, encoding="utf-8")
    (upstream_dir / "pydantic" / "main.py").write_text("class BaseModel:\n    pass\n", encoding="utf-8")
    (upstream_dir / "pydantic" / "_internal" / "gen.py").write_text("internal = 1\n", encoding="utf-8")
    (upstream_dir / "pydantic" / "tests" / "test_main.py").write_text("assert True\n", encoding="utf-8")
    (upstream_dir / "pydantic" / "blob.py").write_text("x = '" + ("a" * 5000) + "'\n", encoding="utf-8")
    (upstream_dir / "docs" / "en" / "guide.md").write_text("# Guide\n\n" + ("Guide text.\n" * 20), encoding="utf-8")
    (upstream_dir / "docs" / "en" / "legacy.rst").write_text("RST\n", encoding="utf-8")
    (upstream_dir / "docs" / "zh" / "guide.md").write_text("# ZH\n", encoding="utf-8")
    (upstream_dir / "pydantic" / "linked_dir").symlink_to(upstream_dir / "docs" / "en")
    upstream.index.add(upstream.untracked_files)
    upstream.index.commit("init")
    upstream.create_tag("v2.14.4")

    monkeypatch.setattr(GitHubRepo, "clone_url", property(lambda self: str(upstream_dir)))

    section = RepoSection(
        name="web",
        repos=(
            GitHubRepo.from_manifest_entry(
                {
                    "repo": "https://github.com/pydantic/pydantic@v2.14.4",
                    "include": ["pydantic", "docs", "README.md"],
                    "exclude": ["_internal"],
                }
            ),
        ),
    )
    section.download(tmp_path)

    cloned = ClonedRepo(tmp_path / "inputs" / "repos" / "web" / "pydantic" / "pydantic")
    kept_files = sorted(path.relative_to(cloned.path).as_posix() for path in cloned.files())
    assert kept_files == ["README.md", "docs/en/guide.md", "pydantic/main.py"]
    assert (cloned.path / ".git").is_dir()


def test_cpt_cli_writes_section_jsonl_without_manifest(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repos" / "web" / "pallets" / "flask"
    (repo_dir / "src" / "flask").mkdir(parents=True)
    (repo_dir / "src" / "flask" / "app.py").write_text("class Flask:\n    pass\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.create_remote("origin", "https://github.com/pallets/flask.git")
    repo.index.add(["src/flask/app.py"])
    repo.index.commit("release")
    repo.create_tag("3.1.3")

    out_path = tmp_path / "out" / "web.jsonl"
    result = CliRunner().invoke(cpt.main, ["--input", str(tmp_path / "repos" / "web"), "--output", str(out_path)])

    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {
            "filename": "github/pallets/flask/@3.1.3/src/flask/app.py",
            "text": (
                "### Project: flask\n### Version: 3.1.3\n### Filename: src/flask/app.py\n\nclass Flask:\n    pass\n\n"
            ),
        }
    ]


def test_download_inputs_cli_rejects_unknown_target() -> None:
    result = CliRunner().invoke(cli_download_inputs.main, ["unknown-target"])
    assert result.exit_code != 0
    assert "Unknown target 'unknown-target'" in result.output


def test_doc_section_download_writes_rst_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    downloaded: list[tuple[str, Path]] = []

    def fake_urlretrieve(url: str, filename: Path) -> None:
        downloaded.append((url, filename))
        filename.write_text(f"Downloaded from {url}\n", encoding="utf-8")

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_urlretrieve)

    section = DocSection(version="3.14", categories={"docs": {"PEP750": "https://example.com/pep-0750.rst"}})
    section.download(tmp_path)

    dest = tmp_path / "inputs" / "docs" / "python3.14" / "PEP750.rst"
    assert dest.read_text(encoding="utf-8") == "Downloaded from https://example.com/pep-0750.rst\n"
    assert downloaded == [("https://example.com/pep-0750.rst", dest)]


def test_cpt_cli_renders_rst_docs_to_jsonl(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "PEP750.rst").write_text("PEP 750\n=======\n\nTemplate strings.\n", encoding="utf-8")

    out_path = tmp_path / "out" / "cpt.jsonl"
    result = CliRunner().invoke(cpt.main, ["--input", str(docs_dir), "--output", str(out_path)])

    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["filename"] == "PEP750.rst"
    assert "# PEP 750" in rows[0]["text"]
    assert "Template strings." in rows[0]["text"]


def test_walk_source_files_skips_symlink_include(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (tmp_path / "outside.md").write_text("# Secret\n", encoding="utf-8")
    (repo_dir / "README.md").symlink_to(tmp_path / "outside.md")

    assert list(ClonedRepo(repo_dir).walk_source_files(repo_dir / "README.md", frozenset())) == []


def test_collect_doc_changes_cli_requires_conf_py(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli_collect_doc_changes.main, ["3.15", str(tmp_path)])
    assert result.exit_code != 0
    assert "No conf.py" in result.output


def test_collect_doc_changes_cli_extracts_sections_and_api_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_dir = tmp_path / "Doc"
    doc_dir.mkdir()
    (doc_dir / "conf.py").write_text('project = "test"\nroot_doc = "index"\n', encoding="utf-8")
    (doc_dir / "index.rst").write_text(
        "Test Docs\n=========\n\n"
        ".. function:: new_func()\n\n"
        "   .. versionadded:: 3.15\n\n"
        "   Added in 3.15.\n\n"
        "Old Section\n-----------\n\n"
        ".. versionadded:: 3.14\n\n"
        "Only in 3.14.\n\n"
        "Long Section\n------------\n\n" + ("Filler line.\n\n" * 260) + ".. versionchanged:: 3.15\n\n"
        "Changed in 3.15.\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(docs, "DOCTREE_CACHE_DIRECTORY", tmp_path / "doctree_cache")

    result = CliRunner().invoke(
        cli_collect_doc_changes.main, ["3.15", str(doc_dir), "--output", str(tmp_path / "datasets")]
    )

    assert result.exit_code == 0, result.output
    out_file = tmp_path / "datasets" / "inputs" / "docs" / "python3.15" / "changes" / "index.rst"
    output = out_file.read_text(encoding="utf-8")
    assert ".. function:: new_func()" in output
    assert "Changed in 3.15." in output
    assert "Only in 3.14." not in output
    assert "Long Section" not in output
