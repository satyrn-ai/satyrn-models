"""Download PEP/whatsnew docs and collect CPython version-change documentation."""

import logging
import pickle
import re
import tempfile
import urllib.request
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from docutils import nodes
from sphinx import addnodes
from sphinx.application import ENV_PICKLE_FILENAME, Sphinx

from satyrn.dataset.inputs.utils import load_manifest

logger = logging.getLogger(__name__)

DOCTREE_CACHE_DIRECTORY = Path(tempfile.gettempdir()) / "satyrn-cpython-sphinx-cache"
MAX_SECTION_LINES = 500


@dataclass(frozen=True, slots=True)
class DocSection:
    """PEP and whatsnew documents for a single Python version."""

    version: str
    categories: dict[str, dict[str, str]]

    def download(self, datasets_directory: Path) -> None:
        """Download every document in this section under datasets_directory/inputs/."""
        for category, urls in self.categories.items():
            output_directory = datasets_directory / "inputs" / category / f"python{self.version}"
            output_directory.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading Python %s %s to %s", self.version, category, output_directory)
            for document_name, url in urls.items():
                destination_path = output_directory / f"{document_name}.rst"
                logger.info("Python %s: Downloading %s", self.version, document_name)
                urllib.request.urlretrieve(url, destination_path)


def load_doc_sections() -> dict[str, DocSection]:
    """Load documentation targets from python-version-docs.yaml."""
    raw_sections = load_manifest("python-version-docs.yaml")
    sections = {
        version: DocSection(version=version, categories=categories) for version, categories in raw_sections.items()
    }
    return sections


def names_version(node: nodes.Node, target_version: str) -> bool:
    """Return True if node's text names target_version."""
    return re.search(rf"\b{re.escape(target_version)}\b", node.astext()) is not None


def get_enclosing_section(node: nodes.Node) -> nodes.Element | None:
    """Return node's nearest enclosing API entry (desc) or titled section."""
    parent = node.parent
    while parent is not None:
        if isinstance(parent, (addnodes.desc, nodes.section)):
            return parent
        parent = parent.parent
    return None


def get_shrunk_line_range(line_range: tuple[int, int], node_line: int, half_window: int = 100) -> tuple[int, int]:
    """Return a line range centered on node_line, clamped to line_range."""
    section_start, section_end = line_range
    start = max(section_start, node_line - half_window)
    end = min(section_end, node_line + half_window)
    return start, end


def first_line(node: nodes.Node) -> int | None:
    """Return node's first line, 0-indexed, or None if it has no line-numbered descendant."""
    return next(
        (n.line - 1 for n in node.findall(include_self=True) if n.line is not None),
        None,
    )


def is_synthetic_source(node: nodes.Node) -> bool:
    """Return True if node came from a synthetic source like rst_epilog, not a document file."""
    # docutils wraps synthetic sources in angle brackets, e.g. "<rst_epilog>"
    return node.source is not None and node.source.startswith("<")


def get_line_range(section: nodes.Element) -> tuple[int, int | None]:
    """Return the [start, end) line range covering section in its source file."""
    start = first_line(section)
    if isinstance(section, nodes.section):
        start -= 1  # section.line lands on the title's underline, not the title itself

    siblings = section.parent.children
    for sibling in siblings[siblings.index(section) + 1 :]:
        if is_synthetic_source(sibling):
            continue
        end = first_line(sibling)
        if end is None:
            continue  # e.g. an index node, which carries no source position
        if isinstance(sibling, nodes.section):
            end -= 1
        return start, end

    return start, None


@dataclass(frozen=True, slots=True)
class CPythonDocs:
    """Local CPython Doc/ source tree parsed with Sphinx."""

    doc_directory: Path

    def parse(self) -> Sphinx:
        """Parse every .rst under doc_directory into a Sphinx app with cached doctrees."""
        if not (self.doc_directory / "conf.py").exists():
            raise FileNotFoundError(
                f"No conf.py in {self.doc_directory}; expected CPython's Doc/ directory (e.g. cpython/Doc)."
            )

        logger.info("Sphinx reading %s", self.doc_directory)
        logger.info("Sphinx cache: %s", DOCTREE_CACHE_DIRECTORY)
        with tempfile.TemporaryDirectory() as output_directory:
            app = Sphinx(
                srcdir=str(self.doc_directory),
                confdir=str(self.doc_directory),
                outdir=output_directory,
                doctreedir=str(DOCTREE_CACHE_DIRECTORY),
                buildername="dummy",
                freshenv=False,
            )
            app.builder.read()

            # Persist the environment so unchanged files are skipped on the next run.
            with (DOCTREE_CACHE_DIRECTORY / ENV_PICKLE_FILENAME).open("wb") as f:
                pickle.dump(app.env, f, pickle.HIGHEST_PROTOCOL)
        return app

    def find_version_changes(self, app: Sphinx, target_version: str) -> Iterator[tuple[str, nodes.Node]]:
        """Yield (document_name, node) for every version-modified node naming target_version."""
        for document_name in sorted(app.env.all_docs):
            doctree = app.env.get_doctree(document_name)
            for node in doctree.findall(addnodes.versionmodified):
                if not names_version(node, target_version):
                    continue
                yield document_name, node

    def collect_changes(self, target_version: str, output_directory: Path) -> int:
        """Extract sections mentioning target_version and write them under output_directory."""
        app = self.parse()
        logger.info("Read %d documents", len(app.env.all_docs))

        sections_by_document = defaultdict(list)
        processed_sections = set()

        for document_name, node in self.find_version_changes(app, target_version):
            section = get_enclosing_section(node)
            if section is None:
                logger.warning("No enclosing section for %s:%s", document_name, node.line)
                continue
            if section in processed_sections:
                continue
            processed_sections.add(section)

            sections_by_document[document_name].append((section, node))

        output_directory.mkdir(parents=True, exist_ok=True)

        for document_name, version_changes in sections_by_document.items():
            lines = Path(app.env.doc2path(document_name)).read_text().splitlines()

            texts = []
            for section, node in version_changes:
                start, end = get_line_range(section)
                if end is None:
                    end = len(lines)  # no next sibling: section runs to end of file
                if isinstance(section, nodes.section) and end - start > MAX_SECTION_LINES:
                    start, end = get_shrunk_line_range((start, end), first_line(node))
                text = "\n".join(lines[start:end])
                if not text.strip():
                    logger.warning("Empty section for %s:%d", document_name, node.line)
                texts.append(text)

            output_path = output_directory / f"{document_name}.rst"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("\n\n----\n\n".join(texts))
            logger.info("Wrote %s", output_path)

        file_count = len(sections_by_document)
        logger.info("Wrote %d files to %s", file_count, output_directory)
        return file_count
