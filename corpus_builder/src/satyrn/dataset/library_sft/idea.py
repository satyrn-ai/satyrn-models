"""The intermediate JSONL format for library SFT."""

from dataclasses import dataclass
from typing import Self

from satyrn.dataset.utils.dataset_io import stable_hash


@dataclass(frozen=True)
class LibraryIdea:
    """A testable user request tied to one page of a library release."""

    library: str
    library_version: str
    documentation_commit: str
    doc_path: str
    description: str
    calls: list[str]
    kind: str = "library-sft"

    @classmethod
    def from_dict(cls, record: dict) -> Self:
        return cls(**record)

    def identifier(self) -> str:
        return stable_hash(
            self.library,
            self.library_version,
            self.documentation_commit,
            self.doc_path,
            self.description,
            sorted(self.calls),
        )
