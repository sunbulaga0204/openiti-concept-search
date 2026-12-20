"""The interface a corpus must offer. Write one adapter per source."""

from abc import ABC, abstractmethod
from pathlib import Path


class Adapter(ABC):
    name = "base"
    description = ""

    def __init__(self, home: Path, **options):
        self.home = Path(home)
        self.options = options
        self.dir = self.home / "sources" / self.name
        self.dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def list_docs(self, **filters):
        """Documents of this source that match the filters (selection rules live here)."""

    @abstractmethod
    def ensure_text(self, doc):
        """Make sure the raw text is cached locally; return its path or None."""

    @abstractmethod
    def parse(self, doc):
        """Parsed text dict: ``toks``, ``ntoks``, ``para`` plus whatever ``locate`` needs."""

    @abstractmethod
    def locate(self, P, i):
        """Location of token ``i`` as a plain dict (page, section, ...)."""

    @abstractmethod
    def cite(self, loc):
        """Short human-readable citation made from ``locate`` output."""

    def text_path(self, doc):
        return self.dir / "texts" / f"{doc.id}.txt"

    def describe(self):
        return {"name": self.name, "description": self.description}
