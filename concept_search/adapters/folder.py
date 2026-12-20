"""Local-folder adapter: your own ``.txt`` or ``.md`` files, optionally with a ``manifest.csv``.

Folder layout::

    my_corpus/
      manifest.csv        optional: id,title,author,author_id,date,genres   (genres separated by ;)
      al-mawardi_ahkam.txt
      ...

Without a manifest every file becomes a document; the title is the file name and the date is 0.
Paragraphs are lines (or blocks separated by blank lines); lines starting with ``#`` are headings.
"""

import csv
from pathlib import Path

from ..arabic import norm_tok
from ..model import Doc, in_blocks, parse_range
from .base import Adapter


class Folder(Adapter):
    name = "folder"
    description = "A local folder of .txt/.md files (optional manifest.csv with title, author, date, genres)."

    def __init__(self, home, path=None, **options):
        super().__init__(home, **options)
        self.path = Path(path).expanduser() if path else None

    def _manifest(self):
        m = {}
        f = self.path / "manifest.csv"
        if f.exists():
            with open(f, encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    m[row["id"]] = row
        return m

    def list_docs(self, died=None, categories=None, genres=None, **_):
        """Your files. categories keeps only files whose manifest 'genres' column names one of them."""
        genres = categories or genres
        if self.path is None or not self.path.is_dir():
            raise FileNotFoundError("folder adapter needs an existing folder path")
        blocks = parse_range(died)
        man = self._manifest()
        docs = []
        for f in sorted(self.path.rglob("*")):
            if f.suffix.lower() not in (".txt", ".md") or f.name == "manifest.csv":
                continue
            did = f.relative_to(self.path).with_suffix("").as_posix()
            row = man.get(did) or man.get(f.name) or {}
            date = int(float(row.get("date") or 0))
            gen = [g.strip() for g in (row.get("genres") or "").split(";") if g.strip()]
            if date and not in_blocks(date, blocks):
                continue
            if genres and gen and not set(genres) & set(gen):
                continue
            docs.append(
                Doc(
                    id=did,
                    source=self.name,
                    title=row.get("title") or f.stem,
                    author=row.get("author") or "",
                    author_id=row.get("author_id") or row.get("author") or "",
                    date=date,
                    genres=gen,
                    header_extra=",".join(gen),
                    extra={"path": str(f)},
                )
            )
        return docs

    def ensure_text(self, doc):
        p = Path(doc.extra["path"])
        return p if p.exists() else None

    def text_path(self, doc):
        return Path(doc.extra["path"])

    def parse(self, doc):
        raw = self.ensure_text(doc).read_text(encoding="utf-8")
        blocks = "\n\n" in raw  # blank-line separated paragraphs, else one paragraph per line
        toks, ntoks, para, head, heads = [], [], [], [], []
        pid, hidx = 0, -1
        for line in raw.split("\n"):
            s = line.strip()
            if not s:
                if blocks:
                    pid += 1
                continue
            if s.startswith("#"):
                heads.append(s.lstrip("#").strip())
                hidx = len(heads) - 1
                pid += 1
                continue
            for w in s.split():
                toks.append(w)
                ntoks.append(norm_tok(w))
                para.append(pid)
                head.append(hidx)
            if not blocks:
                pid += 1
        return {"toks": toks, "ntoks": ntoks, "para": para, "head": head, "heads": heads}

    def locate(self, P, i):
        h = P["head"][i]
        return {"paragraph": P["para"][i], "section": P["heads"][h] if h >= 0 else ""}

    def cite(self, loc):
        return " ".join(
            filter(None, [f"para {loc['paragraph']}", f"§ {loc['section']}" if loc.get("section") else ""])
        )

    def text_hash(self, doc):
        import hashlib

        p = self.text_path(doc)
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""
