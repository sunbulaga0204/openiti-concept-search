"""Uniform records and helpers shared by every source."""

import re
from dataclasses import asdict, dataclass, field


@dataclass
class Doc:
    """One text in a corpus, whatever its source."""

    id: str  # unique inside its source (OpenITI: the version URI)
    source: str
    title: str
    author: str
    author_id: str
    date: int  # author's death year (AH by default), 0 if unknown
    genres: list = field(default_factory=list)
    language: str = "ara"
    calendar: str = "AH"
    header_extra: str = ""  # shown after the title in passage headers (school, genre, ...)
    extra: dict = field(default_factory=dict)  # source-specific fields (URLs, madhhab, ...)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def bin_of(year, size):
    start = (int(year) - 1) // size * size + 1
    return start, start + size - 1


def bin_label(year, size):
    a, b = bin_of(year, size)
    return f"{a:04d}-{b:04d}"


def parse_range(spec):
    """Turn a range spec into ``None`` (everything) or a list of (first, last) year tuples.

    Accepted: ``None``; ``"400-1200"`` or ``(400, 1200)`` (ends are multiples of 200, so 401-1200);
    a start year ``401``; a list of start years ``[401, 601]`` (200-year blocks).
    """
    if spec in (None, "", [], ()):
        return None
    r = spec
    if isinstance(r, str):
        parts = [int(x) for x in re.split(r"\s*[-\u2013:]\s*", r.strip())]
        r = tuple(parts) if len(parts) == 2 else parts[0]
    if isinstance(r, tuple) and len(r) == 2:
        lo, hi = int(r[0]), int(r[1])
        lo = lo + 1 if lo % 200 == 0 else lo
        if not ((lo - 1) % 200 == 0 and hi % 200 == 0 and lo <= hi):
            raise ValueError(f'span {spec} must start/end on multiples of 200, e.g. "400-1200" or "0-600"')
        return [(lo, hi)]
    starts = [r] if isinstance(r, (int, float)) else list(r)
    out = []
    for st in map(int, starts):
        if (st - 1) % 200 != 0:
            raise ValueError(f"block start {st} must be 1 + 200k (1, 201, 401, 601, ...)")
        out.append((st, st + 199))
    return out


def in_blocks(year, blocks):
    return True if blocks is None else any(a <= year <= b for a, b in blocks)
