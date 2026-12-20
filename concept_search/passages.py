"""Turn hits into passages for an LLM: merge nearby hits, mark them, batch them as Markdown."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .model import bin_label


@dataclass
class PassageConfig:
    cap_words: int = 30  # at most this many words before the first hit and after the last hit
    min_words: int = 20  # at least this much context, even across a short paragraph's edge
    max_passage_words: int = 450  # a merged passage stops growing here; the next hit starts a new one
    batch_passages: int = 30  # passages per batch
    batch_chars: int = 55_000  # and at most this many characters per batch
    mark_l: str = "【"
    mark_r: str = "】"
    report_bin: int = 100  # years per output file


def batch_key(batch_id):
    """Sort '0801-0900-B02' before '0801-0900-B10'."""
    head, _, n = batch_id.rpartition("-B")
    return head, int(n)


def para_bounds(para):
    """First and last token index of every paragraph id."""
    p = np.asarray(para)
    if len(p) == 0:
        return {}
    edges = np.flatnonzero(np.diff(p)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges - 1, len(p) - 1]
    return {int(p[s]): (int(s), int(e)) for s, e in zip(starts, ends)}


def build_passages(P, hits, adapter, doc, cfg):
    """Passages for one text.

    ``hits`` is a list of dicts with ``token_index``, ``n_tok``, ``keyword``, ``form``.
    Hits whose word is no longer at that position (text changed) are counted in ``skipped``.
    """
    toks = P["toks"]
    N = len(toks)
    PB = para_bounds(P["para"])
    skipped = Counter()
    spans = []
    for h in sorted(hits, key=lambda x: x["token_index"]):
        i, n = int(h["token_index"]), int(h["n_tok"])
        if " ".join(toks[i : i + n]) != h["form"]:
            skipped["position_mismatch"] += 1
            continue
        ps, pe = PB.get(P["para"][i], (i, i + n - 1))
        lo = max(ps, i - cfg.cap_words)
        hi = min(pe, i + n - 1 + cfg.cap_words)
        lo = max(0, min(lo, i - cfg.min_words))
        hi = min(N - 1, max(hi, i + n - 1 + cfg.min_words))
        spans.append([lo, hi, [(i, n, h["keyword"], h["form"])]])
    merged = []
    for s in spans:  # merge overlapping / touching windows
        if (
            merged
            and s[0] <= merged[-1][1] + 1
            and (max(merged[-1][1], s[1]) - merged[-1][0]) <= cfg.max_passage_words
        ):
            merged[-1][1] = max(merged[-1][1], s[1])
            merged[-1][2] += s[2]
        else:
            if merged and s[0] <= merged[-1][1]:  # overlap but passage full: split between the two hits
                pi, pn = merged[-1][2][-1][0], merged[-1][2][-1][1]
                cut = (pi + pn - 1 + s[2][0][0]) // 2
                merged[-1][1] = min(merged[-1][1], cut)
                s[0] = max(s[0], cut + 1)
            merged.append(s)

    out = []
    for lo, hi, hs in merged:
        marks = {}
        for i, n, _, _ in hs:
            marks[i] = cfg.mark_l
            marks[i + n - 1] = marks.get(i + n - 1, "") + cfg.mark_r if n > 1 else cfg.mark_l + cfg.mark_r
        words = []
        for k in range(lo, hi + 1):
            w = toks[k]
            mk = marks.get(k, "")
            if mk == cfg.mark_l + cfg.mark_r:
                w = cfg.mark_l + w + cfg.mark_r
            elif mk.startswith(cfg.mark_l) and cfg.mark_r not in mk:
                w = cfg.mark_l + w
            elif mk == cfg.mark_r:
                w = w + cfg.mark_r
            words.append(w)
        first, last = hs[0][0], hs[-1][0]
        loc = adapter.locate(P, first)
        loc_last = adapter.locate(P, last)
        out.append(
            {
                "doc_id": doc.id,
                "author": doc.author,
                "author_id": doc.author_id,
                "title": doc.title,
                "date": doc.date,
                "range": bin_label(doc.date, cfg.report_bin),
                "header_extra": doc.header_extra,
                "keywords": ",".join(sorted({x[2] for x in hs})),
                "forms": ",".join(sorted({x[3] for x in hs})),
                "n_hits": len(hs),
                "hit_token_indices": " ".join(str(x[0]) for x in hs),
                "token_start": lo,
                "token_end": hi,
                "n_words": hi - lo + 1,
                "cite": adapter.cite(loc),
                "location": loc,
                "location_last": loc_last,
                "text": " ".join(words),
            }
        )
    return out, skipped


def assign_ids_and_batches(passages, cfg):
    """Sort passages, give each an id (``P0801-0001``) and a batch (``0801-0900-B01``)."""
    passages.sort(key=lambda p: (p["date"], p["doc_id"], p["token_start"]))
    count = Counter()
    for p in passages:
        count[p["range"]] += 1
        p["passage_id"] = f'P{p["range"].split("-")[0]}-{count[p["range"]]:04d}'
    by_range = {}
    for p in passages:
        by_range.setdefault(p["range"], []).append(p)
    for rng, g in by_range.items():
        n, size, k = 1, 0, 0
        for p in g:
            blen = len(p["text"]) + 200
            if k and (k >= cfg.batch_passages or size + blen > cfg.batch_chars):
                n, size, k = n + 1, 0, 0
            p["batch"] = f"{rng}-B{n:02d}"
            size += blen
            k += 1
    return passages


def render_batch(passages, batch_id, cfg, calendar="AH"):
    """Markdown for one batch (all passages with that batch id)."""
    g = [p for p in passages if p["batch"] == batch_id]
    if not g:
        return ""
    out = [
        f"# Batch {batch_id} | {len(g)} passages",
        f"Keyword occurrences are marked {cfg.mark_l} {cfg.mark_r}. Each passage is the surrounding paragraph "
        f"(≤{cfg.cap_words} words each side); nearby occurrences are merged. Answer per passage_id.",
        "",
    ]
    last = None
    for p in g:
        if p["doc_id"] != last:
            extra = f" | {p['header_extra']}" if p["header_extra"] else ""
            out += [f"## {p['author']} (d. {p['date']} {calendar}) | {p['title']}{extra}", ""]
            last = p["doc_id"]
        out += [f"### {p['passage_id']} | {p['cite']} | hits {p['n_hits']}: {p['forms']}", p["text"], ""]
    return "\n".join(out)


def render_range_file(passages, rng, cfg, calendar="AH"):
    """One Markdown file per range, with ``# Batch`` sections."""
    g = [p for p in passages if p["range"] == rng]
    batches = sorted({p["batch"] for p in g}, key=batch_key)
    head = [
        f"# Passages {rng} {calendar} | {len(g)} passages in {len(batches)} batches",
        f"Keyword occurrences are marked {cfg.mark_l} {cfg.mark_r}. Each passage is the surrounding paragraph "
        f"(≤{cfg.cap_words} words each side); nearby occurrences are merged into one passage. Answer per passage_id.",
        "",
    ]
    body = []
    for b in batches:
        text = render_batch(passages, b, cfg, calendar).split("\n", 3)
        body.append("\n".join(text[:1] + [""] + text[3:]) if len(text) > 3 else "\n".join(text))
    return "\n".join(head + body)
