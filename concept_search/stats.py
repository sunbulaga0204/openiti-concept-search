"""Statistical report of a search (and, if given, of its passages). Computed once, saved, reused."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .model import bin_label


def _rate(hits, words):
    return round(hits / words * 1e4, 2) if words else None


def _md_table(rows, cols):
    if not rows:
        return "_none_"
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(out)


def _write_csv(path, rows, cols):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def build_report(rdir: Path, meta: dict, docs: list, passages=None, top_forms=15):
    """Return (markdown, files). Tables: per 100 years, per category, per madhhab, per book, forms."""
    by_id = {d.id: d for d in docs}
    words = {d.id: meta.get("doc_words", {}).get(d.id) or d.extra.get("tok_length") or 0 for d in docs}
    hits = [json.loads(line) for line in open(rdir / "hits.jsonl", encoding="utf-8")]
    kws = sorted({h["keyword"] for h in hits}) or [
        k.strip() for k in meta["keywords"].split(",") if k.strip()
    ]

    def rng(d):
        return bin_label(d.date, 100) if d.date else "undated"

    # words per group (denominators): every selected book counts, also those without hits
    w_rng, w_cat, w_madh = Counter(), Counter(), Counter()
    for d in docs:
        w_rng[rng(d)] += words[d.id]
        for g in d.genres or ["(none)"]:
            w_cat[g] += words[d.id]
        w_madh[d.extra.get("madhhab") or "(n/a)"] += words[d.id]

    h_rng, h_cat, h_madh, h_type = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), Counter()
    h_doc, forms = defaultdict(Counter), defaultdict(Counter)
    for h in hits:
        d = by_id[h["doc_id"]]
        k = h["keyword"]
        h_rng[rng(d)][k] += 1
        for g in d.genres or ["(none)"]:
            h_cat[g][k] += 1
        h_madh[d.extra.get("madhhab") or "(n/a)"][k] += 1
        h_type[(k, h["type"])] += 1
        h_doc[d.id][k] += 1
        forms[k][h["form"]] += 1

    def group_rows(hgroup, wgroup, label):
        rows = []
        for g in sorted(wgroup):
            r = {label: g, "words": wgroup[g]}
            tot = 0
            for k in kws:
                r[k] = hgroup[g][k]
                tot += hgroup[g][k]
            r["hits"] = tot
            r["per_10k"] = _rate(tot, wgroup[g])
            rows.append(r)
        return rows

    rows_rng = group_rows(h_rng, w_rng, "range")
    rows_cat = group_rows(h_cat, w_cat, "category")
    rows_madh = group_rows(h_madh, w_madh, "madhhab")
    rows_book = []
    for d in docs:
        tot = sum(h_doc[d.id].values())
        rows_book.append(
            {
                "range": rng(d),
                "date": d.date,
                "author": d.author,
                "title": d.title,
                "categories": ",".join(d.genres),
                "madhhab": d.extra.get("madhhab", ""),
                "words": words[d.id],
                "hits": tot,
                "per_10k": _rate(tot, words[d.id]),
                **{k: h_doc[d.id][k] for k in kws},
                "doc_id": d.id,
            }
        )
    rows_book.sort(key=lambda r: (r["date"], r["doc_id"]))
    rows_type = [{"keyword": k, "match_type": t, "hits": n} for (k, t), n in sorted(h_type.items())]
    rows_forms = [{"keyword": k, "form": f, "hits": n} for k in kws for f, n in forms[k].most_common()]

    tw = sum(words.values())
    md = [
        f"# Statistical report: {meta['keywords']}",
        f"search `{meta['search_id']}` | {len(docs)} books, {tw:,} words | {len(hits):,} hits "
        f"({_rate(len(hits), tw)} per 10,000 words) | {sum(1 for r in rows_book if r['hits'])} books with hits",
        "",
        "Rates are hits per 10,000 words of ALL selected books in the group (books without hits included).",
        "",
        "## Per 100 years (author death date)",
        _md_table(rows_rng, ["range", "words", *kws, "hits", "per_10k"]),
        "",
        "## Per category",
        "A book in two categories is counted in both.",
        _md_table(rows_cat, ["category", "words", *kws, "hits", "per_10k"]),
        "",
        "## Per madhhab",
        _md_table(rows_madh, ["madhhab", "words", *kws, "hits", "per_10k"]),
        "",
        "## Match types",
        _md_table(rows_type, ["keyword", "match_type", "hits"]),
        "",
        f"## Most frequent forms (top {top_forms} per keyword)",
        _md_table(
            [r for k in kws for r in rows_forms if r["keyword"] == k][: top_forms * len(kws)],
            ["keyword", "form", "hits"],
        ),
        "",
        "## Densest books (per 10,000 words, top 10)",
        _md_table(
            sorted([r for r in rows_book if r["hits"]], key=lambda r: -(r["per_10k"] or 0))[:10],
            ["range", "author", "title", "madhhab", "hits", "per_10k"],
        ),
        "",
        f"Books with no hits: {sum(1 for r in rows_book if not r['hits'])} (listed in report_books.csv).",
    ]
    files = {
        "report_by_range.csv": (rows_rng, ["range", "words", *kws, "hits", "per_10k"]),
        "report_by_category.csv": (rows_cat, ["category", "words", *kws, "hits", "per_10k"]),
        "report_by_madhhab.csv": (rows_madh, ["madhhab", "words", *kws, "hits", "per_10k"]),
        "report_books.csv": (
            rows_book,
            [
                "range",
                "date",
                "author",
                "title",
                "categories",
                "madhhab",
                "words",
                "hits",
                "per_10k",
                *kws,
                "doc_id",
            ],
        ),
        "report_match_types.csv": (rows_type, ["keyword", "match_type", "hits"]),
        "report_forms.csv": (rows_forms, ["keyword", "form", "hits"]),
    }
    if passages is not None:
        pr = Counter(p["range"] for p in passages)
        md += [
            "",
            "## Passages",
            f"{len(passages):,} passages, {sum(1 for p in passages if p['n_hits'] > 1):,} merged, "
            f"average {round(sum(p['n_words'] for p in passages) / max(len(passages), 1))} words.",
            _md_table([{"range": r, "passages": n} for r, n in sorted(pr.items())], ["range", "passages"]),
        ]
    for fn, (rows, cols) in files.items():
        _write_csv(rdir / fn, rows, cols)
    return "\n".join(md), list(files)
