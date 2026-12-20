"""The engine behind the MCP tools: selections, searches, passages, jobs. No MCP code in here."""

import json
import re
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .adapters import Folder, OpenITI, Rules
from .arabic import apply_overrides, build_kw, discover_forms, find_hits, norm_tok
from .model import Doc, bin_label
from .passages import (
    PassageConfig,
    assign_ids_and_batches,
    batch_key,
    build_passages,
    render_batch,
    render_range_file,
)

LLM_INSTRUCTIONS = (
    "# Instructions (edit before use; send once per conversation, then the batch files)\n"
    "You will receive Markdown batches of passages from classical Arabic texts. Each passage starts with `### <passage_id>`.\n"
    "Keyword occurrences are marked 【 】. Judge each marked occurrence in its context.\n\n"
    "## Your rules\n- (write your coding rules here: senses, tiers, how to decide speaker and motive)\n\n"
    "## Output\nReturn ONLY JSON lines, one per passage, no commentary, in this form:\n"
    '{"passage_id": "P0801-0001", "sense": "", "tier": "", "note": ""}\n'
    'Use "unclear" when the passage does not allow a decision. Do not skip passages.\n'
)


def new_id(prefix):
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


class Service:
    def __init__(self, home):
        self.home = Path(home).expanduser()
        for d in ("selections", "jobs", "results"):
            (self.home / d).mkdir(parents=True, exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=1)  # one heavy job at a time: bounded memory
        self.jobs = {}
        self.lock = threading.Lock()
        self._adapters = {}

    # ---------- adapters ----------
    def adapter(self, source, opts=None):
        opts = opts or {}
        key = (source, json.dumps(opts, sort_keys=True, default=str))
        if key not in self._adapters:
            if source == "openiti":
                rules = Rules(**(opts.get("rules") or {}))
                self._adapters[key] = OpenITI(self.home, rules=rules)
            elif source == "folder":
                self._adapters[key] = Folder(self.home, path=opts.get("path"))
            else:
                raise ValueError(f"unknown source {source!r}; use list_sources")
        return self._adapters[key]

    def sources(self):
        return [
            {
                "name": "openiti",
                "description": OpenITI.description,
                "needs": "nothing; downloads on demand into the cache",
            },
            {"name": "folder", "description": Folder.description, "needs": "path to a folder"},
        ]

    # ---------- jobs ----------
    def submit(self, kind, fn, *args):
        jid = new_id(kind)
        job = {"id": jid, "kind": kind, "status": "queued", "progress": "", "result": None, "error": None}
        self.jobs[jid] = job

        def run():
            job["status"] = "running"
            try:
                job["result"] = fn(job, *args)
                job["status"] = "done"
            except Exception as e:  # reported to the caller, not raised in the thread
                job["status"] = "error"
                job["error"] = f"{type(e).__name__}: {e}"
            (self.home / "jobs" / f"{jid}.json").write_text(
                json.dumps(job, ensure_ascii=False, default=str, indent=1)
            )

        self.pool.submit(run)
        return jid

    def job(self, jid, wait=0):
        t0 = time.time()
        while (
            wait and time.time() - t0 < wait and self.jobs.get(jid, {}).get("status") in ("queued", "running")
        ):
            time.sleep(0.5)
        if jid in self.jobs:
            return self.jobs[jid]
        f = self.home / "jobs" / f"{jid}.json"
        if f.exists():
            return json.loads(f.read_text())
        raise KeyError(f"unknown job {jid}")

    # ---------- selection ----------
    def categories(self):
        from .adapters import openiti_data as D

        out = {"default": D.DEFAULT_CATEGORIES, "built_in": {}, "presets": {}}
        for g in D.GENRE_TAG:
            out["built_in"][g] = {"tags": D.GENRE_TAG[g], "titles": D.GENRE_TITLE.get(g, [])}
        for g, p in D.PRESET_CATEGORIES.items():
            out["presets"][g] = {"label": p["label"], "tags": p["tags"], "titles": p["titles"]}
        out["how_to"] = (
            "categories=['tafsir','hadith'] picks categories (default: tafsir, law, sufi). "
            "category_rules={'akhlaq': {'tags': ['_AKHLAQ'], 'titles': ['الاخلاق','ادب النفس']}} defines a new one. "
            "category_rules={'law': {'titles': ['فتاوي','نوازل'], 'narrow': true}} limits an existing one to books that "
            "also match these words; without narrow, given tags/titles replace the built-in ones. "
            "match='title' or 'tag' uses only one kind of evidence. category_quota={'hadith': 2} sets books per 50-year bin "
            "filled first. For the folder source, categories filter the manifest's genres column."
        )
        return out

    def start_selection(
        self,
        source,
        died=None,
        genres=None,
        opts=None,
        categories=None,
        category_rules=None,
        category_quota=None,
        **filters,
    ):
        categories = categories or genres

        def work(job):
            ad = self.adapter(source, opts)
            job["progress"] = (
                "reading metadata (first run downloads about 60 MB)"
                if source == "openiti"
                else "listing files"
            )
            docs = ad.list_docs(
                died=died,
                categories=categories,
                category_rules=category_rules,
                category_quota=category_quota,
                **filters,
            )
            sid = new_id("sel")
            notes = getattr(ad, "last_selection_notes", {})
            (self.home / "selections" / f"{sid}.json").write_text(
                json.dumps(
                    {
                        "id": sid,
                        "source": source,
                        "opts": opts or {},
                        "died": died,
                        "genres": genres,
                        "notes": notes,
                        "docs": [d.to_dict() for d in docs],
                    },
                    ensure_ascii=False,
                    indent=1,
                    default=str,
                )
            )
            return {
                "selection_id": sid,
                "n_docs": len(docs),
                "notes": notes,
                "preview": self._docs_preview(docs, 15),
            }

        return self.submit("select", work)

    def load_selection(self, sid):
        f = self.home / "selections" / f"{sid}.json"
        if not f.exists():
            raise KeyError(f"unknown selection {sid}")
        d = json.loads(f.read_text())
        return d, [Doc.from_dict(x) for x in d["docs"]]

    @staticmethod
    def _docs_preview(docs, n):
        return [
            {
                "id": d.id,
                "title": d.title,
                "author": d.author,
                "date": d.date,
                "genres": d.genres,
                "madhhab": d.extra.get("madhhab"),
                "affiliations": d.extra.get("affiliations"),
            }
            for d in docs[:n]
        ]

    def show_selection(self, sid, offset=0, limit=50):
        d, docs = self.load_selection(sid)
        return {
            "selection_id": sid,
            "source": d["source"],
            "n_docs": len(docs),
            "docs": self._docs_preview(docs[offset:], limit),
            "notes": d.get("notes"),
        }

    # ---------- forms discovery ----------
    def start_forms(self, sid, keywords, use_root=True):
        def work(job):
            sel, docs = self.load_selection(sid)
            ad = self.adapter(sel["source"], sel["opts"])
            kws = [build_kw(s.strip(), use_root) for s in keywords.split(",") if s.strip()]
            total = {k["spec"]: Counter() for k in kws}
            types = {k["spec"]: {} for k in kws}
            for n, d in enumerate(docs, 1):
                job["progress"] = f"{n}/{len(docs)} {d.title}"
                P = ad.parse(d)
                vocab = Counter(P["ntoks"])
                del P
                for spec, found in discover_forms(vocab, kws).items():
                    for t, (ty, c) in found.items():
                        total[spec][t] += c
                        types[spec][t] = ty
            return {
                spec: [{"form": t, "type": types[spec][t], "count": c} for t, c in cnt.most_common(60)]
                for spec, cnt in total.items()
            } | {
                "note": "Check verb forms: unvocalised يؤثر is Form IV 'to prefer' or Form II 'to affect'. "
                "Pass wrong forms in exclude_forms; root matches are the noisiest."
            }

        return self.submit("forms", work)

    # ---------- search ----------
    def start_search(self, sid, keywords, use_root=True, exclude_forms=None, extra_forms=None):
        def work(job):
            sel, docs = self.load_selection(sid)
            ad = self.adapter(sel["source"], sel["opts"])
            kws = []
            for s in keywords.split(","):
                if s.strip():
                    kw = build_kw(s.strip(), use_root)
                    apply_overrides(
                        kw, (exclude_forms or {}).get(kw["spec"]), (extra_forms or {}).get(kw["spec"])
                    )
                    kws.append(kw)
            rid = new_id("search")
            rdir = self.home / "results" / rid
            rdir.mkdir(parents=True)
            counts = defaultdict(Counter)  # (range, keyword) -> match types
            per_doc = {}
            with open(rdir / "hits.jsonl", "w", encoding="utf-8") as fh:
                for n, d in enumerate(docs, 1):
                    job["progress"] = f"{n}/{len(docs)} {d.title}"
                    P = ad.parse(d)
                    sha = ad.text_hash(d)
                    tot = 0
                    for kw in kws:
                        for i, nt, form, ty in find_hits(P, kw):
                            fh.write(
                                json.dumps(
                                    {
                                        "doc_id": d.id,
                                        "keyword": kw["spec"],
                                        "form": form,
                                        "type": ty,
                                        "token_index": i,
                                        "n_tok": nt,
                                        "sha": sha,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            counts[(bin_label(d.date, 100), kw["spec"])][ty] += 1
                            tot += 1
                    per_doc[d.id] = tot
                    del P
            summary = {
                "search_id": rid,
                "selection_id": sid,
                "keywords": keywords,
                "total_hits": sum(per_doc.values()),
                "books_with_hits": sum(1 for v in per_doc.values() if v),
                "by_range_and_keyword": {f"{r} | {k}": dict(c) for (r, k), c in sorted(counts.items())},
                "densest_books": [
                    {"doc_id": k, "hits": v, "title": next(d.title for d in docs if d.id == k)}
                    for k, v in sorted(per_doc.items(), key=lambda x: -x[1])[:10]
                ],
            }
            (rdir / "search.json").write_text(
                json.dumps(
                    {
                        **summary,
                        "use_root": use_root,
                        "exclude_forms": exclude_forms,
                        "extra_forms": extra_forms,
                    },
                    ensure_ascii=False,
                    indent=1,
                )
            )
            return summary

        return self.submit("search", work)

    # ---------- passages ----------
    @staticmethod
    def _passes(h, d, f):
        """Filter one hit (h) of one doc (d). f is a dict of optional filters."""
        if f.get("died"):
            lo, hi = [int(x) for x in re.split(r"\s*[-:]\s*", str(f["died"]))]
            if not lo <= d.date <= hi:
                return False
        ex = d.extra
        if f.get("madhhab") and ex.get("madhhab", "").lower() not in {x.lower() for x in f["madhhab"]}:
            return False
        if f.get("genre") and not set(x.lower() for x in f["genre"]) & {g.lower() for g in d.genres}:
            return False
        if f.get("affil") and not any(
            a.lower() in ",".join(ex.get("affiliations") or []).lower() for a in f["affil"]
        ):
            return False
        if f.get("author") and not any(
            a.lower() in (d.author_id + " " + d.author).lower() for a in f["author"]
        ):
            return False
        if f.get("book") and not any(b.lower() in (d.id + " " + d.title).lower() for b in f["book"]):
            return False
        if f.get("keyword") and h["keyword"] not in f["keyword"]:
            return False
        if f.get("match_type") and h["type"] not in f["match_type"]:
            return False
        nf = norm_tok(h["form"])
        if f.get("form") and nf not in {norm_tok(x) for x in f["form"]}:
            return False
        if f.get("noform") and nf in {norm_tok(x) for x in f["noform"]}:
            return False
        return True

    def start_passages(self, search_id, filters=None, cfg=None, name="passages"):
        def work(job):
            f = filters or {}
            pc = PassageConfig(**(cfg or {}))
            rdir = self.home / "results" / search_id
            meta = json.loads((rdir / "search.json").read_text())
            sel, docs = self.load_selection(meta["selection_id"])
            by_id = {d.id: d for d in docs}
            ad = self.adapter(sel["source"], sel["opts"])
            groups, seen = defaultdict(list), set()
            for line in open(rdir / "hits.jsonl", encoding="utf-8"):
                h = json.loads(line)
                d = by_id[h["doc_id"]]
                key = (h["doc_id"], h["token_index"])
                if key in seen or not self._passes(h, d, f):
                    continue
                seen.add(key)  # same word hit by two keywords = one hit
                groups[h["doc_id"]].append({**h, "form": h["form"]})
            passages, skipped = [], Counter()
            for n, (did, hits) in enumerate(groups.items(), 1):
                d = by_id[did]
                job["progress"] = f"{n}/{len(groups)} {d.title}"
                if hits[0]["sha"] and ad.text_hash(d) != hits[0]["sha"]:
                    skipped["text_changed_since_search"] += len(hits)
                    continue
                P = ad.parse(d)
                ps, sk = build_passages(P, hits, ad, d, pc)
                passages += ps
                skipped.update(sk)
                del P
            passages = assign_ids_and_batches(passages, pc)
            pid = new_id("pass")
            pdir = self.home / "results" / pid
            pdir.mkdir(parents=True)
            (pdir / "passages.json").write_text(json.dumps(passages, ensure_ascii=False))
            (pdir / "meta.json").write_text(
                json.dumps(
                    {
                        "id": pid,
                        "name": name,
                        "search_id": search_id,
                        "filters": f,
                        "config": asdict(pc),
                        "calendar": docs[0].calendar if docs else "AH",
                        "skipped": dict(skipped),
                    },
                    ensure_ascii=False,
                    indent=1,
                )
            )
            batches = defaultdict(set)
            for p in passages:
                batches[p["range"]].add(p["batch"])
            return {
                "passages_id": pid,
                "hits_after_filter": sum(len(v) for v in groups.values()),
                "passages": len(passages),
                "merged": sum(1 for p in passages if p["n_hits"] > 1),
                "avg_words": round(sum(p["n_words"] for p in passages) / len(passages), 1) if passages else 0,
                "batches": {
                    r: {"count": len(b), "first": min(b, key=batch_key), "last": max(b, key=batch_key)}
                    for r, b in sorted(batches.items())
                },
                "note": "batch ids run from <range>-B01 to the 'last' id; read them with get_batch.",
                "skipped": dict(skipped),
            }

        return self.submit("passages", work)

    def _load_passages(self, pid):
        pdir = self.home / "results" / pid
        if not (pdir / "passages.json").exists():
            raise KeyError(f"unknown passages id {pid}")
        return (
            json.loads((pdir / "passages.json").read_text()),
            json.loads((pdir / "meta.json").read_text()),
            pdir,
        )

    def get_batch(self, pid, batch_id):
        passages, meta, _ = self._load_passages(pid)
        text = render_batch(passages, batch_id, PassageConfig(**meta["config"]), meta.get("calendar", "AH"))
        if not text:
            raise KeyError(f"no batch {batch_id} in {pid}")
        return text

    def export(self, pid, folder=None):
        """Write the notebook-style outputs: one .md per range, passage_map.csv, instructions."""
        import csv

        passages, meta, pdir = self._load_passages(pid)
        out = Path(folder).expanduser() if folder else pdir / "export"
        out.mkdir(parents=True, exist_ok=True)
        pc = PassageConfig(**meta["config"])
        files = []
        for rng in sorted({p["range"] for p in passages}):
            fn = out / f"passages_{rng}.md"
            fn.write_text(render_range_file(passages, rng, pc, meta.get("calendar", "AH")), encoding="utf-8")
            files.append(fn.name)
        cols = [k for k in passages[0] if k not in ("text", "location", "location_last")] if passages else []
        for name, with_text in (("passage_map.csv", False), ("passages_full.csv", True)):
            with open(out / name, "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(
                    fh, fieldnames=cols + (["text"] if with_text else []), extrasaction="ignore"
                )
                w.writeheader()
                w.writerows(passages)
        if not (out / "llm_instructions.md").exists():
            (out / "llm_instructions.md").write_text(LLM_INSTRUCTIONS, encoding="utf-8")
        (out / "filter.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        return {
            "folder": str(out),
            "files": files + ["passage_map.csv", "passages_full.csv", "llm_instructions.md", "filter.json"],
        }
