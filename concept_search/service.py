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
from .network import STOP, STOP_LIGHT, build_network, read_vocab, summarize, write_network, write_vocab
from .stats import build_report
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
            per_doc, doc_words, vocab = {}, {}, Counter()  # words per book and corpus frequencies (baselines)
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
                    doc_words[d.id] = len(P["toks"])
                    vocab.update(t for t in P["ntoks"] if t)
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
                        "doc_words": doc_words,
                    },
                    ensure_ascii=False,
                    indent=1,
                )
            )
            write_vocab(rdir, vocab)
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

    # ---------- statistical report (cached) ----------
    def report(self, search_id, passages_id=None, refresh=False):
        rdir = self.home / "results" / search_id
        if not (rdir / "search.json").exists():
            raise KeyError(f"unknown search {search_id}")
        target = (self.home / "results" / passages_id) if passages_id else rdir
        cached = target / "report.md"
        if cached.exists() and not refresh:
            return {"cached": True, "folder": str(target), "report": cached.read_text(encoding="utf-8")}
        meta = json.loads((rdir / "search.json").read_text())
        _, docs = self.load_selection(meta["selection_id"])
        passages = self._load_passages(passages_id)[0] if passages_id else None
        md, files = build_report(rdir, meta, docs, passages)
        if passages_id:  # CSVs stay with the search; the report with passages goes to the passages folder
            target.mkdir(exist_ok=True)
        cached.write_text(md, encoding="utf-8")
        return {
            "cached": False,
            "folder": str(target),
            "csv_folder": str(rdir),
            "files": files + ["report.md"],
            "report": md,
        }

    # ---------- semantic network (optional) ----------
    def _ensure_vocab(self, job, rdir, meta):
        v = read_vocab(rdir)
        if v:
            return v
        sel, docs = self.load_selection(meta["selection_id"])
        ad = self.adapter(sel["source"], sel["opts"])
        vocab = Counter()
        for n, d in enumerate(docs, 1):
            job["progress"] = f"word counts for the baseline {n}/{len(docs)} {d.title}"
            P = ad.parse(d)
            vocab.update(t for t in P["ntoks"] if t)
            del P
        write_vocab(rdir, vocab)
        return read_vocab(rdir)

    def start_network(
        self,
        passages_id,
        group_by=None,
        unit="word",
        keyword=None,
        top_n=40,
        min_count=5,
        edge_min=3,
        keep_religious=False,
    ):
        def work(job):
            passages, pmeta, pdir = self._load_passages(passages_id)
            rdir = self.home / "results" / pmeta["search_id"]
            smeta = json.loads((rdir / "search.json").read_text())
            vocab = self._ensure_vocab(job, rdir, smeta)
            _, docs = self.load_selection(smeta["selection_id"])
            by_id = {d.id: d for d in docs}
            stop = STOP - STOP_LIGHT if keep_religious else STOP
            ps = [p for p in passages if not keyword or keyword in p["keywords"].split(",")]
            label = keyword or smeta["keywords"].split(",")[0].split("|")[0].strip()

            def group_of(p):
                d = by_id.get(p["doc_id"])
                if group_by == "range":
                    return p["range"]
                if group_by == "madhhab":
                    return (d.extra.get("madhhab") if d else "") or "(n/a)"
                if group_by == "category":
                    return d.genres[0] if d and d.genres else "(none)"
                return "all"

            groups = defaultdict(list)
            for p in ps:
                groups[group_of(p)].append(p)
            out_dir = pdir / "network"
            parts = [
                f"# Semantic network: {label}",
                f"unit: {unit} | collocates scored by log-likelihood against all {vocab['n_tokens']:,} words of the "
                f"selected books | top {top_n} per network | co-occurrence edges: PMI > 0 in at least {edge_min} passages",
                "Function words and stock formulas are removed; marked keyword occurrences are the centre node.",
                "",
            ]
            stats = {}
            job["progress"] = "building networks"
            for g in sorted(groups):
                if len(groups[g]) < 10:
                    parts.append(f"### {g}\nskipped: only {len(groups[g])} passages\n")
                    continue
                G, rows = build_network(groups[g], vocab, label, unit, top_n, min_count, edge_min, stop)
                tag = g.replace("/", "_").replace(" ", "_")
                write_network(G, rows, out_dir, tag)
                parts.append(summarize(G, rows, f"{g} ({len(groups[g])} passages)") + "\n")
                stats[g] = {
                    "passages": len(groups[g]),
                    "nodes": G.number_of_nodes(),
                    "edges": G.number_of_edges(),
                }
            if group_by and len(stats) > 1:
                parts.append("Compare the clusters across groups to see how the semantic field shifts.")
            md = "\n".join(parts)
            (out_dir).mkdir(parents=True, exist_ok=True)
            (out_dir / "network_summary.md").write_text(md, encoding="utf-8")
            return {
                "folder": str(out_dir),
                "networks": stats,
                "summary": md,
                "files": "network_<group>.gexf (open in Gephi), nodes_/edges_/collocates_<group>.csv, network_summary.md",
            }

        return self.submit("network", work)
