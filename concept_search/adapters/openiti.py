"""OpenITI adapter: metadata, selection (genre quotas, madhhab caps, magnum opus), fetch, parse.

This is the notebook's Cells 3-7 as methods. Selection results are lists of ``Doc``.
"""

import bisect
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import pandas as pd
import requests

from ..arabic import ascii_fold, norm, norm_tok
from ..model import Doc, bin_label, in_blocks, parse_range
from . import openiti_data as D
from .base import Adapter

META_BASE = "https://raw.githubusercontent.com/OpenITI/kitab-metadata-automation/master/output/"
META_FILES = {
    "versions_csv": "OpenITI_Github_clone_metadata_light.csv",
    "authors_json": "OpenITI_Github_clone_all_author_meta.json",
    "books_json": "OpenITI_Github_clone_all_book_meta.json",
    "complete_yml": "OpenITI_Github_clone_metadata_complete.yml",
    "relations": "OpenITI_Github_clone_book_relations.json",
}
UA = {
    "User-Agent": "concept-search-mcp/0.1 (academic research; https://github.com/sunbulaga0204/openiti-concept-search)"
}
SPARQL = "https://query.wikidata.org/sparql"
MARK = re.compile(r"PageV(\d+)P(\d+)|ms(\d+)")
LAYOUT = re.compile(r"[|%~¶#]+")
PLACEHOLDER = re.compile(
    r"URIs from Althurayya|Fulān|YEAR-MON-DA|a free running comment|AUTH_URI from OpenITI|src@id|permalink"
)


@dataclass
class Rules:
    """Selection rules (the notebook's Cell 1)."""

    current_ah: int = 1448  # OpenITI uses 1450 as a placeholder for undated modern texts
    bin_select: int = 50
    per_bin: int = 10
    max_per_madhhab: int = 3
    unknown_is_capped: bool = True
    max_per_author: int = 2
    genre_quota: dict = field(default_factory=lambda: {"sufi": 1, "tafsir": 2, "law": 2})
    magnum_rule: str = "length"  # 'length' or 'versions'
    magnum_override: dict = field(default_factory=dict)
    mutazila: dict = field(default_factory=lambda: dict(D.MUTAZILA))
    use_wikidata: bool = True


def title_has(title_norm, terms):
    t = " " + " ".join(re.sub(r"^(?:و|ب|ل)?(?:ال)?", "", w) + " " + w for w in title_norm.split()) + " "
    full = " " + title_norm + " "
    for x in terms:
        if " " in x:
            if " " + x + " " in full:
                return True
        elif " " + x + " " in t or " " + re.sub(r"^ال", "", x) + " " in t:
            return True
    return False


def scan(text, patterns):
    t = ascii_fold(text)
    return [name for name, p in patterns if re.search(p, t)]


def _norm_title_terms(terms):
    out = []
    for t in terms or []:
        n = " ".join(norm_tok(w) for w in norm(t).split() if norm_tok(w))
        if n:
            out.append(n)
    return out


def _tag_regex(tags):
    """User tags are plain text (any part of a tag counts); they are escaped and joined."""
    if isinstance(tags, str):
        tags = [tags]
    return "|".join(re.escape(t.strip()) for t in tags or [] if t.strip())


def resolve_categories(categories=None, category_rules=None):
    """Turn the user's choice into {name: rule}.

    categories: names to use. None = the defaults (tafsir, law, sufi). Built-in names and presets
    (hadith, kalam, usul, history, biography, adab, lugha) need no rules.
    category_rules: {name: {"tags": [...], "titles": [...], "exclude_titles": [...],
                             "match": "any"|"tag"|"title", "narrow": bool}}
      - a new name defines a new category (and is added to the selection);
      - an existing name with narrow=false (default) REPLACES its built-in tags/titles where given;
      - narrow=true keeps the built-in rule and ALSO requires the new one (limits the category).
    """
    rules_in = category_rules or {}
    names = list(categories) if categories else list(D.DEFAULT_CATEGORIES)
    for n in rules_in:
        if n not in names:
            names.append(n)
    out = {}
    for n in names:
        if n in D.GENRE_TAG:
            base = {
                "tags": D.GENRE_TAG[n],
                "titles": list(D.GENRE_TITLE.get(n, [])),
                "exclude_titles": list(D.GENRE_TITLE_EXCLUDE.get(n, [])),
                "builtin": True,
            }
        elif n in D.PRESET_CATEGORIES:
            p = D.PRESET_CATEGORIES[n]
            base = {
                "tags": p["tags"],
                "titles": _norm_title_terms(p["titles"]),
                "exclude_titles": [],
                "builtin": True,
            }
        elif n in rules_in:
            base = {"tags": "", "titles": [], "exclude_titles": [], "builtin": False}
        else:
            known = list(D.GENRE_TAG) + list(D.PRESET_CATEGORIES)
            raise ValueError(f"unknown category {n!r}: use one of {known}, or define it in category_rules")
        rule = {**base, "match": "any", "narrow": None}
        u = rules_in.get(n)
        if u:
            new = {
                "tags": _tag_regex(u.get("tags")) if u.get("tags") else "",
                "titles": _norm_title_terms(u.get("titles")),
                "exclude_titles": _norm_title_terms(u.get("exclude_titles")),
            }
            rule["match"] = u.get("match", "any")
            if u.get("narrow") and base["builtin"]:
                rule["narrow"] = new
                rule["exclude_titles"] = base["exclude_titles"] + new["exclude_titles"]
            else:
                for k in ("tags", "titles"):
                    if new[k] or not base["builtin"]:
                        rule[k] = new[k]
                rule["exclude_titles"] = base["exclude_titles"] + new["exclude_titles"]
        out[n] = rule
    return out


def fetch(url, dest, tries=4):
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=120)
            if r.status_code == 200:
                dest.write_bytes(r.content)
                return True
            if r.status_code == 404:
                return False
        except requests.RequestException:
            pass
        time.sleep(2**i)
    return False


def parse_author_yaml(path):
    out, cur, key = {}, None, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("##RECORD"):
                cur, key = None, None
                continue
            m = re.match(r"^\d\d#AUTH#([A-Z#]+?)#*:\s?(.*)$", line.rstrip("\n"))
            if m:
                field_ = re.sub("#+", "_", m.group(1).strip("#"))
                if field_ == "URI":
                    uri = m.group(2).strip()
                    cur = out.setdefault(uri, {}) if uri not in out else None  # first record wins
                    key = None
                    continue
                if cur is not None:
                    key = field_
                    cur[key] = m.group(2).strip()
                continue
            if re.match(r"^\d\d#", line):
                key = None
                continue
            if cur is not None and key and line.startswith("    "):
                cur[key] += " " + line.strip()
    for rec in out.values():
        for k in list(rec):
            if PLACEHOLDER.search(rec[k]) or not rec[k]:
                rec[k] = ""
    return out


def parse_text(raw):
    """Tokens, normalised tokens, per-token line/paragraph/heading, page markers, headings."""
    body = raw.split("#META#Header#End#", 1)[-1]
    toks, ntoks, tline, tpara, thead = [], [], [], [], []
    pages, mss, heads, stack = [], [], [], []
    line_in_page, lip_of_line = 0, {}
    para = -1
    for ln, line in enumerate(body.split("\n")):
        s = line.rstrip()
        if not s:
            continue
        line_in_page += 1
        lip_of_line[ln] = line_in_page
        m = re.match(r"^###\s*(\|+)\s*(.*)$", s)
        if m:
            lvl = len(m.group(1))
            stack = stack[: lvl - 1] + [m.group(2).strip()]
            heads.append(" > ".join(stack))
            para += 1
            s = ""
        elif s.startswith("# "):
            para += 1
            s = s[2:]
        elif s.startswith("~~"):
            s = s[2:]
        else:
            if s.startswith("#"):
                s = s.lstrip("#|").strip()
            para = max(para, 0)
        hidx = len(heads) - 1
        pos = 0
        for mm in MARK.finditer(s):
            for w in s[pos : mm.start()].split():
                toks.append(w)
                ntoks.append(norm_tok(w))
                tline.append(ln)
                tpara.append(para)
                thead.append(hidx)
            if mm.group(1):
                pages.append((len(toks), int(mm.group(1)), int(mm.group(2))))
                line_in_page = 0
            else:
                mss.append((len(toks), int(mm.group(3))))
            pos = mm.end()
        for w in s[pos:].split():
            toks.append(w)
            ntoks.append(norm_tok(w))
            tline.append(ln)
            tpara.append(para)
            thead.append(hidx)
    keep = [i for i, w in enumerate(toks) if not LAYOUT.fullmatch(w)]
    if len(keep) < len(toks):
        remap = {old: new for new, old in enumerate(keep)}

        def nxt(i):
            while i < len(toks) and i not in remap:
                i += 1
            return remap.get(i, len(keep))

        pages = [(nxt(i), a, b) for i, a, b in pages]
        mss = [(nxt(i), m) for i, m in mss]
        toks, ntoks = [toks[i] for i in keep], [ntoks[i] for i in keep]
        tline, tpara, thead = [tline[i] for i in keep], [tpara[i] for i in keep], [thead[i] for i in keep]
    return {
        "toks": toks,
        "ntoks": ntoks,
        "line": tline,
        "para": tpara,
        "head": thead,
        "pages": pages,
        "ms": mss,
        "heads": heads,
        "lip": lip_of_line,
    }


def page_at(P, i):
    """A page marker closes its page: token i lies on the first marker at or after it."""
    ends = [p[0] for p in P["pages"]]
    k = bisect.bisect_right(ends, i)
    if k < len(P["pages"]):
        return P["pages"][k][1], P["pages"][k][2]
    return (P["pages"][-1][1], P["pages"][-1][2] + 1) if P["pages"] else (None, None)


def ms_at(P, i):
    ends = [m[0] for m in P["ms"]]
    k = bisect.bisect_right(ends, i)
    return P["ms"][k][1] if k < len(P["ms"]) else None


class OpenITI(Adapter):
    name = "openiti"
    description = "OpenITI corpus (Arabic, GitHub). Selection by genre, 50-year bins, madhhab caps."

    def __init__(self, home, rules=None, **options):
        super().__init__(home, **options)
        self.rules = rules or Rules()
        self._loaded = False

    # ---- metadata (Cell 3) ----
    def _load(self):
        if self._loaded:
            return
        meta = self.dir / "metadata"
        meta.mkdir(exist_ok=True)
        manifest = meta / "manifest.json"
        if not manifest.exists():
            info = {"fetched_at": pd.Timestamp.now("UTC").isoformat(), "files": {}}
            for k, fn in META_FILES.items():
                dest = meta / fn
                if not fetch(META_BASE + fn, dest):
                    raise RuntimeError(f"could not download {fn} from OpenITI")
                info["files"][k] = {
                    "file": fn,
                    "url": META_BASE + fn,
                    "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    "bytes": dest.stat().st_size,
                }
            manifest.write_text(json.dumps(info, indent=1))
        self.snapshot = json.loads(manifest.read_text())
        self.V = pd.read_csv(meta / META_FILES["versions_csv"], sep="\t", low_memory=False)
        self.AUTH = json.loads((meta / META_FILES["authors_json"]).read_text())
        self.BOOKS = json.loads((meta / META_FILES["books_json"]).read_text())
        self.RELS = json.loads((meta / META_FILES["relations"]).read_text())
        self.AYML = parse_author_yaml(meta / META_FILES["complete_yml"])
        self._loaded = True

    # ---- candidate pool (Cell 4) ----
    def _pool(self, blocks, cats):
        r = self.rules
        v = self.V.rename(columns={"versionUri": "version_uri"}).copy()
        v["author_uri"] = v["book"].str.split(".").str[0]
        v["date"] = pd.to_numeric(v["date"], errors="coerce").fillna(0).astype(int)
        log_ex = Counter()
        base = v[(v.status == "pri")]
        log_ex["not_arabic"] = int((base.language != "ara").sum())
        base = base[base.language == "ara"]
        ocr = base.uncorrected_OCR.astype(str).str.lower().eq("true")
        log_ex["uncorrected_ocr"] = int(ocr.sum())
        base = base[~ocr]
        log_ex["after_current_ah_or_placeholder"] = int((base.date > r.current_ah).sum())
        base = base[(base.date >= 1) & (base.date <= r.current_ah)].copy()

        tags = base.tags.fillna("")
        titles = base.title_ar.fillna("").map(
            lambda t: " ".join(norm_tok(w) for w in norm(t).split() if norm_tok(w))
        )
        excluded_title = titles.map(lambda t: title_has(t, D.GENRE_EXCLUDE))
        lexicon = tags.str.contains(D.GENRE_TAG_BLOCK)

        def match(rule, g):
            by_tag = (
                tags.str.contains(rule["tags"]) & ~tags.str.contains(r"أحلام")
                if rule["tags"]
                else tags.map(lambda _: False)
            )
            if g == "law":
                by_tag &= ~lexicon
            by_title = (
                titles.map(lambda t: title_has(t, rule["titles"])) & ~excluded_title
                if rule["titles"]
                else titles.map(lambda _: False)
            )
            if rule["match"] == "tag":
                by_title = by_title & False
            elif rule["match"] == "title":
                by_tag = by_tag & False
            return by_tag, by_title

        for g, rule in cats.items():
            by_tag, by_title = match(rule, g)
            if rule["exclude_titles"]:
                bad = titles.map(lambda t, r=rule: title_has(t, r["exclude_titles"]))
                by_title &= ~bad
                by_tag &= ~bad
            hit = by_tag | by_title
            if rule["narrow"]:
                nr = {**rule["narrow"], "match": rule["match"]}
                nt, nti = match(nr, g)
                hit &= nt | nti
            base[g] = hit
            base[g + "_src"] = (
                by_tag.map({True: "tag", False: ""}) + by_title.map({True: "+title", False: ""})
            ).str.strip("+")
        pool = base[base[list(cats)].any(axis=1)].copy()
        pool = pool[pool.date.map(lambda y: in_blocks(y, blocks))]
        pool["genres"] = pool.apply(lambda row: [g for g in cats if row[g]], axis=1)
        nver = v.groupby("book").size()
        pool["n_versions"] = pool.book.map(nver).fillna(1).astype(int)
        presence = v[v.status == "pri"].groupby("author_uri").size()
        pool["author_corpus_books"] = pool.author_uri.map(presence).fillna(1).astype(int)
        pool["bin_sel"] = pool.date.map(lambda y: bin_label(y, r.bin_select))
        return pool, dict(log_ex), v

    # ---- madhhab and affiliation (Cell 5) ----
    def _wd_batch(self, qids):
        vals = " ".join("wd:" + q for q in qids)
        q = f"""SELECT ?item ?p ?valLabel WHERE {{ VALUES ?item {{ {vals} }} VALUES ?p {{ wdt:P140 wdt:P135 wdt:P1142 }}
                ?item ?p ?val . SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }} }}"""
        for i in range(4):
            try:
                resp = requests.get(SPARQL, params={"query": q, "format": "json"}, headers=UA, timeout=90)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 429:
                    time.sleep(10 * (i + 1))
                    continue
            except requests.RequestException:
                pass
            time.sleep(3 * (i + 1))
        return None

    def _author_info(self, authors, v):
        r = self.rules
        qid = {}
        for a in authors:
            ext = self.AUTH.get(a, {}).get("external_id", "") + "," + self.AYML.get(a, {}).get("EXTID", "")
            m = re.search(r"wikidata@(Q\d+)", ext)
            if m:
                qid[a] = m.group(1)
        wd_labels = defaultdict(list)
        wd_dir = self.dir / "wikidata"
        wd_dir.mkdir(exist_ok=True)
        if r.use_wikidata:
            qlist = sorted(set(qid.values()))
            for i in range(0, len(qlist), 150):
                f = wd_dir / f"batch_{i:05d}.json"
                if not f.exists():
                    res = self._wd_batch(qlist[i : i + 150])
                    if res is None:
                        continue  # falls back to EI2 note and tags; retried on the next call
                    f.write_text(json.dumps(res, ensure_ascii=False))
                    time.sleep(1)
                for b in json.loads(f.read_text())["results"]["bindings"]:
                    wd_labels[b["item"]["value"].rsplit("/", 1)[1]].append(b["valLabel"]["value"])
        tag_votes = defaultdict(Counter)
        for a, t in v[v.status == "pri"][["author_uri", "tags"]].fillna("").itertuples(index=False):
            for name, p in D.TAG_MADH:
                if re.search(p, t):
                    tag_votes[a][name] += 1
        info = {}
        for a in authors:
            labels = wd_labels.get(qid.get(a, ""), [])
            wd_m = scan(" | ".join(labels), D.MADH_PATTERNS)
            comment = self.AYML.get(a, {}).get("COMMENT", "")
            ei_m = scan(comment, D.MADH_PATTERNS)
            tv = tag_votes.get(a, Counter())
            if wd_m:
                main, src, conf = (
                    wd_m[0],
                    "wikidata",
                    "high" if len(set(wd_m)) == 1 else "medium (several schools on Wikidata)",
                )
            elif ei_m:
                main, src, conf = ei_m[0], "author_yaml_comment(EI2)", "medium"
                if tv and tv.most_common(1)[0][0] != main:
                    conf += f" (tags suggest {tv.most_common(1)[0][0]})"
            elif tv:
                main, src = tv.most_common(1)[0][0], "openiti_tags"
                conf = "medium" if len(tv) == 1 else f"low (tags mixed: {dict(tv)})"
            else:
                main, src, conf = "unknown", "none", ""
            affil = sorted(set(scan(" | ".join(labels), D.AFFIL_PATTERNS) + scan(comment, D.AFFIL_PATTERNS)))
            if a in r.mutazila and "Mutazila" not in affil:
                affil.append("Mutazila" if r.mutazila[a] == "core" else "Mutazila-leaning")
            meta, y = self.AUTH.get(a, {}), self.AYML.get(a, {})
            info[a] = {
                "author_uri": a,
                "name_ar": (meta.get("author_ar") or [""])[0],
                "shuhra_lat": y.get("SHUHRA_AR")
                or meta.get("shuhra")
                or meta.get("author_name_from_uri", ""),
                "died_AH": y.get("DIED_AH") or meta.get("date", ""),
                "madhhab": main,
                "madhhab_source": src,
                "madhhab_confidence": conf,
                "affiliations": affil,
                "wikidata": qid.get(a, ""),
                "ei2_note": comment[:400],
            }
        return info

    # ---- selection (Cell 6) ----
    def _author_books(self, g):
        out = {}
        for a, gg in g.groupby("author_uri"):
            key = ["tok_length"] if self.rules.magnum_rule == "length" else ["n_versions", "tok_length"]
            gg = gg.sort_values(key, ascending=False)
            ov = self.rules.magnum_override
            if a in ov and ov[a] in set(gg.book):
                gg = pd.concat([gg[gg.book == ov[a]], gg[gg.book != ov[a]]])
            out[a] = gg.to_dict("records")
        return out

    def _select_bin(self, g, per_bin):
        r = self.rules
        ab = self._author_books(g)
        order = sorted(ab, key=lambda a: (-ab[a][0]["author_corpus_books"], -ab[a][0]["tok_length"], a))
        chosen, madh, per_auth, why = [], Counter(), Counter(), []

        def can(rec):
            m = rec["madhhab"]
            if per_auth[rec["author_uri"]] >= r.max_per_author:
                return False
            if (m != "unknown" or r.unknown_is_capped) and madh[m] >= r.max_per_madhhab:
                return False
            return rec["book"] not in {c["book"] for c in chosen}

        def take(rec, reason):
            chosen.append({**rec, "selection_reason": reason})
            madh[rec["madhhab"]] += 1
            per_auth[rec["author_uri"]] += 1

        for gen, q in self.quota.items():
            have = sum(gen in c["genres"] for c in chosen)
            for a in order:
                if have >= q or len(chosen) >= per_bin:
                    break
                rec = ab[a][0]
                if gen in rec["genres"] and per_auth[a] == 0 and can(rec):
                    take(rec, f"quota:{gen}; magnum_opus")
                    have += 1
        for a in order:
            if len(chosen) >= per_bin:
                break
            if per_auth[a] == 0 and can(ab[a][0]):
                take(ab[a][0], "rank; magnum_opus")
        for a in order:
            if len(chosen) >= per_bin:
                break
            for rec in ab[a][1:]:
                if len(chosen) >= per_bin:
                    break
                if can(rec):
                    take(rec, "second_book_fill")
        if len(chosen) < per_bin:
            why.append(
                f"only {len(chosen)} eligible under caps (candidates={len(g)}, authors={len(ab)}, madhhab caps={dict(madh)})"
            )
        return chosen, why

    def list_docs(
        self,
        died=None,
        categories=None,
        category_rules=None,
        category_quota=None,
        per_bin=None,
        genres=None,
        **_,
    ):
        """Select books.

        died: range spec (see ``parse_range``). categories / category_rules: see ``resolve_categories``
        (``genres`` is accepted as an old name for ``categories``). category_quota: {name: books per bin
        filled first}; default 1 for sufi and 2 for tafsir and law when chosen, 1 for any other category.
        """
        self._load()
        blocks = parse_range(died)
        cats = resolve_categories(categories or genres, category_rules)
        default_q = {**{g: 1 for g in cats}, **{g: q for g, q in self.rules.genre_quota.items() if g in cats}}
        order = [g for g in self.rules.genre_quota if g in cats] + [
            g for g in cats if g not in self.rules.genre_quota
        ]
        self.quota = {
            g: int((category_quota or {}).get(g, default_q[g])) for g in order
        }  # notebook order first
        pool, excluded, v = self._pool(blocks, cats)
        self.last_categories = {
            g: {k: r[k] for k in ("tags", "titles", "exclude_titles", "match")}
            | ({"narrow": r["narrow"]} if r["narrow"] else {})
            for g, r in cats.items()
        }
        info = self._author_info(sorted(pool.author_uri.unique()), v)
        pool["madhhab"] = pool.author_uri.map(lambda a: info[a]["madhhab"])
        docs, shortfalls = [], {}
        for b50, g in sorted(pool.groupby("bin_sel")):
            chosen, why = self._select_bin(g, per_bin or self.rules.per_bin)
            if why:
                shortfalls[b50] = why
            for rec in chosen:
                au = info[rec["author_uri"]]
                title = (
                    rec.get("title_lat")
                    if isinstance(rec.get("title_lat"), str) and rec.get("title_lat")
                    else rec["title_ar"]
                )
                aff = ", ".join(au["affiliations"])
                docs.append(
                    Doc(
                        id=rec["version_uri"],
                        source=self.name,
                        title=str(title),
                        author=au["shuhra_lat"] or rec["author_uri"],
                        author_id=rec["author_uri"],
                        date=int(rec["date"]),
                        genres=list(rec["genres"]),
                        header_extra=" | ".join(
                            filter(
                                None, [au["madhhab"] + (f" + {aff}" if aff else ""), ",".join(rec["genres"])]
                            )
                        ),
                        extra={
                            "book_uri": rec["book"],
                            "title_ar": rec["title_ar"],
                            "url_raw": rec["url"],
                            "tok_length": int(rec["tok_length"]),
                            "n_versions": int(rec["n_versions"]),
                            "madhhab": au["madhhab"],
                            "madhhab_source": au["madhhab_source"],
                            "madhhab_confidence": au["madhhab_confidence"],
                            "affiliations": au["affiliations"],
                            "bin_select": b50,
                            "selection_reason": rec["selection_reason"],
                        },
                    )
                )
        self.last_selection_notes = {
            "excluded": excluded,
            "shortfalls": shortfalls,
            "categories": list(cats),
            "quota_per_bin": self.quota,
            "pool_by_category": {g: int(pool[g].sum()) for g in cats},
        }
        return docs

    # ---- fetch and parse (Cell 7) ----
    def ensure_text(self, doc):
        p = self.text_path(doc)
        if p.exists():
            return p
        url = doc.extra["url_raw"]
        cands = [url] + [
            re.sub(r"\.(mARkdown|completed|inProgress)$", "", url) + e
            for e in ("", ".mARkdown", ".completed", ".inProgress")
        ]
        for u in dict.fromkeys(cands):
            if fetch(u, p):
                return p
        return None

    def parse(self, doc):
        p = self.ensure_text(doc)
        if p is None:
            raise FileNotFoundError(f"text for {doc.id} not found at any URL variant")
        return parse_text(p.read_text(encoding="utf-8"))

    def text_hash(self, doc):
        p = self.text_path(doc)
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""

    def locate(self, P, i):
        vol, page = page_at(P, i)
        ln = P["line"][i]
        h = P["head"][i]
        return {
            "vol": vol,
            "page": page,
            "milestone": ms_at(P, i),
            "section": P["heads"][h] if h >= 0 else "",
            "line_in_file": ln + 1,
        }

    def cite(self, loc):
        return " ".join(
            filter(
                None,
                [
                    f"vol {loc['vol']}" if loc.get("vol") is not None else "",
                    f"p. {loc['page']}" if loc.get("page") is not None else f"ms {loc.get('milestone')}",
                    f"§ {loc['section']}" if loc.get("section") else "",
                ],
            )
        )
