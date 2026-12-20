"""MCP server (stdio). Run with ``concept-search-mcp`` or ``python -m concept_search``.

Everything heavy runs on the user's own computer, in one background worker, and the files it
downloads stay in a cache folder (``CONCEPT_SEARCH_HOME``, default ``~/.concept_search``).
"""

import os
from pathlib import Path

try:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP
except ImportError:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as FastMCP

from .service import Service

HOME = Path(
    os.environ.get("CONCEPT_SEARCH_HOME") or "~/.concept_search"
).expanduser()  # empty value = default
WAIT = 25  # seconds a tool waits for a job before returning its status (clients time out near 60 s)

INSTRUCTIONS = """Search classical Arabic texts for a concept and read the passages.
Workflow: (list_categories) -> select_books -> (find_forms) -> search -> make_passages -> get_batch (read and code the passages
yourself) or export_passages (files for another LLM); statistical_report for counts and rates; semantic_network only when asked. Heavy steps are jobs: if a tool answers with
status 'running', call job_status with the job_id until it is 'done'. First use of OpenITI downloads
about 60 MB of metadata, then only the books it selects."""

mcp = FastMCP("concept-search", instructions=INSTRUCTIONS)
svc = Service(HOME)


def _job(jid, wait=WAIT):
    j = svc.job(jid, wait=wait)
    out = {"job_id": jid, "status": j["status"]}
    if j["status"] in ("queued", "running"):
        out["progress"] = j.get("progress", "")
        out["next"] = "call job_status with this job_id"
    elif j["status"] == "error":
        out["error"] = j["error"]
    else:
        out["result"] = j["result"]
    return out


@mcp.tool()
def list_sources() -> dict:
    """Corpora this server can read, and where its cache lives."""
    return {"sources": svc.sources(), "cache_folder": str(HOME)}


@mcp.tool()
def list_categories() -> dict:
    """Categories select_books understands: the default three, presets, and how to define or limit your own."""
    return svc.categories()


@mcp.tool()
def select_books(
    source: str = "openiti",
    died: str | None = None,
    categories: list[str] | None = None,
    category_rules: dict[str, dict] | None = None,
    category_quota: dict[str, int] | None = None,
    per_bin: int | None = None,
    folder_path: str | None = None,
    use_wikidata: bool = True,
    max_per_madhhab: int | None = None,
    max_per_author: int | None = None,
) -> dict:
    """Choose the books to search.

    source: 'openiti' (sample per 50-year bin of author death date) or 'folder' (your .txt/.md files in folder_path).
    died: optional range of death year AH in 200-year blocks, e.g. '400-1200' or '401'.
    categories: which kinds of book. Default (empty) = only tafsir, law, sufi. Add presets by name
      (hadith, kalam, usul, history, biography, adab, lugha) or pick a subset, e.g. ['law'].
    category_rules: define a new category or limit an existing one, per name:
      {"tags": [OpenITI tag text], "titles": [Arabic title words or phrases], "exclude_titles": [...],
       "match": "any"|"tag"|"title", "narrow": true|false}.
      New name = new category. Existing name + narrow=true = keep only its books that also match these
      tags/titles; existing name without narrow = these tags/titles replace the built-in ones.
    category_quota: books per bin filled first for each category (default sufi 1, tafsir 2, law 2, others 1).
    per_bin, max_per_madhhab, max_per_author change the other selection rules. Call list_categories to see rules.
    """
    opts = {}
    if source == "openiti":
        rules = {"use_wikidata": use_wikidata}
        for k, v in (("max_per_madhhab", max_per_madhhab), ("max_per_author", max_per_author)):
            if v is not None:
                rules[k] = v
        opts["rules"] = rules
    elif source == "folder":
        opts["path"] = folder_path
    return _job(
        svc.start_selection(
            source,
            died=died,
            opts=opts,
            per_bin=per_bin,
            categories=categories,
            category_rules=category_rules,
            category_quota=category_quota,
        )
    )


@mcp.tool()
def show_selection(selection_id: str, offset: int = 0, limit: int = 50) -> dict:
    """List the books of a selection (title, author, death year, madhhab, affiliations)."""
    return svc.show_selection(selection_id, offset, limit)


@mcp.tool()
def find_forms(selection_id: str, keywords: str, use_root: bool = True) -> dict:
    """Which word forms the keywords match in the selected books, with counts.

    keywords: comma-separated. 'ولاية|والي' = alternative forms; 'أهل الحل والعقد' = phrase;
    'إيثار|~آثر' = '~' marks a verb, so its imperfect and participles are searched too.
    Check the forms before searching: unvocalised يؤثر is Form IV 'to prefer' or Form II 'to affect'.
    """
    return _job(svc.start_forms(selection_id, keywords, use_root))


@mcp.tool()
def search(
    selection_id: str,
    keywords: str,
    use_root: bool = True,
    exclude_forms: dict[str, list[str]] | None = None,
    extra_forms: dict[str, list[str]] | None = None,
) -> dict:
    """Search every selected book; stores hit locations (no text yet). exclude_forms/extra_forms map a keyword
    spec to forms to drop or add. Returns hit counts per 100 years and keyword."""
    return _job(svc.start_search(selection_id, keywords, use_root, exclude_forms, extra_forms))


@mcp.tool()
def make_passages(
    search_id: str,
    died: str | None = None,
    madhhab: list[str] | None = None,
    genre: list[str] | None = None,
    affil: list[str] | None = None,
    author: list[str] | None = None,
    book: list[str] | None = None,
    keyword: list[str] | None = None,
    match_type: list[str] | None = None,
    form: list[str] | None = None,
    noform: list[str] | None = None,
    cap_words: int = 30,
    min_words: int = 20,
    name: str = "passages",
) -> dict:
    """Filter the hits and build passages: the surrounding paragraph (at most cap_words each side, at least
    min_words), nearby hits merged, each occurrence marked 【…】. match_type: exact, clitic, imperfect,
    participle, root, phrase. form keeps only these forms; noform drops them. died e.g. '801-1200'."""
    filters = {
        k: v
        for k, v in dict(
            died=died,
            madhhab=madhhab,
            genre=genre,
            affil=affil,
            author=author,
            book=book,
            keyword=keyword,
            match_type=match_type,
            form=form,
            noform=noform,
        ).items()
        if v
    }
    return _job(
        svc.start_passages(search_id, filters, {"cap_words": cap_words, "min_words": min_words}, name)
    )


@mcp.tool()
def get_batch(passages_id: str, batch_id: str) -> str:
    """Markdown of one batch of passages (about 30 passages), e.g. batch_id '0801-0900-B01'."""
    return svc.get_batch(passages_id, batch_id)


@mcp.tool()
def export_passages(passages_id: str, folder: str | None = None) -> dict:
    """Write one Markdown file per 100 years, passage_map.csv, passages_full.csv and llm_instructions.md."""
    return svc.export(passages_id, folder)


@mcp.tool()
def statistical_report(search_id: str, passages_id: str | None = None, refresh: bool = False) -> dict:
    """Hit statistics computed by the server and saved: per 100 years, category, madhhab, book (with rates per
    10,000 words), match types and forms, plus passage counts if passages_id is given. A second call returns the
    saved report without recomputing; use refresh=true after changes. Prefer this over counting hits yourself.
    """
    return svc.report(search_id, passages_id, refresh)


@mcp.tool()
def semantic_network(
    passages_id: str,
    group_by: str | None = None,
    unit: str = "word",
    keyword: str | None = None,
    top_n: int = 40,
    min_count: int = 5,
    edge_min: int = 3,
    keep_religious: bool = False,
) -> dict:
    """OPTIONAL: call only when the user asks for a semantic or co-occurrence network.
    Builds a network around the keyword from the passages: collocates scored by log-likelihood against all
    selected books, co-occurrence edges (PMI), clusters and bridging words; writes GEXF for Gephi and CSVs.
    group_by: None, 'range' (per 100 years), 'madhhab' or 'category' for one network per group.
    unit: 'word' (article stripped) or 'root' (ISRI root, merges more forms, noisier).
    keep_religious: keep الله, تعالى, النبي, رسول as collocates (removed by default)."""
    return _job(
        svc.start_network(passages_id, group_by, unit, keyword, top_n, min_count, edge_min, keep_religious)
    )


@mcp.tool()
def job_status(job_id: str, wait_seconds: int = WAIT) -> dict:
    """Status and result of a job started by another tool."""
    return _job(job_id, wait=min(wait_seconds, 55))


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
