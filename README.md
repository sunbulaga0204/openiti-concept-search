# OpenITI concept search

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunbulaga0204/openiti-concept-search/blob/main/openiti_concept_search.ipynb)
![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue)

A Google Colab notebook for studying a concept across the Islamic textual tradition. It builds a rule-based sample of tafsīr, fiqh and Sufi works from the [OpenITI](https://openiti.org) corpus (1–1448 AH), searches it for a word (with its clitic, imperfect and participle forms) or a phrase, and turns the occurrences into passages for close reading and LLM-assisted semantic coding. The answers then return as counts and rates by century, madhhab and sense.

It was written for a study of **īthār** (preferring others over oneself) and works for any other keyword.

The aim is not to replace reading. The notebook decides, transparently and reproducibly, *what* is read and *where* each passage sits in the tradition, so that interpretation can move between the whole corpus and the single passage without losing either.

---

## Files

| File | What it is |
|---|---|
| `openiti_concept_search.ipynb` | The notebook. Open it in Colab with the badge above. |
| `openiti_concept_search.py` | The same code as a plain Python file in cell (`# %%`) format, for reading, diffing or running in VS Code/Jupyter. |
| `concept_search/`, `pyproject.toml` | The MCP server and the engine behind it (see "MCP server" below). |
| `tests/` | Tests for the engine and server flow (`pytest`, no network needed). |
| `requirements.txt` | Packages, if you run it outside Colab. |
| `LICENSE.md`, `COMMERCIAL.md` | Licence terms and how to obtain commercial rights. |
| `CITATION.cff` | How to cite this software. |

No OpenITI texts are stored here: the notebook downloads them into your own Google Drive.

---

## How it works

```
OpenITI metadata ──► candidate pool ──► madhhab & affiliation ──► rule-based selection
                                                                        │
          LLM coding ◄── merged passages ◄── keyword search ◄── texts (cached once)
              │
              └──► labels joined back to every occurrence ──► rates by century × madhhab × sense
```

| Cell | Stage | What happens | Why |
|---|---|---|---|
| 1–3 | **Settings and metadata** | Downloads OpenITI's compiled metadata once and freezes it with SHA-256 hashes. | One snapshot is one citable state of the corpus. |
| 4 | **Candidate pool** | Arabic primary versions only; uncorrected OCR excluded; genre from library tags **and** whole-word title matches. | Tags alone miss most Sufi works; loose title matching over-matches. |
| 5 | **Madhhab and affiliation** | Evidence chain: Wikidata → EI2 note in the author record → OpenITI library tags → *unknown*. Each author gets `madhhab_source` and `madhhab_confidence`. Muʿtazilī affiliation is recorded beside the fiqh school. | School labels are claims with sources; their strength stays visible. |
| 6 | **Selection** | Per 50-year bin: max 10 books, max 3 per main madhhab, max 2 per author (magnum opus first), minimum genre quotas. Every choice and shortfall is logged. | A plural, non-canonical sample: Imāmī, Zaydī, Ibāḍī, Ẓāhirī and Muʿtazilī voices enter by rule. |
| 7 | **Fetch** | Each text downloaded once, cached, hashed; page and volume counts and heading structure parsed; cited OpenITI titles detected. | An unchanged raw layer, plus author context for historical anthropology. |
| 8A–8B | **Search** | Arabic normalisation; clitic-aware matching; **verb forms** (`~آثر` adds imperfect and participle forms); phrases; optional same-root expansion, reviewed before searching. Each hit stores volume, page, approximate line, milestone, heading path and word position. | Every number can be traced to a page of a printed edition. |
| 9 | **Passages** | Filters the hits, reads each book once, takes the surrounding paragraph (capped per side), merges nearby hits into one passage, marks occurrences 【…】, writes one Markdown file per century with numbered batches. | The model and the reader see each sentence once, in a unit that usually holds the whole saying or ruling. |
| 10 | **Labels** | Imports the LLM's JSON answers, joins them to every occurrence, computes counts and rates per 10,000 words by century × madhhab × sense. | Interpretation at passage level returns as evidence at corpus level. |

**Kept throughout:** raw data is never overwritten; every stage can be rerun and skips finished work; settings and filters are saved next to their outputs; positions are verified (text hash + matched word) before context is extracted.

---

## Quick start

1. Click **Open in Colab**. Choose *File → Save a copy in Drive*.
2. Set the range in Cell 1 (`RANGE_200 = None` for everything, `"400-1200"` for a span, `[401, 801]` for separate 200-year blocks). Run Cells 0–7. The first run downloads about 1.9 GB of text for the full range; later runs reuse it.
3. **Cell 8A:** type the keywords, for example
   `إيثار|~آثر|~استأثر, أهل الحل والعقد`
   (`|` separates forms of one keyword, `~` marks a verb, a space makes a phrase). Review the listed forms.
4. **Cell 8B:** put wrong forms in `EXCLUDE_FORMS`, then run the search.
5. **Cell 9:** give a filter, for example
   `died=801-1200; match_type=exact,clitic,imperfect,participle; name=ithar_0801_1200`.
6. Write your coding rules into `llm_instructions.md`, send it to the LLM, then one `# Batch` section at a time. Save the answers as `.jsonl` files in `passages_<name>/labels/`.
7. **Cell 10:** labelled passages, labelled occurrences and the summary table for charts.

Free Colab is enough (about 12 GB RAM; the largest selected text peaks near 2.5 GB when parsed).

---

## MCP server (use it from Claude Desktop or Claude Code)

The same engine also runs as an [MCP](https://modelcontextprotocol.io) server on your own computer, so an assistant can select books, search and read passages in one conversation. Nothing is hosted: the texts it needs are downloaded once into a cache folder on your machine (`~/.concept_search`, or the folder in `CONCEPT_SEARCH_HOME`) and reused.

**One-click install in Claude Desktop (no terminal).** Download `concept-search.mcpb` from the [Releases](https://github.com/sunbulaga0204/openiti-concept-search/releases) page, open Claude Desktop, go to **Settings → Extensions**, drag the file in and choose **Install**. The first start downloads Python and the packages once; the first OpenITI search downloads about 60 MB of metadata and then only the books it selects. Then just describe what you want: *"Select tafsir and law books from 400 to 800 AH, show me the forms of īthār including its verbs, then give me the passages."* To build the file yourself: `npm install -g @anthropic-ai/mcpb`, then `packaging/mcpb/build.sh`.

**Other clients and command-line install.** Any client that runs a local (stdio) MCP server can use it, for example Claude Code or Gemini CLI. ChatGPT only connects to remote servers over HTTPS, so it cannot load this local server. Install (needs Python 3.10+): `pip install git+https://github.com/sunbulaga0204/openiti-concept-search`, then add the server to your client. For Claude Desktop, in `claude_desktop_config.json`:

```json
{"mcpServers": {"concept-search": {"command": "concept-search-mcp"}}}
```

For Claude Code: `claude mcp add concept-search -- concept-search-mcp`. For Gemini CLI, add the same `command` under `mcpServers` in `~/.gemini/settings.json`.

**Tools**

| Tool | What it does |
|---|---|
| `list_categories` | the categories `select_books` understands, and how to add or limit your own |
| `select_books` | the notebook's selection (genre quotas, madhhab caps, magnum opus) for a 200-year range, or your own folder |
| `find_forms` | which word forms your keywords match, with counts (check verb forms here) |
| `search` | stores hit locations for every selected book |
| `make_passages` | filters the hits and builds passages (30/20 words by default, nearby hits merged, 【…】 marks) |
| `get_batch` | Markdown of one batch of about 30 passages, to read and code in the conversation |
| `export_passages` | the notebook's output files: one Markdown file per 100 years, `passage_map.csv`, `passages_full.csv`, `llm_instructions.md` |
| `statistical_report` | counts and rates per 100 years, category, madhhab and book, match types and forms; saved, so asking again costs almost nothing |
| `semantic_network` | optional, only on request: co-occurrence network of the keyword's collocates, per period or madhhab if you like; files for Gephi |
| `job_status` | steps that take time (first metadata download, long searches) run as jobs; poll until `done` |

**Categories.** By default `select_books` uses only the notebook's three categories: tafsir, law and sufi. You can also:

- pick a subset: `categories: ["law"]`;
- add a preset by name: `hadith`, `kalam`, `usul`, `history`, `biography`, `adab`, `lugha`;
- define a new one: `category_rules: {"akhlaq": {"tags": ["_AKHLAQ"], "titles": ["الأخلاق", "أدب النفس"]}}`;
- limit an existing one: `category_rules: {"law": {"titles": ["فتاوى", "نوازل"], "narrow": true}}` keeps only law books whose title or tags also match (without `narrow`, the given tags or titles replace the built-in ones).

`category_quota` sets how many books per 50-year bin each category gets first (default: sufi 1, tafsir 2, law 2, any other 1). In plain language you can just ask, for example: *"Use law and hadith only, and limit law to fatwā collections."* For a folder of your own files, categories filter the `genres` column of `manifest.csv`.

**Statistics without spending tokens.** `statistical_report` computes the tables on your computer and saves them (`report.md` plus CSVs). Rates are hits per 10,000 words of all selected books in a group, including books with no hits. A second call returns the saved report; pass `refresh` after changing the search.

**Semantic network (optional).** `semantic_network` runs only when asked. From the passages it finds the words that occur near the keyword more often than in the selected books as a whole (log-likelihood), joins words that share passages (PMI), groups them into clusters (Louvain) and names bridging words (betweenness). `group_by` (`range`, `madhhab`, `category`) builds one network per group, for comparison across periods or schools. Output: `network_<group>.gexf` for Gephi, and nodes, edges and collocates CSVs. Read the clusters as leads: they reflect every sense the search caught. In the 401–600 AH test, for example, legal *athar/taʾthīr* clusters (najāsa, nikāḥ) sit beside an *īthār* cluster (khaṣāṣa, anfusahum), which is the أثر/يؤثر ambiguity made visible. Narrow the forms in `make_passages` first if you want only one sense.

**Sources.** `openiti` (the notebook's rules) and `folder` (your own `.txt` or `.md` files, with an optional `manifest.csv`: `id,title,author,author_id,date,genres`). A source is a small adapter class (`concept_search/adapters/base.py`); the Arabic matching and the passage builder do not depend on where the text comes from.

**Same results as the notebook.** On the 401–600 AH test the server finds the same 40 books and the same hits per match type, and builds the same 7,485 passages with identical text, spans and ids. Selection ran without Wikidata in that comparison; with Wikidata, madhhab labels (and so the caps) can differ.

**Not yet in the server:** the cited-works scan (title mentions) and the label import of Cell 10; use the notebook for those.

## What this adds to *Text Mining Islamic Law* (Lange, Çelik et al. 2021)

Christian Lange, Yusuf Çelik and colleagues showed that machine-guided distant reading can confirm and correct claims about Islamic law over the *longue durée*, using a curated corpus of *furūʿ al-fiqh* (2nd/8th–13th/19th c.) with text-reuse networks, frequency clustering, word clouds and topic modelling. Çelik later framed the work as a question about the hermeneutical circle: how whole and parts relate once data science enters interpretation.

This notebook builds on that agenda in five directions:

1. **Rule-based, logged sampling** across genres (tafsīr, fiqh, Sufism) and communities, generated from open metadata and rerunnable rule by rule.
2. **Concept in context** rather than word or topic: the unit is the occurrence in its paragraph, coded for sense. Izutsu's semantic method becomes operational here, because the coding asks for the relational field of the word (beneficiary, speaker, motive), not its count.
3. **A traceable hermeneutical circle:** every rate in a chart leads back to passages, and every passage to a volume and page (`passage_id` ↔ occurrences ↔ book ↔ author).
4. **LLMs as coders under the researcher's control:** the model reads bounded, marked passages and answers in a fixed schema; its judgements are data that can be checked and recoded.
5. **Provenance and comparability:** madhhab labels carry source and confidence, counts are normalised by book length, and text hashes guard against silent changes.

---

## Limits

- **Dates are author death dates**, not dates of composition.
- **OpenITI coverage is uneven**, thin after 1300 AH and shaped by its source libraries. A sparse bin reflects the archive, not necessarily the tradition.
- **Genre and madhhab partly rest on library tags.** Where confidence is *low*, the label should not carry an argument alone. The Muʿtazila list is hand-made; check it before citing.
- **Unvocalised verb forms are ambiguous.** يؤثر is both *yuʾthiru* (Form IV, to prefer) and *yuʾaththiru* (Form II, to affect); مؤثر likewise. Weak verbs (قال/يقول) need their forms typed directly.
- **Root expansion is noisy** (*athar*, "trace, report", shares a root with *īthār*).
- **LLM coding of classical Arabic must be validated** against a hand-coded sample before labels are used quantitatively.
- **The sample is at most 10 books per 50 years**, chosen by stated rules. Results describe this sample, not the whole literature of a period.

---

## Licence

Copyright © 2026 Anggi Azzuhri.

Released under the **[PolyForm Noncommercial License 1.0.0](LICENSE.md)**: free for research, teaching, personal study and use by educational, public-research, charitable and government institutions, including modification and redistribution under the same terms. **Commercial use requires a separate licence**; the copyright can also be licensed exclusively or transferred. See [COMMERCIAL.md](COMMERCIAL.md).

OpenITI texts and metadata are not included and keep their own licences.

## Citation

See `CITATION.cff`, or cite as:

> Azzuhri, Anggi. 2026. *OpenITI concept search* (software, version 1.0.0). https://github.com/sunbulaga0204/openiti-concept-search

## References

- Lange, Christian, Maksim Abdul Latif, Yusuf Çelik, A. Melle Lyklema, Dafne E. van Kuppevelt and Janneke van der Zwaan. 2021. "Text Mining Islamic Law." *Islamic Law and Society* 28 (3): 234–281. https://doi.org/10.1163/15685195-bja10009
- Çelik, Yusuf. 2021. "Islamicate Digital Humanities and Redefining the Hermeneutical Circle in the Age of Data Science." Talk, Program in Islamic Law, Harvard Law School, 19 October 2021.
- Izutsu, Toshihiko. 1964. *God and Man in the Koran: Semantics of the Koranic Weltanschauung*. Tokyo: Keio Institute of Cultural and Linguistic Studies.
- OpenITI (Open Islamicate Texts Initiative), metadata via `OpenITI/kitab-metadata-automation`.
