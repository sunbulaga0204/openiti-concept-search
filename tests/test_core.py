"""Fast tests, no network: Arabic matching, passage building, folder adapter, service flow."""

import time

import pytest

from concept_search.arabic import build_kw, classify, find_hits, norm_tok
from concept_search.model import parse_range
from concept_search.service import Service

TEXT_A = (
    "# باب الإيثار\n"
    "قال الله تعالى ويؤثرون على أنفسهم ولو كان بهم خصاصة وهذا هو الإيثار في أخلاق الأنصار.\n\n"
    "وآثر الرجل أخاه على نفسه فكان مؤثر له، والإيثار من أعلى مقامات الجود.\n"
)
TEXT_B = "باب في الولاية والإمارة ذكر الماوردي أن الأثر مروي عن علي\nوأما استأثر بالفيء فلا يجوز للإمام أن يستأثر دون المسلمين\n"


@pytest.fixture
def corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "a.txt").write_text(TEXT_A, encoding="utf-8")
    (d / "b.txt").write_text(TEXT_B, encoding="utf-8")
    (d / "manifest.csv").write_text(
        "id,title,author,author_id,date,genres\na,Kitab al-Ithar,Author A,A1,450,sufi\nb,Kitab al-Wilaya,Author B,B1,520,law\n",
        encoding="utf-8",
    )
    return d


def run(svc, jid):
    while True:
        j = svc.job(jid, wait=2)
        if j["status"] in ("done", "error"):
            assert j["status"] == "done", j["error"]
            return j["result"]
        time.sleep(0.1)


@pytest.mark.parametrize(
    "word,expected",
    [
        ("الإيثار", "clitic"),
        ("ويؤثرون", "imperfect"),
        ("مؤثر", "participle"),
        ("يستأثر", "imperfect"),
        ("مستأثر", "participle"),
        ("كتاب", None),
    ],
)
def test_verb_and_clitic_forms(word, expected):
    kw = build_kw("إيثار|~آثر|~استأثر")
    assert classify(kw, norm_tok(word)) == expected


def test_phrase_search_allows_clitics():
    kw = build_kw("أهل الحل والعقد")
    P = {
        "toks": "قال وأهل الحل والعقد".split(),
        "ntoks": [norm_tok(w) for w in "قال وأهل الحل والعقد".split()],
    }
    assert [h[0] for h in find_hits(P, kw)] == [1]


def test_exclude_forms_drops_a_form():
    from concept_search.arabic import apply_overrides

    kw = apply_overrides(build_kw("إيثار|~آثر"), exclude=["يؤثر"])
    assert classify(kw, "يؤثر") == "imperfect"  # classify itself is unchanged...
    P = {"toks": ["يؤثر", "الايثار"], "ntoks": ["يؤثر", "الايثار"]}
    assert [h[2] for h in find_hits(P, kw)] == ["الايثار"]  # ...but find_hits honours the exclusion


def test_parse_range_forms():
    assert parse_range(None) is None
    assert parse_range("400-1200") == [(401, 1200)]
    assert parse_range([401, 801]) == [(401, 600), (801, 1000)]
    with pytest.raises(ValueError):
        parse_range("450-1000")


def test_full_flow_on_a_folder(tmp_path, corpus):
    svc = Service(tmp_path / "home")
    sel = run(svc, svc.start_selection("folder", opts={"path": str(corpus)}))
    assert sel["n_docs"] == 2
    sid = sel["selection_id"]

    forms = run(svc, svc.start_forms(sid, "إيثار|~آثر|~استأثر"))
    assert any(f["type"] == "imperfect" for f in forms["إيثار|~آثر|~استأثر"])

    s = run(svc, svc.start_search(sid, "إيثار|~آثر|~استأثر"))
    assert s["total_hits"] >= 6 and s["books_with_hits"] == 2

    p = run(svc, svc.start_passages(s["search_id"], {"died": "401-500"}, {"cap_words": 30, "min_words": 5}))
    assert p["passages"] == 1  # nearby hits merge into one passage
    batch = svc.get_batch(p["passages_id"], p["batches"]["0401-0500"]["first"])
    assert "【ويؤثرون】" in batch and "P0401-0001" in batch and "Author A (d. 450 AH)" in batch

    out = svc.export(p["passages_id"], tmp_path / "export")
    assert (tmp_path / "export" / "passages_0401-0500.md").exists()
    assert "passage_map.csv" in out["files"]


def test_changed_text_is_not_silently_used(tmp_path, corpus):
    svc = Service(tmp_path / "home")
    sid = run(svc, svc.start_selection("folder", opts={"path": str(corpus)}))["selection_id"]
    s = run(svc, svc.start_search(sid, "إيثار"))
    (corpus / "a.txt").write_text(TEXT_A + "زيادة\n", encoding="utf-8")  # edited after the search
    p = run(svc, svc.start_passages(s["search_id"]))
    assert p["skipped"].get("text_changed_since_search", 0) > 0


def test_category_resolution():
    from concept_search.adapters.openiti import resolve_categories

    assert list(resolve_categories()) == ["tafsir", "law", "sufi"]  # default: only the built-in three
    assert list(resolve_categories(["law"])) == ["law"]  # subset
    assert "hadith" in resolve_categories(["tafsir", "hadith"])  # preset by name
    new = resolve_categories(category_rules={"akhlaq": {"tags": ["_AKHLAQ"], "titles": ["الأخلاق"]}})
    assert list(new) == ["tafsir", "law", "sufi", "akhlaq"] and new["akhlaq"]["titles"] == ["الاخلاق"]
    narrow = resolve_categories(["law"], {"law": {"titles": ["فتاوى"], "narrow": True}})["law"]
    assert (
        narrow["narrow"]["titles"] == ["فتاوي"] and narrow["titles"]
    )  # built-in rule kept, new one required too
    replaced = resolve_categories(["law"], {"law": {"titles": ["فتاوى"]}})["law"]
    assert replaced["titles"] == ["فتاوي"] and replaced["narrow"] is None
    with pytest.raises(ValueError):
        resolve_categories(["poetry"])  # unknown name without rules


def test_folder_categories_filter(tmp_path, corpus):
    svc = Service(tmp_path / "home")
    r = run(svc, svc.start_selection("folder", opts={"path": str(corpus)}, categories=["law"]))
    assert r["n_docs"] == 1 and r["preview"][0]["title"] == "Kitab al-Wilaya"


def test_report_is_cached(tmp_path, corpus):
    svc = Service(tmp_path / "home")
    sid = run(svc, svc.start_selection("folder", opts={"path": str(corpus)}))["selection_id"]
    s = run(svc, svc.start_search(sid, "إيثار|~آثر|~استأثر"))
    r1 = svc.report(s["search_id"])
    assert not r1["cached"] and "Per 100 years" in r1["report"] and "per_10k" in r1["report"]
    r2 = svc.report(s["search_id"])
    assert r2["cached"] and r2["report"] == r1["report"]
    assert svc.report(s["search_id"], refresh=True)["cached"] is False


def test_network_builds(tmp_path):
    from concept_search.network import build_network

    passages = [{"text": "【الإيثار】 على النفس من الجود والكرم عند الصوفية"} for _ in range(12)]
    passages += [{"text": "【الإيثار】 في الطعام والجود عند الفقراء"} for _ in range(8)]
    vocab = {
        "n_tokens": 100000,
        "counts": {"الجود": 30, "الكرم": 20, "الصوفيه": 40, "الطعام": 50, "الفقراء": 30, "النفس": 500},
    }
    G, rows = build_network(passages, vocab, "إيثار", min_count=3, edge_min=3)
    assert "جود" in G and G.has_edge("إيثار", "جود") and rows[0]["log_likelihood"] > 0
