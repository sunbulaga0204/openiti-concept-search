"""OpenITI concept search: corpus selection, keyword and verb-form search, passages for LLM coding.

Notebook source in percent format: open in Jupyter/VS Code, or run cell by cell.
Copyright (c) 2026 Anggi Azzuhri. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE)."""

# %% [markdown]
# # OpenITI concept search
#
# Rule-based sampling of tafsīr, fiqh and Sufi works from the [OpenITI](https://openiti.org) corpus (1–1448 AH), keyword and verb-form search, and passage building for close reading and LLM-assisted semantic coding.
#
# **Run order:** Cells 0 → 7 once (they build and cache the corpus), then 8A → 8B for each search, then 9 → 10 for each set of passages you want coded.
#
# | Cell | Stage | Writes |
# |---|---|---|
# | 0 | Install packages | none |
# | 1 | Settings | `logs/config_*.json` |
# | 2 | Helpers | none |
# | 3 | Download OpenITI metadata (once) | `raw/metadata/` |
# | 4 | Candidate pool (genre by tag + title) | none |
# | 5 | Madhhab and affiliation per author | `selection/authors_all_candidates.json` |
# | 6 | Selection per 50-year bin | `selection/selection_*.json`, `selection/urls.json` |
# | 7 | Fetch texts, page counts, cited works | `raw/texts/*.txt` |
# | 8A | Keyword input and form discovery | `logs/variants_*.csv` |
# | 8B | Search | `findings/<run>/findings_*.json`, `summary.md`, `hits_table.csv` |
# | 9 | Passages for the LLM | `findings/<run>/passages_<name>/` |
# | 10 | Import LLM labels | `labelled_*.csv`, `summary_by_label.csv` |
#
# All files go to `ROOT` (Google Drive in Colab). `raw/` is never overwritten; every stage can be rerun and skips finished work.
#
# Licence: PolyForm Noncommercial 1.0.0 (see `LICENSE` in the repository). OpenITI texts keep their own licence and are downloaded, not distributed.

# %% [markdown]
# ## Cell 0: install packages
# Run once per Colab session.

# %%
# Cell 0: install
# !pip -q install nltk pyahocorasick requests pandas pyyaml tqdm

# %% [markdown]
# ## Cell 1: settings
# Everything you are likely to change is here.
#
# - **`RANGE_200`**: which death years to include. `None` = all; `"400-1200"` = one span; `[401, 801]` = separate 200-year blocks.
# - **Selection rules**: `PER_BIN`, `MAX_PER_MADHHAB`, `MAX_PER_AUTHOR`, `GENRE_QUOTA`, `MAGNUM_OVERRIDE`.
# - **`MUTAZILA`**: hand-made list of Muʿtazilī and Muʿtazilī-leaning authors (OpenITI author URIs). Check it before citing.
# - **Genre rules**: `GENRE_TAG` (OpenITI library tags) and `GENRE_TITLE` (whole words in normalised titles).
#
# Outside Colab, data goes to `./openiti_study_data` or to the folder in the `OPENITI_ROOT` environment variable.

# %%
# Cell 1: settings
import os, re, json, time, hashlib, unicodedata, datetime as dt, bisect

UTCNOW = lambda: dt.datetime.now(dt.timezone.utc)
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import requests, pandas as pd
from tqdm.auto import tqdm

try:  # pretty tables in Jupyter/Colab, plain print elsewhere
    from IPython.display import display
except ImportError:
    display = print

try:
    from google.colab import drive

    drive.mount('/content/drive')
    ROOT = Path('/content/drive/MyDrive/openiti_study')
except ImportError:
    ROOT = Path(os.environ.get('OPENITI_ROOT', './openiti_study_data'))

RAW, SEL, FIND, LOGS = ROOT / 'raw', ROOT / 'selection', ROOT / 'findings', ROOT / 'logs'
for p in (RAW / 'metadata', RAW / 'wikidata', RAW / 'texts', SEL, FIND, LOGS):
    p.mkdir(parents=True, exist_ok=True)

# ---- range ----
CURRENT_AH = 1448  # stop year; OpenITI uses 1450 as a placeholder for undated modern texts, those are excluded and logged
RANGE_200 = None  # None = all | "400-1200" = one span (401-1200 AH) | [401, 801] = separate 200-year blocks by start year
BIN_SELECT = 50  # selection bins (years)
BIN_REPORT = 100  # findings files (years)

# ---- selection rules ----
PER_BIN = 10
MAX_PER_MADHHAB = 3  # counted on the MAIN fiqh madhhab; Muʿtazila etc. are extra affiliations, not counted
UNKNOWN_IS_CAPPED = True  # treat 'unknown' madhhab as its own group under the same cap
MAX_PER_AUTHOR = 2  # 1st pick = magnum opus; a 2nd book only if the bin is still short
GENRE_QUOTA = {'sufi': 1, 'tafsir': 2, 'law': 2}  # filled first when available, then the rest by rank
MAGNUM_RULE = (
    'length'  # 'length' (longest relevant book) or 'versions' (most witnesses in OpenITI, then length)
)
MAGNUM_OVERRIDE = {}  # {'0450AbuHasanMawardi': '0450AbuHasanMawardi.AhkamSultaniyya'} manual choice wins
AUTHOR_RANK = 'corpus_presence'  # rank authors inside a bin by number of their books in OpenITI (all genres), then magnum length
SEED_NOTE = 'deterministic; no randomness used'

# ---- Muʿtazila (and Muʿtazilī-leaning) seed list. VERIFY before citing. Extend freely. ----
MUTAZILA = {
    '0220AbuJacfarIskafi': 'core',
    '0255Jahiz': 'core',
    '0319AbuQasimKacbi': 'core',
    '0384AbuHasanRummani': 'core',
    '0415QadiCabdJabbar': 'core',
    '0436IbnCaliBasri': 'core',  # Abū al-Ḥusayn al-Baṣrī
    '0436HusaynSaymari': 'core',  # Ḥanafī-Muʿtazilī jurist
    '0494HakimJushami': 'core',
    '0538JarAllahZamakhshari': 'core',
    '0656IbnAbiHadid': 'core',
    '0436SharifMurtada': 'leaning',  # Imāmī, Muʿtazilī-type kalām
    '0246QasimRassi': 'leaning',  # Zaydī
    '0298HadiIlaHaqqYahya': 'leaning',  # Zaydī
}

# ---- genre: tag patterns + title patterns (normalised Arabic) ----
GENRE_TAG = {
    'tafsir': r'_TAFSIR|_QURAN|علوم القرآن|التفاسير|quran-tafsir|مصادر التفسير|التفسير وعلوم|التفسير بالمأثور',
    'law': r'_FIQH|GAL@fiqh|فقه|القواعد الفقهية|السياسة الشرعية|القضاء',
    'sufi': r'GAL@sufism|_TASAWWUF|التصوف|الرقائق|_ZUHD|الزهد',  # zuhd/raqāʾiq kept as proto-Sufi; ethics (akhlāq/sulūk) excluded
}
GENRE_TAG_BLOCK = r'الغريب والمعاجم|لغة الفقه|_MACAJIM|_GHARIB|المعاجم'  # lexica tagged _FIQH: law only if the title says so
# whole words (a leading و/ب/ل/ال is allowed) or whole phrases, on normalised titles
GENRE_TITLE = {
    'tafsir': [
        'تفسير',
        'تاويل',
        'التنزيل',
        'معاني القران',
        'احكام القران',
        'اعراب القران',
        'جامع البيان',
        'الكشاف',
        'مفاتيح الغيب',
        'البحر المحيط',
    ],
    'law': [
        'فقه',
        'فتاوي',
        'فتوي',
        'نوازل',
        'احكام',
        'الفرائض',
        'مناسك',
        'القضاء',
        'الحسبه',
        'السياسه الشرعيه',
        'الخراج',
        'الاموال',
        'المدونه',
        'الام',
        'اصول',
    ],
    'sufi': [
        'تصوف',
        'الصوفيه',
        'السالك',
        'السالكين',
        'المريد',
        'المريدين',
        'الطريقه',
        'المقامات',
        'احياء علوم الدين',
        'قوت القلوب',
        'الرساله القشيريه',
        'الاولياء',
        'كرامات',
        'الزهد',
        'الرقائق',
        'المحبه',
        'الحكم العطائيه',
        'اللمع في التصوف',
        'التعرف لمذهب',
        'الرعايه لحقوق',
        'منازل السائرين',
        'عوارف المعارف',
        'الفتوحات المكيه',
        'فصوص الحكم',
    ],
}
GENRE_EXCLUDE = ['تفسير الاحلام', 'تفسير احلام', 'تعبير الرؤيا', 'الرؤيا']
GENRE_TITLE_EXCLUDE = {'law': ['فقه اللغه']}


def title_has(title_norm, terms):
    t = ' ' + ' '.join(re.sub(r'^(?:و|ب|ل)?(?:ال)?', '', w) + ' ' + w for w in title_norm.split()) + ' '
    full = ' ' + title_norm + ' '
    for x in terms:
        if ' ' in x:
            if ' ' + x + ' ' in full:
                return True
        elif ' ' + x + ' ' in t or ' ' + re.sub(r'^ال', '', x) + ' ' in t:
            return True
    return False


# ---- keyword search ----
SNIPPET_PARA_MAX = 90  # whole paragraph if ≤ this many words, else ±WINDOW words
WINDOW = 45
LOCATIONS_ONLY_ABOVE = 100  # per book per keyword: more hits than this → locations only, no text
CITED_TOP_N = 25

# ---- network ----
META_BASE = 'https://raw.githubusercontent.com/OpenITI/kitab-metadata-automation/master/output/'
META_FILES = {
    'versions_csv': 'OpenITI_Github_clone_metadata_light.csv',  # in sync with GitHub master (has raw text URLs)
    'authors_json': 'OpenITI_Github_clone_all_author_meta.json',
    'books_json': 'OpenITI_Github_clone_all_book_meta.json',
    'complete_yml': 'OpenITI_Github_clone_metadata_complete.yml',  # author YAML (EI2 comment, places, teachers)
    'relations': 'OpenITI_Github_clone_book_relations.json',
}
UA = {
    'User-Agent': 'openiti-concept-search/1.0 (academic research; https://github.com/sunbulaga0204/openiti-concept-search)'
}
WORKERS = 8

run_cfg = {
    k: v
    for k, v in globals().items()
    if k.isupper() and isinstance(v, (int, float, str, list, dict, tuple, type(None)))
}
(LOGS / f'config_{UTCNOW():%Y%m%d_%H%M%S}.json').write_text(
    json.dumps(run_cfg, ensure_ascii=False, indent=1, default=str)
)
print('ROOT =', ROOT)

# %% [markdown]
# ## Cell 2: helpers
# Arabic normalisation (diacritics and tatwīl removed; أ إ آ ٱ → ا; ى → ي; ة → ه), bin labels, the range filter and file hashing. Nothing to change here.

# %%
# Cell 2: helpers
DIAC = re.compile(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]')
NON_AR = re.compile(r'[^ء-ي]')


def norm(s):
    s = DIAC.sub('', s or '')
    s = re.sub('[أإآٱ]', 'ا', s)
    return s.replace('ى', 'ي').replace('ة', 'ه')


def norm_tok(t):
    return NON_AR.sub('', norm(t))


def ascii_fold(s):
    return unicodedata.normalize('NFKD', s or '').encode('ascii', 'ignore').decode().lower()


def bin_of(year, size):
    start = (int(year) - 1) // size * size + 1
    return start, start + size - 1


def bin_label(year, size):
    a, b = bin_of(year, size)
    return f'{a:04d}-{b:04d}'


def range_blocks():
    """Return None (whole range) or a list of (first_year, last_year) tuples.

    RANGE_200 forms:
      None                      whole range
      "400-1200" or (400, 1200) one continuous span; ends are multiples of 200 -> 401-1200 AH
      401 or [1, 401]           START year(s) of separate 200-year blocks (1, 201, 401, ...)
    """
    r = RANGE_200
    if r in (None, '', [], ()):
        return None
    if isinstance(r, str):
        parts = [int(x) for x in re.split(r'\s*[-\u2013:]\s*', r.strip())]
        r = tuple(parts) if len(parts) == 2 else parts[0]
    if isinstance(r, tuple) and len(r) == 2:
        lo, hi = int(r[0]), int(r[1])
        lo = lo + 1 if lo % 200 == 0 else lo
        assert (
            (lo - 1) % 200 == 0 and hi % 200 == 0 and lo <= hi
        ), f'span {r} must start/end on multiples of 200, e.g. "400-1200" or "0-600"'
        return [(lo, hi)]
    starts = [r] if isinstance(r, (int, float)) else list(r)
    out = []
    for st in map(int, starts):
        assert (st - 1) % 200 == 0, f'block start {st} must be 1 + 200k (1, 201, 401, 601, ...)'
        out.append((st, st + 199))
    return out


def in_range(year):
    """True if an author's death year falls inside CURRENT_AH and RANGE_200."""
    if year < 1 or year > CURRENT_AH:
        return False
    blocks = range_blocks()
    return True if blocks is None else any(a <= year <= b for a, b in blocks)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# %% [markdown]
# ## Cell 3: download OpenITI metadata
# One compiled metadata release replaces reading thousands of YAML files. Downloaded once, hashed, and kept unchanged (`raw/metadata/manifest.json`), so every later run uses the same corpus state. Delete that folder to take a newer snapshot.


# %%
# Cell 3: metadata
def fetch(url, dest, tries=4):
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


manifest = RAW / 'metadata' / 'manifest.json'
if not manifest.exists():
    info = {'fetched_at': UTCNOW().isoformat(), 'files': {}}
    for k, fn in META_FILES.items():
        dest = RAW / 'metadata' / fn
        ok = fetch(META_BASE + fn, dest)
        assert ok, f'could not download {fn}'
        info['files'][k] = {
            'file': fn,
            'url': META_BASE + fn,
            'sha256': sha(dest),
            'bytes': dest.stat().st_size,
        }
    manifest.write_text(json.dumps(info, indent=1))
info = json.loads(manifest.read_text())
print(
    'metadata snapshot from',
    info['fetched_at'],
    '|',
    {k: v['bytes'] // 1024 for k, v in info['files'].items()},
    'KB',
)

V = pd.read_csv(RAW / 'metadata' / META_FILES['versions_csv'], sep='\t', low_memory=False)
AUTH = json.loads((RAW / 'metadata' / META_FILES['authors_json']).read_text())
BOOKS = json.loads((RAW / 'metadata' / META_FILES['books_json']).read_text())
RELS = json.loads((RAW / 'metadata' / META_FILES['relations']).read_text())

# author YAML records from the compiled file
PLACEHOLDER = re.compile(
    r'URIs from Althurayya|Fulān|YEAR-MON-DA|a free running comment|AUTH_URI from OpenITI|src@id|permalink'
)


def parse_author_yaml(path):
    out, cur, key = {}, None, None
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('##RECORD'):
                cur, key = None, None
                continue
            m = re.match(r'^\d\d#AUTH#([A-Z#]+?)#*:\s?(.*)$', line.rstrip('\n'))
            if m:
                field = re.sub('#+', '_', m.group(1).strip('#'))
                if field == 'URI':
                    uri = m.group(2).strip()
                    cur = out.setdefault(uri, {}) if uri not in out else None  # first record wins
                    key = None
                    continue
                if cur is not None:
                    key = field
                    cur[key] = m.group(2).strip()
                continue
            if re.match(r'^\d\d#', line):
                key = None
                continue
            if cur is not None and key and line.startswith('    '):
                cur[key] += ' ' + line.strip()
    for rec in out.values():
        for k in list(rec):
            if PLACEHOLDER.search(rec[k]) or not rec[k]:
                rec[k] = ''
    return out


AYML = parse_author_yaml(RAW / 'metadata' / META_FILES['complete_yml'])
print('versions', len(V), '| authors', len(AUTH), '| author YAML records', len(AYML))

# %% [markdown]
# ## Cell 4: candidate pool
# Arabic primary versions only; uncorrected OCR and texts dated after `CURRENT_AH` (OpenITI's placeholder 1450) are excluded and counted. A book enters a genre if its library tags **or** its title match. `*_src` columns record which.

# %%
# Cell 4: candidate pool
v = V.rename(columns={'versionUri': 'version_uri'}).copy()
v['author_uri'] = v['book'].str.split('.').str[0]
v['date'] = pd.to_numeric(v['date'], errors='coerce').fillna(0).astype(int)
log_ex = Counter()
base = v[(v.status == 'pri')]
log_ex['not_arabic'] = int((base.language != 'ara').sum())
base = base[base.language == 'ara']
log_ex['uncorrected_ocr'] = int(base.uncorrected_OCR.astype(str).str.lower().eq('true').sum())
base = base[~base.uncorrected_OCR.astype(str).str.lower().eq('true')]
log_ex['after_current_ah_or_placeholder'] = int((base.date > CURRENT_AH).sum())
base = base[(base.date >= 1) & (base.date <= CURRENT_AH)]

tags = base.tags.fillna('')
titles = base.title_ar.fillna('').map(lambda t: ' '.join(norm_tok(w) for w in norm(t).split() if norm_tok(w)))
excluded_title = titles.map(lambda t: title_has(t, GENRE_EXCLUDE))
lexicon = tags.str.contains(GENRE_TAG_BLOCK)
for g in GENRE_TAG:
    by_tag = tags.str.contains(GENRE_TAG[g]) & ~tags.str.contains(r'أحلام')
    if g == 'law':
        by_tag &= ~lexicon
    by_title = titles.map(lambda t: title_has(t, GENRE_TITLE[g])) & ~excluded_title
    if g in GENRE_TITLE_EXCLUDE:
        bad = titles.map(lambda t: title_has(t, GENRE_TITLE_EXCLUDE[g]))
        by_title &= ~bad
        by_tag &= ~bad
    base[g] = by_tag | by_title
    base[g + '_src'] = (
        by_tag.map({True: 'tag', False: ''}) + by_title.map({True: '+title', False: ''})
    ).str.strip('+')
pool = base[base[list(GENRE_TAG)].any(axis=1)].copy()
pool = pool[pool.date.map(in_range)]
pool['genres'] = pool.apply(lambda r: [g for g in GENRE_TAG if r[g]], axis=1)
nver = v.groupby('book').size()
pool['n_versions'] = pool.book.map(nver).fillna(1).astype(int)
corpus_presence = v[v.status == 'pri'].groupby('author_uri').size()
pool['author_corpus_books'] = pool.author_uri.map(corpus_presence).fillna(1).astype(int)
pool['bin50'] = pool.date.map(lambda y: bin_label(y, BIN_SELECT))
print('excluded:', dict(log_ex))
print(
    'pool books:',
    len(pool),
    '| authors:',
    pool.author_uri.nunique(),
    '| by genre:',
    {g: int(pool[g].sum()) for g in GENRE_TAG},
)

# %% [markdown]
# ## Cell 5: madhhab and affiliation
# Evidence order per author: **Wikidata** (religion / movement / school statements) → **EI2 note** in the OpenITI author record → **OpenITI library tags** → `unknown`. Each author gets `madhhab_source` and `madhhab_confidence`. Muʿtazilī and other affiliations are kept **beside** the fiqh school, not instead of it.
#
# Wikidata answers are cached in `raw/wikidata/`; if a batch fails, rerun the cell.

# %%
# Cell 5: madhhab and affiliation
MADH_PATTERNS = [  # order matters; checked on ascii-folded labels/comments
    ('Shafii', r'shafi.?i'),
    ('Hanafi', r'hanafi|hanafite'),
    ('Maliki', r'maliki|malikite'),
    ('Hanbali', r'hanbali|hanbalite'),
    ('Zahiri', r'zahiri|zahirite'),
    ('Zaydi', r'zaydi|zaydite'),
    ('Ibadi', r'ibadi|ibadite'),
    ('Ismaili', r'isma.?il(?:i|ism)'),
    (
        'Imami',
        r'twelver|imami|ja.?fari\b|\busuli\b|akhbari',
    ),  # strict forms only: avoids names like ʿAbd al-Malik, Zayd, al-Ẓāhir
]
AFFIL_PATTERNS = [
    ('Mutazila', r'mu.?tazil'),
    ('Ashari', r'ash.?ar'),
    ('Maturidi', r'maturid'),
    ('Sufi', r'\bsufi'),
]
TAG_MADH = [
    ('Shafii', r'شافعي'),
    ('Hanafi', r'حنفي'),
    ('Maliki', r'مالكي'),
    ('Hanbali', r'حنبلي'),
    ('Zahiri', r'ظاهري'),
    ('Zaydi', r'Zaydiyya@|_ZAYDIYYA'),
    ('Ibadi', r'ShamIbadiyya@'),
    (
        'Imami',
        r'Shia@فقه الشيعة|Shia@أصول الفقه عند الشيعة|Shia@من مصادر العقائد عند الشيعة|GAL@imamis|_SHICI',
    ),
]
# Shia@ library categories are reading lists (al-Zamakhsharī's Kashshāf sits in 'تفسير عند الشيعة'): only fiqh/ʿaqīda lists count


def scan(text, patterns):
    t = ascii_fold(text)
    return [name for name, p in patterns if re.search(p, t)]


authors = sorted(pool.author_uri.unique())
qid = {}
for a in authors:
    ext = AUTH.get(a, {}).get('external_id', '') + ',' + AYML.get(a, {}).get('EXTID', '')
    m = re.search(r'wikidata@(Q\d+)', ext)
    if m:
        qid[a] = m.group(1)
print(f'authors with Wikidata id: {len(qid)}/{len(authors)}')

# --- Wikidata (cached per batch) ---
SPARQL = 'https://query.wikidata.org/sparql'


def wd_batch(qids):
    vals = ' '.join('wd:' + q for q in qids)
    q = f'''SELECT ?item ?p ?valLabel WHERE {{ VALUES ?item {{ {vals} }} VALUES ?p {{ wdt:P140 wdt:P135 wdt:P1142 }}
            ?item ?p ?val . SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }} }}'''
    for i in range(4):
        try:
            r = requests.get(SPARQL, params={'query': q, 'format': 'json'}, headers=UA, timeout=90)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                time.sleep(10 * (i + 1))
                continue
        except requests.RequestException:
            pass
        time.sleep(3 * (i + 1))
    return None


wd_labels = defaultdict(list)
qlist = sorted(set(qid.values()))
for i in tqdm(range(0, len(qlist), 150), desc='wikidata'):
    f = RAW / 'wikidata' / f'batch_{i:05d}.json'
    if not f.exists():
        res = wd_batch(qlist[i : i + 150])
        if res is None:
            print('Wikidata batch failed, will retry on rerun:', i)
            continue
        f.write_text(json.dumps(res, ensure_ascii=False))
        time.sleep(1)
    for b in json.loads(f.read_text())['results']['bindings']:
        wd_labels[b['item']['value'].rsplit('/', 1)[1]].append(b['valLabel']['value'])

# --- tag evidence aggregated over the author's books (all genres) ---
tag_votes = defaultdict(Counter)
for a, t in v[v.status == 'pri'][['author_uri', 'tags']].fillna('').itertuples(index=False):
    for name, p in TAG_MADH:
        if re.search(p, t):
            tag_votes[a][name] += 1

AUTHOR_INFO = {}
for a in authors:
    labels = wd_labels.get(qid.get(a, ''), [])
    wd_m = [m for m in scan(' | '.join(labels), MADH_PATTERNS)]
    comment = AYML.get(a, {}).get('COMMENT', '')
    ei_m = scan(comment, MADH_PATTERNS)
    tv = tag_votes.get(a, Counter())
    if wd_m:
        main, src, conf = (
            wd_m[0],
            'wikidata',
            'high' if len(set(wd_m)) == 1 else 'medium (several schools on Wikidata)',
        )
    elif ei_m:  # EI2 line in the author YAML: author-level, scholarly
        main, src, conf = ei_m[0], 'author_yaml_comment(EI2)', 'medium'
        if tv and tv.most_common(1)[0][0] != main:
            conf += f' (tags suggest {tv.most_common(1)[0][0]})'
    elif tv:  # library tags: describe the book's subject/collection, weakest evidence
        main, src = tv.most_common(1)[0][0], 'openiti_tags'
        conf = 'medium' if len(tv) == 1 else f'low (tags mixed: {dict(tv)})'
    else:
        main, src, conf = 'unknown', 'none', ''
    affil = sorted(set(scan(' | '.join(labels), AFFIL_PATTERNS) + scan(comment, AFFIL_PATTERNS)))
    if a in MUTAZILA and 'Mutazila' not in affil:
        affil.append('Mutazila' if MUTAZILA[a] == 'core' else 'Mutazila-leaning')
    meta, y = AUTH.get(a, {}), AYML.get(a, {})
    other = sorted(
        re.sub(r'\s*¶\s*', ' ', (BOOKS.get(b, {}).get('title_ar') or [''])[0] or b.split('.')[1])
        for b in meta.get('books', [])
    )
    AUTHOR_INFO[a] = {
        'author_uri': a,
        'name_ar': (meta.get('author_ar') or [''])[0],
        'shuhra_lat': y.get('SHUHRA_AR') or meta.get('shuhra') or meta.get('author_name_from_uri', ''),
        'ism_nasab_nisba': ' '.join(filter(None, [y.get('ISM_AR'), y.get('NASAB_AR'), y.get('NISBA_AR')])),
        'died_AH': y.get('DIED_AH') or meta.get('date', ''),
        'born_AH': y.get('BORN_AH', ''),
        'places': {
            'born': y.get('BORN', ''),
            'died': y.get('DIED', ''),
            'resided': y.get('RESIDED', ''),
            'visited': y.get('VISITED', ''),
        },
        'teachers_openiti': y.get('TEACHERS', ''),
        'students_openiti': y.get('STUDENTS', ''),
        'madhhab': main,
        'madhhab_source': src,
        'madhhab_confidence': conf,
        'madhhab_evidence': {'wikidata': labels, 'tags': dict(tv), 'comment_hits': ei_m},
        'affiliations': affil,
        'wikidata': qid.get(a, ''),
        'ei2_note': comment[:400],
        'works_in_openiti_count': len(other),
        'works_in_openiti_sample': other[:15],
    }
mc = Counter(x['madhhab'] for x in AUTHOR_INFO.values())
ms = Counter(x['madhhab_source'] for x in AUTHOR_INFO.values())
print('madhhab:', dict(mc))
print('source:', dict(ms))
print(
    'Muʿtazila-tagged authors in pool:',
    [a for a, x in AUTHOR_INFO.items() if any(s.startswith('Mutazila') for s in x['affiliations'])],
)
(SEL / 'authors_all_candidates.json').write_text(json.dumps(AUTHOR_INFO, ensure_ascii=False, indent=1))

# %% [markdown]
# ## Cell 6: selection
# Per 50-year bin: genre quotas first, then authors ranked by their presence in OpenITI; one book per author (the longest relevant one, unless `MAGNUM_OVERRIDE` says otherwise); a second book only if the bin is still short; at most `MAX_PER_MADHHAB` per main school. Every choice carries a `selection_reason`; bins that cannot be filled say why in `shortfall`.

# %%
# Cell 6: selection
pool['madhhab'] = pool.author_uri.map(lambda a: AUTHOR_INFO[a]['madhhab'])


def author_books(g):
    """per author: list of relevant books, magnum opus first."""
    out = {}
    for a, gg in g.groupby('author_uri'):
        key = ['tok_length'] if MAGNUM_RULE == 'length' else ['n_versions', 'tok_length']
        gg = gg.sort_values(key, ascending=False)
        if a in MAGNUM_OVERRIDE and MAGNUM_OVERRIDE[a] in set(gg.book):
            gg = pd.concat([gg[gg.book == MAGNUM_OVERRIDE[a]], gg[gg.book != MAGNUM_OVERRIDE[a]]])
        out[a] = gg.to_dict('records')
    return out


def select_bin(g):
    ab = author_books(g)
    order = sorted(ab, key=lambda a: (-ab[a][0]['author_corpus_books'], -ab[a][0]['tok_length'], a))
    chosen, madh, per_auth, why = [], Counter(), Counter(), []

    def can(rec):
        m = rec['madhhab']
        if per_auth[rec['author_uri']] >= MAX_PER_AUTHOR:
            return False
        if (m != 'unknown' or UNKNOWN_IS_CAPPED) and madh[m] >= MAX_PER_MADHHAB:
            return False
        return rec['book'] not in {c['book'] for c in chosen}

    def take(rec, reason):
        chosen.append({**rec, 'selection_reason': reason})
        madh[rec['madhhab']] += 1
        per_auth[rec['author_uri']] += 1

    # pass 1: genre quotas, magnum opus only
    for gen, q in GENRE_QUOTA.items():
        have = sum(gen in c['genres'] for c in chosen)
        for a in order:
            if have >= q or len(chosen) >= PER_BIN:
                break
            rec = ab[a][0]
            if gen in rec['genres'] and per_auth[a] == 0 and can(rec):
                take(rec, f'quota:{gen}; magnum_opus')
                have += 1
    # pass 2: magnum opus of remaining authors, by rank
    for a in order:
        if len(chosen) >= PER_BIN:
            break
        if per_auth[a] == 0 and can(ab[a][0]):
            take(ab[a][0], 'rank; magnum_opus')
    # pass 3: second book per author if still short
    for a in order:
        if len(chosen) >= PER_BIN:
            break
        for rec in ab[a][1:]:
            if len(chosen) >= PER_BIN:
                break
            if can(rec):
                take(rec, 'second_book_fill')
    if len(chosen) < PER_BIN:
        why.append(
            f'only {len(chosen)} eligible under caps (candidates={len(g)}, authors={len(ab)}, madhhab caps={dict(madh)})'
        )
    return chosen, why


def book_entry(r):
    return {
        'version_uri': r['version_uri'],
        'book_uri': r['book'],
        'title_ar': r['title_ar'],
        'title_lat': r['title_lat'],
        'genres': r['genres'],
        'genre_source': {g: r[g + '_src'] for g in r['genres']},
        'died_AH': int(r['date']),
        'tok_length': int(r['tok_length']),
        'pages': None,
        'volumes': None,
        'n_versions_in_openiti': int(r['n_versions']),
        'edition': r.get('ed_info') if isinstance(r.get('ed_info'), str) else '',
        'selection_reason': r['selection_reason'],
        'url_raw': r['url'],
        'url_book_yml': r['url'].rsplit('/', 1)[0] + '/' + r['book'] + '.yml',
        'author_uri': r['author_uri'],
        'madhhab': r['madhhab'],
        'affiliations': AUTHOR_INFO[r['author_uri']]['affiliations'],
        'relations_openiti': RELS.get(r['book'], []),
    }


all_urls, sel_summary = [], []
for b50, g in sorted(pool.groupby('bin50')):
    chosen, why = select_bin(g)
    books = [book_entry(r) for r in chosen]
    auths = {r['author_uri']: AUTHOR_INFO[r['author_uri']] for r in chosen}
    out = {
        'bin': b50,
        'rules': {
            'per_bin': PER_BIN,
            'max_per_madhhab': MAX_PER_MADHHAB,
            'max_per_author': MAX_PER_AUTHOR,
            'genre_quota': GENRE_QUOTA,
            'magnum_rule': MAGNUM_RULE,
            'author_rank': AUTHOR_RANK,
        },
        'n_candidates': len(g),
        'n_selected': len(books),
        'shortfall': why,
        'books': books,
        'authors': auths,
    }
    (SEL / f'selection_{b50}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    all_urls += [{'bin': b50, 'version_uri': x['version_uri'], 'url_raw': x['url_raw']} for x in books]
    sel_summary.append(
        {
            'bin': b50,
            'candidates': len(g),
            'selected': len(books),
            'madhhab': dict(Counter(x['madhhab'] for x in books)),
            'genres': dict(Counter(gg for x in books for gg in x['genres'])),
        }
    )
(SEL / 'urls.json').write_text(json.dumps(all_urls, ensure_ascii=False, indent=1))
display(pd.DataFrame(sel_summary)) if 'display' in globals() else print(pd.DataFrame(sel_summary).to_string())
print('total selected:', len(all_urls))

# %% [markdown]
# ## Cell 7: fetch texts
# Downloads each selected text once into `raw/texts/` (about 1.9 GB for the full range), records page and volume counts from `PageV..P..` markers, hashes the text, and lists OpenITI titles the text appears to cite (`cited_works`, cue-word based: a lead, not proof). Rerun the cell if some books fail.
#
# Peak memory is about 2.5 GB for the largest texts; free Colab is enough.

# %%
# Cell 7: fetch texts
MARK = re.compile(r'PageV(\d+)P(\d+)|ms(\d+)')
LAYOUT = re.compile(r'[|%~¶#]+')


def parse_text(raw):
    """Return tokens (surface), norm tokens, per-token line/para/heading, page markers, headings."""
    body = raw.split('#META#Header#End#', 1)[-1]
    toks, ntoks, tline, tpara, thead = [], [], [], [], []
    pages, mss, heads, stack = [], [], [], []
    line_in_page, lip_of_line = 0, {}
    para = -1
    for ln, line in enumerate(body.split('\n')):
        s = line.rstrip()
        if not s:
            continue
        line_in_page += 1
        lip_of_line[ln] = line_in_page
        m = re.match(r'^###\s*(\|+)\s*(.*)$', s)
        if m:
            lvl = len(m.group(1))
            stack = stack[: lvl - 1] + [m.group(2).strip()]
            heads.append(' > '.join(stack))
            para += 1
            s = ''
        elif s.startswith('# '):
            para += 1
            s = s[2:]
        elif s.startswith('~~'):
            s = s[2:]
        else:
            if s.startswith('#'):
                s = s.lstrip('#|').strip()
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
        'toks': toks,
        'ntoks': ntoks,
        'line': tline,
        'para': tpara,
        'head': thead,
        'pages': pages,
        'ms': mss,
        'heads': heads,
        'lip': lip_of_line,
    }


def page_at(P, i):
    """page marker closes its page: token i lies on the first marker at or after it."""
    ends = [p[0] for p in P['pages']]
    k = bisect.bisect_right(ends, i)
    if k < len(P['pages']):
        return P['pages'][k][1], P['pages'][k][2]
    return (P['pages'][-1][1], P['pages'][-1][2] + 1) if P['pages'] else (None, None)


def ms_at(P, i):
    ends = [m[0] for m in P['ms']]
    k = bisect.bisect_right(ends, i)
    return P['ms'][k][1] if k < len(P['ms']) else None


def text_path(vuri):
    return RAW / 'texts' / f'{vuri}.txt'


def get_text(entry):
    p = text_path(entry['version_uri'])
    if p.exists():
        return p.read_text(encoding='utf-8')
    url = entry['url_raw']
    cands = [url] + [
        re.sub(r'\.(mARkdown|completed|inProgress)$', '', url) + e
        for e in ('', '.mARkdown', '.completed', '.inProgress')
    ]
    for u in dict.fromkeys(cands):
        if fetch(u, p):
            return p.read_text(encoding='utf-8')
    return None


# cited-works automaton over OpenITI titles (≥2 words), anachronism-filtered later
import ahocorasick

title_rows = v[v.status == 'pri'][['book', 'author_uri', 'date', 'title_ar']].dropna()
TITLES = defaultdict(list)
for b, a, d, t in title_rows.itertuples(index=False):
    nt = ' '.join(norm_tok(w) for w in re.sub(r'^كتاب\s+', '', norm(t)).split() if norm_tok(w))
    if len(nt.split()) >= 2 and len(nt) >= 7:
        TITLES[nt].append((b, a, int(d)))
AC = ahocorasick.Automaton()
for nt in TITLES:
    AC.add_word(' ' + nt + ' ', nt)
AC.make_automaton()
STRONG_CUES = {'كتاب', 'كتابه', 'كتابي', 'كتابنا', 'كتابها', 'كتب', 'صاحب', 'مصنف', 'تصنيف'}
WEAK_CUES = {'في', 'ذكره', 'ذكر', 'نقله', 'نقل', 'وفي'}  # accepted only for titles of ≥3 words


def cited_works(P, author_uri, died):
    s = ' ' + ' '.join(P['ntoks']) + ' '
    starts = []  # map char offset → token idx via cumulative lengths
    off = 1
    for t in P['ntoks']:
        starts.append(off)
        off += len(t) + 1
    hits = Counter()
    for end, nt in AC.iter(s):
        st = end - len(nt) - 1
        ti = bisect.bisect_left(starts, st + 1)
        prev = P['ntoks'][ti - 1] if ti > 0 else ''
        if prev in STRONG_CUES or (prev in WEAK_CUES and nt.count(' ') >= 2):
            hits[nt] += 1
    out = []
    for nt, c in hits.most_common():
        cands = [(b, a, d) for b, a, d in TITLES[nt] if d <= died]
        if not cands:
            continue
        out.append(
            {
                'title_norm': nt,
                'mentions': c,
                'self': any(a == author_uri for _, a, _ in cands),
                'openiti_candidates': [b for b, _, _ in cands][:5],
                'ambiguous': len({a for _, a, _ in cands}) > 1,
            }
        )
        if len(out) >= CITED_TOP_N:
            break
    return out


def process_fetch(sel_file):
    d = json.loads(sel_file.read_text())
    changed = False
    for e in d['books']:
        if 'text_sha256' in e and 'cited_works' in d['authors'].get(e['author_uri'], {}):
            continue
        raw = get_text(e)
        if raw is None:
            e['fetch_error'] = 'not found at any URL variant'
            changed = True
            continue
        P = parse_text(raw)
        e['pages'] = len(P['pages']) or None
        e['volumes'] = len({p[1] for p in P['pages']}) or None
        if not P['pages']:
            e['note'] = (
                'no page markers in this text: locations fall back to milestone (ms, every 300 words) and file line'
            )
        e['n_headings'] = len(P['heads'])
        e['text_sha256'] = hashlib.sha256(raw.encode()).hexdigest()
        e['cited_works'] = cited_works(P, e['author_uri'], e['died_AH'])
        au = d['authors'][e['author_uri']]
        au.setdefault('cited_works', {})[e['book_uri']] = e['cited_works'][:10]
        changed = True
    if changed:
        sel_file.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    return sel_file.name, sum(1 for e in d['books'] if 'text_sha256' in e), len(d['books'])


sel_files = sorted(SEL.glob('selection_*.json'))
sel_files = [f for f in sel_files if in_range(int(f.stem.split('_')[1].split('-')[0]))]
with ThreadPoolExecutor(4) as ex:
    for name, ok, n in tqdm(ex.map(process_fetch, sel_files), total=len(sel_files), desc='fetch+parse'):
        if ok < n:
            print(name, f'{ok}/{n} fetched (rerun to retry)')
print('cached texts:', len(list((RAW / 'texts').glob('*.txt'))))

# %% [markdown]
# ## Keyword search
# **Input format for Cell 8A** (comma separates keywords):
#
# | You type | Meaning |
# |---|---|
# | `إيثار` | the word, with clitics (و ف ب ل ك ال + suffixes) |
# | `ولاية\|والي` | alternative forms of one keyword |
# | `أهل الحل والعقد` | a phrase (words in order, clitics allowed on each) |
# | `إيثار\|~آثر\|~استأثر` | `~` marks a verb (perfect, 3rd sg. masc.): its **imperfect** and **participle** forms are searched too |
#
# Cell 8A lists every form found, with its type (`exact`, `clitic`, `imperfect`, `participle`, `root`) and count.
#
# **Check the verb forms.** Without vowels, one spelling can belong to two verbs: يؤثر is *yuʾthiru* (Form IV, to prefer) and *yuʾaththiru* (Form II, to affect); مؤثر is likewise *muʾthir* or *muʾaththir*. In the 401–600 AH test, يؤثر was the most frequent form. Keep such forms for Cell 9 and let the passage reading or the LLM coding separate the senses, or exclude them here. Put wrong forms in `EXCLUDE_FORMS` at the top of Cell 8B before running it. `root` matches use the ISRI stemmer and are the noisiest.

# %% [markdown]
# ## Cell 8A: keywords and form discovery

# %%
# Cell 8A: keywords and form discovery
from nltk.stem.isri import ISRIStemmer

ISRI = ISRIStemmer()
_root_cache = {}


def root(t):
    if t not in _root_cache:
        _root_cache[t] = ISRI.stem(t) if len(t) >= 3 else t
    return _root_cache[t]


KEYWORDS_RAW = input('Keywords (comma-separated; variants with |): ').strip()
USE_ROOT = True  # also propose same-root forms (noisy; review below)
PRE = r'(?:و|ف)?(?:ب|ل|ك|س)?(?:ال|لل)?'
SUF = r'(?:ها|هم|هما|هن|كم|كما|كن|نا|ني|ات|ون|ين|ان|تان|تين|ه|ك|ي)?'
# ---- verbs: imperfect and participles (mark a verb with ~ in the keyword input, e.g. إيثار|~آثر|~استأثر) ----
VPRE = r'(?:و|ف)?(?:ل|س)?'  # wa-/fa- + lām al-amr or sa- (future)
IMPF = r'(?:ي|ت|ن|ا)'  # person prefixes of the imperfect
VSUF = r'(?:ون|ين|ان|وا|ن|ا)?(?:ه|ها|هم|هما|هن|كم|ك|ني|نا)?'  # number/gender endings + object pronoun
HZ = str.maketrans({'ؤ': 'ا', 'ئ': 'ا', 'ء': 'ا'})  # hamza on any seat = alif (verb matching only)


def hz(t):
    return t.translate(HZ)


def verb_patterns(stem):
    """stem = perfect, 3rd sg. masc. Builds imperfect and participle patterns."""
    s = hz(stem)
    imp = {s}  # Forms II, III, V, VI and hamzated IV (آثر → يؤثر)
    if s.startswith('ا') and len(s) >= 4:
        imp.add(s[1:])  # Forms IV, VII, VIII, X drop the alif (استأثر → يستأثر)
    alt = '|'.join(map(re.escape, sorted(imp, key=len, reverse=True)))
    pats = {
        'imperfect': re.compile(rf'^{VPRE}{IMPF}(?:{alt}){VSUF}$'),
        'participle': [re.compile(rf'^{PRE}م(?:{alt}){SUF}$')],
    }  # مُفعِل / مُفعَل, مستفعِل
    if len(s) == 3 and not s.startswith('ا'):  # Form I: فاعل and مفعول
        f, a, l = s
        pats['participle'].append(
            re.compile(rf'^{PRE}(?:{re.escape(f + "ا" + a + l)}|{re.escape("م" + f + a + "و" + l)}){SUF}$')
        )
    return pats


def build_kw(spec):
    if ' ' in spec.strip():
        return {
            'spec': spec,
            'forms': [],
            'phrase': [norm_tok(w) for w in spec.split()],
            'pats': [],
            'verbs': [],
            'roots': set(),
        }
    parts = [x.strip() for x in spec.split('|') if x.strip()]
    verbs = [norm_tok(x[1:]) for x in parts if x.startswith('~') and norm_tok(x[1:])]
    forms = [norm_tok(x.lstrip('~')) for x in parts if norm_tok(x.lstrip('~'))]
    pats = []
    for f in forms:
        stem = f[2:] if f.startswith('ال') and len(f) > 4 else f
        alts = [re.escape(stem)] + ([re.escape(stem[:-1] + 'ت')] if stem.endswith('ه') else [])
        pats.append(re.compile(rf'^{PRE}(?:{"|".join(alts)}){SUF}$'))
    return {
        'spec': spec,
        'forms': forms,
        'phrase': None,
        'pats': pats,
        'verbs': [verb_patterns(v) for v in verbs],
        'roots': (
            {root(stem) for stem in (f[2:] if f.startswith('ال') else f for f in forms)}
            if USE_ROOT
            else set()
        ),
    }


KWS = [build_kw(s.strip()) for s in KEYWORDS_RAW.split(',') if s.strip()]


def classify(kw, t):
    if not t:
        return None
    if t in kw['forms']:
        return 'exact'
    if any(p.match(t) for p in kw['pats']):
        return 'clitic'
    if kw.get('verbs'):
        h = hz(t)
        for vp in kw['verbs']:
            if vp['imperfect'].match(h):
                return 'imperfect'
            if any(p.match(h) for p in vp['participle']):
                return 'participle'
    if kw['roots'] and len(t) >= 3 and root(t) in kw['roots']:
        return 'root'
    return None


def selected_entries():
    for f in sel_files:
        d = json.loads(f.read_text())
        for e in d['books']:
            if text_path(e['version_uri']).exists():
                yield f, d, e


disc = {kw['spec']: Counter() for kw in KWS}
disc_type = {kw['spec']: {} for kw in KWS}
for f, d, e in tqdm(list(selected_entries()), desc='discover'):
    voc = Counter(norm_tok(w) for w in text_path(e['version_uri']).read_text(encoding='utf-8').split())
    for kw in KWS:
        if kw['phrase']:
            continue
        for t, c in voc.items():
            ty = classify(kw, t)
            if ty:
                disc[kw['spec']][t] += c
                disc_type[kw['spec']][t] = ty
rows = [
    {'keyword': k, 'form': t, 'type': disc_type[k][t], 'count': c}
    for k, cnt in disc.items()
    for t, c in cnt.most_common()
]
dfv = pd.DataFrame(rows)
stamp = f'{UTCNOW():%Y%m%d_%H%M%S}'
dfv.to_csv(LOGS / f'variants_{stamp}.csv', index=False)
for k in disc:
    if not len(dfv) or not (dfv.keyword == k).any():
        print(
            f'\n== {k}: phrase (or no forms found); phrases are matched with clitics on each word, no root expansion'
        )
        continue
    print(f'\n== {k}')
    print(dfv[dfv.keyword == k].head(60).to_string(index=False))

# %% [markdown]
# ## Cell 8B: search
# Searches every cached text of the selection and writes one `findings_<range>.json` per 100 years (author death date). Each hit keeps volume, page, approximate line, milestone, heading path and word position (`token_index`), which Cell 9 uses to rebuild context. A book with more than `LOCATIONS_ONLY_ABOVE` hits for a keyword stores locations only.

# %%
# Cell 8B: search
EXCLUDE_FORMS = {}  # {'خلف': ['مخالف', 'اختلاف']} forms to drop per keyword spec
EXTRA_FORMS = {}  # {'ولاية': ['اولياء']} forms to add per keyword spec
for kw in KWS:
    kw['exclude'] = {norm_tok(x) for x in EXCLUDE_FORMS.get(kw['spec'], [])}
    kw['forms'] += [norm_tok(x) for x in EXTRA_FORMS.get(kw['spec'], [])]

run_id = stamp
OUT = FIND / run_id
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'search_config.json').write_text(
    json.dumps(
        {
            'keywords': KEYWORDS_RAW,
            'use_root': USE_ROOT,
            'exclude': EXCLUDE_FORMS,
            'extra': EXTRA_FORMS,
            'snippet_para_max': SNIPPET_PARA_MAX,
            'window': WINDOW,
            'locations_only_above': LOCATIONS_ONLY_ABOVE,
            'range_200': RANGE_200,
            'current_ah': CURRENT_AH,
        },
        ensure_ascii=False,
        indent=1,
    )
)


def find_hits(P, kw):
    nt = P['ntoks']
    hits = []
    if kw['phrase']:
        w = kw['phrase']
        n = len(w)
        firsts = [
            i for i, t in enumerate(nt) if t and (t == w[0] or re.match(rf'^{PRE}{re.escape(w[0])}$', t))
        ]
        for i in firsts:
            if all(
                i + j < len(nt)
                and (nt[i + j] == w[j] or re.match(rf'^{PRE}{re.escape(w[j])}{SUF}$', nt[i + j] or ''))
                for j in range(1, n)
            ):
                hits.append((i, n, ' '.join(P['toks'][i : i + n]), 'phrase'))
        return hits
    cache = {}
    for i, t in enumerate(nt):
        if t not in cache:
            cache[t] = None if t in kw['exclude'] else classify(kw, t)
        if cache[t]:
            hits.append((i, 1, P['toks'][i], cache[t]))
    return hits


def para_span(P, i):
    p = P['para'][i]
    lo = i
    hi = i
    while lo > 0 and P['para'][lo - 1] == p:
        lo -= 1
    while hi + 1 < len(P['para']) and P['para'][hi + 1] == p:
        hi += 1
    return lo, hi


def location(P, i):
    vol, page = page_at(P, i)
    ln = P['line'][i]
    h = P['head'][i]
    return {
        'vol': vol,
        'page': page,
        'line_in_file': ln + 1,
        'line_in_page_approx': P['lip'].get(ln),
        'milestone': ms_at(P, i),
        'section': P['heads'][h] if h >= 0 else None,
        'token_index': i,
    }


def snippet(P, i, n):
    lo, hi = para_span(P, i)
    if hi - lo + 1 > SNIPPET_PARA_MAX:
        lo, hi = max(0, i - WINDOW), min(len(P['toks']) - 1, i + n - 1 + WINDOW)
        kind = f'±{WINDOW} words'
    else:
        kind = 'paragraph'
    words = P['toks'][lo:i] + ['⟦'] + P['toks'][i : i + n] + ['⟧'] + P['toks'][i + n : hi + 1]
    return ' '.join(words).replace('⟦ ', '⟦').replace(' ⟧', '⟧'), kind


reports = defaultdict(lambda: {'books': [], 'authors': {}})
summary_rows = []
for f, d, e in tqdm(list(selected_entries()), desc='search'):
    P = parse_text(text_path(e['version_uri']).read_text(encoding='utf-8'))
    per_kw = {}
    for kw in KWS:
        hits = find_hits(P, kw)
        mode = 'locations_only' if len(hits) > LOCATIONS_ONLY_ABOVE else 'with_text'
        items = []
        for i, n, form, ty in hits:
            it = {'matched_form': form, 'match_type': ty, **location(P, i)}
            if mode == 'with_text':
                it['text'], it['text_kind'] = snippet(P, i, n)
            items.append(it)
        per_kw[kw['spec']] = {
            'n_hits': len(hits),
            'mode': mode,
            'by_type': dict(Counter(h[3] for h in hits)),
            'hits': items,
        }
        summary_rows.append(
            {
                'report_bin': bin_label(e['died_AH'], BIN_REPORT),
                'select_bin': d['bin'],
                'book': e['book_uri'],
                'madhhab': e['madhhab'],
                'genres': ','.join(e['genres']),
                'keyword': kw['spec'],
                'hits': len(hits),
            }
        )
    rb = bin_label(e['died_AH'], BIN_REPORT)
    reports[rb]['books'].append(
        {
            k: e.get(k)
            for k in (
                'version_uri',
                'book_uri',
                'title_ar',
                'title_lat',
                'genres',
                'died_AH',
                'pages',
                'volumes',
                'tok_length',
                'madhhab',
                'affiliations',
                'author_uri',
                'url_raw',
                'edition',
            )
        }
        | {'keywords': per_kw}
    )
    reports[rb]['authors'][e['author_uri']] = d['authors'][e['author_uri']]
    del P

for rb, rep in sorted(reports.items()):
    (OUT / f'findings_{rb}.json').write_text(
        json.dumps({'range_AH': rb, 'keywords': KEYWORDS_RAW, **rep}, ensure_ascii=False, indent=1)
    )

# Markdown summary
sm = pd.DataFrame(summary_rows)
md = [
    f'# Keyword findings: {KEYWORDS_RAW}',
    f'run `{run_id}` | range: {RANGE_200 or "all"} up to {CURRENT_AH} AH | books searched: {sm.book.nunique() if len(sm) else 0}',
    '',
]
if len(sm):
    piv = sm.pivot_table(index='report_bin', columns='keyword', values='hits', aggfunc='sum', fill_value=0)
    try:
        piv_txt = piv.to_markdown()
    except ImportError:
        piv_txt = piv.to_string()
    md += ['## Hits per 100 years', piv_txt, '']
    md += [
        '## Hits per madhhab',
        sm.pivot_table(
            index='madhhab', columns='keyword', values='hits', aggfunc='sum', fill_value=0
        ).to_string(),
        '',
    ]
    top = sm.sort_values('hits', ascending=False).head(15)
    md += [
        '## Densest books',
        top[['report_bin', 'book', 'madhhab', 'keyword', 'hits']].to_string(index=False),
        '',
    ]
    md += [
        '## What to watch',
        f'- Books above {LOCATIONS_ONLY_ABOVE} hits hold locations only; open them via page numbers.',
        '- `match_type=root` hits are the noisiest; filter or check them first. Clitic matches can also hit names (امامه = Abū Umāma): strike such forms in EXCLUDE_FORMS.',
        '- Selection is by author death date, not composition date.',
        '- Madhhab from OpenITI tags is book-collection based; check `madhhab_source` before arguing from it.',
        '- Zero hits in a 100-year range may mean thin OpenITI coverage, not absence of the idea; see selection shortfall notes.',
    ]
(OUT / 'summary.md').write_text('\n'.join(md))
sm.to_csv(OUT / 'hits_table.csv', index=False)
print('\n'.join(md[:12]))
print('outputs in', OUT)

# %% [markdown]
# ## Cell 9: passages for the LLM
# Filters the hits, opens each book once, takes the surrounding paragraph (at most `CAP_WORDS` each side, at least `MIN_WORDS`), merges nearby hits into one passage, marks each occurrence 【…】, and writes **one Markdown file per century** with numbered `# Batch` sections.
#
# **Filter examples** (typed at the prompt):
# `died=801-1200; match_type=exact,clitic,imperfect,participle; noform=ناثر; name=ithar_0801_1200`
#
# **Output folder** `passages_<name>/`:
# - `passages_<range>.md`: the text for the LLM
# - `llm_instructions.md`: template for your coding rules; edit once, send first
# - `passage_map.csv`: passage → occurrences, book, page (no text)
# - `passages_full.csv`: same with text, for Excel or pandas
# - `filter.json`: the exact filter and settings used
#
# Before trusting the positions, the cell checks that each text is unchanged since the search (SHA-256) and that the matched word is still at its position.

# %%
# Cell 9: passages for the LLM
import numpy as np

RUN_DIR = sorted(
    p
    for p in FIND.iterdir()
    if p.is_dir()
    and (list(p.glob('findings_*.json')) or list(p.glob('hits_*.parquet')) or (p / 'hits.csv').exists())
)[-1]
# RUN_DIR = FIND/'20261212_091434'     # ← or pick a run folder by name
CAP_WORDS = 30  # at most this many words before the first hit and after the last hit
MIN_WORDS = 20  # at least this much context, even across a short paragraph's edge
MAX_PASSAGE_WORDS = 450  # a merged passage stops growing here; the next hit starts a new passage
BATCH_PASSAGES = 30  # passages per Markdown file
BATCH_CHARS = 55_000  # and at most this many characters per file
MARK_L, MARK_R = '【', '】'
print('search run:', RUN_DIR)


def load_any_hits(run):
    """One flat table: one row per hit + book columns, from whichever format the run has."""
    if (run / 'hits.csv').exists():  # CSV layout
        h = pd.read_csv(
            run / 'hits.csv',
            encoding='utf-8-sig',
            keep_default_na=False,
            dtype={'token_index': 'int64', 'n_tok': 'int64', 'vol': 'string', 'page': 'string'},
        )
        b = pd.read_csv(ROOT / 'corpus' / 'books.csv', encoding='utf-8-sig')
        return h.merge(b, on='book_uri', how='left')
    pq = sorted(run.glob('hits_*.parquet'))
    if pq:  # Parquet layout
        h = pd.concat([pd.read_parquet(p) for p in pq], ignore_index=True)
        tl = {}
        for f in run.glob('findings_*.json'):
            for bk in json.loads(f.read_text())['books']:
                tl[bk['version_uri']] = bk.get('tok_length')
        h['tok_length'] = h['version_uri'].map(tl)
        return h
    rows = []  # original JSON layout
    for f in sorted(run.glob('findings_*.json')):
        d = json.loads(f.read_text())
        for bk in d['books']:
            au = d.get('authors', {}).get(bk['author_uri'], {})
            base = {
                'version_uri': bk['version_uri'],
                'book_uri': bk['book_uri'],
                'title_lat': bk.get('title_lat') or '',
                'title_ar': bk.get('title_ar') or '',
                'author_uri': bk['author_uri'],
                'author_name': au.get('shuhra_lat') or bk['author_uri'],
                'died_AH': int(bk['died_AH']),
                'madhhab': bk.get('madhhab', ''),
                'affiliations': ','.join(bk.get('affiliations') or []),
                'genres': ','.join(bk.get('genres') or []),
                'tok_length': bk.get('tok_length'),
            }
            for spec, kw in (bk.get('keywords') or {}).items():
                for x in kw.get('hits', []):
                    rows.append(
                        {
                            **base,
                            'keyword': spec,
                            'matched_form': x['matched_form'],
                            'match_type': x['match_type'],
                            'n_tok': len(x['matched_form'].split()),
                            'vol': x.get('vol'),
                            'page': x.get('page'),
                            'section': x.get('section') or '',
                            'token_index': int(x['token_index']),
                        }
                    )
    return pd.DataFrame(rows)


ALL = load_any_hits(RUN_DIR)
if 'version_uri' not in ALL.columns:  # CSV layout keeps version_uri in books.csv; make sure it is there
    raise RuntimeError('version_uri missing: check corpus/books.csv')
ALL['range_AH'] = ALL['died_AH'].map(lambda y: bin_label(y, BIN_REPORT))
print(
    f'{len(ALL):,} hits in {ALL.book_uri.nunique()} books | died {ALL.died_AH.min()}-{ALL.died_AH.max()} AH | keywords: {sorted(ALL.keyword.unique())}'
)

P_HELP = """Filter (all optional, combine with ;)
  died=801-1200  madhhab=Maliki,Shafii  genre=law  affil=Mutazila  book=Hawi  author=Mawardi
  keyword=إيثار  match_type=exact,clitic,phrase  form=ايثار,يؤثرون (keep only these forms)  noform=اثر (drop forms)
  name=ithar_0801_1200 (output folder name)"""
print(P_HELP)
PF = {}
for part in re.split(r'[;\n]+', input('Filter: ') or ''):
    if '=' in part:
        k, v = part.split('=', 1)
        PF[k.strip().lower()] = [x.strip() for x in v.split(',') if x.strip()]


def has(s, vals):
    return (
        s.fillna('')
        .astype(str)
        .str.lower()
        .str.contains('|'.join(re.escape(v.lower()) for v in vals), regex=True)
    )


m = pd.Series(True, index=ALL.index)
if 'died' in PF:
    lo_, hi_ = [int(x) for x in re.split(r'\s*[-:]\s*', PF['died'][0])]
    m &= ALL['died_AH'].between(lo_, hi_)
if 'madhhab' in PF:
    m &= ALL['madhhab'].str.lower().isin([v.lower() for v in PF['madhhab']])
if 'genre' in PF:
    m &= has(ALL['genres'], PF['genre'])
if 'affil' in PF:
    m &= has(ALL['affiliations'], PF['affil'])
if 'book' in PF:
    m &= has(ALL['book_uri'], PF['book'])
if 'author' in PF:
    m &= has(ALL['author_uri'], PF['author'])
if 'keyword' in PF:
    m &= ALL['keyword'].isin(PF['keyword']) | has(ALL['keyword'], PF['keyword'])
if 'match_type' in PF:
    m &= ALL['match_type'].isin(PF['match_type'])
if 'form' in PF:
    m &= ALL['matched_form'].map(norm_tok).isin({norm_tok(x) for x in PF['form']})
if 'noform' in PF:
    m &= ~ALL['matched_form'].map(norm_tok).isin({norm_tok(x) for x in PF['noform']})
SELH = ALL[m].drop_duplicates(['version_uri', 'token_index'])  # same word hit by two keywords = one hit
NAME = re.sub(r'[^\w.-]+', '_', (PF.get('name') or ['passages'])[0])
PDIR = RUN_DIR / f'passages_{NAME}'
PDIR.mkdir(exist_ok=True)
print(f'{len(SELH):,} hits in {SELH.book_uri.nunique()} books after filter → {PDIR}')

SHA = {}
for sf in SEL.glob('selection_*.json'):
    for bk in json.loads(sf.read_text())['books']:
        if bk.get('text_sha256'):
            SHA[bk['version_uri']] = bk['text_sha256']


def num(x):
    """page/vol as a clean whole number string ('' if missing); avoids '11.0'"""
    try:
        return '' if x is None or pd.isna(x) or str(x).strip() == '' else str(int(float(x)))
    except (TypeError, ValueError):
        return str(x)


def para_bounds(para):
    """first and last token index of every paragraph id"""
    p = np.asarray(para)
    edges = np.flatnonzero(np.diff(p)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges - 1, len(p) - 1]
    return {int(p[s]): (int(s), int(e)) for s, e in zip(starts, ends)}


passages, skipped = [], Counter()
for vu, g in tqdm(SELH.sort_values('token_index').groupby('version_uri', sort=False), desc='books'):
    tp = text_path(vu)
    if not tp.exists():
        skipped['text_not_cached'] += len(g)
        continue
    raw = tp.read_text(encoding='utf-8')
    if SHA.get(vu) and hashlib.sha256(raw.encode()).hexdigest() != SHA[vu]:
        skipped['text_changed_since_search'] += len(g)
        continue
    P = parse_text(raw)
    toks = P['toks']
    N = len(toks)
    PB = para_bounds(P['para'])
    spans = []
    for r in g.itertuples(index=False):
        i, n = int(r.token_index), int(r.n_tok)
        if ' '.join(toks[i : i + n]) != r.matched_form:
            skipped['position_mismatch'] += 1
            continue
        ps, pe = PB.get(P['para'][i], (i, i + n - 1))
        lo = max(ps, i - CAP_WORDS)
        hi = min(pe, i + n - 1 + CAP_WORDS)
        lo = max(0, min(lo, i - MIN_WORDS))
        hi = min(N - 1, max(hi, i + n - 1 + MIN_WORDS))
        spans.append([lo, hi, [(i, n, r.keyword, r.matched_form)]])
    merged = []
    for s in spans:  # merge overlapping / touching windows
        if (
            merged
            and s[0] <= merged[-1][1] + 1
            and (max(merged[-1][1], s[1]) - merged[-1][0]) <= MAX_PASSAGE_WORDS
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
    r0 = g.iloc[0]
    for lo, hi, hs in merged:
        marks = {}
        for i, n, _, _ in hs:
            marks[i] = MARK_L
            marks[i + n - 1] = marks.get(i + n - 1, '') + MARK_R if n > 1 else MARK_L + MARK_R
        words = []
        for k in range(lo, hi + 1):
            w = toks[k]
            mk = marks.get(k, '')
            if mk == MARK_L + MARK_R:
                w = MARK_L + w + MARK_R
            elif mk.startswith(MARK_L) and MARK_R not in mk:
                w = MARK_L + w
            elif mk == MARK_R:
                w = w + MARK_R
            words.append(w)
        first = hs[0][0]
        vol, page = page_at(P, first)
        _, page_last = page_at(P, hs[-1][0])
        h_ = P['head'][first]
        passages.append(
            {
                'range_AH': r0.range_AH,
                'book_uri': r0.book_uri,
                'version_uri': vu,
                'author_name': r0.author_name,
                'died_AH': int(r0.died_AH),
                'title': r0.title_lat or r0.title_ar,
                'madhhab': r0.madhhab,
                'affiliations': r0.affiliations or '',
                'genres': r0.genres or '',
                'tok_length': r0.tok_length,
                'keywords': ','.join(sorted({x[2] for x in hs})),
                'forms': ','.join(sorted({x[3] for x in hs})),
                'n_hits': len(hs),
                'hit_token_indices': ' '.join(str(x[0]) for x in hs),
                'token_start': lo,
                'token_end': hi,
                'n_words': hi - lo + 1,
                'vol': num(vol),
                'page': num(page),
                'page_last': num(page_last),
                'milestone': ms_at(P, first),
                'section': P['heads'][h_] if h_ >= 0 else '',
                'text': ' '.join(words),
            }
        )
    del P, toks, raw

PS = pd.DataFrame(passages)
if PS.empty:
    print('no passages', dict(skipped))
else:
    PS = PS.sort_values(['died_AH', 'book_uri', 'token_start']).reset_index(drop=True)
    PS.insert(
        0,
        'passage_id',
        [
            f'P{str(r).split("-")[0]}-{k:04d}'
            for k, r in zip(PS.groupby('range_AH').cumcount() + 1, PS['range_AH'])
        ],
    )
    # ---- Markdown batches, per 100-year range ----
    for old in PDIR.glob('*_batch*.md'):
        old.unlink()  # remove the many small files from an earlier run
    PS['batch'] = ''
    PS['md_file'] = ''
    for rng, g in PS.groupby('range_AH', sort=True):
        batches, cur, size = [], [], 0
        for ix, r in g.iterrows():
            blen = len(r.text) + 200
            if cur and (len(cur) >= BATCH_PASSAGES or size + blen > BATCH_CHARS):
                batches.append(cur)
                cur, size = [], 0
            cur.append(ix)
            size += blen
        if cur:
            batches.append(cur)
        fn = f'passages_{rng}.md'
        out = [
            f'# Passages {rng} AH | {len(g)} passages in {len(batches)} batches',
            f'Keyword occurrences are marked {MARK_L} {MARK_R}. Each passage is the surrounding paragraph (≤{CAP_WORDS} words each side); '
            'nearby occurrences are merged into one passage. Answer per passage_id.',
            '',
        ]
        for bn, ixs in enumerate(batches, 1):
            bid = f'{rng}-B{bn:02d}'
            PS.loc[ixs, 'batch'] = bid
            PS.loc[ixs, 'md_file'] = fn
            out += [f'# Batch {bid} | {len(ixs)} passages', '']
            last_book = None
            for ix in ixs:
                r = PS.loc[ix]
                if r.book_uri != last_book:
                    aff = f' + {r.affiliations}' if r.affiliations else ''
                    out += [
                        f'## {r.author_name} (d. {r.died_AH} AH) | {r.title} | {r.madhhab}{aff} | {r.genres}',
                        '',
                    ]
                    last_book = r.book_uri
                loc = ' '.join(
                    filter(
                        None,
                        [
                            f'vol {num(r.vol)}' if num(r.vol) else '',
                            f'p. {num(r.page)}' if num(r.page) else f'ms {num(r.milestone)}',
                            f'§ {r.section}' if r.section else '',
                        ],
                    )
                )
                out += [f'### {r.passage_id} | {loc} | hits {r.n_hits}: {r.forms}', r.text, '']
        (PDIR / fn).write_text('\n'.join(out), encoding='utf-8')

    PS.drop(columns='text').to_csv(PDIR / 'passage_map.csv', index=False, encoding='utf-8-sig')
    PS.to_csv(
        PDIR / 'passages_full.csv', index=False, encoding='utf-8-sig'
    )  # same passages incl. text, for pandas/Excel
    if not (PDIR / 'llm_instructions.md').exists():
        (PDIR / 'llm_instructions.md').write_text(
            '# Instructions (edit before use; send once per conversation, then the batch files)\n'
            'You will receive Markdown batches of passages from classical Arabic texts. Each passage starts with `### <passage_id>`.\n'
            f'Keyword occurrences are marked {MARK_L} {MARK_R}. Judge each marked occurrence in its context.\n\n'
            '## Your rules\n- (write your coding rules here: senses, tiers, how to decide speaker and motive)\n\n'
            '## Output\nReturn ONLY JSON lines, one per passage, no commentary, in this form:\n'
            '{"passage_id": "P0801-0001", "sense": "", "tier": "", "beneficiary": "", "speaker": "", "motive": "", "note": ""}\n'
            'Use "unclear" when the passage does not allow a decision. Do not skip passages.\n',
            encoding='utf-8',
        )
    (PDIR / 'filter.json').write_text(
        json.dumps(
            {
                'filter': PF,
                'run': str(RUN_DIR),
                'cap_words': CAP_WORDS,
                'min_words': MIN_WORDS,
                'max_passage_words': MAX_PASSAGE_WORDS,
                'hits': int(len(SELH)),
                'passages': int(len(PS)),
                'skipped': dict(skipped),
                'made_at': UTCNOW().isoformat(),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    nb = PS.groupby('range_AH')['batch'].nunique()
    print(
        f'{len(SELH):,} hits → {len(PS):,} passages ({PS.n_hits.gt(1).sum():,} merged) | avg {PS.n_words.mean():.0f} words '
        f'| skipped {dict(skipped) or 0}'
    )
    print(
        'batches per range:',
        nb.to_dict(),
        '| files:',
        sorted(p.name for p in PDIR.glob('passages_*.md')),
        '| total',
        round(sum(p.stat().st_size for p in PDIR.glob('passages_*.md')) / 1e6, 2),
        'MB',
    )
    print(
        'Upload llm_instructions.md, then passages_<range>.md (or paste one "# Batch" section at a time); save answers in',
        PDIR / 'labels',
    )

# %% [markdown]
# ## Cell 10: import the LLM's answers
# Save each LLM answer as a `.jsonl` file in `passages_<name>/labels/` (one JSON object per line with `passage_id`; code fences and stray text are ignored). The cell writes:
#
# - `labelled_passages.csv`: one row per passage with its labels
# - `labelled_hits.csv`: one row per occurrence (each inherits its passage's label)
# - `summary_by_label.csv`: hits and hits per 10,000 words by century × madhhab × sense
#
# Validate the LLM's coding against a hand-coded sample before using the labels quantitatively.

# %%
# Cell 10: import LLM labels
LDIR = PDIR / 'labels'
LDIR.mkdir(exist_ok=True)
lab, bad = [], 0
for f in sorted(LDIR.glob('*.jsonl')) + sorted(LDIR.glob('*.json')) + sorted(LDIR.glob('*.txt')):
    for line in f.read_text(encoding='utf-8').splitlines():
        line = line.strip().strip(',')
        if not line.startswith('{'):  # skips code fences and any commentary around the JSON lines
            continue
        try:
            lab.append(json.loads(line) | {'label_file': f.name})
        except json.JSONDecodeError:
            bad += 1
LB = pd.DataFrame(lab)
if LB.empty:
    print('no labels yet: save the LLM answers as .jsonl files in', LDIR)
else:
    LB = LB.drop_duplicates('passage_id', keep='last')  # a passage coded twice keeps its latest answer
    pm = pd.read_csv(PDIR / 'passage_map.csv', encoding='utf-8-sig')
    unknown = sorted(set(LB.passage_id) - set(pm.passage_id))
    missing = sorted(set(pm.passage_id) - set(LB.passage_id))
    lp = pm.merge(LB, on='passage_id', how='inner')
    lp.to_csv(PDIR / 'labelled_passages.csv', index=False, encoding='utf-8-sig')
    # every occurrence inherits the label of the passage it sits in
    lh = lp.assign(token_index=lp['hit_token_indices'].astype(str).str.split()).explode('token_index')
    lh.to_csv(PDIR / 'labelled_hits.csv', index=False, encoding='utf-8-sig')
    label_col = (
        'sense'
        if 'sense' in lh.columns
        else [c for c in LB.columns if c not in ('passage_id', 'label_file')][0]
    )
    tab = lh.groupby(['range_AH', 'madhhab', label_col]).size().rename('hits').reset_index()
    words = (
        pm.drop_duplicates('book_uri')
        .groupby(['range_AH', 'madhhab'])['tok_length']
        .sum()
        .rename('words_in_books')
    )
    tab = tab.merge(words.reset_index(), on=['range_AH', 'madhhab'], how='left')
    tab['per_10k_words'] = (tab['hits'] / tab['words_in_books'] * 1e4).round(3)
    tab.to_csv(PDIR / 'summary_by_label.csv', index=False, encoding='utf-8-sig')
    print(
        f'labels: {len(LB):,} passages ({bad} unreadable lines) | missing from answers: {len(missing)} | unknown ids: {len(unknown)}'
    )
    if missing:
        print('  not yet labelled (first 10):', missing[:10])
    print(tab.head(20).to_string(index=False))
    print('rate denominator = words of the books that HAVE passages in that cell')
