"""Arabic analyzer: normalisation, keyword specs, verb forms and hit finding.

A *parsed text* ``P`` is a dict with at least:

``toks``   surface words, ``ntoks`` normalised words (same length),
``para``   paragraph id per word.

Adapters may add more keys (pages, headings, ...) for their own locations.
"""

import re
import unicodedata

from nltk.stem.isri import ISRIStemmer

DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NON_AR = re.compile(r"[^ء-ي]")

ISRI = ISRIStemmer()
_root_cache = {}

PRE = r"(?:و|ف)?(?:ب|ل|ك|س)?(?:ال|لل)?"
SUF = r"(?:ها|هم|هما|هن|كم|كما|كن|نا|ني|ات|ون|ين|ان|تان|تين|ه|ك|ي)?"
# verbs: imperfect and participles (a verb is marked with ~ in the keyword input)
VPRE = r"(?:و|ف)?(?:ل|س)?"  # wa-/fa- + lām al-amr or sa-
IMPF = r"(?:ي|ت|ن|ا)"  # person prefixes of the imperfect
VSUF = r"(?:ون|ين|ان|وا|ن|ا)?(?:ه|ها|هم|هما|هن|كم|ك|ني|نا)?"
HZ = str.maketrans({"ؤ": "ا", "ئ": "ا", "ء": "ا"})  # hamza on any seat = alif (verb matching only)


def norm(s):
    """Remove diacritics and tatwīl; fold أ إ آ ٱ → ا, ى → ي, ة → ه."""
    s = DIAC.sub("", s or "")
    s = re.sub("[أإآٱ]", "ا", s)
    return s.replace("ى", "ي").replace("ة", "ه")


def norm_tok(t):
    return NON_AR.sub("", norm(t))


def ascii_fold(s):
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()


def hz(t):
    return t.translate(HZ)


def root(t):
    if t not in _root_cache:
        _root_cache[t] = ISRI.stem(t) if len(t) >= 3 else t
    return _root_cache[t]


def verb_patterns(stem):
    """Imperfect and participle patterns from a perfect, 3rd sg. masc. stem."""
    s = hz(stem)
    imp = {s}  # Forms II, III, V, VI and hamzated IV (آثر → يؤثر)
    if s.startswith("ا") and len(s) >= 4:
        imp.add(s[1:])  # Forms IV, VII, VIII, X drop the alif (استأثر → يستأثر)
    alt = "|".join(map(re.escape, sorted(imp, key=len, reverse=True)))
    pats = {
        "imperfect": re.compile(rf"^{VPRE}{IMPF}(?:{alt}){VSUF}$"),
        "participle": [re.compile(rf"^{PRE}م(?:{alt}){SUF}$")],
    }
    if len(s) == 3 and not s.startswith("ا"):  # Form I: فاعل and مفعول
        f, a, ell = s
        pats["participle"].append(
            re.compile(
                rf'^{PRE}(?:{re.escape(f + "ا" + a + ell)}|{re.escape("م" + f + a + "و" + ell)}){SUF}$'
            )
        )
    return pats


def build_kw(spec, use_root=True):
    """Compile one keyword spec.

    ``إيثار``              the word with clitics
    ``ولاية|والي``         alternative forms
    ``أهل الحل والعقد``    a phrase (words in order, clitics allowed)
    ``إيثار|~آثر``         ``~`` marks a verb: imperfect and participles are searched too
    """
    if " " in spec.strip():
        return {
            "spec": spec,
            "forms": [],
            "phrase": [norm_tok(w) for w in spec.split()],
            "pats": [],
            "verbs": [],
            "roots": set(),
            "exclude": set(),
        }
    parts = [x.strip() for x in spec.split("|") if x.strip()]
    verbs = [norm_tok(x[1:]) for x in parts if x.startswith("~") and norm_tok(x[1:])]
    forms = [norm_tok(x.lstrip("~")) for x in parts if norm_tok(x.lstrip("~"))]
    pats = []
    for f in forms:
        stem = f[2:] if f.startswith("ال") and len(f) > 4 else f
        alts = [re.escape(stem)] + ([re.escape(stem[:-1] + "ت")] if stem.endswith("ه") else [])
        pats.append(re.compile(rf'^{PRE}(?:{"|".join(alts)}){SUF}$'))
    return {
        "spec": spec,
        "forms": forms,
        "phrase": None,
        "pats": pats,
        "verbs": [verb_patterns(v) for v in verbs],
        "roots": ({root(f[2:] if f.startswith("ال") else f) for f in forms} if use_root else set()),
        "exclude": set(),
    }


def apply_overrides(kw, exclude=None, extra=None):
    """Drop (``exclude``) or add (``extra``) exact forms for one compiled keyword."""
    kw["exclude"] = {norm_tok(x) for x in (exclude or [])}
    kw["forms"] = kw["forms"] + [norm_tok(x) for x in (extra or [])]
    return kw


def classify(kw, t):
    """Match type of a normalised word for this keyword, or None."""
    if not t:
        return None
    if t in kw["forms"]:
        return "exact"
    if any(p.match(t) for p in kw["pats"]):
        return "clitic"
    if kw.get("verbs"):
        h = hz(t)
        for vp in kw["verbs"]:
            if vp["imperfect"].match(h):
                return "imperfect"
            if any(p.match(h) for p in vp["participle"]):
                return "participle"
    if kw["roots"] and len(t) >= 3 and root(t) in kw["roots"]:
        return "root"
    return None


def find_hits(P, kw):
    """List of (token_index, n_tokens, surface_form, match_type) for one keyword in one text."""
    nt = P["ntoks"]
    hits = []
    if kw["phrase"]:
        w = kw["phrase"]
        n = len(w)
        firsts = [
            i for i, t in enumerate(nt) if t and (t == w[0] or re.match(rf"^{PRE}{re.escape(w[0])}$", t))
        ]
        for i in firsts:
            if all(
                i + j < len(nt)
                and (nt[i + j] == w[j] or re.match(rf"^{PRE}{re.escape(w[j])}{SUF}$", nt[i + j] or ""))
                for j in range(1, n)
            ):
                hits.append((i, n, " ".join(P["toks"][i : i + n]), "phrase"))
        return hits
    cache = {}
    for i, t in enumerate(nt):
        if t not in cache:
            cache[t] = None if t in kw["exclude"] else classify(kw, t)
        if cache[t]:
            hits.append((i, 1, P["toks"][i], cache[t]))
    return hits


def discover_forms(vocab, kws):
    """Which word forms in a vocabulary (Counter of normalised words) match each keyword.

    Returns ``{spec: {form: (match_type, count)}}``; phrases are skipped.
    """
    out = {}
    for kw in kws:
        if kw["phrase"]:
            continue
        found = {}
        for t, c in vocab.items():
            ty = classify(kw, t)
            if ty:
                found[t] = (ty, c)
        out[kw["spec"]] = found
    return out
