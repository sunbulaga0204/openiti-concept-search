"""Semantic network around a keyword: collocates in the passages, scored against the selected books.

Nodes are the keyword and its most significant collocates (log-likelihood against the frequency of each
word in all selected books). Edges join the keyword to each collocate, and collocates that occur in the
same passages (PMI > 0). Communities (Louvain) suggest semantic sub-fields. Optional grouping
(per 100 years, madhhab or category) builds one network per group for comparison.
"""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict

from .arabic import norm_tok, root

# Arabic function words (normalised): excluded from collocates
STOP = set("""
من في علي الي عن مع ان او ثم بل لا ما لم لن قد كان كانت يكون تكون هو هي هم هما هن انا نحن انت انتم
هذا هذه ذلك تلك الذي التي الذين اللاتي اللذين ذا ذي ذو كل بعض غير بين عند حتي اذا اذ الا ايضا انه انها
لانه وان فان لان كما مما فيه فيها منه منها عليه عليها اليه لها له لهم بها به بهم عنه عنها منهم فيهم عليهم
قال قالوا يقول يقال قيل وقال فقال ولا وما ولم فلا فما وهو وهي وهذا وذلك وفي ومن وعلي والي وعن ثم لو ولو
اي اما واما لكن ولكن قبل بعد حين حيث كيف متي اين ليس ليست يعني اي كذا كذلك هنا هناك اذن ان اما
تعالي الله عز وجل صلي وسلم رضي رحمه عنهم عنه عليه السلام النبي رسول
قلنا قلت قالت اذا قد انما انه انهم ليس لو هذا هذه ذلك اما ذكره ذكرناه ذكرنا ذكر قيل يقال كذا منهم وقد
ايضا اخر احد شيء شي فيكون يكن لكان كانوا يكونوا تقدم سبق نحو مثل مثله وهذا بمثابه جمله فصل باب مسأله مساله
""".split())
STOP_LIGHT = {"الله", "تعالي", "رسول", "النبي"}  # removed from STOP when keep_religious=True
ARTICLES = ("وال", "فال", "بال", "كال", "لل", "ال")


def light_stem(t):
    """Strip a leading article with its clitic (وال، بال، لل، ال ...); nothing riskier."""
    for p in ARTICLES:
        if t.startswith(p) and len(t) - len(p) >= 2:
            return t[len(p) :]
    return t


def write_vocab(rdir, vocab, min_count=2):
    data = {"n_tokens": sum(vocab.values()), "counts": {w: c for w, c in vocab.items() if c >= min_count}}
    with gzip.open(rdir / "vocab.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)


def read_vocab(rdir):
    f = rdir / "vocab.json.gz"
    if not f.exists():
        return None
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def g2(a, b, c, d):
    """Dunning log-likelihood for a 2x2 table."""
    n = a + b + c + d

    def t(o, e):
        return o * math.log(o / e) if o > 0 and e > 0 else 0.0

    e1 = (a + b) * (a + c) / n
    e2 = (a + b) * (b + d) / n
    e3 = (c + d) * (a + c) / n
    e4 = (c + d) * (b + d) / n
    return 2 * (t(a, e1) + t(b, e2) + t(c, e3) + t(d, e4))


def passage_tokens(p, unit, stop):
    """Normalised content tokens of a passage, without the marked keyword occurrences."""
    out = []
    for w in p["text"].split():
        if "【" in w or "】" in w:
            continue
        t = norm_tok(w)
        if len(t) < 3 or t in stop or (t[0] in "وف" and t[1:] in stop):
            continue
        s = light_stem(t)
        if s in stop or len(s) < 2:
            continue
        out.append(root(s) if unit == "root" else s)
    return out


def corpus_freq(vocab, unit, stop):
    """Corpus counts mapped to the same unit as the passages."""
    out = Counter()
    for w, c in vocab["counts"].items():
        if len(w) < 3 or w in stop or (w[0] in "وف" and w[1:] in stop):
            continue
        s = light_stem(w)
        if s in stop or len(s) < 2:
            continue
        out[root(s) if unit == "root" else s] += c
    return out


def build_network(passages, vocab, keyword_label, unit="word", top_n=40, min_count=5, edge_min=3, stop=None):
    """One network (networkx Graph) for these passages. Returns (graph, collocate rows)."""
    import networkx as nx

    stop = stop if stop is not None else STOP
    docs = [set(passage_tokens(p, unit, stop)) for p in passages]
    tok_ctx = Counter()
    for p in passages:
        tok_ctx.update(passage_tokens(p, unit, stop))
    ctx_n = sum(tok_ctx.values())
    cf = corpus_freq(vocab, unit, stop)
    corpus_n = vocab["n_tokens"]
    rows = []
    for w, a in tok_ctx.items():
        if a < min_count:
            continue
        cw = max(cf.get(w, a), a)
        b, c = ctx_n - a, cw - a
        d = max(corpus_n - ctx_n - c, 1)
        if a / max(ctx_n, 1) <= c / max(corpus_n - ctx_n, 1):
            continue  # not over-represented near the keyword
        rows.append(
            {
                "collocate": w,
                "in_passages": a,
                "in_corpus": cw,
                "passages_with": sum(1 for s in docs if w in s),
                "log_likelihood": round(g2(a, b, c, d), 1),
            }
        )
    rows.sort(key=lambda r: -r["log_likelihood"])
    top = rows[:top_n]
    G = nx.Graph()
    G.add_node(keyword_label, kind="keyword", freq=len(passages))
    for r in top:
        G.add_node(r["collocate"], kind="collocate", freq=r["in_passages"], ll=r["log_likelihood"])
        G.add_edge(
            keyword_label,
            r["collocate"],
            weight=r["log_likelihood"],
            kind="keyword",
            count=r["passages_with"],
        )
    names = [r["collocate"] for r in top]
    df = {w: sum(1 for s in docs if w in s) for w in names}
    n_docs = max(len(docs), 1)
    co = Counter()
    for s in docs:
        present = [w for w in names if w in s]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                co[(present[i], present[j])] += 1
    for (x, y), n in co.items():
        if n < edge_min:
            continue
        pmi = math.log(n * n_docs / (df[x] * df[y]))
        if pmi > 0:
            G.add_edge(x, y, weight=round(pmi, 3), kind="co-occurrence", count=n)
    if G.number_of_edges():
        sub = G.subgraph(names)
        try:
            comms = (
                nx.community.louvain_communities(sub, weight="weight", seed=1)
                if sub.number_of_edges()
                else []
            )
        except Exception:
            comms = []
        for k, cset in enumerate(sorted(comms, key=len, reverse=True), 1):
            for w in cset:
                G.nodes[w]["community"] = k
        btw = nx.betweenness_centrality(G, weight=None)
        for w in G.nodes:
            G.nodes[w]["degree"] = G.degree(w)
            G.nodes[w]["betweenness"] = round(btw[w], 4)
    return G, rows


def write_network(G, rows, out_dir, tag):
    import networkx as nx

    out_dir.mkdir(parents=True, exist_ok=True)
    nx.write_gexf(G, out_dir / f"network_{tag}.gexf")
    with open(out_dir / f"nodes_{tag}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "kind", "freq", "log_likelihood", "community", "degree", "betweenness"])
        for n, a in G.nodes(data=True):
            w.writerow(
                [
                    n,
                    a.get("kind"),
                    a.get("freq"),
                    a.get("ll", ""),
                    a.get("community", ""),
                    a.get("degree", ""),
                    a.get("betweenness", ""),
                ]
            )
    with open(out_dir / f"edges_{tag}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "target", "kind", "weight", "passages"])
        for x, y, a in G.edges(data=True):
            w.writerow([x, y, a["kind"], a["weight"], a["count"]])
    with open(out_dir / f"collocates_{tag}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        cw = csv.DictWriter(
            fh, fieldnames=["collocate", "in_passages", "in_corpus", "passages_with", "log_likelihood"]
        )
        cw.writeheader()
        cw.writerows(rows)


def summarize(G, rows, label, n=15):
    comm = defaultdict(list)
    for w, a in G.nodes(data=True):
        if a.get("kind") == "collocate":
            comm[a.get("community", 0)].append((a.get("ll", 0), w))
    lines = [
        f"### {label}",
        f"{G.number_of_nodes() - 1} collocates, {G.number_of_edges()} edges.",
        "Top collocates (log-likelihood): "
        + ", ".join(f"{r['collocate']} ({r['log_likelihood']})" for r in rows[:n]),
    ]
    for k in sorted(comm):
        if k:
            words = [w for _, w in sorted(comm[k], reverse=True)[:8]]
            lines.append(f"- cluster {k}: " + "، ".join(words))
    bridges = sorted(
        ((a.get("betweenness", 0), w) for w, a in G.nodes(data=True) if a.get("kind") == "collocate"),
        reverse=True,
    )[:5]
    if bridges and bridges[0][0]:
        lines.append("Bridging words (betweenness): " + ", ".join(w for _, w in bridges))
    return "\n".join(lines)
