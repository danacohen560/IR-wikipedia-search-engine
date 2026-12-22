"""Builds a small random corpus and compares the engine with direct calculations."""
import math
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.indexing.build_pageviews import count_views  # noqa: E402
from src.retrieval.engine import VERSIONS, SearchConfig, SearchEngine  # noqa: E402
from src.utils.tokenizer import tokenize  # noqa: E402

WORDS = ("apple banana cherry running runner runs the history silk road trade coffee "
         "ethiopia don't été #tag quantum computing computer").split()
QUERIES = ["silk road trade", "Coffee history Ethiopia trade", "apple", "quantum quantum road",
           "zzz-unknown apple", "été don't"]


@pytest.fixture(scope="session")
def corpus():
    rnd = random.Random(1)
    ids = rnd.sample(range(1, 70_000_000), 300)
    pages = []
    for i in ids:
        links = [{"id": rnd.choice(ids + [999_999_999]), "text": " ".join(rnd.choices(WORDS, k=2))}
                 for _ in range(rnd.randint(0, 6))]
        pages.append({"id": i, "title": " ".join(rnd.choices(WORDS, k=rnd.randint(1, 3))),
                      "text": " ".join(rnd.choices(WORDS, k=rnd.randint(0, 60))),
                      "anchor_text": links})
    return pages


@pytest.fixture(scope="session")
def index_dir(corpus, tmp_path_factory):
    d = tmp_path_factory.mktemp("ix")
    (d / "in").mkdir()
    for k in range(3):
        pq.write_table(pa.Table.from_pylist(corpus[k::3]), d / "in" / f"{k}.parquet")
    # A tiny block size forces many runs, so merging is really exercised.
    subprocess.run([sys.executable, "-m", "src.indexing.build_index", "--input", d / "in", "--output",
                    d / "out", "--workers", "2", "--block", "400", "--stem"], check=True, cwd=ROOT)
    return d / "out"


@pytest.fixture(scope="session")
def engine(index_dir):
    return SearchEngine(index_dir)


@pytest.mark.parametrize("query", QUERIES)
def test_body_is_exact_cosine(engine, corpus, query):
    tfs = {p["id"]: Counter(tokenize(p["text"])) for p in corpus}
    df = Counter(t for tf in tfs.values() for t in tf)
    idf = {t: math.log10(len(corpus) / n) for t, n in df.items()}
    q = {t: c * idf[t] for t, c in Counter(tokenize(query)).items() if t in idf}
    expected = {}
    for i, tf in tfs.items():
        dot = sum(q[t] * tf[t] * idf[t] for t in q)
        if dot > 0:
            norm = math.sqrt(sum((c * idf[t]) ** 2 for t, c in tf.items()))
            expected[str(i)] = dot / norm
    got = [i for i, _ in engine.search_body(query)]
    assert len(got) == min(100, len(expected))
    best = sorted(expected.values(), reverse=True)[:100]
    assert [expected[i] for i in got] == pytest.approx(best, rel=1e-4)


@pytest.mark.parametrize("query", QUERIES)
def test_title_and_anchor_are_binary(engine, corpus, query):
    q = set(tokenize(query))
    ids = {p["id"] for p in corpus}
    title = {str(p["id"]): len(q & set(tokenize(p["title"]))) for p in corpus}
    words = defaultdict(set)
    for p in corpus:
        for link in p["anchor_text"]:
            if link["id"] in ids:
                words[str(link["id"])] |= set(tokenize(link["text"]))
    anchor = {i: len(q & w) for i, w in words.items()}
    for got, expected in ((engine.search_title(query), title), (engine.search_anchor(query), anchor)):
        counts = [expected[i] for i, _ in got]
        assert counts == sorted(counts, reverse=True)
        assert {i for i, _ in got} == {i for i, n in expected.items() if n}


def test_anchor_counts_are_summed_over_files(engine, corpus):
    pos = {i: d for d, i in enumerate(engine.docs.ids.tolist())}
    expected = Counter(pos[link["id"]] for p in corpus for link in p["anchor_text"]
                       if link["id"] in pos for t in tokenize(link["text"]) if t == "silk")
    doc, tf = engine.index("anchor").postings("silk")
    assert dict(zip(doc.tolist(), tf.tolist())) == dict(expected)


def test_pagerank_matches_dense_matrix(engine, corpus):
    pos = {i: d for d, i in enumerate(engine.docs.ids.tolist())}
    n = len(corpus)
    m = np.zeros((n, n))
    for p in corpus:
        for t in {link["id"] for link in p["anchor_text"]} - {p["id"]}:
            if t in pos:
                m[pos[t], pos[p["id"]]] = 1
    out = m.sum(axis=0)
    m = np.where(out > 0, m / np.maximum(out, 1), 1 / n)
    rank = np.linalg.solve(np.eye(n) - 0.85 * m, np.full(n, 0.15))
    ids = [p["id"] for p in corpus]
    assert engine.get_pagerank(ids) == pytest.approx([rank[pos[i]] for i in ids], rel=1e-3)
    assert engine.get_pagerank([5, ids[0]])[0] == 0


def test_every_version_runs(engine):
    for cfg in VERSIONS.values():
        assert len(engine.search("silk road trade", cfg)) == 100
    assert engine.search("the") == [] and engine.search("zzzz") == []
    stemmed = SearchConfig(stemmed=True, w_title=0.5)
    assert len(engine.rank("runner runs", stemmed, k=300)) > len(engine.rank("runner runs", SearchConfig(), k=300))


def test_pageviews_are_summed():
    lines = [b"en.wikipedia Silk_Road 54253 desktop 10 A1", b"en.wikipedia Silk_Road 54253 mobile-web 7 A1",
             b"en.wikipedia X null desktop 3 A1", b"de.wikipedia Y 54253 desktop 99 A1"]
    assert count_views(lines) == {54253: 17}


def test_http_server(index_dir, corpus):
    os.environ["INDEX_DIR"] = str(index_dir)
    from src import search_frontend
    client = search_frontend.app.test_client()
    for route in ("search", "search_body", "search_title", "search_anchor"):
        r = client.get(f"/{route}", query_string={"query": "silk road"})
        assert r.status_code == 200 and all(isinstance(i, str) for i, _ in r.get_json()) and r.get_json()
        assert client.get(f"/{route}").get_json() == []
    ids = [p["id"] for p in corpus[:3]]
    ranks = client.post("/get_pagerank", json=ids).get_json()
    assert len(ranks) == 3 and all(isinstance(x, float) for x in ranks)
    assert client.post("/get_pageview", json=ids).get_json() == [0, 0, 0]
