"""Builds an index of four small pages and checks results that we calculated by hand.

    python -m pytest -q
"""
import gzip
import math

import pandas as pd
import pytest

from inverted_index_gcp import InvertedIndex
from retrieval.engine import VERSIONS, SearchEngine
from utils.metrics import results_quality
from utils.tokenizer import tokenize

BODY = {10: "silk road trade silk", 20: "coffee trade ethiopia",
        30: "road car driving", 40: "banana fruit"}
TITLE = {10: "Silk Road", 20: "Coffee", 30: "Road", 40: "Banana"}
# The words of all the links that point to each page. Page 99 is not in our data.
ANCHOR = {10: "silk road silk", 20: "coffee trade", 99: "silk"}


def write_index(texts, folder):
    folder.mkdir()
    index = InvertedIndex({id: tokenize(text) for id, text in texts.items()})
    InvertedIndex.write_a_posting_list((0, list(index._posting_list.items())), folder)
    index.posting_locs = pd.read_pickle(folder / "0_posting_locs.pickle")
    index.write_index(folder, "index")


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("index")
    write_index(BODY, folder / "postings_gcp")
    write_index(TITLE, folder / "title_index")
    write_index(ANCHOR, folder / "anchor_index")

    # idf = log10(4 / df). "road" and "trade" are in two pages, the other words in one.
    rare, common = math.log10(4), math.log10(2)
    norms = [math.sqrt((2 * rare) ** 2 + 2 * common ** 2), math.sqrt(2 * rare ** 2 + common ** 2),
             math.sqrt(2 * rare ** 2 + common ** 2), math.sqrt(2 * rare ** 2)]
    pd.DataFrame({"id": [10, 20, 30, 40], "title": list(TITLE.values()),
                  "length": [4, 3, 3, 2], "norm": norms}).to_parquet(folder / "doc_info")
    pd.DataFrame({"id": [10, 20], "views": [500, 80]}).to_parquet(folder / "pageviews.parquet")
    (folder / "pr").mkdir()
    with gzip.open(folder / "pr" / "part-0.csv.gz", "wt") as file:
        file.write("10,2.5\n20,1.5\n30,0.2\n")
    return folder


@pytest.fixture(scope="module")
def engine(index_dir):
    return SearchEngine(index_dir)


def get_ids(results):
    return [wiki_id for wiki_id, title in results]


def test_tokenize():
    assert tokenize("The Silk Road, and the TRADE!") == ["silk", "road", "trade"]


def test_read_postings(engine):
    rows, tf = engine.read_postings(engine.body_index, "silk")
    assert rows.tolist() == [0] and tf.tolist() == [2]
    rows, tf = engine.read_postings(engine.body_index, "road")
    assert rows.tolist() == [0, 2] and tf.tolist() == [1, 1]
    # page 99 is in the anchor index, but it is not one of our pages
    rows, tf = engine.read_postings(engine.anchor_index, "silk")
    assert rows.tolist() == [0]


def test_cosine_similarity(engine):
    # For the query "road": 0.301^2 / norm of the page
    scores = engine.cosine_similarity("road")
    assert scores.tolist() == pytest.approx([0.0710, 0, 0.1003, 0], abs=0.0001)
    assert get_ids(engine.search_body("road")) == ["30", "10"]


def test_bm25(engine):
    # "silk" is in 1 of 4 pages, 2 times, in a page with 4 words. The average length is 3.
    idf = math.log(1 + 3.5 / 1.5)
    expected = idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 4 / 3))
    assert engine.bm25("silk")[0] == pytest.approx(expected)


def test_title_and_anchor(engine):
    assert get_ids(engine.search_title("silk road")) == ["10", "30"]
    assert get_ids(engine.search_anchor("silk coffee road")) == ["10", "20"]


def test_pagerank_and_pageviews(engine):
    assert engine.get_pagerank([10, 40, 12345]) == [2.5, 0, 0]
    assert engine.get_pageview([20, 30, 12345]) == [80, 0, 0]


def test_all_versions(engine):
    for weights in VERSIONS.values():
        assert get_ids(engine.search("silk road", weights))[0] == "10"
        assert engine.search("unknownword", weights) == []


def test_results_quality():
    # Tests from the staff notebook
    assert results_quality(range(50), range(5)) == 0.308
    assert results_quality(range(50), range(30)) == 0.857


def test_server(index_dir, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(index_dir))
    from search_frontend import app
    client = app.test_client()
    for method in ["search", "search_body", "search_title", "search_anchor"]:
        assert client.get(f"/{method}?query=silk").get_json() == [["10", "Silk Road"]]
        assert client.get(f"/{method}").get_json() == []
    assert client.post("/get_pagerank", json=[10]).get_json() == [2.5]
    assert client.post("/get_pageview", json=[10]).get_json() == [500]
