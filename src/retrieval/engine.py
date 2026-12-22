"""Ranking: the five required methods and the combined `search`."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.retrieval.index_store import DocStore, IndexReader
from src.utils.tokenizer import stem, tokenize


@dataclass(frozen=True)
class SearchConfig:
    """Everything that can differ between versions of `search`."""
    method: str = "bm25"          # "bm25" or "tfidf" (plain cosine on the body)
    stemmed: bool = False         # use the *_stem indexes
    k1: float = 1.5
    b: float = 0.6
    w_body: float = 1.0
    w_title: float = 0.0
    w_anchor: float = 0.0
    w_pagerank: float = 0.0
    w_pageviews: float = 0.0


# The versions compared in the report; each one changes a single thing.
VERSIONS = {
    "v1 tf-idf body": SearchConfig(method="tfidf"),
    "v2 bm25 body": SearchConfig(),
    "v3 + title": SearchConfig(w_title=0.5),
    "v4 + anchor": SearchConfig(w_title=0.5, w_anchor=0.5),
    "v5 + pagerank": SearchConfig(w_title=0.5, w_anchor=0.5, w_pagerank=0.2),
    "v6 + page views": SearchConfig(w_title=0.5, w_anchor=0.5, w_pagerank=0.2,
                                    w_pageviews=0.2),
    "v7 + stemming": SearchConfig(w_title=0.5, w_anchor=0.5, w_pagerank=0.2,
                                  w_pageviews=0.2, stemmed=True),
}
DEFAULT_VERSION = "v5 + pagerank"


def top_k(scores, k):
    """Indices of the k highest positive scores, best first; ties by position."""
    if len(scores) > k:
        best = np.argpartition(-scores, k - 1)[:k]
    else:
        best = np.arange(len(scores))
    best = best[scores[best] > 0]
    return best[np.lexsort((best, -scores[best]))]


class SearchEngine:
    def __init__(self, index_dir):
        self.dir = Path(index_dir)
        self.docs = DocStore(index_dir)
        self.n = self.docs.n
        self.body_norm = np.load(self.dir / "body.norm.npy")
        self._indexes = {}
        self._pagerank = self._scaled_log(self.docs.pagerank)
        self._pageviews = self._scaled_log(self.docs.pageviews)

    @staticmethod
    def _scaled_log(x):
        """log(1+x) scaled to 0..1, so a few huge pages do not dominate."""
        y = np.log1p(x.astype(np.float32))
        return y / max(float(y.max()), 1e-9)

    def index(self, name):
        if name not in self._indexes:
            self._indexes[name] = IndexReader(self.dir, name)
        return self._indexes[name]

    def _results(self, doc_numbers):
        # Ids are strings, as in queries_train.json.
        return [(str(self.docs.ids[d]), self.docs.title(d)) for d in doc_numbers]

    # ------------------------------------------------ the five required methods
    def _cosine_scores(self, query):
        """Cosine similarity of tf-idf vectors, idf = log10(N/df)."""
        index = self.index("body")
        scores = np.zeros(self.n, dtype=np.float32)
        tokens = tokenize(query)
        for term in set(tokens):
            doc, tf = index.postings(term)
            if len(doc):
                idf = np.log10(self.n / len(doc))
                scores[doc] += (tokens.count(term) * idf * idf) * tf.astype(np.float32)
        # The query norm is the same for every document and cannot change the order.
        return np.divide(scores, self.body_norm, out=scores, where=self.body_norm > 0)

    def search_body(self, query, k=100):
        return self._results(top_k(self._cosine_scores(query), k))

    def _binary(self, field, query):
        """All pages with a query word, by number of distinct query words.

        Pages with the same number of words are ordered by PageRank.
        """
        matched = np.zeros(self.n, dtype=np.uint16)
        for term in set(tokenize(query)):
            doc, _ = self.index(field).postings(term)
            matched[doc] += 1
        hits = np.flatnonzero(matched)
        order = np.lexsort((-self.docs.pagerank[hits], -matched[hits].astype(np.int32)))
        return self._results(hits[order])

    def search_title(self, query):
        return self._binary("title", query)

    def search_anchor(self, query):
        return self._binary("anchor", query)

    def _values(self, array, wiki_ids):
        pos = self.docs.lookup([int(i) for i in wiki_ids])
        return [array[p].item() if p >= 0 else 0 for p in pos]

    def get_pagerank(self, wiki_ids):
        return [float(v) for v in self._values(self.docs.pagerank, wiki_ids)]

    def get_pageview(self, wiki_ids):
        return self._values(self.docs.pageviews, wiki_ids)

    # ------------------------------------------------------------- best engine
    def _bm25(self, field, terms, cfg):
        """BM25 (lecture 2), divided by the best score so fields are comparable."""
        index = self.index(field + ("_stem" if cfg.stemmed else ""))
        scores = np.zeros(self.n, dtype=np.float32)
        for term in terms:
            doc, tf = index.postings(term)
            if not len(doc):
                continue
            idf = np.log((self.n + 1) / len(doc))
            tf = tf.astype(np.float32)
            length = index.doclen[doc].astype(np.float32) / np.float32(index.avg_doclen)
            scores[doc] += (idf * (cfg.k1 + 1)) * tf / (
                tf + cfg.k1 * (1 - cfg.b + cfg.b * length))
        best = scores.max()
        return scores / best if best > 0 else scores

    def rank(self, query, cfg, k=100):
        """Document numbers of the best k pages under configuration `cfg`."""
        if cfg.method == "tfidf":
            return top_k(self._cosine_scores(query), k)
        terms = sorted(set(tokenize(query)))
        if cfg.stemmed:
            terms = sorted({stem(t) for t in terms})
        scores = cfg.w_body * self._bm25("body", terms, cfg)
        if cfg.w_title:
            scores += cfg.w_title * self._bm25("title", terms, cfg)
        if cfg.w_anchor:
            scores += cfg.w_anchor * self._bm25("anchor", terms, cfg)
        # Popularity only reorders pages that already match the query.
        if cfg.w_pagerank or cfg.w_pageviews:
            hits = np.flatnonzero(scores)
            scores[hits] += (cfg.w_pagerank * self._pagerank[hits]
                             + cfg.w_pageviews * self._pageviews[hits])
        return top_k(scores, k)

    def search(self, query, cfg=None, k=100):
        return self._results(self.rank(query, cfg or VERSIONS[DEFAULT_VERSION], k))
