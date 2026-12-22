"""On-disk inverted index, memory mapped.

An index called NAME is six files:
  NAME.terms.bin     all terms, UTF-8, sorted, concatenated
  NAME.term_off.npy  where each term starts in terms.bin
  NAME.post_off.npy  where each posting list starts (counted in postings)
  NAME.doc.bin       uint32 document numbers, sorted inside each posting list
  NAME.tf.bin        uint16 term frequencies, parallel to doc.bin
  NAME.doclen.npy    number of tokens per document in this field

Nothing is loaded into RAM up front: the operating system pages in only the
posting lists that queries touch. A term is found by binary search.

Documents are numbered 0..N-1 (a "document number") so scores can live in a
plain array. DocStore translates document numbers to Wikipedia ids and titles.
"""
from pathlib import Path

import numpy as np


def _map(path, dtype):
    # np.memmap refuses empty files.
    return np.memmap(path, dtype=dtype, mode="r") if path.stat().st_size else np.empty(0, dtype)


class IndexReader:
    def __init__(self, base_dir, name):
        p = Path(base_dir)
        self.name = name
        self._terms = _map(p / f"{name}.terms.bin", np.uint8)
        self._term_off = np.load(p / f"{name}.term_off.npy", mmap_mode="r")
        self._post_off = np.load(p / f"{name}.post_off.npy", mmap_mode="r")
        self._doc = _map(p / f"{name}.doc.bin", np.uint32)
        self._tf = _map(p / f"{name}.tf.bin", np.uint16)
        self.doclen = np.load(p / f"{name}.doclen.npy")
        self.n_terms = len(self._term_off) - 1
        nonempty = np.count_nonzero(self.doclen)
        self.avg_doclen = float(self.doclen.sum()) / max(nonempty, 1)

    def _term(self, i):
        return self._terms[int(self._term_off[i]):int(self._term_off[i + 1])].tobytes()

    def term_id(self, term):
        """Position of `term` in the dictionary, or -1."""
        key = term.encode("utf-8")
        lo, hi = 0, self.n_terms
        while lo < hi:
            mid = (lo + hi) // 2
            if self._term(mid) < key:
                lo = mid + 1
            else:
                hi = mid
        return lo if lo < self.n_terms and self._term(lo) == key else -1

    def postings(self, term):
        """(document numbers, term frequencies); both empty for unknown terms."""
        i = self.term_id(term)
        if i < 0:
            return np.empty(0, np.uint32), np.empty(0, np.uint16)
        a, b = int(self._post_off[i]), int(self._post_off[i + 1])
        return np.asarray(self._doc[a:b]), np.asarray(self._tf[a:b])


class DocStore:
    """Document number -> Wikipedia id, title, PageRank and page views."""

    def __init__(self, base_dir):
        p = Path(base_dir)
        self.ids = np.load(p / "doc_ids.npy")
        self.n = len(self.ids)
        self._title_off = np.load(p / "title_off.npy")
        self._titles = _map(p / "titles.bin", np.uint8)
        self._order = np.argsort(self.ids, kind="stable")
        self._sorted_ids = self.ids[self._order]
        self.pagerank = self._optional(p / "pagerank.npy", np.float32)
        self.pageviews = self._optional(p / "pageviews.npy", np.int64)

    def _optional(self, path, dtype):
        return np.load(path) if path.exists() else np.zeros(self.n, dtype)

    def title(self, d):
        a, b = int(self._title_off[d]), int(self._title_off[d + 1])
        return self._titles[a:b].tobytes().decode("utf-8")

    def lookup(self, wiki_ids):
        """Document numbers of Wikipedia ids; -1 where the id is not in the corpus."""
        q = np.asarray(wiki_ids, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self._sorted_ids, q), self.n - 1)
        return np.where(self._sorted_ids[pos] == q, self._order[pos], -1)
