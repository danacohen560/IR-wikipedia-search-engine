"""Adds August 2021 page views to an existing index directory.

    python -m src.indexing.build_pageviews pageviews-202108-user.bz2 INDEX_DIR

Source file (about 2.3 GB):
https://dumps.wikimedia.org/other/pageview_complete/monthly/2021/2021-08/pageviews-202108-user.bz2
Each line is: project, title, page id, access type, monthly views, hourly string.
A page has one line per access type (desktop, mobile-web, ...); we add them up.
"""
import bz2
import sys
from pathlib import Path

import numpy as np

from src.retrieval.index_store import DocStore


def count_views(lines):
    views = {}
    for line in lines:
        if not line.startswith(b"en.wikipedia "):
            continue
        parts = line.split(b" ")
        # A few lines have no page id ("null") and are skipped.
        if len(parts) >= 5 and parts[2].isdigit() and parts[4].isdigit():
            page = int(parts[2])
            views[page] = views.get(page, 0) + int(parts[4])
    return views


def main():
    source, index_dir = sys.argv[1], Path(sys.argv[2])
    with bz2.open(source, "rb") as f:
        views = count_views(f)
    docs = DocStore(index_dir)
    result = np.zeros(docs.n, dtype=np.int64)
    ids = np.fromiter(views.keys(), np.int64, len(views))
    counts = np.fromiter(views.values(), np.int64, len(views))
    pos = docs.lookup(ids)
    result[pos[pos >= 0]] = counts[pos >= 0]
    np.save(index_dir / "pageviews.npy", result)
    print(f"{len(views):,} pages with views, {np.count_nonzero(result):,} of them in the corpus")


if __name__ == "__main__":
    main()
