"""Builds every index from the course's preprocessed Wikipedia parquet files.

    python -m src.indexing.build_index --input DIR_WITH_PARQUET --output INDEX_DIR

This is SPIMI (lecture 4) on one machine with several processes:
  1. Read ids and titles and give every page a document number.
  2. Map: each process takes one parquet file, counts (term, document) pairs in
     memory, and writes a run sorted by term whenever the memory block is full.
  3. Reduce: merge the sorted runs of each field into one index.
  4. PageRank over the link graph collected during step 2.
"""
import argparse
import heapq
import json
import shutil
import time
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.utils.tokenizer import RE_WORD, STOPWORDS, stem

FIELDS = ("body", "title", "anchor")
TF_MAX = np.iinfo(np.uint16).max


# ---------------------------------------------------------------- step 1: docs
def build_docstore(files, out):
    ids, titles, first_doc = [], [], [0]
    for f in files:
        t = pq.read_table(f, columns=["id", "title"])
        ids.append(t["id"].to_numpy().astype(np.int64))
        titles.extend((s or "").encode("utf-8") for s in t["title"].to_pylist())
        first_doc.append(first_doc[-1] + t.num_rows)
    ids = np.concatenate(ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate page ids in the input files")
    np.save(out / "doc_ids.npy", ids)
    np.save(out / "title_off.npy",
            np.concatenate([[0], np.cumsum([len(t) for t in titles], dtype=np.int64)]))
    (out / "titles.bin").write_bytes(b"".join(titles))
    return ids, first_doc


# ---------------------------------------------------------------- step 2: map
class Vocab(dict):
    """token -> small integer; stopwords all map to 0 and are dropped later."""

    def __missing__(self, token):
        i = 0 if token in STOPWORDS else len(self) + 1
        self[token] = i
        return i


class RunWriter:
    """Collects (term, doc) occurrences of one field and writes sorted runs."""

    def __init__(self, tmp, field, tag, block, stemmed):
        self.tmp, self.field, self.tag = tmp, field, tag
        self.block, self.stemmed = block, stemmed
        self.n_runs = 0
        self._reset()

    def _reset(self):
        self.vocab, self.terms, self.docs, self.lens = Vocab(), [], [], []
        self.size = 0

    def add(self, doc, tokens):
        if tokens:
            vocab = self.vocab
            self.terms.append(np.array([vocab[t] for t in tokens], dtype=np.uint32))
            self.docs.append(doc)
            self.lens.append(len(tokens))
            self.size += len(tokens)
            if self.size >= self.block:
                self.flush()

    def flush(self):
        if not self.size:
            return
        term = np.concatenate(self.terms).astype(np.uint64)
        doc = np.repeat(np.array(self.docs, dtype=np.uint64), self.lens)
        keep = term > 0
        term, doc = term[keep], doc[keep]
        words = [(w, i) for w, i in self.vocab.items() if i]
        self._write(self.field, words, term, doc)
        if self.stemmed:
            self._write(self.field + "_stem", [(stem(w), i) for w, i in words], term, doc)
        self.n_runs += 1
        self._reset()

    def _write(self, field, words, term, doc):
        """Renumber terms alphabetically, sort, count duplicates, write."""
        if not words:
            return
        encoded = [(w.encode("utf-8"), i) for w, i in words]
        ordered = sorted({w for w, _ in encoded})
        rank = {w: r for r, w in enumerate(ordered)}
        renumber = np.zeros(max(i for _, i in encoded) + 1, dtype=np.uint64)
        for w, i in encoded:
            renumber[i] = rank[w]
        key = (renumber[term.astype(np.int64)] << np.uint64(32)) | doc
        key.sort()
        starts = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
        tf = np.diff(np.append(starts, len(key)))
        key = key[starts]
        df = np.bincount((key >> np.uint64(32)).astype(np.int64), minlength=len(ordered))
        base = self.tmp / f"{field}.{self.tag}.{self.n_runs}"
        (key & np.uint64(0xFFFFFFFF)).astype(np.uint32).tofile(f"{base}.doc")
        np.minimum(tf, TF_MAX).astype(np.uint16).tofile(f"{base}.tf")
        with open(f"{base}.terms", "wb") as f:
            f.writelines(w + b"\t%d\n" % n for w, n in zip(ordered, df.tolist()))


def map_file(job):
    path, first_doc, tag, out, tmp, block, stemmed = job
    ids = np.load(out / "doc_ids.npy")
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    writers = {f: RunWriter(tmp, f, tag, block if f == "body" else block // 4,
                            stemmed) for f in FIELDS}
    findall = RE_WORD.findall
    src, dst = [], []
    doc = first_doc
    for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1000, columns=["title", "text", "anchor_text"]):
        for title, text, links in zip(*(batch.column(c).to_pylist() for c in
                                        ("title", "text", "anchor_text"))):
            writers["title"].add(doc, findall((title or "").lower()))
            writers["body"].add(doc, findall((text or "").lower()))
            if links:
                target = np.array([l["id"] for l in links], dtype=np.int64)
                pos = np.minimum(np.searchsorted(sorted_ids, target), len(ids) - 1)
                known = sorted_ids[pos] == target
                target = order[pos]
                for link, d, ok in zip(links, target.tolist(), known.tolist()):
                    if ok:
                        writers["anchor"].add(d, findall((link["text"] or "").lower()))
                target = np.unique(target[known])
                target = target[target != doc]          # ignore self links
                src.append(np.full(len(target), doc, dtype=np.uint32))
                dst.append(target.astype(np.uint32))
            doc += 1
    for w in writers.values():
        w.flush()
    if src:
        np.save(tmp / f"edges.{tag}.npy", np.stack([np.concatenate(src), np.concatenate(dst)]))
    return Path(path).name, doc - first_doc


# ------------------------------------------------------------- step 3: reduce
def _run_entries(base):
    """Yields (term, df, run) in term order from one run."""
    with open(f"{base}.terms", "rb") as f:
        for line in f:
            term, n = line.rstrip(b"\n").rsplit(b"\t", 1)
            yield term, int(n)


class _Run:
    def __init__(self, base):
        self.doc = open(f"{base}.doc", "rb", buffering=1 << 20)
        self.tf = open(f"{base}.tf", "rb", buffering=1 << 19)

    def read(self, n):
        return (np.frombuffer(self.doc.read(4 * n), np.uint32),
                np.frombuffer(self.tf.read(2 * n), np.uint16))


def merge_field(job):
    field, tmp, out, n_docs = job
    bases = sorted(str(p)[:-len(".terms")] for p in tmp.glob(f"{field}.*.terms"))
    runs = [_Run(b) for b in bases]

    def entries(i, base):
        for term, n in _run_entries(base):
            yield term, i, n

    doclen = np.zeros(n_docs, dtype=np.int64)
    norm2 = np.zeros(n_docs, dtype=np.float64)
    term_off, post_off = [0], [0]
    with open(out / f"{field}.terms.bin", "wb") as f_terms, \
            open(out / f"{field}.doc.bin", "wb", buffering=1 << 22) as f_doc, \
            open(out / f"{field}.tf.bin", "wb", buffering=1 << 22) as f_tf:
        merged = heapq.merge(*(entries(i, b) for i, b in enumerate(bases)))
        for term, group in groupby(merged, key=lambda e: e[0]):
            parts = [runs[i].read(n) for _, i, n in group]
            if len(parts) == 1:
                doc, tf = parts[0]
            else:
                doc = np.concatenate([p[0] for p in parts])
                tf = np.concatenate([p[1] for p in parts])
                if (doc[1:] <= doc[:-1]).any():
                    # Anchor words of one page arrive from many files: add them up.
                    doc, inverse = np.unique(doc, return_inverse=True)
                    total = np.bincount(inverse, weights=tf)
                    tf = np.minimum(total, TF_MAX).astype(np.uint16)
            doclen[doc] += tf
            if field == "body":                         # only cosine needs norms
                norm2[doc] += (tf * np.log10(n_docs / len(doc))) ** 2
            f_terms.write(term)
            f_doc.write(doc.tobytes())
            f_tf.write(tf.tobytes())
            term_off.append(term_off[-1] + len(term))
            post_off.append(post_off[-1] + len(doc))
    np.save(out / f"{field}.term_off.npy", np.array(term_off, dtype=np.int64))
    np.save(out / f"{field}.post_off.npy", np.array(post_off, dtype=np.int64))
    np.save(out / f"{field}.doclen.npy", doclen.astype(np.uint32))
    if field == "body":
        np.save(out / "body.norm.npy", np.sqrt(norm2).astype(np.float32))
    return field, len(term_off) - 1, post_off[-1]


# ----------------------------------------------------------- step 4: PageRank
def pagerank(edge_files, n, damping=0.85, tol=1e-6, max_iter=100):
    """Random-surfer PageRank (lecture 6).

    Pages without outgoing links (dead ends) spread their rank over all pages.
    Ranks sum to n, so an average page has rank 1. Stops when the mean absolute
    change per page drops below `tol`.
    """
    edges = [np.load(f, mmap_mode="r") for f in edge_files]
    out_degree = np.zeros(n, dtype=np.int64)
    for e in edges:
        out_degree += np.bincount(e[0], minlength=n)
    dead_end = out_degree == 0
    rank = np.ones(n)
    for it in range(1, max_iter + 1):
        share = rank / np.maximum(out_degree, 1)
        incoming = np.zeros(n)
        for e in edges:
            incoming += np.bincount(e[1], weights=share[e[0]], minlength=n)
        new = (1 - damping) + damping * (incoming + rank[dead_end].sum() / n)
        change = np.abs(new - rank).mean()
        rank = new
        if change < tol:
            break
    return rank, it


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--block", type=int, default=30_000_000,
                    help="tokens each process keeps in memory before writing a run")
    ap.add_argument("--stem", action="store_true", help="also build *_stem indexes")
    args = ap.parse_args()

    files = sorted(args.input.glob("*.parquet"))
    if not files:
        ap.error(f"no .parquet files in {args.input}")
    out, tmp = args.output, args.output / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    t0 = time.time()

    def log(msg):
        print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)

    ids, first_doc = build_docstore(files, out)
    n = len(ids)
    log(f"{n:,} pages in {len(files)} files")

    jobs = [(f, first_doc[i], f"{i:03}", out, tmp, args.block, args.stem)
            for i, f in enumerate(files)]
    fields = [f + s for f in FIELDS for s in (("", "_stem") if args.stem else ("",))]
    # A fresh process per file gives its memory back when the file is done.
    with Pool(args.workers, maxtasksperchild=1) as pool:
        for k, (name, rows) in enumerate(pool.imap_unordered(map_file, jobs), 1):
            log(f"map {k}/{len(files)}: {name} ({rows:,} pages)")
    with Pool(min(args.workers, 3)) as pool:
        for field, terms, posts in pool.imap_unordered(
                merge_field, [(f, tmp, out, n) for f in fields]):
            log(f"merged {field}: {terms:,} terms, {posts:,} postings")

    edge_files = sorted(tmp.glob("edges.*.npy"))
    if edge_files:
        rank, iters = pagerank(edge_files, n)
        np.save(out / "pagerank.npy", rank.astype(np.float32))
        log(f"PageRank converged after {iters} iterations")
    (out / "meta.json").write_text(json.dumps({"n_docs": n, "fields": fields}))
    shutil.rmtree(tmp)
    log("done")


if __name__ == "__main__":
    main()
