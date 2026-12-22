"""Quality and speed of every version of `search` on the training queries.

    python -m src.evaluate --index INDEX_DIR --queries queries_train.json --plots results/figures
    python -m src.evaluate ... --tune        # also search for better weights

The quality function is the staff's results_quality: the harmonic mean of
Precision@5 and F1@30. Times are measured inside the process, without network.
"""
import argparse
import csv
import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from src.retrieval.engine import DEFAULT_VERSION, VERSIONS, SearchEngine


# ---- metrics, copied from the staff notebook run_frontend_in_colab.ipynb ----
def precision_at_k(true_list, predicted_list, k):
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(predicted_list) == 0:
        return 0.0
    return round(len([1 for d in predicted_list if d in true_set]) / len(predicted_list), 3)


def recall_at_k(true_list, predicted_list, k):
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(true_set) < 1:
        return 1.0
    return round(len([1 for d in predicted_list if d in true_set]) / len(true_set), 3)


def f1_at_k(true_list, predicted_list, k):
    p = precision_at_k(true_list, predicted_list, k)
    r = recall_at_k(true_list, predicted_list, k)
    if p == 0.0 or r == 0.0:
        return 0.0
    return round(2.0 / (1.0 / p + 1.0 / r), 3)


def results_quality(true_list, predicted_list):
    p5 = precision_at_k(true_list, predicted_list, 5)
    f1_30 = f1_at_k(true_list, predicted_list, 30)
    if p5 == 0.0 or f1_30 == 0.0:
        return 0.0
    return round(2.0 / (1.0 / p5 + 1.0 / f1_30), 3)
# ------------------------------------------------------------------------------


def evaluate(engine, queries, cfg):
    rows = []
    for q, truth in queries.items():
        t = time.perf_counter()
        pred = [wiki_id for wiki_id, _ in engine.search(q, cfg)]
        seconds = time.perf_counter() - t
        rows.append({"query": q, "quality": results_quality(truth, pred),
                     "p5": precision_at_k(truth, pred, 5),
                     "p10": precision_at_k(truth, pred, 10),
                     "f1_30": f1_at_k(truth, pred, 30), "seconds": seconds})
    return rows


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def tune(engine, queries, stemmed, folds=5):
    """Grid search with cross-validation.

    The grid is scored on all folds but one and the winner is tested on the fold
    left out. That held-out score is the honest estimate; the best score on all
    the training queries is optimistic, because the weights were fitted to them.
    """
    grid = [replace(VERSIONS[DEFAULT_VERSION], stemmed=stemmed, w_title=t, w_anchor=a,
                    w_pagerank=p, w_pageviews=v)
            for t, a, p, v in product((0, .25, .5, 1), (0, .25, .5, 1), (0, .15, .3), (0, .15, .3))]
    score = np.array([[r["quality"] for r in evaluate(engine, queries, c)] for c in grid])
    fold = np.arange(len(queries)) % folds
    held_out = np.empty(len(queries))
    for f in range(folds):
        winner = score[:, fold != f].mean(axis=1).argmax()
        held_out[fold == f] = score[winner, fold == f]
    best = score.mean(axis=1).argmax()
    return grid[best], score[best].mean(), held_out.mean()


def plot(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [s["version"] for s in summary]
    for key, label, fmt, file in (
            ("quality", "Mean quality (harmonic mean of P@5 and F1@30)", "%.3f", "quality.png"),
            ("seconds", "Mean retrieval time (seconds)", "%.2f", "time.png")):
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.2))
        bars = ax.barh(names, [s[key] for s in summary], color="#2a78d6", height=0.6)
        ax.bar_label(bars, fmt=fmt, padding=4)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.margins(x=0.12)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / file, dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", default="queries_train.json")
    ap.add_argument("--plots", type=Path, default=Path("results/figures"))
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    queries = json.loads(Path(args.queries).read_text())
    engine = SearchEngine(args.index)
    args.plots.mkdir(parents=True, exist_ok=True)
    has_stem = (Path(args.index) / "body_stem.doc.bin").exists()

    summary, details = [], []
    for name, cfg in VERSIONS.items():
        if cfg.stemmed and not has_stem:
            print(f"{name}: skipped, index built without --stem")
            continue
        rows = evaluate(engine, queries, cfg)
        details += [{"version": name, **r} for r in rows]
        summary.append({"version": name, **{k: mean(rows, k) for k in
                                            ("quality", "p5", "p10", "f1_30", "seconds")}})
        s = summary[-1]
        print(f"{name:18} quality={s['quality']:.3f} P@5={s['p5']:.3f} P@10={s['p10']:.3f} "
              f"F1@30={s['f1_30']:.3f} mean={s['seconds']:.3f}s "
              f"max={max(r['seconds'] for r in rows):.3f}s")
    with open(args.plots / "per_query.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=details[0].keys())
        w.writeheader()
        w.writerows(details)
    plot(summary, args.plots)

    if args.tune:
        for stemmed in ([False, True] if has_stem else [False]):
            cfg, fitted, held_out = tune(engine, queries, stemmed)
            print(f"\nbest weights (stemmed={stemmed}): {cfg}\n"
                  f"  quality on the queries used to fit: {fitted:.3f}\n"
                  f"  cross-validated quality:            {held_out:.3f}")


if __name__ == "__main__":
    main()
