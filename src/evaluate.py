"""Measures the quality and the time of every version of the engine.

    python src/evaluate.py

Saves a table with the result of every query, and the two graphs for the report.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # save graphs to files, without opening a window
import matplotlib.pyplot as plt
import pandas as pd

from retrieval.engine import VERSIONS, SearchEngine
from utils.metrics import f1_at_k, precision_at_k, results_quality


def evaluate(engine, queries, weights):
    """Runs all the queries with these weights. Returns a list with one row per query."""
    rows = []
    for query, true_ids in queries.items():
        start = time.time()
        results = engine.search(query, weights)
        seconds = time.time() - start

        predicted_ids = [wiki_id for wiki_id, title in results]
        rows.append({
            "query": query,
            "quality": results_quality(true_ids, predicted_ids),
            "P@5": precision_at_k(true_ids, predicted_ids, 5),
            "P@10": precision_at_k(true_ids, predicted_ids, 10),
            "F1@30": f1_at_k(true_ids, predicted_ids, 30),
            "seconds": seconds,
        })
    return rows


def save_graph(values, title, path):
    graph = values.plot.barh(figsize=(8, 4), title=title)
    graph.bar_label(graph.containers[0], fmt="%.3f")
    graph.invert_yaxis()       # version 1 at the top
    graph.set_ylabel("")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="index")
    parser.add_argument("--queries", default="queries_train.json")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    with open(args.queries) as file:
        queries = json.load(file)
    engine = SearchEngine(args.index)

    rows = []
    for name, weights in VERSIONS.items():
        for row in evaluate(engine, queries, weights):
            rows.append({"version": name, **row})

    table = pd.DataFrame(rows)
    averages = table.drop(columns="query").groupby("version").mean()
    print(averages.round(3))
    print("slowest query:", round(table["seconds"].max(), 3), "seconds")

    (args.output / "figures").mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "all_queries.csv", index=False)
    save_graph(averages["quality"], "Average quality of each version",
               args.output / "figures" / "quality.png")
    save_graph(averages["seconds"], "Average retrieval time of each version (seconds)",
               args.output / "figures" / "time.png")


if __name__ == "__main__":
    main()
