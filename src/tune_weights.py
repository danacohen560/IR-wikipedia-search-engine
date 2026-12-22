"""Looks for the best weights for the search, using the training queries.

    python src/tune_weights.py

The same idea as in Assignment 4: choose the weights on 20 training queries, and
check them on 10 other queries that were not used to choose them.
"""
import argparse
import json
import random

from evaluate import evaluate
from retrieval.engine import SearchEngine


def average_quality(engine, queries, weights):
    rows = evaluate(engine, queries, weights)
    return sum(row["quality"] for row in rows) / len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="index")
    parser.add_argument("--queries", default="queries_train.json")
    args = parser.parse_args()

    with open(args.queries) as file:
        queries = list(json.load(file).items())
    random.seed(1)      # the same split in every run
    random.shuffle(queries)
    train, test = dict(queries[:20]), dict(queries[20:])
    engine = SearchEngine(args.index)

    # Find the best weights on the training set
    best_quality = -1
    best_weights = None
    for title in [0, 0.25, 0.5, 1]:
        for anchor in [0, 0.25, 0.5, 1]:
            for pagerank in [0, 0.15, 0.3]:
                for pageviews in [0, 0.15, 0.3]:
                    weights = {"body": 1, "title": title, "anchor": anchor,
                               "pagerank": pagerank, "pageviews": pageviews}
                    quality = average_quality(engine, train, weights)
                    if quality > best_quality:
                        best_quality = quality
                        best_weights = weights

    print("best weights:", best_weights)
    print("quality on the 20 training queries:", round(best_quality, 3))
    print("quality on the 10 test queries:",
          round(average_quality(engine, test, best_weights), 3))


if __name__ == "__main__":
    main()
