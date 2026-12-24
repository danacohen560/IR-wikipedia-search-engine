# IR-wikipedia-search-engine

A search engine for the English Wikipedia. Final project in Information Retrieval (372-1-4406).

## Files

| File | What it does |
|---|---|
| `notebooks/build_index_gcp.ipynb` | Builds all the indexes, PageRank, page views and page information with Spark |
| `src/search_frontend.py` | The Flask server |
| `src/retrieval/engine.py` | Loads the indexes and ranks the pages |
| `src/utils/tokenizer.py` | Splits text into words and removes stopwords |
| `src/utils/metrics.py` | Quality metrics from the staff notebook |
| `src/evaluate.py` | Measures quality and time of every version, and saves graphs |
| `src/tune_weights.py` | Looks for the best weights for the search |
| `src/inverted_index_gcp.py` | Staff code for reading and writing an index |
| `tests/test_engine.py` | Tests on four small pages with known results |
| `scripts/deploy_gcp.sh` | Commands for running the server on GCP |

To build the index files, set the name of your bucket in the notebook and run all of it on a Dataproc cluster.

## Ranking methods

| Address | Ranking |
|---|---|
| `/search` | BM25 on the body, with weights for the title, anchor text and PageRank |
| `/search_body` | Cosine similarity with tf-idf on the body |
| `/search_title` | Number of different query words in the title |
| `/search_anchor` | Number of different query words in the anchor text |
| `/get_pagerank` | PageRank of each page id |
| `/get_pageview` | Page views of each page id in August 2021 |

## How to run

```
pip install -r requirements.txt
python -m pytest -q
python src/search_frontend.py
python src/evaluate.py
python src/tune_weights.py
```

All the commands except the tests need the index files in a folder called `index`.
