# IR-wikipedia-search-engine

Search engine over the full English Wikipedia, for the course Information Retrieval 372-1-4406.

## Structure

| File | What it does |
|---|---|
| `src/utils/tokenizer.py` | Staff tokenizer and stopwords, used for both pages and queries; optional Porter stemming |
| `src/indexing/build_index.py` | Builds the body, title and anchor indexes and PageRank from the parquet files |
| `src/indexing/build_pageviews.py` | Adds August 2021 page views |
| `src/indexing/inverted_index_gcp.py` | Staff index code, kept for reference; the engine does not use it |
| `src/retrieval/index_store.py` | Reads the index from disk (memory mapped); page ids, titles, PageRank, views |
| `src/retrieval/engine.py` | The ranking methods and the versions of `search` |
| `src/search_frontend.py` | Flask server, the staff skeleton calling the engine |
| `src/evaluate.py` | Quality and time per version, plots, weight tuning with cross-validation |
| `tests/` | Compares the engine with direct calculations on a small random corpus |
| `scripts/deploy_gcp.sh` | Commands for building the index and running the server on GCP |

## How a query is answered

1. The query is tokenized exactly like the pages were.
2. For every query word, its posting list (page number, term frequency) is read from disk.
3. Scores are added up in one array with a cell per page, so only pages containing a query word are touched.
4. The 100 best pages are picked with a partial sort.

Results are not cached and no external service is called.

| Endpoint | Ranking |
|---|---|
| `/search` | BM25 on the body, combined with title, anchor and popularity (weights in `src/retrieval/engine.py`) |
| `/search_body` | Cosine similarity of tf-idf vectors on the body, top 100 |
| `/search_title`, `/search_anchor` | Number of distinct query words; ties ordered by PageRank |
| `/get_pagerank`, `/get_pageview` | Values for a posted list of page ids; 0 for an unknown id |

## Running

```
pip install -r requirements.txt
python -m pytest -q
python -m src.indexing.build_index --input parquet/ --output index/ --stem
python -m src.indexing.build_pageviews pageviews-202108-user.bz2 index/
python -m src.evaluate --index index/ --queries queries_train.json --tune
INDEX_DIR=index python -m src.search_frontend
```

`queries_train.json` comes from the course site and is not included here.
