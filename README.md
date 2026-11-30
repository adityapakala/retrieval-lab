# Retrieval Lab

**A reproducible comparison of token overlap and BM25 for documentation search.**

The benchmark includes eight synthetic documentation passages and twelve labeled queries. It measures ranking quality on answerable queries and counts how often a ranker returns results for unsupported queries.

## Run the benchmark

Python 3.10+ and the standard library are sufficient.

```sh
python retrieval_lab.py --k 1
python retrieval_lab.py --k 3 --output results.json
```

The JSON includes macro recall, mean reciprocal rank, unsupported queries with results, and the expected and retrieved document IDs for every query. Ranking ties use document IDs to keep runs deterministic.

## Reference run at k = 1

| Ranker | Recall@1 | MRR@1 | Unsupported queries with results |
| --- | ---: | ---: | ---: |
| Token overlap | 0.95 | 1.00 | 1/2 |
| BM25 | 0.95 | 1.00 | 1/2 |

The two-document query accounts for the recall gap. Both rankers find a relevant document first, while a one-result cutoff cannot return both relevant documents. One unsupported query shares a token with the corpus and still returns a result. The benchmark is intentionally small, and the tie does not establish equivalence on larger corpora.
