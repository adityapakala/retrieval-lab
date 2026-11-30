"""Compare lexical retrieval algorithms on a small synthetic documentation corpus."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

CORPUS = {
    "auth": "Authentication: API clients send a bearer access token. Rotate the token after expiration.",
    "refresh": "Token refresh: exchange a refresh token for a new access token before access token expiration.",
    "timeouts": "Timeouts: set the request deadline in milliseconds. The server stops work when the deadline expires.",
    "retries": "Retries: use exponential backoff with jitter for temporary errors. Limit the number of retries.",
    "dedupe": "Idempotency: attach a unique operation key so retried writes do not create duplicate orders.",
    "queue": "Queue workers: acknowledge jobs after processing. Unacknowledged jobs become visible when the lease expires.",
    "logging": "Logging: propagate a trace identifier through workers and HTTP requests. Use it to correlate logs.",
    "paging": "Pagination: send the cursor from the response to fetch the next page of records.",
}

QUERIES = (
    ("rotate bearer token", {"auth"}),
    ("exchange refresh token", {"refresh"}),
    ("request deadline milliseconds", {"timeouts"}),
    ("backoff jitter", {"retries"}),
    ("avoid duplicate orders on retried writes", {"dedupe"}),
    ("acknowledge jobs after processing", {"queue"}),
    ("correlate logs with a trace identifier", {"logging"}),
    ("fetch next page with cursor", {"paging"}),
    ("retry after temporary errors without duplicate writes", {"dedupe", "retries"}),
    ("when does an unacknowledged job lease expire", {"queue"}),
    ("jwt signing key", set()),
    ("download invoices", set()),
)


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


class Index:
    def __init__(self, corpus):
        self.documents = {name: Counter(tokens(text)) for name, text in corpus.items()}
        self.lengths = {name: sum(counts.values()) for name, counts in self.documents.items()}
        self.avg_length = sum(self.lengths.values()) / len(self.lengths) if corpus else 1
        self.df = Counter(term for counts in self.documents.values() for term in counts)

    def rank(self, query, method):
        terms = set(tokens(query))
        rankings = []
        for name, counts in self.documents.items():
            matching = sorted(terms & counts.keys())
            if not matching:
                continue
            if method == "overlap":
                score = len(matching)
            else:
                length_factor = 1.2 * (0.25 + 0.75 * self.lengths[name] / self.avg_length)
                score = sum(
                    math.log1p((len(self.documents) - self.df[term] + 0.5) / (self.df[term] + 0.5))
                    * counts[term] * 2.2 / (counts[term] + length_factor)
                    for term in matching
                )
            rankings.append((name, score))
        return sorted(rankings, key=lambda entry: (-entry[1], entry[0]))


def evaluate(index, queries, method, k):
    results = []
    for query, relevant in queries:
        ranking = [name for name, _ in index.rank(query, method)[:k]]
        hits = [name in relevant for name in ranking]
        results.append({
            "query": query, "expected": sorted(relevant), "retrieved": ranking,
            "recall": sum(hits) / len(relevant) if relevant else None,
            "reciprocal_rank": next((1 / i for i, hit in enumerate(hits, start=1) if hit), 0)
            if relevant else None,
        })
    answerable = [row for row in results if row["expected"]]
    unanswerable = [row for row in results if not row["expected"]]
    return {
        "k": k,
        "recall": math.fsum(row["recall"] for row in answerable) / len(answerable),
        "mrr": math.fsum(row["reciprocal_rank"] for row in answerable) / len(answerable),
        "unanswerable_queries_with_results": sum(bool(row["retrieved"]) for row in unanswerable),
        "unanswerable_queries": len(unanswerable),
        "queries": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    index = Index(CORPUS)
    report = {method: evaluate(index, QUERIES, method, args.k)
              for method in ("overlap", "bm25")}
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
