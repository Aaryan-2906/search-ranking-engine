"""
Lightweight query-understanding layer: spell correction against the catalog's
own vocabulary (not a generic English dictionary -- a query for "labtop"
should correct to "laptop" because that's what's actually in the catalog,
the same idea as e-commerce search using its own product corpus for
correction rather than a general spellchecker) plus a small synonym table.

Measures whether this actually helps: reruns BM25-only retrieval on raw vs.
corrected queries for the typo'd subset and reports the NDCG@10 delta.
"""
import difflib
from collections import Counter

import numpy as np
import pandas as pd

from features import tokenize, BM25, build_features, FEATURE_COLS
from evaluate import evaluate_ranking

SYNONYMS = {
    "phone": "smartphone", "cell": "smartphone", "notebook": "laptop",
    "tv": "monitor", "display": "monitor", "trainers": "sneaker",
    "shoes": "sneaker", "pot": "cookware", "pan": "cookware",
    "rucksack": "backpack", "bag": "backpack", "wristwatch": "watch",
    "espresso": "coffee maker", "brewer": "coffee maker", "seat": "office chair",
}


def build_vocab(catalog: pd.DataFrame) -> Counter:
    vocab = Counter()
    for title in catalog.title:
        vocab.update(tokenize(title))
    return vocab


def correct_token(token: str, vocab: Counter, cutoff: float = 0.75) -> str:
    if token in vocab:
        return token
    matches = difflib.get_close_matches(token, vocab.keys(), n=1, cutoff=cutoff)
    return matches[0] if matches else token


def clean_query(raw_query: str, vocab: Counter) -> str:
    tokens = tokenize(raw_query)
    corrected = [correct_token(t, vocab) for t in tokens]
    expanded = []
    for t in corrected:
        expanded.append(t)
        if t in SYNONYMS:
            expanded.extend(tokenize(SYNONYMS[t]))
    return " ".join(expanded)


if __name__ == "__main__":
    catalog = pd.read_csv("data/catalog.csv")
    queries = pd.read_csv("data/queries.csv")
    judgments = pd.read_csv("data/judgments.csv")

    vocab = build_vocab(catalog)
    queries["understood_query"] = queries["query"].apply(lambda q: clean_query(q, vocab))

    n_changed = (queries["understood_query"] != queries["query"]).sum()
    print(f"query understanding changed {n_changed}/{len(queries)} queries")
    sample = queries[queries["understood_query"] != queries["query"]][["query", "understood_query"]].head(8)
    print(sample.to_string(index=False))

    typo_qids = set(queries[queries.has_typo].query_id)
    typo_judgments = judgments[judgments.query_id.isin(typo_qids)]

    feats_raw, bm25 = build_features(catalog, queries, typo_judgments, query_col="query")
    feats_corrected, _ = build_features(catalog, queries, typo_judgments, bm25=bm25, query_col="understood_query")

    raw_ndcg, raw_mrr, _ = evaluate_ranking(feats_raw, "bm25_score", k=10)
    corr_ndcg, corr_mrr, _ = evaluate_ranking(feats_corrected, "bm25_score", k=10)

    print(f"\nBM25 retrieval quality on the {len(typo_qids)} typo'd queries only:")
    print(f"  raw query        NDCG@10={raw_ndcg:.4f}  MRR@10={raw_mrr:.4f}")
    print(f"  corrected query  NDCG@10={corr_ndcg:.4f}  MRR@10={corr_mrr:.4f}")
    print(f"  lift from query understanding: {(corr_ndcg - raw_ndcg) / raw_ndcg * 100:+.1f}% NDCG@10")

    queries.to_csv("data/queries.csv", index=False)  # persist understood_query for reuse
