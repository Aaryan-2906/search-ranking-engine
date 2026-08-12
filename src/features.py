"""
Real BM25 over the catalog title corpus (Okapi BM25, k1=1.5, b=0.75) plus
feature engineering for the ranker: BM25 title score, category/brand match,
price, seller rating, review count, recency, and a historical-CTR feature.

Feature values are computed per (query, item) pair and written as a flat
table with `query_id` as the LightGBM group key.
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from generate_data import CATEGORY_SINGULAR


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Standard Okapi BM25 over a corpus of {doc_id: tokens}."""

    def __init__(self, corpus_tokens: dict[int, list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_ids = list(corpus_tokens.keys())
        self.doc_len = {d: len(t) for d, t in corpus_tokens.items()}
        self.avgdl = np.mean(list(self.doc_len.values()))
        self.doc_freqs = {d: Counter(t) for d, t in corpus_tokens.items()}

        df = defaultdict(int)
        for toks in corpus_tokens.values():
            for term in set(toks):
                df[term] += 1
        n_docs = len(corpus_tokens)
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str], doc_id: int) -> float:
        freqs = self.doc_freqs[doc_id]
        dl = self.doc_len[doc_id]
        score = 0.0
        for term in query_tokens:
            if term not in freqs:
                continue
            f = freqs[term]
            idf = self.idf.get(term, 0.0)
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * (f * (self.k1 + 1)) / denom
        return score


def build_features(catalog: pd.DataFrame, queries: pd.DataFrame,
                   judgments: pd.DataFrame, bm25: BM25 | None = None,
                   query_col: str = "query") -> tuple[pd.DataFrame, BM25]:
    """
    Returns a flat DataFrame: one row per (query_id, item_id) with feature
    columns + relevance label, sorted by query_id (required for LightGBM's
    group-based ranking objective).
    """
    catalog_idx = catalog.set_index("item_id")
    corpus_tokens = {row.item_id: tokenize(row.title) for row in catalog.itertuples()}
    if bm25 is None:
        bm25 = BM25(corpus_tokens)

    query_lookup = queries.set_index("query_id")
    rows = []
    for jrow in judgments.itertuples():
        item = catalog_idx.loc[jrow.item_id]
        q_text = query_lookup.loc[jrow.query_id, query_col]
        q_tokens = tokenize(q_text)

        bm25_score = bm25.score(q_tokens, jrow.item_id)
        title_tokens = set(corpus_tokens[jrow.item_id])
        token_overlap = len(set(q_tokens) & title_tokens) / max(len(q_tokens), 1)
        brand_match = int(item.brand.lower() in q_text.lower())
        category_token = CATEGORY_SINGULAR[item.category]
        category_match = int(category_token in q_text.lower() or
                              any(tok in q_text.lower() for tok in category_token.split()))

        rows.append({
            "query_id": jrow.query_id,
            "item_id": jrow.item_id,
            "bm25_score": bm25_score,
            "token_overlap": token_overlap,
            "brand_match": brand_match,
            "category_match": category_match,
            "price": item.price,
            "log_price": np.log1p(item.price),
            "seller_rating": item.seller_rating,
            "log_num_reviews": np.log1p(item.num_reviews),
            "listing_age_days": item.listing_age_days,
            "historical_ctr": item.historical_ctr,
            "title_length": len(title_tokens),
            "relevance": jrow.relevance,
        })

    df = pd.DataFrame(rows).sort_values("query_id").reset_index(drop=True)
    return df, bm25


FEATURE_COLS = [
    "bm25_score", "token_overlap", "brand_match", "category_match",
    "price", "log_price", "seller_rating", "log_num_reviews",
    "listing_age_days", "historical_ctr", "title_length",
]

if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)

    catalog = pd.read_csv("data/catalog.csv")
    queries = pd.read_csv("data/queries.csv")
    judgments = pd.read_csv("data/judgments.csv")

    feats, bm25 = build_features(catalog, queries, judgments, query_col="query")
    feats.to_csv("data/features.csv", index=False)
    print(f"feature table: {feats.shape}")
    print(feats[FEATURE_COLS + ["relevance"]].describe().T[["mean", "std", "min", "max"]])
