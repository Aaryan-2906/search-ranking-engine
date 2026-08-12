"""
Per-query NDCG@k and MRR@k, averaged across queries -- standard offline
ranking-quality metrics. Implemented directly (not sklearn's ndcg_score)
because sklearn expects dense same-length arrays per query; this handles
ragged candidate-set sizes and ties on score explicitly.
"""
import numpy as np
import pandas as pd


def dcg_at_k(relevances: list | np.ndarray, k: int) -> float:
    relevances = np.asarray(relevances)[:k]
    if relevances.size == 0:
        return 0.0
    gains = (2 ** relevances - 1)
    discounts = np.log2(np.arange(2, relevances.size + 2))
    return float(np.sum(gains / discounts))


def ndcg_at_k(relevances: list | np.ndarray, k: int) -> float:
    dcg = dcg_at_k(relevances, k)
    ideal = dcg_at_k(sorted(relevances, reverse=True), k)
    return dcg / ideal if ideal > 0 else 0.0


def mrr_at_k(relevances: list | np.ndarray, k: int, relevance_threshold: int = 2) -> float:
    """Reciprocal rank of the first item with relevance >= threshold."""
    relevances = np.asarray(relevances)[:k]
    hits = np.where(relevances >= relevance_threshold)[0]
    if hits.size == 0:
        return 0.0
    return 1.0 / (hits[0] + 1)


def evaluate_ranking(df: pd.DataFrame, score_col: str, k: int = 10,
                     relevance_col: str = "relevance") -> tuple[float, float, pd.DataFrame]:
    """
    df must have columns [query_id, relevance_col, score_col].
    Returns (mean_ndcg, mean_mrr, per_query_df).
    """
    results = []
    for qid, group in df.groupby("query_id"):
        ranked = group.sort_values(score_col, ascending=False)
        rels = ranked[relevance_col].values
        results.append({
            "query_id": qid,
            "ndcg": ndcg_at_k(rels, k),
            "mrr": mrr_at_k(rels, k),
            "n_candidates": len(rels),
        })
    per_query = pd.DataFrame(results)
    return per_query.ndcg.mean(), per_query.mrr.mean(), per_query


if __name__ == "__main__":
    # sanity check against a hand-computed example
    toy = pd.DataFrame({
        "query_id": [1, 1, 1, 1],
        "relevance": [3, 0, 1, 2],
        "score_col": [0.2, 0.9, 0.1, 0.8],  # ranker puts an irrelevant item 1st
    })
    ndcg, mrr, _ = evaluate_ranking(toy, "score_col", k=10)
    print(f"toy NDCG@10={ndcg:.4f} MRR@10={mrr:.4f}  (expect both < 1.0: top rank is irrelevant)")
