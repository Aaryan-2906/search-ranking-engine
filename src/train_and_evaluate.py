"""
Trains two models on the same features and compares them on held-out queries:

  1. Baseline: pointwise LightGBM regressor trained to predict the relevance
     grade directly (MSE loss). This is what most people build first --
     it optimizes the wrong objective for ranking (squared error on the
     grade, not the order of items within a query).

  2. LambdaMART: LightGBM's `lambdarank` objective, trained on the same
     features but grouped by query_id, optimizing NDCG directly via
     pairwise gradients weighted by the change in NDCG a swap would cause.

Split is by query_id (not row), so no query leaks between train/test --
leaking rows from the same query would let the model implicitly memorize
query-specific patterns instead of learning generalizable features.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split

from evaluate import evaluate_ranking
from features import FEATURE_COLS


def split_by_query(df, test_size=0.25, seed=42):
    query_ids = df.query_id.unique()
    train_qids, test_qids = train_test_split(query_ids, test_size=test_size, random_state=seed)
    return df[df.query_id.isin(train_qids)].copy(), df[df.query_id.isin(test_qids)].copy()


def get_group_sizes(df):
    """LightGBM's ranking API wants group sizes (#rows per query), and the
    df must already be sorted by query_id -- build_features() guarantees this."""
    return df.groupby("query_id", sort=False).size().values


def train_baseline(train_df):
    model = lgb.LGBMRegressor(
        objective="regression", n_estimators=300, learning_rate=0.05,
        num_leaves=31, min_child_samples=10, random_state=42, verbosity=-1,
    )
    model.fit(train_df[FEATURE_COLS], train_df.relevance)
    return model


def train_lambdamart(train_df, valid_df):
    train_groups = get_group_sizes(train_df)
    valid_groups = get_group_sizes(valid_df)
    model = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        min_child_samples=10, random_state=42, verbosity=-1,
    )
    model.fit(
        train_df[FEATURE_COLS], train_df.relevance, group=train_groups,
        eval_set=[(valid_df[FEATURE_COLS], valid_df.relevance)],
        eval_group=[valid_groups],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return model


if __name__ == "__main__":
    import os
    os.makedirs("output", exist_ok=True)

    feats = pd.read_csv("data/features.csv").sort_values("query_id").reset_index(drop=True)
    train_df, test_df = split_by_query(feats, test_size=0.25)
    train_df, valid_df = split_by_query(train_df, test_size=0.15)
    train_df = train_df.sort_values("query_id").reset_index(drop=True)
    valid_df = valid_df.sort_values("query_id").reset_index(drop=True)
    test_df = test_df.sort_values("query_id").reset_index(drop=True)

    print(f"train queries: {train_df.query_id.nunique()} ({len(train_df)} rows)")
    print(f"valid queries: {valid_df.query_id.nunique()} ({len(valid_df)} rows)")
    print(f"test  queries: {test_df.query_id.nunique()} ({len(test_df)} rows)")

    # --- baseline ---
    baseline = train_baseline(train_df)
    test_df["baseline_score"] = baseline.predict(test_df[FEATURE_COLS])
    b_ndcg, b_mrr, _ = evaluate_ranking(test_df, "baseline_score", k=10)

    # --- BM25-only reference (no learned model at all) ---
    bm25_ndcg, bm25_mrr, _ = evaluate_ranking(test_df, "bm25_score", k=10)

    # --- LambdaMART ---
    ranker = train_lambdamart(train_df, valid_df)
    test_df["ranker_score"] = ranker.predict(test_df[FEATURE_COLS])
    r_ndcg, r_mrr, per_query = evaluate_ranking(test_df, "ranker_score", k=10)

    print("\n--- Test-set results (held-out queries) ---")
    print(f"{'Model':<28} {'NDCG@10':>10} {'MRR@10':>10}")
    print(f"{'BM25 only (no ML)':<28} {bm25_ndcg:>10.4f} {bm25_mrr:>10.4f}")
    print(f"{'Pointwise regressor':<28} {b_ndcg:>10.4f} {b_mrr:>10.4f}")
    print(f"{'LambdaMART':<28} {r_ndcg:>10.4f} {r_mrr:>10.4f}")

    lift_vs_bm25 = (r_ndcg - bm25_ndcg) / bm25_ndcg * 100
    lift_vs_baseline = (r_ndcg - b_ndcg) / b_ndcg * 100
    print(f"\nLambdaMART NDCG@10 lift vs BM25-only:            {lift_vs_bm25:+.1f}%")
    print(f"LambdaMART NDCG@10 lift vs pointwise regressor:  {lift_vs_baseline:+.1f}%")

    importances = pd.Series(ranker.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    importances.name = "importance"
    importances.index.name = "feature"
    print("\nLambdaMART feature importances (split-count based):")
    print(importances.to_string())

    test_df.to_csv("output/test_predictions.csv", index=False)
    per_query.to_csv("output/per_query_ndcg.csv", index=False)
    importances.to_csv("output/feature_importances.csv")

    import json
    with open("output/results_summary.json", "w") as f:
        json.dump({
            "bm25_only": {"ndcg10": bm25_ndcg, "mrr10": bm25_mrr},
            "pointwise_regressor": {"ndcg10": b_ndcg, "mrr10": b_mrr},
            "lambdamart": {"ndcg10": r_ndcg, "mrr10": r_mrr},
            "lift_vs_bm25_pct": lift_vs_bm25,
            "lift_vs_pointwise_pct": lift_vs_baseline,
            "n_train_queries": int(train_df.query_id.nunique()),
            "n_test_queries": int(test_df.query_id.nunique()),
        }, f, indent=2)
