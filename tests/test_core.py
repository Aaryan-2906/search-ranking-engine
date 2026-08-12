"""
Unit tests for the core ranking components: evaluation metrics, BM25, feature
engineering, and IPS propensity computation.

Run from the project root:
    python -m pytest tests/ -v
"""
import sys
import os
import numpy as np
import pandas as pd

# Ensure src/ is importable when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluate import dcg_at_k, ndcg_at_k, mrr_at_k, evaluate_ranking
from features import BM25, tokenize
from ips_eval import softmax_propensities


# ─── Evaluation metrics ─────────────────────────────────────────────────────

class TestDCG:
    def test_perfect_ranking(self):
        """DCG of a perfectly sorted list equals IDCG."""
        rels = [3, 2, 1, 0]
        assert dcg_at_k(rels, 4) == dcg_at_k(sorted(rels, reverse=True), 4)

    def test_empty(self):
        assert dcg_at_k([], 5) == 0.0

    def test_k_larger_than_list(self):
        """k > len(rels) should not crash, just use available items."""
        rels = [3, 1]
        result = dcg_at_k(rels, 100)
        assert result > 0

    def test_known_value(self):
        """Hand-computed: DCG@3 of [3, 2, 1] = (2^3-1)/log2(2) + (2^2-1)/log2(3) + (2^1-1)/log2(4)
           = 7/1 + 3/1.585 + 1/2 = 7 + 1.8928 + 0.5 = 9.3928"""
        rels = [3, 2, 1]
        expected = 7.0 / np.log2(2) + 3.0 / np.log2(3) + 1.0 / np.log2(4)
        assert abs(dcg_at_k(rels, 3) - expected) < 1e-6


class TestNDCG:
    def test_perfect_ranking_is_1(self):
        rels = [3, 2, 1, 0]
        assert ndcg_at_k(rels, 4) == 1.0

    def test_worst_ranking_lt_1(self):
        rels = [0, 1, 2, 3]  # reverse of ideal
        assert ndcg_at_k(rels, 4) < 1.0

    def test_all_zeros(self):
        """All-zero relevance → NDCG = 0 (ideal DCG = 0)."""
        assert ndcg_at_k([0, 0, 0], 3) == 0.0

    def test_single_relevant(self):
        """Single relevant item at rank 1 → NDCG = 1.0."""
        assert ndcg_at_k([3], 1) == 1.0


class TestMRR:
    def test_relevant_at_rank_1(self):
        assert mrr_at_k([3, 0, 0], 3) == 1.0

    def test_relevant_at_rank_2(self):
        assert mrr_at_k([0, 2, 0], 3) == 0.5

    def test_no_relevant(self):
        assert mrr_at_k([0, 1, 0], 3) == 0.0  # threshold=2, so grade 1 doesn't count

    def test_threshold_respected(self):
        assert mrr_at_k([1, 1, 1], 3, relevance_threshold=2) == 0.0
        assert mrr_at_k([1, 1, 1], 3, relevance_threshold=1) == 1.0


class TestEvaluateRanking:
    def test_integration(self):
        df = pd.DataFrame({
            "query_id": [1, 1, 1, 2, 2, 2],
            "relevance": [3, 0, 1, 2, 3, 0],
            "score":     [0.9, 0.1, 0.5, 0.8, 0.9, 0.1],
        })
        ndcg, mrr, per_query = evaluate_ranking(df, "score", k=10)
        assert 0 < ndcg <= 1.0
        assert 0 < mrr <= 1.0
        assert len(per_query) == 2


# ─── BM25 ───────────────────────────────────────────────────────────────────

class TestBM25:
    def test_exact_match_scores_higher(self):
        corpus = {
            0: ["galaxy", "smartphone", "pro"],
            1: ["laptop", "thinkpad", "ultra"],
            2: ["headphone", "wireless", "noise"],
        }
        bm25 = BM25(corpus)
        assert bm25.score(["smartphone"], 0) > bm25.score(["smartphone"], 1)

    def test_no_match_is_zero(self):
        corpus = {0: ["apple", "banana"], 1: ["cherry", "date"]}
        bm25 = BM25(corpus)
        assert bm25.score(["xyz"], 0) == 0.0

    def test_idf_penalizes_common_terms(self):
        """A term in all docs should have low IDF."""
        corpus = {0: ["the", "cat"], 1: ["the", "dog"], 2: ["the", "bird"]}
        bm25 = BM25(corpus)
        # "the" is in all 3 docs → very low IDF
        # "cat" is in 1 doc → higher IDF
        assert bm25.idf["the"] < bm25.idf["cat"]


class TestTokenize:
    def test_lowercase(self):
        assert tokenize("Hello WORLD") == ["hello", "world"]

    def test_strips_punctuation(self):
        assert tokenize("it's a test!") == ["it", "s", "a", "test"]

    def test_empty(self):
        assert tokenize("") == []


# ─── IPS / Propensities ─────────────────────────────────────────────────────

class TestSoftmaxPropensities:
    def test_sums_to_one(self):
        scores = np.array([1.0, 2.0, 3.0, 0.5])
        probs = softmax_propensities(scores, temperature=1.0)
        assert abs(probs.sum() - 1.0) < 1e-9

    def test_higher_score_higher_prob(self):
        scores = np.array([1.0, 5.0, 3.0])
        probs = softmax_propensities(scores, temperature=0.5)
        assert probs[1] > probs[2] > probs[0]

    def test_low_temperature_is_peaky(self):
        scores = np.array([1.0, 2.0, 3.0])
        probs_low = softmax_propensities(scores, temperature=0.05)
        probs_high = softmax_propensities(scores, temperature=5.0)
        # Low temp → max prob should be closer to 1
        assert probs_low.max() > probs_high.max()

    def test_uniform_scores_give_uniform_probs(self):
        scores = np.array([5.0, 5.0, 5.0])
        probs = softmax_propensities(scores, temperature=1.0)
        np.testing.assert_allclose(probs, [1 / 3, 1 / 3, 1 / 3], atol=1e-7)

    def test_all_zeros(self):
        scores = np.array([0.0, 0.0, 0.0])
        probs = softmax_propensities(scores)
        np.testing.assert_allclose(probs, [1 / 3, 1 / 3, 1 / 3], atol=1e-7)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
