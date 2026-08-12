# Search Ranking Engine

A learning-to-rank system for e-commerce product search: real Okapi BM25 retrieval,
a LambdaMART ranker trained on top of it (LightGBM), a query-understanding layer
for typo'd/colloquial queries, and — the uncommon part — **counterfactual
(off-policy) evaluation via Inverse Propensity Scoring**, which estimates whether
a new ranker would actually perform better in production *without deploying it*,
using only logged clicks from the current policy.

## Why this exists

Most portfolio ranking projects stop at "trained a model, got a metric." Two things
here go further: (1) the ranker is validated against a genuinely competitive
lexical-only baseline (BM25) rather than only a weaker pointwise model, and (2) the
project includes the piece that production ranking teams actually have to solve and
most student projects never touch — deciding whether to ship a new ranker using only
the clicks the *old* ranker generated, because you don't get to see how users would
have responded to results you never showed them.

## Industry relevance

eBay's search ranking stack uses LambdaMART-style learning-to-rank models over
BM25/retrieval candidates, evaluated via offline metrics and off-policy methods
before deployment. This project implements the same architecture at small scale —
including the counterfactual evaluation that production ranking teams at eBay,
Amazon, and Google use to decide whether to ship model changes without running
live A/B tests.

## Results (held-out test queries, 88 of 350, never seen in training)

| Model | NDCG@10 | MRR@10 |
|---|---|---|
| BM25 only (no ML) | 0.7435 | 0.9716 |
| Pointwise regressor (LightGBM, MSE on relevance grade) | 0.7790 | 0.9527 |
| **LambdaMART** (LightGBM, `lambdarank` objective) | **0.7928** | 0.9593 |

- **LambdaMART beats BM25-only by +6.6% NDCG@10** and the pointwise regressor by +1.8%.
- BM25 wins on MRR — it's very good at getting *one* relevant item into the top
  spot (lexical/brand match is a strong top-1 signal), but LambdaMART produces a
  better *overall* ranking, which is what NDCG measures and what actually matters
  for a results page, not a single top pick.
- Query understanding (spell correction against the catalog's own vocabulary +
  synonym expansion) lifts BM25 retrieval on typo'd queries specifically by
  **+2.7% NDCG@10** (0.7402 → 0.7598).

<p align="center">
  <img src="docs/figures/model_comparison.png" alt="Model comparison bar chart" width="700">
</p>

Feature importances (split-count based) confirm *why* LambdaMART wins: the top
drivers are `listing_age_days`, `seller_rating`, and `log_num_reviews` — quality
signals BM25 structurally cannot see because they aren't in the title text.
`bm25_score` itself ranks 7th of 11 features. This isn't incidental — the synthetic
relevance labels are explicitly constructed so that two items can look identical to
lexical matching but differ in true relevance because one is a well-reviewed,
well-rated listing and the other is thin. See `_quality_score()` in
`src/generate_data.py`.

<p align="center">
  <img src="docs/figures/feature_importance.png" alt="Feature importance chart" width="700">
</p>

Per-query NDCG@10 distribution shows LambdaMART consistently outperforms BM25
across queries, not just on average — the median and interquartile range both shift
upward:

<p align="center">
  <img src="docs/figures/per_query_ndcg.png" alt="Per-query NDCG distribution" width="600">
</p>

## Counterfactual evaluation (the uncommon part)

A real search team doesn't get held-out relevance judgments for a new ranker before
shipping it — only logged clicks from whatever was actually shown to users, which is
subject to selection bias (you only see clicks on things you already chose to show).
This project simulates that setting end-to-end:

1. **Logging policy**: a simple popularity ranker (rank by `historical_ctr`) picks
   one item per query stochastically via softmax — deliberately *not* deterministic,
   because a fully deterministic logging policy gives zero propensity to anything it
   never showed, making off-policy evaluation of a different policy impossible by
   construction.
2. **Simulated clicks**: proportional to the item's true relevance grade.
3. **IPS estimate**: reweight each logged click by `π_new(item) / π_logging(item)` to
   estimate what a new policy's click rate *would have been*, never showing it to a
   real user. Self-normalized IPS (SNIPS) is included alongside naive IPS — SNIPS
   divides by the sum of weights instead of N, which is the standard variance-reduction
   fix used in practice.
4. **Validation**: since this is a simulation, the true NDCG ranking is known — which
   the estimator normally would *not* have access to. Both naive IPS and SNIPS
   correctly recover that **LambdaMART's induced ranking outperforms BM25's**, using
   only 13,200 simulated logged clicks and no relevance judgments.

```
Policy                       IPS     SNIPS       ESS   ESS %
BM25-only                 0.0551    0.6597       205    1.6%
Pointwise regressor       0.0490    0.6221       222    1.7%
LambdaMART                0.0575    0.6606       221    1.7%

Ground truth: LambdaMART beats BM25-only?  True
Naive IPS agrees?  True
SNIPS agrees?      True
```

<p align="center">
  <img src="docs/figures/ips_comparison.png" alt="IPS/SNIPS off-policy evaluation" width="800">
</p>

**A real finding, not a footnote**: effective sample size (ESS) — the standard
diagnostic for whether an IPS estimate is trustworthy — comes out low (~1.7%) here
for *every* policy. That's not a bug; it's the direct consequence of using a
near-deterministic (low-temperature) logging policy, which is realistic (production
rankers mostly aren't heavily randomized) but means most of the 13,200 logged
impressions carry almost no information about what a different policy would have
done. I swept the softmax temperature (`src/ips_eval.py`) and found the standard
bias-variance trade-off directly: raising temperature (more logging-policy
randomization) raises ESS substantially — up to ~80% — but also makes the *policies*
converge toward indistinguishable near-uniform choices, at which point IPS stops
correctly ranking them at all. The practical takeaway matches what production teams
actually do: **you need deliberate exploration/randomization in a serving policy to
make future off-policy evaluation trustworthy**, and there's a real cost (worse
short-term relevance from randomization) to buy that future evaluability.

## Architecture

```
Query → [Query Understanding] → corrected/expanded query
             ↓
       [BM25 retrieval]  ← real Okapi BM25 (k1=1.5, b=0.75) over catalog titles
             ↓
     [Feature engineering] → bm25_score, token_overlap, brand/category match,
                              price, seller_rating, num_reviews, listing_age,
                              historical_ctr, title_length
             ↓
      [LambdaMART ranker] ← LightGBM `lambdarank`, trained on query-grouped
                             pairwise NDCG gradients
             ↓
        Ranked results
```

Offline, in parallel: `[Counterfactual eval]` — simulates a logging policy and
logged clicks, estimates any candidate ranker's value via IPS/SNIPS without
re-running retrieval against real users.

## Data

No public e-commerce search-relevance dataset (Amazon ESCI, etc.) is reachable from
this environment's network allowlist, so `src/generate_data.py` builds a structurally
realistic substitute instead of using a toy/random one:

- **Catalog**: 2,000 products across 10 categories (smartphones, laptops,
  headphones, sneakers, cookware, backpacks, watches, monitors, coffee makers,
  office chairs), each with brand, title, price, seller rating, review count,
  listing age, and a historical CTR feature.
- **Queries**: 350 queries, 35% brand-specific, 20% with an injected typo
  (`labtop`, `coffe maker`, `headfone`, ...).
- **Relevance judgments**: 14,000 query-item pairs, graded 0–3 (Irrelevant /
  Complement / Substitute / Exact) — the same 4-grade scheme used in the real
  Amazon ESCI dataset — from category/brand/lexical match **adjusted by a quality
  signal invisible to lexical matching** (see above). Label noise is injected at 7–10%.

This is a substitute for real logged search data, not a claim that synthetic data
generalizes to production traffic — the point of this project is the ranking
methodology and the counterfactual evaluation framework, both of which are
dataset-agnostic and would be applied identically to real ESCI-style data or real
logs.

## Project structure

```
search-ranking-engine/
├── src/
│   ├── generate_data.py       # synthetic catalog, queries, relevance judgments
│   ├── features.py            # BM25 implementation + feature engineering
│   ├── train_and_evaluate.py  # pointwise baseline + LambdaMART, NDCG@10/MRR@10
│   ├── evaluate.py            # NDCG@k, MRR@k (implemented directly, not sklearn)
│   ├── query_understanding.py # catalog-vocabulary spell correction + synonyms
│   ├── ips_eval.py            # counterfactual evaluation: IPS + SNIPS + ESS
│   ├── visualize.py           # publication-quality charts (model comparison, feature importance, IPS)
│   └── main.py                # runs the full pipeline end-to-end
├── tests/
│   └── test_core.py           # unit tests for eval metrics, BM25, IPS propensities
├── docs/figures/              # charts committed for README (regenerated by visualize.py)
├── data/                      # generated catalog/queries/judgments/features (gitignored)
├── output/                    # predictions, per-query metrics, results JSON (gitignored)
├── requirements.txt
└── LICENSE
```

## Running it

```bash
pip install -r requirements.txt
python src/main.py              # runs the full pipeline, prints all results + charts
```

Or individually:
```bash
python src/generate_data.py
python src/features.py
python src/train_and_evaluate.py
python src/query_understanding.py
python src/ips_eval.py
python src/visualize.py         # generates output/figures/*.png
```

Run tests:
```bash
pip install pytest
python -m pytest tests/ -v
```

## Limitations / what I'd do next

- **Synthetic data ceiling**: the catalog/query generator is designed to produce a
  realistic *structure* (lexical + quality-based relevance, typo'd queries, brand
  specificity), but it can't capture the long-tail messiness of real query logs
  (multi-intent queries, session context, seasonality). The methodology carries over;
  the specific numbers wouldn't.
- **Query understanding is intentionally simple**: catalog-vocabulary spell
  correction (`difflib`) + a hand-built synonym table. A production system would use
  a learned query-normalization model, ideally trained on real query reformulation
  logs (query A followed by query B in the same session is strong evidence they're
  near-synonyms).
- **IPS assumes accurate propensity logging**: real systems often log approximate or
  noisy propensities (or need to estimate them post-hoc, itself an active research
  problem). The clean propensities here are a simplification.
- **Single-slot (top-1) counterfactual formulation**: `ips_eval.py` evaluates "which
  item goes in slot 1" as a contextual-bandit action rather than importance-weighting
  a full ranked list, specifically to keep the propensity well-defined (see the
  docstring in `simulate_logged_data` for why full-list IPS needs rank-conditional
  propensities to stay unbiased, which is a common source of silently-biased
  implementations). Extending to full-list slate evaluation (e.g. IPS with a
  position-bias model per rank, or a doubly-robust estimator) is the natural next step.
- **No learned query embeddings**: everything here is BM25 + tabular features. A
  natural extension is adding a dense retrieval component (e.g. a small bi-encoder)
  and comparing hybrid lexical+dense retrieval against BM25-only at the *retrieval*
  stage, not just the ranking stage.
