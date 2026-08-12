"""
Off-policy (counterfactual) evaluation of the LambdaMART ranker using
Inverse Propensity Scoring (IPS) over SIMULATED logged click data.

Why this matters and why it's the uncommon part of this project: in a real
search system you cannot get held-out relevance judgments for a new ranker
before deploying it -- you only have logged clicks from whatever ranking
policy was actually shown to users (position bias and all). The question
"would my new ranker actually perform better than what we're running today,
_without_ shipping it" is what IPS-style off-policy evaluation answers, and
it's standard in industrial ranking teams but rarely taught or implemented
in student projects.

Setup (single-slot / contextual-bandit formulation -- see simulate_logged_data
for why the "which item goes in slot 1" simplification is used instead of
reweighting a full ranked list):
  1. Simulate a "production" logging policy pi_0: a simple popularity-based
     ranker (rank by historical_ctr) that stochastically picks a top item via
     softmax -- i.e. it's a randomized policy, which is REQUIRED for IPS to
     be well-defined (a fully deterministic logging policy gives zero
     propensity to everything it didn't show, so nothing else is ever
     observed and no counterfactual can be estimated for it).
  2. Simulate clicks on the shown item, proportional to its true relevance.
  3. IPS estimate of a new policy pi_e's value: for each logged (query, item,
     click) event, weight the observed click by pi_e(item|query) / pi_0(item|query)
     -- this reweights the logged data to estimate what would have happened
     under the new policy, without ever showing it to a real user.
  4. Validate the estimator: since we (uniquely, as the simulator) know the
     ground-truth relevance, compare the IPS/SNIPS-estimated ranking of
     policies against their TRUE on-policy NDCG computed directly on held-out
     judgments. A real system can't do this last step -- it has to trust the
     estimator. Showing the estimator tracks true value here is what
     justifies trusting it when ground truth ISN'T available (a genuinely
     new policy on live traffic).
"""
import numpy as np
import pandas as pd

from evaluate import evaluate_ranking


def softmax_propensities(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Standardizes scores (zero mean, unit std) within the group BEFORE
    applying temperature. This matters: raw score scales differ wildly
    across models (e.g. a LightGBM ranking score has std ~0.1 while a BM25
    score has std ~1.5 in this project), so using one fixed temperature on
    raw scores makes one policy's softmax collapse to near one-hot while
    another stays near-uniform, for reasons that have nothing to do with
    which policy is actually more confident. Standardizing first makes
    `temperature` mean the same thing -- "how much does the policy commit
    to its top choice relative to the score spread it produced" -- for
    every policy being compared. Skipping this is a real and easy-to-miss
    bug: it silently distorts the resulting propensities and, downstream,
    the IPS importance weights, without raising any error.
    """
    scores = np.asarray(scores, dtype=float)
    std = scores.std()
    z_scores = (scores - scores.mean()) / std if std > 1e-9 else np.zeros_like(scores)
    z = z_scores / temperature
    z = z - z.max()
    exp_z = np.exp(z)
    return exp_z / exp_z.sum()


def simulate_logged_data(test_df: pd.DataFrame, logging_score_col: str = "historical_ctr",
                          temperature: float = 0.15, n_impressions_per_query: int = 1,
                          seed: int = 7) -> pd.DataFrame:
    """
    Single-slot (top-pick) logging: for each query, the logging policy pi_0
    stochastically picks ONE item to show (via softmax over its score --
    a standard exploration policy, e.g. epsilon-greedy-like randomization
    over an otherwise-deterministic production ranker), the user examines
    it (rank 1, no position-bias ambiguity), and clicks with probability
    proportional to its true relevance grade.

    This is the classic contextual-bandit formulation of off-policy
    evaluation: treat "which item to rank first" as the action. It keeps
    the propensity well-defined and matched between pi_0 and pi_e (both are
    marginal top-1 softmax probabilities over the SAME candidate set), which
    a full-ranked-list version isn't unless you also importance-weight by
    rank-conditional propensities -- a common source of silently-biased IPS
    implementations in practice.
    """
    rng = np.random.default_rng(seed)
    logged_rows = []

    for qid, group in test_df.groupby("query_id"):
        group = group.reset_index(drop=True)
        pi0 = softmax_propensities(group[logging_score_col].values, temperature)
        n = len(group)

        for _ in range(n_impressions_per_query):
            shown_idx = rng.choice(n, p=pi0)
            row = group.iloc[shown_idx]
            click_prob = (row.relevance / 3.0) * 0.9
            clicked = rng.random() < click_prob
            logged_rows.append({
                "query_id": qid, "item_id": row.item_id,
                "propensity_pi0": pi0[shown_idx],
                "clicked": int(clicked), "true_relevance": row.relevance,
            })
    return pd.DataFrame(logged_rows)


def ips_estimate(logged_df: pd.DataFrame, test_df: pd.DataFrame,
                 new_score_col: str, temperature: float = 0.15,
                 clip: float = 20.0) -> tuple[float, float, float, int]:
    """
    IPS estimate of the new policy's expected click value:
      V_IPS = (1/N) * sum_over_logged_events[ click * pi_e(item|q) / pi_0(item|q) ]
    Importance weights are clipped to `clip` to control variance -- a standard
    and necessary step, since a handful of huge weights (new policy loves an
    item the old policy almost never showed) can otherwise dominate the
    estimate and blow up its variance.
    """
    pi_e_lookup = {}
    for qid, group in test_df.groupby("query_id"):
        group = group.reset_index(drop=True)
        pi_e = softmax_propensities(group[new_score_col].values, temperature)
        for i, row in enumerate(group.itertuples()):
            pi_e_lookup[(qid, row.item_id)] = pi_e[i]

    weights, clicks = [], []
    for row in logged_df.itertuples():
        pi_e = pi_e_lookup.get((row.query_id, row.item_id), 0.0)
        w = pi_e / max(row.propensity_pi0, 1e-6)
        w = min(w, clip)
        weights.append(w)
        clicks.append(row.clicked)

    weights = np.array(weights)
    clicks = np.array(clicks)
    v_ips = np.mean(weights * clicks)
    # Self-normalized IPS (SNIPS): divide by sum(weights) instead of N. This
    # is biased but far lower variance than plain IPS, and is the standard
    # fix used in practice precisely because plain IPS is dominated by a few
    # extreme-weight events when propensity overlap between pi_0 and pi_e is
    # poor -- exactly the failure mode the low-ESS cases below hit.
    v_snips = (weights * clicks).sum() / max(weights.sum(), 1e-9)
    # effective sample size -- how much the reweighting degraded statistical
    # power; low ESS relative to N is the standard warning sign that an IPS
    # estimate is unreliable (the policies are too different from each other).
    ess = (weights.sum() ** 2) / max((weights ** 2).sum(), 1e-9)
    return v_ips, v_snips, ess, len(logged_df)


if __name__ == "__main__":
    import os
    os.makedirs("output", exist_ok=True)

    test_df = pd.read_csv("output/test_predictions.csv")

    logged = simulate_logged_data(test_df, logging_score_col="historical_ctr",
                                   n_impressions_per_query=150)
    logged.to_csv("output/simulated_logged_data.csv", index=False)
    print(f"simulated {len(logged)} logged impressions across "
          f"{logged.query_id.nunique()} queries "
          f"({logged.clicked.sum()} clicks, {logged.clicked.mean()*100:.1f}% CTR)")

    # on-policy value of the CURRENT production policy (pi_0 itself), as a
    # reference point -- this is what a naive "just look at logged CTR" metric
    # would report for the current system.
    pi0_ctr = logged.clicked.mean()

    v_ips_lm, v_snips_lm, ess_lm, n = ips_estimate(logged, test_df, new_score_col="ranker_score")
    v_ips_bl, v_snips_bl, ess_bl, _ = ips_estimate(logged, test_df, new_score_col="baseline_score")
    v_ips_bm, v_snips_bm, ess_bm, _ = ips_estimate(logged, test_df, new_score_col="bm25_score")

    print(f"\nLogged (production/pi_0) click rate: {pi0_ctr:.4f}")
    print(f"\n{'Policy':<22}{'IPS':>10}{'SNIPS':>10}{'ESS':>10}{'ESS %':>8}")
    for name, v_ips, v_snips, ess in [
        ("BM25-only", v_ips_bm, v_snips_bm, ess_bm),
        ("Pointwise regressor", v_ips_bl, v_snips_bl, ess_bl),
        ("LambdaMART", v_ips_lm, v_snips_lm, ess_lm),
    ]:
        print(f"{name:<22}{v_ips:>10.4f}{v_snips:>10.4f}{ess:>10.0f}{ess/n*100:>7.1f}%")

    # ---- validate both estimators against ground truth we uniquely have here ----
    true_ndcg_lm, _, _ = evaluate_ranking(test_df, "ranker_score", k=10)
    true_ndcg_bm25, _, _ = evaluate_ranking(test_df, "bm25_score", k=10)
    true_ranking_says_lm_wins = true_ndcg_lm > true_ndcg_bm25

    ips_says_lm_wins = v_ips_lm > v_ips_bm
    snips_says_lm_wins = v_snips_lm > v_snips_bm

    print(f"\nGround truth (held-out NDCG@10): LambdaMART beats BM25-only? {true_ranking_says_lm_wins}")
    print(f"Naive IPS agrees?  {ips_says_lm_wins}  -> {'correct' if ips_says_lm_wins == true_ranking_says_lm_wins else 'WRONG -- exactly the low-ESS failure mode ESS is meant to flag'}")
    print(f"SNIPS agrees?      {snips_says_lm_wins}  -> {'correct' if snips_says_lm_wins == true_ranking_says_lm_wins else 'WRONG'}")

    import json
    with open("output/ips_results.json", "w") as f:
        json.dump({
            "pi0_logged_ctr": float(pi0_ctr),
            "bm25": {"ips": float(v_ips_bm), "snips": float(v_snips_bm), "ess": float(ess_bm), "ess_pct": float(ess_bm/n*100)},
            "pointwise": {"ips": float(v_ips_bl), "snips": float(v_snips_bl), "ess": float(ess_bl), "ess_pct": float(ess_bl/n*100)},
            "lambdamart": {"ips": float(v_ips_lm), "snips": float(v_snips_lm), "ess": float(ess_lm), "ess_pct": float(ess_lm/n*100)},
            "n_logged_events": int(n),
            "true_ndcg_lambdamart": float(true_ndcg_lm), "true_ndcg_bm25": float(true_ndcg_bm25),
            "naive_ips_agrees_with_ground_truth": bool(ips_says_lm_wins == true_ranking_says_lm_wins),
            "snips_agrees_with_ground_truth": bool(snips_says_lm_wins == true_ranking_says_lm_wins),
        }, f, indent=2)
