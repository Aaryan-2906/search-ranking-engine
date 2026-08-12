"""
Generates publication-quality visualizations of the ranking experiment results.

All figures are saved to output/figures/. Run standalone:
    python src/visualize.py

Reads from:
  - output/results_summary.json   (model comparison numbers)
  - output/per_query_ndcg.csv     (per-query NDCG distribution)
  - output/feature_importances.csv (LambdaMART feature importances)
  - output/ips_results.json       (counterfactual evaluation results)
"""
import json
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

os.makedirs("output/figures", exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.titlesize": 16,
    "figure.titleweight": "bold",
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
    "savefig.facecolor": "#0e1117",
    "savefig.pad_inches": 0.3,
})

ACCENT = ["#58a6ff", "#3fb950", "#f0883e"]  # blue, green, orange
ACCENT_LIGHT = ["#79c0ff", "#56d364", "#f4a261"]


# ── 1. Model comparison bar chart (NDCG@10 + MRR@10) ────────────────────────
def plot_model_comparison(results: dict, path: str) -> None:
    models = ["BM25 Only\n(no ML)", "Pointwise\nRegressor", "LambdaMART"]
    ndcg = [results["bm25_only"]["ndcg10"],
            results["pointwise_regressor"]["ndcg10"],
            results["lambdamart"]["ndcg10"]]
    mrr = [results["bm25_only"]["mrr10"],
           results["pointwise_regressor"]["mrr10"],
           results["lambdamart"]["mrr10"]]

    x = np.arange(len(models))
    w = 0.32

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - w / 2, ndcg, w, label="NDCG@10", color=ACCENT[0],
                   edgecolor="#0e1117", linewidth=0.8, zorder=3)
    bars2 = ax.bar(x + w / 2, mrr, w, label="MRR@10", color=ACCENT[1],
                   edgecolor="#0e1117", linewidth=0.8, zorder=3)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.4f}", ha="center", va="bottom", fontsize=9,
                    color="#c9d1d9", fontweight="bold")

    # Highlight best NDCG
    best_idx = int(np.argmax(ndcg))
    bars1[best_idx].set_edgecolor(ACCENT_LIGHT[0])
    bars1[best_idx].set_linewidth(2.5)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score")
    ax.set_ylim(0.65, 1.05)
    ax.set_title("Ranking Model Comparison — Held-out Test Queries")
    ax.legend(loc="lower right", framealpha=0.6, edgecolor="#30363d")
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotation: lift
    lift = results["lift_vs_bm25_pct"]
    ax.annotate(f"+{lift:.1f}% vs BM25",
                xy=(x[best_idx] - w / 2, ndcg[best_idx]),
                xytext=(x[best_idx] + 0.55, ndcg[best_idx] - 0.04),
                fontsize=10, color=ACCENT[2], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ACCENT[2], lw=1.5))

    fig.savefig(path)
    plt.close(fig)
    print(f"  saved: {path}")


# ── 2. Per-query NDCG distribution ──────────────────────────────────────────
def plot_per_query_distribution(per_query: pd.DataFrame, test_df: pd.DataFrame,
                                path: str) -> None:
    """Box + strip plot of per-query NDCG@10 for LambdaMART vs BM25."""
    # Compute BM25 per-query NDCG from test_predictions
    from evaluate import evaluate_ranking
    _, _, bm25_pq = evaluate_ranking(test_df, "bm25_score", k=10)
    bm25_pq = bm25_pq.rename(columns={"ndcg": "bm25_ndcg"})

    merged = per_query.merge(bm25_pq[["query_id", "bm25_ndcg"]], on="query_id")

    fig, ax = plt.subplots(figsize=(7, 5))
    data = [merged["bm25_ndcg"].values, merged["ndcg"].values]
    labels = ["BM25 Only", "LambdaMART"]
    colors = [ACCENT[0], ACCENT[1]]

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.45,
                    showmeans=True, meanprops=dict(marker="D", markerfacecolor="#f0883e",
                                                    markeredgecolor="#f0883e", markersize=6),
                    medianprops=dict(color="#f0883e", linewidth=2),
                    whiskerprops=dict(color="#8b949e"),
                    capprops=dict(color="#8b949e"),
                    flierprops=dict(marker="o", markerfacecolor="#8b949e",
                                    markersize=4, alpha=0.5))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
        patch.set_edgecolor(color)

    # Jittered strip plot overlay
    for i, (d, c) in enumerate(zip(data, colors)):
        jitter = np.random.default_rng(42).normal(0, 0.04, len(d))
        ax.scatter(np.full_like(d, i + 1) + jitter, d, alpha=0.35, s=15,
                   color=c, zorder=3, edgecolors="none")

    ax.set_ylabel("NDCG@10")
    ax.set_title("Per-Query NDCG@10 Distribution")
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotate means
    for i, d in enumerate(data):
        ax.text(i + 1.28, np.mean(d), f"μ={np.mean(d):.4f}",
                fontsize=9, color=ACCENT[2], fontweight="bold", va="center")

    fig.savefig(path)
    plt.close(fig)
    print(f"  saved: {path}")


# ── 3. Feature importance horizontal bar chart ──────────────────────────────
def plot_feature_importance(path_csv: str, path_out: str) -> None:
    imp = pd.read_csv(path_csv, index_col=0)
    imp.columns = ["importance"]
    imp = imp.sort_values("importance", ascending=True)  # ascending for horizontal

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [ACCENT[0] if v > 0 else "#484f58" for v in imp["importance"].values]
    bars = ax.barh(imp.index, imp["importance"], color=colors, edgecolor="#0e1117",
                   linewidth=0.6, height=0.65, zorder=3)

    # Highlight top 3
    top3 = imp["importance"].nlargest(3).index
    for bar, name in zip(bars, imp.index):
        if name in top3:
            bar.set_color(ACCENT[1])
            bar.set_edgecolor(ACCENT_LIGHT[1])
            bar.set_linewidth(1.5)

    for bar, v in zip(bars, imp["importance"].values):
        if v > 0:
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    str(int(v)), va="center", fontsize=9, color="#c9d1d9")

    ax.set_xlabel("Split Count (number of times used in trees)")
    ax.set_title("LambdaMART Feature Importances")
    ax.grid(axis="x", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(path_out)
    plt.close(fig)
    print(f"  saved: {path_out}")


# ── 4. IPS / SNIPS counterfactual comparison ────────────────────────────────
def plot_ips_comparison(ips_results: dict, path: str) -> None:
    policies = ["BM25 Only", "Pointwise\nRegressor", "LambdaMART"]
    ips_vals = [ips_results["bm25"]["ips"],
                ips_results["pointwise"]["ips"],
                ips_results["lambdamart"]["ips"]]
    snips_vals = [ips_results["bm25"]["snips"],
                  ips_results["pointwise"]["snips"],
                  ips_results["lambdamart"]["snips"]]
    ess_pcts = [ips_results["bm25"]["ess_pct"],
                ips_results["pointwise"]["ess_pct"],
                ips_results["lambdamart"]["ess_pct"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [3, 2]})

    # Left: IPS and SNIPS
    x = np.arange(len(policies))
    w = 0.3
    bars1 = ax1.bar(x - w / 2, ips_vals, w, label="Naive IPS", color=ACCENT[0],
                    edgecolor="#0e1117", linewidth=0.8, zorder=3)
    bars2 = ax1.bar(x + w / 2, snips_vals, w, label="SNIPS", color=ACCENT[1],
                    edgecolor="#0e1117", linewidth=0.8, zorder=3)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                     f"{h:.4f}", ha="center", va="bottom", fontsize=8,
                     color="#c9d1d9", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(policies)
    ax1.set_ylabel("Estimated Policy Value")
    ax1.set_title("Off-Policy Evaluation (IPS / SNIPS)")
    ax1.legend(loc="lower right", framealpha=0.6, edgecolor="#30363d")
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Correctness badge
    ips_correct = ips_results["naive_ips_agrees_with_ground_truth"]
    snips_correct = ips_results["snips_agrees_with_ground_truth"]
    badge = "✓ Both estimators agree with ground truth" if (ips_correct and snips_correct) else "⚠ Estimator disagrees with ground truth"
    badge_color = ACCENT[1] if (ips_correct and snips_correct) else "#f85149"
    ax1.text(0.5, -0.14, badge, transform=ax1.transAxes, ha="center",
             fontsize=10, color=badge_color, fontweight="bold")

    # Right: ESS percentage
    bars3 = ax2.barh(policies, ess_pcts, color=ACCENT[2], edgecolor="#0e1117",
                     linewidth=0.8, height=0.5, zorder=3)
    for bar, v in zip(bars3, ess_pcts):
        ax2.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                 f"{v:.1f}%", va="center", fontsize=10, color=ACCENT[2],
                 fontweight="bold")
    ax2.set_xlabel("Effective Sample Size (%)")
    ax2.set_title("ESS — Estimate Reliability")
    ax2.set_xlim(0, max(ess_pcts) * 1.5)
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=4)
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved: {path}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating visualizations...")

    with open("output/results_summary.json") as f:
        results = json.load(f)
    with open("output/ips_results.json") as f:
        ips_results = json.load(f)

    per_query = pd.read_csv("output/per_query_ndcg.csv")
    test_df = pd.read_csv("output/test_predictions.csv")

    plot_model_comparison(results, "output/figures/model_comparison.png")
    plot_per_query_distribution(per_query, test_df, "output/figures/per_query_ndcg.png")
    plot_feature_importance("output/feature_importances.csv",
                            "output/figures/feature_importance.png")
    plot_ips_comparison(ips_results, "output/figures/ips_comparison.png")

    print(f"\nAll figures saved to output/figures/")
