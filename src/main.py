"""Runs the full pipeline end-to-end: data -> features -> train/eval -> query
understanding -> counterfactual (IPS) evaluation. Run from the project root:
    python src/main.py
"""
import subprocess
import sys

STEPS = [
    ("Generating synthetic catalog, queries, and relevance judgments", "src/generate_data.py"),
    ("Building BM25 + feature table", "src/features.py"),
    ("Training baseline and LambdaMART, evaluating on held-out queries", "src/train_and_evaluate.py"),
    ("Running query understanding (spell correction + synonyms)", "src/query_understanding.py"),
    ("Running counterfactual (IPS/SNIPS) off-policy evaluation", "src/ips_eval.py"),
    ("Generating visualizations", "src/visualize.py"),
]

if __name__ == "__main__":
    for description, script in STEPS:
        print(f"\n{'=' * 70}\n{description}\n{'=' * 70}")
        result = subprocess.run([sys.executable, script])
        if result.returncode != 0:
            print(f"FAILED at: {script}")
            sys.exit(1)
    print(f"\n{'=' * 70}\nDone. See output/ for results, output/results_summary.json and "
          f"output/ips_results.json for the headline numbers.\n{'=' * 70}")
