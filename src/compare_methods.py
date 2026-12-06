"""
compare_methods.py   (pipeline step 4, all methods side by side)

Runs every clustering method in cluster_districts.METHODS through exactly the
same step 4 pipeline (cluster -> repair contiguity -> balance population), on
the same inputs, with the same settings, and scores every stage with the same
metrics. So the method is the only thing that differs between rows.

Each method is run once per seed (--seeds). Methods without randomness
(agglomerative) give the same result for every seed; the script checks
whether every method does, and reports the range of every number over seeds.

Outputs:
  * results/method_comparison.csv  one row per (method, seed, stage):
        method, seed, stage, districts, split_districts, worst_deviation,
        profile_variance_explained, similarity_cut, repair_moves,
        single_moves, chain_moves
  * results/method_agreement.csv   Adjusted Rand Index between every pair of
        methods (seed 0 = the first seed), per stage: 1 = the same districts,
        0 = no more alike than random districts

Usage (run from the project root folder, with .venv activated):
    python src\\compare_methods.py
    python src\\compare_methods.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

import argparse

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from cluster_districts import (METHODS, NUMBER_OF_DISTRICTS, POPULATION_TOLERANCE, build_districts,
                               evaluate, load_inputs)
from puma_profiles import RESULTS_DIR


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

DEFAULT_SEEDS = [0, 1, 2, 3, 4]

# Stages of the pipeline, in order (keys of the dict build_districts returns)
STAGES = ["raw", "repaired", "balanced"]

COMPARISON_PATH = RESULTS_DIR / "method_comparison.csv"
AGREEMENT_PATH = RESULTS_DIR / "method_agreement.csv"


# ---------------------------------------------------------------------------
# Running every method
# ---------------------------------------------------------------------------

def run_all(seeds, number_of_districts, tolerance):
    """
    Run every method for every seed.
    Returns (table of scores, dict (method, seed) -> build_districts result).
    """
    pumas, vectors, population, neighbors, edges = load_inputs()

    rows = []
    results = {}
    for method in METHODS:
        for seed in seeds:
            result = build_districts(method, pumas, vectors, population, neighbors, edges,
                                     number_of_districts, tolerance, seed)
            results[(method, seed)] = result

            for stage in STAGES:
                row = {"method": method, "seed": seed, "stage": stage}
                row.update(evaluate(result[stage], neighbors, population, vectors, edges))
                row["repair_moves"] = result["repair_moves"]
                row["single_moves"] = result["single_moves"]
                row["chain_moves"] = result["chain_moves"]
                rows.append(row)

    return pd.DataFrame(rows), results


def same_for_every_seed(results, method, seeds):
    """
    True if the method gave the same final districts for every seed.
    Compared as groupings (Adjusted Rand Index = 1), so the same districts
    with different district numbers still count as the same.
    """
    first = results[(method, seeds[0])]["balanced"]
    for seed in seeds[1:]:
        other = results[(method, seed)]["balanced"]
        if adjusted_rand_score(first, other[first.index]) < 1.0:
            return False
    return True


def agreement_table(results, seed):
    """Adjusted Rand Index between every pair of methods, per stage, for one seed."""
    rows = []
    for stage in STAGES:
        for index, method_a in enumerate(METHODS):
            for method_b in METHODS[index + 1:]:
                labels_a = results[(method_a, seed)][stage]
                labels_b = results[(method_b, seed)][stage]
                rows.append({
                    "stage": stage,
                    "method_a": method_a,
                    "method_b": method_b,
                    "adjusted_rand_index": adjusted_rand_score(labels_a, labels_b[labels_a.index]),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def percent_range(values):
    """'72.6%' if all values are equal, else '72.1-73.0%'."""
    low = 100 * values.min()
    high = 100 * values.max()
    if round(low, 1) == round(high, 1):
        return "%.1f%%" % low
    return "%.1f-%.1f%%" % (low, high)


def print_comparison(scores, results, seeds):
    """One line per (method, stage), with the range over seeds."""
    print("  " + "method".ljust(15) + "stage".ljust(10) + "split".rjust(6)
          + "worst dev.".rjust(14) + "profile var. expl.".rjust(20) + "similarity cut".rjust(16))
    for method in METHODS:
        for stage in STAGES:
            rows = scores[(scores["method"] == method) & (scores["stage"] == stage)]
            print("  " + method.ljust(15) + stage.ljust(10)
                  + str(rows["split_districts"].max()).rjust(6)
                  + percent_range(rows["worst_deviation"]).rjust(14)
                  + percent_range(rows["profile_variance_explained"]).rjust(20)
                  + percent_range(rows["similarity_cut"]).rjust(16))

    print()
    for method in METHODS:
        if same_for_every_seed(results, method, seeds):
            answer = "yes"
        else:
            answer = "NO (see the seed column of the CSV)"
        print("  " + method.ljust(15) + "same districts for every seed:", answer)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run every method through the same pipeline, print the comparison, and save it."""
    parser = argparse.ArgumentParser(description="Compare clustering methods on the same step 4 pipeline.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                        help="Random seeds to run every method with (default: 0 1 2 3 4)")
    parser.add_argument("--districts", type=int, default=NUMBER_OF_DISTRICTS,
                        help="Number of districts (default: 26)")
    parser.add_argument("--tolerance", type=float, default=POPULATION_TOLERANCE,
                        help="Allowed population deviation, e.g. 0.05 = +-5%% (default: 0.05)")
    arguments = parser.parse_args()

    print("Methods:", ", ".join(METHODS), "| seeds:", arguments.seeds,
          "| districts:", arguments.districts,
          "| population tolerance: +-" + str(round(100 * arguments.tolerance, 1)) + "%")
    print()

    scores, results = run_all(arguments.seeds, arguments.districts, arguments.tolerance)
    print_comparison(scores, results, arguments.seeds)

    agreement = agreement_table(results, arguments.seeds[0])
    print()
    print("  Agreement between methods (Adjusted Rand Index, seed " + str(arguments.seeds[0]) + "):")
    for row in agreement.itertuples():
        print("    " + row.stage.ljust(10) + (row.method_a + " vs " + row.method_b).ljust(30)
              + "%.3f" % row.adjusted_rand_index)

    scores.to_csv(COMPARISON_PATH, index=False)
    agreement.to_csv(AGREEMENT_PATH, index=False)
    print()
    print("  Saved:", COMPARISON_PATH)
    print("  Saved:", AGREEMENT_PATH)


# Run main() only when this file is executed directly (not when imported)
if __name__ == "__main__":
    main()
