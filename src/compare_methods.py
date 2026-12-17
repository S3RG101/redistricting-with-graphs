"""
compare_methods.py   (pipeline step 4, all representations and methods side by side)

Runs every representation (puma_profiles.REPRESENTATIONS) with every
clustering method (cluster_districts.METHODS) through exactly the same step 4
pipeline (cluster -> repair contiguity -> balance population), and scores
every stage with the same metrics.

Changing the representation changes the space that "profile variance
explained" and "similarity cut" are measured in, so those two numbers can
only be compared WITHIN one representation. Every run is therefore also
scored in the fixed reference space (each PUMA's mean of all 178 feature
columns, results/puma_feature_means.csv), which is the same for every
representation. Compare representations only with the reference_* and
mean_field_* columns.

Seeds: every (representation, method) runs once per seed (--seeds). The
seed changes UMAP's embedding (UMAP is refit for each seed, so the results
show how much it depends on chance) and spectral clustering's eigensolver.

Outputs:
  * results/method_comparison.csv        one row per (representation, method, seed, stage)
  * results/method_agreement.csv         Adjusted Rand Index between every pair of
        (representation, method) maps, first seed, per stage
        (1 = the same districts, 0 = no more alike than random districts)
  * results/representation_quality.csv   how well each representation keeps the
        reference space's structure, before any clustering (per seed):
          trustworthiness: are a PUMA's 10 nearest neighbors in the representation
                           also near it in the reference space? (1 = always)
          distance_correlation: Spearman correlation of all PUMA-to-PUMA distances
                           (global structure; UMAP does not try to keep it)
          edge_distance_correlation: the same, only for neighboring PUMAs
                           (what the similarity graph is built from)
  * results/field_variance_explained.csv share of each field's variation (age,
        income, occupation, ...) that lies between districts, final maps, first seed

Usage (run from the project root folder, with .venv activated):
    python src\\compare_methods.py
    python src\\compare_methods.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

import argparse

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score

from cluster_districts import (METHODS, NUMBER_OF_DISTRICTS, POPULATION_TOLERANCE, build_districts,
                               evaluate, load_inputs, load_reference, variance_explained_per_field)
from puma_graph import load_feature_means, profile_columns, reweight_edges
from puma_profiles import DEFAULT_REPRESENTATION, REPRESENTATIONS, RESULTS_DIR
from reduce_profiles import reduce_feature_means


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

DEFAULT_SEEDS = [0, 1, 2, 3, 4]

# Stages of the pipeline, in order (keys of the dict build_districts returns)
STAGES = ["raw", "repaired", "balanced"]

# Neighbors checked by the trustworthiness score
TRUSTWORTHINESS_NEIGHBORS = 10

COMPARISON_PATH = RESULTS_DIR / "method_comparison.csv"
AGREEMENT_PATH = RESULTS_DIR / "method_agreement.csv"
QUALITY_PATH = RESULTS_DIR / "representation_quality.csv"
FIELDS_PATH = RESULTS_DIR / "field_variance_explained.csv"


# ---------------------------------------------------------------------------
# Inputs of each representation
# ---------------------------------------------------------------------------

def representation_inputs(representation, seed, base):
    """
    Profile vectors and edge table of one representation for one seed.
    pca is read from its files (it needs every adult, see puma_profiles.py).
    The others are rebuilt from the PUMA feature means for this seed, with
    the same functions as reduce_profiles.py and puma_graph.py.
    """
    if representation == DEFAULT_REPRESENTATION:
        return base["vectors"], base["edges"]

    profiles = reduce_feature_means(base["feature_means"], representation, seed)
    edges = reweight_edges(base["edges"], profiles)
    vectors = profiles[profile_columns(profiles)].loc[base["pumas"]]
    return vectors, edges


def representation_quality(vectors, edges, reference):
    """The three structure scores of one representation (see the top of this file)."""
    reference_values = reference["vectors"].loc[vectors.index].to_numpy()
    values = vectors.to_numpy()
    return {
        "trustworthiness": trustworthiness(reference_values, values, n_neighbors=TRUSTWORTHINESS_NEIGHBORS),
        "distance_correlation": spearmanr(pdist(reference_values), pdist(values)).statistic,
        "edge_distance_correlation": spearmanr(reference["edges"]["profile_distance"],
                                               edges["profile_distance"]).statistic,
    }


# ---------------------------------------------------------------------------
# Running everything
# ---------------------------------------------------------------------------

def run_all(seeds, number_of_districts, tolerance):
    """
    Run every representation and method for every seed.
    Returns (scores table, quality table, field table,
             dict (representation, method, seed) -> build_districts result).
    """
    pumas, vectors, population, neighbors, edges = load_inputs(DEFAULT_REPRESENTATION)
    reference = load_reference(edges)
    base = {
        "pumas": pumas,
        "vectors": vectors,
        "edges": edges,
        "feature_means": load_feature_means(),
    }

    score_rows = []
    quality_rows = []
    field_rows = []
    results = {}
    for representation in REPRESENTATIONS:
        for seed in seeds:
            rep_vectors, rep_edges = representation_inputs(representation, seed, base)

            row = {"representation": representation, "seed": seed}
            row.update(representation_quality(rep_vectors, rep_edges, reference))
            quality_rows.append(row)

            for method in METHODS:
                result = build_districts(method, pumas, rep_vectors, population, neighbors, rep_edges,
                                         number_of_districts, tolerance, seed)
                results[(representation, method, seed)] = result

                for stage in STAGES:
                    row = {"representation": representation, "method": method, "seed": seed, "stage": stage}
                    row.update(evaluate(result[stage], neighbors, population, rep_vectors, rep_edges, reference))
                    row["repair_moves"] = result["repair_moves"]
                    row["single_moves"] = result["single_moves"]
                    row["chain_moves"] = result["chain_moves"]
                    score_rows.append(row)

                if seed == seeds[0]:
                    per_field = variance_explained_per_field(result["balanced"], reference["vectors"], population)
                    for field, value in per_field.items():
                        field_rows.append({"representation": representation, "method": method,
                                           "field": field, "variance_explained": value})

    return pd.DataFrame(score_rows), pd.DataFrame(quality_rows), pd.DataFrame(field_rows), results


def same_for_every_seed(results, representation, method, seeds):
    """
    True if the (representation, method) gave the same final districts for
    every seed. Compared as groupings (Adjusted Rand Index = 1), so the same
    districts with different district numbers still count as the same.
    """
    first = results[(representation, method, seeds[0])]["balanced"]
    for seed in seeds[1:]:
        other = results[(representation, method, seed)]["balanced"]
        if adjusted_rand_score(first, other[first.index]) < 1.0:
            return False
    return True


def agreement_table(results, seed):
    """Adjusted Rand Index between every pair of (representation, method) maps, per stage, for one seed."""
    runs = []
    for representation in REPRESENTATIONS:
        for method in METHODS:
            runs.append((representation, method))

    rows = []
    for stage in STAGES:
        for index, run_a in enumerate(runs):
            for run_b in runs[index + 1:]:
                labels_a = results[(run_a[0], run_a[1], seed)][stage]
                labels_b = results[(run_b[0], run_b[1], seed)][stage]
                rows.append({
                    "stage": stage,
                    "a": run_a[0] + "/" + run_a[1],
                    "b": run_b[0] + "/" + run_b[1],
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


def number_range(values):
    """'0.912' if all values are equal, else '0.901-0.915'."""
    low = values.min()
    high = values.max()
    if round(low, 3) == round(high, 3):
        return "%.3f" % low
    return "%.3f-%.3f" % (low, high)


def print_comparison(scores, results, seeds):
    """One line per (representation, method, stage), with the range over seeds."""
    print("  Comparable across representations (fixed reference space):")
    print("  " + "representation".ljust(15) + "method".ljust(15) + "stage".ljust(10) + "split".rjust(6)
          + "worst dev.".rjust(14) + "variance expl.".rjust(16) + "mean of fields".rjust(16)
          + "similarity cut".rjust(16) + "   | own space: var. expl.")
    for representation in REPRESENTATIONS:
        for method in METHODS:
            for stage in STAGES:
                rows = scores[(scores["representation"] == representation) & (scores["method"] == method)
                              & (scores["stage"] == stage)]
                print("  " + representation.ljust(15) + method.ljust(15) + stage.ljust(10)
                      + str(rows["split_districts"].max()).rjust(6)
                      + percent_range(rows["worst_deviation"]).rjust(14)
                      + percent_range(rows["reference_variance_explained"]).rjust(16)
                      + percent_range(rows["mean_field_variance_explained"]).rjust(16)
                      + percent_range(rows["reference_similarity_cut"]).rjust(16)
                      + "   | " + percent_range(rows["profile_variance_explained"]))
        print()

    for representation in REPRESENTATIONS:
        for method in METHODS:
            if same_for_every_seed(results, representation, method, seeds):
                answer = "yes"
            else:
                answer = "NO (see the seed column of the CSV)"
            print("  " + (representation + "/" + method).ljust(30) + "same districts for every seed:", answer)


def print_population_balance(scores):
    """
    Worst population deviation of each (representation, method) at every stage,
    as a range over seeds, plus the moves the balancing step needed.
      raw:      straight from the clustering
      repaired: after the contiguity repair, i.e. what the balancing step starts from
      balanced: the final map
    The clustering itself ignores population, so raw shows how far each method
    is from equal districts on its own.
    """
    print("  Population balance (worst deviation from the ideal district population):")
    print("  " + "representation".ljust(15) + "method".ljust(15)
          + "raw".rjust(16) + "before balancing".rjust(18) + "after balancing".rjust(18)
          + "single moves".rjust(14) + "chain moves".rjust(13))
    for representation in REPRESENTATIONS:
        for method in METHODS:
            # All rows of this representation and method (every seed and stage)
            runs = scores[(scores["representation"] == representation) & (scores["method"] == method)]

            # The worst deviation of each stage, one value per seed
            raw = runs[runs["stage"] == "raw"]
            repaired = runs[runs["stage"] == "repaired"]
            balanced = runs[runs["stage"] == "balanced"]

            print("  " + representation.ljust(15) + method.ljust(15)
                  + percent_range(raw["worst_deviation"]).rjust(16)
                  + percent_range(repaired["worst_deviation"]).rjust(18)
                  + percent_range(balanced["worst_deviation"]).rjust(18)
                  + number_range_whole(balanced["single_moves"]).rjust(14)
                  + number_range_whole(balanced["chain_moves"]).rjust(13))


def number_range_whole(values):
    """'91' if all values are equal, else '85-97' (for counts such as moves)."""
    low = int(values.min())
    high = int(values.max())
    if low == high:
        return str(low)
    return str(low) + "-" + str(high)


def print_quality(quality):
    """One line per representation, with the range over seeds."""
    print("  Representation quality (before clustering, vs the reference space):")
    print("  " + "representation".ljust(15) + "trustworthiness".rjust(18)
          + "distance corr.".rjust(18) + "neighbor-edge corr.".rjust(22))
    for representation in REPRESENTATIONS:
        rows = quality[quality["representation"] == representation]
        print("  " + representation.ljust(15) + number_range(rows["trustworthiness"]).rjust(18)
              + number_range(rows["distance_correlation"]).rjust(18)
              + number_range(rows["edge_distance_correlation"]).rjust(22))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run every representation and method through the same pipeline, print the comparison, and save it."""
    parser = argparse.ArgumentParser(description="Compare representations and clustering methods on the same pipeline.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                        help="Random seeds to run everything with (default: 0 1 2 3 4)")
    parser.add_argument("--districts", type=int, default=NUMBER_OF_DISTRICTS,
                        help="Number of districts (default: 26)")
    parser.add_argument("--tolerance", type=float, default=POPULATION_TOLERANCE,
                        help="Allowed population deviation, e.g. 0.05 = +-5%% (default: 0.05)")
    arguments = parser.parse_args()

    print("Representations:", ", ".join(REPRESENTATIONS), "| methods:", ", ".join(METHODS),
          "| seeds:", arguments.seeds, "| districts:", arguments.districts,
          "| population tolerance: +-" + str(round(100 * arguments.tolerance, 1)) + "%")
    print()

    scores, quality, fields, results = run_all(arguments.seeds, arguments.districts, arguments.tolerance)
    print_quality(quality)
    print()
    print_comparison(scores, results, arguments.seeds)
    print()
    print_population_balance(scores)

    agreement = agreement_table(results, arguments.seeds[0])
    print()
    print("  Agreement between final maps (Adjusted Rand Index, seed " + str(arguments.seeds[0]) + "):")
    for row in agreement[agreement["stage"] == "balanced"].itertuples():
        print("    " + (row.a + " vs " + row.b).ljust(48) + "%.3f" % row.adjusted_rand_index)

    scores.to_csv(COMPARISON_PATH, index=False)
    agreement.to_csv(AGREEMENT_PATH, index=False)
    quality.to_csv(QUALITY_PATH, index=False)
    fields.to_csv(FIELDS_PATH, index=False)
    print()
    for path in [COMPARISON_PATH, AGREEMENT_PATH, QUALITY_PATH, FIELDS_PATH]:
        print("  Saved:", path)


# Run main() only when this file is executed directly (not when imported)
if __name__ == "__main__":
    main()
