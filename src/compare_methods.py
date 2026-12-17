"""
compare_methods.py   (pipeline step 4, all representations and methods side by side)

Runs every representation (puma_profiles.REPRESENTATIONS: pca, pca_puma,
umap) with every clustering method (cluster_districts.METHODS: agglomerative,
spectral) through exactly the same step 4 pipeline (cluster -> repair
contiguity -> balance population), and scores the districts before and after
balancing with the metrics of the report.

Every run is scored in the fixed reference space (each PUMA's mean of all 178
feature columns, results/puma_feature_means.csv), which is the same for every
representation, so the representations can be compared.

Seeds: every (representation, method) runs once per seed (--seeds). The seed
changes UMAP's embedding (UMAP is refit for each seed) and spectral
clustering's eigensolver. The printed table shows the mean over seeds; pca and
pca_puma give the same districts for every seed.

Outputs:
  * results/method_comparison.csv        one row per (representation, method, seed, stage),
        stage = raw (before balancing) or balanced (after balancing), with:
          worst_deviation               worst population deviation from the ideal
          reference_variance_explained  variance of the reference space captured
          mean_field_variance_explained the same, per field, averaged over fields
          split_districts               districts that are not one piece (should be 0)
  * results/representation_quality.csv   before any clustering, per seed:
          distance_correlation: Spearman correlation between all PUMA-to-PUMA
          distances in the representation and in the reference space
          (1 = distances kept in the same order; UMAP does not try to keep them)

Usage (run from the project root folder, with .venv activated):
    python src\\compare_methods.py
    python src\\compare_methods.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

import argparse

import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from cluster_districts import (METHODS, NUMBER_OF_DISTRICTS, POPULATION_TOLERANCE, build_districts,
                               evaluate, load_inputs, load_reference)
from puma_graph import load_feature_means, profile_columns, reweight_edges
from puma_profiles import DEFAULT_REPRESENTATION, REPRESENTATIONS, RESULTS_DIR
from reduce_profiles import reduce_feature_means


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

DEFAULT_SEEDS = [0, 1, 2, 3, 4]

# Stages that are scored (keys of the dict build_districts returns)
STAGES = ["raw", "balanced"]

COMPARISON_PATH = RESULTS_DIR / "method_comparison.csv"
QUALITY_PATH = RESULTS_DIR / "representation_quality.csv"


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


def distance_correlation(vectors, reference):
    """
    Spearman correlation between the distances of every pair of PUMAs in the
    representation and the same distances in the reference space.
    """
    reference_values = reference.loc[vectors.index].to_numpy()
    values = vectors.to_numpy()
    return spearmanr(pdist(reference_values), pdist(values)).statistic


# ---------------------------------------------------------------------------
# Running everything
# ---------------------------------------------------------------------------

def run_all(seeds, number_of_districts, tolerance):
    """
    Run every representation and method for every seed.
    Returns (scores table, quality table).
    """
    pumas, vectors, population, neighbors, edges = load_inputs(DEFAULT_REPRESENTATION)
    reference = load_reference()
    base = {
        "pumas": pumas,
        "vectors": vectors,
        "edges": edges,
        "feature_means": load_feature_means(),
    }

    score_rows = []
    quality_rows = []
    for representation in REPRESENTATIONS:
        for seed in seeds:
            rep_vectors, rep_edges = representation_inputs(representation, seed, base)

            # How well the representation keeps the reference distances (before clustering)
            quality_rows.append({
                "representation": representation,
                "seed": seed,
                "distance_correlation": distance_correlation(rep_vectors, reference),
            })

            # Cluster -> repair -> balance, then score before and after balancing
            for method in METHODS:
                result = build_districts(method, pumas, rep_vectors, population, neighbors, rep_edges,
                                         number_of_districts, tolerance, seed)
                for stage in STAGES:
                    row = {"representation": representation, "method": method, "seed": seed, "stage": stage}
                    row.update(evaluate(result[stage], neighbors, population, reference))
                    score_rows.append(row)

    return pd.DataFrame(score_rows), pd.DataFrame(quality_rows)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def percent_mean(values):
    """Mean of values (0.10 = 10%) as text, e.g. '72.1%'."""
    return "%.1f%%" % (100 * values.mean())


def print_comparison(scores):
    """The report's results table: one line per (representation, method), mean over seeds."""
    print("  Results (mean over seeds, scored in the fixed reference space):")
    print("  " + "representation".ljust(15) + "method".ljust(15)
          + "worst dev. before".rjust(19) + "worst dev. after".rjust(18)
          + "variance captured".rjust(19) + "mean over fields".rjust(18) + "split districts".rjust(17))
    for representation in REPRESENTATIONS:
        for method in METHODS:
            # All rows of this representation and method (every seed and stage)
            runs = scores[(scores["representation"] == representation) & (scores["method"] == method)]
            before = runs[runs["stage"] == "raw"]
            after = runs[runs["stage"] == "balanced"]

            print("  " + representation.ljust(15) + method.ljust(15)
                  + percent_mean(before["worst_deviation"]).rjust(19)
                  + percent_mean(after["worst_deviation"]).rjust(18)
                  + percent_mean(after["reference_variance_explained"]).rjust(19)
                  + percent_mean(after["mean_field_variance_explained"]).rjust(18)
                  + str(after["split_districts"].max()).rjust(17))


def print_quality(quality):
    """Distance correlation of each representation, mean over seeds."""
    print("  Distance correlation with the reference space (before clustering, mean over seeds):")
    for representation in REPRESENTATIONS:
        rows = quality[quality["representation"] == representation]
        print("    " + representation.ljust(15) + "%.3f" % rows["distance_correlation"].mean())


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

    scores, quality = run_all(arguments.seeds, arguments.districts, arguments.tolerance)
    print_quality(quality)
    print()
    print_comparison(scores)

    scores.to_csv(COMPARISON_PATH, index=False)
    quality.to_csv(QUALITY_PATH, index=False)
    print()
    for path in [COMPARISON_PATH, QUALITY_PATH]:
        print("  Saved:", path)


# Run main() only when this file is executed directly (not when imported)
if __name__ == "__main__":
    main()
