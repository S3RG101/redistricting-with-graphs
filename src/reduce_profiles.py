"""
reduce_profiles.py   (pipeline step 2b)

Builds the PUMA profile vectors of the representations that are fit on the
144 PUMA feature means (results/puma_feature_means.csv, from step 2) instead
of on individual adults:

  * umap      UMAP (Uniform Manifold Approximation and Projection), a
              nonlinear method that keeps each PUMA's nearest neighbors
              close, but does NOT keep large distances meaningful.
  * pca_puma  PCA fit on the same 144 PUMA means. This is a control: it
              shares everything with umap (same input rows, no population
              weights, same number of dimensions) except being linear.

Why UMAP is fit on the PUMA means and not on every adult (like pca):
the pca profiles are averages of each adult's PCA coordinates, and because
PCA is linear that is the same as the PCA of each PUMA's average adult. UMAP
is not linear, so averaging UMAP coordinates of adults has no clear meaning
(the average of two far-apart points in a UMAP map is not "in between" them
in any real sense). So UMAP is fit on the PUMA means directly.

That makes two things different between pca and umap: linear vs nonlinear,
AND fit on adults vs fit on PUMAs. pca_puma changes only the second one, so:
  pca      vs pca_puma  = effect of fitting on PUMAs instead of adults
  pca_puma vs umap      = effect of a nonlinear method

Settings are fixed in advance and NOT tuned against the district results
(see "What stays fixed between experiments" in the README):
  * same number of dimensions as pca (NUMBER_OF_COMPONENTS = 26)
  * UMAP: n_neighbors 15 (the UMAP default), min_dist 0.0 (what the UMAP
    documentation recommends for clustering), Euclidean distance (the same
    geometry PCA and the reference space use), random_state = seed,
    compatibility_layout = True (the classic UMAP algorithm, pinned)

Output: results/puma_profiles_<representation>.csv, same layout as
results/puma_profiles.csv:
    PUMA, population, adults_sampled, UMAP1..UMAP26 (or PC1..PC26 for pca_puma)

Usage (run from the project root folder, with .venv activated):
    python src\\reduce_profiles.py                    # both umap and pca_puma
    python src\\reduce_profiles.py --representation umap --seed 3
Then build their graphs with:
    python src\\puma_graph.py --representation umap
"""

import argparse
import warnings

import pandas as pd
from sklearn.decomposition import PCA

from puma_graph import load_feature_means, profile_columns
from puma_profiles import NUMBER_OF_COMPONENTS, RESULTS_DIR, profiles_path


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The representations this script makes (pca itself comes from puma_profiles.py)
REDUCED_REPRESENTATIONS = ["pca_puma", "umap"]

UMAP_NEIGHBORS = 15
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "euclidean"

# True = the classic UMAP algorithm (spectral initialization, the original
# layout optimizer), as published and as umap-learn 0.5.x did it. Set
# explicitly because umap-learn is changing its default.
UMAP_COMPATIBILITY_LAYOUT = True

DEFAULT_SEED = 0


# ---------------------------------------------------------------------------
# The two reductions
# ---------------------------------------------------------------------------

def column_names(prefix, number_of_components):
    """Return ["UMAP1", "UMAP2", ...] (or another prefix)."""
    names = []
    for index in range(number_of_components):
        names.append(prefix + str(index + 1))
    return names


def reduce_with_umap(values, number_of_components, seed):
    """UMAP embedding of the rows of values (a numpy array). Returns a numpy array."""
    # Imported here so the rest of the pipeline does not need umap-learn installed
    import umap

    model = umap.UMAP(
        n_components=number_of_components,
        n_neighbors=UMAP_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=seed,      # makes the result repeatable (and turns off parallel threads)
        # Pin the algorithm: newer umap-learn releases will switch the default
        # to a different optimizer that gives different embeddings
        compatibility_layout=UMAP_COMPATIBILITY_LAYOUT,
    )
    with warnings.catch_warnings():
        # "n_jobs value 1 overridden to 1 by setting random_state" is expected
        warnings.simplefilter("ignore", UserWarning)
        return model.fit_transform(values)


def reduce_with_pca(values, number_of_components):
    """PCA of the rows of values (a numpy array). Returns a numpy array."""
    return PCA(n_components=number_of_components, svd_solver="full").fit_transform(values)


def reduce_feature_means(feature_means, representation, seed=DEFAULT_SEED,
                         number_of_components=NUMBER_OF_COMPONENTS):
    """
    Build the profiles table of one representation from the reference table
    (results/puma_feature_means.csv as a DataFrame). The result has the same
    layout as results/puma_profiles.csv: population, adults_sampled, then the vector.
    """
    values = feature_means[profile_columns(feature_means)].to_numpy()

    if representation == "umap":
        coordinates = reduce_with_umap(values, number_of_components, seed)
        columns = column_names("UMAP", number_of_components)
    elif representation == "pca_puma":
        coordinates = reduce_with_pca(values, number_of_components)
        columns = column_names("PC", number_of_components)
    else:
        raise ValueError("reduce_profiles.py does not make representation " + str(representation))

    profiles = feature_means[["population", "adults_sampled"]].copy()
    vectors = pd.DataFrame(coordinates, index=feature_means.index, columns=columns)
    profiles = profiles.join(vectors)
    profiles.index.name = "PUMA"
    return profiles


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Make the profiles of the representations fit on PUMA means, and save them."""
    parser = argparse.ArgumentParser(description="PUMA profiles from the PUMA feature means (UMAP, PCA).")
    parser.add_argument("--representation", choices=REDUCED_REPRESENTATIONS, default=None,
                        help="Make only this representation (default: all of them)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed for UMAP (default: 0)")
    arguments = parser.parse_args()

    if arguments.representation is None:
        representations = REDUCED_REPRESENTATIONS
    else:
        representations = [arguments.representation]

    feature_means = load_feature_means()
    print("PUMAs:", len(feature_means), "| feature columns:", len(profile_columns(feature_means)),
          "| dimensions kept:", NUMBER_OF_COMPONENTS)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for representation in representations:
        profiles = reduce_feature_means(feature_means, representation, arguments.seed)
        path = profiles_path(representation)
        profiles.to_csv(path)
        print("Saved:", path)


# Run main() only when this file is executed directly (not when imported)
if __name__ == "__main__":
    main()
