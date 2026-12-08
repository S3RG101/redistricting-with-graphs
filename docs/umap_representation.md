# UMAP as a second representation, and a fixed yardstick

Branch: `umap-representation` (built on `plan/next-step-clustering`).

## 1. The problem: a new representation also changes the yardstick

Before this change, the representation (PCA-26) fed every part of step 4, including the scoring:

| Part of step 4 | Depends on the representation? |
|---|---|
| Ward clustering (distances between profile vectors) | yes |
| Similarity graph: `exp(-d²/σ²)`, σ = median neighbor distance | yes |
| Spectral clustering and contiguity repair (use the graph) | yes |
| **Profile variance explained** (measured in PC-26 space) | **yes** |
| **Similarity cut** (uses the graph's weights) | **yes** |
| Worst population deviation, split districts | no |

If we swapped PCA for UMAP and kept these metrics, UMAP would be scored in UMAP space by UMAP's own graph.
UMAP squeezes similar points together (with `min_dist = 0`, on purpose), so variance explained in
UMAP space would look high whatever the districts were really like. The numbers would not be comparable.

## 2. The rule: decide in the representation, score in a fixed space

- **Everything that makes a decision uses the representation under test.** That means clustering, the
  similarity graph, and contiguity repair. The representation is the independent variable, so it is
  supposed to change these.
- **Everything that scores uses one fixed reference space**, the same for every representation:
  each PUMA's population-weighted mean of all 178 feature columns from `src/features.py`
  (`results/puma_feature_means.csv`, saved by step 2). This is the data every representation is a reduction of.
  - Because PCA is linear, projecting these means with the step 2 PCA gives exactly the PC1..PC26 profiles.
    Step 2 checks this every run. So the reference space and the existing profiles describe the same data.
- The old own-space metrics are still reported, so results within one representation can be compared with
  earlier runs. They are never used to compare representations.

Reference-space metrics, for every stage of every run:

| Metric | What it measures |
|---|---|
| `reference_variance_explained` | the share of between-PUMA variation in all 178 feature columns that lies between districts (the headline number) |
| `mean_field_variance_explained` | the same, computed per field (age, income, occupation, ...) and averaged, so that fields with many one-hot columns (e.g. ancestry) do not outweigh fields with one (e.g. age) |
| `reference_similarity_cut` | the share of reference-graph similarity cut by district borders (same edges, same σ rule, distances in the reference space) |
| `field_variance_explained.csv` | the per-field numbers themselves, for the final maps |

Representation quality is also measured **before any clustering**, so a clustering result can be traced
back to what the representation kept or lost:

| Metric | Question |
|---|---|
| trustworthiness (10 neighbors) | Are a PUMA's nearest neighbors in the representation also near it in the reference space? |
| distance correlation (Spearman, all pairs) | Are large distances kept? UMAP does not try to keep them. |
| neighbor-edge correlation (Spearman, graph edges only) | Are the distances the similarity graph is built from kept? |

### Known bias of the yardstick

Variance explained is a Euclidean variance measure, and PCA is the linear method that keeps the most
Euclidean variance. So the headline metric somewhat favors PCA, and UMAP, which deliberately bends large
distances, starts at a disadvantage. That is still the right headline: "people in a district have similar
characteristics" is a statement about the original features, not about any embedding. But a UMAP loss
here means "less homogeneous districts in the original features", not "UMAP found no structure".
The trustworthiness and per-field numbers show what UMAP did keep.

## 3. Design decisions

**UMAP is fit on the 144 PUMA feature means, not on every adult.** The PCA profiles average every adult's PCA
coordinates, which equals the PCA of the PUMA mean only because PCA is linear. UMAP is not linear, so the
average of adults' UMAP coordinates has no clear meaning. Using UMAP's `transform` on the PUMA means
doesn't help either: a PUMA mean has fractional one-hot values that no real adult has, so it lands
wherever its nearest adults happen to be.

**That adds a second difference, which a control separates out.** pca and umap now differ in two ways:
linear vs nonlinear, and fit on adults vs fit on PUMAs. A third representation, `pca_puma` (PCA fit on the
same 144 PUMA means, unweighted, 26 dimensions), shares everything with umap except being linear:

| Comparison | Isolates |
|---|---|
| pca vs pca_puma | fitting on PUMAs instead of adults |
| pca_puma vs umap | linear vs nonlinear (the actual UMAP question) |

**Settings fixed in advance, not tuned on district results:**

| Setting | Value | Why |
|---|---|---|
| dimensions | 26 | same as PCA, so dimension count is not a second difference |
| `n_neighbors` | 15 | UMAP default (about 10% of 144 PUMAs) |
| `min_dist` | 0.0 | the UMAP documentation's recommendation for clustering |
| metric | Euclidean | same geometry as PCA and the reference space |
| `random_state` | the run's seed | repeatable; UMAP is refit for every seed in `compare_methods.py` |
| `compatibility_layout` | True | pins the classic UMAP algorithm; umap-learn 0.6 warns that its default will change to a different optimizer that gives different embeddings |

**Everything else stays as on the spectral branch:** the same features and `FIELD_WEIGHTS`, the same
neighbor edges, the same σ rule (median neighbor distance, recomputed in each representation's own space by
the same function), K = 26, the order cluster → repair → balance (tolerance 0.05), and the seeds.

## 4. Results

From `python src/compare_methods.py` (seeds 0-4). Unless a range is shown, all seeds gave the same number.

### Why the reference space was needed

Final maps, seed 0, UMAP profiles:

| Method | Variance explained in UMAP's own space | Same maps, reference space |
|---|---|---|
| agglomerative | 88.4% | 71.1% |
| spectral | 89.8% | 68.2% |

Scored in its own space, UMAP would look about 17-22 points better than PCA (69-73%). In the reference space it
is not better. For PCA, the two spaces agree to within 1 point at every stage, as expected for a linear projection that keeps 80% of variance.

### Representation quality (before any clustering)

| Representation | Trustworthiness (10 neighbors) | Distance correlation (all pairs) | Neighbor-edge distance correlation |
|---|---|---|---|
| pca | 0.999 | 0.999 | 0.998 |
| pca_puma | 1.000 | 1.000 | 1.000 |
| umap | 0.971-0.974 | 0.625-0.735 | 0.564-0.634 |

UMAP does what it is designed to do: it keeps each PUMA's nearest neighbors, and it does not keep larger distances.
The similarity graph's weights come from distances between neighboring PUMAs, and UMAP keeps those only loosely.

### Districts (final maps, min-max over seeds)

| Representation | Method | Worst pop. deviation | Reference variance explained | Mean over fields |
|---|---|---|---|---|
| pca | agglomerative | 21.6% | 69.0% | 61.2% |
| pca | spectral | 10.9% | 72.1% | 62.3% |
| pca_puma | agglomerative | 21.6% | 64.7% | 57.8% |
| pca_puma | spectral | 13.2% | 72.8% | 64.3% |
| umap | agglomerative | 13.2-19.2% | 65.5-71.1% (mean 68.0%) | 57.2-63.2% |
| umap | spectral | 7.5-11.8% | 62.0-69.4% (mean 66.2%) | 55.6-63.1% |

Splitting the pca → umap change into its two parts (means over seeds, reference variance explained):

| | Agglomerative | Spectral |
|---|---|---|
| pca → pca_puma (fit on PUMAs instead of adults) | -4.3 | +0.7 |
| pca_puma → umap (nonlinear instead of linear) | +3.3 (range +0.8 to +6.4) | -6.6 (range -10.8 to -3.4) |

### Seed dependence

PCA is deterministic. UMAP is not, and its maps change a lot with the seed. The Adjusted Rand Index between
final maps of different seeds averages 0.37 for agglomerative (range 0.31-0.47) and 0.51 for spectral
(0.37-0.78). Maps from completely different methods agree about 0.37. A single-seed UMAP result
would mostly reflect the seed.

### What UMAP keeps and loses (seed 0, final spectral maps, reference variance explained per field)

Compared with pca/spectral, umap/spectral keeps **economic** fields together better: field of degree +9,
income +7 to +8, education +7, hours worked +6, disability +8. It keeps **demographic and immigration**
fields together worse: sex -13, English ability -9, nativity -7, race, ancestry and birthplace -6.
This is one seed, so treat it as a pattern to check, not a result (`results/field_variance_explained.csv`).

### Conclusion

With these pre-set settings, UMAP is not a better representation than PCA for this pipeline. Its best
use is as a robustness check: the spectral advantage over agglomerative holds for PCA but not for UMAP,
where agglomerative is slightly better on average. The best combination remains pca/spectral or
pca_puma/spectral (72.1-72.8%, deterministic).

### Checks

- `puma_profiles.py` now also saves `puma_feature_means.csv`. Within one run, projecting the means with
  the PCA reproduces the PC profiles to 1.2e-7.
- Re-running step 2 on macOS gives PC profiles that differ from the committed ones (made on Windows) by
  up to 0.0037 (column correlations > 0.9998). This comes from float32 PCA arithmetic on different machines,
  not from the data: populations and sample counts are identical. Both versions give identical district maps for
  both methods (Adjusted Rand Index 1.0), so the committed `puma_profiles.csv` was kept.
- Re-weighting the committed edges with the PCA profiles reproduces `puma_edges.csv` (to 3e-17), so all
  representations' graphs use the same rule. All have the same 377 edges.
- The committed PCA files (`puma_profiles.csv`, `puma_edges.csv`, `districts_agglomerative.csv`,
  `districts_spectral.csv`) are byte-identical after the change.
- UMAP with a fixed seed gives identical embeddings run to run. umap/spectral seed 0 had 1 split district before
  repair; the repair fixed it (1 PUMA moved). No final map has a split district.

### Possible next experiments (not done here)

- UMAP settings sensitivity (`n_neighbors` 5/30, fewer dimensions), reported as secondary results and never used
  to choose the headline.
- An ensemble over UMAP seeds (co-association matrix of the seeds' maps, then cluster that) to get one
  stable UMAP-based map.
