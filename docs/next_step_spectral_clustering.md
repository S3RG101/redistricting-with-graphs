# Next step: spectral clustering on the PUMA similarity graph

Status: implemented on branch `plan/next-step-clustering`. The results match the feasibility
check in §2, and all the checks in §5 pass.

## 1. Where the pipeline stands

| Step | File | Output | Status |
|---|---|---|---|
| Features | `src/features.py` | 178 columns per adult | done |
| 2. Profiles | `src/puma_profiles.py` | PCA-26 weighted mean per PUMA → `results/puma_profiles.csv` | done |
| 3. Graph | `src/puma_graph.py` | queen-contiguity edges + `similarity = exp(-d²/σ²)` → `results/puma_edges.csv` | done |
| 4. Districts | `src/cluster_districts.py` | Ward agglomerative (connectivity-constrained) → `balance_population` | done |
| 5. Maps | `src/draw_districts.py` | 3 PNGs | done |

**Gap:** step 3 computes a similarity weight for every edge, but step 4 never reads it.
`cluster_agglomerative` only uses the graph's 0/1 structure (which PUMAs touch);
Ward measures similarity again from the PC vectors. So the "graph" in the project
title currently works only as a contiguity constraint.

## 2. Recommendation: spectral clustering

Run `sklearn.cluster.SpectralClustering(affinity="precomputed")` on the step-3
similarity matrix (non-zero only between neighboring PUMAs), with 26 clusters.

Why this one:

1. **It uses the graph we already built.** Spectral clustering minimizes the
   normalized cut of the weighted PUMA graph. It splits where the similarity
   weights are low and keeps strongly similar neighbors together. This is the
   "community-similarity clustered graph" in the project title.
2. **It changes only one thing.** It replaces only the clustering call in step 4.
   Features, PCA, profiles, graph, weights, balancing, and metrics stay
   byte-for-byte the same (see §3).
3. **It's a different kind of method from the baseline.** Ward greedily merges neighbors bottom-up
   (local). Spectral solves one eigenproblem over the whole graph (global). Comparing
   the two tells us something; comparing Ward with average linkage, for example, would tell us much less.
4. **It needs no new dependencies.** It's already in scikit-learn (`requirements.txt` mentions
   it). `assign_labels="cluster_qr"` is deterministic.

### Feasibility check (already run on the committed CSVs)

I ran a throwaway script on `results/puma_profiles.csv` and `results/puma_edges.csv`,
using the repo's own `cluster_agglomerative`, `balance_population`, and
`profile_variance_explained`. Tolerance was 0.05 for both methods.

| Method | Stage | Split districts | Worst pop. deviation | Profile variance explained | Similarity cut |
|---|---|---|---|---|---|
| Agglomerative (current) | raw | 0 | +630.6% | **87.5%** | 15.8% |
| Agglomerative (current) | balanced | 0 | 21.6% | 69.6% | 52.4% |
| Spectral, `cluster_qr` | raw | 0 | 83.8% | 80.9% | 27.8% |
| Spectral, `cluster_qr` | balanced | 0 | **10.9%** | **72.6%** | 47.8% |
| Spectral, `discretize` | balanced | 0 | 10.2% | 73.1% | 53.0% |

(Similarity cut = the share of total edge similarity that crosses district
borders. Lower means fewer similar neighbors were separated.)

What this shows:
- The agglomerative run reproduces the committed `districts_agglomerative.csv`
  exactly, so the comparison uses the same code.
- Ward's raw output has one very large district (+630%). Balancing then has to
  make big changes, and similarity drops from 87.5% to 69.6%. Spectral starts much
  closer to equal populations, so the *same* balancer ends with better
  balance **and** higher similarity.
- **Already true today:** the README sets a target of ±5%, but balancing stops at
  21.6% for the current agglomerative map. Neither method reaches 5%. This plan
  does not change that. Changing the balancer would change a variable we are
  holding fixed. It's a separate follow-up (§6).
- Spectral can produce districts in several pieces: `assign_labels="kmeans"` with
  seed 1 gave 1 such district. So the pipeline needs a contiguity repair step,
  applied to **every** method (§4.2).

## 3. Experimental protocol: what stays fixed

The independent variable is **the clustering algorithm**. Everything else is fixed:

| Fixed | Value / source |
|---|---|
| Data | 2024 ACS 5-Year PUMS, NY, adults ≥ 18 for profiles, all ages for population |
| Features | `src/features.py`, `FIELD_WEIGHTS` all 1.0 |
| Representation | PCA-26 PUMA profiles, `results/puma_profiles.csv` (not regenerated) |
| Graph | `results/puma_edges.csv`: the same neighbors, the same `similarity`, σ = median neighbor distance |
| Contiguity rule | the same neighbor set for constraints, the repair step, and split-district checks |
| K | 26 |
| Pipeline order | raw clustering → `repair_contiguity` → `balance_population(tolerance=0.05, max_steps=1000)` → renumber |
| Metrics | `profile_variance_explained` (PC-26 space, population-weighted), worst population deviation, split districts, similarity cut. Reported for **both** stages and **both** methods |
| Randomness | `random_state=0`. `cluster_qr` doesn't depend on the seed, and §5 checks that |

Rules:
- **Don't tune spectral against the evaluation metrics.** The σ in the similarity weights
  stays at the step-3 value. Ward has no matching setting, so tuning σ for
  spectral alone would favor it. A σ sensitivity run (×0.5, ×2) can be reported,
  labeled as secondary, and never used to pick the headline number.
- **Pick the label assignment before comparing.** Use `cluster_qr` because it's
  deterministic, even though `discretize` scored slightly higher in the check above.
- **Each metric favors one method, so report all of them.** Profile variance explained is
  exactly the objective Ward minimizes, so it favors Ward at the raw stage.
  Similarity cut is close to spectral's objective. The headline comparison is
  the **balanced** stage (the map we'd actually publish), on profile variance
  explained and worst deviation, with the cut shown next to them.

## 4. Implementation

Write it in the same style as the existing code: plain loops, a docstring on each function,
a `main()` with argparse, and paths from `RESULTS_DIR`.

### 4.1 `src/cluster_districts.py`

1. `build_similarity_matrix(pumas, edges)`: a symmetric `csr_matrix` with
   `edges["similarity"]` at (A, B) and (B, A). Same PUMA order as
   `build_connectivity_matrix`.
2. `cluster_spectral(pumas, edges, number_of_districts, random_state=0)`:
   ```python
   model = SpectralClustering(n_clusters=number_of_districts, affinity="precomputed",
                              assign_labels="cluster_qr", random_state=random_state)
   labels = model.fit_predict(build_similarity_matrix(pumas, edges))
   ```
   Check that `labels` has exactly `number_of_districts` distinct values, and raise an error otherwise.
3. `repair_contiguity(assignment, neighbors, edges, population)`: for each district
   with more than one connected piece, keep the piece with the most people. Give
   each smaller piece to the neighboring district it shares the most total
   edge similarity with. Repeat until no district has more than one piece, and
   return `(assignment, pumas_moved)`. Agglomerative output is always connected,
   so for it this does nothing. Check that in §5.
4. Choose the method with a dictionary `METHODS = {"agglomerative": ..., "spectral": ...}`
   and `--method` (default `agglomerative`, so the current command still works).
   Both functions take `(pumas, vectors, neighbors, edges, k)` and ignore what they don't use.
5. `main()`: raw → `summarize("raw clustering")` → `repair_contiguity` →
   `summarize("after repair")` → `balance_population` → `summarize("after balancing")`.
   Save to `RESULTS_DIR / f"districts_{method}.csv"`, with the same columns as now.
6. `summarize()`: add the similarity-cut column. That means passing `edges`. It's
   a new metric, so it's printed for agglomerative as well.

### 4.2 `src/draw_districts.py`

- Add `--method` (default `agglomerative`). Get `DISTRICTS_PATH` from it.
- Name the outputs `districts_{method}.png`, `districts_{method}_raw.png`, and
  `population_deviation_{method}.png`. Rename the existing
  `population_deviation.png` to `population_deviation_agglomerative.png`.
- Build titles and subtitles from a `METHOD_LABELS` dictionary instead of the
  hard-coded word "agglomerative".

### 4.3 New `src/compare_methods.py`

- Read profiles and edges once. Run every method in `METHODS` through the same
  steps (the functions from 4.1, not copies of them).
- Write `results/method_comparison.csv` with one row per (method, stage). Columns:
  districts, split districts, worst deviation, profile variance explained,
  similarity cut, single moves, chain moves, PUMAs moved by repair.
- Also write the Adjusted Rand Index between the balanced maps, so the results
  show how different the two maps really are.
- `--seeds 0 1 2 3 4`: run spectral for each seed and report the min and max of each metric.

### 4.4 `README.md`

- Add a spectral row to the step-4 table and the new commands
  (`python src/cluster_districts.py --method spectral`, `python src/draw_districts.py --method spectral`,
  `python src/compare_methods.py`).
- Add a short section, "What stays fixed between experiments", based on §3.
- Change "±5%" to report the worst deviation each method actually reaches.

## 5. Checks before merging

1. **No change for the old method:** `python src/cluster_districts.py` (agglomerative) writes a
   `districts_agglomerative.csv` identical to the committed one (`git diff --exit-code results/`), and
   repair moves 0 PUMAs.
2. **Contiguity:** no spectral district has more than one piece after repair or after balancing.
3. **Determinism:** two runs of `--method spectral` give identical CSVs. Seeds 0–4 give the same
   labels with `cluster_qr`.
4. **Population totals:** district populations add up to the state total, and every PUMA appears exactly once.
5. **Sanity:** balanced spectral comes out close to §2 (about 72–73% profile variance explained, about 11% worst
   deviation). A large gap means some input differs from the committed CSVs.
6. **Maps:** check the spectral PNGs by eye, especially the districts joined across water (README known issue).
   Both methods share this, so it doesn't change the comparison.

## 6. Out of scope (later experiments)

- **The balancer can't reach ±5%.** This is shared by both methods. Fixing it is
  its own experiment, and every method would be re-run with the new balancer.
- **Changing the representation** (MCA/FAMD, UMAP, an autoencoder) changes two
  things at once: the similarity weights (σ and distances come from PC space) and
  the space where profile variance explained is measured. To compare
  representations fairly, first add a fixed evaluation space, such as PUMA
  weighted means of the full 178-column standardized feature matrix saved by step 2.
  Then report every experiment in that space as well as in its own.
- **Spatially constrained trees** (SKATER/REDCAP via `spopt`) are a reasonable third
  clustering method once this comparison setup exists.
