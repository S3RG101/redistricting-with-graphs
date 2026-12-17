# Preventing Gerrymandering with Community-Similarity Clustered Graphs

CS 4701 project by Davey Seeman (djs467), Jiasheng Shi (js3672), and Sergio Lopez (sal292).

We build a similarity graph of individuals from ACS-PUMS census microdata and
cluster it into district-sized communities with different dimensionality reduction and clustering algorithms.

## Project layout

```
.
├── check_environment.py   # verifies the libraries work
├── requirements.txt       # exact versions for Python packages
├── src/
│   ├── __init__.py
│   ├── pums_loader.py     # downloads + loads ACS-PUMS person records
│   ├── features.py        # turns each person into a numeric feature vector
│   ├── run_pca.py         # PCA experiment: how much each field drives the result
│   ├── puma_profiles.py   # step 2: one community profile + population per PUMA
│   ├── reduce_profiles.py # step 2b: UMAP (and the PCA-of-PUMAs control) profiles
│   ├── puma_graph.py      # step 3: neighboring PUMAs + similarity weights
│   ├── cluster_districts.py  # step 4: PUMAs -> 26 connected, balanced districts (--method)
│   ├── compare_methods.py # step 4 for every representation and method, scored side by side
│   └── draw_districts.py  # step 5: district maps (PNG)
├── docs/                  # plans for next steps
├── results/               # small CSV outputs of steps 2-4, maps/ from step 5
└── data/                  # created by the loaders; NOT tracked by git
    ├── raw/pums/2024_5-Year/
    └── raw/tiger/         # PUMA boundary shapefile
```

## 1. Set up the Python environment (one time)

Requires **Python 3.12**.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run this once and retry:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Then check that everything works:

```
python check_environment.py
```

> If pip fails with `CERTIFICATE_VERIFY_FAILED` (common behind antivirus or campus
> proxies), add `--use-feature=truststore` to the pip commands so pip uses your
> operating system's certificate store.

## 2. Load the ACS-PUMS data

We use the **2024 ACS 5-Year PUMS person records** for **New York**.
The first run downloads about 140 MB from census.gov into `data/raw/pums/`
and extracts the CSV; later runs reuse the local files.

```
python -m src.pums_loader --state NY
```

Options: `--period 1-Year` (smaller sample), `--all-columns` (load all ~290
columns instead of the default subset), `--state CA` (any other state).

From Python / a notebook:

```python
from src.pums_loader import load_pums_persons

people = load_pums_persons(state="NY")   # pandas DataFrame, one row per person
```

Notes on the data:

- `PWGTP` is the person weight: how many real people each row represents.
- `PUMA` (with `STATE`) is the finest geography available (~100k+ people each).
- Code columns (e.g. `OCCP`, `SCHL`, `LANP`) are text codes stored as pandas `category`
  (leading zeros kept, ~170 MB for NY); look the codes up in the
  [PUMS data dictionary](https://www.census.gov/programs-surveys/acs/microdata/documentation.html).
- `*_ADJ` income columns are in constant 2024 dollars (adjusted with `ADJINC`).

## 3. Build feature vectors and run PCA

`src/features.py` keeps adults (18+) and turns each one into a vector of
178 numbers (NY). Each field is converted according to its type:

| Type | Fields | Conversion |
|---|---|---|
| Continuous | `AGEP`, `WKHP`, `JWMNP`, `PINCP_ADJ`, `PERNP_ADJ` | blank → 0, signed log on income, standardized |
| Ordered codes | `SCHL`, `ENG` | code → number (blank `ENG` = English only → 0), standardized |
| Yes/no | `SEX`, `NATIVITY`, `DIS` | 0/1 |
| Categories | `MAR`, `CIT`, `MIL`, `MIG`, `ESR`, `COW`, `JWTRNS`, `RAC1P`, `HISP`, `SOCP`, `INDP`, `FOD1P`, `POBP`, `LANP`, `ANC1P` | one-hot; blank = its own "NA" category; categories under 0.5% of people merged |

Codes with hundreds of values are grouped first: occupation → 23 SOC major
groups, industry → ~19 sectors, field of degree → broad field, birthplace → regions.

Not used as features: IDs (`SERIALNO`, `SPORDER`), geography (`STATE`, `PUMA`),
the weight `PWGTP`, `OCCP` (same as `SOCP`) and `WAGP_ADJ` (almost the same as `PERNP_ADJ`).

How much each field counts is set in `FIELD_WEIGHTS` in `src/features.py` (all 1.0 by default).

```
python src\features.py                 # build the matrix and list columns per field
python src\run_pca.py                  # PCA on all NY adults (~1 min)
python src\run_pca.py --sample 200000  # faster, on a random subset
```

(On macOS/Linux use `/` instead of `\` in the paths.)

## 4. From people to districts

PUMS only tells us each person's PUMA (an area of ~100k-250k people), not
their address, so districts are built from whole PUMAs (144 in NY).

Run the steps in order; each saves a CSV in `results/` that the next one reads:

```
python src\puma_profiles.py                       # step 2 (~1 min)
python src\reduce_profiles.py                     # step 2b: UMAP and PCA-of-PUMAs profiles (seconds)
python src\puma_graph.py                          # step 3 (downloads the 1.6 MB boundary file once)
python src\puma_graph.py --representation umap    # step 3 for the UMAP profiles (same edges)
python src\cluster_districts.py                   # step 4, agglomerative (--tolerance 0.10 to allow +-10%)
python src\cluster_districts.py --method spectral # step 4, spectral
python src\cluster_districts.py --method spectral --representation umap   # step 4 on UMAP profiles
python src\compare_methods.py                     # step 4, every representation and method side by side (~20 s)
python src\draw_districts.py                      # step 5 (downloads the 3 MB state outline once)
python src\draw_districts.py --method spectral --representation umap      # step 5 for any other result
```

`--representation` is `pca` (default, the original files), `pca_puma` or `umap`; results of other
representations get `_<representation>` added to their file names.

| Step | What it does | Output |
|---|---|---|
| 2. Profiles | PCA (26 components, ~80% of variance) on adults; average each PUMA's adults weighted by `PWGTP`; population = sum of `PWGTP` over everyone, children included. Also each PUMA's weighted mean of all 178 feature columns: the fixed **reference space** every result is scored in | `results/puma_profiles.csv`, `results/puma_feature_means.csv` |
| 2b. Other profiles | UMAP, and PCA as a control, fit on the 144 PUMA feature means (see Representations below). Also prints the share of between-PUMA variance each `pca_puma` component explains (PC1 61.5%, 3 components reach 80%, all 26 keep 99.4%) | `results/puma_profiles_<representation>.csv`, `results/pca_puma_explained_variance.csv` |
| 3. Graph | Neighbors = PUMAs whose TIGER/Line borders touch (water borders count, so Staten Island links to Brooklyn); weight = `exp(-distance² / σ²)` between profiles, σ = median neighbor distance. Same edges for every representation; only the weights differ | `results/puma_edges[_<representation>].csv` |
| 4. Districts | Cluster into 26 districts (`--method`, see below); repair any district that is in several pieces; then balance population by moving border PUMAs (or passing them along a chain of districts) | `results/districts_<method>[_<representation>].csv` |

Clustering methods (`--method`):

| Method | What it clusters | Connected districts? |
|---|---|---|
| `agglomerative` (default) | Ward clustering of the PC profile vectors, only ever merging neighbors | always, by construction |
| `spectral` | Spectral clustering (normalized cut) of the step 3 similarity graph: cuts where neighbor similarity is low | usually; the repair step fixes the rest |

Representations (`--representation`), i.e. how each PUMA's profile vector is made:

| Representation | How | Why it is here |
|---|---|---|
| `pca` (default) | PCA fit on every adult, averaged per PUMA (step 2) | the original pipeline |
| `umap` | UMAP fit on the 144 PUMA feature means, 26 dimensions, `n_neighbors` 15, `min_dist` 0, seed = run seed | nonlinear: keeps each PUMA's nearest neighbors close, not large distances |
| `pca_puma` | PCA fit on the same 144 PUMA feature means, 26 dimensions | control: differs from `umap` only in being linear, and from `pca` only in being fit on PUMAs |

UMAP is fit on PUMA means rather than on adults because averaging nonlinear UMAP coordinates of adults has
no clear meaning (for PCA it does, since PCA is linear). See `docs/umap_representation.md`.

Contiguity repair: a district in several pieces keeps its most populated piece; every other piece joins
the neighboring district it shares the most edge similarity with. It runs for every method (and changes
nothing when all districts are already connected).

Metrics, printed for every stage. **Decisions use the representation; scores use a fixed reference space.**
Changing the representation changes the space the first two metrics are measured in, so they can only
compare results of the same representation:

- **Profile variance explained** (own space): how similar the PUMAs inside each district are (0-100%, higher
  is more similar), in the representation's profile space, population-weighted. This is what Ward minimizes,
  so it favors agglomerative before balancing. UMAP packs similar PUMAs tightly, so in UMAP space this is
  inflated (about 20 points above its reference-space value).
- **Similarity cut** (own graph): share of the graph's total edge similarity that crosses district borders
  (lower = fewer similar neighbors split). This is close to what spectral optimizes, so it favors spectral.
- **Reference variance explained**: the same as profile variance explained, but in the reference space
  (each PUMA's mean of all 178 feature columns), which is the same for every representation. **Use this to
  compare representations.** It is a Euclidean variance measure, which PCA keeps best by design, so it leans
  toward PCA somewhat.
- **Mean over fields**: reference variance explained computed separately per field (age, income, race, ...)
  and averaged, so fields with many one-hot columns do not dominate.
- **Reference similarity cut**: the similarity cut on the same edges with weights from the reference space.
- **Worst population deviation** and **split districts** (should be 0).

The district CSV keeps both the raw and the final district of every PUMA, so both stages can be mapped.

### Comparing methods

`python src\compare_methods.py` runs every representation with every method through the same pipeline
for seeds 0-4 (UMAP is refit for each seed) and saves:

| File | Contents |
|---|---|
| `results/method_comparison.csv` | one row per representation, method, seed and stage, with every metric |
| `results/method_agreement.csv` | Adjusted Rand Index between every pair of maps (1 = same districts) |
| `results/representation_quality.csv` | before clustering: trustworthiness and distance correlations vs the reference space |
| `results/field_variance_explained.csv` | reference variance explained per field, final maps |

Current results for the final (balanced) maps, as min-max over seeds 0-4. "Before balancing" is the worst
deviation of the map the balancing step starts from (straight from the clustering, after the contiguity
repair; the clustering ignores population). `compare_methods.py` prints these in its "Population balance" table:

| Representation | Method | Worst pop. deviation before balancing | Worst pop. deviation | Reference variance explained | Mean over fields | Same map every seed? |
|---|---|---|---|---|---|---|
| pca | agglomerative | 630.6% | 21.6% | 69.0% | 61.2% | yes |
| pca | spectral | 83.8% | 10.9% | **72.1%** | 62.3% | yes |
| pca_puma | agglomerative | 482.3% | 21.6% | 64.7% | 57.8% | yes |
| pca_puma | spectral | 116.1% | 13.2% | **72.8%** | 64.3% | yes |
| umap | agglomerative | 282.7-332.3% | 13.2-19.2% | 65.5-71.1% (mean 68.0%) | 57.2-63.2% | no |
| umap | spectral | 101.2% | 7.5-11.8% | 62.0-69.4% (mean 66.2%) | 55.6-63.1% | no |

- UMAP does not beat PCA on the reference space. With spectral clustering it is clearly worse (66.2% vs
  72.1-72.8%): UMAP keeps nearest neighbors (trustworthiness 0.97) but not the distances between neighboring
  PUMAs that the similarity graph is built from (correlation 0.56-0.63, vs 0.998 for PCA).
- UMAP's maps depend on its seed: the final maps of different seeds agree only 0.37 (agglomerative) and 0.51
  (spectral) on the Adjusted Rand Index, about as little as maps from different methods. Report UMAP results
  as a range over seeds, never one seed.
- UMAP gives better population balance (worst deviation 7.5-11.8% with spectral), but not reliably better
  communities.
- Neither method reaches the ±5% tolerance: balancing stops when no single or chain move helps.
- Before balancing, agglomerative (Ward) districts are far more unequal than spectral ones (up to 7.3x the
  ideal population vs about 2x). Ward only looks at similarity, so a large region of very similar PUMAs can
  end up as one district, while the normalized cut that spectral clustering uses penalizes very small pieces
  of the graph, which keeps the districts closer in size.

### What stays fixed between experiments

To compare fairly, only the thing under test (the clustering method or the representation) changes.
Everything else stays the same: data and features (`FIELD_WEIGHTS` all 1.0), the step 3 edges, the
similarity rule (σ = median neighbor distance in the representation's own space; not tuned per method
or representation), 26 dimensions per representation, 26 districts, the same order of steps
(cluster → repair → balance with tolerance 0.05), seeds 0-4, and the same metrics for every stage.

- Every step that makes a decision (clustering, similarity graph, repair) uses the representation under test.
  Every comparison across representations uses the **reference space** metrics, never the own-space ones.
- Representation settings (e.g. UMAP's `n_neighbors`, `min_dist`) are fixed in advance and not tuned
  against the district results.
- Anything random is run over several seeds, and reported as a range.
- `python src\cluster_districts.py` (agglomerative) must still reproduce the committed
  `results/districts_agglomerative.csv` exactly.

See `docs/next_step_spectral_clustering.md` and `docs/umap_representation.md`.

## 5. District maps

`src/draw_districts.py` merges each district's PUMA shapes, trims them to New York's
land outline, and saves three maps per method in `results/maps/` (state view + NYC zoom); for a
representation other than `pca`, `_<representation>` is added to each name (e.g. `districts_spectral_umap.png`):

| File | Shows |
|---|---|
| `districts_<method>.png` | final districts (after repair and population balancing) |
| `districts_<method>_raw.png` | districts straight from the clustering |
| `population_deviation_<method>.png` | each final district's population vs the ideal (blue = too few, red = too many) |

The committed UMAP maps are for seed 0, one of several quite different possible maps (see above).
For `pca_puma` only the final maps are committed, drawn with `--final-only` (skips the raw and deviation maps):

```
python src\draw_districts.py --method agglomerative --representation pca_puma --final-only
python src\draw_districts.py --method spectral --representation pca_puma --final-only
```

Colors only make neighboring districts different (4 colors, checked for
color-blind safety); the number on each piece identifies the district.

Known issue: neighbors in step 3 come from TIGER/Line shapes, which extend into
water, so some districts are joined only across water (e.g. Staten Island + the
Rockaways + Nassau's south shore; Westchester + Nassau across Long Island Sound).
On the maps these show as a district with several separate pieces.
