# Preventing Gerrymandering with Community-Similarity Clustered Graphs

CS 4701 project by Davey Seeman (djs467), Jiasheng Shi (js3672), and Sergio Lopez (sal292).

We build a similarity graph of individuals from ACS-PUMS census microdata and
cluster it into district-sized communities with different dimensionality reduction and clustering algorithms.

**AI Keywords**: Machine Learning, Spectral Clustering, Similarity Graphs, Ethics

**Application setting**: Forming optimal voting district arrangement for states in New York


## Project layout

```
.
├── requirements.txt          # setup: Python packages (section 1)
├── src/
│   ├── __init__.py           # setup: makes src/ a package (for python -m src.pums_loader)
│   ├── pums_loader.py        # step 1: downloads + loads ACS-PUMS person records
│   ├── display_table.py      # step 1: prints the first 5 rows and the list of columns
│   ├── features.py           # step 1: turns each adult into a numeric feature vector
│   ├── run_pca.py            # step 2a: PCA on adults: explained variance, which fields drive each component
│   ├── puma_profiles.py      # step 2a: PCA-of-adults profile + population per PUMA, and the reference space
│   ├── reduce_profiles.py    # step 2b: PCA-of-PUMAs and UMAP profiles (+ PCA-of-PUMAs explained variance)
│   ├── puma_graph.py         # step 3: neighboring PUMAs + similarity weights
│   ├── cluster_districts.py  # step 4: PUMAs -> 26 connected, balanced districts (one method)
│   ├── compare_methods.py    # step 4: every representation and method, scored side by side
│   └── draw_districts.py     # step 5: district maps (PNG)
├── results/                  # CSV outputs of steps 2-4, maps/ from step 5
└── data/                     # downloaded data; NOT tracked by git
    ├── raw/pums/2024_5-Year/ # step 1: ACS-PUMS person records
    └── raw/tiger/            # step 3: PUMA boundaries; step 5: New York land outline
```

## 1. Set up the Python environment

Requires **Python 3.12**.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Load the ACS-PUMS data

We use the **2024 ACS 5-Year PUMS person records** for **New York**.
The first run downloads about 140 MB from census.gov into `data/raw/pums/`
and extracts the CSV; later runs reuse the local files.

```
python -m src.pums_loader --state NY
```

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

```
python src\features.py                 # build the matrix and list columns per field
python src\run_pca.py                  # PCA on all NY adults (~1 min)
python src\run_pca.py --sample 200000  # faster, on a random subset
```

## 4. From people to districts

PUMS only tells us each person's PUMA (an area of ~100k-250k people), not
their address, so districts are built from whole PUMAs (144 in NY).

Run the steps in order; each saves a CSV in `results/` that the next one reads:

```
python src\puma_profiles.py                       # step 2 (~1 min)
python src\reduce_profiles.py                     # step 2b: UMAP and PCA-of-PUMAs profiles (seconds)
python src\puma_graph.py                          # step 3 (downloads the 1.6 MB boundary file once)
python src\puma_graph.py --representation pca_puma  # step 3 for the PCA-of-PUMAs profiles (same edges)
python src\puma_graph.py --representation umap    # step 3 for the UMAP profiles (same edges)
python src\cluster_districts.py                   # step 4, agglomerative (--tolerance 0.10 to allow +-10%)
python src\cluster_districts.py --method spectral # step 4, spectral
python src\cluster_districts.py --method spectral --representation umap   # step 4 on UMAP profiles
python src\compare_methods.py                     # step 4, every representation and method side by side (~20 s)
python src\draw_districts.py --raw                # step 5, final + before-balancing map (downloads the 3 MB state outline once)
python src\draw_districts.py --method spectral --representation umap      # step 5 for any other result
```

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


### Comparing methods

`python src\compare_methods.py` runs every representation with every method through the same pipeline
for seeds 0-4 (UMAP is refit for each seed) and saves:

| File | Contents |
|---|---|
| `results/method_comparison.csv` | one row per representation, method, seed and stage (`raw` = before balancing, `balanced` = after), with every metric |
| `results/representation_quality.csv` | before clustering: Spearman correlation between PUMA-to-PUMA distances in each representation and in the reference space |

Current results, as the mean over seeds 0-4 (pca and pca_puma give the same districts for every seed).
"Before balancing" is straight from the clustering, which ignores population; the other columns are the
final (balanced) maps. `compare_methods.py` prints this table:

| Representation | Method | Worst pop. deviation before balancing | Worst pop. deviation after balancing | Variance of reference space captured | Mean over fields |
|---|---|---|---|---|---|
| pca | agglomerative | 630.6% | 21.6% | 69.0% | 61.2% |
| pca | spectral | 83.8% | 10.9% | **72.1%** | 62.3% |
| pca_puma | agglomerative | 482.3% | 21.6% | 64.7% | 57.8% |
| pca_puma | spectral | 116.1% | 13.2% | **72.8%** | 64.3% |
| umap | agglomerative | 292.6% | 16.0% | 68.0% | 61.2% |
| umap | spectral | 101.2% | 10.0% | 66.2% | 59.6% |

## 5. District maps

`src/draw_districts.py` merges each district's PUMA shapes, trims them to New York's
land outline, and saves the map in `results/maps/` (state view + NYC zoom); for a
representation other than `pca`, `_<representation>` is added to each name (e.g. `districts_spectral_umap.png`):

| File | Shows |
|---|---|
| `districts_<method>.png` | final districts (after repair and population balancing) |
| `districts_<method>_raw.png` | with `--raw` only: districts straight from the clustering |

The committed maps are the 6 final maps (3 representations × 2 methods) and one before-balancing map,
`districts_agglomerative_raw.png` (pca + agglomerative).

