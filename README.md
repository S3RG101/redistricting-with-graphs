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
│   ├── puma_graph.py      # step 3: neighboring PUMAs + similarity weights
│   ├── cluster_districts.py  # step 4: PUMAs -> 26 connected, balanced districts (--method)
│   ├── compare_methods.py # step 4 for every method, scored side by side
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
python src\puma_graph.py                          # step 3 (downloads the 1.6 MB boundary file once)
python src\cluster_districts.py                   # step 4, agglomerative (--tolerance 0.10 to allow +-10%)
python src\cluster_districts.py --method spectral # step 4, spectral
python src\compare_methods.py                     # step 4, every method side by side (~10 s)
python src\draw_districts.py                      # step 5 (downloads the 3 MB state outline once)
python src\draw_districts.py --method spectral    # step 5 for the spectral districts
```

| Step | What it does | Output |
|---|---|---|
| 2. Profiles | PCA (26 components, ~80% of variance) on adults; average each PUMA's adults weighted by `PWGTP`; population = sum of `PWGTP` over everyone, children included | `results/puma_profiles.csv` |
| 3. Graph | Neighbors = PUMAs whose TIGER/Line borders touch (water borders count, so Staten Island links to Brooklyn); weight = `exp(-distance² / σ²)` between profiles, σ = median neighbor distance | `results/puma_edges.csv` |
| 4. Districts | Cluster into 26 districts (`--method`, see below); repair any district that is in several pieces; then balance population by moving border PUMAs (or passing them along a chain of districts) | `results/districts_<method>.csv` |

Clustering methods (`--method`):

| Method | What it clusters | Connected districts? |
|---|---|---|
| `agglomerative` (default) | Ward clustering of the PC profile vectors, only ever merging neighbors | always, by construction |
| `spectral` | Spectral clustering (normalized cut) of the step 3 similarity graph: cuts where neighbor similarity is low | usually; the repair step fixes the rest |

Contiguity repair: a district in several pieces keeps its most populated piece; every other piece joins
the neighboring district it shares the most edge similarity with. It runs for every method (and changes
nothing when all districts are already connected).

Metrics, printed for every stage:

- **Profile variance explained**: how similar the PUMAs inside each district are (0-100%, higher is more
  similar), in the PC-26 profile space, population-weighted. This is what Ward minimizes, so it favors
  agglomerative before balancing.
- **Similarity cut**: share of the graph's total edge similarity that crosses district borders (lower = fewer
  similar neighbors split). This is close to what spectral optimizes, so it favors spectral.
- **Worst population deviation** and **split districts** (should be 0).

The district CSV keeps both the raw and the final district of every PUMA, so both stages can be mapped.

### Comparing methods

`python src\compare_methods.py` runs every method through the same pipeline for seeds 0-4 and saves
`results/method_comparison.csv` (one row per method, seed and stage) and `results/method_agreement.csv`
(Adjusted Rand Index between the methods' maps). Current results (identical for every seed):

| Method | Stage | Worst pop. deviation | Profile variance explained | Similarity cut |
|---|---|---|---|---|
| agglomerative | raw | +630.6% | 87.5% | 15.8% |
| agglomerative | balanced | 21.6% | 69.6% | 52.4% |
| spectral | raw | 83.8% | 80.9% | 27.8% |
| spectral | balanced | 10.9% | 72.6% | 47.8% |

Neither method reaches the ±5% tolerance: balancing stops when no single or chain move helps.
The balanced maps share little (Adjusted Rand Index 0.37).

### What stays fixed between experiments

To compare methods fairly, only the method under test changes. Everything else stays the same:
data and features (`FIELD_WEIGHTS` all 1.0), the PCA-26 profiles, the step 3 graph and its similarity
weights (σ = median neighbor distance; not tuned per method), 26 districts, the same order of steps
(cluster → repair → balance with tolerance 0.05), the same metrics for every stage, and `random_state=0`.
`python src\cluster_districts.py` (agglomerative) must still reproduce the committed
`results/districts_agglomerative.csv` exactly. See `docs/next_step_spectral_clustering.md`.

## 5. District maps

`src/draw_districts.py` merges each district's PUMA shapes, trims them to New York's
land outline, and saves three maps per method in `results/maps/` (state view + NYC zoom):

| File | Shows |
|---|---|
| `districts_<method>.png` | final districts (after repair and population balancing) |
| `districts_<method>_raw.png` | districts straight from the clustering |
| `population_deviation_<method>.png` | each final district's population vs the ideal (blue = too few, red = too many) |

Colors only make neighboring districts different (4 colors, checked for
color-blind safety); the number on each piece identifies the district.

Known issue: neighbors in step 3 come from TIGER/Line shapes, which extend into
water, so some districts are joined only across water (e.g. Staten Island + the
Rockaways + Nassau's south shore; Westchester + Nassau across Long Island Sound).
On the maps these show as a district with several separate pieces.
