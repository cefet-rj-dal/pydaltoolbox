# R ↔ Python parity — `daltoolbox` → `pydaltoolbox`

Reproducible artifacts that verify, family by family, that `pydaltoolbox` reproduces the R
package `daltoolbox`. Methodology (the canonical backbone) and the verdict matrix: `../parity.md`.
Uniformization standard across the five Python ports: `../parity-uniformizacao.md`.

**Profile:** R — *reimplementation* (R and Python are independent implementations; tolerance is
tied to the mechanism: exact ≤1e-9 / selected-set exact for deterministic code, looser for
stochastic/backend/penalty-sensitive cases).

## Committed references (R-free at test time)

The R-verified invariants are committed here as JSON and loaded by the guards, so the suite
runs without R:

| Family | Reference | Guard | What is pinned |
|---|---|---|---|
| Feature selection | `feature_selection_ref.json` | `tests/test_quality_feature_selection.py` | R-verified selected feature **sets** (fss, gaussian-stepwise, ReliefF, info-gain) |
| Pattern mining | `patterns_ref.json` | `tests/test_quality_patterns.py` | R arules frequent itemsets+supports and single-consequent rules (support/conf/lift) |
| Transformations | `transforms_ref.json` | `tests/test_quality_transforms.py` | R `prcomp` PCA rows; `categ_mapping` column set/naming |

Loose, behavioral guards that do **not** pin an R value (by design — stochastic/penalty-sensitive
mechanisms) have no JSON reference: regression (`test_quality_regression.py`), classification
(`test_quality_classification.py`), clustering (`test_quality_clustering.py`), and the lasso /
binomial-stepwise cases. These assert "beats baseline / not degenerate / within a documented
range" per the methodology, not value-wise equality.

## Generators

The runnable scripts now live **here** (migrated from `daltoolbox/develop/parity/` in Phase B1).
Run the Python producer first (it freezes the input to CSV), then the R consumer, which
`devtools::load_all`s the R `daltoolbox` package and reads the same CSV:

```sh
python develop/parity/classification_breast.py     # writes breast_*.csv here
Rscript --vanilla develop/parity/classification_breast.R
```

| Family | Python producer | R consumer |
|---|---|---|
| Regression | (split exported once) | `regression_diabetes.R` *(frozen split; `regression_diabetes_ownsplit.R` keeps the old own-split variant as the §2 cautionary artifact)* |
| Classification | `classification_breast.py` | `classification_breast.R` |
| Clustering | `clustering_iris.py` | `clustering_iris.R` |
| Feature selection | `featsel.py` | `featsel.R` → `feature_selection_ref.json` |
| Pattern mining | `patterns_apriori.py` | `patterns_apriori.R` → `patterns_ref.json` |
| Transformations | `transforms.py` (+ `transforms_compare.py`) | `transforms.R` → `transforms_ref.json` (+ `out_r_*.csv`) |

> **Direct JSON generation (Phase B complete).** `featsel.R`, `patterns_apriori.R`, and
> `transforms.R` write their `<family>_ref.json` files directly (via `jsonlite::write_json`)
> when executed with `Rscript --vanilla`. The `out_*.csv` intermediates produced by
> `transforms.R` / `transforms.py` for full matrix diffs are git-ignored.
