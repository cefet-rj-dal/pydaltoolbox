# Parity Execution Results — `daltoolbox` ↔ `pydaltoolbox`

*Profile R (reimplementation). Normative 3-layer standard: [`parity.md`](parity.md). Runnable
generators and committed JSON references: [`develop/parity/`](parity/README.md).*

---

## 1. Design & API Parity (R ↔ Python Mapping)

Conventions: R S3 constructors in `snake_case` become `PascalCase` classes in Python; S3 generics
(`fit`/`action`/`evaluate`/…) become instance methods; `data.frame` → `pandas.DataFrame`.
Legend: `✅` ported · `➡️` moved to sibling DAL package · `🎓` moved to `datamining` course.

### Core / Experiment Line
| R (file) | R (symbol) | Python | Status |
|---|---|---|---|
| `dal_base.R` | `dal_base`, `set_params` | `DalBase`, `.set_params()` | ✅ |
| `dal_learner.R` | `dal_learner`, `action` | `DalLearner`, `.action()` | ✅ |
| `trans_transform.R` | `dal_transform`, `transform`, `inverse_transform` | `DalTransform`, `.transform()`, `.inverse_transform()` | ✅ |
| `dal_predictor.R` | `predictor`, `fit`, `evaluate`, `predict` | `Predictor`, `.fit()`, `.evaluate()`, `.predict()` | ✅ |
| `dal_tune.R` | `dal_tune`, `select_hyper` | `DalTune`, `.select_hyper()` | ✅ |
| `dal_adjust.R` | `adjust_class_label/data.frame/factor/matrix` | `adjust_class_label/dataframe/factor/matrix` | ✅ |
| `data.R` | datasets (`iris`, `Diabetes`, …) | `datasets.iris/diabetes/boston` | ✅ |

### Sampling, Classification, Regression, Clustering
| Family | R | Python | Status |
|---|---|---|---|
| Sampling | `data_sample`, `sample_random/stratified/simple/groups`, `train_test`, `k_fold`, `train_test_from_folds` | `DataSample`, `SampleRandom/Stratified/Simple/Groups`, `.train_test()`, `.k_fold()`, `train_test_from_folds` | ✅ |
| Classification | `classification`, `cla_dtree/rpart/knn/nb/majority/rf/bagging/boosting/svm/mlp/glm/multinom/glmnet/xgboost`, `cla_tune` | `Classification`/`SklearnClassification`, `ClaDtree/Rpart/Knn/Nb/Majority/Rf/Bagging/Boosting/Svm/Mlp/Glm/Multinom/Glmnet/Xgboost`, `ClaTune` | ✅ |
| Regression | `regression`, `reg_lm/dtree/knn/rf/svm/mlp`, `reg_tune` | `Regression`/`SklearnRegression`, `RegLm/Dtree/Knn/Rf/Svm/Mlp`, `RegTune` | ✅ |
| Clustering | `clusterer`, `cluster_kmeans/dbscan/hdbscan/optics/gmm/hclust/pam/cmeans`, `clu_tune`, `cluutils` | `Clusterer`, `ClusterKmeans/Dbscan/Hdbscan/Optics/Gmm/Hclust/Pam/Cmeans`, `CluTune`, `clustering.metrics` | ✅ |

### Transformations, Pattern Mining, Autoencoders, Graphics
| Family | R | Python | Status |
|---|---|---|---|
| Transformations | `minmax`, `zscore`, `na_removal`, `imputation_simple/predictive/tree/indicator`, `outliers_boxplot/gaussian`, `categ_mapping`, `dt_pca`, `feature_selection_corr/fss/info_gain/lasso/relief/stepwise`, `feature_generation`, `aggregation`, `hierarchy_cut`, `fit_curvature_max/min`, `smoothing*`, `sample_balance`, `bal_oversampling/subsampling` | `MinMax`, `ZScore`, `NaRemoval`, `ImputationSimple/Predictive/Tree/Indicator`, `OutliersBoxplot/Gaussian`, `CategMapping`, `DtPca`, `FeatureSelectionCorr/Fss/InfoGain/Lasso/Relief/Stepwise`, `FeatureGeneration`, `Aggregation`, `HierarchyCut`, `FitCurvatureMax/Min`, `Smoothing*`, `SampleBalance`, `BalOversampling/Subsampling` | ✅ |
| Pattern mining | `pattern_miner`, `patutils`, `pat_apriori`, `pat_prefix_span`, `pat_dara`, `pat_rules_tidy`, `pat_rule_filter_*`, `pat_support/confidence_threshold` | `PatternMiner`, `PatUtils`, `PatApriori`, `PatPrefixSpan`, `dara`/`dara_score`, `pat_rules_tidy`, `RuleFilter*`, `SupportThreshold`/`ConfidenceThreshold` | ✅ |
| Autoencoders (base) | `autoenc_base_e`, `autoenc_base_ed` | `AutoencBaseE`, `AutoencBaseEd` | ✅ |
| Graphics (`[viz]`) | `grf_hist/density/density_class/boxplot/boxplot_class/bar/groupedbar/stackedbar/lollipop/pieplot/radar/scatter/points/correlation/parallel/pixel/dendrogram` | `plot_hist/density/density_class/boxplot/boxplot_class/bar/groupedbar/stackedbar/lollipop/pieplot/radar/scatter/points/correlation/parallel/pixel/dendrogram` | ✅ |
| Time-series graphics | `grf_series/ts/ts_pred` | moved to `pytspredit` (`plot_series/ts/ts_pred`) | ➡️ |
| Pair plots (GGally) | `grf_pair/grf_pair_adv` | moved to `datamining` course (`codes/`) | 🎓 |

All R `daltoolbox` public symbols are ported (zero pending items).

---

## 2. Behavioral Parity (Verdict Matrix & Findings)

Verdict legend: see [`parity.md`](parity.md).

| Family (R → Py) | Invariant | Verdict | Evidence | Guard / generator |
|---|---|---|---|---|
| Regression (diabetes) | test R² on the shared split | **backend** 🐞 | tree overfit fixed via `mindev`→`min_impurity_decrease` (port); other learners agree | `test_quality_regression.py` · `regression_diabetes.R` |
| Classification (breast) | test accuracy on the shared split | **backend** 🐞 | `cla_glm` prediction inversion fixed (**reference**): acc 0.04→0.96 | `test_quality_classification.py` · `classification_breast.{py,R}` |
| Clustering (iris) | external agreement (purity) | **quality** 🐞 | kmeans `nstart` (reference); DBSCAN `eps` off-by-one + curvature detector (port) | `test_quality_clustering.py` · `clustering_iris.{py,R}` |
| Feature selection | the **selected set** | **selected-set** / **backend** | corr/fss/ReliefF/info-gain/gaussian-stepwise exact; lasso & binomial-stepwise benign (CV-λ / separation) | `test_quality_feature_selection.py` · `featsel.{py,R}` · `feature_selection_ref.json` |
| Pattern mining (apriori) | itemset/rule set + support/conf/lift | **exact** / **structural** | itemsets+supports identical; single-consequent rules match; extra multi-consequent rules are an mlxtend backend property | `test_quality_patterns.py` · `patterns_apriori.{py,R}` · `patterns_ref.json` |
| Transformations (iris) | the **full transformed matrix** | **value-wise** 🐞 | all 8 transforms ≤1e-9; PCA `ddof=1` scaling (port); one-hot column-set/naming aligned (reference) | `test_quality_transforms.py` · `transforms.{py,R}` · `transforms_ref.json` |

Six families; **seven fixes** — six genuine defects (`RegDtree` overfit, `cla_glm` inversion,
k-means `nstart`, DBSCAN `eps` off-by-one, Reinsch `df=2` curvature detector, PCA `ddof=1`
scaling) plus one convention alignment (`categ_mapping` one-hot). **Three fixes landed on the R
reference side** (`cla_glm`, k-means `nstart`, one-hot). Direct JSON generators (`featsel.R`,
`patterns_apriori.R`, `transforms.R`) emit `*_ref.json` via `jsonlite::write_json`; `21/21`
parity guards pass.

---

## 3. Documentation, Credit & Examples Audit

- **Docstrings & roxygen:** full audit completed in `0.24.0` (Python + R roxygen `1d5f2d1`):
  0 prohibited phrases, all `Mirrors <file>.R` pointers valid, `UFCIRJ` applied.
- **Examples:** 107 Python notebooks (`notebooks/conversor.py`) = 107 R notebooks (1:1 parity,
  zero `.docx`, zero tracebacks).
- **README & PyPI metadata:** logo + dynamic badges (`pypi/v`, `pypi/dm`, `pypi/pyversions`,
  `github/stars`, `License`), zero hardcoded versions, `[project.urls]` complete.
- **Contract guard:** `tests/test_quality_contract.py` to be replicated from `dalheimdall`
  (optional hardening).

---

## 4. Verification Log

### 2026-12-16 (Full 3-Layer Run — `pydaltoolbox` `1.5.757`)

- **Layer 1 (Design/API):** `123/123` exports in `daltoolbox/NAMESPACE` mapped to `pydaltoolbox`
  (`114` unique symbols in `__all__`, 0 missing attributes; includes `ClusterHdbscan`,
  `ClusterOptics`, and `ImputationIndicator`; 20 non-identical names are S3 generics → methods,
  `cluutils`, and pattern filter/threshold/DARA names). Zero ownership boundary violations
  (no TS plots or Deep ++ in `pydaltoolbox`; no `inst/python` or `source_python` in R).
- **Layer 2 (Behavioral):** `transforms.py` + `transforms.R` + `transforms_compare.py` → **8/8**
  transforms exact (`max_abs_diff ≤ 5.77e-15`, `nonnumeric_match=True`); `featsel.R`,
  `patterns_apriori.R`, and `transforms.R` regenerated `*_ref.json` with **0 diff**;
  `pytest tests/test_quality_*.py` → **21/21 passed**; full `pytest` → **238/238 passed**.
- **Layer 3 (Documentation, Credit & Examples):** `0` forbidden phrases and `0` `CEFET/RJ` in
  Python `src/` and R `R/`; `100/100` `Mirrors *.R` docstring pointers valid; `0/88` public
  classes missing `Porting:` or non-exempt `References:`; `80/80` exported R algorithm files
  carry `@references` (`pat_threshold.R` is an exempt utility); `107 = 107` notebooks executed
  end-to-end via `python notebooks/conversor.py` (`0` failed notebooks, `0` `.docx`, `0`
  tracebacks, `0` broken local links after removing 3 stale TS links in
  `notebooks/graphics/distribution/README.md`); `0` hardcoded versions in Python/R READMEs with all
  dynamic badges and `[project.urls]` verified; `ruff check src tests` clean (fixed unused `ref`
  unpack in `tests/test_quality_clustering.py`).

### 2026-12-07 (Full 3-Layer Run)

- **Layer 1 (Design/API):** `120/120` exports in `daltoolbox/NAMESPACE` mapped to `pydaltoolbox`
  (`111` unique symbols in `__all__`, 0 missing attributes; 24 non-identical names are S3 generics
  → methods, `minmax`/`zscore`/`adjust_data.frame`/`cluutils`/`patutils`, and pattern filters).
- **Layer 2 (Behavioral):** `transforms.py` + `transforms.R` + `transforms_compare.py` → **8/8**
  transforms exact (`max_abs_diff ≤ 7.11e-15`, `nonnumeric_match=True`); `featsel.R` and
  `patterns_apriori.R` regenerated `*_ref.json` with **0 diff**; `pytest tests/test_quality_*.py`
  → **19/19 passed**.
- **Layer 3 (Documentation, Credit & Examples):** `0` forbidden phrases in Python `src/` and R
  `R/`; `88/88` `Mirrors *.R` docstring pointers valid; `0` public classes missing `Porting:`;
  `0` hardcoded versions in Python/R READMEs with dynamic download badges verified; `104 = 104`
  notebooks (1:1 parity, `0` `.docx`); `ruff check src tests` clean.
