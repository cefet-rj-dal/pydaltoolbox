# Parity Verification for Data-Science/AI Ports: A Reproducible Methodology

*Single canonical parity authority and methodological backbone for all five DAL ports
(`pydaltoolbox`, `pytspredit`, `pydaltoolboxdp`, `pyharbinger`, `dalheimdall`) and their R
counterparts. See §11 for the cross-port standard (Profiles R and D, artifact layout, and the
committed-parity ritual). This repo uses **Profile R** (reimplementation): tolerance tied to
the mechanism (exact ≤1e-9 / near-exact / backend / stochastic).*

> **Purpose.** This document records the method we used to verify that `pydaltoolbox`
> (a Python port) faithfully reproduces `daltoolbox` (the original R package), and
> generalizes it into a reusable protocol. It is written as the methodological backbone
> for a scientific article on *how to verify behavioral parity between two
> implementations of the same data-science/AI toolkit*. Case studies are drawn from the
> actual port; all are reproducible from `develop/parity/` in both repositories.

---

## 1. Problem statement

A **port** (or reimplementation, or refactor, or model re-platforming) claims to compute
"the same thing" as a reference implementation. In data science and machine learning this
claim is unusually hard to check, because:

1. **Stochasticity.** Train/test splits, random initializations, cross-validation folds,
   and stochastic optimizers make two *correct* runs disagree.
2. **Default divergence.** Two libraries wrapping "the same" algorithm often differ in
   defaults (pre-pruning, scaling, penalty strength, number of restarts) that silently
   change results.
3. **Backend numerics.** Different solvers (IRLS vs. L-BFGS), spline formulations, or
   floating-point paths produce different-but-valid outputs.
4. **Structural conventions.** Two libraries may define the *output set itself*
   differently (e.g., association rules with single- vs. multi-item consequents).

The goal of parity verification is to separate these four benign sources of disagreement
from the fifth, malignant one: **a defect in the port (or in the original) that makes the
two implementations compute genuinely different things.**

We define **behavioral parity** operationally: on *identical inputs*, the two
implementations produce outputs that are either (a) numerically equal up to a documented
tolerance, or (b) different only through an explicitly characterized, benign mechanism
(stochastic, default, numeric, or structural) that does not change the method's meaning.

---

## 2. The central hazard: confounding by input variance

The single most important methodological point: **you cannot compare two implementations
unless they see byte-for-byte the same data in the same order.**

Our first (naive) comparison ran each side with its own `set.seed`/`random_state` on its
own split. The R models appeared uniformly better — an artifact of *split variance*, not
of any real difference. Re-running on the same split dissolved the illusion entirely and
left exactly one true discrepancy (a decision-tree overfit).

**Protocol rule 1 — Freeze the input.** Generate the split (or the dataset, transaction
set, etc.) *once*, in one implementation, and **export it to a neutral interchange format
(CSV)**. Both sides read the same file. This removes RNG, ordering, and library-specific
sampling from the comparison. Everything downstream is then attributable to the
implementations themselves.

```
Python: split once -> write diabetes_train.csv / diabetes_test.csv
R:      read the same CSVs -> fit/evaluate on the identical rows
```

---

## 3. The comparison target: choose an output invariant

Different families expose different natural invariants. Pick the *coarsest output that
still reflects the method's decision*, so you are robust to irrelevant formatting while
sensitive to real behavior:

| Family                | Invariant compared                                   |
|-----------------------|------------------------------------------------------|
| Regression            | test R² on the shared split                           |
| Classification        | test accuracy on the shared split                     |
| Clustering            | external agreement with labels (entropy, purity)      |
| Feature selection     | the **set** of selected features                      |
| Pattern mining        | the itemset/rule set with support/confidence/lift     |
| Elbow/knee detectors  | the chosen index and value                            |
| **Transformations**   | the **full transformed output matrix** (tolerance)    |

Transformations are the special, and most stringent, case — see §9.

**Protocol rule 2 — Compare decisions, not representations.** Compare the selected feature
*set* (not column order), the partition *agreement* (not cluster id labels, which are
arbitrary), the rule *set* with its measures (not print order). This avoids thousands of
false positives from cosmetic differences (e.g., non-deterministic `frozenset` iteration
order produced spurious example-file diffs we had to discard).

---

## 4. A taxonomy of disagreement (and what to do about each)

When the invariants differ, classify the cause before "fixing" anything:

### 4.1 Exact parity
Outputs equal up to tolerance. Record it and lock it with a guard test (§6). Examples in
this project: regression R² across all learners; `corr`, `fss`, ReliefF, info-gain, and
Gaussian stepwise feature selection; apriori frequent itemsets and supports; PAM, c-means,
GMM, hierarchical clustering.

### 4.2 Benign — stochastic
Disagreement vanishes (or becomes small and mean-zero) when the randomness is controlled,
and neither side is "more correct." **Test for it by seeding or by repetition.** Example:
k-means with `nstart=1` landed on a poor local optimum in ~3/8 unseeded runs; with
multi-start it was stable. (Here the fix was still warranted — see §4.4 — because one
side's *default* made it fragile.)

### 4.3 Benign — numeric/solver, or penalty selection
Different but valid backends. **Confirm by finding a regime where they *do* agree.**
Examples:
- **Lasso feature selection** differs because the penalty `λ` is cross-validation-chosen
  (`cv.glmnet`, 10 random folds vs. `LassoCV`, 5 deterministic folds; different `λ`
  grids). Both selections are valid lasso solutions at slightly different penalties.
- **Binomial stepwise** on a quasi-separable dataset differs because the logistic
  log-likelihood → 0 under separation, making AIC ill-conditioned and sensitive to the
  optimizer. *We proved the stepwise logic itself is faithful* by running the **Gaussian**
  family on a non-separable dataset, where the two implementations select an identical
  feature set. This "find the agreeing regime" step is what distinguishes a benign numeric
  difference from a logic bug.

### 4.4 Benign-but-fixable — a weak default
The disagreement is benign in mechanism but one side's *default* produces materially worse
results. Faithfulness here means matching the *better* behavior, and the fix belongs on
the weaker side. Example: R `stats::kmeans` defaults to `nstart = 1`; we added
`nstart = 10` to match the robust multi-start the Python port already used.

### 4.5 Structural — differing output definitions
The two libraries define the output object differently. Characterize it precisely and
assert the shared sub-structure. Example: `mlxtend` emits association rules with
multi-item consequents (`{butter} => {bread, milk}`); R `arules::apriori` emits only
single-item consequents by default. **All single-consequent rules match exactly**
(support/confidence/lift); the extra rules are a documented backend property, not a defect.

### 4.6 Malignant — a real defect
A genuine behavioral bug in the port *or in the original*. Fix it on **both** sides
(asking the maintainer before editing the reference). Examples found this way:
- **Decision-tree overfit (port):** sklearn trees grow fully; R `tree::tree` pre-prunes
  via `mindev`. The port returned test R² ≈ 0 vs. R's 0.24. Fix: map `mindev` to
  `min_impurity_decrease = mindev · var(y)`.
- **GLM prediction inversion (original!):** R `cla_glm` modeled `P(Y = last factor level)`
  but assigned that probability to the *positive* class column unconditionally, inverting
  predictions whenever `positive` was not the last level (accuracy 0.04 instead of 0.96).
  Latent for years because the docstring example happened to put `positive` last. Fix:
  relevel the response. **Parity testing found a bug in the reference, not the port.**
- **DBSCAN `eps` estimation (port), two layered causes:** (i) an off-by-one — scikit-learn
  `NearestNeighbors` counts the query point itself, so `n_neighbors = k` yields the
  (k−1)-th true neighbor; R `dbscan::kNNdist(k)` excludes self. (ii) a deeper one — the
  elbow detector used a GCV smoothing spline whose wiggly second derivative put the "knee"
  at the tail (eps too large, purity 0.69). R used a *stiff* `smooth.spline(df = 2)`. We
  re-derived the detector via the Reinsch cubic-smoothing-spline with the penalty solved
  for effective `df = 2`, recovering the true knee (purity 0.92, matching R).

> **Ripple verification.** A fix to a shared primitive must be re-checked everywhere it is
> reused. The curvature detector also drives PCA component counts, pattern thresholds, and
> smoothing bin selection; after the rewrite we confirmed the smoothing bin count changed
> from 2 to 8 — **now identical to R** — i.e., the ripple was a fidelity *gain*, not a
> regression.

---

## 5. Bug localization: bisect the pipeline

When an invariant diverges, do **not** debug the whole pipeline. Peel it back to the
smallest mechanism:

1. **Confirm the gap** on the frozen input (rule out §2).
2. **Characterize** the gap numerically (e.g., `0.044 ≈ 1 − 0.956` → *inverted*, not
   *random*; a purity complement → a labeling flip; a value near the tail → wrong elbow).
3. **Find the agreeing regime** (another family, another dataset, another parameter) to
   isolate which component differs (§4.3).
4. **Instrument the single primitive** (print the intermediate: the estimated `eps`, the
   k-distance curve, the second-derivative curve, the chosen `λ`).
5. **Reproduce the reference's exact formula** and diff against it.

This is how the DBSCAN discrepancy was traced from "purity 0.69 vs 0.93" down to "the
curvature maximum is at index 145 vs 98" down to "GCV spline vs `smooth.spline(df=2)`."

---

## 6. Locking parity: guard tests as regression contracts

Every resolved comparison becomes a permanent test, so the parity cannot silently rot:

- **Exact invariants** are hard-coded as the contract (e.g., the R-verified selected
  feature sets, the itemset supports). These are safe when the underlying code is
  deterministic (native numpy, plain linear regression).
- **Benign-stochastic / numeric** cases get **loose** guards (thresholds, overlap, "not
  degenerate", "beats baseline") — tight enough to catch a collapse, loose enough to
  survive backend/version drift.
- **Structural** cases assert the shared sub-structure *and* the characterized difference
  (e.g., "all single-consequent rules match; extra rules all have |consequent| > 1").

These live in `tests/test_quality_*.py`. The parity *scripts* that produced them (one per
family, with their exported frozen inputs) live in `daltoolbox/develop/parity/` so any
reviewer can re-run the full comparison.

---

## 7. Threats to validity

- **Dataset difficulty.** Easy datasets (iris for classification) hide default/scaling
  bugs because every learner saturates. Prefer a dataset that *stresses* the mechanism:
  `breast_cancer` (heterogeneous feature scales) exposed scaling fidelity that iris masks.
- **Single-split luck.** A frozen split removes variance but may be unrepresentative;
  where cheap, repeat over several frozen splits.
- **Tolerance choice.** Too tight → flaky across versions; too loose → misses real
  regressions. Tie the tolerance to the mechanism (exact for deterministic code, loose for
  stochastic).
- **"Approximate" as a refuge.** Labeling a difference "benign" is a *claim that must be
  evidenced* (an agreeing regime, a seeded collapse, a formula). Do not use it to wave away
  an uninvestigated gap.
- **Reference is not ground truth.** The original can be wrong (we found an inversion bug
  in it). Parity means *agreement after both are correct*, not *the port matching the
  original's mistakes*.

---

## 8. The protocol, condensed

1. **Freeze** the input once; export to CSV; both sides read it.
2. **Choose** the coarsest decision-level invariant per family.
3. **Compare** decisions, not representations.
4. **Classify** each disagreement: exact / stochastic / numeric / weak-default /
   structural / defect.
5. **Evidence** every "benign" verdict (agreeing regime, seed, or formula).
6. **Localize** defects by bisecting to the smallest primitive and instrumenting it.
7. **Fix** defects on both sides (ask before editing the reference); **re-check the
   ripple** through every reuse of a shared primitive.
8. **Lock** the outcome with a guard test (exact or loose as warranted) and keep the
   runnable parity script alongside its frozen input.

---

## 9. Deterministic transformations: the matrix-equality case (and why it matters most)

Data transformations (scaling, encoding, imputation, outlier handling, PCA, smoothing,
feature generation) deserve special attention, for two reasons:

1. **They are the most dangerous place for a silent defect.** A transformation sits
   *upstream* of every model. A subtle scaling or encoding bug does not crash and does not
   obviously degrade any single metric — it quietly shifts every downstream result, and is
   correspondingly hard to detect by looking at model scores alone.
2. **They are deterministic**, so — unlike stochastic learners — we can demand the
   *strongest possible invariant*: the **entire transformed output matrix must be equal**,
   element by element, up to floating-point tolerance (≈1e-9). There is no split variance,
   no RNG, no CV to hide behind.

### 9.1 Why "just check the rendered examples match" is not enough
A tempting shortcut is to compare the two toolkits' rendered example documents. It is a
useful *smoke test* but a weak *parity test*: the two renderers (R knitr vs. Python
nbconvert) format numbers, precision, and tables differently, so a textual diff is noisy;
and a rendered table gives no pass/fail and no tolerance. It catches gross breakage, not
the sub-percent drift that transformation bugs produce. Prefer the matrix comparison.

### 9.2 The transformation parity procedure
1. Freeze one input table to CSV (and a second copy with a fixed NaN pattern for the
   NA/imputation transforms, so both sides see identical missingness).
2. On each side, `fit` then `transform`; **write the transformed output to CSV**.
3. A small comparator loads each `out_py_<t>.csv` / `out_r_<t>.csv` pair, aligns columns
   by name, and reports the **maximum absolute numeric difference** plus exact-match for
   non-numeric columns. Pass = `max_abs_diff ≤ 1e-9` and non-numeric columns identical.

(Scripts: `transforms.py`, `transforms.R`, `transforms_compare.py`.)

### 9.3 Transformation-specific pitfalls (each one bit us or could have)
- **Arbitrary component sign (PCA).** Eigenvector signs are not identified; a whole
  component may flip. Compare `|value|` per element (a per-column sign flip then cancels),
  not the raw signed scores.
- **Standardization convention (sample vs. population SD).** `prcomp(scale.=TRUE)` divides
  by the **sample** SD (`ddof=1`); scikit-learn `StandardScaler` uses the **population** SD
  (`ddof=0`). This scales PCA scores by `sqrt((n-1)/n)` — only ~0.011 on iris (n=150), far
  too small to notice in any model metric, but a real infidelity. *Fix:* standardize with
  `ddof=1`. This is the archetypal silent transform bug: tiny, invisible downstream,
  trivially wrong.
- **Output-set / naming conventions (one-hot).** The reference `categ_mapping` returned
  *only* the dummy columns and named them `Speciessetosa`; the port kept the other columns
  and named them `Species_setosa`. Here we deliberately aligned the *reference* to the
  port's safer pipeline behavior (keep the other columns) and to the `<attr>_<level>`
  naming. Lesson: when outputs differ in *structure*, decide which convention is correct,
  make both match it, and document the decision — do not silently keep two behaviors.
- **Identical missingness.** For NA/imputation, inject the *same* NaN pattern on both
  sides (export it in the frozen CSV); otherwise you are comparing different problems.

### 9.4 Result
On iris (with a fixed NaN copy), **all eight transforms match element-for-element**
(`max_abs_diff ≤ 7e-15`): min-max, z-score, one-hot (`categ_mapping`), PCA (`|scores|`),
NA removal, median imputation, box-plot and Gaussian outlier handling. Two fixes were
required to reach exact parity: the PCA `ddof=1` scaling (port) and the one-hot
column-set/naming alignment (reference). Locked by `tests/test_quality_transforms.py`.

## 10. Results of applying this protocol to `daltoolbox` → `pydaltoolbox`

**Shared verdict legend** (uniform across all DAL ports; see §11):
**exact** (≤~1e-9, deterministic) · **near-exact** (≤~1e-3, same method/float path) ·
**backend** (benign-numeric: params match, solver differs) · **stochastic** (benign-RNG:
algorithm + noise scale faithful, values differ) · **quality** (adaptive/stochastic method →
compare the outcome, not values) · **value-wise** (deterministic transform, element-for-element) ·
**selected-set** (the decision set, not its order/representation) · **structural** (differing
output definitions; shared sub-structure asserted) · **++** (algorithmic improvement; gate =
beats baseline) · **✨** (new interface; no R counterpart) · **🐞** (bug fixed on both sides).
*(The **bridge-exact** verdict — bit-for-bit over a reticulate bridge — belongs to Profile D;
it does not arise in this reimplementation port.)*

This is a **Profile R** port (reimplementation). Matrix keyed to each guard and its generator
in [`develop/parity/`](parity/):

| Family (R → Py) | Invariant | Verdict | Evidence | Guard / generator |
|---|---|---|---|---|
| Regression (diabetes) | test R² on the shared split | **backend** 🐞 | tree overfit fixed via `mindev`→`min_impurity_decrease` (port); other learners agree | `test_quality_regression.py` · `regression_diabetes.R` |
| Classification (breast) | test accuracy on the shared split | **backend** 🐞 | `cla_glm` prediction inversion fixed (**reference**): acc 0.04→0.96 | `test_quality_classification.py` · `classification_breast.{py,R}` |
| Clustering (iris) | external agreement (purity) | **quality** 🐞 | kmeans `nstart` (reference); DBSCAN `eps` off-by-one + curvature detector (port) | `test_quality_clustering.py` · `clustering_iris.{py,R}` |
| Feature selection | the **selected set** | **selected-set** / **backend** | corr/fss/ReliefF/info-gain/gaussian-stepwise exact; lasso & binomial-stepwise benign (CV-λ / separation) | `test_quality_feature_selection.py` · `featsel.{py,R}` · `feature_selection_ref.json` |
| Pattern mining (apriori) | itemset/rule set + support/conf/lift | **exact** / **structural** | itemsets+supports identical; single-consequent rules match; extra multi-consequent rules are an mlxtend backend property | `test_quality_patterns.py` · `patterns_apriori.{py,R}` · `patterns_ref.json` |
| Transformations (iris) | the **full transformed matrix** | **value-wise** 🐞 | all 8 transforms ≤1e-9; PCA `ddof=1` scaling (port); one-hot column-set/naming aligned (reference) | `test_quality_transforms.py` · `transforms.{py,R}` · `transforms_ref.json` |

Six families; **seven fixes** — six genuine defects (RegDtree overfit, `cla_glm` inversion,
k-means `nstart`, DBSCAN `eps` off-by-one, the curvature detector, and the PCA `ddof` scaling)
plus one convention alignment (one-hot). **Three of the fixes landed on the *reference* side**
(`cla_glm`, k-means `nstart`, one-hot), i.e. parity testing improved the original R package, not
only the port. Every remaining disagreement is explained as benign with evidence. Each result is
reproducible from the scripts and frozen inputs in [`develop/parity/`](parity/) (migrated here
from the R repo) and locked by `tests/test_quality_*.py`.

---

## 11. Cross-port standard (two-layer parity, Profiles R & D, and committed-parity ritual)

Parity across the DAL ecosystem is verified in **two complementary layers**, both recorded in
each repository's single `develop/parity.md`:

1. **Layer 1 — Design & API Parity (R ↔ Python Mapping):** guarantees 1:1 public API surface
   equivalence (`snake_case` S3 constructors → `PascalCase` classes; S3 generics → instance
   methods; pure functions → `snake_case`; `data.frame` → `pandas.DataFrame`), records porting
   categories (wrapper / native mirror / canonical `++` back-implementation / new interface),
   ownership boundaries across packages, and any intentional example-aggregation mapping.
   - **Shared API-mapping legend:** `✅` ported · `++` canonical back-implementation · `✨` new
     interface · `➡️` moved to sibling DAL package · `🎓` course extension · `🗑` removed/redundant.
2. **Layer 2 — Behavioral Parity (Verification):** proves that mapped pairs compute equivalent
   decisions on byte-identical frozen inputs, locked by committed JSON references and R-free
   regression guards (`tests/test_quality_<family>.py`).

All five Python ports follow the same **JSON-in-Python-repo** standard, with **two tolerance
profiles** determined by the relationship between the R and Python packages:

- **Profile R — reimplementation** (`pydaltoolbox`, `pytspredit`, `pyharbinger`, `dalheimdall`):
  R and Python are independent implementations → tolerance is tied to the mechanism (`exact`
  ≤1e-9 / `value-wise` / `selected-set` for deterministic code; `near-exact`, `backend`,
  `stochastic`, `quality`, or `++` where warranted and evidenced).
- **Profile D — delegation / bridge** (`pydaltoolboxdp`): R `daltoolboxdp` delegates to
  `pydaltoolboxdp` through `reticulate` over the same `torch` engine → both sides must match,
  so the bar is stricter (**`bridge-exact`**: bit-for-bit `0.0` or `≤1e-7`, CPU/float32),
  enforced by three gates (legacy → new class, Python direct → R/reticulate, scientific
  invariant).

### Standard artifact layout

```text
<pyrepo>/
  develop/
    parity.md                 # port-specific invariants, case studies, and verdict matrix
    parity/
      README.md               # family -> generator -> reference -> guard table
      <family>.R              # R generator (Profile R) OR
      <family>_reticulate.R   # reticulate bridge gate (Profile D; daltoolboxdp gates live in R)
      <family>_ref.json       # committed JSON reference (R-free at test time)
      <input>.csv             # frozen input(s)
  tests/
    test_quality_<family>.py  # loads <family>_ref.json via _REF + _load() + skipif
    test_quality_contract.py  # docstring/export/example hygiene (separate from numeric parity)
```

### Uniform rules across the five ports

1. **Co-location in the Python repo:** generators, frozen CSVs, and committed `<family>_ref.json`
   files live under `<pyrepo>/develop/parity/`. R generators load the sibling R checkout via
   `devtools::load_all` / `pkgload::load_all`. (Exception in Profile D: `*_reticulate.R` gates
   for `daltoolboxdp` classes live in `daltoolboxdp/develop/parity/` because they exercise the
   installed R package; `events_reticulate.R` lives in `pydaltoolboxdp/develop/parity/` because
   its R contracts live in `harbinger`.)
2. **R-free runtime guards:** every JSON-backed guard uses `_REF` + `_load()` +
   `pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/<family>.R")` and asserts
   tolerances according to its profile (R or D).
3. **Reference = R:** whenever an R counterpart exists, parity is verified against the fixed R
   package; `scipy`/brute-force checks are additional mathematical invariants, never a substitute
   for R↔Python parity.
4. **Committed-parity ritual:** every new family in any of the five ports lands already paired
   with its generator, committed `<family>_ref.json`, and R-free guard `tests/test_quality_<family>.py`.
5. **Cross-port status:**

| Port Python | R package | Profile | Status |
|---|---|---|---|
| **pydaltoolbox** | `daltoolbox` | R | Complete (6 families; direct JSON generators `featsel.R`, `patterns_apriori.R`, `transforms.R`) |
| **pytspredit** | `tspredit` | R | Complete (9 families; minor seed-hardening open in `pytspredit/develop/parity.md §8`) |
| **pydaltoolboxdp** | `daltoolboxdp` | D | Complete (3 gates, bit-exact / `1e-7`, 10 families) |
| **pyharbinger** | `harbinger` | R | Complete (7 families, 63+ parity guards) |
| **dalheimdall** | `heimdall` | R | In progress (13 detectors verified against R; remaining rollout tracked in `dalheimdall/develop/parity.md §6`) |

---

## 12. Design & API Parity — `daltoolbox` ↔ `pydaltoolbox` Mapping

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
| Clustering | `clusterer`, `cluster_kmeans/dbscan/gmm/hclust/pam/cmeans`, `clu_tune`, `cluutils` | `Clusterer`, `ClusterKmeans/Dbscan/Gmm/Hclust/Pam/Cmeans`, `CluTune`, `clustering.metrics` | ✅ |

### Transformations, Pattern Mining, Autoencoders, Graphics
| Family | R | Python | Status |
|---|---|---|---|
| Transformations | `minmax`, `zscore`, `na_removal`, `imputation_simple/predictive/tree`, `outliers_boxplot/gaussian`, `categ_mapping`, `dt_pca`, `feature_selection_corr/fss/info_gain/lasso/relief/stepwise`, `feature_generation`, `aggregation`, `hierarchy_cut`, `fit_curvature_max/min`, `smoothing*`, `sample_balance`, `bal_oversampling/subsampling` | `MinMax`, `ZScore`, `NaRemoval`, `ImputationSimple/Predictive/Tree`, `OutliersBoxplot/Gaussian`, `CategMapping`, `DtPca`, `FeatureSelectionCorr/Fss/InfoGain/Lasso/Relief/Stepwise`, `FeatureGeneration`, `Aggregation`, `HierarchyCut`, `FitCurvatureMax/Min`, `Smoothing*`, `SampleBalance`, `BalOversampling/Subsampling` | ✅ |
| Pattern mining | `pattern_miner`, `patutils`, `pat_apriori`, `pat_prefix_span`, `pat_dara`, `pat_rules_tidy`, `pat_rule_filter_*`, `pat_support/confidence_threshold` | `PatternMiner`, `PatUtils`, `PatApriori`, `PatPrefixSpan`, `dara`/`dara_score`, `pat_rules_tidy`, `RuleFilter*`, `SupportThreshold`/`ConfidenceThreshold` | ✅ |
| Autoencoders (base) | `autoenc_base_e`, `autoenc_base_ed` | `AutoencBaseE`, `AutoencBaseEd` | ✅ |
| Graphics (`[viz]`) | `grf_hist/density/density_class/boxplot/boxplot_class/bar/groupedbar/stackedbar/lollipop/pieplot/radar/scatter/points/correlation/parallel/pixel/dendrogram` | `plot_hist/density/density_class/boxplot/boxplot_class/bar/groupedbar/stackedbar/lollipop/pieplot/radar/scatter/points/correlation/parallel/pixel/dendrogram` | ✅ |
| Time-series graphics | `grf_series/ts/ts_pred` | moved to `pytspredit` (`plot_series/ts/ts_pred`) | ➡️ |
| Pair plots (GGally) | `grf_pair/grf_pair_adv` | moved to `datamining` course (`codes/`) | 🎓 |

All R `daltoolbox` public symbols are ported (zero pending items).
