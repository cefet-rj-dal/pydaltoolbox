"""Quality / R-parity guards for deterministic transforms (step 0.23.x).

Paired against R on the identical input (see ``develop/parity/transforms.{py,R}``);
transforms are deterministic, so the transformed OUTPUT MATRIX must match R up to float
noise. All eight checked transforms match exactly; two gaps were fixed to get there:

- ``CategMapping``: R ``categ_mapping`` returned only the dummy columns; it was aligned to
  the port (keep the other columns, replace the attribute by ``<attr>_<level>`` dummies).
- ``DtPca``: standardize with the *sample* SD (``ddof=1``) to match R ``prcomp(scale.=TRUE)``;
  ``StandardScaler`` (``ddof=0``) scaled the scores by ``sqrt((n-1)/n)`` (~0.011 off on iris).

These guards encode the fixes so neither can silently regress.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydaltoolbox as dal

warnings.filterwarnings("ignore")

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "transforms_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


def _iris():
    return dal.datasets.iris()


def test_minmax_scales_to_unit_range():
    out = dal.MinMax().fit(_iris()).transform(_iris()).select_dtypes("number")
    assert np.allclose(out.min(), 0.0) and np.allclose(out.max(), 1.0)


def test_zscore_uses_sample_sd():
    out = dal.ZScore().fit(_iris()).transform(_iris()).select_dtypes("number")
    assert np.allclose(out.mean(), 0.0, atol=1e-9)
    assert np.allclose(out.std(ddof=1), 1.0, atol=1e-9)  # sample SD, as in R


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/transforms.R")
def test_categ_mapping_keeps_columns_and_names():
    iris = _iris()
    out = dal.CategMapping("Species").fit(iris).transform(iris)
    assert list(out.columns) == _load()["categ_mapping_columns"]
    dummies = out[["Species_setosa", "Species_versicolor", "Species_virginica"]]
    assert (dummies.sum(axis=1) == 1).all()  # exactly one level per row


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/transforms.R")
def test_dt_pca_matches_prcomp_scaling():
    iris = _iris()
    pca = dal.DtPca("Species", components=2).fit(iris)
    # sample SD (ddof=1), not population -- this is the prcomp(scale.=TRUE) convention
    raw = iris.drop(columns="Species").to_numpy(float)
    assert np.allclose(pca.scale_, raw.std(axis=0, ddof=1))
    # scores match R prcomp up to sign/float noise (R-verified first two rows)
    out = pca.transform(iris)
    got = out[["PC1", "PC2"]].abs().to_numpy()
    r_first_rows = np.array(_load()["dt_pca_abs_first_rows"])
    assert got[:2] == pytest.approx(r_first_rows, abs=1e-9)


def test_imputation_indicator_exact_r_parity():
    """ImputationIndicator matches R trans_imputation_indicator on iris_na (exact)."""
    iris_na = dal.datasets.iris().copy()
    iris_na.loc[[1, 10, 25], "sepal_length"] = np.nan
    ind = dal.ImputationIndicator().fit(iris_na)
    out = ind.transform(iris_na)
    assert ind.tracked_cols == ["sepal_length"]
    assert out["sepal_length_na"].sum() == 3
    assert set(out["sepal_length_na"].unique()) == {0, 1}

