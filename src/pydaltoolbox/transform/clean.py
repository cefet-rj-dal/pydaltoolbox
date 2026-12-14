"""Missing-value transforms.

Python counterparts of ``trans_na_removal.R``, ``trans_imputation_simple.R``, and
``trans_imputation_indicator.R``.
"""
from __future__ import annotations

import pandas as pd

from ..adjust import adjust_dataframe
from ..base import DalTransform

__all__ = ["ImputationIndicator", "ImputationSimple", "NaRemoval"]


class NaRemoval(DalTransform):
    """Remove rows that contain any missing value.

    Complete-case analysis (listwise deletion): any row with at least one missing value
    is dropped. It is simple and unbiased when data are missing completely at random, but
    discards information and can bias results otherwise, so it is best when missingness is
    rare.

    Porting:
        Mirrors ``trans_na_removal.R``. Fidelity: exact.

    References:
        Little, R. J. A., and Rubin, D. B. (2019). Statistical Analysis with Missing Data
        (3rd ed.). Wiley.
    """

    def transform(self, data, **kwargs) -> pd.DataFrame:
        data = adjust_dataframe(data)
        return data.dropna(axis=0, how="any").reset_index(drop=True)


class ImputationSimple(DalTransform):
    """Impute missing values with simple per-column statistics.

    Univariate imputation: each missing entry is replaced by a summary of its own column
    (median/mean for numeric, mode for categorical), learned on ``fit`` and reused on
    ``transform`` so train and test are filled consistently. Fast and robust, though it
    ignores relationships between columns (see :class:`ImputationTree` for a predictive
    alternative).

    Numeric columns are filled with the median (default) or mean; non-numeric columns
    with the mode (most frequent value).

    Porting:
        Mirrors ``trans_imputation_simple.R``. Fidelity: exact.

    References:
        Han, J., Kamber, M., and Pei, J. (2011). Data Mining: Concepts and Techniques
        (3rd ed.). Morgan Kaufmann.
        Little, R. J. A., and Rubin, D. B. (2019). Statistical Analysis with Missing Data
        (3rd ed.). Wiley.

    Parameters
    ----------
    method:
        ``"median"`` (default) or ``"mean"`` for numeric columns.
    cols:
        Optional list of columns to impute (default: all columns).
    """

    def __init__(self, method: str = "median", cols: list | None = None) -> None:
        if method not in ("median", "mean"):
            raise ValueError("imputation_simple: method must be 'median' or 'mean'.")
        self.method = method
        self.cols = cols
        self.values: dict | None = None

    def fit(self, data, **kwargs) -> ImputationSimple:
        data = adjust_dataframe(data)
        cols = self.cols if self.cols is not None else list(data.columns)
        values = {}
        for col in cols:
            series = data[col]
            if pd.api.types.is_numeric_dtype(series):
                if series.notna().sum() == 0:
                    raise ValueError(f"imputation_simple: column '{col}' is all missing.")
                values[col] = series.median() if self.method == "median" else series.mean()
            else:
                mode = series.dropna().mode()
                if len(mode) == 0:
                    raise ValueError(f"imputation_simple: column '{col}' is all missing.")
                values[col] = mode.iloc[0]
        self.values = values
        return self

    def transform(self, data, **kwargs) -> pd.DataFrame:
        data = adjust_dataframe(data).copy()
        for col, value in self.values.items():
            if col in data.columns:
                data[col] = data[col].fillna(value)
        return data


class ImputationIndicator(DalTransform):
    """Add binary indicator columns flagging missing values.

    Missingness itself can carry predictive signal when data are not missing completely
    at random (MNAR/MAR). This transform learns which columns to track on ``fit`` and
    appends integer ``0``/``1`` indicator columns (``<col><suffix>``) on ``transform``
    without leaking test-set missingness patterns.

    Porting:
        Mirrors ``trans_imputation_indicator.R``. Fidelity: exact.

    References:
        Little, R. J. A., and Rubin, D. B. (2019). Statistical Analysis with Missing Data
        (3rd ed.). Wiley.
        Van Buuren, S. (2018). Flexible Imputation of Missing Data (2nd ed.). CRC Press.

    Parameters
    ----------
    features:
        ``"missing-only"`` (default) tracks only columns that contain missing values at
        ``fit`` time; ``"all"`` tracks all candidate columns.
    cols:
        Optional explicit list of columns to inspect (default: all columns).
    suffix:
        Suffix appended to each tracked column name (default: ``"_na"``).
    """

    def __init__(
        self,
        features: str = "missing-only",
        cols: list | None = None,
        suffix: str = "_na",
    ) -> None:
        if features not in ("missing-only", "all"):
            raise ValueError(
                "imputation_indicator: features must be 'missing-only' or 'all'."
            )
        self.features = features
        self.cols = cols
        self.suffix = suffix
        self.tracked_cols: list[str] | None = None

    def fit(self, data, **kwargs) -> ImputationIndicator:
        data = adjust_dataframe(data)
        candidates = list(data.columns) if self.cols is None else list(self.cols)
        missing_names = [c for c in candidates if c not in data.columns]
        if missing_names:
            raise ValueError(
                f"imputation_indicator: columns not found in data: {missing_names}"
            )
        if self.features == "missing-only":
            self.tracked_cols = [c for c in candidates if bool(data[c].isna().any())]
        else:
            self.tracked_cols = candidates
        return self

    def transform(self, data, **kwargs) -> pd.DataFrame:
        if self.tracked_cols is None:
            raise RuntimeError("imputation_indicator: call fit() before transform().")
        data = adjust_dataframe(data).copy()
        for col in self.tracked_cols:
            if col in data.columns:
                data[f"{col}{self.suffix}"] = data[col].isna().astype(int)
        return data

