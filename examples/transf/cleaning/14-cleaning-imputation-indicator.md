# Missingness Indicator (ImputationIndicator)

## About the method
- `ImputationIndicator`: adds binary integer (`0`/`1`) indicator columns flagging missing values (`NaN`) for columns tracked during `fit()`.

## Didactic goal
Preserve the missingness signal before applying imputation (`ImputationSimple` or `ImputationTree`), without leaking test-set missingness patterns.

## Environment setup


```python
import numpy as np

import pydaltoolbox as dal
```

## Create a dataset with missing values


```python
iris_na = dal.datasets.iris().copy()
iris_na.loc[[1, 10, 25], "sepal_length"] = np.nan
iris_na.head()
```




       sepal_length  sepal_width  petal_length  petal_width Species
    0           5.1          3.5           1.4          0.2  setosa
    1           NaN          3.0           1.4          0.2  setosa
    2           4.7          3.2           1.3          0.2  setosa
    3           4.6          3.1           1.5          0.2  setosa
    4           5.0          3.6           1.4          0.2  setosa



## Fit the indicator and transform


```python
ind = dal.ImputationIndicator(features="missing-only", suffix="_na").fit(iris_na)
out = ind.transform(iris_na)
out[["sepal_length", "sepal_length_na"]].head()
```




       sepal_length  sepal_length_na
    0           5.1                0
    1           NaN                1
    2           4.7                0
    3           4.6                0
    4           5.0                0



## What to observe
- Only columns containing missing values at `fit()` time receive an indicator column when `features="missing-only"`.
- The resulting `0`/`1` columns can be combined with downstream imputation in a preprocessing pipeline.

## References
- Little, R. J. A., and Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley.
- Van Buuren, S. (2018). *Flexible Imputation of Missing Data* (2nd ed.). CRC Press.
