# HDBSCAN (ClusterHdbscan)

## About the method
- `ClusterHdbscan`: hierarchical density-based clustering that discovers clusters of varying density without requiring a fixed `eps` radius and labels sparse points as noise (`-1`).

## Didactic goal
Extend the density-based clustering line of experiment from DBSCAN to HDBSCAN, keeping the exact same `fit()` / `cluster()` / `evaluate()` workflow.

## Environment setup


```python
import warnings

import pandas as pd

import pydaltoolbox as dal

warnings.filterwarnings("ignore")
```

## Load data; keep reference labels only for interpretation


```python
iris = dal.datasets.iris()
x = iris.drop(columns="Species")
ref = iris["Species"]
x.head()
```




       sepal_length  sepal_width  petal_length  petal_width
    0           5.1          3.5           1.4          0.2
    1           4.9          3.0           1.4          0.2
    2           4.7          3.2           1.3          0.2
    3           4.6          3.1           1.5          0.2
    4           5.0          3.6           1.4          0.2



## Model configuration


```python
model = dal.ClusterHdbscan(min_pts=5)
```

## Fit the model and obtain cluster labels


```python
model = model.fit(x)
clu = model.cluster(x)
pd.Series(clu).value_counts().sort_index()
```




    0     50
    1    100
    Name: count, dtype: int64



## Evaluate the partition


```python
model.evaluate(clu, ref)["metrics"]
```




                    metric     value      goal      type
    0         noise_points  0.000000  minimize  internal
    1              entropy  0.666667  minimize  external
    2               purity  0.666667  maximize  external
    3  adjusted_rand_index  0.568116  maximize  external



## What to observe
- HDBSCAN removes the need to choose a global `eps` threshold, relying primarily on `min_pts`.
- Sparse observations can remain labeled as noise (`-1`).

## References
- Campello, R. J. G. B., Moulavi, D., and Sander, J. (2013). *Density-Based Clustering Based on Hierarchical Density Estimates.* PAKDD 2013, 160–172.
- Zhao, Y., and Karypis, G. (2001). *Criterion functions for document clustering.*
