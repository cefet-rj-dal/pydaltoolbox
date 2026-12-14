---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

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

## Evaluate the partition
```python
model.evaluate(clu, ref)["metrics"]
```

## What to observe
- HDBSCAN removes the need to choose a global `eps` threshold, relying primarily on `min_pts`.
- Sparse observations can remain labeled as noise (`-1`).

## References
- Campello, R. J. G. B., Moulavi, D., and Sander, J. (2013). *Density-Based Clustering Based on Hierarchical Density Estimates.* PAKDD 2013, 160–172.
- Zhao, Y., and Karypis, G. (2001). *Criterion functions for document clustering.*
