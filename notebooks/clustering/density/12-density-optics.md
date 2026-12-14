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

# OPTICS (ClusterOptics)

## About the method
- `ClusterOptics`: density-based ordering and Xi steepness cluster extraction, capturing multi-scale cluster structure and labeling sparse points as noise (`-1`).

## Didactic goal
Compare OPTICS with DBSCAN and HDBSCAN on the same `iris` workflow by changing only the clusterer constructor.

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
model = dal.ClusterOptics(min_pts=10, xi=0.05)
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
- Xi extraction identifies leaf clusters across varying densities while leaving sparse points as noise (`-1`).
- Adjusting `xi` controls how steep a reachability drop must be to define a cluster.

## References
- Ankerst, M., Breunig, M. M., Kriegel, H.-P., and Sander, J. (1999). *OPTICS: Ordering Points To Identify the Clustering Structure.* SIGMOD 1999, 49–60.
- Schubert, E., and Gertz, M. (2018). *Improving the Cluster Structure Extracted from OPTICS Plots.* LWDA 2018, 318–329.
