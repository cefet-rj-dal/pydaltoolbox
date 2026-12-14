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




       sepal_length  sepal_width  petal_length  petal_width
    0           5.1          3.5           1.4          0.2
    1           4.9          3.0           1.4          0.2
    2           4.7          3.2           1.3          0.2
    3           4.6          3.1           1.5          0.2
    4           5.0          3.6           1.4          0.2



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




    -1    115
     0     17
     1     18
    Name: count, dtype: int64



## Evaluate the partition


```python
model.evaluate(clu, ref)["metrics"]
```




                    metric       value      goal      type
    0         noise_points  115.000000  minimize  internal
    1              entropy    1.190490  minimize  external
    2               purity    0.566667  maximize  external
    3  adjusted_rand_index    0.095483  maximize  external



## What to observe
- Xi extraction identifies leaf clusters across varying densities while leaving sparse points as noise (`-1`).
- Adjusting `xi` controls how steep a reachability drop must be to define a cluster.

## References
- Ankerst, M., Breunig, M. M., Kriegel, H.-P., and Sander, J. (1999). *OPTICS: Ordering Points To Identify the Clustering Structure.* SIGMOD 1999, 49–60.
- Schubert, E., and Gertz, M. (2018). *Improving the Cluster Structure Extracted from OPTICS Plots.* LWDA 2018, 318–329.
