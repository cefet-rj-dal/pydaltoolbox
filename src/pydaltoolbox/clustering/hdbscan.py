"""HDBSCAN density-based hierarchical clustering (``clu_hdbscan.R`` analog)."""
from __future__ import annotations

from sklearn.cluster import HDBSCAN

from .base import Clusterer
from .metrics import (
    metric_adjusted_rand_index,
    metric_entropy,
    metric_noise_points,
    metric_purity,
)

__all__ = ["ClusterHdbscan"]


class ClusterHdbscan(Clusterer):
    """HDBSCAN clustering (Hierarchical Density-Based Spatial Clustering).

    HDBSCAN extends DBSCAN by converting it into a hierarchical clustering algorithm
    and extracting flat clusters based on excess-of-mass stability across varying
    density levels. Unlike DBSCAN it does not require a fixed ``eps`` radius and is
    controlled primarily by ``min_pts`` (minimum cluster size / core distance
    neighborhood). Observations in sparse regions are labeled as noise (``-1``).
    Does not support clustering new data after fit.

    The main metric is the noise-point count rather than WCSS, matching
    :class:`ClusterDbscan`.

    Parameters:
        min_pts (int, default=5): Minimum cluster size and core-distance neighborhood
            size (must be >= 2).

    Porting:
        Mirrors ``clu_hdbscan.R``. Fidelity: approximate.
        - Uses ``sklearn.cluster.HDBSCAN(min_cluster_size=min_pts, min_samples=min_pts)``
          mirroring ``dbscan::hdbscan(data, minPts = minPts)`` in R.
        - Equivalent (ARI >= 0.999) on well-separated and tie-free datasets; tie-breaking
          on duplicated points can differ slightly for small ``min_pts``.

    References:
        Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-Based
        Clustering Based on Hierarchical Density Estimates. PAKDD 2013, 160-172.
        Zhao, Y., & Karypis, G. (2001). Criterion functions for document clustering.
    """

    def __init__(self, min_pts: int = 5) -> None:
        super().__init__()
        if min_pts < 2:
            raise ValueError("cluster_hdbscan: min_pts must be at least 2.")
        self.min_pts = int(min_pts)
        self.labels_ = None
        self.metric = metric_noise_points
        self.metric_name = "noise_points"
        self.eval_internal = [metric_noise_points]
        self.eval_external = [metric_entropy, metric_purity, metric_adjusted_rand_index]

    def fit(self, data, **kwargs) -> ClusterHdbscan:
        data = self._prepare_fit(data)
        x = data[self.xnames].to_numpy(dtype=float)
        self.model = HDBSCAN(
            min_cluster_size=self.min_pts,
            min_samples=self.min_pts,
            copy=True,
        )
        self.labels_ = self.model.fit_predict(x)
        return self

    def cluster(self, data, **kwargs):
        self._require_fitted()
        return self.labels_
