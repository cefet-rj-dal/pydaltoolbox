"""OPTICS density-based ordering and Xi clustering (``clu_optics.R`` analog)."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import OPTICS

from .base import Clusterer
from .metrics import (
    metric_adjusted_rand_index,
    metric_entropy,
    metric_noise_points,
    metric_purity,
)

__all__ = ["ClusterOptics"]


class ClusterOptics(Clusterer):
    """OPTICS clustering with Xi steepness-based cluster extraction.

    OPTICS (Ordering Points To Identify the Clustering Structure) generalizes DBSCAN
    by ordering observations according to their reachability distances, capturing
    density-based cluster structure across multiple scales. Flat leaf clusters are
    extracted with the Xi steepness criterion (``xi``), labeling sparse points as
    noise (``-1``). Does not support clustering new data after fit.

    The main metric is the noise-point count rather than WCSS, matching
    :class:`ClusterDbscan`.

    Parameters:
        min_pts (int, default=5): Minimum number of points in a neighborhood (must be >= 2).
        xi (float, default=0.05): Steepness threshold for Xi cluster extraction, in ``(0, 1)``.
        eps (float | None, default=None): Optional upper limit on neighborhood radius.

    Porting:
        Mirrors ``clu_optics.R``. Fidelity: approximate.
        - Uses ``sklearn.cluster.OPTICS(min_samples=min_pts, xi=xi, max_eps=eps)``
          with ``cluster_method="xi"``, mirroring ``dbscan::optics`` +
          ``dbscan::extractXi(minimum = TRUE)`` (``dbscan >= 1.3.0``) in R.

    References:
        Ankerst, M., Breunig, M. M., Kriegel, H.-P., & Sander, J. (1999). OPTICS:
        Ordering Points To Identify the Clustering Structure. SIGMOD 1999, 49-60.
        Schubert, E., & Gertz, M. (2018). Improving the Cluster Structure Extracted
        from OPTICS Plots. LWDA 2018, 318-329.
    """

    def __init__(
        self,
        min_pts: int = 5,
        xi: float = 0.05,
        eps: float | None = None,
    ) -> None:
        super().__init__()
        if min_pts < 2:
            raise ValueError("cluster_optics: min_pts must be at least 2.")
        if not (0.0 < xi < 1.0):
            raise ValueError("cluster_optics: xi must be in (0, 1).")
        self.min_pts = int(min_pts)
        self.xi = float(xi)
        self.eps = None if eps is None else float(eps)
        self.labels_ = None
        self.metric = metric_noise_points
        self.metric_name = "noise_points"
        self.eval_internal = [metric_noise_points]
        self.eval_external = [metric_entropy, metric_purity, metric_adjusted_rand_index]

    def fit(self, data, **kwargs) -> ClusterOptics:
        data = self._prepare_fit(data)
        x = data[self.xnames].to_numpy(dtype=float)
        max_eps = np.inf if self.eps is None else self.eps
        self.model = OPTICS(
            min_samples=self.min_pts,
            xi=self.xi,
            max_eps=max_eps,
            cluster_method="xi",
        )
        self.labels_ = self.model.fit_predict(x)
        return self

    def cluster(self, data, **kwargs):
        self._require_fitted()
        return self.labels_
