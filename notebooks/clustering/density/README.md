# Density-Based Clustering Examples

This block separates methods that detect dense regions from those that force every instance into a centroid or medoid partition.

- [10-density-dbscan.md](10-density-dbscan.md) - `ClusterDbscan`: groups dense neighborhoods and can leave noise points unassigned.
- [11-density-hdbscan.md](11-density-hdbscan.md) - `ClusterHdbscan`: hierarchical density-based clustering across varying density levels without a fixed `eps`.
- [12-density-optics.md](12-density-optics.md) - `ClusterOptics`: reachability ordering with Xi steepness-based leaf cluster extraction.
