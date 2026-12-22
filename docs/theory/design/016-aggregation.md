# 16. Aggregation

* **Diffusion-limited aggregation** (Witten & Sander 1981): random walkers stick on
  contact with the aggregate (with probability $p$; $p < 1$ gives denser,
  reaction-limited aggregates). A single cluster is fed from a launching sphere of
  radius $r_{max} + 3$; walkers farther than $r_{max} + 6$ jump to a uniform point of
  the sphere around them that does not reach the cluster (exact first-passage
  distribution); walkers beyond the kill radius are relaunched. Measured mass–radius
  dimensions: 1.67 in 2D and 2.48 in 3D (Meakin 1983: 1.71 and about 2.5).
* **Eden growth** (Eden 1961): a uniformly chosen perimeter cell is added; clusters are
  compact with rough surfaces (dimension 2.00 in 2D, 2.94 in 3D on 30 000 particles).
* **Ballistic aggregation**: particles fly along straight lines (exact voxel
  traversal), random for clusters, normal to the substrate for deposits; 2D ballistic
  deposition reaches the density 0.46 known for nearest-neighbour sticking.
* **Box-counting dimension** (measure `fractal_dimension`): least-squares slope of
  $\log N(s)$ against $\log s$ for boxes of $s$ voxels (exact on a Sierpiński carpet).
