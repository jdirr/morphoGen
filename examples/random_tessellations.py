"""Random tessellations beyond Voronoi and Poisson planes (Jeulin 2021, ch. 7 and 8).

The script checks the four models against their closed forms:

1. STIT tessellations (Nagel & Weiss 2005): their typical cells are those of Poisson planes
   of the same surface density, but they are not face to face; the arrangement of their
   cells against the mean values of Nagel & Weiss (2008): 6 nodes and 7 faces per cell,
   14 neighbours and 24 nodes on the boundary of a cell;
2. Cauwe tessellations (Matheron 1971): Theorem 7.5 on segments, and the law of the chords
   of the cells, against the planes of realizations;
3. geodesic tessellations: Theorem 7.2 on the lattice, for a medium of random speeds;
4. two STITs superposed: the cells of Poisson planes of the summed surface densities.

Usage: python examples/random_tessellations.py
       (about a minute)
"""

import math
import time

import numpy as np
from scipy import ndimage

import morphogen as mg
from morphogen.distributions import Uniform
from morphogen.models.cauwe import CauweTessellation
from morphogen.models.geodesic import flower_probability, zones
from morphogen.models.stit import StitTessellation, mean_values
from morphogen.models.superposition import SuperposedTessellation

start = time.time()
rng = np.random.default_rng(2026)


def inner(points, length, margin):
    return np.all((points > margin) & (points < length - margin), axis=-1)


# 1. STIT against Nagel & Weiss (2008)
s, length, margin = 2.0, 12.0, 2.5
stit = StitTessellation(surface_density=s)
domain = mg.Domain((length,) * 3, periodic=False)
cells = nodes = faces = incident = 0
polytope = []
for seed in range(3):
    micro = stit.generate(domain, seed=seed)
    stats = micro.cell_statistics()
    centre = np.array([c.vertices.mean(axis=0) for c in micro.cells])
    middle = inner(centre, length, margin)
    cells += int(middle.sum())  # the cells counted by their centroids, nodes by themselves
    polytope.append(stats["faces"][stats["inside"] & middle])
    points, pairs = micro.incidences()
    held = inner(points, length, margin)
    nodes += int(held.sum())
    incident += int(held[pairs[:, 1]].sum())
    faces += int(inner(micro.contacts()["centroid"], length, margin).sum())
print(f"STIT, surface density {s} ({cells} cells in the middle of the boxes):")
print(f"  faces of a cell (polyhedron)  {np.concatenate(polytope).mean():6.2f}   Poisson planes 6")
print(f"  nodes per cell                {nodes / cells:6.2f}   Nagel & Weiss 6")
print(f"  faces of the tessellation     {faces / cells:6.2f}   7")
print(f"  neighbours of a cell          {2 * faces / cells:6.2f}   14")
print(f"  nodes on a cell's boundary    {incident / cells:6.2f}   24")
print(f"  cells holding a node          {incident / nodes:6.2f}   4")
print(f"  (cells per unit volume, theory: {mean_values(s)['N3']:.4f})")

# 2. Cauwe: Theorem 7.5 and the chords
cauwe = CauweTessellation(surface_density=1.5, spacing=Uniform(0.0, 0.8))
h = np.array([0.3, 1.0, 2.0])
same = np.zeros(len(h))
for seed in range(60):
    planes = cauwe.generate(domain, seed=seed).planes
    x = rng.uniform(3.0, length - 3.0, (2000, 3))
    u = rng.standard_normal((2000, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    side = x @ planes.normals.T > planes.offsets
    for i, d in enumerate(h):
        moved = (x + d * u) @ planes.normals.T > planes.offsets
        same[i] += np.mean(~np.any(side != moved, axis=1)) / 60
print("\nCauwe, doublets uniform on [0, 0.8]: two points in one cell")
for d, mc, th, po in zip(h, same, cauwe.cell_capacity(h), np.exp(-0.75 * h), strict=True):
    print(f"  h = {d:3.1f}: simulated {mc:.3f}, Theorem 7.5 {th:.3f} (Poisson planes {po:.3f})")

# 3. Theorem 7.2 on the lattice
shape = (40, 40, 1)
field = ndimage.gaussian_filter(rng.standard_normal(shape[:2]), 3.0)[:, :, None]
cost = np.exp(0.8 * field / field.std())
theta, a, b = 0.006, (15, 15, 0), (21, 19, 0)
p = flower_probability(cost, a, b, theta)
q = -math.expm1(-theta)
hits = sum(int((lab := zones(cost, np.argwhere(rng.random(shape) < q))[0])[a] == lab[b])
           for _ in range(2000))  # fmt: skip
print(f"\nGeodesic zones, random speeds: one zone {hits / 2000:.3f}, Theorem 7.2 {p:.3f}")

# 4. Two STITs superposed
pair = SuperposedTessellation(components=(StitTessellation(surface_density=1.0),
                                          StitTessellation(surface_density=0.6)))  # fmt: skip
small = mg.Domain((6.0, 6.0, 6.0), periodic=False)
same = np.zeros(len(h))
for seed in range(60):
    micro = pair.generate(small, seed=seed)
    x = rng.uniform(1.5, 4.5, (1000, 3))
    u = rng.standard_normal((1000, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    keys = micro.class_keys(x)
    for i, d in enumerate(h):
        same[i] += np.mean(keys == micro.class_keys(x + d * u)) / 60
print("\nTwo STITs superposed (1.0 and 0.6): two points in one class")
for d, mc, th in zip(h, same, pair.same_class(h), strict=True):
    print(f"  h = {d:3.1f}: simulated {mc:.3f}, exp(-1.6 h / 2) {th:.3f}")
print(f"\n{time.time() - start:.0f} s")
