# 180. Orientation relationships and polycrystals transformed into finer units (`variants`, `models.transformed`)

**Relationships and variants.** A phase that forms inside a parent crystal keeps a relationship
with it: a plane and a direction of the parent parallel to a plane and a direction of the
product, $(hkl)_p \parallel (hkl)_c$, $[uvw]_p \parallel [uvw]_c$. The rotation $T$ from the
axes of the parent to those of the product ($v_c = T v_p$) takes the orthonormal frame
$(d, n \times d, n)$ of the parent pair onto that of the product pair. Each rotation $S$ of
the point group of the parent (24 for the cube) gives a variant $T S$; two variants are one
crystal when $T S' = C\,T S$ for a rotation $C$ of the point group of the product (the 24 of
the cube, the 12 of the hexagonal prism): the variants are the classes, found by their
disorientations ($\min_C \arccos((\mathrm{tr}(C\,T_i T_j^T) - 1)/2)$, zero for one class).
In a parent of orientation $g_p$ (crystal $= g$ sample), variant $i$ is the crystal
$g_c = T_i g_p$, and its parent plane is $S_i^T n_p$. The relationships of `variants`:

* Kurdjumov–Sachs (KS): $\{111\}_\gamma \parallel \{011\}_\alpha$,
  $\langle\bar101\rangle_\gamma \parallel \langle\bar1\bar11\rangle_\alpha$: 24 variants, in
  four close-packed groups of six (one $\{111\}_\gamma$ each), each group in three pairs of
  the smallest disorientation, 10.53°; from one variant the others lie at 10.53, 14.88,
  20.61, 21.06, 47.11, 49.47, 50.51, 51.73, 57.21 and 60° (Morito et al. 2003);
* Nishiyama–Wassermann (NW): $\{111\}_\gamma \parallel \{011\}_\alpha$,
  $\langle\bar211\rangle_\gamma \parallel \langle0\bar11\rangle_\alpha$: 12 variants;
* Burgers: $\{110\}_\beta \parallel (0001)_\alpha$,
  $\langle\bar1\bar11\rangle_\beta \parallel \langle11\bar20\rangle_\alpha$: 12 variants of the
  hexagonal α in the β of titanium alloys, two on each of the six $\{110\}_\beta$.

**Transformed polycrystals.** The parent grains are the cells of a Laguerre tessellation of
packed spheres of a law of equivalent diameters (a Voronoi tessellation for fewer than
thirty grains), of uniform crystals or of a texture. Each takes a constituent so that the
volumes of the parents of each come close to its fraction (the parents in a random order,
each to the constituent furthest below its share of the volume assigned so far; their
volumes those of the exact cells). The geometry of a parent is that of its points seen from
its germ (the nearest periodic images), and its units are:

* a **grain** of a phase, of a random crystal, the parent's or a variant of it;
* **colonies of lamellae**: the parent divided among germs uniform in it (intensity
  $6/\pi D^3$, $D$ the size of the colonies; the nearest germ of the same parent,
  `models.grains`), each colony of a unit normal $n$, a spacing $\lambda$ (a law per
  colony) and a random phase $\varphi$; a point at $s = n\cdot(x - c)/\lambda + \varphi$ is of
  the second phase when $|\,s - \lfloor s\rfloor - \tfrac12| < f/2$: the fraction $f$ of the
  second phase, the period $\lambda$;
* **laths** (Morito et al. 2003, 2006): the parent divided into packets, each of a group of
  variants on one close-packed plane of the parent, its slabs along the normal of that plane
  across the extent of the parent's cell: blocks of widths of a law, each of a pair of the
  group (the pairs of consecutive blocks different), divided into sub-blocks of the two
  variants of the pair in turn, divided into laths (each its own label, its crystal the
  variant turned by a normal law of small angles); the slabs are found by a binary search in
  the boundaries of all the packets laid end to end along one axis. Films of a phase
  occupy the points within half their thickness of a boundary between two laths, and
  platelets of carbides the slabs of a second family inside the laths, its normal at an
  angle to that of the packet about a random axis of its plane;
* **plates**: colonies of plates (as the lamellae, each colony of a variant: its normal the
  habit plane of the variant) in the points within a growth length of the boundaries of the
  parent, the rest of the parent untransformed; or the plates of every plane of a family
  across the whole parent, each family at a random offset (intersecting plates);
* a **layer** along the boundaries of the parent: the points within half its thickness of a
  face shared with another parent (§22).

Each unit is a label with its phase and crystal; the labels and phases are computed at any
point, the functions of the phases are the signed distances of the voxels of each phase to
those of the others (the interfaces half a voxel from the centres), clipped to four voxels.

Validated in `tests/test_transformed.py`: the 24, 12 and 12 variants of KS, NW and Burgers,
their groups (four of six, four of three, six of two), the twelve KS pairs at 10.53°, the
disorientations of KS from one variant those of Morito et al. (2003), each relationship
taking its pair of the parent onto that of the product; the labels of the points those of
the images, the functions of the phases of the signs of the voxels, the geometry back from
its dictionary, the errors.
