# 188. Discrete assemblies: packings of grains, their contacts and fabric (`models.granular`)

Granular media — sands, powders, ballasts, the armour of breakwaters — and the assemblies of
the discrete element method are sets of grains in contact. The model `granular` packs grains of
convex shapes (§176) or of arms in a periodic box and measures their contacts.

**Grains.** The convex shapes of the particle engine (spheres, spheroids and ellipsoids, sharp
or rounded cuboids, cylinders, plates and rods, lenses, the Platonic solids and other
polyhedra), or grains of arms made of capsules: a jack (the knucklebones of the game of
jacks) is three orthogonal capsules through its centre, of span $L$ from tip to tip and of
radius $r = \rho L/2$, their cylinders of half length $h = L/2 - r$; a tetrapod (the armour
units of breakwaters) four capsules from its centre along the directions of a regular
tetrahedron, reaching $L/2$. By inclusion and exclusion, with $h \ge r$ the volume of a jack
is that of its three capsules, $3(2\pi r^2h + 4\pi r^3/3)$, less their three pairwise
intersections, the bicylinders of Steinmetz $16r^3/3$, plus their triple intersection, the
tricylinder $8(2-\sqrt2)r^3$; that of a tetrapod, whose arms meet at oblique angles, by Monte
Carlo (four million points of a fixed seed in the cube about it, within a few $10^{-4}$). The
sizes are equivalent diameters $d$ of any law, a grain scaled so that its volume is
$\pi d^3/6$; a mixture draws the shape of each grain by its share in number.

**Packings.** `random`: random sequential addition, each grain placed at random where it
overlaps none (§176), up to the saturation of the addition (0.384 for equal spheres; Torquato,
Uche & Stillinger 2006). `dense`: hard-particle Monte Carlo by growth (§176): the grains placed
small, then moved, turned and grown by a part of their clearance (the exact distance to their
nearest neighbour) until they reach their sizes or jam; the protocol jams near 0.55 for
spheres, below the maximally random jammed packing of 0.64 (Torquato, Truskett & Debenedetti
2000) that slower compressions reach, and a grain jammed short of its size keeps the scale it
reached (the summary gives the smallest). Aligned grains keep their axes: the Monte Carlo
turns none. `lattice`: the sites of a cubic, body-centred, face-centred cubic or hexagonal
lattice of the box at the density of the grains (whole cells along each side), each grain at
its site moved by up to half a `disorder` of the side of the cells, kept from overlapping
the others — equal spheres on the face-centred cubic lattice touch at $\pi/\sqrt{18} \approx
0.7405$, the densest packing (Hales 2005). A box that is not periodic is a window of the
periodic packing of its size, holding the grains and the periodic images that meet it.

**Contacts and fabric.** Two grains are in contact when the exact distance between them (GJK,
§176) is below a part of their mean equivalent diameter (`contact_gap`; Monte Carlo packings
leave small gaps). The mean coordination number is $Z = 2N_c/N$; frictionless jammed packings
are isostatic, $Z = 2f$ for grains of $f$ degrees of freedom (Alexander 1998): 6 for spheres,
12 for grains that turn, which ellipsoids approach from below (hypostatic packings, Donev et
al. 2007). The fabric tensor $F = \langle n\otimes n\rangle$ over the unit vectors $n$ between
the centres of the grains in contact (Satake 1982; Oda 1982) has trace 1, equals $I/3$ for an
isotropic packing, and its largest eigenvalue less its smallest measures its anisotropy. The
nematic order of the axes $u$ of the grains is the largest eigenvalue of $Q = \langle(3u\otimes
u - I)/2\rangle$, 0 for isotropic axes and 1 for aligned ones. The theory gives the fractions
of reference of a single shape: of the maximally random jammed packings of spheres (0.64) and
of the Platonic solids (Jiao & Torquato 2011: tetrahedra 0.763, cubes 0.770, octahedra 0.697,
dodecahedra 0.716, icosahedra 0.707), and of the densest known packings (spheres
$\pi/\sqrt{18}$, Hales 2005; tetrahedra $4000/4671$, Chen, Engel & Glotzer 2010; octahedra
$18/19$, Minkowski 1904; dodecahedra $(5+\sqrt5)/8$ and icosahedra $0.8364$, the densest
lattices of Betke & Henk 2000; cubes fill space).

Validated in `tests/test_granular.py`: a jack and a tetrapod of equivalent diameter 1 of the
volume of the sphere of that diameter at random points within 1.5 %, their arms of the radius
of the closed form; random and dense packings at their fractions within the last grain and
without overlap, the contacts of the dense one closer than the gap, its coordination their
count, its fabric of trace 1 near $I/3$; the twelve contacts of every sphere of a face-centred
cubic packing at 0.7 and its exactly isotropic fabric; aligned cubes on a cubic lattice and
aligned spheroids packed densely, their axes kept; the five Platonic solids mixed in shares
near equal, at their fraction, none overlapping; a window holding the images of the grains,
its voxels near the fraction; the round trip of the volumes of the grains.
