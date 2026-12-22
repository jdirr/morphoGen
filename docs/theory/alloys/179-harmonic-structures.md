# 179. Harmonic structures: networks of fine grains around cores of coarse grains (`models.harmonic`)

Ameyama and coworkers make metals of a bimodal but ordered grain size, the harmonic
structures, by milling powder particles, which deforms their surface severely, then
sintering them: the surface of each particle recrystallizes into fine grains, its core keeps
coarse ones, and the fine-grained shells of neighbouring particles join into a network that
runs through the whole material around islands of coarse grains (Fujiwara & Ameyama 2015;
Vajpai et al. 2016). The network gives the strength of the fine grains, the islands the
ductility of the coarse ones.

**Particles.** The powder particles are the cells of a Laguerre tessellation of packed spheres
(§4, `germs: packing`): as many cells as the domain holds particles of the mean volume
$\pi E[D^3]/6$, $D$ the equivalent diameters of a law, the spheres of relative sizes $D/2$
packed to `packing_fraction` (0.35) by random sequential addition, the largest first, so that
the cells follow the sizes of their spheres (Fan et al. 2004).

**Shells and cores.** The shell of a particle is the part of its cell within $t$ of its
boundary, its core the rest: a point $x$ of cell $i$ is in the shell when its distance to the
boundary of the cell, $\min_{j}\,(p_j(x) - p_i(x))/2|g_j - g_i|$ over the neighbours of the
power distances $p$ (§22), is below $t$. A `shell_fraction` $f$ sets $t$ as the $f$-quantile
of the distances of 200 000 random points of the realization to the boundaries of their
cells. Since each core is the inner parallel body of a convex polyhedron, of volume at least
$V - tA$ (its area $A$), the shell fraction is at most $2tS_V$, $S_V$ the area of the faces
per unit volume (each face shared by two particles), and equal to it to first order in $t$;
the summary gives $S_V$ measured on the exact cells and that first order; the theory, the
fraction $1 - E[(D-2t)^3]/E[D^3]$ of spherical particles, a little below that of their
polyhedra.

**Grains.** The fine grains are the Voronoi cells of germs uniform in the shells, of the
intensity $6/\pi d_f^3$ of grains of equivalent diameter $d_f$ (the germs of a Poisson process
of that intensity over the box that fall in the shells); the coarse grains, those of germs
uniform in the cores, of $6/\pi d_c^3$, each core divided among the germs of its own particle
only — the nearest germ of the same particle (the k nearest germs of all particles, k doubled
until one of the particle is among them; `models.grains`), so that the grains of a core end
at its boundary; a particle without a germ of its core is one grain, of its own germ. Each
grain has a crystal orientation, uniform or of a texture; the phases are 1 the cores and 2
the shells, the labels the coarse grains then the fine ones.

**Implicit functions.** The function of the shells is the distance to the boundary of the
particle less $t$ (exact within the reach of the boundary distance, 1-Lipschitz), that of the
cores its opposite: the exact meshes follow the interfaces of the network, each element taking
the grain of its centre.

Validated in `tests/test_harmonic_structures.py`: the shells at 35 % within 0.006 at points
other than those that solved their thickness, below $2tS_V$, and at it within 5 % for thin
shells; the label of each point a fine grain in the shells and a coarse grain of its own
particle in the cores, the nearest of its germs, the fine germs in the shells, the number of
fine grains that of their intensity over the shells; on a voxel image, the shells one network
across the faces of the box (99 % of them in one component) and the cores as many islands as
the particles; the functions of the two phases of their signs, 1-Lipschitz; the geometry back
from its dictionary.
