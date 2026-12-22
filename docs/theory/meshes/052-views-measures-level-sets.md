# 52. Views and measures of the level sets (`viz.sections`)

A section is sampled on its plane, not cut from a voxel image of the volume: a grid one
cell thick whose cell centres are, bit for bit, those of the slice of the voxel grid of
the same pixels (``resolution`` pixels along the longest edge of the plane; the plane at
the centre of the voxel that holds ``lower + f L``, so that ``f = 1/2`` is the middle
slice and ``f = 0`` and ``1`` the first and last), so that a section of 2048 × 2048
pixels needs memory for its plane only (about 0.1 GB, against 8.6 GB for the voxel image
of the cube in bytes). Each model evaluates its level set ``φ`` (negative in phase 1) and
its phases at these points; dead leaves are given the periodic images of the leaves that
reach the plane, and coatings computed through the distance transform of voxels the voxels
within their thickness on both sides of it. A structure that makes its whole image only is
cut from its voxel image (coarser beyond 256³ voxels). The boundaries are anti-aliased by the
coverage of phase 1 in each pixel,

    c = clip(1/2 - φ / (|D_u φ| + |D_v φ|), 0, 1),

with ``D`` the larger one-sided difference of ``φ`` to the neighbouring pixels along the
two directions of the plane: exact for interfaces along the axes, independent of the
scale of ``φ`` (signed distances, Gaussian fields, concentrations), and partial for the
features thinner than a pixel. The colours of the phases are blended by ``c``.

The measures of a level set on a grid of spacing ``h``: the volume fraction is the mean
of the smoothed Heaviside of ``-φ / h``, and the specific surface the area of the zero
level set (marching cubes) per unit volume, or without scikit-image the coarea formula
``S_V = <δ_h(φ) |∇φ|>``. The smoothed Heaviside overestimates the volume of convex
curved objects by about ``0.39 (h/R)²`` (a sphere of radius ``R``) and more on thin
struts (a level-set foam: +2.3 % at 128 cells per edge); checks: a single sphere within
0.03 % (volume and surface, inside the box and across its periodic faces), a laminate
exactly, hard-core spheres within 0.3 % of the exact values of their realization, the
voxel (Crofton) measures of TPMS, Gaussian excursions, Boolean spheres and strut
lattices within 0.5 % (volume) and 0.8 % (surface) at 256³ — the voxel estimate being
itself biased by 3 to 5 % on laminates and blocky structures.
