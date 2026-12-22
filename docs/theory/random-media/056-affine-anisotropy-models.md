# 56. Affine anisotropy of the models (`models.affine`)

Every model whose isotropy is a choice rather than its meaning takes the same field
`anisotropy`: its realization is the image $x = A y$ of a realization $y$ of the isotropic
model, with $A = g^T \mathrm{diag}(s)\, g$, stretches $s$ along principal axes (the rows of
the Bunge rotation $g$ of `euler`, §20). The stretches are normalized to $s_1 s_2 s_3 = 1$:
the map preserves volumes, so that volume fractions, numbers per unit volume, object
volumes, integral ranges (an integral of the covariance over lags, $dh = \det A\, dh'$) and
topological numbers (Euler densities, faces per cell, coordinations) keep their values,
and `theory()` keeps exactly those; specific surfaces, curvatures, radii and lengths
change and are dropped. The image of a stationary isotropic set by $A$ is stationary,
with covariance $C(h) = C_0(|A^{-1} h|)$ and mean intercept lengths $\mathrm{MIL}(d) =
\mathrm{MIL}_0 / |A^{-1} d|$: $1 / \mathrm{MIL}^2 = d \cdot A^{-T} A^{-1} d /
\mathrm{MIL}_0^2$ is exactly the ellipsoid of the fabric tensor (§39), of principal axes
those of $A$ and principal MILs in the ratios of $s$. The images of the models: aligned
ellipsoids of semi-axes $s_i r$ for the Boolean, hard-core and cherry-pit spheres (a
hard-core packing maps to a hard-core packing), the tessellation of the stretched space
mapped back for Voronoi and Laguerre (the classical anisotropic tessellation: the Voronoi
cells of the metric $A^{-T} A^{-1}$), leaves and transparent leaves of ellipsoids, grains
of Johnson–Mehl growth with ellipsoidal fronts (a directional growth kernel), aggregates of
an anisotropic diffusion, Cox spheres in mapped aggregates, TPMS and strut lattices of
stretched periods (struts of elliptic sections). The Gaussian field puts the metric in its
covariance, $\rho(|A^{-1}h|)$, whose spectral density at $k$ is that of the isotropic field
at $A^T k$: the modes of the box are weighted by $\exp(-\ell^2 |A^T k|^2 / 2)$, cut at
$|A^T k| \le 6/\ell$. The open foam keeps its own construction (germs tessellated in the
stretched box, struts of circular sections), its elongation `anisotropy` along `axis`
now also given in the common schema. Models already anisotropic by construction keep
their own parameters: fibres (orientation distributions), laminates, Bouligand plywoods,
nacre, honeycombs and wood, osteons, foams of aligned seeds (`level_set_foam`, `aspect`).

**Periodicity.** The image of a box periodic with periods $L_i e_i$ has periods $A L_i
e_i$: it tiles space with the same box only when $A$ is diagonal in the box axes (Euler
angles that are multiples of 90°, or a turn about the axis of two equal stretches). The
isotropic model is then generated in the box of edges $L_i / t_i$ ($t = \mathrm{diag}\,A$),
periodic, and its image on the grid of the same shape is that of the anisotropic structure
(spacings $h_i / t_i$ onto $h_i$: an exact map of grids, which only relabels the voxels;
models of cells need whole cells in that box, e.g. stretches 1 : 2 : 4 map the cubic
cells of a box onto cells 0.5, 1 and 2 times as long). Other principal axes need a
non-periodic domain, and are refused otherwise; the model is then generated in the
bounding box of the preimage of the domain (numbers of cells refer to that box), and the
phases, the labels and the level sets of the voxels are those of the isotropic structure
at the preimages of their centres: exact for any number of phases, on any grid and any
section (only the level set of the transparent dead leaves, which is known on grids, is
interpolated from a preimage grid of spacing the voxel size over the largest stretch). The
Gaussian field, which applies the metric to its own modes, takes any principal axes in
periodic boxes.

**Checks.** Without anisotropy the voxel images, labels, theories and configurations of
the fifteen models are those of the previous version, bit for bit (periodic and not). In
periodic boxes the images are those of the isotropic models in the preimage box, for each
model, through JSON round trips. With stretches $1 : 1 : 2$ the correlation lengths along
the axes (the lags where the normalized covariance falls to 1/2) are in the ratios
$1 : 1 : 2$ within 4 % (Boolean and hard-core spheres, two-phase Voronoi cells, dead leaves,
the Gaussian excursion, whose covariances along the axes are $C_0(h / s_i)$ within 0.012),
and the mean chords too within 5 %, except for dead leaves, whose visible parts keep slivers
thinner than the compressed voxels (1.83, 1.87, 1.90 on 64, 96, 128 voxels, against 2.01
for the correlation lengths at every resolution). Turned axes: the longest principal MIL of
the fabric tensor follows the rotated axis (cosine above 0.99), ratios $2.0$ within 8 % (the
fit of 13 digital directions gives 1.98 for aligned and 1.89 for turned ellipsoids).
