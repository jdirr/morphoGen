# 240. The cells of tessellations, exactly, and the Laguerre models of foams (`models.tessellation`, `validation.redenbach`)

**The statistics of the cells.** `Tessellation.cell_statistics()` measures each cell from the
exact cell complex (§19). It measures the whole cells of a periodic box, or, in another box,
the cells that its faces do not cut. For each cell it gives:
- the volume (by the divergence theorem over its faces) and the surface area;
- the faces `F_C`, and the edges of each face `E_F`;
- the vertices, the edges and the total length of the edges;
- the mean width `b̄`.

The corners of a face are the vertices where its loop turns. Every vertex of a convex
polyhedron is a corner of each face that holds it, so each edge joins two corners shared by
exactly two faces. The outward normals of these two faces make the angle `π − α_e`, `α_e`
being the dihedral angle of the edge. The integral of the mean curvature then gives

$$\bar b = \frac{1}{4\pi}\sum_{e} l_e\,(\pi-\alpha_e).$$

The vertices follow from Euler's relation `V = 2 + E − F`.

In a periodic box the tessellation is normal: each vertex lies in four cells, each edge in
three, each face in two. The cells then give the intensities of the vertices `γ₀`, of the
edge length `L_V` and of the face area `S_V`, and the relations Redenbach uses:

$$\bar F_C = \frac{2(\gamma_0+\gamma_3)}{\gamma_3},\qquad
\bar E_F = 6 - \frac{12}{\bar F_C},\qquad \bar b = \frac{L_V}{4N_V},\qquad
\bar s = \frac{2S_V}{N_V}.$$

The angles `π − α` of an edge sum to `π` over its three cells, which is the relation for the
mean width; it holds to rounding.

The exact checks:
- the cube of one germ: mean width 3/2;
- the truncated octahedra of the bcc lattice: 14 faces, 24 vertices, and a mean width of
  three times their edge (24 edges of `π − α = arccos(1/√3)` and 12 of `arccos(1/3)`, which
  sum to `12π`);
- the rhombic dodecahedra of the fcc lattice: a mean width of twice their edge.

2000 Poisson–Voronoi cells at unit intensity, against Kumar et al. (1992) and Meijering
(1953):

| | faces | edges per face | vertices | area | mean width | CV of volumes |
|---|---|---|---|---|---|---|
| morphoGen | 15.52 ± 3.40 | 5.227 ± 1.571 | 27.04 | 5.828 | 1.460 | 0.420 |
| exact or Monte Carlo | 15.535 ± 3.335 | 5.228 ± 1.576 | 27.07 | 5.821 | 1.458 | 0.423 |

**Redenbach's models of foams.** Redenbach (2009) models the cells of open foams by the
Laguerre tessellations of sphere packings:
- 10 000 spheres in the periodic unit cube, packed by the force-biased algorithm;
- their volumes lognormal or gamma, of coefficient of variation `c` from 0.2 to 2;
- filling `V_V` = 30 to 60 %;
- the weights being the squared radii.

He tabulates the numbers of faces and of edges per face (Tables 1–2). He gives cubic
polynomials in `c` for the means and deviations of the volume, the surface area, the mean
width (his "diameter") and the number of faces (Tables 6–7). He fits these polynomials to
the cells of two foams reconstructed from tomographies.

`validation.redenbach` holds the tables and the polynomials. `scale_free` gives the values
for cells of unit mean volume. `fit_foam` reproduces the fit of his Sec. 5: the data are
scaled to his mean volume, and the relative distance `d_e` over the eight moments (or the
four means) is minimized over `c` in [0, 2] for each fraction. From the data of Tables 3–4
it gives back all eight published fits:
- aluminium foam at 60 %: `c` = 0.172 (lognormal) and 0.169 (gamma);
- polymer foam at 60 %: 0.342 and 0.338;
- on the means only, both foams at 30 %: 0.138, 0.191 (printed 0.192), 0.273 and 0.292.

`cell_moments(statistics)` gives the eight moments of the cells of any tessellation, real or
simulated, for `fit_foam`. Redenbach's foam images are not public: only their moments can
be checked.

The models of morphoGen are `laguerre` tessellations with:
- `germs: packing`, `packing_method: force_biased`, `packing_fraction: V_V`;
- the radii of the volumes, `radius: {type: radius_of_volume, volume: {type: lognormal,
  mean: 1, std: c}}`.

`compare(cell_statistics, law, V_V, c)` puts their cells beside the polynomials. Each case
has 10 000 cells and one realization; Redenbach used five realizations. Table 1 and 2 values
are in parentheses.

| law | V_V | c | faces | edges per face | CV of volumes | s / v̄^⅔ | d / v̄^⅓ |
|---|---|---|---|---|---|---|---|
| lognormal | 30 % | 0.2 | 14.13 ± 1.37 (13.95 ± 1.36) | 5.15 ± 0.93 (5.14 ± 0.81) | 0.136 (0.140) | 5.371 (5.349) | 1.359 (1.354) |
| lognormal | 30 % | 2.0 | 13.75 ± 5.41 (13.59 ± 5.75) | 5.13 ± 1.15 (5.12 ± 1.13) | 1.080 (1.067) | 5.170 (5.169) | 1.323 (1.323) |
| lognormal | 60 % | 0.2 | 14.20 ± 1.43 (14.15 ± 1.43) | 5.16 ± 0.98 (5.15 ± 0.94) | 0.164 (0.160) | 5.372 (5.372) | 1.359 (1.360) |
| lognormal | 60 % | 2.0 | 13.40 ± 5.90 (13.37 ± 6.00) | 5.10 ± 1.11 (5.10 ± 1.10) | 1.498 (1.417) | 4.898 (4.913) | 1.263 (1.266) |
| gamma | 30 % | 0.2 | 14.15 ± 1.40 (13.95 ± 1.37) | 5.15 ± 0.95 (5.14 ± 0.81) | 0.136 (0.140) | 5.373 (5.350) | 1.359 (1.353) |
| gamma | 30 % | 2.0 | 13.69 ± 6.46 (13.78 ± 6.54) | 5.12 ± 1.34 (5.13 ± 1.36) | 1.123 (1.107) | 5.094 (5.121) | 1.308 (1.314) |
| gamma | 60 % | 0.2 | 14.17 ± 1.44 (14.16 ± 1.44) | 5.15 ± 0.96 (5.15 ± 0.95) | 0.164 (0.164) | 5.371 (5.371) | 1.359 (1.359) |
| gamma | 60 % | 2.0 | 12.81 ± 7.30 (12.91 ± 7.43) | 5.06 ± 1.27 (5.08 ± 1.28) | 1.526 (1.514) | 4.631 (4.666) | 1.200 (1.212) |

How the cells compare:
- **Faces.** At 60 %, and at 30 % with `c` = 2, the cells are his within 0.03 to 0.16 face
  and 0.015 edge per face. At 30 % with `c` = 0.2 they have 0.18 to 0.20 face more, and a
  wider spread of the edges per face (0.93–0.95 against 0.81): his light packings are a
  little more regular.
- **Sizes.** The surfaces and the mean widths are within 1 % of the polynomials, and the
  coefficient of variation of the volumes within 3 %. The exception is lognormal 60 %,
  `c` = 2, at +6 %.

The paper gives neither its contraction rate nor its nominal fraction, and changing them
does not close the gap at 30 %. With 2000 cells, `τ` from 3200 to 10⁵ gives 14.09 to 14.15
faces at 30 % and 14.16 to 14.20 at 60 %. A nominal fraction of 1.5 or 2 gives 14.09 and
14.08.

What does matter is stopping at the fraction. Started from a nominal fraction of 0.6, the
cells at 30 % have 14.65 faces; started at the fraction itself, 15.2. This fits his remark
that the force-biased algorithm gives regular patterns even at low density, where random
sequential addition does not.
