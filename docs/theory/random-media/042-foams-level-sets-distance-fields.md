# 42. Foams as level sets of distance fields (`level_set_foam`)

The level-set tools of Degdeg & Dirrenberger (2026, an
anisotropic open-cell copper foam), after Sonon, François & Massart (2012, 2015) and
Kilingar, Sonon & Massart (2019).

*Seeds.* Non-overlapping ellipsoids aligned with the axes, of short semi-axis `a` drawn
from `seed_radius` and shape factors `b/a`, `c/a` (`aspect`): in the space
`y = (x, y/(b/a), z/(c/a))` they are spheres of radii `a`, packed densely by the
Lubachevsky–Stillinger algorithm (or by random sequential addition, `packing: rsa`,
looser but possible in smaller boxes) to `packing_fraction`; the stretch back gives a
packing of aligned ellipsoids, the affine image of that of spheres (Degdeg &
Dirrenberger drop theirs into a container with a physics engine, rotations disabled).

*Distance fields.* Each seed defines `D_i(x) = Σ_m (x_m − x_im)²/r_im² − 1` (−1 at its
centre, 0 on its surface), and `D_N1 ≤ D_N2 ≤ D_N3 ≤ D_N4` are the four smallest at `x`
(from the 16 nearest centres in the y-space by a periodic k-d tree, more where four
could hide beyond them). The foam is the region `Φ ≤ 0` of

`Φ = O_p − t O_s − K_c O_k`, `O_p = (D_N3 + D_N2)/2 − D_N1`, `O_s = √(c1 ξ⁴ + c2 ξ² + 1)`,
`O_k = min(0, (δ² − w²)/2w)` with `δ = (D_N3 − D_N2)/2` and `w = t O_s`.

`O_p` vanishes on the edges of the tessellation (`D_N1 = D_N2 = D_N3`) and grows
linearly away from them between equal seeds (differences of squared distances), so
that the struts have triangular, Plateau-border cross-sections of width `∝ t O_s`;
`K_c` bends their sides (`0 < K_c < 1`: concave, drained liquid foams; `K_c < 0`:
convex, as the copper foam), the fraction growing with `t` for `K_c < 1`. The position
`ξ` along a strut (0 at mid-span, 1/2 at the nodes) comes from `D_N4 − D_N3`, which
vanishes at the nodes, normalized by its largest value `m` near the axis of the strut
(the strut of the three nearest seeds; `O_p ≤ 1`), found on a grid of about eight
voxels per short semi-axis at generation and stored with the realization:
`ξ = (1 − (D_N4 − D_N3)/m)/2`. `A(ξ) = c1 ξ⁴ + c2 ξ² + 1` is the cross-sectional area
normalized by its mid-span value (Jang et al. 2008): 4.375 at the nodes for `c1 = 50`,
`c2 = 1`, i.e. 2.1 times wider. Closed cells (`cells: closed`) add the walls
`(D_N2 − D_N1)/2 ≤ t_w`. `volume_fraction` solves for `t` by bisection on the
generation grid; `level_set` gives `Φ a/2` (about a distance near the surface), so that
the foam is meshed conformingly like the other models.

*Checks.* On Kelvin's cells (seeds on a body-centred cubic lattice): edge points
solid, seeds and face centres void, `ξ` = 0 at mid-span and 1/2 at the nodes within
0.02, the width of a strut unchanged at mid-span and more than 1.3 times wider near a
node with `c1 = 50`, `c2 = 1`; concave, flat and convex sections in increasing
fractions; a solved fraction within 0.006, percolating in the three directions; closed
cells, one pore per seed. The copper foam of Degdeg & Dirrenberger (`a` uniform from
87.1 to 145.2 µm, `b = 1.22a`, `c = 3.22a`, `K_c = −0.7`, `c1 = 50`, `c2 = 1`,
`t` solved for their tomographic solid fraction 0.261, 25 µm voxels, a 3 mm periodic
box): mean local ligament thickness 73.7 and 74.7 µm ± 24 µm over two realizations,
against 72.8 µm in their model and 71.1 ± 21.1 µm measured, the thickness not being
fitted; pore chords 1.17 and 2.74 times longer along y and z than along x (shape factors
of the seeds 1.22 and 3.22). The value of `t` that gives 0.261 here, 0.48, differs from
theirs (0.285): `t` scales the normalized fields and depends on the implementation (the
normalization of `ξ`, their surfaces extracted inclusion by inclusion and assembled),
which is why both fix it by the solid fraction.

*Calibration on sections.* The stereological chain of §39 measures the pores, larger than
the seeds that make them (the cells of a packing of fraction `φ` are `φ^{-1/3}` times
larger than its seeds): seeds given the sizes it recovers make pores too large.
`calibrate_seeds` scales the seeds, and with `fit_shape` changes their shape factors,
until the mean radii of the sections of the pores by the planes normal to the axes,
measured as the target (the watershed, the smallest sections dropped), match it:
Gauss–Newton steps in `log s`, `log b/a` and `log c/a` with the Jacobian of ellipsoids,
`log r_D = log s + log κ_D` with `κ_x = √(bc)/a`, `κ_y = √(c/a)` and `κ_z = √(b/a)`, each
foam generated with the same seed and `t` solved for the solid fraction; a fixed shape
stops when the scale settles, its misfit left in the residual. Checked: on the sections
of a foam of seeds 1 : 1.3 : 1.8, round seeds 20 % too small come back within 3 % of the
scale and 4 % of the shape factors in about four foams (another realization, 64³
voxels). The copper foam on their Table 1 (170.8, 146.0 and 119.9 µm normal to the a, b
and c axes of the seeds, sections above 54.3 µm, 25 µm voxels, a 3 mm box): with their
covariance shape the best scale is 0.835 (seeds of 73 to 121 µm instead of 87 to 145
µm), the sections then 5 % and 15 % too large and 13 % too small along the three axes,
since no scale makes up for a shape that does not fit them; with the shape fitted too,
three foams reach the three radii within 0.8 %, for seeds of 76 to 126 µm of shape
1 : 1.54 : 2.24, whose image has the MIL ratios 1.46 and 2.04 (1.34 and 1.80 for the
tomography) and its covariance minima at 115, 181 and 260 µm (122, 150 and 394 µm):
the sections, the MIL and the covariance of the real foam are not those of one
ellipsoidal shape of seeds.
