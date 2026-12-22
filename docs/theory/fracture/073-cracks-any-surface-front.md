# 73. Cracks of any surface and front (`fracture.surface`)

The cracks of §47 are planar, with a straight or circular front that advances uniformly,
and those of §48 follow a path in a plane, the same all along a straight front. A
`SurfaceCrack` is the surface swept by the successive positions of a front: a grid of
points, rows × stations, each row a position of the front (from the centre of a crack
inside the body, whose front is a closed curve, or from the mouth of a through, edge or
surface crack, whose front leaves the body by its two ends), each station following its
own path; between the rows the surface is that of the triangles of the grid.

*Level sets.* At each station the tangent `τ` of the front, the direction of propagation
`d` (that of its last move, made normal to `τ`) and the normal `n = d × τ`: the axes `(d,
n, t = d × n)` of the asymptotic fields, interpolated along the front. A point `x` whose
nearest point of the front is `f` has the coordinates `x₁ = (x − f) · d` and `x₂ = (x − f)
· n`; then `ψ = x₁`, and `φ` is the signed distance to the triangles behind the front
(signed by the normal interpolated at the nearest point) and `x₂` ahead of it: the surface
continued along `d`, as the last segment of a kinked path. With them the meshes
conforming to the crack, the opening of its lips and the solvers of §47–§51 take a
surface crack as they take the others; the auxiliary fields of the interaction integrals
turn with the axes of the front, and their curvature terms (Gosz & Moran) apply. The
domain of the virtual advance stays where the lips lie in the plane of `d` and `t`
(`reach`: the size of a planar crack, the last advance of a kinked one).

*Refined fronts* (`refine_front`, `crack_mesh(..., front_size=...)`): the singular
fields of a front that turns ask for elements much smaller than its radius of curvature.
A second pass of MMG takes a map of sizes, small within a radius of the front and those of
the mesh elsewhere, and keeps the surfaces between the labels of the mesh (the crack, the
interfaces of the phases) and the faces of the box; the domains of the integrals and the
spacing of the stations along the front are then counted in the size of the elements at
the front.

*Growth* (`propagate_front`): on a mesh rebuilt for each crack, the factors `K_I`, `K_II`,
`K_III` are taken at stations along the front; each point of the front advances in the
direction of the largest hoop stress of its own factors (Erdogan & Sih), `θ = 2 atan((K_I
− √(K_I² + 8 K_II²)) / 4 K_II)`, by `Δa (G / G_max)^(m/2)` with `G = (K_I² + K_II²) / E' +
K_III² / 2μ` (Paris' law `da/dN = C ΔK^m`, for the cycles that advance the fastest point
by `Δa`). Around a closed front the advances and the angles are those of the Fourier
series of their values at the stations, truncated at a third of the stations: the noise
of the factors from station to station, raised to the power of Paris' law, would scallop
the front. The tearing mode III counts in `G` and does not turn the surface: the front
does not break into facets.

Checked (`tests/test_surface_crack.py`): the level sets, axes and front of a planar
surface crack with 64 stations against the penny crack (`φ` to round-off, `ψ` within the
sagitta of the polygon), and of an open front against the straight crack (to round-off)
and the kinked crack; a penny crack whose normal is at 30° from the tension, in a cube of
five radii (elements of 0.12 radius at the front, 3,800 nodes, 8 s): `K_I` within 3 % of
`2σ cos²α √(a/π)`, `K_II` and `K_III` as the cosine and the sine of the angle from the
shear on its plane, at 1.04 and 1.09 times the amplitudes of Kassir & Sih (1966), and the
angle of kinking of each point within 1.1° of that of its exact factors, from −46.4° to
46.4° around the front; an elliptical crack of semi-axes 1 and 0.5 against Irwin (1962),
`K_I = σ √(πb) / E(k) (sin²φ + (b/a)² cos²φ)^(1/4)`: 0.98 ± 0.08 of it at 16 stations,
`K_II` and `K_III` below 0.1; its growth: the aspect ratio of an ellipse of 0.6 rises to
0.74 and 0.84 in two advances of 0.25, in its plane (within 0.009); the inclined penny
crack grown by 0.3: its largest `K_II` falls from 0.60 to 0.27 and 0.21 (local symmetry),
its mean `K_I` rises from 0.87 to 1.26 and 1.51, its `K_III` stays (0.4), and the normal
of its surface turns by 46° where the shear was largest; an edge crack through a plate as a surface
crack with an open front: the energy release rate and `K_I` of the planar crack within
2 %, and the release of the energies of two cracks within 10 %.
