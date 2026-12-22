# 136. Magnetoelastic coupling at finite strains: magnetorheological elastomers (`homogenization.magnetoelastic`)

**The energy of a point.** In the reference configuration a point has the deformation
gradient `F` and the Lagrangian field `ℍ = Fᵀh` (`h` the field where the point has gone;
without currents both are gradients, of the displacement and of a scalar potential, `ℍ =
−∇φ`), and the energy per unit reference volume (Dorfmann & Ogden 2004; Kankanala &
Triantafyllidis 2004)

    Ω(F, ℍ) = W(F) − J ψ*(F⁻ᵀℍ),

`W` its strain energy (its `hyperelasticity`; the neo-Hookean energy of its elastic moduli
otherwise; a viscoelastic phase relaxed, its long-term energy) and `ψ*(h) = μ0(h²/2 + ∫₀ʰ
m)` the coenergy of its magnetization per unit current volume (§135; `μh²/2` for a
linear permeability; that of vacuum for a phase that is not magnetic). Its derivatives
are the total first Piola-Kirchhoff stress `P = ∂Ω/∂F` — the mechanical stress and
Maxwell's together, its Cauchy stress `σ = W′(F)Fᵀ/J + h⊗b − ψ*I`, symmetric since `b` is
along `h` — and the Lagrangian induction `B = −∂Ω/∂ℍ = JF⁻¹b`. With `s = ℍ·C⁻¹ℍ = |h|²`,
`ψ*′(s) = μ0(1 + m/h)/2` and `4ψ*″(s) = μ0(m′ − m/h)/h²`, finite at no field (`m′ − m/h →
0`): the second derivatives of `Jψ*(s)` in closed form, the Hessian `D` of `Ω` with
respect to `(F, ℍ)` (12 x 12) symmetric. `Ω` is convex in `F` for stable phases and
concave in `ℍ`. Voids (whose deformation is undefined: mesh pores as a very soft phase),
anisotropic and dissipative phases are refused.

**The cell.** The mean gradient `F̄` and the mean field `ℍ̄`, with periodic fluctuations
of the displacement and of the potential; the fluctuations are the saddle point of
`∫Ω`, and the means of `P` and `B` the derivatives of the effective energy `Ω̄(F̄, ℍ̄)`
(Hill and Mandel). `Ω(QF, ℍ) = Ω(F, ℍ)` for a rotation `Q` (`ℍ` belongs to the reference
configuration): `F̄` is upper triangular (§33), the planes normal to the third axis staying
normal to it. Each of the nine macroscopic components (`F̄ − I`: 11, 22, 33, 23, 13, 12;
`ℍ̄`) is prescribed, or its conjugate (`P̄`, `B̄`), or both obey the conditions of a
specimen: nine equations `g(M̄, R̄) = 0` of the macroscopic unknowns and responses.

**The solver.** Finite elements with four unknowns per node (the displacement, the
potential) on the 4- or 10-node tetrahedra of the mesh of the whole cell: the residuals
`∫∇N·P` and `∫∇N·B`, the tangent `∫Bᵀ D B` (`B` maps the unknowns to `F` and to `ℍ =
−∇φ`) symmetric and indefinite, reduced by the periodic map (the translations and the
constant of the potential removed), in units where the smallest shear modulus `G` and the
field `√(G/μ0)` are 1. Newton's method on the fluctuations and the macroscopic unknowns at
once: the fluctuations eliminated by the Schur complement of the reduced tangent, whose
factorization (the ordering of minimum degree) serves while the residual falls five
times per iteration (a chord method); a line search on the residuals; a step halved where
Newton's method fails; until each residual is `tol` times the sum of the magnitudes of its
terms, or within the round-off of the stresses of the laws (computed from `C = I + 2E`,
within the epsilon of the machine times their shear modulus). The Hessian of `Ω̄`, the
Schur complement at each converged state: the `stiffness` `∂P̄/∂F̄` at a fixed field, the
`coupling` `∂P̄/∂ℍ̄ = −∂B̄/∂F̄` and the `permeability` `∂B̄/∂ℍ̄` at a fixed gradient
(`magnetoelastic_response`). The factorization of the cell of a few hundred iron spheres
meshed in 10-node elements, 24,000 unknowns, takes about nine seconds (a fill of 40
million); multigrid preconditioners of the blocks of the displacement and of the potential
let MINRES stall as soon as the field couples them (the stiff particles, the narrow gaps),
and are not offered.

**Specimens.** The magnetostriction of a material is that of a specimen, the field outside
loading its faces by Maxwell's stress in vacuum `μ0(h⊗h − h²I/2)`. Two shapes keep the
fields inside uniform. A long rod along the applied field `H0` (the third axis): its field
`h̄ = H0`, as outside its sides, which press it, `σ̄11 = σ̄22 = −μ0h̄²/2`; across a section,
the flux of its magnetization `m̄ = b̄/μ0 − h̄`, which leaves its ends, comes back through
the plane outside it, `σ̄33 = μ0H0²/2 + μ0H0m̄ = h̄b̄ − μ0h̄²/2`. A thin film across the field:
its induction `b̄ = μ0H0`, on its faces `σ̄33 = b̄²/(2μ0)`; across a section, the field of its
edges, whose potential along a line through the film sums to zero, `σ̄11 = σ̄22 = b̄²/(2μ0) −
b̄h̄`. For both, `σ̄33 − σ̄11 = h̄b̄`: the deviators alike, and an incompressible composite
deforms alike in both shapes at the same field inside (Maxwell's stress alone without
particles: no strain). The energy checks them: a homogeneous phase of permeability `μ`
gains the coenergy `(μ − μ0)H0²/2` per unit volume in the rod and `μ0H0²(1 − μ0/μ)/2` in the
film, at a fixed applied field: a hydrostatic mechanical tension of that much, which both
conditions give. In the Lagrangian components (`F̄` upper triangular): `ℍ̄1 = ℍ̄2 = 0` (`h̄`
along the axis, `F̄⁻ᵀ` lower triangular), `ℍ̄3 = H0F̄33` (rod) or `B̄3 = μ0H0F̄11F̄22`
(film), and `P̄ = J̄σ̄F̄⁻ᵀ`, whose upper triangle is diagonal, `P̄ii = J̄σ̄ii/F̄ii`
(`magnetostriction`; the field along any axis, the cell turned so that it lies along the
third).

**The stiffening.** A film bonded between the plates of a rheometer (`F̄ = I + γ e1⊗e3`,
the induction across it `μ0H0`, the transverse field zero) has the shear modulus `G =
dσ̄13/dγ`, and the plates bear `σ̄33`; the rod stretched along the field, its sides free and
the field held, Young's modulus `E = dσ̄33/d ln λ` (`field_stiffening`): the derivatives of
the solution with respect to the load, by the linearized equations of the cell (the
Hessian of `Ω̄`) and of the loads. Their values without a field are those of the linear
elasticity of the cell; their relative change, the magnetorheological effect.

**Exact layers.** Layers normal to `N` are uniform: `F_r = F̄ + a_r⊗N`, `ℍ_r = ℍ̄ − c_rN`,
the means of `a_r` and `c_r` zero, and the traction `PN` and the normal induction `B·N` the
same in both (`magnetoelastic_laminate`: Newton's method on `a_1`, `c_1`, with the exact
tangents of the points and a line search).

**Magnetorheological elastomers.** Iron spheres cured in a field form chains along it:
the model `sphere_chains` places the axes of the chains in the plane across them by random
sequential addition of discs (the spheres of different chains at least `min_gap` apart,
their shifts off the axis, `wander`, included) and the spheres of a chain at the least
pitch `2R + gap` that fits the periodic box, each chain shifted along its axis at random;
one chain in a periodic box is a lattice of chains (a single sphere per box: a cubic
lattice in a cube). On the cells of one sphere of radius 1 at 15 % of iron (Langevin, `χ0
= 50`, `Ms = 1.6` MA/m) in a neo-Hookean silicone of 0.3 MPa, meshed within a tenth of
the radius (the tutorial *Magnetorheological elastomers* and the tool of the interface),
the chains magnetize more easily along the field (an initial susceptibility of 0.72
against 0.49 for the cubic lattice, that of Maxwell Garnett's 0.50), their rod shortens
along the field by 4 % at 400 kA/m (2 % on the cubic lattice) and the shear modulus of
their film in a rheometer rises by 17 % (3 %), the plates pulled together. The random cell of the template, eight spheres in four
chains (48,000 unknowns), takes about six times longer: the factorization of its
tangent, beyond a few tens of thousands of unknowns, sets the cost.

**Checked** (`tests/test_magnetoelastic.py`). The energy of a point (iron saturating, a
linearly magnetizable phase, a rubber that is not magnetic): its derivatives and Hessian
by finite differences, its Cauchy stress symmetric. Layers of iron (Langevin, `χ0 = 20`)
and of a neo-Hookean rubber at a mean gradient of 10 % with shears and a field near
saturation: the exact laminate to `10⁻¹²` on 4- and 10-node elements, the gradient and
the field prescribed, or the nominal stresses 11, 22 and 12 zero and the induction across
the layers prescribed. A homogeneous phase of permeability `5μ0` in the rod and in the
film, the field along x and z: the volume change of the neo-Hookean energy under the
hydrostatic tension, to `10⁻¹²`; the rubber alone does not deform (`10⁻¹¹`). Iron spheres:
at no field the shear modulus of the rheometer and Young's modulus of the rod, those of
the linear elasticity of the same mesh (`10⁻¹⁰`, `10⁻⁹`); in fields the shear modulus rises
and the plates are pulled together; the stiffness, the coupling and the permeability
against finite differences of the responses of the cell (`10⁻⁶`); the magnetostriction of
weak fields, as their square (`10⁻⁴`); phases a million times stiffer, the magnetization
curve of the same mesh (`10⁻⁶`); a relaxed viscoelastic matrix, that of its relaxed
moduli.
