# 135. Nonlinear magnetostatics: saturating magnetization (`homogenization.magnetics`)

**The laws.** Without currents the field is a gradient, `H = H̄ − ∇ψ` (the applied mean
field and a periodic potential), and the induction is solenoidal, `div B = 0`. A linear
phase has `B = μH` (its `permeability`); a soft ferromagnetic phase is magnetized along the
field and saturates, `B = μ0(H + M)`, `M = m(h) H/h`, `h = |H|`: Langevin's `m = Ms L(3χ0
h/Ms)`, `L(x) = coth x − 1/x` (its series in Bernoulli's numbers below `x = 0.3`, where the
closed form cancels: `L(x) = Σ 2^{2n} B_{2n} x^{2n−1}/(2n)!`), `Ms tanh(χ0 h/Ms)`, `(2Ms/π)
arctan(πχ0 h/(2Ms))` or Fröhlich and Kennelly's `χ0 h/(1 + χ0 h/Ms)` — its initial
susceptibility `χ0` and its saturation magnetization `Ms`, reversible, isotropic, without
hysteresis (the material's `magnetization`: `law`, `susceptibility`, `saturation`, and the
permeability of vacuum, SI by default). The induction derives from the coenergy `ψ*(H) =
μ0(h²/2 + ∫₀ʰ m)`, convex: its tangent `∂B/∂H = μ0(I + m′ ĥ⊗ĥ + (m/h)(I − ĥ⊗ĥ))` is
symmetric positive definite. The initial permeability `μ0(1 + χ0)` of a magnetization is
the permeability of the linear problems of its material; a permeability and a
magnetization exclude each other; a void, and a phase with neither, is vacuum.

**The solver.** The potential minimizes `∫ψ*(H̄ − ∇ψ)` over the cell. Newton's method on the
periodic potential of the finite elements of the mesh of the whole cell (`magnetization_curve`;
4- or 10-node tetrahedra, curved or not): the residual `∫∇N · B` and the tangent `∫∇N ·
∂B/∂H · ∇N` assembled point by point, reduced by the periodic map and solved by the linear
solvers of the mesh (direct, or multigrid whose preconditioner is kept from one iteration to
the next), with a line search on the coenergy (Armijo's decrease), until the residual is
`10⁻¹⁰` of the sum of the magnitudes of its terms. The applied fields of a curve are solved
in turn, each from the potential of the previous one scaled to it. The mean induction `B̄ =
⟨B⟩`, the magnetization `B̄/μ0 − H̄`, the coenergy and the effective initial susceptibility
follow.

**Exact layers.** For layers normal to `x3` the field along them and the induction across
them are uniform (`laminate_curve`): the normal field of each layer solves `B3(H1, H2, h3)
= β` — increasing in `h3`, between `β` over its initial permeability and over that of
vacuum — and `β` solves `Σ f h3(β) = H̄3`, increasing: Brent's method on both.

**The runs.** The property `magnetization_curve` of `homogenize`, the runs and the RVE
studies (the tetrahedral mesh of the whole cell, periodic conditions; `applied_fields`:
magnitudes along `x`, or vectors) gives `susceptibility` and, for each field,
`magnetization_k` and `induction_k` along it.

**Checked** (`tests/test_magnetics.py`). The four laws: their initial susceptibility and
saturation, their derivatives (finite differences), their coenergies (quadrature, `10⁻⁹`),
the tangent of the induction along and across the field and the derivative of the coenergy
(finite differences), their inverses (`10⁻¹²`). Layers of iron (Langevin, `χ0 = 50`, `Ms =
1.6` MA/m) and of vacuum, the field along, across and oblique to them over five decades from
the linear regime to saturation: the exact laminate to `10⁻¹⁰` on 4- and 10-node elements,
and the susceptibilities of the parallel and series laws. Iron spheres in an elastomer: at
low fields the linear permeability of the same mesh (`10⁻⁸`), between the bounds of Hashin
and Shtrikman; the mean induction the derivative of the effective coenergy (`10⁻⁶`); the
curve rising, its secant susceptibility falling, and saturated the magnetization of the
volume fraction of iron at its saturation (2 % at 30 MA/m). In homogenize and a
configuration (`applied_fields`).
