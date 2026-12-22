# 293. Composite dead leaves: the boundaries of a dead leaves tessellation dilated by a ball (`models.composite_leaves`)

Dilating by a ball `B(δ)` the boundaries of the classes of a dead leaves tessellation of
spheres of random radii `R` gives a phase connected at every volume fraction, a model of
intergranular phases (Jeulin 2021, exercise 11.13.4, p. 412–413). A point `x` is out of it
when `B(x, δ)` lies in one class, that is when the first leaf meeting the ball contains it: the
points of the ball in that leaf are in its class (no leaf above meets the ball), and if the
leaf does not contain the ball, the rest of the ball lies in other classes. A sphere `B(c, R)`
meets `B(x, δ)` when `|x − c| <= R + δ` and contains it when `|x − c| <= R − δ`: the set is the
dead leaves of composite spheres of radius `R + δ`, of cores of radius `R − δ` (the cells,
phase 0) in shells (the dilated boundaries, phase 1), falling as the leaves did.
`composite_dead_leaves` lays each composite leaf as its core on top of its whole sphere in a
realization of dead leaves (`dilated_boundaries` does it for any realization of dead leaves
of spheres).

For a connected compact set `K`, `K` lies in the cells when `K ⊕ B` lies in one class, so that
`Q(K) = E μ(A' ⊖ (Ǩ ⊕ B̌)) / E μ(A' ⊕ (Ǩ ⊕ B̌))` (the law of the classes of a dead leaves
tessellation, §11.2): for a ball of radius `r`

    Q(B(r)) = E(R − δ − r)³₊ / E(R + δ + r)³,

the fraction of the cells at `r = 0`, and for a segment of length `l`
`Q(l) = E K_(R−δ)(l) / E[V(R + δ) + π (R + δ)² l]`, `K_ρ` the covariogram of the sphere of
radius `ρ`. The covariances follow from (11.175), the dead leaves of composite grains of
parts `A'_i` (exercise 11.13.5):

    C_ij(h) = (K_ij(h) + (K_i(0) − K_iA'(h)) P_j + (K_j(0) − K_A'j(h)) P_i) / (2 K(0) − K(h)),

`K_ij(h) = E μ(A'_i ∩ (A'_j)_−h)`, `K` the covariogram of the whole grain and `P_i = K_i(0) /
K(0)`: the first leaf over `{x, x + h}` covers both (the first term) or one of them, the other
then taking the phase `j` of the tessellation with the probability `P_j`. For concentric
spheres, with `L(h)` the volume of the lens of the core and of the sphere centred `h` apart
(the core whole for `h <= 2δ`), `K_00 = K_(R−δ)`, `K_01 = L − K_00`, `K_11 = K_(R+δ) − 2 L +
K_00`, `K_0A' = L`, `K_1A' = K_(R+δ) − L`. The slope at 0 gives the specific surface of the
cells, `S_V = E S(R − δ) / E V(R + δ) + E V(R − δ) E S(R + δ) / E V(R + δ)²`: the visible
spheres of the cores, and the boundaries of the classes across the cores.

*Checks.* The covariances of the two phases and their cross-covariance on realizations
against (11.175) within 0.004 (spheres of radius 1, δ = 0.2) and 0.0013 (radii uniform on
[0.6, 1.2]), the lineal path within 0.002, the fraction of the cells 0.298 against 0.296;
point by point, every random point whose ball meets two classes of a realization of dead
leaves is in the boundaries made of the same leaves.
