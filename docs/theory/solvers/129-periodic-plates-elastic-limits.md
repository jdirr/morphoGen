# 129. Periodic plates: their elastic limits (`homogenization.plate_strength`)

**The stresses of the resultants.** The stress in the cell of a plate is linear in its
resultants. Its membrane forces and moments load it through the displacements of the
generalized strains $[[A, B], [B^T, D]]^{-1}(N, M)$ (the unit solutions of §122), its
shear forces through those of the bending gradient (§123), the part of Reissner and
Mindlin $R = \tfrac23 i\cdot Q$ — the stress of a moment that varies along the plate
where it vanishes, $\sigma = s^{(M)}:M + s^{(R)}:R$ (Lebée & Sab 2011). On 10-node elements
with straight edges the stress is linear within each element, and its extremes are at the
corners: `plate_strength` takes there the stress of each unit resultant, eight fields
(six without the shear), $\sigma(y) = \sum_r S_r(y)\,\Sigma_r$.

**The elastic domain.** With a criterion of each phase homogeneous of degree one in the
stress — von Mises's $\sqrt{3J_2} \le \sigma_y$, Tresca's $\sigma_1 - \sigma_3 \le \sigma_y$,
Rankine's $\sigma_1 \le \sigma_t$ and $-\sigma_3 \le \sigma_c$ —, the first yield of
$\lambda\Sigma$ is at $\lambda(\Sigma) = \min_y\, \mathrm{strength}(y)/\sigma_{eq}(y;
\Sigma)$ (`PlateStrength.factor`, `critical`: the point and the phase that yield first):
the elastic domain of the plate is the intersection of those of its points, convex for
convex criteria. `limits` gives the elastic limit of each resultant alone (and of its
negative under Rankine's criterion, which is not even), and `envelope` the section of the
domain in the plane of two resultants, along the directions of the ellipse through their
limits. It is the elastic limit, not the collapse: past it the plate redistributes its
stresses (its collapse: §133). The strengths are those given, phase by phase, or the yield stresses of the
`plasticity` of the materials. At the re-entrant corners of a cell — the walls of a
honeycomb meeting its skins — the elastic stress is singular: there the limits fall as the
elements shrink, and bound the first yield of the corners as meshed rather than that of the
plate (a fillet, or a criterion averaged over a volume, makes them converge): on the mesh
of the honeycomb sandwich of the tutorial (elements of 0.2 mm), its skins yield at their
junctions with its walls under about half the moment of the skins alone.

**The interface.** The tool *Plate buckling and strength* (*elastic limits of the plate*, the yield
stresses of the phases and the criterion) tables the limit of each resultant alone with the
phase that yields first, and draws the elastic domain in the planes of N11 and N22 and of
M11 and Q1, the solutions of the stiffness shared; in `homogenize`, the runs and the RVE
studies, the property `plate_strength` gives the limits `N11` ... `Q2` (`homogenization.
strength`: the criterion and the strengths of the phases, by default von Mises's and the
yield stresses of their plasticity).

**Checked** (`tests/test_plate_strength.py`). A homogeneous plate (von Mises): its forces
$\sigma_y h$ and $\sigma_y h/\sqrt3$ and its moments $\sigma_y h^2/6$ and $\sigma_y
h^2/(6\sqrt3)$ to round-off, the stresses linear across it; its shear forces $\sigma_y
h/(1.5\sqrt3)$ (the parabola, 1.5 Q/h at its middle) within 1.9 % on 8 layers of elements
and 0.5 % on 16 — the parabola piecewise linear, above it at the nodes, the limits short of
it as the square of the layers —, its middle yielding first in shear and its faces in
bending; its domain in the plane of $N_{11}$ and $M_{11}$ the rhombus $|N|/N_y + |M|/M_y =
1$ to round-off. Tresca's in-plane shear $\sigma_y h/2$; Rankine's tension and compression
of a brittle plate at its two strengths. A sandwich whose Poisson's ratios are equal: its
faces yield first in bending, at the moment of the classical theory of laminates ($\sigma =
E z \kappa$) to round-off; its core in shear, at its middle, at Jourawski's force ($\tau =
Q\int E z/\int E z^2$) within 1.5 × 10⁻³ on 4 layers of elements across the core and 5 ×
10⁻⁴ on 8. A plate with square holes, its limit in tension below the share of its
ligaments, at the corners of the holes. The tool *Plate buckling and strength*: the limits of a
sandwich, those of its cell, its skins yielding first in bending
(`tests/test_gui_tools_mechanics.py`); a run of a random laminate, its row those of the cell
of its realization.
