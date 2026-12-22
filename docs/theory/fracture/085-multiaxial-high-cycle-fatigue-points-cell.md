# 85. Multiaxial high-cycle fatigue of the points of a cell (`homogenization.fatigue`)

In the high-cycle regime the cell stays elastic, and whether a point lasts is read from
the cycle of its stress: an amplitude of shear, which initiates the cracks in the slip
bands of the grains, and a normal or hydrostatic stress, which opens them. The stresses
of the points along one cycle of a loading path (its fields at each step) are judged by
five criteria, each calibrated on two fatigue limits of the phase: `f` in fully reversed
bending (or tension), `t` in fully reversed torsion, `f_0` in repeated tension (the
largest stress of a cycle from zero).

**The amplitude of a cycle.** The deviator `s(t)` describes a closed path in the
five-dimensional space of deviators with the norm `sqrt(J_2) = sqrt(s : s / 2)`. Its
amplitude and its mean are the radius and the centre of the smallest hypersphere that
holds the path (Papadopoulos et al. 1997),

$$
\sqrt{J_2}_a = \min_{s^*} \max_t \sqrt{J_2}\big(s(t) - s^*\big) ,
$$

half the range of a proportional cycle; for a tension `σ_a sin ωt` and a torsion `τ_a
cos ωt`, a quarter of a cycle apart, the path is an ellipse and the amplitude its larger
half-axis, `max(σ_a / sqrt(3), τ_a)` — the longest chord would not see the phase. The
dual of this min–max is a concave quadratic problem on the simplex of the weights `λ`
of the steps, `max_λ Σ λ_i |p_i|² − |Σ λ_i p_i|²`, with the centre `Σ λ_i p_i`; it is
solved by Frank and Wolfe's iteration with away steps (Yıldırım 2008) from the two
points farthest apart — at once for a proportional cycle —, to a relative accuracy of
`1e-10` on the radius, which is that of the farthest point from the centre found: a
hypersphere that holds the path.

**Criteria.**

| criterion | equivalent stress | limit | calibration |
|---|---|---|---|
| Crossland (1956) | `sqrt(J_2)_a + α σ_H,max` | `β = t` | `α = 3 t / f − sqrt(3)` |
| Sines (1959) | `sqrt(J_2)_a + α σ_H,mean` | `β = t` | `α = 6 t / f_0 − sqrt(3)` |
| Dang Van (1973, 1989) | `max_t [τ(t) + α σ_H(t)]` | `β = t` | `α = 3 t / f − 3/2` |
| Findley (1959) | `max_n [τ_a(n) + k σ_n,max(n)]` | `λ = t sqrt(1 + k²)` | `k = (2 − r) / (2 sqrt(r − 1))`, `r = f / t` |
| Matake (1977) | `τ_a + k σ_n,max` on the plane of the largest `τ_a` | `λ = t` | `k = 2 t / f − 1` |

`σ_H` is the hydrostatic stress (its mean, for Sines, that of its extremes). In Dang
Van's criterion `τ(t)` is Tresca's shear of `s(t) − s*`, the deviator less the centre of
its hypersphere: the stress of a grain that has shaken down elastically in its matrix,
`s*` being the residual stress that it has built; from Lode's angle `θ` of that deviator
(`cos 3θ = 3 sqrt(3) J_3 / (2 J_2^{3/2})`), `τ = sqrt(J_2) sin(θ + π/3)`. The calibrations
follow from the two tests: a fully reversed tension of amplitude `f` has `sqrt(J_2)_a =
f / sqrt(3)`, `σ_H,max = f / 3` and `τ = f / 2`; a torsion `t` has `sqrt(J_2)_a = τ = t`
and no pressure. On a plane whose normal makes the angle `θ` with the axis of a tension
`σ_m + σ_a sin ωt`, `τ_a = (σ_a / 2) sin 2θ` and `σ_n,max = (σ_max / 2)(1 + cos 2θ)`, so
that Findley's stress is `[sqrt(σ_a² + k² σ_max²) + k σ_max] / 2` and Matake's, at 45°,
`(σ_a + k σ_max) / 2`. The criteria ask for a normal stress that lowers the limit: `t /
f` above `1 / sqrt(3)` (Crossland), above `1/2` (Dang Van, Matake), between `1/2` and 1
(Findley).

**Critical planes.** On the plane of normal `n` the shear vector `σ n − (n · σ n) n`
describes a path in the plane; its amplitude is the radius of the smallest circle that
holds it (the same iteration, in the plane), its normal stress the largest of the
cycle. The normals are searched on a spiral of 400 points over a hemisphere (a spacing
of 7°), then around the six best of them by grids of 5 × 5 normals three times finer at
each of four levels (0.13° at the last). Matake's plane is that of the largest shear
amplitude; among the planes found within a thousandth of it (a tension has a cone of
them, a torsion two), that of the largest stress of the criterion.

**Results** (`fatigue`, `path_fatigue`; `homogenization.fatigue` in configurations). The
*utilization* of a point is its equivalent stress over its limit: 1 at the fatigue
limit. Each phase has its criterion (the points of the other phases are not judged). Of
a cell: the largest utilization; its inverse, the factor of safety — the factor by which
a loading that grows in proportion, mean stress included, may be multiplied before a
point reaches its limit (the stresses of an elastic cell are linear in it); the share of
the volume beyond the limit. In a configuration the fields of the cycle are kept at each
step of its path, the map of the utilization, of the amplitude and of the largest
pressure is written beside the curve, and the three numbers are results of the run and
quantities of the statistics of volume elements (`<path>.fatigue_utilization`).

*Checked.* The amplitudes above to `1e-12`; the circle through the corners of an acute
triangle of three states of shear (`R = abc / 4A`) and the circle on the longest side of
an obtuse one. The five criteria at their two limits: to `1e-9` for the three of the
invariants, `1e-5` for Findley, `2e-3` for Matake (the plane of the largest amplitude is
found to a tenth of a degree, and the normal stress varies there as the angle); under a
mean stress
against the forms above; a pressure held lowers them by `α p`; a cycle of pressure
alone; any frame (a rotation of the stresses: `1e-7`, `1e-4`, `3e-3`). A homogeneous
cell under a tension cycled between 300 and −100, by finite elements and by FFT: the
utilization of Crossland's criterion at every point, to `1e-8`. A stiff particle in a
matrix: the utilization of the matrix above that of the matrix alone, and 1 when the
loading is multiplied by the factor of safety. A spherical pore far from the others
(0.8 % of pores; 10-node elements of size 0.5 for a radius of 0.5):
Goodier's (1933) stresses at its equator, `K_t = (27 − 15 ν) / (2 (7 − 5 ν))` along the
load and `(15 ν − 3) / (2 (7 − 5 ν))` around the pore, give the largest stress to 3.5 %
and the largest utilization of Dang Van's criterion to 3 % (0.8 % and 0.5 % with
elements of 0.35). The template `homogenization_fatigue`: 4 % of pores in a cast alloy
under a stress of 40 that alternates; a utilization of 0.36 far from the pores, 0.92 at
the equator of the worst of them, a factor of safety of 1.09.

*Limits.* The criteria judge an elastic shakedown: a path that yields is judged on the
stresses of the cycle given (run cycles until they are stabilized). They are local: no
gradient or size effect (a stress concentrated on a few elements counts as much as a
uniform one), no defect smaller than the elements. Critical planes cost a few hundred
planes per point: seconds for 10⁴ points, minutes for 10⁶ (the invariants take a
fraction of a second).
