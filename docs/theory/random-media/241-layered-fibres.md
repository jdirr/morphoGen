# 241. Layered fibres: gas-diffusion layers of curved fibres, and the geometric tortuosity along the skeleton (`models.layered_fibers`, `kernels.layered_fibres`, `analysis.morphology`)

The gas-diffusion layers of fuel cells are thin sheets of carbon fibres lying almost
horizontally. Thiedmann, Fleischer, Hartnig, Lehnert & Schmidt (2008) model them as a stack
of independent layers one fibre diameter thick, each a planar system of fibres (Poisson
lines) dilated in space; Gaiselmann, Thiedmann, Manke, Lehnert & Schmidt (2012) replace the
lines by curved fibres whose courses follow an autoregressive model fitted to the fibres
seen on top of a non-woven layer. `layered_fibers` generates both kinds of layers;
`skeleton_tortuosity` measures the law of the geometric tortuosity of the pores along their
skeleton, by which both papers judge their models (Thiedmann, Hartnig, Manke, Schmidt &
Lehnert 2009).

**The stack.** The layer `k` fills `2kr ≤ z − z₀ < 2(k + 1)r` along `axis`. In it the germs
`Pₙ` are a Poisson process of intensity `λ` per unit area of its middle plane; each starts a
planar course `Xₙ` of length `l` in that plane, and the fibre is `Xₙ ⊕ b(o, r)`: the union of
the spherocylinders of its segments (Gaiselmann et al. 2012, eq. 8). The layers are
independent, so that the fibres of two layers at most touch.

**The courses.** A straight course is a segment of length `l` in a direction uniform in the
plane, or of an axial von Mises law of concentration `κ` (`alignment`) about the first axis
of the layers. A curved course is a polygonal track described by the increments `(aᵢ, lᵢ)`:
`lᵢ` the length of its segment `i`, `aᵢ` the change of direction from it to the next. It is
a sequence of parts, straight, left-curved or right-curved, governed by three bivariate
autoregressive processes of order 2,

$$Y_i = \mu + A_1 Y_{i-1} + A_2 Y_{i-2} + \varepsilon_i,\qquad
\varepsilon_i \sim \mathcal N(0, \Sigma):$$

the transitions `Y⁽¹⁾`, whose value `(s, t)` makes the part `k` right-curved for `s < −0.5`,
straight for `|s| ≤ 0.5`, left-curved for `s > 0.5`, of `max(q + 1, ⌊t⌉)` segments (the map
`Φ`, eq. 4; `q = 2`); the curved parts `Y⁽²⁾` and the straight parts `Y⁽³⁾`, of which each
part is a trajectory of its own, its angles brought into `[−π, π)` and its lengths into
`[0, ∞)` (the map `Ψ`, eq. 5). A right-curved part is a curved part travelled backwards: its
increments in reverse order (the paper's eq. 2) and its angles negated, travelling a track
backwards turning it the other way. Every trajectory starts in the stationary law of its
process: `(Y_t, Y_{t−1})` is normal, of mean `(η, η)` with `η = (I − A₁ − A₂)⁻¹μ`, and of the
covariance `G` that solves `G = F G Fᵀ + Q`, `F = [[A₁, A₂], [I, 0]]` the companion matrix and
`Q` the covariance `Σ` of the residuals in its first block: the limit of the paper's burn-in
of 150 steps. The course stops when the sum of its lengths reaches `l`, its last segment
cut there; the lengths of the fit are in µm (the paper stops its courses at
`l = 50 000 µm`, sec. 3.3.1), multiplied by `course_scale`, `r / 4.75 µm` by default.

The fit of Gaiselmann et al. (2012, sec. 3.2.2), `GAISELMANN_2012` (first component an
angle in radians, second the number of segments of a part or the length of a segment in
µm):

| Process | `μ` | `A₁` | `A₂` | `Σ` |
|---|---|---|---|---|
| transitions `Y⁽¹⁾` | (−0.032, 2.14) | [[−0.105, 0.001], [−0.005, 0.042]] | [[−0.278, −0.0004], [0.121, 0.105]] | [[0.325, −0.039], [−0.039, 2.251]] |
| curved parts `Y⁽²⁾` | (0.334, 36.55) | [[0.126, −0.001], [−2.346, 0.193]] | [[−0.067, −0.0003], [6.78, 0.081]] | [[0.018, −0.658], [−0.658, 494.5]] |
| straight parts `Y⁽³⁾` | (0.005, 64.38) | [[−0.19, −0.00002], [10.346, 0.098]] | [[−0.137, −0.00004], [−1.568, 0.064]] | [[0.01, −0.03], [−0.03, 1185]] |

Their stationary means `(I − A₁ − A₂)⁻¹μ` are (−0.022, 2.506), (0.283, 52.07) and
(0.0003, 76.83), the means the paper prints, (−0.01, 2.51), (0.26, 51.94) and
(0.0003, 76.84), to their rounding; the paper writes the relation the other way round,
`μ = (I − A₁ − A₂)⁻¹η`, which its own numbers do not satisfy. The spectral radii of the
companion matrices are 0.53, 0.35 and 0.37: the three processes are stationary.

**Closed forms.** The section of a layer at the height `d` from its middle plane is a planar
Boolean model of the courses dilated by the disc of radius `ρ = (r² − d²)^{1/2}`, of mean
area `2ρl + πρ²` for straight fibres: its area fraction is `1 − exp(−λ(2ρl + πρ²))`, and the
fibre fraction of the stack its mean across the layer (`d = r sin t`):

$$p = \frac12\int_{-\pi/2}^{\pi/2}\Big(1 - e^{-\lambda(2 r l\cos t + \pi r^2\cos^2 t)}\Big)
\cos t\,dt,\qquad
S_V = \lambda l\int_{-\pi/2}^{\pi/2} e^{-\lambda(2 r l\cos t + \pi r^2\cos^2 t)}\,dt,$$

the second the surface of long fibres per unit volume: a cylinder has `2r/ρ` of surface per
unit length and unit height at the height `d`, on the boundary of the union where no other
fibre covers it (`2πr` per unit length when sparse). The length per unit area of a layer is
`λl`, per unit volume `λl/(2r)`. A curved course loses `ρ²(tan(α/2) − α/2)` of area per
joint of turn `α` (negligible) and what it covers twice where it crosses itself: the forms
are upper bounds for curved fibres. Gaiselmann et al. take the volume fraction `π/4` times
the area fraction `ζ = 1 − exp(−2λrl)` of the middle plane (their eqs. 9–11, exact for
sparse layers) and `ζ = 1/π`, so that `λ = −log(1 − 1/π)/(2rl) = 8.067 × 10⁻⁷ µm⁻²` (eq. 12)
for `r = 4.75 µm` and `l = 50 mm`: a fibre fraction of 0.25, not the 0.235 they state
(which needs `λ = 7.26 × 10⁻⁷`), and of 0.257 averaged across the layers.
`intensity_from_fraction` solves `p` for `λ`; `volume_fraction` sets the model by it.

**Sampling.** In a non-periodic box the germs are drawn in the box dilated by `l + r` in the
plane of the layers (plus sampling, the paper's sec. 4.3), and a course is left as soon as
what remains of it cannot reach the box (exact): some 8 000 courses of 50 mm per layer of a
window of 0.6 mm, 0.4 s. In a periodic box the courses wrap around the faces of the plane,
cut into pieces of at most half the period, and the thickness must be a whole number of
diameters; a course much longer than the box overlaps its own images, a model of the torus
rather than of the plane.

**The law of the geometric tortuosity along the skeleton.** Thiedmann et al. (2009) turn the
pores into a geometric graph: the skeleton of the pores by a thinning, its voxels with one
neighbour the ends, with two the lines, with more the junctions (a cluster of them at its
centre of gravity), the lines between them polygonal tracks. From points of a Poisson
process on the top of the layer, the shortest paths along the graph to the bottom
(Dijkstra) give one length per point, over the thickness: a law rather than a mean, which
they weight by the radius of the largest ball rolled along each path (its capacity) or by
the area of the Voronoi cell of its point on the top. `skeleton_tortuosity` follows them:
the thinning of Lee, Kashyap & Chu (1994) (from scikit-image, the optional `surface`
extra, imported when the measure is called) of the phase mirrored across the
two faces normal to the axis, so that its skeleton crosses them where the phase opens on
them (each such crossing closes a loop with its mirror image, which the thinning keeps),
and across the side faces (wrapped if the image is periodic); the voxels of the skeleton
joined to their 26 neighbours; the distances from those of the bottom slice; points drawn
uniformly on the phase of the starting face, each joined to the nearest voxel of the
skeleton that reaches the far face, its path simplified into a polygonal track by Douglas
& Peucker (1973) within one voxel; the capacity the smallest distance from the voxels of
the path to the other phase less half a voxel. Tubes of a known course give their lengths
exactly (vertical tubes: the thickness plus the segment from the point to the axis, to
machine precision; tubes at 45°: √2 within 2 %). The geodesic tortuosity of
`geometric_tortuosity`, the shortest paths through all the voxels of the phase, is far
smaller in such open media (1.04 here): the skeleton holds the paths to the middles of the
pores.

**Checks against the papers** (`examples/gas_diffusion_layer.py`).

*Single fibres* (400 courses of 20 mm). The printed parameters make 21 % of the parts
right-curved, 60 % straight and 19 % left-curved, both by their stationary law
(`Y⁽¹⁾₁ ~ N(−0.022, 0.595²)`) and in simulation, where the paper's fig. 15 shows 29, 44 and
27 % for its data and its simulations alike: the figure and the printed parameters disagree.
75 % of the parts have the least number of segments, three (mean 3.37), the segments 67 µm
long on average. The curvature measure of fig. 12 (the area between a track and its chord
over the square of the chord) of the curved parts peaks between 0.05 and 0.10 (density
10.9), as in fig. 14, that of the straight parts stays below 0.05; on tracks of 0.5 mm its
first bin has the density 11.6 and its second 4.2, against 11.6 and 3.2 for the paper's
data, 11.2 and 2.8 for its simulations (fig. 13; the lengths of its tracks are not given).

*The stack* (20 layers of 600 × 600 µm, voxels of 1.5 µm, three realizations):
the fibre fraction 0.262 (0.241 to 0.283 over five realizations; the closed form of
straight fibres 0.257, the voxels adding some 0.003; the paper states 0.235). The
spherical contact distribution of the pores, from the exact distances of 100 000 points
of the middle of the window:

| `t` (µm) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| `layered_fibers` | 0.134 | 0.267 | 0.395 | 0.517 | 0.630 | 0.722 | 0.795 | 0.854 | 0.935 |
| paper, model (fig. 19) | 0.12 | 0.25 | 0.40 | 0.50 | 0.63 | 0.73 | 0.80 | 0.86 | 0.94 |
| paper, data (fig. 19) | 0.12 | 0.25 | 0.41 | 0.53 | 0.66 | 0.76 | 0.83 | 0.88 | 0.945 |

within 0.017 of the paper's model everywhere (its curves read within ±0.02). The
geometric tortuosity along the skeleton, from 400 points of the middle of the top, is
1.757 ± 0.112 (1.750 to 1.764 over the three realizations; 1.87 along the steps of the
voxels), against 1.52 ± 0.076 for the paper's model and 1.60 ± 0.079 for its data
(table 1): 16 % above the paper's model, where the same measure reads 22 to 32 % above
the paper's on the model of Thiedmann et al. (below); the paper gives neither its window,
nor its voxels, nor the thickness it crossed. The geodesic tortuosity of all the voxels of
the pores is 1.040.

*The multilayer model of Thiedmann et al. (2009)* (512 × 512 × 100 voxels of 1.5 µm, 20
layers 7.5 µm thick of Poisson lines of 0.025 µm⁻¹ dilated by squares, binder in the cells
of the lines chosen with probability `p`, whole or within `r_B` of their edges, as the
example draws them: porosities 0.778 to 0.786 against the paper's 0.78; one realization of
each, 500 points of the middle of the top):

| Binder | Paper, mean ± sd | `skeleton_tortuosity` | Ratio of the means |
|---|---|---|---|
| whole cells, `p = 0.059` | 1.73 ± 0.25 | 2.11 ± 0.21 | 1.22 |
| `r_B = 30 µm`, `p = 0.081` | 1.66 ± 0.16 | 2.06 ± 0.19 | 1.24 |
| `r_B = 18 µm`, `p = 0.116` | 1.64 ± 0.15 | 2.06 ± 0.19 | 1.26 |
| `r_B = 6 µm`, `p = 0.555` | 1.62 ± 0.14 | 2.08 ± 0.22 | 1.28 |

Two more realizations of each (other random keys) gave 2.29 ± 0.36 and 2.14 ± 0.23 for
the whole cells and 2.03 to 2.11 for the partial fillings. In every realization the binder
filling whole cells is the most tortuous, as in the paper, and in two of three the most
spread; the partial fillings, 0.02 apart in the paper, are not told apart. Every mean is
22 to 32 % above the paper's: its skeleton (the thinning of Fouard, Malandain, Prohaska &
Westerhoff 2006) is not that of scikit-image, which in pores shaped as plates between the
layers leaves more winding curves. Neither a coarser simplification of the tracks (on a
realization of the whole cells at 2.29: 2.18 within two voxels, 2.01 within five) nor the
junctions gathered at their centres of gravity (2.41 along the steps of the voxels either
way) closes the gap. The laws compare between media measured by the same thinning, not
with the paper's numbers.
