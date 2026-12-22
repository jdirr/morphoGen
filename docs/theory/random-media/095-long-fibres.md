# 95. Long fibres: unidirectional composites, parallel or misaligned (`long_fibers`)

**The fibres.** A fibre crosses the box along the axis $e_a$ (`axis`) and closes on itself
across the periodic faces normal to it: a closed chain of $m$ nodes $x_{i,k}$ in the planes
$z_k = kh$, $h = P/m$ ($P$ the period along the axis), the node $m$ being the node 0 a
period further, joined by spherocylinders of the radius $r_i$ of the fibre, drawn from
`radius` (a number: monodisperse fibres; a distribution: polydisperse ones). Straight
fibres are two segments of half the period; wavy ones `segments` per period (by default 8
per wavelength of the shortest mode of the waviness, below).

**The sections** (`arrangement: random`). The discs of the sections, as many as bring the
total area $\sum \pi r_i^2$ closest to $p\,A/c$ ($A$ the area of the section of the box,
$c$ the mean contour length per unit length, below), are placed in the periodic rectangle
of the section: uniform centres, the radii scaled by $s$ so that the discs fill 0.3 of it
(`START_FRACTION`), then grown by $s \leftarrow s\sqrt{1.02}$ (`GROWTH`) until $s = 1$;
at each scale the overlaps are removed by steps that push every pair closer than
$s(r_i + r_j) + g$ by $\delta$ apart by $\delta/2$ each along the line of its centres
(nearest periodic images, linked cells; each move capped to a quarter of the smallest
radius), until the largest $\delta$ is below $10^{-3}r_{min}$, and below $10^{-7}r_{min}$
at the end, where $g$ = `min_gap` plus a margin of $10^{-6}\bar r$, so that the gaps end
at least `min_gap`. This is a quasi-static Lubachevsky–Stillinger growth (the discs grow
while their overlaps relax, Lubachevsky & Stillinger 1990): the random fibre
distributions of unidirectional composites (Melro, Camanho & Pinho 2008; Vaughan &
McCarthy 2010; Yang et al. 2013), to the fractions of real composites (0.5 to 0.7) and up
to 0.8 (`RANDOM_LIMIT`, near the jamming of discs, about 0.82), where random sequential
addition jams near 0.55 (equal discs). 0.6 in 1600 steps, 0.8 in about 8700 (0.3 s for
150 fibres).

**The arrays** (`hexagonal`, `square`). The spacing of the volume fraction,
$a^2 = 2\pi\,E[r^2]\,c/(\sqrt3\,p)$ (hexagonal) or $a^2 = \pi E[r^2]\,c/p$ (square), is
stretched so that the box holds a whole number of cells, $n_u = \mathrm{round}(L_u/a)$ sites
per row and $n_v = 2\,\mathrm{round}(L_v/\sqrt3a)$ rows (an even number, the odd rows
shifted by half a spacing; square: $\mathrm{round}(L_v/a)$); its fraction is then
$n_un_v\pi E[r^2]c/A$ (the theory gives it for a periodic box), the target exactly when
the box holds whole cells. The largest fraction, of touching fibres of the largest radius
with the gap, is $\pi E[r^2]c/(\frac{\sqrt3}2(2r_{max} + g)^2)$, $\pi/(2\sqrt3) = 0.9069$
for equal radii without a gap (square: $\pi/4$). `disorder` displaces each site uniformly
in a disc of radius `disorder` times the nearest distance of two sites; the overlaps, if
any, are then removed as above.

**The waviness** (`misalignment` $\theta > 0$). Each fibre waves about the centre $x_i$ of
its section along the value there of a random field of the box,
$$x_{i,k} = x_i + W(x_i, z_k), \qquad W(x, z) = \sum_{q} a_q\cos(k_q\cdot x + \kappa_q z) +
b_q\sin(k_q\cdot x + \kappa_q z),$$
over the wave vectors $k_q = 2\pi(j_u/L_u, j_v/L_v)$ of the section and $\kappa_q =
2\pi j/P$, $j \ge 1$ (no static distortion of the sections), with Gaussian coefficients
$a_q, b_q$ (each transverse component independent) of variance
$\exp(-(|k_q|^2\ell_t^2 + \kappa_q^2\ell^2)/2)$: the spectral representation of the
stationary Gaussian field of Gaussian covariance $\exp(-|d|^2/2\ell_t^2 - \Delta z^2/2\ell^2)$
(Shinozuka & Deodatis 1991), periodized in the box, the modes of variance below $10^{-6}$
left out ($|k|^2\ell_t^2 + \kappa^2\ell^2 \le 2\ln 10^6$). $\ell$ = `waviness_length` (by
default a quarter of the length of the domain along the axis) and $\ell_t$ =
`transverse_correlation` (by default $\ell$): neighbouring fibres wave together, as the
misalignments measured in composites do (Yurgartis 1987, regions of similar angles over
many fibres), which leaves their gaps almost unchanged; $\ell_t = 0$, each fibre has a
field of the axis of its own, $W_i(z) = \sum_{j\ge1} a_{ij}\cos\kappa_jz + b_{ij}\sin
\kappa_jz$ of variances $\exp(-\kappa_j^2\ell^2/2)$, and must be moved around its
neighbours. The field is scaled by the factor that makes the RMS angle of the segments of
the realization to the axis, $\arctan(|x_{i,k+1} - x_{i,k}|/h)$, equal to $\theta$ (a root
of a monotone function); the slopes of the field being Gaussian in the plane, the tangents
of the angles follow a Rayleigh law.

**The corrections.** The overlaps of the wavy fibres are removed in space, the nodes moved
in their planes. Two segments of different fibres whose axes are closer than $r_i + r_j +
g$ by $\delta$ (Ericson's closest points of segments, nearest periodic images across and
along the axis), the segment of the fibre $j$ at most $s = \lfloor(2r_{max} + g)/h\rfloor +
1$ planes from that of $i$ (farther ones are farther apart along the axis), are pushed
apart along the transverse part $w_t$ of the line $w$ of their closest points, by
$\frac\delta2 w_t/|w|$ each, shared by the two nodes of a segment with the barycentric
weights of its closest point; the pushes are smoothed along each fibre by two passes of
the filter $(\frac14, \frac12, \frac14)$ (their sum kept: a push bends the fibre over a few
segments rather than kinking it), each move capped to $r_{min}/4$, until the largest
overlap is below $10^{-7}r_{min}$ (with the margin above). Pairs come from linked cells of
the nodes of each plane, of width $2r_{max} + g$ plus twice the largest transverse distance
of two nodes of a fibre $s + 1$ planes apart. 31 steps for 110 fibres at 0.6 and 3°
(0.3 s); 225 at 0.78 and 5°; 51 for fibres waving on their own at 0.7 and 3°.

**The volume fraction.** A fibre tilted by $\alpha$ cuts a plane normal to the axis in an
ellipse of area $\pi r^2\sec\alpha$, so that the fraction of the fibres is that of their
sections times the mean contour length per unit length of the axis,
$$c = E[\sec\alpha] = E\big[\sqrt{1 + R^2}\big], \qquad R = \tan\alpha \sim
\mathrm{Rayleigh}(\sigma), \quad E[\alpha^2] = \theta^2,$$
computed by Gauss–Laguerre quadrature (`secant_mean`): $c = 1 + \theta^2/2 +
5\theta^4/12 + O(\theta^6)$ (with $E[R^2] = s^2$, $E[R^4] = 2s^4$: $E[\alpha^2] = s^2 -
\frac43s^4$ and $c = 1 + s^2/2 - s^4/4$), 1.0014 at 3°, 1.0156 at 10°. The realized fraction
of the summary is the exact volume of the closed chains over that of the box,
$\sum_i \pi r_i^2\sum_k|t_{i,k}| - \frac23r_i^3\sum_k(2\tan\frac{d_{i,k}}2 - d_{i,k})$,
$d_{i,k}$ the turn of the joint $k$ (§23, `random_walk_fibers`; no caps: the chains are
closed). The theory gives $p$, the fibres per unit area of a section $p/(\pi E[r^2]c)$,
their length per unit volume $L_V = p/(\pi E[r^2])$ and their specific surface
$2pE[r]/E[r^2]$ (lateral, the joints left out; the same for wavy fibres, whose surface and
volume both scale with the contour length).

**Windows.** A non-periodic domain is a window of a periodic generation box enlarged by
$2r_{max} + g + 3\ell\tan\theta$ across the axis (the reach of a fibre and three
amplitudes of its waviness) and by $2\ell$ along it (so that the window does not see the
period of the waviness); the segments that reach the window are kept.

*Measured* (12 × 12 × 20, $r$ = 0.5): 110 fibres at 0.6, RMS angle 3.14° for 3° after the
corrections (largest 7.9°), 2.59° when the fibres wave on their own (they straighten, the
largest angle 15.6°), 9.83° for 10°; 1221 wavy fibres in a box of 80 diameters in 2.9 s.
*Tested* (`tests/test_long_fibres.py`): no overlap (every pair of segments within reach,
nearest periodic images, Ericson's closest points, independently of the kernels), chains
closed across the period, straight fibres along the axis, the realized fraction against
the exact volume of the chains and against the voxels (within 2·10⁻³), the RMS angle exact
before the corrections and within 3 % and 12 % after (0.3 and 0.6), the covariance of the
waviness along a fibre against $\sum_j e^{-\kappa_j^2\ell^2/2}\cos\kappa_jh$ (normalized)
and across the fibres against $e^{-d^2/2\ell_t^2}$ (within 0.04), independent fibres
uncorrelated, `secant_mean` against quadratures of its definition (10⁻⁹) and its series,
lognormal radii (Kolmogorov–Smirnov), the arrays (spacing, the 6 and 4 nearest neighbours,
the exact fraction, the largest fractions with a gap), windows, the axes x and y, the
theory, the configuration, JSON and seeds.
