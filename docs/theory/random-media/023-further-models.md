# 23. Further models

**Random laminates** (`random_laminate`; nanolayered films, Bironeau et al. 2016).
Layers of phases 1 and 0 of independent thicknesses $t$ and $s$ alternate along an axis:
an alternating renewal process. Its stationary version starts in a layer of phase 1 with
probability $p = E[t]/(E[t] + E[s])$, of length drawn from the length-biased law
$x f(x)/E[x]$, the lower face falling uniformly in it. Each layer of phase 1 is pierced
across its thickness by a Boolean model of discs of intensity
$\lambda = -\ln(1-q)/(\pi E[r^2])$ covering the fraction $q$ of its area. Then:

* volume fraction $p(1-q)$;
* specific surface $(1-q)\,(2 + E[t]\,\lambda\,2\pi E[r]) / (E[t] + E[s])$: the faces of the
  layers outside the holes, and the walls of the holes (perimeter
  $(1-q)\lambda 2\pi E[r]$ per unit area of a layer);
* without holes, the fraction of phase 1 along a segment of length $L$ has the variance
  $p(1-p)A_1/L$ for large $L$ (renewal–reward theorem), with
  $A_1 = (E[s]^2\operatorname{Var}t + E[t]^2\operatorname{Var}s) / ((E[t]+E[s])E[t]E[s])$:
  $2E[t]E[s]/(E[t]+E[s])$ for exponential thicknesses (covariance
  $p^2 + p(1-p)e^{-h/\ell}$, $1/\ell = 1/E[t] + 1/E[s]$), zero for constant ones.

The covariance does not decay in the plane of the layers: the 3D integral range is
infinite and the variance of the fraction of a cube decreases as $1/L$, not as the
inverse of its volume — a second scale of heterogeneity, as observed by Bironeau et al.
The voxel estimate of $S_V$ (13 directions) is about 7 % low for planes normal to an
axis of the grid, a known anisotropy of discrete Crofton weights.

**Dead leaves** (`dead_leaves`; Matheron 1968, Jeulin 1997). Grains fall one after the
other, each hiding what it covers; at the limit every point belongs to the last grain
covering it. The perfect simulation of Kendall & Thönnes (1999) runs the time
backwards: a point belongs to the first grain drawn that covers it. The first grain
covering $x$ or $x + h$ covers both with probability
$r(h) = K(h) / (2K(0) - K(h))$ (the $C(h)$ of Jeulin 2021, Eq. 11.9, whose $r$ is
$K(h)/K(0)$), where $K(h) = E[|A' \cap (A' + h)|]$ is the mean geometric
covariogram of the grain $A'$ ($K(0) = E[V]$; for a sphere of radius $R$,
$V(1 - \frac{3h}{4R} + \frac{h^3}{16R^3})$ for $h < 2R$). Grains of phase $i$ with
probability $p_i$ give the covariance $C_i(h) = p_i^2 + p_i(1-p_i)\,r(h)$ and the integral
range $A_3 = \int r(h)\,dh$; for spheres of radius $R$, $A_3 \approx 0.61\,V$ (tested on
images: covariance within 0.03, variance of the fraction of boxes).

*Families, spheroids, finite coverage.* Each phase may have its own law of leaves
(Jeulin's multicomponent dead leaves): with the fractions of space $q_i$ of the leaves
of the families, their leaves fall in the proportions $p_i \propto q_i/E[V_i]$. Spheroids
(semi-axes $a$, $a$, $c$ about an axis drawn from an orientation distribution) are affine
images of the ball: $K(hw) = V k(h\sqrt{(1-t^2)/a^2 + t^2/c^2})$, $t = w\cdot$axis, $k(s) =
1 - \tfrac34 s + \tfrac1{16}s^3$, averaged over the sizes (weighted by their volumes) and
over the axes. A finite coverage $c$ (the mean number of leaves falling on a point; a
Poisson number of leaves in the window) leaves the fraction $e^{-c}$ to a background
(the last cell of the labels). Going back in time, with $\kappa_i = K_i/K_i(0)$ and $c_i =
cq_i$, the leaves hitting both $x$ and $x+h$ come at the rate $a_i = c_i\kappa_i$, those
hitting $x$ only at $b_i = c_i(1-\kappa_i)$, either at $\lambda = \sum c_i(2-\kappa_i)$, $x + h$ at
$\mu = c$: the same leaf of $i$ has the probability $(a_i/\lambda)(1 - e^{-\lambda})$, a leaf of
$i$ at $x$ and another of $j$ at $x + h$ $(b_iq_j + b_jq_i)(I_1 - I_2)$, with $I_1 = (1 -
e^{-\lambda})/\lambda$ and $I_2 = (e^{-\lambda} - e^{-\mu})/(\mu - \lambda)$, a leaf of $i$ and the
background $b_iI_2$, both points uncovered $e^{-\lambda}$; as $c \to \infty$, $a_i/\lambda$ and
$(b_iq_j + b_jq_i)/\lambda$. The covariances of the phases sum these probabilities, and
their integrals the integral ranges (over 24 directions for oriented spheroids).
Measured on $96^3$ voxels: the proportion of the leaves of two families (radii 0.03
and 0.07, fractions 0.4 and 0.6) 0.0971 for 0.0979, the probability of the same leaf
within 0.02; aligned prolate spheroids along each axis within 0.0025; a coverage of
0.8: a background of $0.4450 \pm 0.0046$ over twelve realizations for $e^{-0.8} = 0.4493$,
its centred covariance within 0.01.

**Transparent dead leaves** (`transparent_dead_leaves`; Galerne & Gousseau 2012, as Jeulin
2021, §11.8, credits them). Each leaf (a
sphere) carries a value $v$ (uniform on $[0, 1]$, or Bernoulli), and a leaf falling on a
point turns the value $Z$ there into $\alpha v + (1 - \alpha) Z$: it lets $1 - \alpha$ of what
it covers show through ($\alpha = 1$: the dead leaves). At the limit $Z(x) = \sum_n \alpha(1 -
\alpha)^{n-1}v_n$, $v_1$ the last leaf fallen on $x$, so that $E[Z] = E[v]$ and $\operatorname{Var}Z =
\sigma^2\alpha/(2 - \alpha)$. Going back in time, the leaves hitting $x$ or $x + h$ hit both with the
probability $r(h)$ (above), one of them otherwise; each multiplies $E[(1 - \alpha)^{a + b}]$,
$a$ and $b$ the leaves already counted on each point, by $m = r(1 - \alpha)^2 + (1 - r)(1 -
\alpha)$, and the shared leaves give
$$\operatorname{Cov}\big(Z(x), Z(x + h)\big) = \frac{\sigma^2\alpha^2r}{1 - m} =
\frac{\sigma^2\alpha\,r}{1 + r(1 - \alpha)},$$
the correlation $r(2 - \alpha)/(1 + r(1 - \alpha))$, $r$ for opaque leaves. The leaves are
drawn backwards until the weight left to the centres of a check grid is below the
tolerance ($10^{-3}$), then a third more, the rest of the weight of a point taking the mean
value. Phase 1 is $\{Z > t\}$, of fraction $P(Z > t)$: the law of $Z$ from $10^6$ draws of its
series down to a weight of $10^{-4}$, which gives the threshold of a volume fraction to
about $10^{-3}$. Measured on $64^3$ voxels ($\alpha = 0.4$, radii 0.05): the variance within 5 %,
the covariance within 5 % of the variance, the fraction $0.4008 \pm 0.0017$ over ten
realizations for 0.4; opaque leaves give the values of the visible leaves of the dead
leaves exactly.

**Kelvin cells** (`strut_lattice`, `cell: kelvin`). The edges of the truncated
octahedra centred on a bcc lattice (the Voronoi cells of the bcc lattice; vertices at
the permutations of $(0, \pm a/4, \pm a/2)$ around each centre, edges of length
$\sqrt2 a/4$): 24 struts and 12 nodes of four struts per cubic cell of edge $a$.

**Laguerre tessellations of packings** (`laguerre`, `germs: packing`). The germs are
the centres of non-overlapping spheres placed by random sequential addition (largest
first), whose radii follow the given distribution up to a common factor filling the
packing fraction; the weights are their squared radii, so the cells contain their
spheres and follow their sizes (the correlation of the cell volumes with $r^3$ rises
from 0.74 for Poisson germs to 0.98 for a lognormal distribution, CV 0.5).

**Hard-core fibres** (`hardcore_fibers`). Spherocylinders of radius $r$ and cylinder
length $L$ (constant or random) are placed one at a time by random sequential addition
(§3): uniform centres, axes drawn from the orientation distribution, a trial rejected
when its axis comes closer than $r_i + r_j + g$ to that of a placed fibre ($g$ the gap
between their surfaces). The distance between two axes is that of the closest points of
two segments (Ericson 2005), taken to the nearest periodic image of each fibre of the
neighbouring cells of a cell list, so that the periodic box must be longer than twice the
reach $L + 2r + g$ of a fibre. The number of fibres is the one whose total volume is
closest to the target, and the fibres do not overlap: the volume fraction is exact, and

$$S_V = p\,\frac{2\pi E[r]E[L] + 4\pi E[r^2]}{\pi E[r^2]E[L] + \tfrac43\pi E[r^3]}$$

(the template `hardcore_fibers`: 0.1499 and 0.627 on $200^3$ voxels, for 0.15 and 0.630).
The excluded volume of two isotropic spherocylinders of diameter $D = 2r$,
$\tfrac{4\pi}{3}D^3 + 2\pi D^2L + \tfrac{\pi}{2}DL^2$ (Onsager 1949), grows as $L^2D$, so
that the process jams at a fraction that falls as the fibres lengthen; aligned fibres,
whose excluded volume has no $L^2$ term, pack further. Non-periodic samples are cut from
a periodic box enlarged by the reach, without wall effects. Tested: no two fibres closer
than the gap (brute force over the periodic images), the closest points of segments
against a fine sampling, the fraction on voxels.

**Curved fibres** (`curved_fibers`; worm-like chains, Kratky & Porod 1949). A fibre is a
chain of $m$ straight segments of length $\Delta s = L/m$ with round caps, so that its
joints are smooth. Each direction turns from the previous one by an angle whose cosine
$w$ has the von Mises–Fisher density $\kappa e^{\kappa w}/(2\sinh\kappa)$ on $[-1, 1]$,
about a uniform perpendicular axis; $w$ is drawn by inversion,
$w = 1 + \ln(u + (1-u)e^{-2\kappa})/\kappa$. Its mean, the Langevin function
$\coth\kappa - 1/\kappa$ (inverted by Newton's method from Cohen's 1991 approximation), is
set to $c = e^{-\Delta s/\ell_p}$, $\ell_p$ the persistence length. The turns being
symmetric about the previous direction, $E[t_{k+1} \mid t_k] = c\,t_k$: the tangents
decorrelate as $E[t_j\cdot t_{j+d}] = c^d = e^{-s/\ell_p}$ at the distance
$s = d\,\Delta s$ along the contour, and the end-to-end vector $R = \Delta s\sum_k t_k$
has

$$E[R^2] = \Delta s^2\Big(m + 2\sum_{d=1}^{m-1}(m-d)\,c^d\Big) \;\to\;
2\ell_pL - 2\ell_p^2\big(1 - e^{-L/\ell_p}\big) \quad (m \to \infty),$$

from $L^2$ for straight fibres ($\ell_p \gg L$) to $2\ell_pL$ for flexible ones. The
middles of the contours form a Poisson process of intensity $\theta$ (a Boolean model):
the length density is $L_V = \theta L$, and the volume fraction $1 - e^{-\theta V}$ with
$V = \pi r^2L + \tfrac43\pi r^3$, exact for straight fibres and a little above that of
curved ones, whose segments overlap at the bends (`volume_fraction` sets $\theta$ by this
formula). Tested: the correlations of the tangents at lags 1, 3 and 6 and $E[R^2]$ within
four standard errors (over a thousand fibres), and the fraction of straight and tortuous
fibres within 0.014 of 0.15 (the mean of six boxes, whose fraction fluctuates by about
0.011).

*Arcs, helices, fibres without overlap.*
`shape: arc` bends the fibres along circular arcs of radius of curvature
$\rho$ drawn from `curvature_radius` (a distribution), in a uniformly random plane
containing the tangent $t$ at the middle of the contour, which follows `orientation`:
$P(s) = \rho\sin(s/\rho)\,t + \rho\,(1 - \cos(s/\rho))\,u$ for the arc length $s$ from the
middle, $u \perp t$ uniform; the polyline of $m$ chords of length $2\rho\sin(L/2m\rho)$
joins points of the circle, and its end-to-end distance is the chord
$2\rho\sin(L/2\rho)$. `shape: helix` gives crimped fibres: helices of radius $a$ and pitch
$p$ about straight axes $t$ (following `orientation`), of random phase,
$P(s) = a(\cos\alpha\,u + \sin\alpha\,w) + c\,\alpha\,t$ with $c = p/2\pi$,
$\alpha = s/\sqrt{a^2 + c^2}$ and $w = t \times u$; $E[R^2] = (c\alpha_L)^2 +
(2a\sin(\alpha_L/2))^2$. `overlap: false` places the fibres one at a time by random
sequential addition, uniformly random centres (the middles of the contours) of fibres
of fixed shapes, a trial rejected when one of its segments comes closer than
$2r + $ `min_gap` to a segment of the nearest periodic image of a fibre already placed
(Ericson's closest points of segments; linked cells at least as large as the reach of
two fibres; `kernels.rsa.random_sequential_addition_polylines`); `volume_fraction` sets
the number of fibres $pV/(\pi r^2L + \frac43\pi r^3)$, a little above the fraction of the
image (the segments overlap at the joints). Tested: the radii of curvature of the arcs
(the circumradii of consecutive points, to 1e-9), their chords and $E[R^2]$; the radius,
pitch and $E[R^2]$ of the helices; no two segments of non-overlapping arcs and
worm-like chains closer than $2r +$ `min_gap` over all the pairs of nearby fibres and
their periodic images, and the fraction 0.08 within 8 %.

*Hollow fibres* (`lumen`, of `hardcore_fibers` and `curved_fibers`): the union of the
fibres minus the union of their lumens, spherocylinders of radius `λ r` on the same
axes (`Combined` with the operation `difference`: stored, voxelized, and meshed
conformingly through the combined level sets); the lumens belong to phase 0 (the
matrix or the pores). Exact without overlaps: the walls of a fibre fill
`π (1 − λ²) r² L + (4/3) π (1 − λ³) r³` of its volume (`solid_fraction` of the
theory); in the Boolean model a lumen crossing another fibre opens its wall there.
Checked: lumens on the axes, walls halfway, solid fractions within 3 % for straight
and curved fibres (`λ` = 0.6 and 0.5).

**Bending fibres packed by forces** (`random_walk_fibers`; Altendorf & Jeulin 2011,
Phys. Rev. E 83, 041804, and its application to a glass-fibre composite, ISMM 2011). Implemented:
dense systems of bending fibres without overlap, of given
distributions of orientation, length and radius. *Random walks* (as in the papers). A
fibre of radius $r$ and contour length $L$ is a chain of $m = \mathrm{round}(L/\eta r)$
segments of length $L/m$ ($\eta$ = `step`; the papers' $r/2$ is $\eta = 0.5$), whose
directions follow the multivariate von Mises–Fisher law

$$f(t_k \mid \mu, \kappa_1, t_{k-1}, \kappa_2) \propto e^{\kappa_1\,\mu\cdot t_k +
\kappa_2\,t_{k-1}\cdot t_k}, \qquad t_0 = \mu,$$

that is the von Mises–Fisher law about $\kappa_1\mu + \kappa_2t_{k-1}$ of concentration
$\kappa = |\kappa_1\mu + \kappa_2t_{k-1}|$ (drawn as for the curved fibres, the cosine by
inversion and a uniform azimuth). $\kappa_1$, the reliability to the main direction $\mu$
of the fibre, holds it to that direction; $\kappa_2$, the reliability to the previous
step, sets the smoothness of the bending. $\mu$ follows `orientation`, in the papers the
β law of Schladitz et al. (2006), of density $\beta\sin\theta/4\pi(1 + (\beta^2 -
1)\cos^2\theta)^{3/2}$ in the angle $\theta$ to the axis, uniform for β = 1, on the axis
as β → 0 and in its normal plane as β → ∞ (`{type: beta, beta, axis}`, for every fibre
model: isotropic directions whose axial component is divided by β, the angular central
Gaussian law of $\mathrm{diag}(1, 1, \beta^{-2})$). Each chain is turned (Rodrigues)
about its first node, uniform in a periodic box, so that its end-to-end vector follows
$\mu$, and the number of fibres is the one whose total volume
$\sum \pi r^2L + \frac43\pi r^3$ is closest to $pV$. *Packing* (as in the paper,
sec. II B–C; `kernels.force_biased`). At each step every node moves by the repulsions
plus $\varepsilon$ = `recovery` (0.2) times the recovery forces, the sum capped (a choice:
the paper gives no value) to a quarter of the shortest segment or radius: two segments
closer than $r_a + r_b + g$ by $\delta$ ($g$ = `min_gap`) are pushed apart by $\delta/2$
each along the line of their closest points (nearest periodic images); a segment of
length $D \ne D_0$ moves its nodes by $f_{0.05,0.10}(|\Delta D|/D_0)\,\Delta D$ along it
(springs); a joint more bent than at rest, $\alpha < \alpha_0$, moves its node towards
the chord of its neighbours by $f_{0.1,0.2}(\alpha_0 - \alpha)\,(z - z_0)$, $z$ its
distance to the chord and $z_0$ the root of $z_0^2 - (h_1 + h_2)\cot\alpha_0\,z_0 -
h_1h_2 = 0$ at which the angle is $\alpha_0$ ($h_{1,2}$ the distances of the foot to the
neighbours; open springs, which straighten the fibres but do not fold them), with the
friction ramp $f_{s,e}(x) = \frac12 - \frac12\cos(\pi\frac{x - s}{e - s})$ from 0 to 1.
The packing stops when the total force is below $0.04\,\bar r$ per fibre (the paper's
$0.002\,s$ per fibre, for its window $s = 20r$) and the largest overlap below
$0.1\,r_{min}$, the paper's condition of acceptance (an error after `max_steps`, 10 000:
the fraction is out of reach). The overlaps left are removed by steps of repulsions
alone (`end_step: repulsion`, the paper's second solution, down to $10^{-9}r_{min}$)
or by the paper's end step (`shrink`), the radius of each fibre reduced by half its
largest overlap; either way the radii end reduced by half the overlaps left, so that
$d \ge r_a + r_b + g$ for every pair. Soft-core walks (`packing: false`) form a Boolean
model, whose `volume_fraction` is that of the union, $1 - e^{-\theta\bar V}$.

*Choices.* The papers' fibres are chains of balls $r/2$ apart; ours are chains of
spherocylinders (sphere-swept polylines): smooth surfaces, longer steps if wanted, and
no overlap meaning axes at distances $d \ge r_a + r_b$ (Ericson's closest points). The
push of a segment is shared by its two nodes with the barycentric weights of its
closest point; the segments of a fibre at most $\lceil 2.5/\eta\rceil$ steps apart are
exempt (the paper's five balls, an arc length of $2.5r$); a segment stretched beyond
twice its rest length is shortened to it after a step (an unreachable fraction tears the
fibres apart, which would swell the cells of the search); the radius is one per fibre
(the papers allow it to vary along the walk); the tolerance is made scale-free; a joint
folded beyond its chord (the foot outside it) moves towards the middle of the chord; and
non-periodic samples are cut from a periodic box enlarged by half the reach
$L + 2r + g$ on every side. The volume of a chain is
$\pi r^2L + \frac43\pi r^3 - \frac23r^3\sum_j(2\tan\frac{d_j}{2} - d_j)$, $d_j$ the turn
of joint $j$ (the cylinders overlap inside a bend, the ball of the joint fills its
outside; $\approx r^3d^3/18$), from which the summary gives the realized fraction: it
departs from the target by the change of the contour lengths that the springs leave
free (the paper's 0.9 to 1.1 times the initial fraction): 0.358 for 0.35 (the template:
334 fibres of aspect ratio $(L + 2r)/2r = 11$, β = 0.5, 266 steps and 138 end steps,
about 9 s), 0.509 for 0.5 (isotropic), 0.604 and 0.641 for 0.6 and 0.65 (β = 0.1; 1334
steps, about a minute), where the paper reaches 0.72 for β = 0.1 at the aspect ratio 9
and about 0.5 at 18 to 33. Tested: the β law (Kolmogorov–Smirnov on
$P(|\cos\theta| \le c) = \beta c/\sqrt{1 + (\beta^2 - 1)c^2}$ for β = 0.2, 1, 4); the
steps (κ₁ = 4, κ₂ = 12), whose cosines to $\kappa_1\mu + \kappa_2t_{k-1}$ are uniform
once transformed by the distribution function of their law and whose azimuths are
uniform; the paper's estimator $\hat\kappa_2 = 2/\mathrm{Var}_2$ (for $\kappa_2/\kappa_1 >
2$), 105 and 305 for κ₂ = 100 and 300 (κ₁ = 10; within 8 %), and $\hat\kappa_1 =
2/\mathrm{Var}_1$, 34 and 70, above $2\kappa_1$ for walks of 40 steps, which do not
outlast their memory of $(\kappa_1 + \kappa_2)/\kappa_1$ steps (the paper's measure of κ₁
is likewise too high before packing); the mean tortuosity
(contour over end-to-end length) of the walks within 6 % of its small-angle value,
$\frac1{2m}\big(\sum_kE|\xi_k|^2 - \frac1m\sum_{j,k}E\,\xi_j\cdot\xi_k\big)$ for the
deviations $\xi_k = a\,\xi_{k-1} + \eta_k$, $a = \kappa_2/(\kappa_1 + \kappa_2)$,
$E|\eta_k|^2 = 2/(\kappa_1 + \kappa_2)$ ($T - 1$ = 0.0301, 0.0146 and 0.00619 against
0.0288, 0.0144 and 0.00613 for (κ₁, κ₂) = (10, 100), (10, 300) and (100, 100));
after packing 0.35 (79 fibres of aspect ratio 6, β = 0.5), no two segments closer than
$r_a + r_b$ to $3\cdot10^{-15}r$ (brute force over the periodic images, the five steps
of a fibre exempt), against $-2r$ for the soft-core walks, the segments 1.5 % longer on
average and 90 % of them within 9.6 % of their rest length, 99 % of the turns below
0.42 rad; the realized fraction 0.3561, its image 0.3561 on $120^3$ voxels; the chains
continued across the faces, a period apart; seeds, the end step `shrink` (radii reduced
by 1.5 %), a non-periodic sample (0.300 for 0.3).

**Fibres drawn into contact** (`random_walk_fibers` with `interaction_distance`; Keilmann,
Redenbach & Willot, Comput. Mater. Sci. 264, 114458, 2026). Implemented: the
extension of the Altendorf–Jeulin model that raises the number of contacts between the
fibres, as in the paper (sec. 3, Algorithm 1), on our chains of spherocylinders. After
the packing above, the pairs of segments of different fibres whose surfaces are closer
than $\epsilon + \delta$ ($\epsilon$ = `contact_distance`, $\delta$ =
`interaction_distance`) are the contact candidates; the shortlist (eq. 18) keeps a pair
when no candidate pair of the same two fibres that shares one of its segments is closer,
so that a segment keeps at most one pair per other fibre. The packing then runs again
with the contact forces (eqs. 20–23): a shortlisted pair farther apart than
$r_a + r_b + g + \epsilon$ by $e > 0$ is drawn together by $\omega_c f_{0,\epsilon}(e)\,e/2$
each ($\omega_c$ = `contact_weight`, the paper's 0.5; $f_{0,\epsilon}$ the friction ramp,
1 for $\epsilon = 0$) along the line of the closest points, the complement of the
repulsions, until the total force changes by less than 0.001 % over a step (the paper's
criterion; 1000 steps at most); the pairs that leave on one of their nodes a force above
$\tau\bar r$ ($\tau$ = `contact_threshold`, 0.05: the paper's 0.1 voxel for a radius of 2
voxels) are released as conflicting and the packing run once more, before the end step,
which removes the overlaps the pulls leave by repulsions alone, so that the pairs drawn
together end in contact. *Choices.* The segments instead of the balls; the stop when the
force changes by less than its relative amount (the paper says "decreases": stopping at
the first increase left the pulled pairs short of contact); a contact is a pair of fibres
of which two segments are closer than $r_a + r_b + g + \epsilon$ plus 1 % of the smallest
radius (the paper counts the connected components of the balls in contact, which merge
along our longer segments; their clots, the components holding more than two fibres, are
reported). Toll's estimate (eq. 1a; appendix D), the mean number of fibres that cross a
fibre in the Boolean model of straight fibres of the same lengths, is
$\theta\,\bar V_{ex}$ with the excluded volume of two spherocylinders of axes $l_1, l_2$
closer than $D = 2r + g + \epsilon$ (the parallelogram swept by one axis along the other,
dilated by a ball: Steiner's formula; Onsager's for $D = 2r$)

$$V_{ex} = \tfrac43\pi D^3 + \pi D^2(l_1 + l_2) + 2Dl_1l_2\,|\sin\gamma|,$$

averaged over the angle $\gamma$ between two fibres ($E|\sin\gamma| = \pi/4$ isotropic,
$2/\pi$ planar, by Monte Carlo from a fixed seed otherwise). Measured (aspect ratio
$L/2r = 10$, isotropic, 20 %, κ₁ = 10, κ₂ = 100): 4.40 contacts per fibre after the
packing, 6.44 and 7.33 after the contact packing for δ = 0.5r and r (303 and 391 pairs
shortlisted, 9 and 22 released), against Toll's 5.35; the template `contact_fibers`
(191 fibres, δ = r/2, segments of one radius) goes from 4.74 to 7.06 in 22 s, as the paper
from about 5 to 8.2 against Toll's 6.6 at the aspect ratio 30. Tested: the shortlist on a
hand-made case; at the aspect ratio 6 the contacts per fibre raised by more than 30 %,
above 1.2 times Toll's estimate, which the packing alone matches within 20 %; no two
fibres closer than $r_a + r_b - 10^{-6}$ after it; the fraction kept (0.2 within 0.01);
seeds.

**Initial placement and mixed orientation laws** (`random_walk_fibers` with
`placement_trials`, `{type: mixture}` laws; Altendorf, Jeulin & Willot, Int. J. Solids
Struct. 51, 3807, 2014). Added: what the 2014 paper, which applies the
model to a glass-fibre composite and computes its elastic and thermal responses by FFT,
uses that the model lacked. *Mixed laws.* Its fibres follow a mixture of two β laws
(eqs. 2–4): 0.393 of β = 0.114 about (−0.075, −0.006, −0.997) and 0.607 of β = 10.1 about
(−0.526, 0.849, −0.045), an orthotropic law, and its virtual materials vary the weight.
`{type: mixture, laws: [...], weights: [...]}` gives it to every fibre model: each axis
from a law drawn with the probabilities of the weights (normalized), the quadrature the
weighted union of those of the laws (the moments of this law within $10^{-3}$ of draws).
*Initial placement.* "Adding an initial placement strategy to place the fibers at
locations with minimal overlap reduces the computation time of the packing algorithm"
(sec. 2.3, after Altendorf & Jeulin's ICS 2011 paper, not in the folder: the strategy is
not described). Our choice: the fibres are placed one after another, in the order of
their draw, each at the best of `placement_trials` uniform translations, the one whose
segments overlap those of the fibres already placed the least, the sum of the depths
$r_a + r_b + g - d$ of the overlapping pairs (nearest periodic images, linked cells as
large as the reach of two segments; a trial abandoned once its sum exceeds the best, the
first without overlap taken at once; `kernels.force_biased.place`); 1 keeps uniform
positions and the draws of the earlier versions. Measured (radius 0.5, contour length
10, κ₁ = 10, κ₂ = 100, a periodic box of 20, one thread): the template (β = 0.5, 0.35)
from 266 packing steps to 53 with 10 trials and 31 with 30 (274, 51 and 33 for another
seed, 8.4 s to 3.6 and 2.8 s), the realized fraction nearer the target (0.3518 for 0.35
against 0.3583, the springs stretched less); isotropic, 0.5: 675 to 135 steps (33 to 11
s), 0.55: 975 to 259, 0.6: 1842 to 508 (102 to 36 s); β = 0.1, 0.6: 870 to 238, 0.65:
1493 to 600 (93 to 47 s), 0.7:
5104 to 1416 (343 to 130 s; realized 0.681 against 0.672). Both reach 0.7 within the
paper's 10 000 steps, but a budget of 2000 steps reaches 0.65 from uniform positions and
0.7 with the placement. The end steps change little (138 to 92 for the template). Tested: the choice of the
best trial on two straight chains (depths 0.8, 0.5 and 0 per pair of segments, the
shallower of two overlaps), the packing of the fixture of the tests from 92 to 14
steps with 20 trials, without overlap, at the fraction.

**Entangled cross-linked fibres** (`cross_linked_fibers`; Mezeix et al., J. Mater. Sci.
44, 3652, 2009, and Appl. Compos. Mater. 23, 71 and 87, 2016; Chatti et al., Comput. Mater.
Sci. 151, 14, 2018, and Int. J. Solids Struct. 184, 221, 2020; Piollet et al. 2016). Implemented:
the volume elements of the papers: carbon fibres separated by air,
sprayed with epoxy and moulded, the resin bonding some of their contacts. As in Chatti et
al., straight fibres in contact where their axes are closer than a diameter (plus
`contact_gap`), a fraction `bonded_fraction` of the contacts, drawn independently, bonded
(theirs: 1/3 to 1; all of them, the networks cross-linked at every crossing of Ban et al.
2016, Shahsavari & Picu 2015 or Bosco et al. 2017). Their fibres, 12 mm long in a 1 mm
element, cross it: `length: null` puts them on Poisson lines (§2) whose directions follow
`orientation`, non-periodic; a `length`, a Boolean model of spherocylinders (Mikado
networks), periodic or not. Their moulded fibres follow a Gaussian girdle (eq. 3), the
angle θ to the axis of compression of density $\propto \sin\theta\,e^{-(\theta -
\pi/2)^2/2\sigma^2}$ on $[0, \pi]$, σ = 0.4 rad (`{type: girdle, sigma, axis}`, for
every fibre model: normal angles truncated to $[0, \pi]$ kept with the probability
$\sin\theta$). Lines of any law of directions hitting the ball of radius ρ that contains
the box (dilated by the reach of a cross-link) number a Poisson variable of mean
$L_V\pi\rho^2$, through points uniform in the disc normal to them; for every law the
fibres fill $p = 1 - e^{-L_V\pi r^2}$. Along a fibre the other lines of direction at an
angle γ closer than $D$ to a length $\ell$ of it are those that cross the projection of
its $D$-neighbourhood, of area $2D\ell|\sin\gamma| + \pi D^2$: the contacts form along a
fibre a Poisson process of intensity

$$\nu = 2DL_V\,E|\sin\gamma|, \qquad \bar\ell_c = \frac1\nu \overset{\text{iso}}{=}
\frac{1}{\pi rL_V} \approx \frac{d}{2f},$$

Mezeix's eq. 16 at small fractions (41 µm for 7 µm carbon fibres at 8.5 %; 39.4 µm exactly,
42.2 µm in the girdle), the cross-links $1/b$ times farther, and per unit volume
$\frac12 L_V\nu$ contacts; a finite fibre has on average $\theta\bar V_{ex}$ contacts
(above). A cross-link (the papers model it by springs) is a ball of radius `link_radius`
centred between the closest points of the axes, of phase `link_phase` (2) outside the
fibres, merged with them if 1. The summary counts the axes crossing the domain, the
contacts and cross-links centred in it and their spacings, the length of axis inside it
over twice their numbers. Measured (40 samples of 200³ µm³, 7 µm fibres at 8.5 %): 0.02542
and 0.02369 contacts per µm against 0.02538 and 0.02370 (isotropic, girdle), 0.492 and
0.499 of them bonded for 1/2. Tested: the girdle law (Kolmogorov–Smirnov against its
distribution function by quadrature, σ = 0.2, 0.4, 1.5); the contacts of Poisson lines,
exactly the pairs of lines closer than $D$ (closed-form distances) whose closest points
are near the box, their number per unit length within 6 % of ν and the axes crossing the
box within 8 % of $L_VS/4$ (8 samples); finite fibres in a periodic box (girdle), their
contacts per fibre within 5 % of $\theta\bar V_{ex}$ and half of them bonded (6 samples);
the voxels of the three phases, the fibres at $1 - e^{-\theta V}$, the merged phases, seeds,
the conditions on periodicity; Mezeix's spacing within 5 %.

**Delaunay fibre networks** (`delaunay_network`; Ban, Barocas, Shephard & Picu, J. Mech.
Phys. Solids 87, 38, 2016). Implemented: the three-dimensional networks of the
paper, whose softening with the variance of the fibre stiffnesses scales with their
coordination: points drawn at random in a cube, fibres along all the edges of their
Delaunay triangulation, cross-linked at every node (its Voronoi networks are the open
foams of §30). The triangulation is periodic (`models.foam.periodic_delaunay`): the
points and their images within a margin of the box (three mean spacings, doubled until it
holds) are triangulated by Qhull, the margin accepted when the circumsphere of every
simplex at a point of the box lies in it, so that these simplices are empty of every
image, those of the periodic triangulation; each edge is kept once, from a point of the
box to an image of the other (the framework of `random_lattice`, in the metadata). The
fibres are the struts of the open foams (spherocylinders, spheres of `node_ratio` radii
at the nodes; a radius, or a fraction solved on each realization: 0.09996 for 0.1); the
points are Poisson, hard-core (random sequential addition at `regularity` jamming
distance) or Lloyd-relaxed, in space or (`dimension: 2`) in the middle plane of the domain.
Two points are joined when their Voronoi cells share a face: for Poisson points the mean
coordination is the mean number of faces of the Poisson–Voronoi cell, $2 + 48\pi^2/35 =
15.535$ (Meijering 1953), and 6 in the plane (exactly on the torus: $E = 3V$ by Euler's
formula); the mean edge of the planar Poisson–Delaunay triangulation is $32/(9\pi)
\lambda^{-1/2} = 1.1318\,\lambda^{-1/2}$ (Miles 1970), $32/(3\pi)\lambda^{1/2}$ of fibres per
unit area. Measured over eight periodic realizations: 15.532 ± 0.007 in space (1000
points), mean fibre length $1.2859 \pm 0.0007\,\lambda^{-1/3}$ (coefficient of variation
0.332; 1.2844 over 20 000 points; we know no closed form: Chiu et al. (2013, Eqs.
9.117–9.119) call $1.237\,\lambda^{-1/3}$ the mean of the typical edge, but the density they
integrate is that of the edges of the typical tetrahedron, which counts each edge once per
tetrahedron around it), in the plane 6 and $1.1332 \pm
0.0009\,\lambda^{-1/2}$ (CV 0.49); hard-core points at 0.6 of the jamming distance give
15.39 and more even fibres (CV 0.277; 0.349 in the plane). Ban et al. report a
coordination of 21.12 for their Delaunay networks and fibre lengths close to exponential;
those of Poisson–Delaunay networks are not (CV 0.33, against 1). Tested: the same edges as
the triangulation of all the 3² or 3³ images (150 points, 2-D and 3-D), the statistics
above within four standard errors, the least distance of hard-core points, the solved
fraction, the framework, JSON round trips, the planar networks, the template and the
form of the interface.

**The stiffness of fibre networks and open foams by frames of beams**
(`homogenization.networks`; Ban, Barocas, Shephard & Picu 2016; Shahsavari & Picu 2015;
Bosco, Peerlings & Geers 2017). Implemented: the moduli of the networks of these papers by the periodic frames of
Euler–Bernoulli beams of §45 (or of its Timoshenko beams, `shear_coefficient`). The
framework of a realization (the Delaunay networks above,
the open foams of §30, whose Voronoi framework `models.foam.periodic_framework` is now kept
in their metadata, and `random_lattice`) becomes a frame of beams of circular sections with
rigid joints (`SpaceFrame.from_framework`, `Frame.from_framework` in the plane: `A = πr²`,
`I = πr⁴/4`, `J = 2I`, a radius, a Young's modulus and a Poisson's ratio per fibre), whose
periodic problem gives the effective stiffness, its split into stretching, bending and
torsion and the non-affinity of the deformation (the regimes reviewed by Picu 2011;
`frame_stiffness`, `network_stiffness`;
the three models add them to their summary with `frame_stiffness: true`). Ban et al. pull
non-periodic cubes with free lateral faces (Abaqus, Timoshenko beams); the cell is periodic
here, as in the asymptotic homogenization of Bosco et al., and the Young's modulus is that
of a uniaxial stress, `1/S₁₁`. Measured over four realizations each:

* slender Delaunay networks (radius `10⁻⁴`, 1000 points in a unit cube) store all their
  energy in stretching, but do not tend to the affine estimate `C = φE_s⟨n⊗n⊗n⊗n⟩`: its
  modulus is `0.1662 φE_s` on these realizations (`φE_s/6` for isotropic directions),
  theirs `0.1364 ± 0.0004 φE_s`, 0.821 ± 0.002 of it, with the Poisson's ratio of the
  estimate, `0.253 ± 0.001` (1/4). The nodes of a disordered network of central forces
  (`Z = 15.5 > 2d`) relax away from the affine motion (non-affinity 0.082), as an
  independent computation of the truss confirms (§45); in the plane (2000 points) 0.756 ±
  0.002 of `0.334 φE_s` (`φE_s/3`), `ν = 0.374 ± 0.002` (1/3), non-affinity 0.19
  (`φ` the fibre volume per unit area). Thicker fibres add their bending: 0.86 of the
  estimate at `φ = 0.31`;
* Poisson–Voronoi open foams (200 cells) are bending-dominated: `E/(E_s φ²) = 1.27 ±
  0.02`, 1.21 and 0.79 at `φ = 1.6·10⁻⁴`, `2.5·10⁻³` and 0.04 (the stretching of the struts
  in series with their bending), 94 % of the energy in bending and 5 % in torsion; Gibson
  & Ashby's coefficient is about 1, that of Kelvin foams of circular struts 0.60 (§45):
  the short edges of the Poisson–Voronoi cells stiffen them. Their Poisson's ratio tends to
  1/2 (0.4996 at `φ = 1.6·10⁻⁴`), their bulk modulus being carried by stretching, as in
  Kelvin foams (Warren & Kraynik 1997); non-affinity 1.1.

*Networks of non-identical beams* (`softening_coefficients`, `softening`). Ban et al. draw
the axial or bending stiffness `k` of each fibre from a normal, lognormal or bimodal law of
mean `k₀` and coefficient of variation `CV`, on one geometry, and find the mean modulus
softening as `CV²` and its variance growing as `CV²`. The Young's modulus is the minimum,
over the fluctuations and the free macroscopic strains (the lateral contraction), of an
energy linear in each `k_i`, hence concave in each (their eqs. 9 and 20), and to second
order (their eqs. 22 and 25)

$$\frac{E_0 - \langle E\rangle}{E_0} = s\,CV^2,\quad s = -\frac{k_0^2}{2E_0}\sum_i
\frac{\partial^2E}{\partial k_i^2},\qquad \frac{\sigma_E^2}{E_0^2} = v\,CV^2,\quad v =
\frac{k_0^2}{E_0^2}\sum_i\Big(\frac{\partial E}{\partial k_i}\Big)^2,$$

computed exactly for a frame: with `U` the solution of the uniaxial stress and `f_i = k₀
K_i' U` the force of the mode of beam `i`, `k₀ ∂E/∂k_i = U·f_i/V` and `k₀² ∂²E/∂k_i² =
−(2/V)(f_i·K⁻¹f_i + g_i·(V C')⁻¹g_i)`, the fluctuations and the free strains relaxing (`g_iJ =
u_J·f_i`, `C'` their stiffness), one solve per beam. The replicas of `softening` use the
first-order part, of zero mean, as a control variate, which removes most of their scatter.
Ban's reference (`r = 0.02 L`, `(EI)₀/(EA)₀ = 10⁻⁴ L²`, `G = E/2.6`) on a Voronoi network of
100 cells (1340 fibres, `Z = 4`) and a Delaunay network of 150 points (1171 fibres, `Z =
15.6`; theirs 21.12), the stiffness drawn from normal laws (40 replicas per point):

* Voronoi, `EA = 10³(EA)₀`, `EI` random (their case 1, bending-dominated: 94 % of the energy
  in bending): `s = 0.458`; replicas 0.00465 ± 0.00006, 0.0188 and 0.0471 at `CV` = 0.1,
  0.2, 0.3 (`s CV²` = 0.00458, 0.0183, 0.0413); `v = 1.5·10⁻³`;
* Delaunay springs (`EI = GJ = 0`; their case 11): `s = 0.354`, replicas 0.00358 ±
  0.00006 at `CV = 0.1` (0.00354), 0.378 `CV²` for the bimodal law at `CV = 0.5`; `v =
  3.1·10⁻³`;
* the reference with a random Young's modulus: Voronoi `s = 0.594` (41 % of the energy in
  stretching), Delaunay 0.315.

Read on their Fig. 4, their Voronoi and Mikado networks (and most cases) follow `s ≈
0.45`–0.55 (`v ≈ 2.5`–`3.1·10⁻³`), their springs `s ≈ 0.34`–0.39 (`v ≈ 3.3·10⁻³`), their
Delaunay networks of axial stiffness `10⁻³(EA)₀` `s ≈ 0.11` (`v ≈ 5·10⁻⁴`): agreement for
the bending-dominated Voronoi network (0.458) and the springs (0.354 and 0.378 bimodal),
and the scatter within a factor of two (it scales as the inverse of the number of fibres,
which they do not give exactly). With the axial stiffness lowered to `10⁻³(EA)₀` and `EI`
kept, Euler–Bernoulli beams soften far less than theirs: `s = 0.11` for the Voronoi network
(their case 4: about 0.45) and 0.0075 for the Delaunay network (case 9: 0.11), the bending
stiffness holding the nodes on a nearly prescribed motion (the transverse stiffness
`12EI/l³` of the beams is then 20 times their axial stiffness `EA/l` in the Delaunay
network, 150 times in the Voronoi one; 85 % and 91 % of the energy in stretching).

*Ban's cases 4 and 9 with Timoshenko beams.* Their fibres are Timoshenko beams (linear
elements of Abaqus) of general sections, chosen to set the axial and bending stiffnesses
independently: a general section sets its area `A`, its moments `I` and `J` and the
moduli `E` and `G` apart, so that `EA = 10⁻³(EA)₀` at the same `E` and
`EI` is an area `A = 10⁻³A₀`, and its transverse shear stiffness is, unless given apart,
`kGA` of that area (`k = 1` for generalized sections; Abaqus Analysis User's Guide 2016,
§29.3.3). The paper gives neither the shear stiffness nor the mesh; we read the default.
Timoshenko beams of that shear stiffness (§45, Cowper's `κ = 0.886` for `ν = 0.3`) have
`Φ = 12EI/(κGAl²)` of median 531 in the Voronoi network and 59 in the Delaunay one: their
transverse stiffness, nearly `κGA/l`, falls to a third of their axial stiffness, and the
network is no longer held by its bending. With the area drawn at random (`EA` and `κGA`
together, the mode `area`; 40 replicas per point):

* case 4 (Voronoi): `s = 0.464` (0.462 with `k = 1`; 0.464 ± 0.004 over four
  realizations), replicas 0.00472 ± 0.00006, 0.0191 and 0.0466 at `CV` = 0.1, 0.2, 0.3
  (`s CV²` = 0.00464, 0.0186, 0.0418), `v = 1.7·10⁻³`; 46 % of the energy in stretching
  and 54 % in shear. Against about 0.45 on their Fig. 4a: settled;
* case 9 (Delaunay): `s = 0.171` (0.165 with `k = 1`; 0.175 ± 0.001 over four
  realizations, 0.170 with 400 points), replicas 0.00172 ± 0.00003, 0.00691 and 0.0157
  (`s CV²` = 0.00171, 0.00684, 0.0154), `v = 2.1·10⁻³`; 70 % in stretching, 29 % in shear.
  Against about 0.11 (0.12 read again below): the order of magnitude is recovered (the
  Euler–Bernoulli beams were 15 times too low) but a factor 1.4–1.5 remains; their
  coordination, their free faces and their coefficient of variation do not account for it
  (*Case 9, a closer look*, below): not settled.

Drawing `EA` alone at that shear stiffness gives `s = 0.26` and 0.14, and keeping the shear
stiffness of the full section `κGA₀` gives 0.112 and 0.0080, those of Euler–Bernoulli
beams: the agreement of case 4 needs a shear stiffness that falls with the area and varies
with it, as general sections give by default. Cases 1 and 11 are unchanged (`Φ` of median
`5·10⁻⁴` at `A = 10³A₀`: `s = 0.458`; springs have no transverse stiffness). The reference
sections themselves are shear-deformable on the short edges of the Voronoi network (`Φ` of
median 0.53, 16 % of the energy in shear), not in the Delaunay one (0.06). The softening
holds for every geometry, its coefficient falling with the coordination (Delaunay below
Voronoi), as they found. Tested: the derivatives against finite differences (relative
`10⁻⁵` and `2·10⁻³`), for Euler–Bernoulli and for Timoshenko beams (the four modes, `Φ` of
order 10 to 100), the replicas within 3.5 standard errors of `s CV²` and their scatter
within 35 % of `√v CV`.

*Case 9, a closer look* (`ban9` scripts of the session, not in the package). Four suspects,
measured on the realization of 150 points above (seed 1; seeds 2 and 3 alike):

* *their coordination of 21.12.* No Delaunay triangulation of Poisson points reaches it:
  the periodic one has 15.54 (Meijering), and that of the points of a cube without images
  less, its hull vertices missing neighbours (12.9, 13.4, 14.0 and 14.8 for 100, 150, 300
  and 1000 points, eight cubes each; 14.9 for the nodes a mean spacing away from the
  faces). The faces of the cube cut the periodic network 404 times (1154 fibres; a fibre
  of length `l` is cut `1.5 l/L` times on average): counting the pieces as fibres,
  `2 N_pieces/N` = 20.8, 21.3 and 20.5 for the three seeds (21.2 ± 0.4 with 120 points,
  21.6 with 100). We read their 21.12 as that count, their networks as Poisson–Delaunay
  ones cut by the cube (their springs agree with ours in `s`, 0.35–0.38 against
  0.354–0.367, and in scatter, `v = 3.1–3.2·10⁻³` against `3.2–3.4·10⁻³`, which scales as
  the inverse of the number of fibres): not the origin of the factor;
* *their free faces.* A cube cut out of the periodic network as their Fig. 1 (the fibres
  cut by the faces, the cut ends of `x = 0` and `x = L` held at `u₁ = 0` and `u₁ = d₀` and
  free otherwise, two of them held against rigid motions, the pieces cut by the lateral
  faces dangling and dropped; their eq. 1, `s` and `v` from the exact derivatives with
  prescribed displacements): `s` = 0.196, 0.196 and 0.190 against 0.178, 0.174 and 0.173 in
  the periodic cell for the three seeds (`v` = 2.5–2.7·10⁻³ against 2.1–2.3·10⁻³): the free
  faces soften more, away from theirs. (Held this way, a network of springs carries no
  load, its held pieces free to turn: their faces must hold nodes of several fibres, which
  the paper does not describe);
* *their coefficient of variation* is `σ/⟨k⟩` (their footnote 1, and their bimodal law
  `⟨k⟩ ± σ`), ours; the normal law at their largest `CV` (0.39) loses 0.5 % of its draws
  below zero;
* *their figures, read again* (Fig. 4 rendered at 400 dpi): the seven filled navy
  triangles of case 9 give `(E₀ − ⟨E⟩)/E₀CV²` = 0.106, 0.135, 0.122, 0.122, 0.193, 0.121 and
  0.128 at `CV²` from 0.006 to 0.16 (median 0.122; their dashed line 0.11–0.12, the filled
  blue circles of case 10 at 0.124–0.131) and `σ_E²/E₀²CV²` = 4.5–5.2·10⁻⁴ (one point at
  7.6·10⁻⁴), so `s ≈ 0.12`, `v ≈ 4.9·10⁻⁴`; case 4: `v ≈ 3.1–3.6·10⁻³`.

So the factor is 1.45 (0.178 against 0.122), and their scatter is 4.5 times smaller than
ours (`2.2·10⁻³`) while that of their springs, on the same geometry, is ours. No shear
stiffness of the beams gives both: with `κGA = β κGA(A)`, drawing the area gives `s` =
0.178, 0.152, 0.144, 0.145 and 0.137 for `β` = 1, 2, 4, 8 and 16 (`v` from `2.2·10⁻³` to
`1.1·10⁻³`), drawing `EA` alone 0.148, 0.097, 0.062, 0.040 and 0.027 (`v` from `1.7·10⁻³` to
`5.7·10⁻⁴`): `s = 0.12` at `β ≈ 1.5` but `v` three times theirs (and case 4 falls from
0.46 to 0.26 in that reading). Not settled: their case 9 behaves as a network whose
varied mode carries a smaller part of the energy, or with more fibres, than the spring
network of case 11; the paper gives neither its sections' shear stiffness nor the number
of its fibres.

*The frames against the continuum* (`rigid_joints`). The
Young's modulus of the frame of a realization
against that of the FFT solver of §12 on its voxel image (struts of `E_s = 1`, `ν = 0.3`,
pores void, periodic, the six unit strains; the mean over the axes of `1/S_ii`, as for the
frame): open foams of 10 cells (Lloyd-relaxed ten times, 138 struts) and a Delaunay
network of 12 points (95 fibres) in a unit cube, nodes as thick as the struts
(`node_ratio` 1), radii from 0.016 to 0.05. Convergence in the voxels (the foam of `r =
0.03`): `E` grows by 1.45 % from 64³ to 128³ voxels (3.8 to 7.7 voxels across a strut) and
by 0.02 % from 128³ to 160³; five voxels across leave it within about 0.5 %, three about
3–4 % low (the foam of `r = 0.016`: +12 % from 64³ to 96³). The ratio frame/FFT, against
the fraction of the image (`φ_frame = ΣAL/V` counts the overlaps at the nodes twice: 9 to
30 % more) and the slenderness `r/l̄`:

| framework | `φ` image | `φ_frame` | `r/l̄` | voxels across | Euler–Bernoulli | Timoshenko | Timoshenko, `a = r/3` |
|---|---|---|---|---|---|---|---|
| foam | 0.019 | 0.021 | 0.086 | 3.1 | 0.978 | 0.926 | 1.069 |
| foam | 0.062 | 0.073 | 0.161 | 9.6 | 0.909 | 0.796 | 0.998 |
| foam | 0.105 | 0.129 | 0.215 | 7.7 | 0.891 | 0.739 | 0.976 |
| foam | 0.155 | 0.202 | 0.269 | 9.6 | 0.878 | 0.691 | 0.959 |
| Delaunay | 0.123 | 0.152 | 0.053 | 5.8 | 0.934 | 0.933 | 0.971 |

(at 3 voxels across, the FFT modulus is a few per cent low: the first row overestimates
the ratios by about as much). The frames are softer than the continuum, the more so as
the struts thicken, and Timoshenko beams more than Euler–Bernoulli ones: the shear
compliance of thick struts (`Φ = 8.8 (r/l)²`, 0.07 to 0.6 here; 6 to 20 % of the energy of
the foams) is real, so that the deficit lies in the joints, where the struts of the
continuum merge over a length of the order of their radius and neither bend nor shear,
while the beams do so from node to node (the Euler–Bernoulli frames come closer by an
error that cancels the other). Rigid ends of `c` radii at each joint (`rigid_joints`, §45)
correct it: the length that matches the continuum is, for Timoshenko beams, `c` = 0.18
(0.2–0.25 once the voxels are corrected), 0.34, 0.36 and 0.37 for the foams and 0.56 for
the Delaunay network, whose fifteen fibres per node meet at smaller angles and overlap
more (Euler–Bernoulli: 0.05, 0.14, 0.14, 0.13 and 0.55); rigid ends of the node radius
(`c` = 1) overshoot by 42 to 94 % for the foams. Timoshenko beams rigid over a third of
their radius follow the continuum within 4 % for the foams from 6 to 15 % (7 % at 2 %,
about 3 % once the voxels are corrected) and 3 % for the Delaunay network: a fit, about
half the length over which the surfaces of struts at tetrahedral angles intersect
(`r/tan 54.7° = 0.71 r`), not a rule derived from the geometry of the joints.

*In the interface and on the command line* (the frames of beams
no longer reachable from the API only). The frame of a realization (`network_frame`: the
framework of its metadata, the radius of its fibres from its summary, solved for a volume
fraction, or from its model; a plane frame when the framework lies in a plane, as that of
a planar Delaunay network, whose stiffness is per unit area and `φ` the fibre volume per
unit area) is solved with every option above by `morphogen frame-stiffness FILE` (a
configuration, realized as the realization `R` of its batch run, or the geometry of a
realization) and by the tool *Stiffness of the frame of beams* of the tab Mechanics, on
the networks of the workspace: Euler–Bernoulli or Timoshenko beams (Cowper's coefficient,
or a given one), rigid ends of `c` radii at the joints (a third for Timoshenko beams, from
the comparison above), the modulus and Poisson's ratio of the fibres. Both give the Voigt
stiffness and its engineering constants; along each axis, the Young's modulus, Poisson's
ratio (the contraction along the next axis), ratio to the affine estimate, energy split
and non-affinity of a uniaxial stress (`FrameStiffness.by_axis`); their means, those of
the summaries of the models with `frame_stiffness: true` (Euler–Bernoulli beams, `E_s =
1`, `ν = 0.3`), which Generate shows in a table of their own; and, on request, the
coefficients `s` and `v` of the softening of non-identical beams along an axis (one solve
per beam and mode). A morphology without a framework is refused, plainly.

*Ban's replicas and a drawing of the frame* (the two things the
tool still lacked). The replicas of `softening` (the factor of a mode drawn independently
from beam to beam, from a normal law truncated at 10⁻³, a lognormal law or the bimodal law
1 ± CV, on the same geometry; one solve each) run, for each mode chosen and each
coefficient of variation, in the tool (the box *Softening of non-identical beams*: replicas
per CV, coefficients of variation, distribution, seed; in the thread of the tools, its
progress replica by replica) and with `morphogen frame-stiffness --softening MODE ...
--replicas N --cv CV ... --distribution LAW --replica-seed S` (`--table` writes their
table as CSV, `--figure` their figure; the JSON output keeps them under `replicas`). For
each CV, `Softening.rows` gives the plain mean of `E/E₀` and its standard error `σ/√n`, the
mean corrected by the control variate (the first-order part `Σ_i ∂E/∂k_i (k_i − k₀)`, of
zero mean, taken from each replica) and its standard error, `1 − s CV²`, the standard
deviation `σ_E/E₀`, the scatter `σ_E²/E₀²` with its standard error for normal draws,
`σ²√(2/(n − 1))` (an estimate: `E` is close to normal at small CV), and `v CV²`; the figure
(`viz.figures.softening_figure`) draws the means against CV with their error bars (filled:
corrected; open: plain) under the curve `1 − s CV²`, and the scatter against `v CV²` with
the diagonal. A replica costs a factorization of the stiffness of the fluctuations
(SuperLU): 0.05 s for Ban's Delaunay network of 1154 fibres, 1.5 s for an open foam of 200
cells (2690 beams, 8067 dofs, 1.1·10⁷ nonzeros in the factors), so that 40 replicas at
three CV take 6 s and 3 min per mode.

The drawing: `beam_forces(frame, axis)` solves the uniaxial stress `Σ = 1` along an axis
(the lateral stresses free) and gives, beam by beam, the axial force `N = EA δ/l` (`δ` the
extension of the flexible part `l`, which the rigid ends, turning about it, do not change)
and the energy of each part, `u_k·K_k u_k/2V`, which sum to `E·CE/2 = 1/2E` and split as
`FrameStiffness.split`. Tested, all to round-off (`4·10⁻¹⁶` to `4·10⁻¹⁴`): the forces of
the dense path (`axial_forces`) of a kagome and an octet lattice under random strains, the
energies summing to `1/2E` and split as `split`, the stretching energy of each beam
`N²l/2EA` with rigid ends and Timoshenko beams, and the virial of a truss, `(1/V) Σ_k N_k
d_k⊗d_k/l_k`, giving `Σ` back. `viz.figures.frame_figure` draws the beams in the
cell, each cut where it crosses a face and its pieces brought back by the periods (their
lengths summing to that of the beam), in an orthographic 3D view (in its plane for a
planar network), coloured by the axial force (a scale about zero up to the 99th
percentile of `|N|`: tension red, compression blue) or by the share of the energy of the
network in the stretching or in the bending (with the torsion and shear) of each beam (a
log scale over three decades below the largest), the strongest widest and on top; beyond
2000 pieces the beams are rasterized in the vector files (an SVG of 0.75 MB for 2690
beams, the PNG of the page 0.3 MB). The tool also gives the share of the beams that store
half the energy (50 % if it were even): under a uniaxial stress along x, 14.7 % for the
bending-dominated open foam above (36 % of its energy in stretching, a third of its struts
compressed), 9.6 % for Ban's Delaunay network (`r = 0.02 L`, 95 % in stretching), 9.8 % for
a slender one of 1000 points (7771 fibres) and 11.7 % for a planar one of 2000 points: the
energy of these networks runs along chains of a tenth of their beams, those of the foam,
whose struts bend, less concentrated.

**Rotated and graded lattices** (`strut_lattice` with `rotation` or `radius_gradient`, in
non-periodic domains). A rotated lattice is the lattice of §7 turned by the Bunge angles
of `rotation` about the centre of the domain: its struts are generated over the box that
contains the turned domain, enlarged by a cell, and turned back; its fraction is that of
the lattice. In a graded lattice, each strut takes the radius
$r(s) = r_0 + (r_1 - r_0)\,s$ at the reduced coordinate $s \in [0, 1]$ of its midpoint
along the axis of the gradient, so that the local density is $p(r(s))$, that of the
uniform lattice of this radius (§7), and the mean density is

$$\bar p = \int_0^1 p\big(r(s)\big)\,ds,$$

computed by Gauss–Legendre quadrature (6 points); the theory also gives the local
densities at both faces, $p(r_0)$ and $p(r_1)$. Measured on $160^3$ voxels of $8^3$
cells: 0.1165 for 0.1162 (cubic cells turned by (30°, 40°, 50°), $r = 0.12\,a$), 0.2728
for 0.2711 (octet cells, $r$ from $0.04\,a$ to $0.12\,a$; the first and last cells at
0.101 and 0.470, between the local densities 0.076 and 0.500 of the faces and the mean);
the template `graded_lattice` (octet, $r$ from $0.05\,a$ to $0.15\,a$, turned by 45°)
gives 0.3844 for 0.3842.
