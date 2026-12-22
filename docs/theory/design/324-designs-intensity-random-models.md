# 324. Designs of the intensity of random models: thinnings designed for their realizations (`optimization.intensity`, `models.thinned`)

**The random model.** A design of units (§323) chooses among the units of one realization,
its presences the probabilities of an independent thinning of them. Here the
probabilities come from a field, the retention $p(x)$, and the units from $N$ independent
realizations of a random model: the design is the field, and with it a random model, the
model thinned by it (`thinned`), whose realizations are drawn afresh at will. Thinning
Poisson germs of intensity $\lambda$ by $p$ keeps Poisson germs of intensity
$\lambda p(x)$ (independent thinning, Chiu et al. 2013, §5.1): a Boolean model
thinned is an inhomogeneous Boolean model, a point covered by its spheres of radius $r$
with the probability

$$P(x \in X) = 1 - \exp\left(-\lambda \int_{B(x, r)} p(y)\, dy\right),$$

and a mosaic keeps a grain in phase 1 with the probability $p(g)$ at its germ. A unit is
kept with the probability of the field at its centre: that of a sphere, the mean of the
centres and ends of a fibre or a strut (the pivot of §323), the mean of the germs of a
grain. The field is the trilinear interpolation of values $\theta_k \in [0, 1]$ at the
nodes of a periodic grid over the cell (`controls` along each axis; by default a node every
median diameter of the units, or every mean edge of the grains), $p(c) = \sum_k w_k(c)\,
\theta_k$, which repeats beyond the cell; designing it designs the intensity
$\lambda p(x)$, within that of the model thinned.

**The thresholds.** Every unit $i$ of realization $r$ draws a threshold $u_{ri}$, uniform
in $[0, 1)$, once (common random numbers, from a stream of the seed of the realization of
its own, which `thinned` draws alike), and its presence is the projection of §18 at that
threshold instead of 1/2,

$$y_{ri} = H_\beta(p(c_{ri}); u_{ri}) = \frac{\tanh(\beta u_{ri}) + \tanh(\beta (p(c_{ri}) -
u_{ri}))}{\tanh(\beta u_{ri}) + \tanh(\beta (1 - u_{ri}))}.$$

For a small $\beta$ it is close to the identity, $y = p$: the density of §323 is then the
probability that a voxel is covered by the thinned units of the realization, its mean
coverage. For a large $\beta$, $y = 1[u < p]$: unit $i$ is kept with the probability
$p(c_i)$, independently of the others, and the realization is that of the model thinned
which `thinned` draws from the same seed. The continuation of $\beta$ (doubled every 40
iterations, or when the design settles, from 1 to `projection`, 32) goes from the mean
coverage to the realizations of the model; the objective, the mean of those of the $N$
realizations, ends as a sample mean of that of the model, the sample average
approximation of stochastic programs (Shapiro, Dentcheva & Ruszczyński 2009), whose
optima tend to those of the model as $N$ grows. The derivatives follow those of §323,

$$\frac{\partial f}{\partial \theta_k} = \frac{1}{N} \sum_r \sum_i \frac{\partial f_r}{\partial
y_{ri}}\, H'_\beta(p(c_{ri}); u_{ri})\, w_k(c_{ri}),$$

checked against finite differences to $10^{-8}$ (the solver at $10^{-10}$) for $\beta$ of 1
and 6, for the objective, the mean volume and the maxima. The volume fraction bounds the
mean volume of the realizations, the maxima of conductivities (§322) every realization (a
constraint each). The realizations that train a design take the seeds of the spawn keys
$(0, r)$ of its seed, those that check it $(1, k)$: realizations that it never saw
(`IntensityDesign.validate`). All are measured as the designs of units, the units kept
whole, the voxels conducting as the cube of their coverage.

**A conductor along x.** Boolean spheres of radius 0.07 (2.2 voxels on 32³) of intensity
$\lambda = 638$ (a coverage of 0.59), thinned to a mean volume of 0.27, the field of 7
nodes along each axis (a node every two radii), for the largest $k_x$; the realizations
that trained the design and 16 that it never saw:

| Realizations $N$ | $k_x$ of those that trained it | $k_x$ of 16 others | of the bound of Wiener |
|---|---|---|---|
| 1 | 0.125 | 0.078 ± 0.010 | 0.29 |
| 2 | 0.114 | 0.079 ± 0.014 | 0.29 |
| 4 | 0.106 | 0.090 ± 0.011 | 0.33 |
| 8 | 0.102 | 0.092 ± 0.012 | 0.34 |
| 16 | 0.100 | 0.092 ± 0.015 | 0.34 |

The gap between the realizations that trained the design and the others closes as $N$ grows
(from 0.047 to 0.008), the design choosing less and less the units of its realizations and
more and more the intensity of the model, whose realizations level off at 0.092 from 8 on
(the designs converged in 63 to 158 iterations, from 38 s for one realization to 7 min for
16 on two cores). The uniform thinning of the same volume, the Boolean model of 0.27 below
its threshold of percolation (0.2895 for spheres, Rintoul & Torquato 1997), conducts 0.021
along every axis (0.077 of the bound): the model designed conducts 4.4 times more. Its
field is nearly binary (38 % of the nodes above 0.9, 57 % below 0.1), a slab of the full
intensity normal to y ($k_z$ 0.081, $k_y$ 0.0025). Why binary: a Boolean model of intensity
$\lambda'$ conducts $k(\lambda')$ at a coverage $\phi(\lambda')$, and $k/\phi$ grows with
$\lambda'$ above percolation (0.45 at the full intensity here, 0.72 at a coverage of 0.79).
A field slow against the units mixes Boolean models of intensities $\lambda p$, and their
mixture conducts at most the mean of their conductivities (the bound of Wiener, which
laminates along x attain), $k_x \le \sum_j f_j k(\lambda_j)$ with $\sum_j f_j
\phi(\lambda_j) = V$, whose largest value, $V \max k/\phi = V k_0 / \phi_0$, takes the full
intensity alone: 0.122 here (0.45 of the bound of Wiener). The design reaches three
quarters of it; the rest goes at the faces of the slab, where the field passes from 0 to 1
over a node, and to the spheres that cross them. Designing the intensity of a model does
not make its densest realizations conduct better: to go further, the model itself must
change (denser, or of other units). Denser, of a coverage of 0.8 at its full intensity (the
same spheres, a laminate bound of 0.72 of the bound of Wiener), the design on 8
realizations makes rods along x whose realizations conduct $0.149 \pm 0.013$ along x (0.55
of the bound; 0.151 for those that trained it, 99 iterations): 5.5 times the uniform
thinning (0.027), 77 % of the laminate.

**Against one realization.** The design of units of §323 on the first realization that
trained the design keeps 264 of its 653 spheres for $k_x$ = 0.142 (0.53 of the bound of
Wiener), above the laminates of the model: it keeps the spheres that touch, a choice that
depends on the others, which no independent thinning makes; moving them too, 0.237 (0.88,
587 spheres). Those are designs of one realization, which no seed draws again; the design
of intensity is a model, whose every realization conducts $0.092 \pm 0.015$. The value of
the dependence of the units kept is the step from 0.45 to 0.53; that of their places, to
0.88.

**Insulated across.** The same model for a conductor of 0.06 along x and at most 0.005
across (the maxima of §322, every one of the 8 realizations bounded), within a mean volume
of 0.27: the realizations that trained the design conduct 0.0575 to 0.0607 along x and
0.0031 to 0.0044 across, with 0.221 of the cell (the bound left unused; 190 iterations, 32
min on two cores). Of 16 others, 14 stay insulated (the other two conduct up to 0.0095
across), and they conduct 0.050 ± 0.012 along x (0.033 to 0.080): 16 % short on average,
the design for the mean of 8 realizations leaving the spread of the others as it comes,
where those that trained it agree within 4 %. No uniform thinning insulates (0.021 across
at 0.27). A design for the worst of its realizations follows.

**Made for the worst realizations.** With `risk="cvar"` a design minimizes the conditional
value at risk of the objectives of its realizations instead of their mean: the mean of the
$\lceil \alpha N \rceil$ worst (the definition of §153; $\alpha$ = 1/2 by default, $1/N$
the worst alone), whose derivatives are the mean of theirs (exact where none tie, checked
against finite differences to $10^{-8}$). It equalizes the realizations that train the
design: for the largest $k_x$ on 8 of them, they conduct 0.094 to 0.097 (0.071 to 0.116 for
the design of the mean). It does not carry to the others. On the same 64 realizations that
no design saw, compared pairwise, the designs made for the worse half of 8 or of 16
realizations conduct $0.083 \pm 0.014$ along x, against 0.089 and 0.091 for those of the
mean, and their worse half 0.072 to 0.073 against 0.080 (the difference within $[-0.010,
-0.004]$ at 95 % for either): made for the weak realizations of a sample, the field fits
their weak places, which the others do not share, the optimizer's curse of a sample whose
tail holds 4 or 8 realizations. For the conductor insulated across, the design for the
worse half meets the target along x better on the 64 others (a mean misfit of 21 % against
24 %, 20 within 10 % against 12; $-0.030 \pm 0.014$ paired), but insulates fewer of them
(49 against 54). A tail of the model rather than of a sample wants realizations drawn
afresh as the design goes, as the designs of §153 draw a new batch every iteration.

**Drawn afresh.** With `refresh` a design draws a new batch of $N$ realizations every
`refresh` iterations (the batch $b$ of the seeds of the spawn keys $(0, bN + r)$, the first
one that of the same realizations throughout), the stochastic approximation of the designs
of §153: it then meets the model through as many realizations as it has iterations times
$N$, and the field cannot fit the weak places of a few. A batch of 8 realizations on 32³
takes 2.7 s to draw (their units, coverages and weights) and 3 s to solve from the last
state of each cell, against 0.2 to 1 s for the same realizations again, so that a design
costs two to five times as much. For the largest $k_x$, on the same 64 realizations that no
design saw:

| Design (realizations) | $k_x$ | worse half | lowest |
|---|---|---|---|
| mean, the same 8 | 0.089 ± 0.012 | 0.080 | 0.066 |
| mean, the same 16 | 0.091 ± 0.013 | 0.080 | 0.064 |
| mean, 8 drawn afresh every iteration | 0.096 ± 0.012 | 0.087 | 0.070 |
| worse half, the same 8 | 0.083 ± 0.014 | 0.072 | 0.055 |
| worse half, the same 16 | 0.083 ± 0.013 | 0.073 | 0.056 |
| worse half, 8 drawn afresh every iteration | 0.088 ± 0.013 | 0.078 | 0.061 |

Drawing afresh lifts both: the design of the mean by $0.0069 \pm 0.0010$ along x over the
same 8 realizations and $0.0052 \pm 0.0012$ over the same 16 (paired), its worse half from
0.080 to 0.087 (190 iterations, 20 min on two cores), and the design of the worse half by
0.005. The design of the mean stays the better one for the worse half too ($0.009$ above,
within $[0.006, 0.012]$ at 95 %): for the largest $k_x$, whose weak realizations are those
of the model at the full intensity in the slab, which no field mends, the mean of many
realizations is the measure to design for. For the conductor insulated across (8
realizations a batch, 300 iterations, 70 min on two cores, not settled), on the same 64:

| Design (realizations) | $k_x$ | misfit along x | worse half of it | within 10 % | insulated |
|---|---|---|---|---|---|
| mean, the same 8 | 0.047 ± 0.011 | 24 % | 36 % | 12 | 54 |
| worse half, the same 8 | 0.049 ± 0.010 | 21 % | 33 % | 20 | 49 |
| mean, drawn afresh | 0.055 ± 0.011 | 16 % | 25 % | 23 | 55 |
| worse half, drawn afresh | 0.054 ± 0.012 | 18 % | 29 % | 25 | 61 |

Drawing afresh brings the realizations of the design of the mean to the target along x
(their misfit $0.085 \pm 0.014$ lower, paired), insulated as often; those of the design of
the worse half come closer too ($0.035 \pm 0.019$) and are insulated more often (61 against
49, $p$ = 0.008 by McNemar's test on the pairs). Drawn afresh, the two measures meet the
target alike ($0.020 \pm 0.020$ apart), and the worse half insulates 61 realizations
against 55 for the mean, a lead that 64 realizations do not settle ($p$ = 0.15). The
realizations drawn afresh are what carries a design of intensity to its model; the
measure, the mean or the worse half, then weighs the objective against the constraints.
