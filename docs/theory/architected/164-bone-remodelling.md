# 164. Bone remodelling: packets of bone exchanged at the surface under a mechanical stimulus (`bone_remodelling`)

*The process.* Bone is renewed through life by its remodelling: osteoclasts resorb packets
of bone at its surface and osteoblasts deposit new ones, in trabecular bone half-cylindrical
trenches on the surface of the trabeculae (hemi-osteonal remodelling); the new bone is not
mineralized at first, so that a trabecula is a patchwork of packets of different ages and
mineral contents (Hartmann et al. 2011). The renewal is controlled mechanically: the
osteocytes in the bone sense its loading and signal to the cells at its surface (Hartmann et
al. 2011; Fratzl & Weinkamer 2007, section 6.2). Resorption takes about 2 weeks and formation
more than 4 months (Eriksen 1986, as cited by Hartmann et al. 2011); about 25 % of trabecular
bone is renewed each year (Fratzl & Weinkamer 2007), and the turnover, the time to remodel
once the volume of the bone, is about 4 years in a healthy adult (Eriksen 1986, as cited by
Dunlop et al. 2009 and Hartmann et al. 2011). Frost's mechanostat sets thresholds of local
strain, about 0.15 to 0.3 % for deposition and 0.01 to 0.03 % for resorption (Frost 1987, as
cited by Fratzl & Weinkamer 2007).

*The model.* The lattice model of Weinkamer et al. (2004), Dunlop et al. (2009) and Hartmann
et al. (2011): cubic cells (17 µm in the articles, the scale set by the thickness of the
trabeculae, 125 µm at 30 years), each bone or marrow. A step visits the sites of the interface:
a bone cell with a marrow neighbour among its $z$ face neighbours ($z = 6$ in space, 4 in a
plane lattice) is resorbed with the probability $p_\mathrm{res}$, a marrow cell with $n \ge 1$
bone neighbours becomes bone with the probability $p_\mathrm{dep}(s)$, $s$ the stimulus that
reaches it. All the sites of a step are drawn from the state at its start (a synchronous
sweep). The local stimulus $\ell$ of a bone cell is its volume change $|\mathrm{tr}\,
\varepsilon|$ (Dunlop et al. 2009; Hartmann et al. 2011) or, by default, the equivalent strain
$\sqrt{2W/E}$ of its strain energy density $W$ (Ruimerman et al. 2005, as cited by Hartmann et
al. 2011); zero in the marrow. The articles estimate the strains by a painting algorithm, a
hundred times faster than finite elements: a loaded trabecula takes a strain along the load
inversely proportional to its cross-section, and these strains, summed over the three
directions of the load, are the volume changes of its cells (Dunlop et al. 2009). For a
trabecula loaded along its axis, $\sqrt{2W/E}$ is that strain; $|\mathrm{tr}\,\varepsilon|$ is
$1 - 2\nu$ times it. The stimuli of the bone neighbours of a site add up by one of the rules
of Hartmann et al. (2011): `sum` (the rule of Dunlop et al. 2009), `total` (the sum over $z$),
`mean` (over the $n$ bone neighbours) or `maximum`. The rules of Dunlop et al. (2009, Table 1),
$s$ in microstrain:

| rule | $p_\mathrm{res}$ | $p_\mathrm{dep}(s)$ | constants |
|---|---|---|---|
| `linear` | constant | $\beta s$ | $\beta = 10^{-5}$ |
| `step` | constant | $0$ below $\varepsilon_c$, $\alpha$ above | $\alpha = 0.1$, $\varepsilon_c = 2000$ |
| `frost` | constant | $\beta s$ below $\varepsilon_c$, $\beta\varepsilon_c$ up to $\varepsilon_c + \Delta\varepsilon$, $\beta(s - \Delta\varepsilon)$ beyond | $\beta = 10^{-5}$, $\varepsilon_c = 870$, $\Delta\varepsilon = 500$ |
| `linear2` | $\alpha - \beta s$ | $\gamma + \beta s$ | $\alpha = 0.015$, $\gamma = 0.005$, $\beta = 5\cdot10^{-6}$ |

with $p_\mathrm{res} = 0.01$ for the first three (the load scan of Dunlop et al. 2009, Fig. 5a),
the probabilities clipped to $[0, 1]$. `random` is the control of Hartmann et al. (2011,
Fig. 8a): every bone cell, inside the bone as at its surface, is renewed in place with the
probability $p_\mathrm{res}$, the structure unchanged. The start is a dense block whose cells
are bone with the probability 0.95 (Dunlop et al. 2009; Hartmann et al. 2011), a column of
diameter $D_0$ along the load (170 to 1530 µm in Hartmann et al. 2011), or the phase 1 of any
model. A periodic domain is computed on its own lattice; a window, on the periodic lattice of
the domain enlarged on each side by a quarter of its longest row of cells (at most 32): the
elastic fields reach far, the window is that of a larger sample.

*Mechanics.* The strains are those of linear elasticity, computed by the FFT solver of
morphoGen (§12: trilinear voxels, conjugate gradients preconditioned in Fourier space) on the
periodic image of the lattice, bone of $E = 15$ GPa (Dunlop et al. 2009; Hartmann et al. 2011)
and $\nu = 0.3$ (not given in the articles), the marrow, empty in the articles, a compliant
phase $r = 10^{-3}$ times as stiff with the same Poisson ratio, under a macroscopic stress
$\Sigma$: by default 1.7 MPa of compression along the spine, 2000 N on about 1200 mm² of a
vertebra during physical activity (Dunlop et al. 2009), without the lateral loads that the
bulging of the vertebra adds in the articles. The stress is prescribed by condensation: one
solve per unit strain gives the stiffness $C$ of the structure and the macroscopic strain
$C^{-1}\Sigma$ (six unit strains in space; in a plane lattice four, the anti-plane shears
uncoupled). At the next steps one solve: the macroscopic strain of the previous step, plus
$C^{-1}$ times the stress it then missed when more than 0.5 % of the load, scaled to the load
by least squares; the condensation again when the stress misses the load by more than 10 %,
and every 100 steps. Each solve starts from the fields of the previous one, and stops when its
residual is below $10^{-3}$ times the right-hand side, or a quarter of the norm of the forces of
the cells without their cancellation (the right-hand sides of heterogeneous structures are 0.26
to 0.7 of it, a nearly uniform field needs no more). On a remodelled plane structure the local
stimulus is then within 0.5 % of that of a converged solve (4.5·10⁻⁴ on average); with the
probabilities of the tests (ten times those of the articles) the stress of a step misses the
load, in its lateral components, by at most 7 % in the plane and 1.4 % in space. A step of
48 × 48 cells takes about 8 ms when the fields are uniform, 50 ms otherwise; of 20³ cells,
about 50 ms; of 32³, 0.15 s solving every second step (`solve_every` > 1 solves every few
steps, the new bone without stimulus until then).

*Closed forms.* Hartmann et al. (2011, Eq. 1 to 3): the stimulus of a column of cross-section
$A$ loaded along its axis is $K/A$; the linear rule deposits with $p_\mathrm{dep} = \beta K/A$
and

$$\frac{dA}{dt} = \beta\frac{K}{A}S_\mathrm{dep} - p_\mathrm{res}S_\mathrm{res}, \qquad
A_\mathrm{ss} = \frac{\beta}{p_\mathrm{res}}\frac{S_\mathrm{dep}}{S_\mathrm{res}}K,$$

linear in $1/A$, the steady state independent of the start ($S_\mathrm{dep}$, $S_\mathrm{res}$:
the surfaces available to deposition and resorption; about 12 % of the volume for their
columns with the total stimulus, Fig. 3). Here, per step and given the state, exactly
$E[\Delta A] = \sum_i p_\mathrm{dep}(s_i) - p_\mathrm{res}S_\mathrm{res}$, $S_\mathrm{res}$ the
bone cells of the surface: when the local stimulus $\ell$ of the bone is uniform, $s_i = n_i
\ell$ (sum), $n_i\ell/z$ (total) or $\ell$ (mean, maximum), so that $\sum_i p_\mathrm{dep}(s_i)
= \beta\ell S_\mathrm{dep}$ with $S_\mathrm{dep}$ the faces $F$ between bone and marrow, $F/z$,
or the marrow cells of the surface $M$. A plane lattice loaded along its extrusion is such a
case: every cell of bone is a prism that carries the load, and with the Poisson ratio of the
marrow that of the bone the fields are uniform, $\varepsilon_{11} = \varepsilon_{22} =
-\nu\varepsilon_{33}$ in both phases and

$$\ell = \frac{|\Sigma_{33}|}{E\,(\varphi + r(1 - \varphi))} \;(\text{energy}),\qquad
\varphi_\mathrm{ss} = \frac{X - r}{1 - r},\quad X = \frac{\beta}{p_\mathrm{res}}
\frac{S_\mathrm{dep}}{S_\mathrm{res}}\frac{|\Sigma_{33}|}{E}$$

($1 - 2\nu$ times $\ell$ and $X$ for the volume change), Eq. 3 with $K = |\Sigma_{33}|/E$ per
unit volume fraction and the share of the marrow. `theory()` gives $K$ (`strain_constant`) and
$\varphi_\mathrm{ss}$ for flat surfaces, $S_\mathrm{dep} = S_\mathrm{res}$ (`steady_fraction`;
$F/z$ for the total stimulus), and the stimulus of the balance, where a site is as likely to
gain bone as a bone site to lose it: $p_\mathrm{res}/\beta$ (linear; frost below its lazy
zone, beyond it plus $\Delta\varepsilon$), $\varepsilon_c$ (step), $(\alpha - \gamma)/(2\beta)$
(linear 2): 1000, 1500, 2000 and 1000 microstrain with the constants of the table.

*Time and ages.* A step lasts $\Delta t$, by default the turnover $T$ times the fraction of the
bone resorbed at a step, averaged over the second half of the run, so that the bone resorbed in
a turnover is its volume: the conversion of Hartmann et al. (2011). A cell deposited during the
step $k$ of $N$ is $(N - k + u)\Delta t$ old, $u$ uniform in $(0, 1)$ (a stream of random
numbers of its own); the bone of the start, $N\Delta t$. Renewed at random with the
probability $q$ at each step, the bone has the ages $(m + u)\Delta t$, $m$ geometric of
parameter $q$, and $\Delta t = qT$: the exponential law of mean $T(1 - q/2)$, $P(a > t) \simeq
e^{-t/T}$, which Hartmann et al. (2011, Fig. 8a) compare with remodelling at the surface only,
where the old bone in the cores of the trabeculae is harder for osteoclasts to reach.

*Mineral content.* A new packet reaches more than half of its final mineral content in about
10 days, then mineralizes slowly over years (Fratzl & Weinkamer 2007, section 6.2). Hartmann
et al. (2011) convert the ages with the law of Ruffoni et al. (2007), which their article does
not write, derived from the bone mineralization density distribution (BMDD) of healthy adults
with a resorption independent of the mineral content, that is exponential ages. Here the law,
its form and its constants chosen, has a fast primary phase and a secondary one logarithmic in
the age:

$$c(a) = c_p\,(1 - e^{-a/\tau_p}) + k\ln(1 + a/\tau_s),$$

$c_p = 17.5$ wt% Ca, $\tau_p = 3$ days, $k = 1.23$ wt% Ca, $\tau_s = 16.5$ days: 17.45 wt% Ca
after 10 days, two thirds of the 25.85 wt% Ca at 40 years. For ages exponential of mean $T$,
$w = (\tau_s + a)/T$ is exponential from $\rho = \tau_s/T$, and without the primary phase (the
bone younger than two weeks, 1 % of it) $c = c_p + k\ln(w/\rho)$, so that

$$p(c) = \frac{w}{k}\,e^{\rho - w},\qquad w = \rho\,e^{(c - c_p)/k},\qquad
F(c) = 1 - e^{\rho - w}:$$

a peak at $w = 1$, $c^* = c_p + k\ln(T/\tau_s)$; half its height at $w e^{-w} = e^{-1}/2$,
$w = 0.2319$ and $2.6783$, a width $k\ln(2.6783/0.2319) = 2.446\,k$; a mean $c_p + k\,e^{\rho}
E_1(\rho)$ ($E[\ln(1 + a/\tau_s)] = e^\rho E_1(\rho)$, $E_1$ the exponential integral); its
tail longer on the side of young bone. $k$ and $\tau_s$ make it, for $T = 4$ years, the
reference BMDD of healthy adults: a peak at 23.0 wt% Ca, 3.0 wt% Ca wide at half maximum
(Hartmann et al. 2011, Fig. 8b, from Roschger et al. 2003, read from the figure); its mean is
22.37 wt% Ca. A faster turnover moves the peak down by $k\ln 2 = 0.85$ wt% Ca when it halves.

*Checks* (`tests/test_bone_remodelling.py`; the probabilities ten times those of the articles,
$p_\mathrm{res} = 0.1$, $\beta = 10^{-4}$: the same balance in ten times fewer steps; 30 s, and
56 s for the test in space, marked slow).
Bone renewed at random (a plane lattice of 128 × 128 cells, $q = 0.02$, 800 steps, 15,549
bone cells): a step of $0.0199\,T$; ages of mean $0.994\,T$ and standard deviation $0.976\,T$,
0.370, 0.134 and 0.048 of the bone older than 1, 2 and 3 turnovers ($e^{-k}$: 0.368, 0.135,
0.050; within four standard errors); the BMDD within 0.016 wt% Ca of the closed form at its 5,
25, 50, 75 and 95 % quantiles, its density between 21 and 24.5 wt% Ca within 6.2 %.
Prisms along the load (48 × 48 cells, 3 MPa, 400 steps, the steady state from the 200th):
from a thin column (12 cells across, 5 % of the volume), a thick one (40 cells, 55 %) and a
dense block (95 %), 0.408, 0.412 and 0.407 (within 1.2 %; 0.3 to 1.9 % over four seeds), each
within 1.0, 2.2 and 0.7 % of its closed form (2.2 % at most over four seeds) with
$S_\mathrm{dep}/S_\mathrm{res} = 2.02$; the stimulus of the bone at every step that of the
closed form within $8\cdot10^{-5}$. Eq. 2: the change of the bone area per bone cell of the
surface at a step, regressed on $(S_\mathrm{dep}/S_\mathrm{res})/A$ over the three runs (least
squares weighted by the binomial noise, the steps whose probabilities would exceed one left
out), has the slope $\beta K N$ within 0.02 % and the intercept $-p_\mathrm{res}$ within 0.5 %
(within 8 % over four seeds: the few steps of the transients set the slope; tested to 10 %),
its zero the steady state within 0.01 % (2 % at most; tested to 3 %). Under 0.8, 1 and 1.2
times the load: 0.344, 0.407 and 0.464, a straight line (its middle point within 0.7 %; 0.8 %
at most over four seeds), 7.4 % more bone for 10 % more load (7.2 to 7.6 % over four seeds),
the surface less rough under more load ($S_\mathrm{dep}/S_\mathrm{res}$ 2.15, 2.02, 1.93), each
at its closed form within 1 %; tested within 0.12 of 0.8, the 8 % of Dunlop et al. (2009,
Fig. 5a; 0.74 to 0.87 between 2000 and 4000 N, read from the figure).
A plane lattice loaded in its plane (40 × 40 cells, 3 MPa along $y$, 400 steps, 60.6 years):
the bone forms a band along the load, BV/TV 0.22; the fabric tensor (mean intercept lengths)
of the structure smoothed over a cell has its main axis along the load ($|\cos|$ 1.000; 0.998
at least over four seeds), its MIL 3.4 times the other (2.3 at least), that of the cells
themselves 1.02 to 1.44; 20 % of the bone older than three turnovers, 3.9 times the
exponential (3.9 to 6.7 over four seeds), a mean age of 7.4 years, the median 1.5 years at
the surface and 6.3 years in the core; 8.0 % of the bone above 25 wt% Ca (8 to 24 %), against
0.5 % for bone renewed at random.
In space (20³ cells, 0.96, 1.2 and 1.44 MPa along $z$, 400 steps, about 150 years, slow): the
fabric of the structure smoothed over a cell has its main axis along $z$ ($|\cos|$ 0.99 to 1),
a degree of anisotropy of 0.67 to 0.71 (0.06 to 0.15 for the cells); BV/TV 0.179, 0.207 and
0.265, an elasticity of 1.04 (tested within 0.4 of 1: the box holds a few trabeculae whose
number jumps from a load to another).
The configurations and the realizations (cells, ages, calcium contents, history) make round
trips through JSON, periodic or not, the same seed giving the same realization; the history
balances the cells deposited and resorbed at every step; `evolution` ends on the realization.

*The articles.* Reproduced: a steady volume fraction independent of the start, at the value of
Eq. 3 with the surfaces measured (Hartmann et al. 2011, Fig. 3); a rate of change linear in
$1/A$ whose zero is the steady state (Fig. 6, Eq. 2); a volume fraction linear in the load,
7.4 % for 10 % (8 %, Dunlop et al. 2009, Fig. 5a); trabeculae along the load (Dunlop et al.
2009, Fig. 2; Hartmann et al. 2011, Fig. 7); exponential ages when the bone is renewed at
random, more old bone than that when it is remodelled at its surface, and a longer tail of
highly mineralized bone (Hartmann et al. 2011, Fig. 8); the coarsening of the network, BS/TV
falling from 79 to 44 mm⁻¹ between 8 and 76 years in the template (fewer, thicker trabeculae,
Dunlop et al. 2009, Table 2; their rates not compared), its trabeculae 0.11 mm thick after 76
years on the voxels smoothed over a cell (125 µm at 30 years in the articles, which set the
size of the cells with it). Not reproduced:

* the volume fraction itself. At steady state the surface of the bone is rough: about two faces
  with the marrow per bone cell of the surface in the plane, 2.4 to 2.7 in space, where
  Hartmann et al. (2011) find $S_\mathrm{dep}/S_\mathrm{res}$ close to 1. With the constants of
  Dunlop et al. (2009, Table 1) under 1.7 MPa, flat surfaces would give 11 % (`steady_fraction`;
  15 % in their networks, 12 % for the columns of Hartmann et al. 2011), the realizations 31 %
  after 76 years in the template, still falling slowly. The sum stimulus favours the sites with
  several bone neighbours: once the stimulus of a flat surface balances resorption, the bone
  still grows at its concave sites, and the surface settles rough, at a stimulus 2 to 2.7
  times lower than the balance;
* compact columns. The columns of Hartmann et al. (2011, Fig. 4) stay compact; in a plane
  lattice loaded along its extrusion every cell of bone is a prism that carries the load
  wherever it lies, and the column breaks into a sponge of prisms (whose volume fraction
  follows the closed form all the same); a column in space (20 × 20 × 12 cells, 3 MPa) does
  the same, at 53 % of the volume;
* the peak of the BMDD. Remodelled at the surface, the bone of Hartmann et al. (2011, Fig. 8b)
  peaks lower than the reference (22.2 to 22.6 wt% Ca against 23.0); here the band of the
  plane test has more old bone and a mean content above that of the random renewal (22.9 to
  23.2 wt% Ca against 22.37), and in space the trabeculae, a few cells thick and rough, are
  remodelled through: ages close to exponential (4.2 to 5.0 % of the bone older than three
  turnovers, $e^{-3} = 5.0$ %), a BMDD close to that of the random renewal;
* the law of mineralization, which is not written in the articles: its form and constants are
  chosen here, calibrated on the reference BMDD; the mean content of the random renewal (22.37
  wt% Ca) then follows from them.

*Limits.* A uniaxial stress without the lateral loads of the vertebra of the articles keeps
few horizontal trabeculae; no cortical shell; isotropic, homogeneous bone (the mineral content
does not grade its stiffness); a synchronous sweep where the articles pick the sites one by one;
boxes of a few trabeculae in the tests, a few millimetres needing $10^6$ to $10^7$ cells and
hours of computation.
