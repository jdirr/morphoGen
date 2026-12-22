# 206. Behaviours assembled from elementary bricks, and their identification (`behaviours`)

The constitutive laws of metals, polymers and composites are put together from a few
kinds of pieces (Lemaitre & Chaboche 1990; Besson et al. 2010): an elasticity, inelastic
mechanisms that each flow when their criterion reaches their size, hardening terms that
change that size (isotropic) or move its centre (kinematic), flow rules, and the springs
and dashpots of linear viscoelasticity. `morphogen.behaviours` assembles such bricks
freely, integrates every assembly by the same compiled kernels, and identifies the
parameters, and the bricks themselves, on tests.

**The assembly.** A behaviour is a sum of branches side by side, which all see the total
strain $\varepsilon$ and whose stresses add. A branch is a *chain*, an elasticity in series
with mechanisms $I$ and Kelvin units $k$,

$$\varepsilon = \varepsilon_e + \sum_I \varepsilon_p^I + \sum_k \varepsilon_v^k +
\alpha\,\Delta T\, \mathbf{1}, \qquad \sigma = \mathbb{C} : \varepsilon_e,$$

or a *dashpot*, $\sigma = \boldsymbol{\eta} : \dot\varepsilon$, deviatoric by default (a
shear viscosity $\eta/3$ and no bulk one, so that $\sigma_{11} = \eta\,\dot\varepsilon_{11}$
in an incompressible uniaxial flow) or isotropic of Poisson's ratio $\nu$ (shear and bulk
viscosities $\eta/2(1+\nu)$ and $\eta/3(1-2\nu)$). The elasticity is isotropic (by Young's
modulus and Poisson's ratio, or by the shear and bulk moduli $G$ and $K$, either of which
may be zero: a spring of the deviator, or of the volume, alone), cubic or any $6 \times 6$
stiffness.

**A mechanism.** Its criterion is a function of $\sigma - X_I$, $X_I = \sum_j X_{Ij}$ the
sum of its backstresses: von Mises' $J(\sigma - X) = \sqrt{\tfrac32\, s : s}$ ($s$ the
deviator of $\sigma - X$), Hill's $\sqrt{\tfrac32\, s : M : s}$ ($M$ diagonal, the
coefficients $h_{11} \dots h_{31}$) or that of Drucker & Prager (1952),
$J(\sigma - X) + \alpha\, \mathrm{tr}\,\sigma$. Its overstress is

$$f_I = J(\sigma - X_I) - R_{0I} - R_I(p_I),$$

$p_I$ its cumulated inelastic strain and $R_I = \sum_j R_{Ij}(p_I)$ its isotropic
hardening: linear $Hp$, saturating $Q(1 - e^{-bp})$ (Voce 1948; softening for $Q < 0$),
Swift's $K((e_0 + p)^n - e_0^n)$, or a table of points joined by straight lines and
constant after the last one (the hardening measured, not extrapolated). The
inelastic strain follows the normal to the criterion, $\dot\varepsilon_p^I = \dot p_I\,
n_I$, $n_I = \partial f_I/\partial\sigma$ (for Drucker and Prager, the normal of the
dilatancy given, by default that of the criterion), and the rate $\dot p_I$ is given by
the flow: rate-independent plasticity keeps $f_I = 0$ while the mechanism flows (the
consistency condition), the viscous flows give $\dot p_I = \phi(\langle f_I\rangle)$:
Norton's $(f/K)^n$, Garofalo's (1963) $\dot\varepsilon_0 \sinh((f/K)^q)^n$, two Norton
flows side by side, Lemaitre and Chaboche's $(f/K)^n \exp(\alpha (f/K)^{n+1})$, the same
with a drag stress that hardens, $K(p) = K_0 + Q(1 - e^{-bp})$ (Lemaitre & Chaboche
1990; solved for $f$ by Newton's method), and a creep that hardens with the strain, $(f/K)^n (p +
v_0)^m$. A backstress evolves by

$$\dot X = \tfrac23 C\, \dot\varepsilon_p - D\, \Gamma(X)\, \dot p - C\,\Big(\frac{J(X)}{M}
\Big)^m \frac{X}{J(X)},$$

with $\Gamma(X) = 0$ for Prager (1956), $X$ for Armstrong & Frederick (1966), whose
backstress saturates at $C/D$ in a monotonic tension, $\varphi(p) X$, $\varphi =
\varphi_\infty + (1 - \varphi_\infty)e^{-\omega p}$, for a dynamic recovery that changes
with the cumulated strain (the cyclic hardening or softening of the backstress, Chaboche
1989), $(J(X)D/C)^{m} X$ for the dynamic recovery after Ohno &
Wang (1993), which grows with the size of the backstress and lowers the ratcheting, and
$\eta X + (1 - \eta)\tfrac23 (X : n)\, n$ for Burlet & Cailletaud (1986), a recovery along
the normal; the last term, when $M > 0$, is the static recovery of Chaboche (1989)
written on the backstrain $\alpha = \tfrac32 X / C$, which recovers at the rate $\tfrac32
\langle J(X)/M\rangle^m X / J(X)$ (his $\beta J(X)^{m-1} X$ with $\beta = C/M^m$: $M$ is a
stress whatever $C$).

**A Kelvin unit.** A spring of modulus $E$ and a dashpot of viscosity $\eta$ side by side,
in series in a chain: $\eta\, \dot\varepsilon_v = S\sigma - E\,\varepsilon_v$, $S$ the
compliance of a unit modulus and of a Poisson's ratio $\nu_k$ (0.5 by default: a
deviatoric delayed strain, $\eta\,\dot\varepsilon_{v,11} = \sigma_{11} - E\varepsilon_{v,11}$
in a uniaxial stress). With $E = 0$ it is a dashpot in series, the linear flow of Maxwell's
model.

**Prony series.** A linear viscoelastic behaviour of chains of isotropic elasticities and
Kelvin units side by side has the relaxation functions $G(t) = G_\infty + \sum_i G_i
e^{-t/\tau_i}$ in shear and $K(t) = K_\infty + \sum_j K_j e^{-t/\tau_j}$ in bulk, computed
exactly (`rheology.prony`; Park & Schapery 1999 for such interconversions). In the
variable $p$ of Laplace, a chain of modulus $M_e$ (its shear or bulk modulus) in series
with units $(M_k, \eta_k)$ (a Kelvin unit of Poisson's ratio $\nu$: in shear $E/2(1+\nu)$
and $\eta/2(1+\nu)$, in bulk $E/3(1-2\nu)$ and $\eta/3(1-2\nu)$, rigid for $\nu = 1/2$) has
the compliance $C(p) = 1/M_e + \sum_k 1/(M_k + \eta_k p)$, which falls from $+\infty$ to
$-\infty$ between two consecutive poles $-M_k/\eta_k$ (units of the same time merged): one
zero $p_i$ lies below the first pole and one between each two, found by Brent's method. The
modulus $1/C$ has the poles $p_i$: $\tau_i = -1/p_i$, $M_i = -\tau_i / C'(p_i)$, and $M_\infty
= 1/C(0)$ (zero with a dashpot in series). The chains side by side add their terms. The
series is the generalized Maxwell model of bricks: a branch of $(G_\infty, K_\infty)$, and
per term a spring of the deviator alone (or of the volume) in series with a Kelvin unit of
zero modulus, of viscosity $3G_i\tau_i$ and Poisson's ratio 1/2 (or $3K_j\tau_j$ and 0): its
relaxation time is $\tau_i$.

**Integration.** The step of a chain is integrated by the implicit Euler method on the
increments $y = (\Delta\varepsilon_e, \Delta p_I, \Delta X_{Ij}, \Delta\varepsilon_v^k)$
(Besson et al. 2010, chapter 6): the residuals are the split of the increment of strain,
the condition $f_I - \phi^{-1}(\Delta p_I/\Delta t) = 0$ of each active mechanism
($\phi^{-1} = 0$ when rate-independent; $\Delta p_I = 0$ for the others), and the implicit
evolutions of the backstresses and of the Kelvin strains. Newton's method solves them with
the exact Jacobian of the residuals computed by the complex step, $\partial R/\partial y_j
= \mathrm{Im}\, R(y + \mathrm{i} h e_j)/h$ (Squire & Trapp 1998; Tanaka et al. 2014 for
constitutive updates), so that each brick only writes its equations, for complex numbers.
The active mechanisms are those that the elastic trial exceeds, corrected until each
active one has a positive increment and no inactive one is exceeded (the active set of
multisurface plasticity; Simo & Hughes 1998). The consistent tangent is $\mathrm d\sigma/
\mathrm d\varepsilon = \mathbb C\,(\mathbf J^{-1})_{ee}$, from the same Jacobian; the
dashpots add $\boldsymbol\eta/\Delta t$. The residuals are written relative to the largest
diagonal stiffness of the chain. In finite strains the solvers give the bricks the
logarithmic strains of Hencky's points.

**Rheological formulas.** A formula of springs `spring(E)`, dashpots `dashpot(eta)`,
sliders `slider(sy)` and Norton elements `norton(K, n)`, in series (`-`) and side by side
(`|`), is read as bricks: the springs in series of a branch are its elasticity (their
compliances add), a group side by side in series is a Kelvin unit (springs and dashpots),
a mechanism (a slider, with Prager backstresses for the springs beside it and a Norton
flow of exponent 1 for the dashpots — Bingham's — or of the Norton element), or a spring;
a dashpot or a Norton element alone in series is a Kelvin unit of zero modulus or a
mechanism of zero yield stress; the groups at the top are the branches. Every element takes
the Poisson's ratio of the formula. In one dimension the bricks are then exactly the
network: a formula is written back from a behaviour when the network of its bricks
rebuilds it (`exact_formula`; Voce's and Armstrong and Frederick's terms have no element).

**Tests of a material point.** A test drives one component of the strain or of the
stress in time, the others free of stress, the change of temperature given; the free
components are found by Newton's method with the consistent tangent. Monotonic tests are
sampled more closely at their start, creep and relaxation tests at times spread
logarithmically, and each interval is cut into substeps (about two hundred steps a test
by default).

**Calibration.** The parameters $\theta$ minimize the weighted mean square of the gaps
relative to the largest measure of each test,

$$\Phi(\theta) = \sum_t \frac{w_t}{W\, N_t} \sum_{i \in t} \Big(\frac{y_i(\theta) -
m_i}{\max_{i \in t} |m_i|}\Big)^2, \qquad W = \sum_t w_t,$$

$N_t$ the number of points measured in the test $t$, so that a test counts by its weight
$w_t$ whatever its number of points; $e = \sqrt{\Phi}$ is the relative error reported. The
trust-region method of `scipy.optimize.least_squares` works on the decimal logarithms of
the positive parameters (within `span` decades of their starting values, or within
`bounds`); its Jacobian by finite differences evaluates the perturbed sets of parameters
together, in parallel, by the kernels. At the solution, the covariance of the linearized
model is $s^2 (\mathbf J^T \mathbf J)^{-1}$, $s^2$ the sum of the squares of the
residuals over $n - k$ degrees of freedom ($n$ points, $k$ parameters), brought back from
the logarithmic coordinates ($\mathrm d\theta = \theta \ln 10\, \mathrm dx$): the standard
errors are the roots of its diagonal, the correlations its normalized entries. A
relative standard error above one half, or a correlation beyond $\pm 0.95$, flags what the
tests do not tell. Two other optimizers are there: the simplex of
Nelder & Mead (1965), without derivatives, for responses that are not smooth, and the
differential evolution of Storn & Price (1997), a global search over the box of the
bounds that escapes the local minima (its populations evaluated together by the kernels),
whose best is then polished by the trust region.

**Search of the bricks.** Forward selection, as for the regressions of statistics: from an
elasticity of the modulus of the first points, each round adds to the assemblies kept each
brick of the moves (a yield stress, a linear or Voce hardening, a Prager or
Armstrong–Frederick backstress, a Norton flow, a creep mechanism, a dashpot in series, a
Kelvin unit), with starting values read on the tests (the yield stress at 0.2 % of
inelastic strain, the largest stress and inelastic strain, the rate and the duration),
calibrates each candidate and ranks it by Schwarz's (1978) criterion

$$\mathrm{BIC} = n \ln e^2 + (k + 1) \ln n$$

(the variance of the residuals counted as a parameter), or Akaike's (1974) $n \ln e^2 +
2(k+1)$ corrected for small samples (Hurvich & Tsai 1989). A candidate is kept if it lowers
the criterion of the assembly it grew from and its error by a share `min_gain`; the `beam`
best go on (a beam search: a brick that explains much alone does not hide a better pair),
and the search stops when no candidate lowers the best criterion found. The viscous moves
are tried only on tests that tell a time (a creep, a relaxation, a hold, or rates at least
twice apart), without which a viscosity cannot be told from a hardening; the dashpots and
Kelvin units added take the Poisson's ratio of the elasticity, as in the formulas. Each
assembly has a signature that does not depend on the order of its bricks, so that the same
assembly reached by two paths is calibrated once a round.

**Checked** (`tests/test_behaviours.py`). Chaboche's model (a Norton flow, linear and
Voce isotropic terms, an Armstrong–Frederick backstress) as bricks and as the native
plasticity of the solvers, along cycles with a lateral stress held at zero: stresses within
$10^{-7}$ of their largest value and plastic strains within $10^{-9}$, in small and in
finite strains; Hill's criterion of distinct coefficients along a multiaxial path, within
$10^{-7}$. The consistent tangent against finite differences of the stresses, within
$10^{-5}$ (non-symmetric, by the dynamic recovery). The Ohno–Wang backstress of $m = 0$ and
the Burlet–Cailletaud one of $\eta = 1$ against Armstrong and Frederick's, within
$10^{-8}$; the saturation $R_0 + C/D$ of the latter, within $10^{-6}$; Prager's straight
hardening, and the yield stresses of Drucker and Prager in tension and in compression,
within $10^{-8}$; the static recovery of a backstress in a hold, against the implicit Euler
recurrence of the backstrain's form within $10^{-8}$ and down to zero stress (the stress solved
for, its tolerance floored by the stiffness so that an unloading to zero converges, a
limit load still refused); the evolving dynamic recovery at $p = 0$ and beyond;
a table constant after its last point; the steady creep rate of each flow, within
$10^{-6}$; a free thermal expansion without stress. The relaxation of
Maxwell's network and the creep of Burgers' equal the implicit Euler recurrences of their
formulas within $10^{-9}$; the Kelvin–Voigt solid gives $\sigma = E\varepsilon + \eta
\dot\varepsilon$ and Iwan's network of two sliders its piecewise linear curve, within
$10^{-8}$ and $10^{-10}$. The Prony series of four networks (Maxwell's, Burgers', a
standard solid, two Kelvin units): their instantaneous moduli exact, and the generalized
Maxwell models respond as the networks in creep and in relaxation within $10^{-8}$ (about
$10^{-10}$ as run). The calibration finds the parameters of a Voce law from its own
curve within $10^{-4}$, and those of a viscoplastic law (seven parameters) on two rates
and cycles with a scatter of 0.2 %, the simplex and the differential evolution those of a
Norton flow from far away within $10^{-4}$; the search finds the assembly of a Voce law
from a tension with a scatter. The tutorials of [a steel](../../tutorial_steel.md) and of [a
resin](../../tutorial_resin.md) find the bricks of behaviours kept aside, from tests with a
scatter of 1 % (Voce and Armstrong–Frederick; Burgers' network); their tests check the
parameters found within 5 % for the steel (1 % at the sizes of the page), within 3 % for
the springs and the Kelvin unit of the resin and 30 % for its dashpot (14 % on the page),
whose flow over the tests is a tenth of their strain.
