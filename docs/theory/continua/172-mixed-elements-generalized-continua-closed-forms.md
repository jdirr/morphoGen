# 172. Mixed elements of generalized continua and their closed forms (`continua.space`, `continua.problem`, `continua.analytical`)

**Elements.** The displacement on the six nodes of quadratic triangles (plane strain) or the
ten nodes of quadratic tetrahedra, the generalized degrees of freedom on their corners, one
order lower so that the relative deformations can vanish (as in §50); six-node triangles
may be curved (isoparametric, the linear functions following the same map); the degree-two
rules (three and four points). The degrees of freedom are numbered node by node and the
element matrices $\sum_q w_q B_q^{\mathsf T} T^{\mathsf T} D T B_q$ added in place into the
sparse pattern of the node graph.

**Conditions.** $U = T_p w + g$: $g$ a macroscopic part, $T_p$ the map of the periodic
fluctuation (every component of the upper sides takes the unknowns of its translate);
prescribed degrees of freedom take total values; tractions, couples and double forces by
Gauss points along the edges, body forces and prestresses at the integration points.
*Second gradient.* The relaxed strain $\psi$ is tied to $\varepsilon$ by multipliers of the
same linear space, $\int\rho : (\varepsilon(u) - \psi) = 0$: $\psi$ is the projection of
$\varepsilon$ on the continuous linear fields (the mixed elements of Shu, King & Fleck 1999
and Amanatidou & Aravas 2002 relax the gradient the same way), the saddle-point system
factorized by SuperLU; or a penalty $p(\tfrac12\lambda(\mathrm{tr}\,e)^2 + \mu e:e)$ on
$e = \varepsilon - \psi$ (Forest 2009). Singular systems are refused (the residual of the
solution).

**Closed forms.**

* *Sheared Cosserat layer* $0 < y < h$, $u_1(h) = \Gamma h$, $\Phi_3 = 0$ at the walls:
  $\Phi = -\frac{\tau}{2\mu}\left(1 - \frac{\cosh\omega(y - h/2)}{\cosh\omega h/2}\right)$,
  $\omega^2 = \frac{4\mu\mu_c}{(\mu + \mu_c)(\beta + \gamma)}$, and the apparent modulus
  $\tau/\Gamma = \mu/(1 - 2N^2\tanh(\omega h/2)/(\omega h))$, from $\mu$ to $\mu + \mu_c$.
* *Sheared second gradient layer*, the strain held at the walls: $u'' - \ell^2u'''' = 0$,
  $\ell^2 = (a_3 + 2a_4 + a_5)/(2\mu)$, the apparent modulus
  $\mu/(1 - (2\ell/h)\tanh(h/2\ell))$ (as $12\mu\ell^2/h^2$ for thin layers).
* *Layer of any theory* (`layer_solution`): with $G = Pq' + Qq$ the energy gives
  $Aq'' + (B - B^{\mathsf T})q' - Cq = 0$ and the tractions $Aq' + Bq$
  ($A = P^{\mathsf T}HP$, $B = P^{\mathsf T}HQ$, $C = Q^{\mathsf T}HQ$), solved by a
  Chebyshev collocation (machine precision).
* *Hole* of radius $a$ in plane strain (Kaloni & Ariman 1967; Mindlin 1963 for $N = 1$):
  $(3 + F)/(1 + F)$, $F = 8(1 - \nu)N^2/(4 + c^2 + 2cK_0(c)/K_1(c))$, $c = aN/\ell$, $\ell^2 =
  (\beta + \gamma)/(4\mu)$, $N^2 = \mu_c/(\mu + \mu_c)$. Lale, Zhou & Cusatis (2016) print
  lengths that vanish with their constants; their table 2 is recovered with these.
* *Torsion* of a cylinder of radius $r$ (Gauthier & Jahsman 1975; Lakes 1995, eq. 35, whose
  bracket is unbalanced as printed): $\Omega = 1 + 6(\ell_t/r)^2(1 - \tfrac43\Psi\chi)/(1 -
  \Psi\chi)$, $\ell_t^2 = \beta/\mu$, $\Psi = 2\beta/(\alpha + 2\beta)$, $\chi =
  I_1(pr)/(prI_0(pr))$, $p^2 = 4\mu_c/(\alpha + 2\beta)$ (Lakes' constants mapped to these:
  $\kappa = 2\mu_c$, $\mu_L = \mu - \mu_c$, $\beta_L = \beta - \gamma$, $\gamma_L = \beta +
  \gamma$, his stresses transposed).

**Checked** (`tests/test_continua.py`):

* a uniform state on a distorted mesh of curved triangles reproduced exactly (the patch
  test);
* the sheared Cosserat layer ($\mu = 1$, $\mu_c = 0.5$, $\beta = \gamma = 0.02$, $h = 1$):
  1.13254, 1.13034, 1.12981 for 8, 16, 32 elements across, against 1.12963 (second order);
* the layers of the four theories (Cosserat, microstretch, microstrain, Mindlin's
  micromorphic with all its constants) along $x$ and $y$ against their spectral solutions:
  tractions and profiles within $2\cdot10^{-3}$ at 16 elements, second order; the same on
  tetrahedra;
* the second gradient by multipliers ($a_4 = 0.01$, $h = 0.1$): 13.366, 13.240, 13.209
  against 13.199 (second order); by penalties of 10², 10³, 10⁴ times the Cauchy stiffness
  ($h = 0.3$, 64 elements): 2.4975, 2.5195, 2.5218 against 2.5216; on tetrahedra within 1 %;
* the hole: its concentration on a quarter plate of 40 radii, over that of the classical
  plate of the same mesh (3.0045), within $7\cdot10^{-4}$ of the formula for $\ell/a$ = 0.3,
  1, 3 and $N^2$ = 0.2, 0.5, 0.99 (2.2837 against 2.2851 for $\ell = a$, $N^2 = 0.5$);
  the formula against exact fields to $10^{-10}$;
* the torsion: a slice of a cylinder of tetrahedra, periodic along its axis and twisted with
  its microrotation, 2.7483 against 2.7451 (and 1.7818 against 1.7804) at ten rings; the
  formula against exact fields to $10^{-10}$.
