# 10. Apparent properties of a volume element

morphoGen computes apparent properties by solving linear boundary-value problems on a
volume element $V$ (Kanit et al. 2003; Dirrenberger et al. 2014). The phases are
isotropic, stiffness $c = \lambda\, 1\otimes 1 + 2\mu\, I$ and conductivity $k$, or
anisotropic crystals turned by the orientation of each grain (§20); pores are voids
($c = 0$, $k = 0$).

**Unknowns.** The displacement is $u = E\cdot x + w$ (temperature $T = G\cdot x + w$):
the affine part carries the macroscopic strain $E$ (gradient $G$), and the fluctuation
$w$ solves $\operatorname{div}\, c : (E + \varepsilon(w)) = 0$.

**Boundary conditions** ($\partial V$ is the boundary of the box, $F_i$ its two faces
normal to $e_i$):

* **KUBC** (UTG in conduction): $w = 0$ on $\partial V$, i.e. $u = E\cdot x$.
* **SUBC** (UHF): tractions $\sigma\cdot n = \Sigma\cdot n$ (flux $q\cdot n = Q\cdot n$) on
  $\partial V$; the rigid motions are removed by 3-2-1 supports, which carry no load.
  Not applicable to porous media: tractions would be applied to pores (Dirrenberger et
  al. 2014, §3.4.2).
* **MBC** (mixed, Dirrenberger et al. 2014, §3.4.3):
  * diagonal $E$: $u_i = E_{ii} x_i$ on $F_i$, tangential tractions zero;
  * simple shear $E_{12}$: $u_2 = E_{12} x_1$ on $F_1$, $u_1 = E_{12} x_2$ on $F_2$,
    tractions free on $F_3$, and $u_3$ fixed at one node (a rigid translation).
  * MTBC in conduction: $T = G\cdot x$ on the faces normal to $G$, the other faces
    insulated.
* **PBC**: $w$ periodic, $\sigma\cdot n$ anti-periodic.

**Averages.** $\Sigma = \frac1V\int_V \sigma\,dV$ and $E = \frac1V\int_V\varepsilon\,dV$,
with $\sigma = 0$ in the pores (eq. 24 of the paper); likewise
$Q = \frac1V \int_V q\,dV$ with $q = -k\nabla T$. For these four conditions Hill's lemma
holds, $\langle\sigma:\varepsilon\rangle = \Sigma : E$, so the stress and energy
estimates coincide (tested).

**Apparent moduli** (eqs. 60–71):

| property | loading | value | energy estimate |
|---|---|---|---|
| bulk modulus | $E = 1$ (KUBC, MBC, PBC) / $\Sigma = 1$ (SUBC) | $k = \operatorname{tr}\Sigma/9$ / $k = 1/\operatorname{tr}E$ | $\langle\sigma:\varepsilon\rangle/9$ |
| shear modulus | $E_{12} = E_{21} = \frac12$ / $\Sigma_{12} = 1$ | $\mu = \Sigma_{12}$ / $\mu = 1/(2E_{12})$ | $\langle\sigma:\varepsilon\rangle$ |
| conductivity | $G = e_1$ / $Q = -e_1$ | $k = -Q_1$ / $k = 1/G_1$ | $\langle k\nabla T\cdot\nabla T\rangle$ |

The full stiffness (and conductivity) tensor follows from six (three) unit loadings,
under KUBC, PBC or SUBC (inverted compliance).

**Ordering.** For one realization, the energy principles give
$\text{Reuss} \le \text{SUBC} \le \text{PBC} \le \text{KUBC} \le \text{Voigt}$, and MBC lies
between SUBC and KUBC (tested on random media). With several realizations, the
**discrepancy** between boundary conditions is $D(Z) = (Z_{max} - Z_{min})/Z_{min}$ of
their mean values (eq. 69).

**Statistical isotropy** of the mean response (eqs. 72–74), with
$K = \frac13 1\otimes 1$ and $J = I - K$: $d_k = \sqrt{\Sigma:J:\Sigma/\Sigma:K:\Sigma}$
for the bulk loading, its inverse $d_\mu$ for the shear loading, and
$(|Q_2| + |Q_3|)/|Q_1|$ in conduction; isotropy when they are $\ll 1$.

**Bounds** (`homogenization.bounds`): Voigt and Reuss (Wiener in conduction), and the
Hashin–Shtrikman bounds in Walpole's form for any number of isotropic phases, e.g.
$k_{HS}^{+} = \left(\sum_i \frac{f_i}{k_i + \frac43\mu_{max}}\right)^{-1} - \frac43\mu_{max}$.
With pores, every lower bound is zero; for 16 % steel fibres the upper bounds are those
of Table 4 of the paper (tested).
