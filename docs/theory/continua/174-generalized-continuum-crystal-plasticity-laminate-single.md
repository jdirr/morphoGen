# 174. Generalized continuum crystal plasticity and the laminate in single slip (`continua.plasticity`, `continua.laminate`)

**Crystals of the plane.** Slip systems at angles to $x$ ($m_s$, $n_s$ turned by +90°), the
plastic deformation $\sum\gamma_s m_s\otimes n_s$, the resolved shear stress $\tau_s =
\sigma : m_s\otimes n_s$, Norton's flow $\dot\gamma_s = \langle(|\tau_s| - R)/K\rangle^N
\mathrm{sign}\,\tau_s$, $R = \tau_c + Hp$. Classical crystals; Cosserat crystals (Forest,
Cailletaud & Sievert 1997; Cordero et al. 2010): the slips in the non-symmetric deformation,
the full stress in $\tau_s$, the curvature elastic, $m_{31} = (\beta + \gamma)\kappa_{31}$;
micromorphic slip (Forest 2009): a scalar $\chi$ with $\tfrac12 H_\chi(p - \chi)^2 +
\tfrac12 A|\nabla\chi|^2$, $R = \tau_c + Hp + H_\chi(p - \chi)$, the balance $\mathrm{div}(A
\nabla\chi) = -H_\chi(p - \chi)$; for large $H_\chi$, $|\tau + A\Delta\gamma| \le \tau_c$, the
gradient of internal variable of Forest (2006, table 2.4). The backward Euler update solves
the inverted flow rule $|\tau_s| - R = K z_s$, $|\Delta\gamma_s| = \Delta t\,z_s^N$, for the
systems that slip (found by trials, the others held at $z = 0$), from the rate-independent
slips: well conditioned for large exponents; its consistent tangent and the derivatives of
the slips by $\chi$ follow from it.

**The laminate** (Forest & Sedláček 2003; Cordero et al. 2010): a soft channel $|x| < s/2$ in
single slip ($m = e_1$ normal to the interfaces), hard elastic layers of width $h$, period
$l$, the mean glide $u_1 = \bar\gamma x_2$. *Cosserat*: $\sigma_{12} = \tau_c$ in the channel,
$\sigma_{21} = \Sigma$ uniform, $2\beta\Phi'' = \sigma_{12} - \sigma_{21}$ gives $\Phi =
a_sx^2 + d_s$ and $\Sigma = \tau_c - 4\beta_sa_s$, $\Phi = a_h\cosh\omega_h(x - l/2) + d_h$ in
the hard layer ($\omega_h^2 = 2\mu\mu_c/(\beta_h(\mu + \mu_c))$), $\Sigma = 2\mu_h(\bar\gamma +
d_h)$; the continuity of $\Phi$ and $m_{31}$ and the periodicity of $u_2$: a linear system of
five unknowns. The article prints $\sigma_{21} = \tau_c + 4\beta_sa_s$ in its eqs. 42 to 47,
the opposite sign of its own eqs. 48 to 52, and drops a factor $1/\omega_h$ in eq. 48.
*Micromorphic slip* (their microcurl model, identical here): $\chi = a_sx^2 + c$, $\gamma =
\chi - (A/H_\chi)\chi''$, $\chi = a_h\cosh\omega_h(x - l/2)$ in the hard layer ($\omega_h^2 =
H_\chi/A$), $\Sigma = \tau_c - 2A_sa_s$. Both harden linearly, $\Sigma = \tau_c + H\langle
\gamma\rangle$, with $H = 12A_sl/(s^3 + 6s^2\frac{A_s}{A_h\omega_h}\coth\frac{\omega_hh}2 +
12s\frac{A_s}{H_\chi})$ ($A = 2\beta$, $H_\chi = 4\mu\mu_c/(\mu + \mu_c)$ for Cosserat):
bounded by $\frac{1 - f_s}{f_s}H_\chi$ for small periods, $12A/(f_s^3l^2)$ for large
couplings (the curl $H^p$ of Gurtin 2002, whose slip and double traction must vanish at an
elastic interface). Forest & Sedláček take the symmetric part of the stress in the Schmid
law, which halves the Cosserat modulus. *Dislocations* (Forest & Sedláček 2003, section 2):
the isostress bowing $\lambda^2\gamma'' = -\bar\tau/\mu$, $\bar\tau = \mu\bar\gamma/(1 +
s^3/(12\lambda^2 l))$ below the Orowan stress $1.5\mu b/s$. `size_effect` gives the flow
stress at 0.2 % of slip against the period, its transition length (the inflection of
$\log\Sigma$ against $\log l$) and its exponent there.

**Checked** (`tests/test_continua_plasticity.py`, 13 tests, 6 s):

* the consistent tangents and the derivatives by $\chi$ of the update of one and two systems
  against finite differences ($10^{-10}$); homogeneous shear: the stress at $\tau_c$ plus the
  overstress $K\dot\gamma^{1/N}$, the slip the rest, in two to three Newton iterations;
* the Cosserat laminate of Cordero et al. (their figure 3: $\mu$ = 35 000 MPa, $\mu_c$ =
  10⁶ MPa, $\tau_c$ = 40 MPa, $f_s$ = 0.7, $l$ = 1 µm, $\beta_s$ = 10⁻⁵ MPa mm², $\bar\gamma$ =
  0.01): $\Phi(0)$, $\Phi(s/2)$, the plateau of the hard layer and $\Sigma$ = 0.00865, −0.00818,
  −0.00935, 45.50 MPa for $\beta_h$ = 10⁻⁵; 0.00619, −0.00300, −0.00939, 43.00 for 10⁻⁷;
  0.00328, 0.00310, −0.00943, 40.06 for 10⁻¹¹; their table 3 at 1 µm, $H$ = 6393 MPa and
  $\Sigma$ = 87.9 MPa; its transition length $2.20\cdot10^{-4}$ mm and exponent −0.465
  (their text prints $2.24\cdot10^{-5}$ mm; their figures 9 and 10 show $2.2\cdot10^{-4}$);
  the limits of small periods and of large couplings;
* the elements of the laminate (a strip graded towards the interfaces, viscoplastic
  crystals of $K$ = 0.04 MPa, $N$ = 20): $\Sigma$ = 45.548 against 45.495 MPa (the
  overstress), $\langle\gamma\rangle$ = 0.00870 against 0.00870, $\Phi(0)$ = 0.00869 against
  0.00865 (Cosserat), $\chi(0)$ = 0.01804 against 0.01800 (micromorphic slip), in less than
  a second each.
