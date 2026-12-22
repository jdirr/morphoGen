# 189. Thermoelasticity of generalized continua (`continua.thermal`)

**Eigen-measures.** A change of temperature $\Delta T$ and its gradient make the
eigen-measures $M^* = a\,\Delta T + b\,\nabla T$ of a theory (§171) and the energy
$\tfrac12(M - M^*)\cdot D\cdot(M - M^*)$: the loads $\int B^{\mathsf T}T^{\mathsf T}DM^*$, the
stresses $D(M - M^*)$. The isotropic expansions are compatible, so that a free body under a
linear temperature is free of stress: the strain or the Cosserat deformation $\alpha\Delta T
\mathbf 1$; the Cosserat curvature $\kappa^*_{ik} = \alpha\epsilon_{ijk}T_{,j}$, the gradient
of the rotation of that strain ($\omega_{i,k} = \epsilon_{ijl}\varepsilon_{lk,j}$); the
microdeformation $\alpha_\chi\Delta T\mathbf 1$ (microstrain, micromorphic, microdilatation)
and its gradient $\alpha_\chi\delta_{ij}T_{,k}$, with that of the rotation,
$\alpha(\delta_{ik}T_{,j} - \delta_{jk}T_{,i})$, for the full microdeformation; the strain
gradient of the second gradient medium $\alpha\delta_{ij}T_{,k}$ (Cardona, Forest & Sievert
1999, eqs. 7 and 8). In plane strain the constraint $\varepsilon_{33} = 0$ makes the free
strain of the plane $(1 + \nu)\alpha\Delta T$, whose gradient is not the eigen-gradient: the
generalized media are then stressed by a linear temperature.

**Chiral media.** In a centrosymmetric isotropic medium the thermal couple stress vanishes
(the curvature is a pseudo-tensor); a hemitropic medium (Lakes & Benedict 1982; Lakes 2001)
may have the eigen-curvature $\alpha_\kappa\Delta T\mathbf 1$, the thermal couple stress
$-\chi\Delta T\mathbf 1$, $\chi = (3\alpha + 2\beta)\alpha_\kappa$ (Nowacki 1986), and the
elastic couplings $c_1\,\mathrm{tr}\,e\,\mathrm{tr}\,\kappa + c_2\{e\}:\{\kappa\} +
c_3\,\}e\{:\}\kappa\{$. *Layer* $0 < y < h$, free: the microrotation about the normal obeys
$(\alpha + 2\beta)\Phi_2'' = 4\mu_c\Phi_2$ with $m_{22} = (\alpha + 2\beta)\Phi_2' - \chi\Delta
T = 0$ at the faces, $\Phi_2 = \chi\Delta T\sinh\omega(y - h/2)/((\alpha + 2\beta)\omega
\cosh(\omega h/2))$, $\omega^2 = 4\mu_c/(\alpha + 2\beta)$. *Cylinder* of radius $R$, free:
with $u = \theta z(-y, x, 0)$, $\Phi = \theta z\,e_z + \phi(r)e_r$, the radial microrotation
$\phi = -\theta r/2 + AI_1(pr)$ ($p = \omega$), the free couple at the surface and the torque
$\int(x\sigma_{23} - y\sigma_{13} + m_{33})$ zero give
$$\theta = \frac{2\chi\Delta T\,\Psi X}{\Omega\mu R^2(1 - \Psi X)},\qquad \Psi =
\frac{2\beta}{\alpha + 2\beta},\quad X = \frac{I_1(pR)}{pRI_0(pR)},$$
$\Omega$ the ratio of Gauthier & Jahsman (§172), whose torque the same derivation gives back:
$\alpha_\kappa\Delta T$ for thin cylinders, $2\chi\Delta T\Psi/(p\mu R^3)$ for thick ones (the
radial microrotation of a boundary layer relaxes the thermal couple of the bulk).

**Second grade thermoelasticity** (Cardona, Forest & Sievert 1999; Forest, Cardona & Sievert
2000): $\sigma = C:(\varepsilon - \alpha\theta\mathbf 1)$, $S = A\,\vdots\,(K - \alpha\mathbf 1
\otimes\nabla\theta)$. A film held at its walls ($u$ and $\varepsilon$), its in-plane strains
zero, under $\theta = g(y - h/2)$: $w = \varepsilon_{22}$ obeys $w - \ell^2w'' = N\alpha\theta/M$
($\ell^2 = p/M$, $p$ the modulus of $K_{222}$, $N = 3\lambda + 2\mu$), $w = (N\alpha g/M)(s -
\tfrac h2\sinh(s/\ell)/\sinh(h/2\ell))$, $s = y - h/2$.

**Gradient of entropy** (Forest & Amestoy 2008). With $\chi = \rho(\eta - \eta_0)$, the internal
energy $\rho\epsilon = \tfrac12\varepsilon:C:\varepsilon + \frac{T_0}{2C}(\chi -
\beta_0\,\mathrm{tr}\,\varepsilon)^2 + \tfrac12A|\nabla\chi|^2$ ($\beta_0 = (3\lambda + 2\mu)
\alpha$, $C$ the heat capacity at constant strain; their $\beta = \rho C_\varepsilon/2T_0$ and
$A_\eta = \rho^2A$), the hypertemperature vector $b = A\nabla\chi$ and, at a given temperature
$\theta$, the fields minimize $\int\rho\epsilon - \theta\chi$: the scalar micromorphic theory of
§171 with $\theta$ the generalized body force of $\chi$. Its stress is $C:(\varepsilon -
\alpha\theta_\chi\mathbf 1)$, $\theta_\chi = (T_0/C)(\chi - \beta_0\,\mathrm{tr}\,\varepsilon)$,
and in a rigid conductor $\theta_\chi - l_\eta^2\Delta\theta_\chi = \theta$, $l_\eta^2 = AC/T_0$
(their eq. 26). *Plate* of thickness $h$ in plane strain, free, under $\theta = \theta_0 + gy$:
$\varepsilon_{11} = e_0 - \kappa y$, $\sigma_{22} = 0$, $\theta_\chi = \theta_0 + gy +
B\sinh(y/\ell)$ with $\theta_\chi' = 2\mu\beta_0\kappa/(Mc_s)$ at the faces ($\chi' = 0$),
$c_s = C/T_0 + \beta_0^2/M$, $\ell^2 = Ac_s$; the moment of $\sigma_{11} = E'\varepsilon_{11} -
b'\theta_\chi$ ($E' = 4\mu(\lambda + \mu)/M$, $b' = 2\mu\beta_0/M$) vanishes for
$$\frac{\kappa}{\kappa_c} = \frac{1 - F}{1 + \zeta F},\qquad F = 12\frac{\ell^2}{h^2} -
24\frac{\ell^3}{h^3}\tanh\frac{h}{2\ell},\quad \zeta = \frac{b'^2}{E'c_s},$$
$\kappa_c = -(1 + \nu)\alpha g$: $1 - 12\ell^2/h^2$ for thick plates, $h^2/(10\ell^2(1 +
\zeta))$ for thin ones. *Heat equation.* Their eq. 26 damps the mode $e^{iqx}$ at the rate
$(k/C)q^2(1 + l_\eta^2q^2)$; its truncation to the first order in $A$, eq. 30 ($\rho
C_\varepsilon\dot T = \kappa\Delta T - T_0A_T\Delta\dot T$, the gradient of temperature model),
at $kq^2/(C(1 - l_\eta^2q^2))$, negative beyond $q = 1/l_\eta$: that model holds for
wavelengths longer than $2\pi l_\eta$ only, an approximation for small $A_\eta$ as the article
says, ill-posed below. Eqs. 24 to 30 of the article were derived again (eq. 27 term by term):
no misprint.

**Cells.** Towards a Cauchy medium, the thermal stresses of a cell are Levin's mutual energy
$\beta^*_a = \langle\sigma^{(a)}\cdot a\rangle$ of the unit strain solutions with the
eigen-measures: the solution of the thermal cell problem is a periodic fluctuation, orthogonal
to the residuals of the unit solutions, so that no thermal cell problem is solved; $\alpha^* =
C^{*-1}\beta^*$ (in plane strain the free strain of the plane). Two phases obey Levin's exact
relation $\beta^* = \beta_1 + (C^* - C_1)(C_2 - C_1)^{-1}(\beta_2 - \beta_1)$ whenever a uniform
strain equalizes their thermal stresses without curvature or strain gradient: Cauchy,
centrosymmetric Cosserat and second gradient phases, whatever their lengths, which enter
through $C^*$ only. For the schemes of `generalized_cell` the same mutual energy of the unit
primary gradients gives the generalized thermal stresses (the thermal couple stress of chiral
cells; for the gradients of the asymptotic scheme, their energy alone).

**Checked** (`tests/test_continua_couplings.py`, 16 tests, 7 s): free bodies of the six
theories in space under a linear temperature, no stress to $10^{-9}$; the chiral layer
($\mu = 1$, $\mu_c = 0.5$, $\alpha = 0.2$, $\beta = 0.02$, $\alpha_\kappa = 0.1$, $h = 1$, 16
elements across, tetrahedra) within $5\cdot10^{-3}$ of its amplitude; the chiral cylinder (the
law of §172, $R = 0.3$, ten rings) within $5\cdot10^{-3}$, and the limits of the formula; the
film ($\ell = 0.1$): 3.1, 0.88 and 0.23 % at 16, 32 and 64 elements (second order); the plate
($\lambda = \mu = 1$, $\alpha = 0.1$, $C = T_0 = 1$, $\ell = 0.2$): $\kappa/\kappa_c$ = 0.1778,
0.7017, 0.9521 for $h$ = 0.3, 1, 3 against 0.1777, 0.7016, 0.9521 by the elements (32 across,
periodic along the plate, the energy minimized over $e_0$ and $\kappa$); Levin's relation for
Cauchy, Cosserat and second gradient cells to $10^{-9}$; a homogeneous chiral cell in space
gives back the thermal stresses and couple stresses of its law to $10^{-10}$ in both schemes.
