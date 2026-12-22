# 33. Finite strains (`homogenization.finite`)

**Kinematics.** With `kinematics: finite` the equations of the periodic element are
written on the reference configuration (total Lagrangian): the displacement gradient
$H = F - I$ of each integration point, the first Piola–Kirchhoff stress $P$ (force per
unit reference area) and the tangent $\mathbb A = \partial P/\partial F$; the nodal forces
are $\int_{\Omega_0} P\cdot\nabla_0 N$, the stiffness
$\int_{\Omega_0}\nabla_0 N\cdot\mathbb A\cdot\nabla_0 N$ (symmetrized for the conjugate
gradients where the laws are all symmetric, §31), the coupling with the macroscopic gradient $\int\nabla_0 N\cdot\mathbb A$ and
$\int\mathbb A$ (Hill's macro-homogeneity: $\bar P : \delta\bar F = \langle P :
\delta F\rangle$).

**The macroscopic gradient** is upper triangular, $\bar H_{21} = \bar H_{31} =
\bar H_{32} = 0$: every gradient is one of them up to a rotation (its QR decomposition),
which the behaviours ignore (they are objective). Its six components $\bar H_{11},
\bar H_{22}, \bar H_{33}, \bar H_{23}, \bar H_{13}, \bar H_{12}$ are the macroscopic
degrees of freedom, in the Voigt order of the small strains; their conjugates are the
same components of $\bar P$. The shears $\bar H_{ij}$ ($i < j$) are simple shears, which
linearize into the engineering shears of small strains. A component prescribed as a
stress is a nominal traction on a face of the box: free components leave the faces free
of tractions but for the reactions $\bar P_{21}, \bar P_{31}, \bar P_{32}$, which keep
the material lines along the first axis along it and the planes normal to the third axis
normal to it. Then a tension along any axis, the other components free, is a uniaxial
Cauchy stress whatever the anisotropy of the volume element: the symmetry of
$\bar\sigma = \bar P\bar F^T/\bar J$ (Hill's lemma) makes its other components vanish.
The outputs add the Cauchy stress $\bar\sigma$ and the
logarithmic strain $\tfrac12\ln(\bar F^T\bar F)$ (columns `TS` and `LE` of the curves),
and the mean Cauchy stress of each phase, $\int P F^T dV_0 / \int J\,dV_0$.

**Elastic and von Mises behaviours in the logarithmic strain space** (Miehe, Apel &
Lambrecht 2002). The small strain behaviour of §31 (or the elasticity of §20) is applied
to the logarithmic strain $\varepsilon = \tfrac12\ln C$, $C = F^TF$; its stress $T$ is
conjugate to $\varepsilon$, and

$$S = T : 2\frac{\partial\varepsilon}{\partial C},\qquad P = F S,\qquad
dS = 2\,\frac{\partial\varepsilon}{\partial C} : \mathbb E_t : \frac{\partial\varepsilon}
{\partial C} : dC + T : 2\frac{\partial^2\varepsilon}{\partial C^2} : dC,$$

with $\mathbb E_t$ the consistent tangent of the small strain update. Elasticity is then
Hencky's (the quadratic energy of the logarithmic strain, anisotropic for crystals: well
behaved in compression, unlike Saint-Venant–Kirchhoff's), the plastic flow additive in
$\varepsilon$ and isochoric, and the formulation reduces to the small strain one for
small strains. In the eigenbasis of $C$ (eigenvalues $c_a$), $\varepsilon = f(C)$ with
$f = \tfrac12\ln$ has the derivatives of a function of a symmetric tensor (Daleckii &
Krein 1965; Bhatia 1997):

$$\big(Df(C)[H]\big)_{ab} = f[c_a, c_b]\,\tilde H_{ab},\qquad
\big(D^2f(C)[H, K]\big)_{ab} = \sum_c f[c_a, c_c, c_b]\,
(\tilde H_{ac}\tilde K_{cb} + \tilde K_{ac}\tilde H_{cb}),$$

with the divided differences $f[x, y] = (f(x) - f(y))/(x - y)$ and $f[x, y, z]$, which
are the derivatives for equal eigenvalues: no special case is needed for repeated
stretches. They are evaluated without cancellation from the eigenvalues of
$C - I = H + H^T + H^TH$ (Jacobi's method): $f[x, y] = \log_{1p}(z)/(2z(1 + y))$,
$z = (x - y)/(1 + y)$, by its series for $|z| < 10^{-4}$, and the second differences by
their Taylor series about the mean when the three eigenvalues lie within $10^{-4}$; being
symmetric in their arguments, they take 6 and 10 evaluations. As $dS$ is linear in the
symmetric $dC$, the tangent takes $F\,dS$ for the six directions of $dC$ ($e_m\otimes
e_n + e_n\otimes e_m$) and combines them for the nine of $dF = e_k\otimes e_l$, whose
$dC_{mn} = \delta_{ml}F_{kn} + \delta_{nl}F_{km}$, with $dP = dF\,S + F\,dS$ (10 % faster
than the nine directions of $dF$; Jacobi's method and the algebra of the six directions
take most of the remaining quarter of a microsecond per point).

**Thermal strains of these points.** The thermal strain is taken out of the logarithmic
strain: the small strain behaviour sees $\varepsilon - \Delta T\,\alpha$ (the expansion
tensor in the axes of the sample, turned by the orientation of each grain), and its stress
$T$ is conjugate to the total $\varepsilon = \tfrac12\ln C$: the free energy
$\psi(\varepsilon - \Delta T\,\alpha)$ is per unit reference volume, without a factor
$J_{th} = \det F_{th}$, and $S = T : 2\,\partial\varepsilon/\partial C$ as above, the
derivatives of $\varepsilon$ unchanged by the heating. Heated free, a point stretches by
$U = \exp(\Delta T\,\alpha)$. For an isotropic expansion this is the multiplicative split
$F = F_m F_{th}$, $F_{th} = \exp(\Delta T\,\alpha)$, with $S = F_{th}^{-1} S_m F_{th}^{-1}$
($S_m$ the stress of the Green–Lagrange strain of $F_m$, the free energy per unit reference
volume); for an anisotropic one the logarithms do not add,
$\tfrac12\ln(F_{th}^{-T} C F_{th}^{-1}) \neq \tfrac12\ln C - \Delta T\,\alpha$ unless $C$
and $\alpha$ commute, and the split is the additive one of the logarithmic strain. It is
that of MFront's logarithmic strain framework, which the exports of §37 take
(their mean coefficient converted), and that of the learned laws (§57). The crystals of
finite strains subtract theirs from the elastic Green–Lagrange strain (below).

**Crystal plasticity** is multiplicative, $F = F_e F_p$ (Mandel 1972; Kalidindi,
Bronkhorst & Anand 1992), with the slip systems fixed in the intermediate configuration
(isoclinic: the lattice keeps its initial orientation there, and turns with $F_e$):

$$\dot F_p F_p^{-1} = \sum_s \dot\gamma^s\,l^s\otimes n^s,\qquad
S_e = C : \big(\tfrac12(F_e^TF_e - I) - E_{th}\big),\qquad
\tau^s = l^s\cdot (C_e S_e)\cdot n^s,$$

the resolved shear stress being that of the Mandel stress $C_e S_e$, and
$P = F_e S_e F_p^{-T}$. Backward Euler with the exponential map to second order,
$F_p^{-1} = F_{p,n}^{-1}(I - G + \tfrac12 G^2)$, $G = \sum_s \Delta\gamma^s l^s\otimes
n^s$, keeps $\det F_p = 1$ to third order. The local iteration is that of §32 with the
exact derivatives $\partial\tau^s/\partial\Delta\gamma^r$; the tangent $\partial P/\partial
F$ adds to the derivative at fixed slips $\sum_r (\partial P/\partial\Delta\gamma^r)\,
d\Delta\gamma^r$, $d\delta = -J^{-1}\,\mathrm{sign}\,\partial\tau/\partial F$. The
internal variables add $F_p^{-1}$, and the plastic strain is Green–Lagrange's,
$\tfrac12(F_p^TF_p - I)$. The fields give the current orientations of the lattices,
$g\,R_e^T$ ($R_e$: the rotation of the polar decomposition of $F_e$, averaged over the
integration points of each element).

**Validation.** The tangents match finite differences to $5\cdot10^{-9}$ (Hencky, von
Mises) and $3\cdot10^{-8}$ (crystal), also with equal principal stretches; a rotation
superposed on the deformation turns $P$ to $10^{-15}$. In tension, an isotropic Hencky material has
the Kirchhoff stress $E\ln\lambda$ and the lateral logarithmic strains $-\nu\ln\lambda$;
in simple shear (the component $\bar H_{12}$), the Cauchy stress $\mu\ln(FF^T)$, both to
$10^{-9}$. A von Mises material pulled to 40 % has, as Kirchhoff stress against
logarithmic strain, its small strain curve to $10^{-8}$. Homogeneous elements follow the
material point (von Mises and crystal plasticity, periodic and kinematic conditions) to
$3\cdot10^{-6}$ of the stresses, a heterogeneous elastic element at small strains the
small strain solution, and a polycrystal pulled along an axis has a uniaxial Cauchy
stress (other components below $10^{-6}$ of it) and lattice rotations of 0.4° on average
(0.9° at most) at 1 %.

**Caveats.** Linear tetrahedra lock under isochoric plastic flow (a warning is logged):
use quadratic ones (`mesh.order: 2`). The tangent is symmetrized for the conjugate
gradients where the laws are all symmetric (§31); under compressive stresses its geometric part may make the stiffness
indefinite near instabilities (buckling of thin struts), where the sparse direct solver
(`solver: direct`) is preferable.
