# 171. Generalized continua: kinematics and elastic laws (`continua.theories`, `continua.elasticity`)

**Kinematics.** A point carries the displacement $u$ and $n_g$ generalized degrees of
freedom $\varphi$; its *primary gradients* are $G = (\nabla u, \varphi, \nabla\varphi)$ and
the measures of every theory are linear in them, $M = T\,G$. The theories (Forest 2006,
tables 2.1 to 2.3; Eringen 1999): Cauchy ($\varepsilon$); Cosserat, the microrotation
$\Phi$, $e_{ij} = u_{i,j} + \epsilon_{ijk}\Phi_k$ and $\kappa_{ij} = \Phi_{i,j}$;
microstretch, $\Phi$ and a microdilatation $\xi$, the measures of Cosserat with $\xi$ and
$\nabla\xi$; microstrain, a symmetric $\chi$, $\varepsilon$, $\varepsilon - \chi$ and
$K_{ijk} = \chi_{ij,k}$; micromorphic, the full $\chi$, $\varepsilon$, $\nabla u - \chi$ and
$\nabla\chi$; second gradient, $\varepsilon$ and $K_{ijk} = \varepsilon_{ij,k}$ (form II of
Mindlin 1964), its strain relaxed by a symmetric field $\psi$ of the corners; and a scalar
micromorphic variable with its gradient. The Cosserat deformation is the relative
deformation of a micromorphic continuum of microdeformation $\chi = -\epsilon\cdot\Phi$.
Every measure is written in space with its full components; plane strain keeps the
displacement in the plane, the generalized degrees of freedom that plane strain allows
($\Phi_3$; $\chi_{11}, \chi_{22}, \chi_{12}$ of the microstrain; $\chi_{11}, \chi_{12},
\chi_{21}, \chi_{22}$; $\chi_{33} = 0$) and no dependence on $z$.

**Laws.** Each isotropic law is its energy written term by term; its matrix $D$
($W = \tfrac12 M\cdot D\cdot M$) is the Hessian of that energy, exact by polarization,
$D_{ab} = W(e_a + e_b) - W(e_a) - W(e_b)$, and the finite elements use $T^{\mathsf T} D T$.
The tables of Forest (2006) carry misprints, found by a symbolic computation of their
stresses from their energies:

* table 2.1 (Cosserat): the index form omits $\delta_{ij}$, and the term in $\alpha$ is
  $\alpha\kappa_{kk}\delta_{ij}$ (printed $\alpha e_{kk}$); on the left of the law of the
  couple stresses $\tilde\mu$ stands for $\tilde m$;
* table 2.2 (micromorphic, the eighteen constants of Mindlin): the first term of $K$ in
  $W$ is $A_1 K_{iik}K_{kjj}$ (printed $K_{kkj}$, three indices $k$); with it, the printed
  double stress $S_{pqr}$ is the derivative of $W$ on its 27 components (on 12 only as
  printed);
* table 2.3 (second gradient): $W$ and the plane matrix $[A]$ are exact; the printed
  $S_{ijk}$ is Mindlin's double stress with the index of the gradient first,
  $\tau_{ijk} = S_{jki}$, and its terms read $2a_4K_{kji}$ and $a_5(K_{ijk} + K_{ikj})$
  (printed $K_{kij}$ and $K_{jik}$; as printed it differs from the derivative on 24 of 27
  components).

The microstretch law is the Cosserat energy plus $\lambda_0\xi\,\mathrm{tr}\,e +
\tfrac12\lambda_1\xi^2 + \tfrac12 a_0|\nabla\xi|^2$ (Eringen 1990 without his null
Lagrangian $b_0$); the microstrain law takes the energy of the strain gradient for
$\nabla\chi$; the simplified micromorphic law of `morphogen.micromorphic` is Mindlin's with
$b_1 = \lambda_s$, $b_2 = \mu_s + \mu_c$, $b_3 = \mu_s - \mu_c$, $A_3 = a_\lambda$,
$A_{10} = 2a_\mu$; the simplified second gradient of one length (Altan & Aifantis 1997)
is $a_2 = \lambda\ell^2/2$, $a_4 = \mu\ell^2$. A law is stable when its energy is positive
on the measures that its theory produces (the range of $T$).

**Checked** (`tests/test_continua.py`): the Cosserat stresses, the three stresses of
Mindlin's law (the corrected table 2.2) and the double stress of the second gradient against
the derivatives of the energies and the plane matrix $[A]$, all to $10^{-15}$; every law
symmetric and stable in space and in plane strain; the Cosserat deformation equal to the
micromorphic relative deformation of $\chi = -\epsilon\cdot\Phi$.
