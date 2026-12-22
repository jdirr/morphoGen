# 152. Fracture of periodic cells of the plane: the phase-field cohesive zone model and the derivatives of its path (`fracture.pfczm`, `fracture.disorder`)

A cellular solid breaks by cracks through its walls; how far it stretches before, and how
much work it takes, depends on its layout. The cells of Berkovich & Buehler (2026) break by
the phase-field cohesive zone model of Wu (2017) and Wu & Nguyen (2018), whose strength and
toughness are those of the solid whatever the regularization length.

**The cell.** A grid of $n_x \times n_y$ square pixels of side $h$ on a torus, bilinear
elements with four Gauss points, a density $\rho$ per pixel. Under the macroscopic strain
$e\,\hat\varepsilon$ the displacement is $e\,\hat\varepsilon\,x + u$, $u$ periodic, and the
energy of the cell

$$
\Pi(u, d) = \int (\omega(d) + k)\,E\,\psi_1(e\hat\varepsilon + \nabla_s u)\,dA
+ \int \frac{G_c}{\pi}\Big(\frac{2d - d^2}{\ell} + \ell\,|\nabla d|^2\Big)\,dA,
\qquad
\omega(d) = \frac{(1-d)^2}{(1-d)^2 + a_1 d\,(1 - d/2)},
$$

$a_1 = 4\ell_{ch}/(\pi\ell)$, $\ell_{ch} = E G_c / f_t^2$ (Irwin's length) of each pixel,
$\psi_1$ the elastic energy at unit modulus (plane strain, or plane stress), $k$ a residual
stiffness ($10^{-9}$). In one dimension the damage band opens by the linear softening law of
a cohesive crack, $\sigma = f_t (1 - w/w_c)$, $w_c = 2G_c/f_t$, for any $\ell$ small against
$\ell_{ch}$. The whole stress is degraded; the damage is driven by the Rankine measure of
the undamaged stress, $Y = \langle\sigma_1\rangle_+^2 / (2E)$ ($\sigma_1$ the largest
principal stress in the plane), through its history $H = \max Y$ (irreversibility) and the
bound $d_{prev} \le d \le 1$: it starts where $\sigma_1 = f_t$ ($\omega'(0) = -a_1$).

**Densities and disorder.** $E = E_{min} + (E_0 - E_{min})\rho^3$, $G_c = m_G\,(G_{min} +
(G_0 - G_{min})\rho^3)$, $f_t = m_f\,(f_{min} + (f_0 - f_{min})\rho^3)$, the floors
$10^{-9}E_0$, $0.05\,G_0$, $0.02\,f_0$. The multipliers $m = \exp(s z - s^2/2)$, $s^2 =
\ln(1 + c_v^2)$, are lognormal of unit mean ($c_v = 0.25$), $z$ standard Gaussian fields of
covariance $\exp(-\tfrac{\pi}{4}(r/\ell_c)^2)$ ($\ell_c = 0.15$ of the cell), periodized:
on the torus the covariance is diagonal in the Fourier basis, its harmonics the modes of the
Karhunen–Loève expansion, and a field is white noise filtered by the square root of the
spectrum, kept down to 99 % of its energy and rescaled to a unit variance. The two Gaussian
fields have the correlation $\ln(1 + \varrho\,c_f c_G)/(s_f s_G)$ (0.756) that gives the
multipliers theirs, $\varrho = 0.75$.

**The path.** The uniaxial strain along a direction $\varphi$, $\hat\varepsilon = n \otimes
n$, is ramped to $e = 0.02$ in steps of a few staggered sweeps: the history of the
fluctuation of the damage before the sweep, the damage that minimizes its energy under its
bounds (projected Newton with a backtracking line search, to a projected gradient of
$10^{-10}$ of its scale), and, when it has moved, the fluctuation of the new damage (sparse
factors of the stiffness, node 0 held by a spring, exact under the self-equilibrated loads of
the cell). At fixed damage the cell is linear: the stress along the loading at the end of a
step is $r_n = e_n\,C(d_n)$, $C(d) = \hat\varepsilon : \mathbb C^{hom}(d) : \hat\varepsilon$
($n\cdot\Sigma\cdot n$, Hill's macroscopic stress). The work $W = \int r\,de$
(trapezoids from the origin), the peak $\max r_n$ and the modulus $C(0)$ are those of the
cell per unit area; per unit area of solid, divided by its solid fraction.

**The derivatives.** The objective $J = \sum_n c_n r_n$ (the work), a smooth maximum $s\tau
\ln \overline{\exp(r_n/(s\tau))}$ (the peak) or $C(0)$ is differentiated backwards along the
whole path. The modulus of each step needs no adjoint: $C(d)$ is the least elastic energy
over the fluctuations, $\partial C / \partial p = \sum (\partial (gE)/\partial p)\,
\varepsilon : D_1 : \varepsilon\,w$ at its fluctuation. Each elastic solve $K(d)u = -f(d)$
has its adjoint $K\lambda = \bar u$, the cotangent of $u$ from the histories that used it.
Each maximum $H' = \max(H, Y)$ passes the cotangent to the branch it took. Each damage
$d'$, stationary on its free nodes $F$ with its active set frozen, gives $\nabla^2_{FF}\Phi
\,\mu = \bar d'_F$, then $\bar p \mathrel{-}= (\partial g_F / \partial p)^T\mu$ for the
history, the toughness and $a_1$ of the pixels, and $\bar d_{prev} = \bar d'_L -
\nabla^2_{LF}\Phi\,\mu$ on the nodes held at their lower bound. The cotangents of $E$, $G_c$
and $f_t$ follow by $a_1$, then those of the densities. The derivatives are exact for the
discrete path, almost everywhere: where a branch of a maximum or an active set changes, the
path has a kink. Berkovich & Buehler optimized with derivatives smoothed through these
primitives (straight-through estimators) and checked them against the exact adjoint;
morphoGen uses the exact one.

Validated in `tests/test_fracture_design.py`: the modulus of a solid cell along any
direction is $\hat\varepsilon : \mathbb C : \hat\varepsilon$ ($C_{11}$ in plane strain);
a band of weaker strength starts a crack across the cell, the stress peaking between the two
strengths and falling to a few percent of its peak; the derivatives of the work, the peak
and the modulus with respect to the densities, and of the work with respect to the strength
and toughness of a pixel, those of central differences to $10^{-7}$ (on a cell of 10 × 10
pixels, disordered, broken along 0 and 30 degrees). On 40 × 40 pixels, a column of strength
$0.9 f_0$ gives the peak 0.314 for $\ell = 0.0625$ and $\ell = 0.1$ alike and works within
4 % of each other: the band spans several pixels of stronger solid, and the work, about
0.8 $G_c$ per unit length of crack, is below $G_c$ because the Rankine measure exceeds the
energy that the band releases under the lateral constraint of the uniaxial strain ($C_{11}/E
= 1.35$ in plane strain at $\nu = 0.3$). The multipliers have their mean, coefficients of
variation and correlation within their sampling errors, and are as correlated across the
sides of the cell as within it.
