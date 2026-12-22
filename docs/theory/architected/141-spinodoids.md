# 141. Spinodoids: levels of sums of waves of one wavelength (`models.spinodoid`)

Cahn (1965) described the early spinodal decomposition by a Gaussian random field whose
spectrum is concentrated on the fastest wavelength; Soyarslan et al. (2018) and Kumar et
al. (2020) made it a family of architected materials, the spinodoids:

$$
\varphi(x) = \sqrt{2/N}\sum_{i=1}^N \cos(k_i\cdot x + \gamma_i), \qquad
|k_i| = \beta = 2\pi/\lambda,
$$

$N$ waves (`n_waves`, 1000 by default) of wavelength $\lambda$ (`wavelength`), of phases
$\gamma_i$ uniform in $[0, 2\pi)$ and of directions $n_i = k_i/\beta$ uniform on the unit
sphere, or within cones of half-angles $(\theta_1, \theta_2, \theta_3)$ about the axes
(`cone_angles`, degrees: a direction within the cone of one axis at least,
$|n\cdot e_a| \ge \cos\theta_a$; $(90, 90, 90)$ isotropic, $(15, 0, 0)$ lamellar,
$(0, 15, 15)$ columnar, $(15, 15, 15)$ cubic; Kumar et al. 2020). The field has the mean 0
and the variance 1 ($2/N \cdot N \cdot \tfrac12$), its values are nearly normal for many
waves, and the solid is a side of a level as for the TPMS (§140): the network
$\{\varphi \le t\}$, the sheet $\{|\varphi| \le t\}$, the other network
$\{\varphi \ge t\}$, at $t = \Phi^{-1}(f)$, $\Phi^{-1}((1 + f)/2)$ or $\Phi^{-1}(1 - f)$
for a volume fraction $f$ ($\Phi$ the normal law); `fraction_gradient` grades the level
along an axis as in §140, with the slope of the level in the first-order distance
$f/|\nabla f|$.

**Rice's formula.** The gradient of the field has the second moments
$\Lambda = E[\nabla\varphi\,\nabla\varphi^T] = \frac1N\sum_i k_i k_i^T$ ($\beta^2 E[n n^T]$,
$\beta^2/3$ times the identity for isotropic waves). The mean number of crossings of the
level $t$ per unit length along a direction $d$ is
$\pi^{-1}\sqrt{d^T\Lambda d}\,e^{-t^2/2}$ (Rice 1944), and by Cauchy–Crofton (§8) the
specific surface of the level is twice its mean over the directions:

$$
S_V(t) = \frac{2}{\pi}\,e^{-t^2/2}\,\big\langle\sqrt{d^T\Lambda d}\big\rangle_d
\qquad\Big(= \frac{2\beta}{\pi\sqrt3}\,e^{-t^2/2}\ \text{for isotropic waves}\Big),
$$

and a sheet has two such surfaces, at $\pm t$. `theory()` gives it with the moments of the
cones (on 20 000 directions of a Fibonacci sphere).

**Periodic boxes.** The waves are then modes of the box, $k = 2\pi m/L$, those whose length
lies in the shell $|k|/\beta \in [1 - w/2, 1 + w/2]$ (`bandwidth` $w$, 0.2) and whose
direction lies in the cones, one of each pair $\pm m$, $N$ of them at most drawn at random:
93 modes in a box of 4 wavelengths, 261 in a box of 6. The realization is periodic and
its moments $\Lambda$ those of its modes.

**Evaluation.** On a grid, each plane of voxels across $x$ is
$\mathrm{Re}\,[(E_y\,\mathrm{diag}(u))\,E_z^T]$, $u_i = \sqrt{2/N}\,e^{i(k_{i,x}x +
\gamma_i)}$ and $E_y$, $E_z$ the factors $e^{ik_{i,y}y}$, $e^{ik_{i,z}z}$ of the waves at the
rows and columns of voxels: a product of complex matrices (a 96³ grid of 1000 waves in
0.1 s), the gradient by $ik_a$. At points, the sum of the waves and of their gradients.

Validated in `tests/test_spinodoid.py`: for the three solids of isotropic waves at a
fraction 0.3, the fraction of the voxels (within 0.015) and the specific surface of Rice's
formula (within 4 %; 1 to 2 % measured), the level set negative exactly on the solid voxels
and equal to its values at points; the mean 0, variance 1 and moments $\beta^2/3$ of the
field and of its gradient, the slope of the level set of median 1 within 5 % across its
surface; the modes of a periodic box in the shell, the field periodic, the fraction and
the surface of the theory; lamellar waves (thin chords along $x$: less than 0.3 of the
others) and columnar ones (long chords along $x$: more than 3 times), Rice's surface of
their cones within 5 %, the moments of isotropic and narrow cones, Rice's closed form; a
graded sheet whose slabs follow the profile within 0.025, written and read back; the
levels of the normal law and the errors; a run from a configuration to its STL surface.
