# 140. TPMS: ten surfaces, their two networks and their gradients (`models.tpms`)

**The surfaces.** Besides the four of §6, the nodal approximations of Lord & Mackay (2003)
(the zeros of truncated Fourier series, von Schnering & Nesper 1991), with
$A = \sin 2X\cos Y\sin Z + \sin X\sin 2Y\cos Z + \cos X\sin Y\sin 2Z$ and
$B = \cos 2X\cos 2Y + \cos 2Y\cos 2Z + \cos 2Z\cos 2X$:

| surface | `surface` | $\varphi(X, Y, Z)$ |
|---|---|---|
| Schoen's I-WP (Schoen 1970) | `schoen_iwp` | $2(\cos X\cos Y + \cos Y\cos Z + \cos Z\cos X) - (\cos 2X + \cos 2Y + \cos 2Z)$ |
| Schoen's F-RD (Schoen 1970) | `schoen_frd` | $4\cos X\cos Y\cos Z - B$ |
| Fischer–Koch S (Fischer & Koch 1987) | `fischer_koch_s` | $\cos 2X\sin Y\cos Z + \cos X\cos 2Y\sin Z + \sin X\cos Y\cos 2Z$ |
| lidinoid (Lidin & Larsson 1990) | `lidinoid` | $\tfrac12 A - \tfrac12 B + 0.15$ |
| split P | `split_p` | $1.1A - 0.2B - 0.4(\cos 2X + \cos 2Y + \cos 2Z)$ |
| I2-Y (Schoen 1970) | `i2_y` | $-2A + B$ |

Every function has the period $2\pi$ along each axis (one cubic cell of edge $a$) and the
cubic symmetry of the cyclic permutation of the axes; their derivatives, for the
first-order distance, are written out (`kernels.implicit`), checked against central
differences. They are approximations: the mean curvature $H$ of their zero sets, sampled on
the surfaces, vanishes on average for the balanced surfaces but not everywhere: its
root mean square, in units of $2\pi/a$, is about 0.02 (gyroid), 0.03 (D), 0.10 (P), 0.12
(Neovius), 0.15 (Fischer–Koch S), 0.22 (I-WP), 0.33 (F-RD), 0.34 (split P), 0.45 (I2-Y) and
0.54 (lidinoid). The zero sets are those of the published forms, whose constants (the
0.15 of the lidinoid) place the surface; a solid given by its volume fraction is placed by
its level instead.

**The two networks.** A level $t$ cuts space into the network $\{\varphi \le t\}$
(`network`), the sheet $\{|\varphi| \le t\}$ (`sheet`) and the other network
$\{\varphi \ge t\}$ (`upper_network`: Microgen's upper skeletal).
With $F$ the distribution of $\varphi$ over the cell (sampled at $96^3$ points), a
fraction $f$ is the level $F^{-1}(f)$ of the network, $F^{-1}(1 - f)$ of the other one,
and the quantile $f$ of $|\varphi|$ for the sheet; the first-order distance is
$(\varphi - t)/|\nabla\varphi|$, $(|\varphi| - t)/|\nabla\varphi|$ or
$(t - \varphi)/|\nabla\varphi|$. The other network at $f$ is the complement of the network
at $1 - f$. On a balanced surface, $\varphi$ is odd under a symmetry of the lattice (the
translation by half a cell for Schwarz P, Neovius), $F$ is symmetric and the two networks
at a fraction are alike, at opposite levels (the network of Schwarz P moved by
$(a/2, a/2, a/2)$, voxel for voxel); I-WP, F-RD, the lidinoid, split P and I2-Y are not:
their two networks differ (the levels at a fraction are not opposite), and $\varphi \le 0$
fills 0.469, 0.432, 0.385, 0.509 and 0.445 of their cells.

**Graded TPMS.** `fraction_gradient` $(f_0, \dots, f_{m-1})$ gives the volume fraction at
$m$ equally spaced positions from the lower to the upper face of a non-periodic domain
along `gradient_axis`, interpolated linearly: $f(s)$, $s \in [0, 1]$ (two values: the
linear gradient; more: any piecewise-linear profile). Each
position takes the level of its fraction, $t(s) = F^{-1}(f(s))$ (tabulated at 64 points per
interval of the profile and interpolated), so that a slab across the gradient, thin
before the length of the gradient but a cell or more thick, has the fraction $f(s)$ of its
position, and the sample the mean of the profile,
$\bar f = \sum_j (f_j + f_{j+1})/(2(m - 1))$. The function of the solid is
$\varphi - t(s)$ (or $|\varphi| - t(s)$, $t(s) - \varphi$), and its first-order distance
divides it by $|\nabla\varphi \mp t'(s)\,e_\text{axis}|$, the slope of the level
included.

Validated in `tests/test_tpms_surfaces.py`: the published forms at a point; the derivatives
against central differences, the cyclic symmetry and the period; for each surface and
solid at a fraction 0.3, the fraction of the voxels (within 0.012 at 48 voxels per cell),
the level set negative exactly on the solid voxels, the points and the periodic tiles; the
other network the complement of the network at $1 - f$; Schwarz P's other network its
network moved by half a cell, the levels of I-WP and the lidinoid not opposite; the
fractions of slabs one cell thick within 0.02 of linear and tent profiles (sheet gyroid),
the mean fraction of the theory, an I-WP graded along $z$; the slope of the level set of a
graded split P, of median 1 within 5 % across its surface; a graded realization written
and read back, and run from a configuration to its STL surface.
