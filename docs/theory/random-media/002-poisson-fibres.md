# 2. Poisson fibres (Jeulin 1991; Dirrenberger et al. 2014)

Infinite cylinders of radius $R$ around isotropic Poisson lines, with $L_V$ the mean
fibre length per unit volume.

* **Number of lines hitting a convex body** $B$: Poisson with mean $L_V\,\mathbb{E}_\omega[|\Pi_\omega B|] = L_V\,S(B)/4$,
  where $\Pi_\omega$ is the projection onto the plane orthogonal to $\omega$. For the
  cube of edge $L$, $\bar N = L_V \cdot 6L^2/4$, which is eq. (9) of Dirrenberger et al.
  (2014) with $\theta = L_V/\pi$, the intensity of the lines of Jeulin (2021, Eq. 6.44; the
  book's other chapters scale it otherwise).
* **Volume fraction:** $p = 1 - \exp(-L_V\,\pi R^2) = 1 - \exp(-\theta\pi^2R^2)$.
* **Specific surface:** $S_V = 2\pi R\, L_V\, q$.
* **Covariance.** The lines hitting $\{x, x+h\}\oplus B_R$ are those whose projection meets
  two disks of radius $R$ whose centres are $|h|\sin\beta$ apart, $\beta$ being the angle
  between $h$ and the line. Averaging over isotropic directions ($\cos\beta$ uniform on
  $[0,1]$) gives
  $Q(h) = q^2 \exp\left(L_V\,\mathbb{E}_\beta\left[\mathrm{lens}(|h|\sin\beta)\right]\right)$,
  where $\mathrm{lens}(d) = 2R^2\arccos\frac{d}{2R} - \frac d2\sqrt{4R^2-d^2}$ is the area
  of the intersection of the two disks.
* **Long-range correlations.** $C(h) - p^2 \sim h^{-2}$, so the integral range is
  infinite and $D^2(V) \propto V^{-2/3}$ (Jeulin 2011).

**Generation.**

1. Take the ball of radius $\rho = \tfrac12\mathrm{diag} + R$ around the box.
2. Draw $N \sim \mathcal P(L_V\pi\rho^2)$ lines with uniform directions, through
   uniform points of the disk of radius $\rho$ orthogonal to each direction (these are
   the isotropic uniform lines hitting the ball).
3. Keep the lines that hit the box dilated by $R$, and clip them to it.

The directions may follow any law (`orientation`, as in `cross_linked_fibers`): the
projection of the ball is the same disk for every direction, so that step 2 holds, and
$p = 1 - e^{-L_V\pi R^2}$, $S_V$ unchanged; the axes crossing the box number on average
$L_V\sum_k A_kE|u_k|$ ($A_k$ the area of the faces normal to the axis $k$, $S/4$ isotropic).

**Polydisperse fibres.** With radii $R$ of a law, drawn independently of the lines, a
line of radius $R$ meets a convex body $K$ when its projection meets the projection of
$K \oplus B_R$; averaging over $R$, $p = 1 - e^{-L_V \pi \mathbb E[R^2]}$,
$S_V = 2\pi\,\mathbb E[R]\,L_V\,q$, $T(B_r) = 1 - e^{-L_V\pi\,\mathbb E[(R + r)^2]}$
($\mathbb E[(R+r)^2] = \mathbb E[R^2] + 2r\,\mathbb E[R] + r^2$: the variance of the radii
raises the capacity above that of their mean), the segments $T = 1 -
e^{-L_V(\pi\mathbb E[R^2] + 2\,\mathbb E[R]\,l\,\mathbb E|\sin g|)}$, and the covariance
$Q(h) = q^2\exp\left(L_V\,\mathbb E_{\beta,R}\left[\mathrm{lens}_R(|h|\sin\beta)\right]\right)$
with $q = e^{-L_V\pi\mathbb E[R^2]}$. The ball of the generation takes the largest radius.

**Covariances of oriented fibres** (`PoissonFibers.covariance`,
`BooleanCylinders.covariance`; Peyrega et al. 2009, 2011; Peyrega & Jeulin 2013). In addition,
the covariances of the fibre systems for any law of the axes:
isotropic, aligned, planar, β, girdle, von Mises–Fisher (`{type: von_mises_fisher,
kappa, axis}`, density $\kappa e^{\kappa\cos t}/4\pi\sinh\kappa$, drawn by inversion as the
steps of the curved fibres) and mixtures (§23). For a Boolean model of grains $K'$ of
intensity θ,

$$Q(h) = P(x, x + h \notin A) = e^{-\theta E\mu(K' \cup (K' + h))} = q^2e^{\theta E[K(h)]}
= q^{2 - r(h)}, \qquad C(h) = 1 - 2q + Q(h),$$

$r = E[K]/E[V]$ the normalized covariogram (Peyrega et al. 2009, eq. 5; 2013, eq. 28), the
mean over the sizes and axes $u$ of the grains for the vector $h$, $b$ the angle between
$h$ and $u$:

* Poisson lines of length density $L_V$ (a grain per unit length of line): $Q(h) =
  q^2\exp(L_V E_u[\mathrm{lens}(|h|\sin b)])$, the lines of direction $u$ hitting
  $\{x, x + h\} \oplus B_R$ crossing two disks $|h|\sin b$ apart in the plane normal to
  $u$ (above for isotropic lines, unchanged);
* cylinders of radius $r$ and length $l$ (flat caps): $K(h) = (l - |h\cdot
  u|)_+\,\mathrm{lens}_r(|h \times u|)$ (Peyrega et al. 2009, eq. 15, their longitudinal
  covariogram of transversely isotropic wood fibres), the expectations over the lengths
  and radii apart: $E(l - a)_+$, what the lengths have beyond $a$, from every length of a list
  or from 256 nodes of a law (`distributions.mean_beyond`), and the sums of §1 over the radii;
* spherocylinders: a fibre is what two half-infinite fibres, one from each end, share.
  With $a = |h\cdot u|$ and $d = |h \times u|$ in units of $r$, the two halves that face
  each other in $K$ and $K + h$ share $(l - a)_+\,\mathrm{lens}(d) + g((a - l)_+, d)$, $g(c,
  d)$ being the volume common to two round ends whose centres are $c$ apart along their
  axes. The two outer ends cut off a part of it when $a < 1$, whatever the length: the one
  that they cut off a ball ($l = 0$), $g(a, d) - v(\sqrt{a^2 + d^2})$, $v$ the lens of two
  balls. Hence $K(h) = r^3[(l - a)_+\,\mathrm{lens}(d) + g((a - l)_+, d) - g(a, d) +
  v(\sqrt{a^2 + d^2})]$, with one function of two numbers. For $c \ge 1$ the ends are balls,
  $g(c, d) = v(\sqrt{c^2 + d^2})$; otherwise $g(c, d) = 2\int_{c/2}^1 \mathrm{lens}(d;
  \sqrt{1 - z^2}, \sqrt{1 - (c - z)_+^2})\,dz$, the integral along the axes of the lens of
  the two sections from the middle, where they are equal, $\mathrm{lens}(d; \rho_1, \rho_2)
  = \rho_1^2\arccos\frac{d^2 + \rho_1^2 - \rho_2^2}{2d\rho_1} + \rho_2^2\arccos\frac{d^2 +
  \rho_2^2 - \rho_1^2}{2d\rho_2} - \frac12\sqrt{(\rho_1 + \rho_2 - d)(d + \rho_1 -
  \rho_2)(d - \rho_1 + \rho_2)(d + \rho_1 + \rho_2)}$ (the smaller disk when it lies in the
  other). It is tabulated once, by Gauss–Legendre over the pieces that end where the sections
  become tangent, and read by a cubic spline, within $2\cdot10^{-5}$. Its expectation takes every
  pair of a radius and a length: 128 radii at the most, and for each of them the lengths within
  a quarter of it of each other as two (§1, lists of measured sizes). The lengths beyond $a$ count
  by their number and their sum, those down to $2r$ below it by the ends that face each other,
  and the others not at all.

The mean over the axes depends on the angle $b$ only (`orientations.angle_weights`). For the means
of smooth functions of the axis, every law has a quadrature (`quadrature(n)`, weights summing to 1):
Gauss–Legendre in $\cos t$ times $2n$ azimuths for isotropic axes; the quantiles
$c = u/\sqrt{\beta^2(1 - u^2) + u^2}$ of $|\cos t|$ at Gauss–Legendre nodes $u$ of [0, 1] for the β
law, both signs; the angle of the girdle over $\pi/2 \pm 8\sigma$ weighted by its density; the
quantiles $w = 1 + \ln(u + (1 - u)e^{-2\kappa})/\kappa$ of $\cos t$ for von Mises–Fisher; azimuths
in the plane; the rules of the components weighted for mixtures (the default of a new law: $8n^2$
axes drawn from a fixed seed). What two points share is not smooth: at a distance $|h|$ of many
radii, the fibres within the angle $2r/|h|$ of $h$; for platelets, those whose axis is within
$l/|h|$ of the plane normal to $h$. The angles are therefore taken at nodes $x$ that gather at every
scale, down to a millionth, at both ends of each interval $[x_0, x_1]$: equal steps of
$\ln\frac{x - x_0}{x_1 - x}$. For isotropic axes, 375 angles $b$ of $[0, \pi/2]$ weighted by
$\sin b$. For the others, the axes in polar coordinates about $h$, weighted by the density of the
law, the angle $b$ and the azimuth at such nodes, down to far below the width of the law: the
intervals end at 0, at $\pi/2$, at the angles from $h$ to the axis of the law and to the plane
normal to it, and at the azimuths of this axis and of this plane; beyond a thousand, the angles
close to each other count for two.

Without a direction, $Q$ (not $K$) is averaged over the directions of $h$
(`orientations.means_by_direction`): the covariance of a uniform direction.
$E_{r,l}[K(|h|\cos b, |h|\sin b)]$ is tabulated once at 187 angles of $[0, \pi/2]$ gathered in the
same way (cubic interpolation). For one law, the mean $m$ over the axes varies with the angle of $h$
to its axis alone, the fastest near the axis and near the plane normal to it: these 187 angles
again. For a mixture (cross-plies), $m = \sum_i m_i$, one such function for each law. With $c_i$
what the others share at the axis of the law $i$ (their mean over the plane normal to it for a law
whose axes gather there), the mean of $f(m)$, $f(x) = e^x - 1$, is the sum of those of $f(m_i +
c_i)$, integrals over one angle, and of that of what remains, $f(m) - \sum_i f(m_i + c_i)$, which is
small where $m$ varies the fastest: over 2000 directions spread evenly, and 34 rings of 12 about
each axis, each $e^{1/4}$ times closer to it than the one before. The laws beyond the sixteen of the
greatest shares count in $m$ only. For axes without a law of their own (`measured`, a law of the
user), 12 azimuths at 24 angles to their main axis.

The integral range of Boolean fibres is that of §1, the function $e^x - 1 - x$ averaged over the
directions in the same way; it tends to $E[V^2]/E[V]$ as $p \to 0$ (to $5\cdot10^{-7}$); 22.85 for
isotropic cylinders ($r = 1$, $l = 8$, 0.2), 26.61 spherocylinders, 23.2 and 27.1 aligned. Checked,
against integrals written apart (the axes in polar coordinates about $h$, or in the frame of the
plies): the integral ranges of 40 β, von Mises–Fisher, girdle and isotropic laws drawn at random,
nearly aligned and nearly planar ones among them, for lengths of 0.1 to 1000 radii and fractions of
0.02 to 0.99, within 0.03 %, and of isotropic platelets of 0.001 to 0.3 radii, within 0.07 %; for
lognormal radii and lengths whose standard deviations are their means, within 0.015 %; isotropic
spherocylinders of 0.3, 3 and 20 radii, within $10^{-5}$; cross-plies of aligned fibres (0/90, ±45,
±20, 0/90/±45) of 10, 50 and 200 radii at fractions of 0.1 to 0.9, within 0.003 %; platelets of 0.2
radii in cross-plies, within 0.05 % (of 0.05 radii, 0.5 % at a fraction of 0.9). The covariance
along the axis of aligned fibres, against closed forms, within $1.2\cdot10^{-5}$; along random
directions, 700 β, von Mises–Fisher and girdle laws of fibres and platelets of 0.05 to 100 radii,
half of the values within $3\cdot10^{-7}$ of $C - p^2$ and all of them, where it is above 5 % of
$pq$, within 0.25 %; averaged over the directions, of the same 40 laws within 0.35 % of $C - p^2$
down to $10^{-6}$ of $pq$, of cross-plies within 0.2 % up to 80 radii, and of isotropic lines up to
3000 radii, within 0.05 %; the mean covariograms of lists of 33 to 2000 lengths, against the sums
over every one, within $1.5\cdot10^{-5}$ of the mean volume; the moments $E[u_x^2]$, $E[u_z^2]$,
$E|u_xu_y|$ of every rule within $10^{-3}$ of $4\cdot10^5$ draws; $K(0) = V$; across the axis
$l\,\mathrm{lens} + $ the covariogram of the ball, along it a capsule of length $l - a$ then the
lens of two balls (both to $10^{-12}$); every other shift within $2\cdot10^{-5}r^3$ of an adaptive
integral of the lens of the sections, for lengths of 0, 0.4, 1.4 and 7 radii; $\int K(h)\,dh = V^2$
to $5\cdot10^{-6}$ (both caps); an oblique shift within 0.04 % of $4\cdot10^6$ points drawn in the
capsule.
Measured against realizations, the closed form evaluated at the fraction of each one
(which removes the fluctuation of the number of fibres): spherocylinders ($r = 1$, $l =
8$, 0.2, β = 0.3 about (1, 1, 1), four periodic boxes of $120^3$ voxels of 0.2), the
mean residuals along x, y, z and the mean fibre axis (1, 1, 1) (lags of $\sqrt3$ voxels)
at most 0.0022, 0.0021, 0.0014 and 0.0026 (flat caps 0.0020, 0.0023, 0.0017, 0.0028),
where the axis departs from the faces by 0.02; Poisson lines ($R = 1$, 0.16, twelve
windows of $120^3$ voxels of 0.25): von Mises–Fisher κ = 4 about (1, 1, 1), 0.0021 along
the axes and 0.0008 along the mean axis, the girdle σ = 0.4 about z 0.0010, 0.0006 and
0.0016 along x, y, z (standard errors 0.001), where $C(1.25)$ is 0.0865 along x and 0.0647
along z. The curves of the interface draw the closed form along each axis.
