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
  and radii apart (the sums of §1 for random radii, with $n = 32$ for each);
* spherocylinders: $K(h) = \int \mathrm{lens}(|h \times u|; \rho(z), \rho(z - |h\cdot
  u|))\,dz$, the sections of the two grains at the height $z$ along their axes being
  disks of the radii of the profile, $r$ along the axis and $\sqrt{r^2 - z^2}$ over the
  caps, $\mathrm{lens}(d; \rho_1, \rho_2) = \rho_1^2\arccos\frac{d^2 + \rho_1^2 -
  \rho_2^2}{2d\rho_1} + \rho_2^2\arccos\frac{d^2 + \rho_2^2 - \rho_1^2}{2d\rho_2} -
  \frac12\sqrt{(\rho_1 + \rho_2 - d)(d + \rho_1 - \rho_2)(d - \rho_1 + \rho_2)(d + \rho_1 +
  \rho_2)}$ (the smaller disk when it lies in the other). It is twice the integral from the
  middle, where the two sections are equal, by Gauss–Legendre (24 nodes) over the pieces
  between the ends of the axes and of the caps, exact on the cylinders. A length beyond
  $|h\cdot u|$ only adds $(l - |h\cdot u|)\,\mathrm{lens}_r(|h \times u|)$: for random
  lengths, one integral serves all of these, and those of the shorter axes, whose caps face
  each other, are few.

The mean over the axes depends on the angle $b$ only (`orientations.angle_weights`). Every
law has a quadrature (`quadrature(n)`, weights summing to 1): Gauss–Legendre in $\cos t$
times $2n$ azimuths for isotropic axes; the quantiles $c = u/\sqrt{\beta^2(1 - u^2) +
u^2}$ of $|\cos t|$ at Gauss–Legendre nodes $u$ of [0, 1] for the β law, both signs; the
angle of the girdle over $\pi/2 \pm 8\sigma$ weighted by its density; the quantiles $w =
1 + \ln(u + (1 - u)e^{-2\kappa})/\kappa$ of $\cos t$ for von Mises–Fisher; azimuths in the
plane; the rules of the components weighted for mixtures (the default of a new law:
$8n^2$ axes drawn from a fixed seed). For isotropic axes $\cos b$ is uniform (128
Gauss–Legendre nodes); otherwise the angles of the axes of the rule are gathered on a
uniform grid of 193 angles of $[0, \pi/2]$ (linear interpolation), on which
$E_{r,l}[K(|h|\cos b, |h|\sin b)]$ is tabulated once. Without a direction, $Q$ (not $K$)
is averaged over the directions of $h$ (72 of a half sphere): the covariance of a
uniform direction, from which the integral range of Boolean fibres follows, $A_3 =
\frac{4\pi}{pq}\int h^2(\bar C(h) - p^2)\,dh$ (96 distances up to the largest extent), which
tends to $E[V^2]/E[V]$ as $p \to 0$ (to $5\cdot10^{-6}$ isotropic, $3$ to
$7\cdot10^{-4}$ for a β law: the grid of angles); 22.85 for isotropic cylinders ($r = 1$,
$l = 8$, 0.2), 26.61 spherocylinders. Checked: the moments $E[u_x^2]$, $E[u_z^2]$,
$E|u_xu_y|$ of every rule within $10^{-3}$ of $4\cdot10^5$ draws; $K(0) = V$; across the
axis $l\,\mathrm{lens} + $ the covariogram of the ball (to $10^{-5}$: the tangent sections
are the kink left), along it a capsule of length $l - a$ then the lens of two balls (to
$10^{-10}$); $\int K(h)\,dh = V^2$ to $4\cdot10^{-6}$ (both caps); an oblique shift within
0.04 % of $4\cdot10^6$ points drawn in the capsule; isotropic lines exactly as before.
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
