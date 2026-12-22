# 194. Properties in every direction: elastic moduli, waves, second- and third-order tensors (`homogenization.directional`)

A tensor property gives a scalar along each unit direction $n$; drawn as the surface of the
points $|f(n)|\,n$, it is a sphere for the Young's modulus of an isotropic solid and shows
the anisotropy of the others (Nye 1957). The module computes these scalars, their surfaces,
their sections in a plane and their extremes with the directions where they occur.

**Notation.** A stiffness or compliance is given in morphoGen's Voigt notation (order 11 22
33 23 31 12, engineering shears: $S_{44} = 1/G_{23}$), in Mandel's (the orthonormal basis of
the symmetric tensors, $C_M = W C_V W$, $S_M = W^{-1} S_V W^{-1}$, $W = \mathrm{diag}(1, 1,
1, \sqrt2, \sqrt2, \sqrt2)$; Mehrabadi & Cowin 1990) or as the fourth-order tensor, and is
kept in Mandel's notation, where the double contraction of two symmetric tensors is the dot
product of their vectors. A plane stiffness is $3 \times 3$ (11 22 12).

**Elastic moduli.** With $N = n \otimes n$ and $m$ a unit vector normal to $n$:

$$
E(n) = \frac{1}{N : S : N}, \qquad \beta(n) = N : S : I, \qquad
G(n, m) = \frac{1}{4 S_{ijkl} n_i m_j n_k m_l}, \qquad
\nu(n, m) = -E(n)\, (m \otimes m) : S : N .
$$

$E$ is the stress over the strain along $n$ under a uniaxial stress along $n$, $\beta$ the
contraction along $n$ under a unit pressure (negative where the material extends: negative
linear compressibility, Baughman et al. 1998b), $G$ the shear modulus of the planes normal
to $n$ sheared along $m$, $\nu$ the contraction along $m$ over the extension along $n$. Both
$G$ and $\nu$ are quadratic forms of $m$: $1/(4G) = m \cdot A\, m$ with $A_{jl} = S_{ijkl}
n_i n_k$, and $\nu = -E\, m \cdot B\, m$ with $B_{ij} = S_{ijkl} n_k n_l$. On the circle of the
$m$ normal to $n$, of basis $(a, b)$, a quadratic form takes the values of the $2 \times 2$
matrix $\begin{pmatrix} a A a & a A b \\ b A a & b A b \end{pmatrix}$, between its
eigenvalues $a_1 \le a_2$, at its eigenvectors: the least and largest $G$ and $\nu$ over
$m$ and their second directions are exact, without a sampling of $m$. Their means over the
circle are in closed form too: $\frac{1}{2\pi}\int d\theta / (a_1 \cos^2\theta + a_2
\sin^2\theta) = 1/\sqrt{a_1 a_2}$, so that the mean shear modulus is $1/(4\sqrt{a_1 a_2})$,
and the mean of a quadratic form is half the trace, so that the mean Poisson's ratio is
$-E\,(\mathrm{tr}\,B - n B n)/2 = (1 - E\beta)/2$, which is $\nu$ for an isotropic solid.
In a plane, $m$ is the normal to $n$ in the plane and $G$, $\nu$ are single valued.

For cubic crystals, $1/E(n) = S_{11} - 2 S_0 (n_1^2 n_2^2 + n_2^2 n_3^2 + n_3^2 n_1^2)$ with
$S_0 = S_{11} - S_{12} - S_{44}/2$, and $1/G(n, m) = S_{44} + 4 S_0 \sum_i n_i^2 m_i^2$
(Nye 1957): $G$ lies between $C_{44}$ and $(C_{11} - C_{12})/2$ (Hayes & Shuvalov 1998).
Stretched along $[110]$, the contraction along $[1\bar10]$ is

$$
\nu([110], [1\bar10]) = \frac{(C_{11} + 2C_{12})(C_{11} - C_{12}) - 2 C_{11} C_{44}}
{(C_{11} + 2C_{12})(C_{11} - C_{12}) + 2 C_{11} C_{44}},
$$

negative for most cubic metals (Baughman et al. 1998a): with the constants of the library,
$-0.136$ for copper, $-0.068$ for nickel, $-0.053$ for iron, $-0.092$ for silver and $-0.032$
for gold; $0.27$ for aluminium, $0.28$ for tungsten, $0.61$ for niobium, $0.062$ for silicon
and $0.008$ for diamond.

**Waves.** With a density $\rho$, a plane wave $u = p\, e^{i(\omega t - k\, n \cdot x)}$
solves the Christoffel equation $\Gamma(n)\, p = \rho v^2 p$, $\Gamma_{ik} = C_{ijkl} n_j n_l$
(Musgrave 1970): its three eigenvalues give the phase velocities, sorted by speed (p, the
fastest, quasi-longitudinal in common solids; s1 and s2), and their slownesses $1/v$. The
group velocity of a mode of unit polarization $p$, the gradient of $\omega(k) = |k|\,v(k/|k|)$,
is $V_j = C_{ijkl}\, p_i p_k n_l / (\rho v)$, with $V \cdot n = v$; the power flow angle is
the angle between $V$ and $n$, computed as $\mathrm{atan2}(|V \times n|, V \cdot n)$ to keep
its precision near zero. Moduli in GPa and densities in g/cm³ give speeds in km/s.

**Second- and third-order tensors.** A symmetric second-order tensor $K$ (thermal and
electrical conductivities, permeability, diffusivity, permittivity, magnetic permeability,
thermal expansion) gives $k(n) = n \cdot K\, n$, its extremes its least and largest
principal values along their axes, and the transverse part $|K n - k(n)\, n|$ (the flux
normal to a gradient along $n$), at most $(k_3 - k_1)/2$. A third-order tensor $d_{kij}$
symmetric in $ij$ (piezoelectric, piezomagnetic) gives the longitudinal coefficient $d(n) =
d_{kij} n_k n_i n_j$, the strain along $n$ of a unit field along $n$ (odd in $n$), and the
transverse one $d_{kij} n_k m_i m_j$, a quadratic form of $m$ handled as $G$ and $\nu$
(Nye 1957). Its $3 \times 6$ matrix in the strain form $d$ gives engineering shears, $d_{k4}
= 2 d_{k23}$; in the stress form $e$, $e_{k4} = e_{k23}$.

**Surfaces, sections and extremes.** The surfaces are evaluated on the vertices of an
icosahedron whose triangles are cut in four $s$ times ($10 \cdot 4^s + 2$ vertices: 10 242,
about 2 degrees apart, for $s = 5$), the sections on the directions $\cos t\, a + \sin t\, b$
of a plane of axes $a$, $b$. The extremes start from the $10 \cdot 4^4 + 2 = 2562$ sampled
directions: their local extremes (better than all their neighbours on the triangles),
distinct up to the sign of $n$ for the even quantities, the eight best of them refined
together by a compass search on the sphere (Kolda, Lewis & Torczon 2003): about each
direction, the best of eight directions at the angle $h$ from it, $\cos h\, n + \sin h\, t$
with $t$ turning in the tangent plane (the stencil turned by half its angle every other
step), is taken when it improves the value by more than $10^{-15}$ of its scale, $h$
doubling up to the spacing of the samples, and $h$ is halved otherwise, down to $10^{-10}$
rad; the best direction is kept. The search needs no derivative and goes on across the
kinks of the quantities where two eigenvalues cross.

**Anisotropy.** The universal anisotropy index $A_U = 5G_V/G_R + K_V/K_R - 6$ (Ranganathan &
Ostoja-Starzewski 2008, §27), the Zener ratio $2C_{44}/(C_{11} - C_{12})$ of the mean cubic
part (Zener 1948; with whether the tensor is cubic in its axes), the log-Euclidean index
$A_L = \sqrt{\ln^2(K_V/K_R) + 5\ln^2(G_V/G_R)}$ (Kube 2016), and the ratios of the largest
to the least Young's and shear moduli.

Validated in `tests/test_directional.py`: the vertices of the sphere (counts, Euler's
relation, outward triangles, area within 0.2 % of $4\pi$); an isotropic solid a sphere for
every quantity ($E$, $\beta = 1/3K$, $G$ and $\nu$ constant over $m$, the speeds
$\sqrt{(\lambda + 2\mu)/\rho}$ and $\sqrt{\mu/\rho}$, no power flow, $A_U = A_L = 0$); copper
and niobium against the closed forms of $E$ along $\langle100\rangle$, $\langle110\rangle$,
$\langle111\rangle$ (to $10^{-12}$) and of the bounds of $G$; the signs of
$\nu([110], [1\bar10])$ of ten cubic crystals of the library and Baughman's closed form; a
hexagonal crystal against the closed forms of transverse isotropy; the four notations of a
stiffness; rotations and the orientations of crystals against `rotate_stiffness`; the ranges
and means over $m$ against 3600 directions; the speeds of copper along $[100]$, $[110]$ and
$[111]$ and their polarizations; the group velocities of a tensor without symmetry against
the centred differences of $\omega(k)$; quadrics of turned axes; the longitudinal coefficients
$d_{11} \cos 3\varphi$ of the class 32 and $\cos t\,((d_{31} + d_{15})\sin^2 t + d_{33}\cos^2
t)$ of the class 6mm; on tensors without symmetry, the extremes at least as good as the 40 962
directions of a finer sphere and as 4000 random directions within 3 degrees of their own;
the plane moduli against the plane strain closed forms and `directional_modulus`; the
surfaces written as .vtp, .vtu and .ply and read back (by VTK where it is installed); the
stiffness of a laminate homogenized by FFT, its moduli along the axes those of its
engineering constants; the figures and the command `morphogen directional`.
