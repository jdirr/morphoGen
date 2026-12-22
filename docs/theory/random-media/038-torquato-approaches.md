# 38. Torquato's approaches: dense packings, cherry-pit spheres, reconstruction and descriptors

After Torquato's *Random Heterogeneous Materials* (2002).

**Dense packings of hard spheres** (`hardcore_spheres`, `method: lubachevsky_stillinger`;
Lubachevsky & Stillinger 1990). Random sequential addition saturates near 0.38 for
equal spheres (§3). Beyond, the spheres of a hard-sphere fluid grow: an event-driven
molecular dynamics in a periodic box, the radii $r_i(t) = s(t)\rho_i$ growing linearly,
$s(t) = s_0 + \gamma t$, from the positions of a random sequential addition of the
spheres shrunk to a fraction of at most 0.25, the largest first (drawn late among
polydisperse spheres, a large one may find no room left), with Gaussian velocities of
the mean radius per unit time. Two spheres at the offset $d$ and the relative velocity $u$ touch when
$|d + u\tau| = (\sigma + \dot\sigma\tau)$, $\sigma = s(\rho_i + \rho_j)$, $\dot\sigma =
\gamma(\rho_i + \rho_j)$: the smallest positive root of $a\tau^2 + 2b\tau + c = 0$, $a =
u\cdot u - \dot\sigma^2$, $b = d\cdot u - \sigma\dot\sigma$, $c = d\cdot d - \sigma^2$,
computed as $c/(-b + \sqrt{b^2 - ac})$. At a contact the normal relative velocity $u_n$
becomes $2\dot\sigma - u_n$: momentum is kept and the gap opens as fast as it closed,
which heats the fluid; its velocities are rescaled to the initial temperature after every
$5n$ events. Each sphere has one event, its next collision or the crossing of a face of
its cell (cells of edge at least the largest final diameter), kept in a binary heap;
collision counts discard the predictions made stale by the collisions of the partners,
and the positions are updated lazily. The growth stops when the spheres reach their
radii, plus half the minimal gap (the fraction is that of the radii, exact), or the
generation fails when the packing jams first (the scale grows by less than $10^{-10}$ of
itself over four rounds of $5n$ events). The rate $\gamma$ is the growth of the radii per
unit time over the thermal speed: fast growths jam random packings, slow ones let equal
spheres order. Measured (1000 equal spheres): 0.60 in 320 events per sphere (1.1 s), jams
at 0.641 for $\gamma = 0.01$, 0.647 for 0.002 and 0.620 for 0.05 (the maximally random jammed
state is near 0.64, Torquato, Truskett & Debenedetti 2000); lognormal radii of
coefficient of variation 0.2 jam at 0.651; about $3\cdot10^5$ events per second. Tested:
no overlap beyond $10^{-12}$ of the radius (the cell lists against all the pairs), the
fraction on voxels, the contact peak of $g(r)$, the minimal gap, jamming, non-periodic
samples.

**Penetrable spheres with impenetrable cores** (`penetrable_spheres`; the cherry-pit, or
penetrable-concentric-shell, model of Torquato 1984). Each sphere of radius $R$ has a core
of radius $\lambda R$ that no other core overlaps: the cores are placed by random
sequential addition (or grown by the algorithm above), the shells interpenetrate.
$\lambda = 0$ gives independent centres, $\lambda = 1$ hard spheres. With the reduced density
$\eta = \rho E[V]$, the fraction of the cores is $\lambda^3\eta$, and that of the union lies
between $1 - e^{-\eta}$ (fully penetrable) and $\eta$ (hard spheres), both reached at the
limits. Tested: the two limits on voxels, the cores of $\lambda = 0.5$ apart and the fraction
between the bounds (0.506 for $\eta = 0.6$, between 0.451 and 0.6), cores packed to 0.47
(beyond random sequential addition) by the growth.

**Stochastic reconstruction** (`reconstruction`; Yeong & Torquato 1998). A periodic
lattice of cells of edge `cell_size`, of the volume fraction of the target (the cells of
phase 1 drawn at random), is annealed: swaps of a cell of phase 1 and a cell of phase 0,
accepted by Metropolis' rule for
$$E = \sum_a\sum_{r=1}^{R}\big(S_a(r) - S^*_a(r)\big)^2 +
w\sum_a\sum_{r=1}^{R}\big(L_a(r) - L^*_a(r)\big)^2,$$
the two-point probability $S$ and the lineal-path function $L$ of phase 1 along the axes
$a$ of the lattice. Removing phase 1 at the position $i$ of a line removes the pairs
$I(i+r) + I(i-r)$ at the lag $r$, and a run of $l$ cells of phase 1 holds $(l - r)_+$
segments of $r + 1$ cells: a swap changes the counts of the two lines of each axis
through its cells only, by the runs on both sides of each cell, so that its energy costs
$O(R)$ per axis. The temperature starts where half the swaps that raise the energy are
accepted and is multiplied by `cooling` after every tenth of a sweep; the annealing stops
when the energy falls below the tolerance, or after a sweep without an accepted swap.
The targets: a Debye random medium, $S_2(r) = p^2 + p(1-p)e^{-r/a}$ (Debye, Anderson &
Brumberger 1957; specific surface $-4S_2'(0) = 4p(1-p)/a$, integral range $8\pi a^3$); a
realization of another model on the same lattice; or an image file, its descriptors
measured at its voxels and interpolated at the lags of the lattice. A section (an image one
voxel thick) gives the mean of its two axes to the third, the medium taken as isotropic: a
volume from a section, as Yeong & Torquato (1998, part II) reconstructed a Fontainebleau sandstone
from one slice of its tomography (beyond its half size, a target is that of an
uncorrelated medium, `p^2` and 0, which a section would otherwise give the third axis at
every lag). Measured on $32^3$
cells: a Debye medium ($p = 0.3$, $a$ two cells) reaches its $S_2$ to $10^{-4}$ (the energy
from $7\cdot10^{-2}$ to $5\cdot10^{-9}$, 4 s); a Boolean model of spheres reconstructed from its
$S_2$ alone has its $S_2$ to $10^{-4}$ but a lineal-path function off by 0.016, both to
$10^{-4}$ with $w = 1$ — $S_2$ does not determine a microstructure.

**Stealthy hyperuniform germs** (`voronoi`, `germs: stealthy`; Uche, Stillinger &
Torquato 2004, Batten, Stillinger & Torquato 2008). A point pattern is hyperuniform when
its structure factor vanishes as $k \to 0$, stealthy when it vanishes on a ball $0 < |k| \le
K$. Its $n$ points in a periodic box are moved from uniform random positions to a ground
state of $\Phi = \sum_{k \in Q}|\rho(k)|^2$, $\rho(k) = \sum_j e^{ik\cdot x_j}$ on the wave vectors $k =
2\pi m/L$ of the box with $0 < |k| \le K$, one of each pair $\pm k$; the gradient is $\partial\Phi/\partial
x_j = 2\sum_k k\,(\operatorname{Im}\rho(k)\cos k\cdot x_j - \operatorname{Re}\rho(k)\sin k\cdot x_j)$
(L-BFGS). The complete shells of wave vectors up to $\chi\cdot 3(n - 1)$ are constrained,
$\chi$ the stealthiness: ground states are disordered for $\chi < 1/2$. Measured: $S(k)$
below $10^{-27}$ on the constrained wave vectors (200 points in 0.2 to 0.6 s, 1000 in
19 s); the Voronoi cells of 300 such germs at $\chi = 0.3$ have volumes of coefficient of
variation 0.038, against 0.4245 for Poisson germs (0.4239 in theory): disordered but
nearly as regular as a crystal. Non-periodic samples take the stealthy germs of the
enlarged window, a fixed number of them.

**Descriptors** (`analysis.correlation`). The lineal-path function $L(z)$ (Lu & Torquato
1992), the probability that a segment lies in the phase, along the axes, from the runs of
the lines ($L(0) = p$; for the pores of a Boolean model of spheres, $(1-p)e^{-\theta\pi R^2
z}$, measured to 0.003 on $128^3$ voxels); the two-point cluster function $C_2(r)$
(Torquato, Beasley & Chiew 1988), the probability that two points lie in the same
cluster (face-connected, merged across periodic faces), $C_2 \le S_2$; the pore-size
function (Prager 1963), the law of the distance $\delta$ from a point of a phase to the other
phase: its exceedance $F(\delta)$, density and moments, $\delta$ the distance between voxel
centres less half a voxel — exact for interfaces along the axes, of the first order
otherwise (the pores of a Boolean model of spheres, $F(\delta) = e^{-\theta\frac43\pi((R +
\delta)^3 - R^3)}$, have a mean pore size 4 % low for spheres of 6.4 voxels); and, for point
patterns in periodic boxes, the radial distribution function $g(r)$ and the structure
factor $S(k) = |\sum_j e^{-ik\cdot x_j}|^2/N$ on the wave vectors of the box (separable along
the axes), whose limit $S(k \to 0) = 0$ defines hyperuniformity (Torquato & Stillinger
2003): 1 for Poisson points, $2\cdot10^{-28}$ for a cubic lattice below its first Bragg peak.
