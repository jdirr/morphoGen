# 9. Representative volume element

Following Matheron (1971), Kanit et al. (2003) and Lantuéjoul (1991):

* ergodic random function with finite integral range:
  $D_Z^2(V) = D_Z^2\,\frac{A_3}{V}$ for $V \gg A_3$, with
  $A_3 = \frac1{D_Z^2}\int \overline{W}_2(h)\,dh$;
* generalized scaling law: $D_Z^2(V) = D_Z^2\left(\frac{A_3^*}{V}\right)^\gamma = K\,V^{-\gamma}$;
* point variance: $D_Z^2 = p(1-p)(Z_1 - Z_2)^2$ for two phases, and
  $\sum_i P_i (Z_i - \bar Z)^2$ for several (Yang et al. 2019);
* with $n$ realizations, $\varepsilon_{rel} = \frac{2 D_Z(V)}{\bar Z\sqrt n}$, hence
  $V_{RVE} = \left(\frac{4K}{\varepsilon_{rel}^2\bar Z^2 n}\right)^{1/\gamma}$ and
  $n = \frac{4K}{\varepsilon_{rel}^2 \bar Z^2 V^\gamma}$.

The fit is done by least squares on $\log D^2 = \log K - \gamma\log V$, with $\gamma$
free or imposed, on a chosen range of volumes, without the sizes whose values are all equal, to
round-off: they have no scatter. $\bar Z$ is the mean at the largest volume.

**Window method.** Means over non-overlapping cubic windows of a large sample replace
independent realizations. For a window of edge $a$ the exact variance is
$\frac{1}{a^3}\int (C(h) - p^2)\prod_i (1 - |h_i|/a)_+\,dh$; it reaches the asymptotic
form only when $a$ is much larger than the correlation length. The tests check
`window_statistics` against this formula for the Boolean model of spheres. Across a planar
image ($n_z = 1$) the windows are squares, their measure is their area $A$, and the reports
give their edges, and those of the RVE sizes, as $A^{1/2}$ (a cube's as $V^{1/3}$). So are the
realizations of an ensemble of planar samples (sections, meshes of the plane, plates), with
$D_Z^2(A) = D_Z^2\,A_2/A$ and $A_2 = \frac1{D_Z^2}\int (C(h) - p^2)\,dh$ over the plane of a
section: another integral than $A_3$, the one that the models give, which their reports leave
out.

**Shifted tilings** (`shifts`). On a periodic image, the windows tile it from its origin
(the remainder left out) and, with `shifts` $= m > 1$, also from the offsets
$\lfloor k w / m\rfloor$, $k < m$, along each axis, all their combinations: $T \le m^3$
tilings of cubes ($m^2$ of squares), wrapping around the image. Each tiling is a
translate of the first on the torus, so that by stationarity its windows have the joint law
of the unshifted ones, and its variance $s_t^2$ the law of theirs. The estimators:

* the mean over all the windows of all the tilings, that of the tiling means, each the
  image mean when its edges are multiples of $w$ (exactly so on dyadic indicators);
* $D_Z^2(V)$, the variance pooled within the tilings,
  $\sum_t \sum_{k \in t} (Z_k - \bar Z_t)^2 / \sum_t (n_t - 1)$, with $n$ windows in each
  the mean of the $s_t^2$: of the expectation of the variance of one tiling — unbiased under
  the hypothesis that makes that one unbiased, its windows uncorrelated ($V \gg A_3$) —
  and of a smaller scatter (windows of $4^3$ independent voxels on 200 images of $32^3$:
  the mean $0.999\,D_Z^2(V)$, the standard deviation 0.70 times that of one tiling with
  $m = 2$, 0.55 with $m = 4$). The variance of the $T n$ windows about their mean with
  $T n - 1$ degrees of freedom would be lower by $T (n - 1) / (T n - 1)$: the windows of
  different tilings overlap, so that their mean, the image mean, is known no better than
  from one tiling, the deviations of each tiling summing to zero;
* the count behind the uncertainties stays $n$, the windows of one tiling, the independent
  ones: the shifts leave the mean unchanged, its standard error $D_Z(V)/\sqrt n$; the
  relative errors $\varepsilon_{rel}$, the Student tests of the components of the tensors
  and the weights $(n - 1)/2$ of the fits count $n$ too, conservatively for the variance, to
  which the overlapping windows add correlated, not independent, samples. The fits of
  $D_Z^2(V)$ and the RVE sizes follow from these variances, unchanged.

The tensors of the windows (below) take the shifted tilings from the solutions already
computed, one more pass over the image per tiling, a few percent of a solve.

**Tensors by windows** (`rve.window_tensors`). One large periodic realization is solved
once per unit macroscopic load by the FFT solver (§12): the six unit strains $E^{(k)}$
(Voigt order 11 22 33 23 31 12, engineering shears), the three in-plane ones $E_{11},
E_{22}, E_{12}$ of a planar image (its plane stiffness, Voigt 11 22 12), the three unit
gradients $G^{(k)}$ of the conduction. The tensor of a window $w$ is the matrix of the
window means of the mutual energy densities of these solutions,
$$C^w_{kl} = \langle \varepsilon^{(k)} : C : \varepsilon^{(l)}\rangle_w, \qquad
K^w_{kl} = \langle \nabla T^{(k)} \cdot K\,\nabla T^{(l)}\rangle_w,$$
integrated at the Gauss points of its voxels, as the solver integrates the energy. The
reasons of this definition:

* it is symmetric — to the bit, its upper triangle being computed and mirrored — and
  positive semi-definite: $a \cdot C^w a$ is the mean energy over the window of the solution
  $\sum_k a_k u^{(k)}$; its compliance exists but for a window without stiffness in some
  direction (within a pore, about a loose grain, or wherever the realization itself bears
  nothing, exactly zero in each window), NaN as a singular realization. The mean of the
  compliances is that of the windows that bear the least: about a dead end of a porous solid,
  whose energy falls off exponentially from its root, a window has a compliance orders of
  magnitude larger than the others, or the inverse of the error of the solver. This mean says
  then nothing of the sample, whose own compliance $\bar C^{-1}$ does;
* over windows tiling the box, the mean of their tensors is the box's mean energy to
  round-off, which Hill's lemma $\langle\sigma : \varepsilon\rangle = \Sigma : E$ makes the
  box's apparent stiffness $\tilde C_{kl} = E^{(k)} \cdot \langle\sigma^{(l)}\rangle$ (that of
  its mean stresses, `stiffness_tensor`) to the tolerance of the solver: the energy is
  stationary at the discrete solution, its error of the second order in that of the fields,
  the error of the mean stresses of the first (both agree to $10^{-15}$ at a tolerance of
  $10^{-12}$);
* its diagonal is the energy estimate of the apparent moduli (Dirrenberger et al. 2014,
  eqs. 64 and 66).

The window means of the stresses under the unit strains, $\langle\sigma^{(l)}\rangle_w$
(Kanit et al. 2003), also tile the box exactly, but they are not symmetric ($C A$ at a
point, $A$ the concentration of the strains: 16 % off on random voxels of a contrast of
10) nor positive (their symmetric part is indefinite at some voxels of that contrast, and
in windows of $2^3$ voxels at a contrast of 1000); in a laminate their components
across the layers are those of the box in every window, the tractions being continuous: no
scatter, whatever the window. The window's own apparent tensor
$\langle\sigma\rangle_w \langle\varepsilon\rangle_w^{-1}$ is neither symmetric nor tiling,
and undefined where the mean strain of a window is singular (a rigid inclusion). In a
laminate the strains are uniform in each layer, $\varepsilon = A_p E$ (the strains in the
plane of the layers and the tractions across them continuous), and the tensor of a window
is $\sum_p f^w_p A_p^T C_p A_p$, $f^w_p$ the fraction of the layers $p$ in it: across the
layers $C^w_{44} = \tilde C_{44}^2 \langle 1/G_{23}\rangle_w$, along them $C^w_{66} =
\langle G_{12}\rangle_w$. The tests check these window tensors, the tiling, the plane
stiffness of a planar image (the plane part of its stiffness) and the conductivity. Their
statistics per size are those of the ensemble method (§13), the windows as realizations.

In a configuration, the window method (`rve.method: windows`) takes a `homogenization`
section computing `stiffness` and/or `conductivity_tensor` by FFT, and `rve.properties`
names them (by default, with the volume fraction); `results.csv` has one row per window
size with the components of the mean tensors, of their inverses and their standard
deviations, `run.json` the apparent tensors of the realization, and the report the tables
and figures of §13 per window size. `rve.shifts` ($m$, 1 by default) adds the shifted
tilings above, on a periodic domain: `results.csv` counts them (`tilings`, after `n`, then
the windows of one tiling), and the report writes the counts of windows as $n \times T$.
