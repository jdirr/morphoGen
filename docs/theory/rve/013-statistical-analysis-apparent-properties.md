# 13. Statistical analysis of apparent properties (Dirrenberger et al. 2014)

A **series** is one property under one boundary condition, at several volumes
(`rve.study`). For each series:

* per volume: number of realizations $n$, mean $\bar Z$, standard deviation $D_Z(V)$,
  interval $\bar Z \pm 2 D_Z$ (Tables 3–4), relative error
  $\varepsilon_{rel} = 2 D_Z(V)/(\bar Z\sqrt n)$ (Table 8), isotropy of the mean
  response;
* fit of $D_Z^2(V) = K V^{-\gamma}$ by least squares on $\log D^2$, with $\gamma$ free
  (Table 9) and imposed (Table 10; $\gamma = 2/3$ for Poisson fibres), optionally weighted
  by $(n-1)/2$ (the variance of $\log D^2$ is about $2/(n-1)$);
* RVE volume $V_{RVE} = \left(\frac{4K}{\varepsilon^2 \bar Z^2 n}\right)^{1/\gamma}$
  (eq. 87) for each $(\varepsilon, n)$, with $\bar Z$ the mean at the largest volume; its
  edge; the mean number of objects in it (e.g. fibres:
  $\bar N = -3\ln(1-p)\,L^2/(2\pi R^2)$); and the number of realizations needed at each
  sampled volume;
* bootstrap confidence intervals (resampling the realizations of each volume) for $K$,
  $\gamma$ and $V_{RVE}$.

The tests reproduce the RVE sizes of Table 10 from the paper's own $K$, $\gamma$ and
$\bar Z$, and recover $K$ and $\gamma$ from synthetic data.

**Stiffness and compliance per volume.** When the realizations have their apparent
stiffness (the property `stiffness`, six loadings), each boundary condition gives, per
volume, the mean stiffness $\bar C = \frac1n \sum_k C^{(k)}$ with the standard deviation
$D(C_{ij})$ of each component, and the compliance $S = \bar C^{-1}$: the inverse of the
mean stiffness, so that $S \bar C = I$, not the mean of the compliances of the
realizations $\langle C^{-1}\rangle$ (`mean_compliance` in `rve_report.json`), which
exceeds it ($\langle C^{-1}\rangle - \langle C\rangle^{-1}$ is positive semi-definite, the
inverse being operator convex) by a term of the order of the relative variance. Under
KUBC $\langle C\rangle$ bounds the effective stiffness from above, and under SUBC
$\langle C^{-1}\rangle^{-1}$ from below (Huet 1990). $D(S_{ij})$ is the
standard deviation of the components of the compliances $C^{(k)\,-1}$ of the
realizations. Each component of $C$ and of $C^{-1}$ is also a series: its variance fitted
as $K V^{-\gamma}$ and its RVE sizes, for the diagonal components and for the others
whose mean the realizations of the largest volume distinguish from zero (Student's $t$
test at the level of the study), since a coupling that vanishes on average ($C_{14}$ of an
orthotropic medium in its axes) has no relative precision. The notation is morphoGen's
Voigt order $(11, 22, 33, 23, 31, 12)$ with engineering shears (§27). The report adds the
tables of $\bar C_{ij} \pm 2D$ and $S_{ij} \pm 2D$ per volume, the RVE sizes of the
components and the figure `rve_stiffness_<bc>.png`; `rve_stiffness.csv` holds one row per
condition and volume ($C_{11} \ldots C_{66}$, $S_{11} \ldots S_{66}$ and their standard
deviations `C11_std` ...). `rve.properties` names them `stiffness` (or `stiffness.<bc>`),
there by default when the homogenization computes the stiffness; `morphogen fit` finds
them in the columns `stiffness.<bc>.C11` ... of `results.csv`. The conductivity tensor
(`conductivity_tensor`, three loadings) has the same statistics, its inverse the
resistivity, in its axes 1 2 3 (`rve_conductivity_tensor.csv`). By the window method
(§9) the windows of one realization are the realizations, their tensors their mean mutual
energies.

**Nonlinear responses.** A series may also be a quantity of the curves of a loading path
(§31, §34): a component of the macroscopic strain or stress, of the mean stress of a
phase, or the mean cumulated plastic strain, at the end of the path or at the end of one
of its steps (`tension.S11@3`), as Yang et al. (2019) analysed the stresses of
viscoplastic polycrystals. Each realization adds its value to `homogenization.csv`,
which `morphogen fit` analyses again. In the template `rve_crystal_plasticity_fft`
(Poisson–Voronoi grains of a cubic crystal with octahedral slip, one per unit volume, on
voxels of a fifth of a grain size; 16, 8 and 4 realizations of 8, 27 and 64 grains on
average; a tension at $10^{-3}$/s, 90 s on 20 threads), the bulk modulus is exact (cubic
crystals) and the RVE for a relative error of 1 % with one realization holds about 600
grains for the shear modulus, but 1,450, 2,010 and 3,700 grains for the stress at 0.1,
0.3 and 1 % of strain: the RVE grows with the plastic flow. Three volumes and so few
realizations leave wide confidence intervals ($\gamma$ between 0.3 and 2.6 by bootstrap):
the template shows the method; studies use more volumes and realizations.
