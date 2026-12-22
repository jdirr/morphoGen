# 53. Identification of a behaviour (`homogenization.identification`)

The parameters ``q`` of a behaviour (a subset of ``E``, ``ν`` and those of its von Mises
plasticity: ``R0``, ``H``, the isotropic terms ``Q``, ``b``, the kinematic terms ``C``,
``D``, Norton's ``K``, ``n``, the coefficients ``hill11`` … ``hill31`` of Hill's criterion
(§54); or those of its porous plasticity: its matrix, the initial
porosity ``f0``, Gurson's ``q1``, ``q2``, the coalescence ``fc``, ``fF``, Rousselier's
``σ1``, ``D``, the elliptic ``C``, ``F``, the nucleation) are identified on reference responses of loading paths:
the material point of the parameters
(``simulate_point``: homogeneous strain and stress, the components prescribed as
stresses solved for by Newton's method) follows the path of each reference ``r``, and

    q* = argmin Σ_r (w_r / W) (1 / n_r) Σ_k Σ_c (σ_c(t_k; q) − σ_c^r(t_k))² / max |σ^r|²,

over the times ``t_k`` of each reference and the components ``c`` compared (by default
the one that varies most), the simulated stresses interpolated linearly in time between
the steps of the material point; ``n_r`` is the number of values compared in the
reference, ``w_r`` its weight and ``W = Σ_r w_r``: each reference counts by its weight
whatever its number of points (one reference alone gives the mean square of its relative
gaps), and the gap reported is the square root of that weighted mean. The unknowns are
``x = ln q`` (the parameters stay positive, their scales balanced), bounded within
``span`` decades of their starting values, and the minimum is found by the trust-region
reflective method of SciPy (``least_squares``, derivatives by finite differences, each
evaluation a material point per reference); a material point whose Newton iterations
fail returns residuals of 10³ for its reference, which steer the search away. A
reference is the macroscopic response of a loading path of a morphology (its curves and
its path: the macroscopic law of the morphology), a material point, or the points
``(ε, σ)`` of a test along a monotonic strain, placed in time by the strain of the path.
Several references inform parameters that one path leaves nearly undetermined: in a
monotonic tension the isotropic term ``Q (1 − exp(−b p))`` and the backstress
``(C / D) (1 − exp(−D p))`` add up, two exponentials of the cumulated plastic strain that
cannot be told apart when ``b`` is close to ``D``, whereas the reversal of a cycle shows
the backstress alone (the Bauschinger effect: the reverse yield at ``X − R`` rather than
``−R``). Likewise Gurson's ``q1`` and ``q2`` act through the mean stress, ``2 q1 f
cosh(3 q2 Σm / 2σ*)``: a tension (triaxiality 1/3) barely sees ``q2``, a uniaxial strain
(the lateral strains held: a triaxiality that grows with the elastic confinement) or the
stress ratios of unit cells do; calibrating Gurson's model on the macroscopic responses of
a porous morphology under several triaxialities, as Tvergaard (1981) and Faleskog, Gao
and Shih (1998) did on unit cells, is this identification on several references, ``f0``
being the volume fraction of the voids (held: ``q1 f`` enters the criterion as a product,
so that ``f0`` freed trades off against ``q1``); the interface compares the stress
components of each run that vary by more than a tenth of the largest variation (the
lateral stresses of a uniaxial strain).

Checks: the yield stress, the linear hardening and the isotropic term of a cycle
(±1 % strain) recovered to 10⁻⁵ from starting values 50 % off (relative gap below 10⁻⁷), the
Young modulus of a curve of one component; the yield stress and the isotropic term of a
tension recovered to 10⁻⁴ through the interface (from the curves of a material point,
and to 10⁻³ from its points as those of a test); the five parameters ``R0``, ``Q``,
``b``, ``C``, ``D`` of a tension and a cycle in shear followed together recovered to 10⁻⁵
from values 40 % off (to 10⁻⁴ through the interface, from two material points of its
workspace); two tensions of different yield stresses giving a yield stress between them,
nearer to the one weighted three times, and a reference whose points are each given twice
the same identification; ``q1``, ``q2`` and ``f0`` of a tension and a uniaxial strain
of a Gurson material recovered together to 10⁻⁴ from values 30 to 50 % off. A von Mises
law identified on the
response of a matrix with stiff spheres takes a Young modulus above that of the matrix
and halves the gap of its starting values (the law cannot follow the spread plastic
flow of the composite exactly).

The macroscopic law of a morphology runs in one go (`macroscopic_law`; the tool "Macroscopic
law of a morphology" of the interface, by FFT on its voxels or finite elements on its
conforming mesh, in small or finite strains): its responses under a monotonic tension along
each axis and a shear in each plane chosen (the other stresses free), each compared on its
loaded component, and a law estimated on them as the start (`law_start`): Young's modulus
and Poisson's ratio of the first increment of the first tension (of a shear alone: its
shear modulus and ν = 0.3), the yield stress at 70 % of the stress at its end (a shear
times √3), the linear hardening of the slope of the second half of its curve (in ``p``,
a shear over √3). Fitted: those four and, for Hill's law (§54), the coefficients of the
loadings run but the first, which stays 1, since the coefficients and the yield stress
share one scale. With cycles, each loading goes on to the opposite strain in twice the
increments: the Bauschinger effect of the morphology (its reverse yield) calls for a
backstress ``(C, D)`` in the law, started with half of the hardening and saturating over
the strain of the loading, and fitted with the rest (the kinematic hardening of a von
Mises material taken as the morphology recovered to 10⁻⁵). Gurson's law of a porous
morphology takes the von Mises matrix of its phase and, as its porosity, the fraction of
its voids, and fits q1 and q2 (from Tvergaard's 1.5 and 1) with the elastic constants on
loadings of several stress triaxialities: a tension (1/3), a tension whose lateral
strains are held (``confined11``: the triaxiality grows with the plastic flow) or a
hydrostatic one, compared on their three normal stresses, as Tvergaard (1981) and
Faleskog, Gao and Shih (1998) calibrated the model on unit cells; a GTN material taken as
the morphology gives back its q1 and q2 (10⁻⁵). A Hill material taken as the morphology gives back its nine parameters
(10⁻⁶); the layers of two plastic phases of yield stresses 1 and 2 (the interface, 4³
voxels) halve their gaps and find their shear across the layers weaker than in their
plane (``h31 > 1.5 h12``).
