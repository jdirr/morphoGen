# 103. Alloys: from their phases to their microstructures (`interop.alloys`)

Tools of alloy design compute, from a composition and a treatment, the phases at equilibrium
or after solidification (CALPHAD equilibria, Scheil's solidification), the precipitates of an
ageing (the kinetics of Kampmann & Wagner: their fraction and the law of their radii), a grain
size, and properties estimated from the phases (Voigt–Reuss–Hill moduli, Hill 1952). An alloy
is described by its composition (normalized to 100), its grain size $d$ (the equivalent
diameter) and its phases: a role (matrix, other grains, precipitates far smaller than the
grains, particles of their scale), a volume fraction (the matrix the rest), elastic constants
(isotropic, or the cubic constants of crystals turned at random) and, for precipitates and
particles, the law of their radii, a number or a mean $m$ and a deviation $\sigma$: a normal
law truncated to $[\max(0, m - 3\sigma), m + 3\sigma]$ (bounded: the volume element holds the
largest one, and its voxels resolve the mean one).

**The scales.** The precipitates: hard spheres at their fraction in the matrix, $f =
f_p/(f_m + \sum f_p)$, in a periodic box of about $N = 60$ of them, $L^3 = N\,\frac43\pi
E[r^3]/f$, at least $4.5\,r_{max}$ (hard spheres need $2r_{max} < L/2$), packed densely
(Lubachevsky–Stillinger) above 0.3. The grains: a Poisson–Voronoi tessellation of mean cell
volume $\frac\pi6 d^3$ (the intensity $6/\pi d^3$) in a box of about 64 cells, the phases of
its cells drawn with the fractions of the matrix (with its precipitates) and of the other
grains among them, the particles as inclusions at their fractions. Each scale is homogenized
by FFT (one realization), the matrix of the grains being the isotropic projection of the
effective stiffness of the precipitates, $E = 9KG/(3K + G)$, $\nu = (3K - 2G)/(2(3K + G))$, $K$
and $G$ the isotropic projections of its tensor: the scales, some orders of magnitude apart
(nanometres, micrometres), one after the other as their separation allows. The departure of
the effective modulus from the one predicted, $(E - E_{pred})/E_{pred}$, measures what the
microstructure adds to the mixture of the phases.

**Verification** (`tests/test_alloys.py`). The description (the composition normalized once,
the matrix the rest, round trips through JSON and YAML, its errors); the scales (60
precipitates by the third moment of the truncated law, 64 grains); the moduli of each scale
within the Hashin–Shtrikman bounds of its phases at their realized fractions (within
$2\cdot10^{-3}$), $E$ from $K$ and $G$; a dual-phase steel of cubic ferrite crystals ($C_{11},
C_{12}, C_{44}$ = 231.4, 134.7, 116.4 GPa) turned at random with isotropic martensite, between
190 and 230 GPa; the command `morphogen alloy`. Leil-Mat (mat.leil.app) gives these
quantities on its canvas and its programming interface on request only: the description is
filled from its canvas until a client reads it.
