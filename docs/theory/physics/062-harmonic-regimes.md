# 62. Harmonic regimes (`homogenization.harmonic`)

Under an excitation `exp(iωt)`, linear dissipative phases have complex symmetric laws,
and the periodic problem of §12 holds with them as long as the wavelengths are much
longer than the microstructure (quasi-static regime):

* viscoelastic solids (correspondence principle): the complex moduli `K*(ω)`, `G*(ω)` of
  each phase (§61) give the effective complex stiffness `C*(ω) = C' + i C''`, its
  storage and loss parts and loss factors (`dynamic_stiffness`);
* conductors and dielectrics: `σ* = σ + iωε` gives the conductivity and the permittivity
  of the composite at each frequency, with the interfacial polarization of Maxwell,
  Wagner and Sillars (`complex_conductivity`);
* optics at long wavelengths: the permittivities `(n + ik)²` of the phases give the
  effective permittivity tensor, the refractive indices `√ε*` along its axes and the
  absorption `4πk / λ` (`effective_index`; form birefringence, effective media).

**Solver.** For a complex symmetric law `L = L' + iL''`, the real form of the problem
doubles the fields, `[[L', −L''], [−L'', −L']] (Z', Z'') = (S', −S'')`: a real symmetric
indefinite law of the coupled solver (§60). The laws are first turned by a phase
`exp(iθ)` that centres them about the real axis, so that their real parts are positive
definite whenever the laws of the phases lie in an open half of the complex plane
(dielectrics and metals of negative permittivity together). The linear system `K z = f`
is complex symmetric; it is solved by conjugate gradients with the unconjugated product
`uᵀv` — the conjugate orthogonal conjugate gradient method of van der Vorst & Melissen
(1990) — preconditioned by the real reference medium: as many iterations as the real
problem when the imaginary parts are small, where MINRES on the indefinite real form
needs a number that grows as the contrast instead of its square root. The method has no
minimization property; if it stalls, MINRES takes over.

**Conforming meshes.** On the tetrahedral mesh of a periodic cell (`TetMesh`, its pores
left out and its grains turned as in §11), the complex stiffness `K = K' + iK''` assembles
the real and the imaginary parts of the laws as the real problems do (B-bar included: the
mean dilatation is linear in the law), reduced by the same periodic map. Turned by the same
phase `exp(iθ)`, the reduced matrix is factorized in complex arithmetic (the direct solver),
or the system is solved by the conjugate orthogonal conjugate gradients preconditioned by
the multigrid (or the diagonal) of its real part, GMRES taking over where they stall. The
unit macroscopic gradients give `L* = Uᵀ K U / V` (`U`: the affine fields plus their
fluctuations), the bilinear form of Hill's lemma unconjugated, complex symmetric. The
nearly incompressible matrices of elastomers take the mean dilatation of 10-node elements
(`integration="bbar"`); the stiff fillers of high contrast lie along their exact interfaces.

**The relaxation spectrum of a composite.** The effective complex modulus of a composite of
Prony-series phases is a rational function of `iω` whose poles are its own relaxation
times, between and beside those of its phases. `prony_series` fits `M*(ω) = M_∞ + Σ M_i
iωτ_i / (1 + iωτ_i)` to it: nonnegative least squares on the storage and loss moduli,
relative to their magnitude at each frequency, over times spaced three per decade a
decade beyond the frequencies (a relaxation spectrum, thermodynamically admissible), then
the terms found fitted together with their times free (Levenberg and Marquardt on their
logarithms): exact for a modulus that is a Prony series of as many terms. With more terms
than the modulus has, the fit may end with two of them at almost the same time (how close
depends on the rounding of the machine), or one drifting to vanishing or endless times:
the terms that meet (within 0.1 %), fade (below 1e-6 of the modulus at every frequency) or
no longer relax at the frequencies (as little from a constant) are merged, dropped or
added to the long-term modulus and the rest fitted again, kept while they fit as well. `effective_viscoelasticity` fits the bulk and shear moduli of the isotropic
part of `C*(ω)`: the isotropic viscoelastic material of the composite, its instantaneous
moduli its elasticity, the macroscopic law of the structures cut from it, which the
loading paths follow in time (§61). The tool *Dynamic moduli* shows the relaxation moduli
of its series.

Checked: laminates against the exact complex law of layers (§60); the checkerboard of
Dykhne, `ε* = √(ε1 ε2)`, real or complex, to 4e-4; the static and instantaneous limits
of the frequencies; the storage and loss moduli against the same layers followed in
time under a harmonic strain; the low-frequency limit of Maxwell and Wagner. The dynamic
stiffness of 20³ voxels at three frequencies takes 15 s (more than four minutes by
MINRES), with the same tensors. On a mesh of layers: the complex stiffness, the complex
conductivity of a conductor beside a dielectric and the permittivity of absorbing layers,
the exact laminates to 1e-12, by the complex factorization and by the gradients
preconditioned by multigrid or by the diagonal alike, and the voxels of the same layers.
The spectrum: a phase's own two terms to 1e-12; layers sheared across their plane, the two
terms of `1 / (5/8 / G*(ω) + 3/8 / G_e)` (times 1.027 and 10.16 where the phase has 1 and
10); the same mesh sheared, ramped and held, followed in time, within 2e-5 of the
relaxation of the series on 240 steps — the error of the integration in time of points
whose strains are not linear over a step, of the second order (1e-4, 2.6e-5, 6.5e-6, 1.6e-6
on 60 to 480 steps).
