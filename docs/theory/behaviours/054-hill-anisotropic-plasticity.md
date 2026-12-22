# 54. Hill's anisotropic plasticity (`homogenization.behaviours`)

The plasticity of §31 may take Hill's quadratic criterion (Hill 1948) in the form of Z-set's
``*criterion hill`` in place of von Mises's: on an isotropic elasticity, with the same
hardenings (``R(p)``, the Armstrong-Frederick backstresses, Norton's viscosity),

    f = J_H(σ − X) − R(p) − R0,   J_H(σ − X) = sqrt(3/2 s : M : s),   s = dev(σ − X),

with ``M = diag(h11, h22, h33, h12, h23, h31)`` acting on the components of the deviator
(``3/2 s : M : s = 3/2 (h11 s11² + h22 s22² + h33 s33²) + 3 (h12 s12² + h23 s23² + h31
s31²)``): von Mises when the six coefficients are 1. The coefficients are given by their
components (``hill: {11: …, 22: …, 12: …}``, 1 where not given; Z-set's ``hill1`` …
``hill6`` in that order, 11, 22, 33, 12, 23, 31). The yield stress is ``R0 sqrt(6 / (4 h11 +
h22 + h33))`` in tension along 1 (and its permutations along 2 and 3) and ``R0 / sqrt(3
h12)`` in shear in the plane 12; the coefficients ``F``, ``G``, ``H``, ``L``, ``M``,
``N`` of Hill's paper and of TFEL follow from them (§36). The flow is normal, ``ε̇p = ṗ n``
with ``n = ∂J_H/∂σ = 3/2 dev(M s) / J_H`` (a deviator: the flow keeps the volume), so that
``σ : ε̇p = J_H ṗ``: in tension along 1 the lateral plastic strains are in the ratio of the
components 22 and 33 of ``dev(M s)``, the Lankford coefficient of the criterion.

The normal no longer follows the trial stress, and the radial return of von Mises (one
scalar equation) gives way to the closest point projection: backward Euler over a step
solves, for the plastic strain increment ``Δεp`` and ``Δp``, the seven equations

    Δεp − Δp n(σ − X) = 0,   J_H(σ − X) − R(p) − R0 − K (Δp / Δt)^(1/N) = 0,

with ``σ = C : (ε − ε_th − εp − Δεp)`` and the backstresses in closed form, ``X_k = θ_k
(X_k^n + 2/3 C_k Δεp)``, ``θ_k = 1 / (1 + D_k Δp)`` (rate-independent: without the
viscous term). Newton's method runs in Mandel's notation (shears times √2, so that ``a :
b`` is a dot product and ``J_H² = x · A x`` with ``A = 3/2 P M P``, ``P`` the deviatoric
projector), from the plastic increment of the elastic predictor along its normal, with a
backtracking line search on the scaled residuals; with a viscosity the unknown is the
viscous stress over ``K``, ``(Δp / Δt)^(1/N)``, as for von Mises. The Jacobian at
convergence gives the consistent tangent (Simo & Taylor 1985): the derivatives of the
residuals with respect to the strain, ``(−Δp (∂n/∂σ) C, n : C)``, solved with it give
``dΔεp/dε``, and ``dσ/dε = C − C : dΔεp/dε``, symmetrized like that of von Mises (whole
with Armstrong-Frederick terms, §31). The
internal variables are those of von Mises (``εp``, ``p``, the backstresses), so that the
finite element and FFT solvers, small and finite strains (§33: the logarithmic strains of
the same update) and the fracture tools take Hill's points as they take von Mises's;
the GPU (§35) integrates them with a CUDA port of the same update, the NTFA (§43)
refuses them, and the MFront sources of §37 write them as orthotropic behaviours in the
axes of the sample (the criterion ``Hill`` of MFront's brick, with TFEL's ``F`` … ``N``
from the coefficients; ``write_zmat`` writes them for Z-set).

Checks: the coefficients all 1 give von Mises's radial return to 10⁻¹² along a cycle of
tension and shear with isotropic and kinematic hardenings, rate-independent and viscous
(two independent integrations); with six distinct coefficients the stress saturates at
the yield stresses of the criterion in tension along each axis and in shear in each plane
(10⁻⁹: the components 12, 23 and 31 told apart) and the lateral plastic strains of a
tension are in the ratio of the deviator of ``M s``, the total flow incompressible; the
tangent equals the finite differences of the stress, symmetrized, to 10⁻⁷ (two kinematic
terms, one linear, rate-independent and viscous); homogeneous voxels and elements follow
their material point in small and finite strains; the CUDA update gives the stresses,
tangents and internal variables of the Numba one to round-off, point by point, in small
and finite strains; the translations of a Z-mat file with
``*criterion hill`` by the native kernels and by MFront's brick agree to 10⁻⁸ (WSL), and
so do the MFront source of a Hill material compiled for MGIS (six components, small and
finite strains) and called as AMITEX and Abaqus call it (with the axes of the sample); the
coefficients ``h11``, ``h22``, ``h33`` and ``h12`` of a law recovered by the identification
(§53) from von Mises's on tensions along the three axes and a shear, each tension giving a
combination ``4 h11 + h22 + h33`` of the normal coefficients.
