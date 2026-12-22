The porous plasticity of a dense or nearly dense matrix integrates along triaxial strain
paths ([theory notes](../docs/theory.md) §49). A dense point (`porosity` 0) of GTN,
Rousselier's criterion or the elliptic one with `F(0) = 0` stays dense unless pores
nucleate in the step, its volume change and porosity held at zero: the roundoff of its
volume change had left a porosity of 10⁻²⁶ that grew as voids do, by GTN's relative rate
`3/2 q1 q2 sinh(3 q2 Σm / 2σ*)` per unit of `εq`, until it cavitated and no step
converged (GTN at `t = 3.6` of the triaxial path of the MFront exports, Rousselier's at
6.6). A nearly dense matrix (`f0` from 10⁻⁸ to 10⁻⁴ there, Rousselier's too) cavitates:
below a porosity of about `2 σ* / (3 q2 K)` its hydrostatic yield falls with the growth
of the voids faster than the elastic relief of their volume change can follow (a
snap-back of the point; Huang, Hutchinson & Tvergaard 1991), and the solution of the
backward Euler step is a jump of the porosity, to 3 to 10·10⁻³ there, away from which
Newton's method went from the porosity at the start of the step. Where Newton's method on
the four equations fails, the kernel now brackets the porosity at the end of the step
(the three other equations solved at a held porosity, the root of the residual of the
porosity by Illinois' regula falsi). The jump converges as the steps are refined and
forgets `f0`, and its consistent tangent is that of central differences. The GTN
derivatives at `f* = 0` no longer form `0 · cosh`, which overflowed beyond a mean stress
of `470 σ* / q2` (a dense point failed under a pressure of 660 `σ*`). Paths that
converged before give the same bits, the dense ones without their porosity of roundoff.
The CUDA port (and so the MFront sources of the porous plasticities outside MFront's
brick) follows, and a test builds it for the host with a C++ compiler and compares it
with the Numba kernel step by step.
