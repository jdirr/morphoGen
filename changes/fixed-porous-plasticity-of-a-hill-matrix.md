The porous plasticity of a Hill matrix (§334) integrates dense and nearly dense matrices
along triaxial strain paths too, as the isotropic potentials (§49): its
update (the closest point projection of eight unknowns) holds the porosity of a dense
point at zero unless pores nucleate in the step, and brackets the porosity at the end of
the step where Newton's method fails (`_hill_solve`, `_hill_bracket`). Along the
triaxial path of the MFront exports a dense GTN of a Hill matrix failed at `t = 4.0`
(12.5 with the coefficients all 1; at step 2 of a shorter triaxial path), and `f0 = 1e-6`
at 2.8; they now give Hill's plasticity (dense) and the cavitation of the isotropic
kernel (the coefficients all 1, within 10⁻¹² in porosity). Paths that converged before
give the same bits, the dense ones without their porosity of roundoff
([theory notes](../docs/theory.md) §334).
