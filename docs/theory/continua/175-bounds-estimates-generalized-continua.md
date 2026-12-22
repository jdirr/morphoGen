# 175. Bounds and estimates of generalized continua (`continua.estimates`)

In the scaling of the scheme HS2 (§173) the force stresses and the gradients decouple, and
each cell problem minimizes an energy over periodic fluctuations: the uniform field bounds
the effective law from above (Voigt), the uniform generalized stress from below (Reuss),
block by block, in the order of quadratic forms (`voigt_reuss`, the inverses on the range
common to the phases). The gradient of a scalar generalized degree of freedom (the
microrotation of the plane Cosserat continuum; the micromorphic variable of the slip) is
homogenized as a conductivity: the bounds of Hashin & Shtrikman (1962), the self-consistent
estimate of Bruggeman (1935), the estimate of Mori & Tanaka (1973) for inclusions in a
matrix, and $\sqrt{k_1k_2}$ for a plane mixture of two phases of equal fractions that play
symmetric roles (Keller 1964; Dykhne 1971).

**Checked** (`tests/test_continua_estimates.py`): the asymptotic cells of Cosserat and
micromorphic square inclusions between the Voigt and Reuss bounds; the curvature modulus of
plane Cosserat cells within the bounds of Hashin & Shtrikman and isotropic in the plane; the
checkerboard on meshes graded towards the corners of its squares: 0.61, 0.22 and 0.085 %
above Dykhne's value for a contrast of 4 (8, 16 and 32 elements per side of a square); for a
contrast of 20 the singularity at the corners slows the convergence (13, 8 and 5 %).
