# 289. STITs started from the cells of a tessellation, León's boundary rule (`models.stit`)

Remark 7.2 (Jeulin 2021, p. 255) lets the initial state of a STIT be any tessellation,
with classes that are not convex or not connected. The STIT of a convex body `B` seen
through a subset `P` of it is memoryless and divides `P` when a plane of the measure hits
the interior of `conv P`: at the rate `γ b(conv P)` (isotropic normals, `b` the mean
width), whatever `B`. Each class `P` of the initial tessellation therefore divides as an
independent STIT simulated in any box that holds it (`initial: voronoi`, the Poisson-
Voronoi cells of intensity θ; `initial: dead_leaves`, the visible leaves of a dead leaves
model of spheres of radius `R`). Two points lie in one cell when they lie in one class and
no plane of the STIT separates them:

    P(h) = P_0(h) exp(-γ h / 2),

`P_0` Gilbert's one-cell probability of the Poisson-Voronoi tessellation or
`r(h) / (2 - r(h))` for the dead leaves (`r` the geometric covariogram of the leaf over its
volume). The mosaic has the covariance `p² + p q P(h)`. The mean number of the cells of a
STIT hitting a convex body `K` is that of Poisson planes,

    E N(K) = 1 + γ b(K) + π γ² S(K) / 32 + π γ³ V(K) / 48,

so that from Poisson-Voronoi cells (`E b = 1.4580 θ^(-1/3)`, `E S = 5.8209 θ^(-2/3)`)

    N_V = θ + 1.4580 γ θ^(2/3) + 0.57147 γ² θ^(1/3) + π γ³ / 48.

León et al. (2020) grow a STIT until a time and then divide, by their modified rules, only
the cells that the boundary of the window does not cut (`boundary_cells: keep`); the cells
inside the window are weighted by `1 / Π_i (a_i − w_i)` (Miles–Lantuéjoul: the measure of
the translations that keep a cell of widths `w_i` inside a box of sides `a_i`), so that
weighted means estimate those of the typical cell among the cells that fit.
