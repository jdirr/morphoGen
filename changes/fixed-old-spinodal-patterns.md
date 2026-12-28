The patterns of spinodal decomposition older than the age 9.6 (`coarsening` of `Spinodal`,
`cahn_hilliard` with its default steps) had wrinkled interfaces and coarsened too slowly: the
time steps grew up to `1/ω_m`, where the linear stabilization of the scheme slows the short
waves by several times. The spread of the mean curvature of the interfaces, scaled by their
length, was 0.43 at the age 160 for 0.32 published (Andrews, Voorhees & Thornton 2020). The
steps stop at `0.2/ω_m` now (`LONGEST_STEP`, [theory notes](../docs/theory.md) §390). The same
seed gives another pattern past that age: at the default age, 10, no voxel of a pattern of
48³ changes, at the age 20 2.6 % of them; the pattern is longer by 4 % at the age 30 and by
15 % at 160.
