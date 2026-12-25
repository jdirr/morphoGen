# 230. The choice of plies and of their stacking by a genetic algorithm (`laminates.optimize`)

A design of a laminate gives:
- the plies that may be used, their angles (a pair `±θ` counting as two plies) and where
  they may lie (the outer plies only, the core only, or anywhere);
- the number of slots of the stack (half of it for a symmetric laminate);
- the load cases, each with its safety factor and the first or last failure of the plies;
- an objective: mass, thickness, cost, buckling load, strength, or a function of the
  laminate;
- the constraints: the strength of every load case, the buckling of a panel, minimum
  stiffnesses;
- the rules of design: symmetric and balanced stacks, at most so many plies of one angle in
  a row, a share of each angle, the angles of the outer plies, the numbers of plies.

**Encoding.** A stack is a string of genes, each an allele (a ply at one of its angles) or
empty. The empty genes drop out and the plies close up towards the outer face, so the
thickness varies with the number of empty genes (Le Riche & Haftka 1993).

**Selection without penalties.** Parents are picked by tournaments of two under the rules of
Deb (2000):
- a stack that meets every constraint beats one that does not;
- two that meet them compare by their objective;
- two that do not compare by how much they miss (the sum of their relative violations).

The algorithm needs no weights. It crosses the parents at one point, mutates each gene with
probability `1/slots` (a quarter of the mutations empty a gene), swaps two genes (the order
of the plies), keeps the best two, and stops after so many generations without progress.
Every stack is evaluated once (a cache). `enumerate_designs` evaluates every stack of a
small design, the empty genes at its end only, each laminate once.

**Buckling.** For a simply supported panel `a × b` under `Nx`, `Ny`, the load factor
leaves out `D16` and `D26` (Whitney 1987):

$$\lambda = \min_{m,n}\ \frac{\pi^2\left(D_{11}\alpha^4 + 2(D_{12} + 2D_{66})\alpha^2\beta^2
+ D_{22}\beta^4\right)}{-(N_x\alpha^2 + N_y\beta^2)},\qquad \alpha = \frac ma,\
\beta = \frac nb.$$

The minimum runs over every number of half-waves, among the modes that the resultants
load. With `u = (mπ/a)²`, `v = (nπ/b)²`, `D3 = D12 + 2 D66`, `px = −Nx` and `py = −Ny`,

$$\lambda = \frac{D_{11}u^2 + 2D_3uv + D_{22}v^2}{p_x u + p_y v} = v\,h\!\left(\frac uv\right),
\qquad h(r) = \frac{D_{11}r^2 + 2D_3r + D_{22}}{p_x r + p_y},\quad p_x u + p_y v > 0.$$

A positive definite `D` has `D3 > −√(D11 D22)`, so the numerator is positive for `u, v > 0`.
At a given `n` it is a convex quadratic in `u` over a positive linear function of `u`, whose
sublevel sets are intervals: `λ` falls, then rises, as `m` grows. Its least value over `u`
lies at `u = r* v`, `r*` the least point of `h` where `px r + py > 0`: a root of `D11 px r² +
2 D11 py r + 2 D3 py − D22 px = 0`, or `r → 0` (the limit `D22/py`) where `h` rises from
there on; `h` grows without bound where `px r + py` vanishes and, for `px > 0`, as `r`
grows. The least load factor of `n` half-waves across the panel lies then at one of the
integers `m` next to `n (a/b) √r*`, among those that load the panel, and every mode of `n`
or more half-waves across has `λ ≥ (nπ/b)² min h`. The scan over `n` = 1, 2, … stops where
that bound reaches the least load factor found. The scan over `m`, `x` and `y` exchanged
(`λ = u g(v/u)`, `g(s) = (D22 s² + 2 D3 s + D11)/(py s + px)`) has the bound `(mπ/a)² min
g`, and the two run side by side until either stops (on the panels of the tests, at their
second step: six modes evaluated at most). Long panels under `Nx` buckle in about
`(a/b)(D22/D11)^(1/4)` half-waves along `a`, more under a transverse tension, and wide ones
under `Ny` in about `(b/a)(D11/D22)^(1/4)` across. The minimum ran over `m, n ≤ 8` before
(`modes=8` keeps it), which overrates an all-90° stack of graphite-epoxy under `Nx` by
1.4 %, 11 % and 51 % at `a/b` = 5, 6 and 8, where it buckles in 9, 11 and 14 half-waves.

`buckling="ritz"` uses the panels of §132 instead, with any edges, `D16`, `D26`, the
coupling and the transverse shear.

**Results.** Take a balanced symmetric stack of 24 T700S/epoxy plies, six slots of 0°, 90°
or ±45°, under `Nx = −175`, `Ny = −21.9` kN/m, on a panel of 0.508 × 0.127 m. The algorithm
finds the stack that best resists buckling, all ±45°, buckling at 3.14 times the load. The
enumeration of every stack finds the same, in 1092 evaluations; the algorithm needs 398.
The algorithm also finds the netting design of the wall of a tank (§231): all carbon, 6
helical pairs and 21 hoop layers of four plies, 31.4 kg/m², from carbon and glass, helical
and hoop.

**Checked** (`tests/test_laminates.py`): the buckling stack against the enumeration in fewer
evaluations, no more than four plies of one angle in a row; the lightest stack of four slots
of glass and carbon at 0° and 90° holding a tension at its first failure, against the
enumeration. Whitney's load factor against every mode up to 100 half-waves each way, within
10⁻¹², on panels of `a/b` = 1, 2, 5, 6, 8 and 10 and `b/a` = 5 and 10, under `Nx`, `Ny`,
both, and compressions with a transverse tension, of stacks rich in 0°, 90° and ±45° plies
and quasi-isotropic (their critical modes up to 21 half-waves); the overrating of
`modes=8` above. On a long panel, 42.5 × 5 in, the evaluation of the 256 stacks of 16
plies of 0° and 90° against that load factor written in the test on its own, and the
algorithm finding their optimum.
