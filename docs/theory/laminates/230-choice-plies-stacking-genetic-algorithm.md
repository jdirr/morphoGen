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
enumeration.
