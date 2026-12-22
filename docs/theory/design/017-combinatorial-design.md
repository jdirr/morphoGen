# 17. Combinatorial design (`design`)

**Tile assemblies.** A tile set is a finite set of cubes with labelled faces; tiles $A$
and $B$ may be neighbours along $+a$ when the labels of the faces in contact match
(equal, or opposite). Deciding whether a box can be tiled is NP-complete in general, so
the solvers are:

* **wave function collapse with backtracking**: each cell keeps the set of its possible
  tiles (a 64-bit set); arc consistency removes the tiles without a compatible tile in
  some neighbouring set; the cell of least weighted entropy is given a tile (weighted
  random choice), the choice is propagated, and contradictions are undone through a
  trail (depth-first search). Exhausting the first decision proves that no assembly
  exists.
* **transfer matrices**: the admissible cross-sections $s$ of the box (compatible along
  y and z) are enumerated, and $T_{ss'} = 1$ when $s'$ may follow $s$ along x. The
  number of assemblies of $n$ sections is $\mathbf 1^T T^{n-1} \mathbf 1$ (open) or
  $\operatorname{tr} T^n$ (periodic), computed with exact integers; uniform samples are
  drawn section by section with the backward counts.

**Polarized blocks** (a model of the building blocks of Coulais et al. 2016). Each block
has one deformation mode: strains of signs $(e_x, e_y, e_z)$ with one sign different
from the two others (6 states: axis and sign), the faces normal to an axis moving out
when the strain along it is positive. Neighbours share their face motion, so the strain
along every line of blocks alternates: $e_x(i,j,k) = F_x(j,k)(-1)^i$,
$e_y = F_y(i,k)(-1)^j$, $e_z = F_z(i,j)(-1)^k$, and periodic boxes need even numbers of
blocks. Counting assemblies means counting sign arrays with no block of three equal
signs. For fixed $F_x, F_y$, the sum over $F_z$ factorizes over the columns $(i, j)$
(each column excludes the values of $F_z(i,j)$ that would equalize a block); the sum
over $F_y$ then factorizes over the rows $i$ and depends only on the parity of $i$:

$$\Omega = \sum_{F_x} R_0(F_x)^{\lceil n_x/2 \rceil} R_1(F_x)^{\lfloor n_x/2 \rfloor},$$

a sum of $2^{n_y n_z}$ terms. Brute force, transfer matrices and this formula agree; for
cubes of $L$ blocks, $\Omega = 6$, 450, 151 206 and 145 456 074 ($L = 1$ to 4), and
$\log_2 \Omega / L^2$ = 2.58, 2.20, 1.91, 1.70: the design space grows with the area of
the faces of the cube, not with its volume ($\log \Omega / L^3 \to 0$).

**Rigidity of frameworks.** For a periodic pin-jointed framework of $j$ nodes and $b$
bars per cell, the compatibility matrix $A$ ($b \times 3j$) gives the bar extensions
of periodic node displacements, and $B$ ($b \times 6$) those of a macroscopic strain
($e = n \cdot E\,L$ for a bar of direction $n$ and vector $L$). Then (Pellegrino &
Calladine 1986; Guest & Hutchinson 2003): mechanisms $m = 3j - 3 - \operatorname{rank} A$,
states of self-stress $s = b - \operatorname{rank} A$ (Maxwell–Calladine:
$m - s = 3j - 3 - b$), and floppy macroscopic strains
$6 - \operatorname{rank}[A\ B] + \operatorname{rank} A$; a lattice without floppy
strain is stretching-dominated (Deshpande, Ashby & Fleck 2001). Ranks come from SVDs.
The simple cubic lattice has 3 floppy strains (the shears) and the bcc lattice 2; the
octet truss none. Diluting the octet truss at random (at least 3 bars per node), floppy
strains appear between mean coordinations 6 and 5.5, at Maxwell's isostatic point
$Z = 2d = 6$.

**Inverse design of automata.** `fit_rule` searches the birth and survival sets (and
the density of the initial noise) whose structures match target descriptors: volume
fraction $f$, interface density $s$ (fraction of unlike neighbour pairs) and
two-point correlation $\rho(h) = (C(h) - f^2)/(f - f^2)$ at lags 1–4. The cost is
$((f - f^*)/f^*)^2 + ((s - s^*)/s^*)^2 + \sum_h (\rho(h) - \rho^*(h))^2$; candidates
start from the same noise (common random numbers) and evolve by a genetic algorithm
(tournaments, uniform crossover, bit-flip mutation, elitism).
