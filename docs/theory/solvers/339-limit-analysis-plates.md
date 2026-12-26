# 339. Plates: the domain of strength of their resultants (`homogenization.limit_analysis`)

The cell of the whole thickness of a plate normal to $z$, periodic along $x$ and $y$, its
faces $z_0$ and $z_1$ free, carries the resultants per unit area of the plate
$N_{\alpha\beta} = \langle \int \sigma_{\alpha\beta}\,dz\rangle$ and $M_{\alpha\beta} =
\langle \int (z - z_r)\,\sigma_{\alpha\beta}\,dz\rangle$ about its reference plane $z_r$
(its middle unless given). These are the means over the cell of §122, as in §129 and
§133. Its domain of strength in these six resultants (Bleyer & de Buhan 2014) is
bounded by the programs of §338 on the cell. The static field is free of
tractions on the faces of the plate, and its resultants are the integrals
$\frac{|e|}{4}\sum_k \sigma_k$ and $\frac{|e|}{20}\sum_k \sigma_k (\sum_j (z_j - z_r) + z_k -
z_r)$ of its linear stresses over each tetrahedron, per unit area. The velocity has the
strain rate $E + (z - z_r) K + \nabla^s v$ of the membrane strain rates and the rates of
curvature of §122, $v$ periodic along $x$ and $y$. The resultants are `N11`, `N22`,
`N12`, `M11`, `M22` and `M12`, conjugate to $E_{11}$, $E_{22}$, $2E_{12}$, $K_{11}$,
$K_{22}$ and $2K_{12}$. The programs hold the lengths over the thickness $h$, the forces and
the moments over $\sigma h$ and $\sigma h^2$ ($\sigma$ the largest strength). In a plate of
period $L > h$, the shear stresses across it are of the order of $\sigma h/L$, the normal one of
$\sigma h^2/L^2$ and the velocities of $L$ times the rates: the programs, and the closest field
in equilibrium (§338), are written over these sizes. The rays of `domain` in the plane of a
force and a moment are evenly spaced with the moment over $h$.

**Checked** (`tests/test_limit_analysis.py`). A homogeneous plate of thickness $h$, both
bounds within $10^{-6}$: $\sigma_0 h$ in tension, $\sigma_0 h/\sqrt3$ in shear,
$\sigma_0 h^2/4$ in bending and $\sigma_0 h^2/(4\sqrt3)$ in twist (Ilyushin's condition),
the neutral plane on faces of the mesh. The sandwich of §133 has its skins and core fully
plastic, $\sigma_y t(c + t) + \sigma_c c^2/4$ in bending. The bilayer of §133 under a force
alone (its moment about the middle zero) has its neutral plane inside the strong layer,
between the faces of the elements. Its bounds bracket the exact 0.43929 of the uniaxial
flow of a layered plate: [0.4286, 0.4500], [0.4357, 0.4499], [0.4389, 0.4393] and
[0.43909, 0.43929] on 4, 8, 16 and 32 layers of voxels. Under a moment alone its neutral
plane is the interface, and the bounds give 0.06 exactly. The plate of §133 with square
holes half its period wide, $h = 0.2$ and $\sigma_y = 2$, gives in tension [0.2000,
0.2212] on $4 \times 4 \times 2$ voxels, [0.2000, 0.2098] on $8 \times 8 \times 2$ and
[0.2002, 0.2069] on $16 \times 16 \times 2$. The collapse of §133 is 2.7 % above the
net section 0.2 on $4 \times 4$ cells of elements (0.2054), inside the finest bracket.
In bending the bracket is [0.01036, 0.01133] on $16 \times 16 \times 2$. The cell of a
plate read from a mesh of 10-node tetrahedra (by their corners) gives its resultants.

The strength of a thin plate no longer depends on its period over its thickness. Of plates of
random voxels, the lower bounds at 500, 2,000 and 10,000 times are within 1 % of those at 100
times (115 plates); so are the upper ones of 248 of 249 plates at 500 times and of 244 at 2,000,
the others with a warning. At 10,000 times most upper bounds end far above the best one, which a
narrower cell gives.
