# 22. Combinations of models and grain-boundary phases

**Set operations** (`models.combination`). The components are independent realizations.
For independent stationary random sets $A$ and $B$ (volume fractions $p$, specific
surfaces $S$, covariances $C$, complementary covariances $Q$):

* union: $p = 1 - (1-p_A)(1-p_B)$, $S = S_A(1-p_B) + S_B(1-p_A)$, $Q = Q_A Q_B$;
* intersection: $p = p_A p_B$, $S = S_A p_B + S_B p_A$, $C = C_A C_B$;
* difference $A \setminus B$: the intersection of $A$ and of the complement of $B$;
* complement: $p = 1 - p_A$, $S = S_A$.

The boundary of a union is the boundary of each set outside the other ones, whence
the surfaces. Level sets combine as $\min(\varphi_A, \varphi_B)$,
$\max(\varphi_A, \varphi_B)$ and $-\varphi_A$, which keeps their zero sets exact.
Intersections of fine inclusions with a coarse random set give clustered (Cox-like)
and multiscale media.

**Inclusions in a matrix.** The phase 1 of each further component covers the matrix
(later components cover earlier ones) with a phase of its own. A polycrystal matrix
keeps its labels and orientations: crystals, boundaries and inclusions are homogenized
together.

**Grain-boundary phase** (tessellations). The faces of the cell of $g_i$ containing $x$
lie in the planes where the power distances $p_j(x) = |x - g_j|^2 - w_j$ equal $p_i(x)$;
$x$ is at distance $d_j = (p_j(x) - p_i(x)) / (2|g_j - g_i|)$ from the plane of $g_j$, and,
the cell being convex, $\min_j d_j$ is its distance to the boundary of the cell. A
plane closer than $r$ satisfies $l_j < l_i + 2r$ for the lifted distances
$l^2 = p + w_{max}$ (since $|g_j - g_i| \le l_i + l_j$), so the nearest lifted germs
suffice; their number is doubled until this holds. The points closer than half the
thickness $t$ to a face shared by two cells form the boundary phase; to first order its
fraction is $S_V t$ ($2.910\,\theta^{1/3} t$ for Poisson–Voronoi), less where the layers
overlap along the edges: measured fractions are 0.96, 0.89 and 0.79 times $S_V t$ for
$t$ = 0.04, 0.12 and 0.23 times $\theta^{-1/3}$. Grains of phase 1 in a
boundary phase 0 have the level set $t/2 - \min_j d_j$.
