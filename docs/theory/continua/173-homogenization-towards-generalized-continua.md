# 173. Homogenization towards and from generalized continua (`continua.homogenization`)

The schemes of Forest (2006, figure 5.1) link a local medium to a global one by asymptotic
methods, polynomial expansions or variational estimates (§175). On periodic cells:

**Generalized local media, Cauchy global medium** (`effective_stiffness`). The fluctuations
of $u = Ex + w$ and of the generalized degrees of freedom periodic, their means free; the
stiffness from the energies, $C_{ab} = U_a^{\mathsf T}KU_b/|Y|$. This is the scheme HS1 of
Forest (2002) for micromorphic constituents (lengths of the order of the cell): the
effective medium is a Cauchy medium whose moduli depend on the ratio of the lengths to the
cell. Small lengths give back the classical cell only when the elements resolve them: a
continuous microrotation cannot follow the jump of the rotation at an interface (with
$\mu_c = 0$ the microrotation decouples and the classical cell is exact).

**Cauchy local medium, second gradient global medium** (`strain_gradient`). The two-scale
expansion $u = U + N^1 : \nabla U + N^2 \vdots \nabla\nabla U$ (Bakhvalov & Panasenko 1984;
Boutin 1996; Smyshlyaev & Cherednichenko 2000), its correctors periodic:
$\mathrm{div}(C : (I + \nabla N^1)) = 0$, $C^h = \langle C:(I + \nabla N^1)\rangle$, $N^1$ of
zero mean ($U$ the mean of $u$: a translation of $N^1$ leaves $C^h$ unchanged but enters the
problems of $N^2$, so that holding $N^1$ at a node would make $B$ and $A$ of a cell without a
centre of symmetry depend on that node), then for
each component of the strain gradient $K_{klr}$ the periodic $N^2$ of
$\mathrm{div}(C : (\nabla N^2 + N^1\otimes e_r)) + (\sigma^{(kl)}_{\cdot r} - C^h_{\cdot rkl}) = 0$,
a problem with a prestress and a body force that vanish in a homogeneous cell. The micro
strain of the macroscopic field $\bar E(y) = E + Ky$ is $\sum_a\varepsilon^{(a)}\bar E_a(y) +
\{N^1\cdot K\} + \varepsilon(N^2K)$ and the energy of the cell, less that of the homogenized
medium under the same field, $\tfrac12 E:C^h:E + E\,B\,K + \tfrac12 K\,A\,K$ (in the plane
the six components $K_{111}, K_{112}, K_{221}, K_{222}, K_{121}, K_{122}$, the matrix $[A]$ of
table 2.3 by `table()`, the nearest isotropic law by `isotropic_fit()`). Quadratic
conditions alone leave $C^h\langle yy\rangle$ in $A$ for a homogeneous cell (Forest &
Trinh 2011; Yvonnet, Auffray & Monchiet 2020); here it vanishes. Along the normal of a
laminate $A = (M^h)^2\langle y^2/M\rangle - M^h\langle y^2\rangle$ ($M = \lambda + 2\mu$): it
does not depend on the origin of the moments in a centrosymmetric cell, but changes sign
between the cell centred on the soft layer and the one centred on the hard layer, which tile
the same laminate. The moduli are those of a cell (Auffray, Bouchet & Bréchet 2010).

**Generalized local media, generalized global media** (`generalized_cell`).

* `method="periodic"` (Forest, Dendievel & Canova 1999, lengths of the order of the cell):
  $u = \nabla U\,x + v$, $\varphi = \bar\varphi + \nabla\bar\varphi\,x + \psi$, $v$ and $\psi$
  periodic, $v$ held at one node and $\psi$ of zero mean (Lagrange multipliers), the energy a
  quadratic form $H$ of $(\nabla U, \bar\varphi, \nabla\bar\varphi)$ that contains the
  averaging rule $M = \langle\mu + (\epsilon\sigma)\otimes x\rangle$ and the couplings. The
  article holds the microrotation at one node: in the limit of fine meshes that point leaves
  the relative rotation free (the couple modulus of their cell, below, falls as the mesh is
  refined), hence the mean. For a homogeneous cell the curvature moduli exceed those of the
  material by an energy of the relative rotation of the linear microrotation against the
  periodic displacement, that grows as the square of the size of the cell when it is small
  against the lengths (the analogue of the quadratic conditions of the strain gradient).
* `method="asymptotic"` (the scheme HS2 of Forest 2002, lengths of the order of the
  structure, for every theory): the displacement fluctuation under $\nabla U$ and
  $\bar\varphi$ with the generalized degrees of freedom uniform, then the fluctuation of
  the generalized degrees of freedom under $\nabla\bar\varphi$ with the energy of their
  gradients alone (of zero mean); no coupling between the blocks. Forest (2002) prints the
  relative stress of this scheme without its identity term.

**Checked** (`tests/test_continua_homogenization.py`):

* homogeneous cells: $A = 0$ and $B = 0$ to $10^{-12}$; the asymptotic scheme gives back the
  law; the periodic one too, but the curvature block, whose excess falls from 0.0165 to
  0.0043 from a cell of 0.5 to one of 0.25 ($\mu = 0.7$, $\mu_c = 0.3$, $\beta = 0.02$,
  $\gamma = 0.01$);
* the laminate (soft $\lambda = 1$, $\mu = 0.5$; hard 10 and 5; half and half): $A_{K222}$ =
  $-0.185950$ centred on the soft layer, $+0.185950$ on the hard one, the closed form to
  $10^{-9}$, no coupling; the asymptotic curvature moduli of a Cosserat laminate the
  arithmetic mean of $\beta + \gamma$ along the layers and the harmonic one across them;
* the Cauchy cell equal to the solver of the plane (`homogenization.plane`) to $10^{-9}$;
  Cosserat cells of growing lengths stiffer, monotonically;
* the plane cell of Forest, Dendievel & Canova (1999, section 4.1: square inclusions, $f$ =
  60 %, $\ell_c$ = 0.6 and 1.2 mm): the curvature modulus of the asymptotic scheme 88 814
  MPa mm² against their 88 810; the two schemes agree on $D_{1111}$ = 175 030 and on
  $(D_{1212} + D_{1221})/2$ = 45 930 to 45 980 MPa (their 159 930 and 42 365; the classical cell of the
  same mesh gives 172 260); the couple modulus $(D_{1212} - D_{1221})/2$ about 39 600 MPa
  against their 22 415, and 14 880, 12 810, 11 320 on meshes of 6, 12, 24 elements across the
  inclusion with the microrotation held at one node.
