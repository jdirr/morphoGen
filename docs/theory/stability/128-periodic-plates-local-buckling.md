# 128. Periodic plates: their local buckling (`homogenization.plate_buckling`)

**The Bloch buckling of the cell.** Membrane resultants $N$ (and moments $M$) load the cell
of a plate: its periodic linear solution, the displacements of the unit generalized
strains of §122 summed with the weights $[[A, B], [B^T, D]]^{-1}(N, M)$, is the prestress
$\sigma^0$ of its linear buckling, whose geometric stiffness is the initial-stress matrix
$\delta_{ij}\int \nabla N_a \cdot \sigma^0 \nabla N_b\,dV$ of §45 (isoparametric on
curved elements). The modes of the infinite plate are Bloch waves along its plane, its faces free
(the periodic map of the plate, §127): at each wave vector the load factors $\lambda$ of
$(K + \lambda K_G)\varphi = 0$ are the inverses of the largest positive eigenvalues $\mu$
of $-K_G\varphi = \mu K\varphi$, found by the Arnoldi iterations of ARPACK in complex
arithmetic with the factorization of $K$ (at the corners of the zone the modes of $k$ and $-k$
are one: forty Arnoldi vectors at least resolve them; Lanczos on the real form of the
Hermitian pencil, of twice the size, took three times as long on the trampoline plate of
§127), the wave vectors on threads as in §44, the translations held at Γ
(`plate_buckling`). $K$ is Hermitian positive definite: its factors keep their pivots on its
diagonal and the minimum degree ordering of its pattern (SuperLU's partial pivoting took 1.5
times the fill and 1.8 times the time on a cell of 10,080 unknowns).
The long waves are the global buckling of the plate, whose load falls to zero with $k$ — an
infinite plate buckles under any compression, a panel of span $\ell$ near $k = \pi/\ell$ —;
the corners of the zone carry the local modes that repeat over one cell or two (the faces
dimpling over the cells of a honeycomb, in phase at Γ, alternately at X and M), and the
minima of the bands at finite $k$ the wrinkling of faces on a continuous core
(`PlateBuckling.corners` and `minima`, which leaves out the global branch rising from Γ).

**Laminates.** A laminate of homogeneous layers buckles as $u = U(z)\,e^{ik\cdot x}$:
`laminate_buckling` adds to the stiffness of `laminate_waves` the geometric stiffness
$\int (k\cdot\sigma^0(z)\cdot k) N_a N_b\,dz$, with $\sigma^0 = Q(e + z\kappa)$ in each
layer (the classical theory of laminates under the resultants), exact to the
discretization of its thickness, its faces free.

**The homogenized plate.** The membrane forces load the deflection of a wave alone
($\tfrac12 N_{\alpha\beta} w_{,\alpha} w_{,\beta}$): its load factor is $\lambda(k) =
1/\big((-N : k \otimes k)\,[K(k)^{-1}]_{WW}\big)$, $K(k)$ the stiffness of the plane wave of
`plate_waves` (`homogenized_buckling`) — Kirchhoff and Love's $D(k)k^4/(-N : k\otimes k)$,
and with the shear of the bending gradient the bending and the shear in series, $1/\lambda
= 1/\lambda_D + 1/\lambda_F$ for a sandwich (Allen 1969), its load bounded by the shear
crimping $F$ as $k$ grows.

**The interface.** The tool *Plate buckling and strength* (*local buckling of the plate*, with the
membrane forces N11, N22, N12) draws the load factors of the cell along Γ–X–M–Γ with the
global buckling of its homogenized plate dotted, and tables those of the corners of the
zone and of the local minima; in `homogenize`, the runs and the RVE studies, the property
`plate_buckling` gives the lowest load factor at each corner of the path (`G`, `X`, `M`)
and the lowest local minimum (`local`), under the forces of `homogenization.buckling` (by
default a unit compression along x; its path, its points and its modes too).

**Checked** (`tests/test_plate_buckling.py`). A homogeneous plate under a compression
$N_{11}$: Kirchhoff's $Dk^2$ less the shear of Mindlin's plate and the rotations of its
sections, $(kh)^2(1/(5(1-\nu)) + 1/12)$ of it, within 5 × 10⁻⁵ at $kh = 0.05$ and 10⁻³ at
$kh = 0.2$; isotropic under an equibiaxial compression; nothing in tension nor at $k = 0$.
Faces on a core 10³ and 10⁴ times softer, deep enough: their wrinkling at Allen's
wavelength (0.2 %), the load of a face 2.6 % and 1.4 % above Allen's — an inextensible
plate on a half-space in plane strain, $N = D_f k^2 + c/k$, $c = 4G_c(1 - \nu_c)/(3 -
4\nu_c)$ —, the excess falling as the wavenumber times the thickness of the faces. The cell
of a homogeneous plate: the laminate's within 1.5 × 10⁻³ a quarter and half the way to X.
The cell of a sandwich (faces 10³ times stiffer than its core, its layers of elements
graded toward them): its wrinkling, twice, the laminate's within 1 %. The homogenized
sandwich (its shear Allen's $G d^2/c$ within 0.2 %): its global buckling the exact one of
the laminate within 1.5 × 10⁻³ from $kh = 0.05$ to 3, where Kirchhoff's plate is 4 % to 150
times off, its load tending to $F$. Faces 0.02 thick over a square honeycomb of cells of 1
(walls 0.05 thick and 0.5 high): their dimpling, the checkerboard of M first, at 9.66
times $\pi^2 D/(b^2 t)$, between the square plate of the span $b$ simply supported (4) and
clamped (10.07; Timoshenko & Gere 1961), near the latter — the walls, thicker than the
faces, hold their rotation. A run of a sandwich over foam stacked by `mesh.plate`
(`plate_buckling` along Γ–X): its local minimum the laminate's at the same wave vectors
within 1 % (0.4 % on two elements across its cell). The tool *Plate buckling and strength*: the
factors of a sandwich at the corners of the zone, those of its cell
(`tests/test_gui_tools_mechanics.py`).
