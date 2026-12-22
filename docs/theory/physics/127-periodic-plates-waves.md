# 127. Periodic plates: their waves (`homogenization.bloch`, `homogenization.plates`)

**The Bloch waves of a plate.** A plate periodic in its plane, normal to $z$, its faces free,
carries waves along its plane only: $u(x + n \circ L) = u(x)\, e^{i k \cdot (n \circ L)}$ for
the periods $n \circ L$ of its plane, $k = (k_1, k_2, 0)$. Its cell through its whole
thickness has the Bloch problem of §44, $T(k)^H K\, T(k)\,\varphi = \omega^2 T(k)^H M\,
T(k)\,\varphi$, with the periodic map of the plate (`periodic_map(mesh, axes=(0, 1))`: the
nodes of the faces along $x$ and $y$ tied to their images, those of the faces along $z$ free),
solved as the bands of §44 (`plate_band_structure`), along the edges of
the zone of its plane: Γ–X–M–Γ for a square cell, Γ–X–M–Y–Γ for a rectangle, wave vectors
off the plane refused. At Γ the three translations have no frequency, the rotations not
being periodic. These are the guided waves of the plate: for a homogeneous plate the
symmetric and antisymmetric waves of Lamb, the roots of

$$\frac{\tan(qh/2)}{\tan(ph/2)} = -\frac{4k^2pq}{(q^2 - k^2)^2}, \qquad
\frac{\tan(qh/2)}{\tan(ph/2)} = -\frac{(q^2 - k^2)^2}{4k^2pq},$$

$p^2 = \omega^2/c_L^2 - k^2$, $q^2 = \omega^2/c_T^2 - k^2$ (Rayleigh 1889; Lamb 1917), and the
shear horizontal waves $\omega = c_T\sqrt{k^2 + (n\pi/h)^2}$, folded into the zone; the
structure of the cell scatters them, and its resonances open band gaps: the phononic plates
of holes, of inclusions and of pillars, whose resonances open gaps far below those of Bragg
(Pennec et al. 2008; Wu et al. 2008). The consistent mass of 10-node elements with curved
edges (the interfaces of `disc_mesh` and `plate_cell`) is integrated by Stroud's conical
product of Gauss–Jacobi rules of four points, exact to degree 7 — the products of the shapes,
of degree 4, times the Jacobian, of degree 3; straight elements keep the matrices of §44.
Each wave vector costs a factorization of the cell (19 s for 24,000 unknowns of the real
form, as the cells of §44): tens of thousands of nodes take minutes along a path.

**Laminates.** A laminate of homogeneous layers has guided waves $u = U(z)\,e^{i(k\cdot x -
\omega t)}$: `laminate_waves` solves them by semi-analytical finite elements across its
thickness (Bartoli et al. 2006), Lagrange elements of degree 4, eight per layer by default,
each layer of its stiffness turned by its orientation (that of a ply of `plate_cell`); the
stiffness $K(k) = k_1^2 K_{11} + k_1k_2 (K_{12} + K_{12}^T) + k_2^2 K_{22} + i(C_k - C_k^T) +
K_{33}$, $C_k = k_1 K_{31} + k_2 K_{32}$ the terms of $\partial_z$ and $\partial_\alpha$,
is Hermitian and the mass real. With the periods of a cell (`periods`), the waves at $k + G$
for its reciprocal vectors $G$, ring by ring until two rings bring nothing below the highest
of those kept, are folded into its zone: the exact bands of the cell of a laminate.

**The waves of the homogenized plate.** At long wavelengths the lowest bands are those of
the homogenized plate (`plate_waves`). A plane wave of its unknowns $q = (U_1, U_2, W,
\theta_1, \theta_2)$ — the displacements of its reference plane, its deflection and the
rotations of Reissner and Mindlin, $u_\alpha = U_\alpha + (z - z_r)\theta_\alpha$ — has the
generalized strains $E = \mathrm{sym}(ik \otimes U)$, $K = \mathrm{sym}(ik \otimes \theta)$
and $\gamma = ikW + \theta$; its energy per unit area $\tfrac12 (E, K)\cdot \mathbb{ABD}\cdot
(E, K) + \tfrac12 \gamma\cdot F\gamma$ (the stiffness and the shear of `plate_stiffness`)
and its kinetic energy $\tfrac12\omega^2 [m(|U|^2 + |W|^2) + 2m_1 \mathrm{Re}(U^H\theta) +
I|\theta|^2]$ (`mass_moments`: $m$, $m_1$, $I$ about the reference plane) give the Hermitian
problem $K(k)q = \omega^2 M q$ of five waves: the flexural wave A0, $\omega = \sqrt{D/m}\,k^2$
at long wavelengths, the shear and longitudinal waves of its plane SH0 and S0, $\sqrt{A/m}\,
k$, and the two waves of thickness shear, their cutoffs $\sqrt{F/I}$ at $k = 0$. Without the
shear (Kirchhoff and Love, $\theta = -\nabla W$) three remain, with the rotary inertia. The
coupling $B$ and the first moment $m_1$ of an unsymmetric plate couple its flexural and
membrane waves. Folded with the periods of the cell they are the limit of its bands at long
wavelengths: where the two part, the homogenized plate stops holding — the resonances of
pillars, the skins of a core bending between its walls.

**Units, interface, command line.** The frequencies of the three are in the units of the
materials and of the cell, $\omega^2$ = stress / (density × length²): with moduli in GPa,
densities in kg/m³ and lengths in mm, ω × √10⁹ / 10⁻³ rad/s. The tool *Plate waves* of
the interface (*Bloch waves of the plate*) draws the bands of the cell along Γ–X–M–Γ with the
waves of the homogenized plate dotted, in hertz with the units of its form, and the table of
their gaps; `morphogen bands --plate` writes them for the mesh of a cell or an image.

**Checked** (`tests/test_plate_waves.py`). `laminate_waves` against the relations of
Rayleigh and Lamb and the shear horizontal waves of a homogeneous plate along any direction:
its ten lowest waves from $kh = 0.1$ to 3.5 within 10⁻⁷ and the cutoffs $\pi c_T/h$ at
$k = 0$; a ply of carbon and epoxy turned about $z$ carries the waves of the unturned ply
along the turned direction (10⁻⁹), a laminate and its mirror image have the same waves (its
plies in another order not), a cross-ply along $y$ those of its plies swapped along $x$, an
isotropic layer turned the same; folded into the zone of a cell, against a search over
9 × 9 translates to round-off. The mass of curved elements against a rule exact to degree 11
to round-off, the mass and the second moment of the cell of a round hole those of its
geometry. The Bloch waves of a homogeneous plate (4 × 4 × 2 cubes of six 10-node elements)
against its folded Lamb waves, within 3 % at the corners of the zone and 0.2 % for its three
lowest waves a quarter of the way to X, all above them (the elements bound them); of a
bilayer (stiffnesses 1 and 3, densities 1 and 2, Poisson's ratios 0.25 and 0.35) against its
laminate within 1 % for its four lowest bands at X and halfway to M. The homogenized
homogeneous plate (its shear $\tfrac56 Gh$ by the bending gradient, its rotary inertia)
against its exact waves: the flexural wave within 10⁻⁴ at $kh = 0.1$, 0.5 % at $kh = 1$ and
1.1 % at $kh = 2$, where the plate of Kirchhoff and Love is 10 % off; SH0 exact, S0 within
10⁻⁴ at $kh = 0.1$ (that of the plate does not disperse); the cutoffs of thickness shear
$\sqrt{10G/\rho h^2}$, 0.66 % above $\pi c_T/h$ (Mindlin's $\pi^2/12$ would match them). A
bilayer about its middle ($B$ and $m_1$ coupling its waves) within 2 × 10⁻⁴ of its laminate
at $kh = 0.1$, 1 % off without $B$. A plate with square holes of a quarter of its area: its
Bloch waves those of its homogenized plate within 10⁻⁴ at $kL = 0.02\pi$, along $x$ and along
the diagonal, their difference growing as $(kL)^2$. The plate of pillars of Bilal and Hussein
(2013) — silicon (λ = 85.502 GPa, μ = 72.835 GPa), the plate $a/5$ thick, pillars $5a/8$
wide and $3a/5$ high —: a gap along Γ–X between its third and fourth bands, $\omega a/c$ =
0.604 to 0.740 ($c = \sqrt{E/\rho}$), 0.20 of its middle from 3,645 to 16,031 nodes, against
0.19 in the letter. Two other values of the letter are not found: pillars $2a/5$ high
have a complete gap of 0.154 of its middle along Γ–X–M–Γ here (2,835 and 6,253 nodes), 0.11
there, and its trampoline plate (holes $5a/8$ wide at the corners of the cell) a gap along
Γ–X of 0.35 here (8,577 and 18,717 nodes), 0.48 there; the letter gives neither its meshes
nor the values of its bands. Neither difference comes from the stiffness of a coarse
discretization (its figure 4 shows coarse hexahedra): on 4-node elements, whose
frequencies are higher, the gap of the trampoline plate is 0.358, 0.377 and 0.368 of its
middle on 1,260, 2,601 and 6,868 nodes, its frequencies 31 %, 13 % and 4 % above those of
the 10-node elements (0.357; on the coarsest its upper edge, $\omega a/c$ = 0.918, is the
letter's 0.92, but its lower edge is 0.64, against 0.57), and the complete gap of the
pillars $2a/5$ high 0.146 and 0.166 on 456 and 931 nodes (0.155 on 10-node elements): the
relative widths stay where they are. Nor do they come from the solver: an independent Bloch
solver of the cell, by scikit-fem — its quadratic tetrahedra, its own assembly of the
stiffness and of the mass, its own Bloch-periodic map and eigenvalues — gives the bands of
the plates of pillars and of the trampoline plate on the same meshes to $6 \times 10^{-13}$.
Nor from the shape of the pillars, cylinders here (the letter gives their width): square
pillars give the same complete gap, 0.154, to those $2a/5$ high, and 0.216 ($\omega a/c$ =
0.669 to 0.831) along Γ–X to those $3a/5$ high (square holes of the trampoline plate, $5a/8$
wide at the corners, would cut under its pillar). The tool *Plate waves*: the bands of a sandwich in hertz,
those of its cell (`tests/test_gui_tools_mechanics.py`); the command `bands --plate`.
