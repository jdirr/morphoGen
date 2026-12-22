# 123. Periodic plates: their transverse shear by the bending gradient (`homogenization.plates`)

**The bending gradient.** The plates of Kirchhoff and Love are rigid in transverse shear;
thick plates and sandwich panels are not. Reissner (1945) drew the shear stresses of a
homogeneous plate from its equilibrium in space: a moment that varies along the plate
leaves the stresses of Kirchhoff and Love, $12 z M / h^3$, out of balance, and the shear
stress $\sigma_{\alpha 3} = \tfrac{3}{2h}(1 - 4z^2/h^2)\,Q_\alpha$ balances them, $Q_\alpha =
M_{\alpha\beta,\beta}$ the shear forces: its energy makes the shear stiffness $\tfrac56 Gh$.
In a laminate the gradients of the moments load the layers each its own way, and not only
through the shear forces: the static unknowns of the theory of the bending gradient of
Lebée and Sab (2011) are the six components of $R_{\alpha\beta\gamma} =
M_{\alpha\beta,\gamma}$, in the order $R_{111}, R_{221}, R_{121}, R_{112}, R_{222}, R_{122}$
(`BENDING_GRADIENT`), of which the shear forces $Q_\alpha = R_{\alpha\beta\beta}$ are two
combinations; the four others are self-balanced, as the bimoments of the beams of Vlasov.

**The cell** (Lebée & Sab 2012, after Cecchi & Sab 2007). With $s^{(M)}$ the stresses of the
unit moments on the cell — the solutions of §122 for the membrane strains and curvatures
of a unit moment, $N = 0$, from $[ABD]^{-1}$ —, a moment $M(y) = R\cdot y$ that varies
along the plane leaves the force per unit volume
$f_i = s^{(M)}_{i\gamma\beta\alpha} R_{\alpha\beta\gamma}$ out of balance: the gradient along
$\gamma$ of the moment $\alpha\beta$ loads the cell with the column $\gamma$ of the stress of
that unit moment. The stress of the bending gradient balances it,

$$\operatorname{div}\sigma^{(R)} + f = 0, \qquad \sigma^{(R)} = C : \nabla^s u^{(R)}, \qquad
u^{(R)} \text{ periodic along } x \text{ and } y,$$

the faces along $z$ free, and the compliance of the bending gradient is the energy of these
stresses per unit area of the cell,

$$f_{ij} = \frac{1}{|\omega|}\int_Y \sigma^{(R_i)} : C^{-1} : \sigma^{(R_j)}\,dV, \qquad
w^* = \tfrac12\, R\cdot f\cdot R,$$

a $6\times 6$ matrix in the six components (Lebée and Sab's Voigt form has $\sqrt2$ on
$R_{121}$ and $R_{122}$). The load is balanced, as a periodic problem with free faces needs:
the unit moments stretch nothing ($\int_Y s^{(M)}_{\alpha\gamma} = |\omega| N = 0$) and shear
no section ($\int_Y \sigma_{\alpha 3}$ is the work of the stress on the strain of the
periodic displacement $z\,e_\alpha$, zero in equilibrium with free faces). The periodic
$u^{(R)}$ leaves the energy of the bending gradient uncoupled from that of the moments
($\int_Y \sigma^{(M)} : \nabla^s u^{(R)} = 0$).

**The elements.** The six loads integrate the stresses of the three unit moments — those
of their fluctuations and of the strains of Kirchhoff and Love of their generalized strains
at the points of integration (§122) — with the shape functions by a rule exact to degree 3
— on straight ten-node tetrahedra the stresses are linear and the shapes quadratic —; the
round-off of their resultant is taken out (its
mean force per unit volume), and the six solutions share the matrix of §122, its factor or
its preconditioner: $f_{ij} = u_i\cdot K u_j / |\omega|$. The energy of the elements
converges from below, the plate stiffer, as the fourth power of the size of the elements:
the shear stresses of a laminate are quadratic in each layer, its displacement cubic.

**Reissner and Mindlin.** The shear forces alone are the gradients $R = \tfrac23\,
\mathbf{i}\cdot Q$ ($\mathbf{i}$ the identity of the symmetric tensors of the plane,
$\mathbf{i} \mathbin{\therefore} \mathbf{i} = \tfrac32\,\delta$): $R_{111} = \tfrac23 Q_1$,
$R_{122} = \tfrac13 Q_1$, $R_{222} = \tfrac23 Q_2$, $R_{121} = \tfrac13 Q_2$. With $T$ the
$6\times 2$ matrix of these gradients, $T^T f T$ is the shear compliance of Reissner and
Mindlin and its inverse $F$ their shear stiffness, $Q = F\gamma$, $\gamma_\alpha =
2e_{\alpha 3}$ the shear strains of the plate (the transverse shear stiffness $K_{11}$,
$K_{12}$, $K_{22}$ of the general shell sections of Abaqus): $\tfrac56 Gh$ for a homogeneous
plate. The warping, the part of the compliance that the shear forces leave out, weighs

$$\Delta = \frac{\lVert f - f^{RM}\rVert}{\lVert f\rVert}, \qquad f^{RM} = P f P,$$

$P$ the orthogonal projection on the gradients of the shear forces and the norms those of
the tensors of order six (Lebée and Sab's $\Delta^{RM/BG}$, the Voigt form with $\sqrt2$
an orthonormal basis): zero for a homogeneous plate and for a laminate of plies of equal
Poisson's ratios (part II), which are then exactly plates of Reissner and Mindlin; a few per
cent for others, a few per mil for a sandwich panel over a folded core whose skins are ten
times as thick as its walls (Lebée & Sab 2012). `G13` and `G23` are the moduli of the
homogeneous plate of the same thickness and shear stiffness, $6F/(5h)$. A laminate has its
closed form (Lebée & Sab 2011, part I eq. 42): in each layer of reduced stiffness $c(z)$ the
gradients load the columns of $c(z)\,(b + z\,d)$ ($b$, $d$ the blocks of $[ABD]^{-1}$ of
the moments), the shear stresses are their integrals from the free lower face, and $f =
\int \sigma_t^T S_t\,\sigma_t\,dz$, $S_t$ the compliance of the transverse shears of the layer.

**In the runs.** `plate_stiffness(mesh, materials, shear=True)` adds `bending_gradient` (the
$6\times 6$ compliance), `shear_compliance`, `shear_stiffness` ($F$, $2\times 2$),
`shear_moduli` and `warping` to its results; `homogenization.properties: [plate_shear]` (with
`plate_stiffness`, the same solutions), under the conditions of §122, gives the entries
`F11`, `F12`, `F22`, `G13`, `G23`, `warping` and `thickness`, RVE properties of the ensemble
studies as those of the stiffness; the tool *Plate stiffness* of the interface its tables
(`shear`). The plate goes to the shells of a structure as their section
(`io.write_abaqus_section`, `outputs.shell_section`): Abaqus' `*SHELL GENERAL SECTION`
given by the 21 terms of $[ABD]$ (the upper triangle by columns, the section forces $N_{11},
N_{22}, N_{12}, M_{11}, M_{22}, M_{12}$ of the strains $e_{11}, e_{22}, \gamma_{12},
\kappa_{11}, \kappa_{22}, \kappa_{12}$, the twist in engineering form as morphoGen's) and
`*TRANSVERSE SHEAR STIFFNESS` $K_{11} = F_{11}$, $K_{22} = F_{22}$, $K_{12} = F_{12}$, which
the shells that shear need of a section given by its stiffness.

**Checked** (`tests/test_plates.py`). A homogeneous plate 0.8 thick, its nodes moved at
random, 8 layers of ten-node tetrahedra across: $F = \tfrac56 Gh$ within 3·10⁻⁵ (5·10⁻⁴ on 4
layers, 9·10⁻³ on 2: the fourth power), its compliance Reissner's $6/(5Gh)\,(Q_1^2 + Q_2^2)$
and no warping, whatever its reference plane. Bimetals of moduli 10 and 30, 8 layers of
elements in each: the closed form of laminates within 2.4·10⁻⁶; of Poisson's ratios 0.3 and
0.3 no warping, of 0.2 and 0.4 a warping of 1.94 %. The unsymmetric laminate [0/45/−30/90] of
plies of carbon and epoxy turned about $z$, all 21 terms of its compliance coupled: the closed
form within 2.7·10⁻⁵ on 4 layers of elements per ply and 4.7·10⁻⁴ on 2, a shear stiffness
coupled ($F_{12} = 2.6\,\%$ of $F_{11}$) and a warping of 9.9 %. A random laminate meshed in
space and run as configured (`plate_shear` with `plate_stiffness`): isotropic in its plane,
warped by its Poisson's ratios. The template `sandwich_plate`, skins of 0.05 over a
hexagonal honeycomb 1 high (walls of 0.1, 1 apart): isotropic in shear as in its plane
($F_{11} = F_{22}$ within 10⁻⁴, nothing coupling them), warped by 0.6 %, its stiffness
2.6 GPa mm, 11 % below that of its core sheared alone between rigid skins, $G_c d^2/c$ ($d$
the distance between the middles of the skins, $c$ the height of the core; Allen 1969),
$G_c = (t/s)\,G$ the shear modulus of the walls of regular hexagons $t$ thick and $s$ apart,
where the two bounds of Kelsey, Gellatly & Clark (1958) meet; skins of 0.2, twice as thick
as the walls, give $G_c d^2/c$ within 0.2 %, skins of 0.5 7 % more (they shear
themselves): thin skins follow the walls instead of holding them, as Lebée and Sab found
(2012). Four layers of elements across the core instead of two lower its stiffness by
0.6 %. The square honeycomb of the tool *Plate stiffness* between skins of 0.05 (walls of
0.2 in cells of 1): $F_{11} = F_{22}$, near $G_c d^2/c$ with $G_c = (t/l)\,G$, the walls along
the shear.
