# 132. Panels of homogenized plates (`homogenization.panels`)

**The method.** A rectangle $a \times b$ of the homogenized plate — its stiffness
$[[A, B], [B^T, D]]$ (§122), its transverse shear $F$ (§123), the moments of its mass and
its thermal resultants — has its edges $x = 0$, $y = 0$, $x = a$, $y = b$ each simply
supported (S), clamped (C) or free (F). Its fields — the deflection $w$; with the shear
its rotations $\theta_1$, $\theta_2$ (Reissner and Mindlin; without, Kirchhoff and Love's
$\theta = -\nabla w$); and for an unsymmetric plate, its coupling $B$ or the first moment
of its mass not zero, its displacements $u_1$, $u_2$ in its plane — are sums of products of
Legendre polynomials $P_i(2x/a - 1)\,P_j(2y/b - 1)$ times $x^p (a - x)^q y^r (b - y)^s$,
the powers holding the essential conditions of its edges: $w$ zero on S and C (and its
slope on C for Kirchhoff and Love), both rotations on C and the tangential one on S (the
hard simple support), the displacements of the plane on the supported edges of a panel
held in its plane; the moments of its free and simply supported edges are natural. The
energy of the generalized strains of §127, integrated by Gauss and Legendre, gives the
stiffness $K$ of this space (the method of Ritz); uniform membrane forces $N$ the geometric
stiffness $\int \nabla w \cdot N \nabla w$; the mass, its first moment and its rotary
inertia the matrix $M$. Its buckling is $-K_G\varphi = \mu K\varphi$, $\lambda = 1/\mu$
(`panel_buckling`), its vibrations $(K + K_G)\varphi = \omega^2 M\varphi$, prestressed or
not (`panel_frequencies`), its deflection under a uniform pressure $Kc = f$
(`panel_deflection`). A panel free in its plane has its rigid motions there, which its
stiffness, its geometric stiffness and a pressure do not see: they are left out of the
space, orthogonally to the mass for its vibrations (so that its modes are those of the
panel). Its buckling and its deflection need supports that hold it: a clamped edge, or two
simply supported.

**The prestress.** Uniform: the membrane forces given, applied along edges that move in
the plane, or those of the panel held in its plane by all its edges (S or C) under a
change of temperature or of content (§130: $N = R_N - BD^{-1}R_M$). The bending that the
thermal moments of an unsymmetric plate would cause before it buckles is left out.

**The interface and the runs.** The tool *Plate buckling and strength*, option *panel of the plate*
(its edges $a$ and $b$, and the letters of its four edges): its buckling under the loading
of the local buckling (without it, a unit compression $N_{11}$), its natural frequencies in
hertz (with the densities) and its deflection per unit pressure, with the figures of its
first modes. In `homogenize`, the runs and the RVE studies, the property `plate_panel`
(`homogenization.panel`: `size`, `edges`, `forces`, `temperature`, `content`, `held`,
`modes`) gives `buckling`, `buckling2`..., `omega1`... and `deflection`.

**Checked** (`tests/test_panels.py`). A thin square ($h/a = 0.01$), Kirchhoff and Love:
under a compression $N_{11}$, $k = N a^2/\pi^2 D$ = 4 simply supported to $10^{-8}$ and
10.07 clamped; under a shear 9.34 and 14.64 (Timoshenko and Gere's 14.71 an upper bound of
few terms); under an equibiaxial compression 2 and 5.31 (Timoshenko and Gere 1961); its
frequencies simply supported those of the waves of its plate at $(\pi/a, \pi/a)$, its rotary
inertia with them, to $10^{-8}$, clamped $\lambda^2 = \omega a^2\sqrt{m/D}$ = 35.985 and as a
cantilever 3.471 and 8.507 (Leissa 1969; his 3.4917, of few terms, an upper bound); its
deflection under a uniform pressure 0.00406235 and 0.00126532 $q a^4/D$ (Timoshenko and
Woinowsky-Krieger 1959) to $10^{-4}$, the largest at the centre; under half its buckling
load, the $\omega^2$ of its first mode halved to $10^{-8}$. A thick rectangle ($1 \times
1.5$, $h = 0.1$) of Reissner and Mindlin, simply supported: its three lowest load factors
and four lowest frequencies Navier's, those of the global buckling and of the flexural waves
of its homogenized plate at $(m\pi/a, n\pi/b)$ (§128, §127), within $10^{-5}$. Heated and
held: simply supported, Kirchhoff's critical change of temperature $\pi^2h^2/(6(1 + \nu)\alpha
a^2)$ to $10^{-10}$; clamped, that of its equibiaxial compression; its swelling as its
expansion. A sandwich (faces 250 times stiffer than its core): long and simply supported,
its buckling the lowest of Navier's modes, two half waves along the compression (its shear
in series with its bending softening the shorter waves more; Kirchhoff and Love's plate 1.6
times as strong), to $10^{-6}$; short, simply supported or clamped, its load tends to the
shear stiffness $F$ of its core from above, within 0.5 % (the shear crimping, whatever its
supports). The same plate described about its lower face ($B$ and the first moment of its
mass not zero, its displacements in its plane among its fields): its panels those
described about its middle, simply supported to $10^{-6}$, with free edges within 2 × 10⁻⁴
(converging with the order: its displacements in its plane one degree short of the
rotations that they carry). A run of a sandwich over foam (`plate_panel`, a clamped square):
its row the panel of the plate whose stiffness and shear the same row records, to $10^{-6}$.
The tool *Plate buckling and strength*: the panel of a sandwich, that of its homogenized plate
(`tests/test_gui_tools_mechanics.py`).
