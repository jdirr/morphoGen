# 191. Higher-order homogenization of scalar transport (`continua.transport`)

**Correctors.** On the quadratic elements (exact mass matrices: the degree-two rule of the
stiffness leaves them singular), the two-scale expansion $\Theta = U + N^1_rU_{,r} + N^2_{rs}
U_{,rs}$ of $\mathrm{div}(k\nabla\Theta) = f$ (Bakhvalov & Panasenko 1984; Boutin 1995 for heat
conduction; Smyshlyaev & Cherednichenko 2000): $\mathrm{div}(k(e_r + \nabla N^1_r)) = 0$, $k^h_{sr} =
\langle e_s\cdot k(e_r + \nabla N^1_r)\rangle$, and $\mathrm{div}(k(N^1_re_s + \nabla N^2_{rs})) + e_s
\cdot k(e_r + \nabla N^1_r) - k^h_{sr} = 0$, the correctors periodic and of zero mean (the mean of
$N^1$ moves the origin of the moments). The gradient of the field of $G + Hy$ is $g = (e_r +
\nabla N^1_r)(G + Hy)_r + N^1_rH_{rs}e_s + \nabla N^2_{rs}H_{rs}$, and the energy of the cell less
that of the homogenized medium $G\cdot B\cdot H + \tfrac12H\cdot A\cdot H$; across a laminate
$g = H(k^hy + k^h\langle N^1\rangle)/k$, whence $A = (k^h)^2\langle y^2/k\rangle - k^h\langle
y^2\rangle$ for $\langle N^1\rangle = 0$, $y$ from the centre: negative for the cell centred on
the least conductive layer, positive on the other, as for elasticity (§173).

**Dispersion.** For the lowest Bloch mode of $-\mathrm{div}(k\nabla u) = \lambda cu$, $u =
e^{iqn\cdot y}\varphi$, the orders $(iq)^0$ to $(iq)^4$ of $\varphi = \sum(iq)^j\varphi_j$ give
$\varphi_1 = N^1_n$, $\lambda_2 = k^h_{nn}/\langle c\rangle$, the Bloch corrector
$\mathrm{div}(k(\nabla\varphi_2 + n\varphi_1)) + n\cdot k(n + \nabla\varphi_1) - \lambda_2c = 0$ and,
the third order eliminated by the weak forms of the first two (derived here),
$$\langle c\rangle\lambda_4 = \langle(n\cdot k\cdot n)\varphi_1^2\rangle - \langle\nabla\varphi_2
\cdot k\cdot\nabla\varphi_2\rangle - \lambda_2\langle c\varphi_1^2\rangle,$$
unchanged when constants are added to the correctors, and never positive (Conca, Orive &
Vanninathan 2006). Across a laminate of uniform capacity $\varphi_2' = k^h\langle N^1\rangle/k -
N^1$ and $\lambda_4 = -k^h\,\mathrm{Var}(N^1)/c$; for two layers $a$, $b$ the corrector is a
triangle wave of height $ab|1/k_1 - 1/k_2|k^h/L$, whose variance is its height squared over 12:
$\lambda_4 = -(k^h)^3a^2b^2(1/k_1 - 1/k_2)^2/(12L^2c)$. The exact branch of a laminate:
$\cos qL = \tfrac12\mathrm{tr}\prod T_i(\lambda)$, $T_i$ the transfer matrices of $(u, ku')$
across the layers (Rytov 1956). Unlike $A$, which depends on the cell, $\lambda_4$ is a property
of the medium: it is the coefficient of a dispersive homogenized equation.

**Checked** (`tests/test_continua_couplings_transport.py`, 6 tests, 11 s): a homogeneous cell,
$A = B = 0$ and $\lambda_4 = 0$ to $10^{-12}$; the laminate (conductivities 1 and 10, half and
half): $A = \mp0.0929752$ to $10^{-9}$ for the two cells, any origin; $\lambda_4 = -0.0253568745$
against the closed form to $10^{-10}$ and against the exact branch (extrapolated from $q$ = 0.02
and 0.04) to $10^{-6}$; capacities 1 and 3, $\lambda_4 = -0.0329092$ against the exact branch to
$10^{-6}$; a square cell with a disc (conductivities 1 and 10, capacities 1 and 2, 16 × 16
squares): $\lambda_2 = 1.26688$, $\lambda_4 = -0.020422$ against $-0.020426$ fitted on the Bloch
eigenvalues of the elements, the same along both axes. At $qL = 2$ across the laminate the
fourth-order branch is 6.867 against 6.706 exactly and 7.273 at the second order.
