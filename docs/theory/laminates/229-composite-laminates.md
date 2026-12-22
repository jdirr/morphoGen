# 229. Composite laminates: plies, the classical lamination theory, transverse shear and the failure of plies (`laminates.plies`, `laminates.clt`, `laminates.failure`, `models.composite_laminate`)

A laminate stacks plies through the thickness of a plate. Each ply is orthotropic in its
axes (1 along its fibres or its warp, 2 across them in its plane, 3 through its thickness)
and lies at an angle `θ` to the axes of the laminate. `morphogen.laminates` builds the plies
of every kind a laminate may hold, its stiffness and transverse shear, its stresses, and the
failure of its plies; the model `composite_laminate` makes it a microstructure.

**Plies.** A ply in plane stress has the reduced stiffness

$$Q = \frac{1}{1 - \nu_{12}\nu_{21}}\begin{pmatrix} E_1 & \nu_{12}E_2 & 0\\
\nu_{12}E_2 & E_2 & 0 \\ 0 & 0 & (1 - \nu_{12}\nu_{21})G_{12}\end{pmatrix},\qquad
\bar Q(\theta) = T_\sigma(\theta)^{-1}\,Q\,T_\varepsilon(\theta),$$

`T_σ` and `T_ε` turning stresses and engineering strains into the axes of the ply. Its
transverse shear `diag(G13, G23)` turns as a vector, its expansions `(α1, α2)` as a strain.
Its mean over the angles is `U1`, `U4`, `U5` (Tsai & Pagano 1968). The kinds:
- **Unidirectional:** from constants, or from a fibre and a matrix of the library by the
  composite cylinders (Hashin & Rosen; Christensen & Lo for `G23`), its strengths given.
- **Fabric:** its warp and weft the plies of a 0/90 sublaminate in their shares (the mosaic
  of Ishikawa & Chou 1982), its moduli along the fibres times the crimp, its strengths those
  of the symmetric cross-ply at its last failure.
- **Mat:** isotropic in its plane, `E = U1 − U4²/U1`, `ν = U4/U1`, `G = U5`, its strengths
  those of the quasi-isotropic laminate of its ply (Halpin & Kardos 1978).
- **3D weave:** its tows along the warp, the weft and the thickness averaged at uniform
  strain with the matrix pockets (Cox & Flanagan 1997), reduced to plane stress.
- **Metal, ceramic, polymer:** isotropic plates of the library.
- **Foam:** the scaling laws of Gibson & Ashby (1997), `E = E_s φ²` and a plateau stress
  `0.3 σ_s φ^{3/2}` for open cells; for closed cells, with the share `f` of the solid in the
  edges, `E = E_s((fφ)² + (1 − f)φ)` and `σ_s(0.3 (fφ)^{3/2} + 0.4 (1 − f)φ)`.

The catalog holds:
- E-glass/MY750 of the World-Wide Failure Exercise (Soden et al. 1998), whose values come
  from Pinho et al. (2005, NASA/TM-2005-213530, Table 4). Its fibre fraction, 0.60, is that
  of its axial modulus by the rule of mixtures with the WWFE's fibre and epoxy.
- T700S/epoxy at 60 % of fibres, from Toray's data sheet (CFA-005): `E1`, `Xt`, `Xc`, `Yt`
  and `S`. `E2`, `G12`, `ν12` and `G23` come from the composite cylinders with the 3501-6
  epoxy, and `Yc` is the compressive strength of that epoxy (an estimate).

**The laminate.** Plies `k` between the heights `z_k` and `z_{k+1}` give

$$(A, B, D) = \sum_k \bar Q_k\left(z_{k+1} - z_k,\ \tfrac12(z_{k+1}^2 - z_k^2),\
\tfrac13(z_{k+1}^3 - z_k^3)\right),\qquad
\begin{pmatrix}N\\ M\end{pmatrix} = \begin{pmatrix}A & B\\ B & D\end{pmatrix}
\begin{pmatrix}\varepsilon^0\\ \kappa\end{pmatrix} - \Delta T\begin{pmatrix}N^T\\ M^T
\end{pmatrix},$$

with `(N^T, M^T) = Σ Q̄_k ᾱ_k (z_{k+1} − z_k, (z_{k+1}² − z_k²)/2)`; the stress of a ply is
`Q̄(ε⁰ + zκ − ᾱΔT)`. Held curvatures (`κ = 0`, `ε⁰ = A⁻¹(N + ΔT N^T)`) make the membrane of
a closed shell such as the wall of a cylinder under pressure. The stiffness has the form of
the homogenized plates (§125), so the panels of §132 take a laminate as they take a
homogenized plate.

**Transverse shear.** The shear stiffness `F` (`Q = F γ`) is that of the equilibrium of
cylindrical bending (Whitney 1973). A unit shear force along `x_i` makes the moment vary,
`∂M_i/∂x_i = 1`, and the generalized strains with it, `∂(ε⁰, κ)/∂x_i = C e_{3+i}`
(`C = [[A, B], [B, D]]⁻¹`). The in-plane stresses then vary as `Q̄(∂ε⁰/∂x_i + z ∂κ/∂x_i)`,
and the equilibrium of each slice gives the transverse shear stresses
`τ(z) = −∫_{−h/2}^{z} ∂σ/∂x_i dz'`. They vanish on both faces because `∂N/∂x_i = 0`, and
their resultant is the unit force. Their complementary energy
`f_ij = ∫ τ^{(i)} · Q_s⁻¹ τ^{(j)} dz` is integrated exactly by Gauss's rule (`τ` is
quadratic in each ply), and `F = f⁻¹`. A homogeneous plate gets `5/6 G h` exactly. Thin
stiff faces on a soft core get the shear stiffness of sandwich theory, `G_c d²/c` (Allen
1969). A cross-ply `[0/90]s` gets less than `5/6 G h` along the axis of its inner plies,
where the shear stresses peak.

**Failure criteria.** At the bottom, the middle and the top of each ply, its stresses
`(σ1, σ2, τ12)` meet the criterion of its kind:
- **Max stress and Tsai–Hill** (Azzi & Tsai 1965), the strengths taken by the signs of
  `σ1` and `σ2`.
- **Tsai–Wu** (1971): `F1σ1 + F2σ2 + F11σ1² + F22σ2² + F66τ12² + 2F12σ1σ2 = 1`, with
  `F12 = −√(F11F22)/2` (Tsai & Hahn 1980).
- **Hashin (1980)**, as tabulated by Dávila & Camanho (2003): fibre tension
  `(σ1/Xt)² + (τ12/S)²`, fibre compression `−σ1/Xc`, matrix tension `(σ2/Yt)² + (τ12/S)²`,
  matrix compression `(σ2/2St)² + ((Yc/2St)² − 1)σ2/Yc + (τ12/S)²`, with `St = Yc/2` by
  default.
- **Von Mises** for metals and polymers.
- **The largest principal stress** for mats.
- **Mohr–Coulomb** for ceramics, in tension alone without a compressive strength.
- **Deshpande & Fleck (2000)** for the crushing of foams: `σ̂² = (σ_e² + α²σ_m²)/(1 +
  (α/3)²)` with `α = 3/√2`.

The strength ratio `R` puts the mechanical stress, added to the residual thermal stress, on
the criterion:
- `1/FI` for the criteria of degree one without residual stress;
- the positive root of `aR² + bR + c = 0` for Tsai–Wu;
- bisection otherwise.

All the points of the plies of one kind are computed at once.

**First and last ply failure.** The first failure is the smallest strength ratio of the
plies. After it, the failed ply is discounted:
- the matrix of a unidirectional ply: `E2`, `G12`, `G23` and `ν12` times `10⁻⁶`;
- its fibres, or any isotropic ply: all its moduli.

The laminate is loaded again, until the plies left no longer carry the loads (their
compliance along the loads a thousand times that of the sound laminate). The ultimate load
factor is the largest of the sequence. Plies of the same kind at the same angle fail
together in a membrane with held curvatures, so they are merged first.

The cross-ply `[0/90]s` of E-glass/MY750 pulled along x illustrates the sequence:
- its 90° plies crack at 77.5 MPa (Tsai–Wu; 77.8 MPa by max stress, the strain of `Yt`
  exactly);
- it breaks at `Xt/2 = 640` MPa, when its 0° plies carry the load alone.

From the same sequences, the catalog's fabrics get `Xt` = 576 MPa (glass) and 1040 MPa
(carbon), crimp 0.9.

**Checked** (`tests/test_laminates.py`):
- `Q` and its turns, and the invariants as the means of `Q̄` over 720 angles;
- `A`, `D` and `F = 5/6 G h` of a homogeneous plate exactly;
- `A = h[[U1, U4, 0], [U4, U1, 0], [0, 0, U5]]` of `[0/45/−45/90]s` (10⁻¹²), `B11 = (Q22 −
  Q11)h²/8` of `[0/90]`, the coupling `B16` of `[30/−30]`;
- the shear stiffness of a sandwich against `G_c d²/c` (0.2 %), and of a cross-ply below
  `G h`, apart along x and y;
- free thermal strains, and residual stresses self-balanced;
- every criterion at the uniaxial strengths, Hashin's matrix compression, von Mises in shear
  at `Y/√3`, Mohr–Coulomb in compression without a strength, the plateau of foams;
- the strength ratios of five criteria at twenty random stresses with residual stresses,
  vectorized against one by one (10⁻⁸), each putting its stress on the criterion (10⁻⁶);
- the first and last failures of the cross-ply above;
- the fabric's modulus and strength against the cross-ply, the mat isotropic in its plane,
  the 3D weave, Gibson & Ashby's laws, plies of the library and their mappings;
- the panels: Whitney's closed form against `4π²D/b²`, and the Ritz panel against the
  closed form for a thin cross-ply (1 %);
- the model's slabs against its voxels, its theory and its round trip; the tests of every
  model.
