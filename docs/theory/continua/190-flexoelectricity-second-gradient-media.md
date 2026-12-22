# 190. Flexoelectricity of second gradient media (`continua.electric`)

**Enthalpy.** The `flexoelectric` theory is the second gradient medium (§171, its relaxed
strain tied by multipliers) with the potential $V$ as one more generalized degree of freedom;
with $g = \nabla V = -E$ the enthalpy $H = W(\varepsilon, K) - \tfrac12 g\cdot\kappa\cdot g +
g\cdot(e:\varepsilon) + g_lf_{lijk}K_{ijk}$ (the direct form, Abdollahi et al. 2014; Tagantsev
1986), $D = \kappa E + e:\varepsilon + f\,\vdots\,K$, $\sigma = C:\varepsilon - e^{\mathsf T}E$,
$S = A\,\vdots\,K - f^{\mathsf T}E$; the converse effect is the force $\mathrm{div}(f\cdot E)$ of
the same term. The polarization form of Maranganti, Sharma & Sharma (2006), $\tfrac12P\cdot
a\cdot P + P\cdot f_P\,\vdots\,K$ in the internal energy, gives this one with $\kappa =
\varepsilon_0 + a^{-1}$, $f = -a^{-1}f_P$ and $W$ lowered by $\tfrac12(f_P\vdots K)\cdot
a^{-1}(f_P\vdots K)$. The cubic tensor (Zubko, Catalan & Tagantsev 2013): $f_{1111} = f_{11}$,
$f_{2112} = f_{12}$ (the polarization along a gradient of a normal strain across it),
$f_{1122} = f_{1212} = f_{44}$; isotropic when $f_{11} = f_{12} + 2f_{44}$. In the
stress-charge form the shear entries of $e_{lij}$ are those of the Voigt matrix ($e_{l12} =
e_{l6}$). The elements solve the saddle point (minimum in $u$, maximum in $V$) by a sparse LU
factorization (Mao, Purohit & Aravas 2016 relax the gradients of mixed elements the same way).

**The bent plate** (derived here). Plane strain, thickness $h$, $\varepsilon_{11} = e_0 - \kappa
y$; the moduli $g_{11}, g_{12}, g_{22}$ of $K_{112}$ and $K_{222}$ (the entries of $[A]$, table 2.3
of Forest 2006), $f_T = f_{12}$, $f_L = f_{11}$. With $E = (D + f_T\kappa - f_Lw')/\kappa$, the
total stress $\sigma_{22} - S_{222}' = 0$ gives $w - \ell_e^2w'' = -\nu'\varepsilon_{11}$, $\ell_e^2
= (g_{22} + f_L^2/\kappa)/M$, $\nu' = \lambda/M$, with $S_{222} = 0$ at the faces, $w = -\nu'
\varepsilon_{11} + B\sinh(y/\ell_e)$. Writing $\mu_{\mathrm{eff}} = f_T - \nu'f_L$, $t = \tanh(h/2\ell_e)$,
$\tau = 2t/(M\ell_e)$, $\Lambda = 1 - \tau f_L^2/(\kappa h)$, $\delta = g_{12} - \nu'g_{22}$:
short-circuited, $D_2 = -\mu_{\mathrm{app}}\kappa$ with $\mu_{\mathrm{app}} = \mu_{\mathrm{eff}} -
\tau\delta f_L/(h\Lambda)$; open, $\Delta V = -\Lambda\mu_{\mathrm{app}}\kappa h/\kappa$; the bending
stiffness of the short-circuited plate $B = E'h^3/12 + g_bh - \tau\delta^2/\Lambda$ ($g_b = g_{11} -
2\nu'g_{12} + \nu'^2g_{22}$), and a free plate under $\Delta V$ bends by $\kappa =
\mu_{\mathrm{app}}\Delta V/B$, the reciprocal of the direct effect. For the strain gradient of one
length $\delta = 0$: the charge is $-\mu_{\mathrm{eff}}\kappa$ without boundary layer, the
coefficient of beams in plane strain. The apparent piezoelectric coefficient, the charge over
the strain $\kappa h/2$ of the faces, $2\mu_{\mathrm{app}}/h$, vanishes as the plate thickens
(Majdoub, Sharma & Cagin 2008).

**Cells.** Under unit macroscopic strains and potential gradients ($u = Ey + w$, $V = G\cdot y +
\varphi$, the fluctuations periodic, $\varphi$ held at one corner) the effective enthalpy $\tfrac12
EC^*E + Ge^*E - \tfrac12G\kappa^*G$. A laminate along its normal (derived here): in each layer
$w = \Sigma/M + Pe^{-s/\ell_e} + Qe^{-(t-s)/\ell_e}$, $\Sigma$ and $D$ uniform, $w$ and $S_{222} =
M\ell_e^2w' - f_LD/\kappa$ continuous, the mean strain and the mean field prescribed: $2n + 2$
unknowns, well conditioned in this basis. Two layers are centrosymmetric ($e^* = 0$); three
layers of different flexoelectric constants are piezoelectric, by $f/L$ for a period $L$ large
against $\ell_e$ (Sharma, Maranganti & Sharma 2007; Mocci et al. 2021 for lattices).

**Checked** (`tests/test_continua_couplings_electric.py`, 6 tests, 17 s): the enthalpy against
$D$, $\sigma$, $S$ to $10^{-13}$, the isotropic tensor invariant under rotations; the plate ($h =
1$, $\lambda = \mu = \kappa = 1$, $f_{12} = 0.3$, $f_{44} = 0.1$, $\ell = 0.1$): $\mu_{\mathrm{app}}$ =
0.13333, $\Delta V/\kappa$ = $-0.065904$, $B$ = 0.248889, $\kappa/\Delta V$ = 0.535714 against
0.13330, $-0.065975$, 0.248864, 0.535637 by the elements at 32 elements across, and with the
five moduli $a_1 \ldots a_5$ ($\delta \ne 0$) $\mu_{\mathrm{app}}$ = 0.141303 against 0.141258: first
order, as the bending stiffness of the second gradient alone (the relaxed strain, the $L^2$
projection of the strain, converges at first order where the double tractions are free or
jump; second order where the strain is held); the laminate of three layers ($e^*_{222}$ =
0.034309, $C^*_{2222}$ = 4.44877, $\kappa^*_{22}$ = 2.15786): errors of the cells halved at each
refinement (5.3, 3.1, 1.7, 0.88 $\cdot10^{-4}$ for $e^*$ at 16, 32, 64, 128 elements per layer),
extrapolated within $3\cdot10^{-3}$; $e^*\,s$ for the stacking scaled by $s$: 0.0914 at $s = 64$,
tending to a constant; cells of triangular inclusions: $e^*_{222} = -0.0138$, the opposite for the
reversed triangle (to $10^{-10}$), none for a centred square inclusion, none forbidden by the
mirror $x \to -x$; a homogeneous piezoelectric cell gives back its law. The LU factorization of
the saddle points takes 3 s for a cell of 32 × 32 squares and 74 s for 48 × 48 (fill-in).
