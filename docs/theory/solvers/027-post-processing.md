# 27. Post-processing: compliance, engineering constants, anisotropy, normalized values

**Stiffness and compliance.** Every output of an elastic stiffness $C$ (the apparent
stiffness of `homogenize` and of AMITEX_FFTP, the frames of beams, the designs of
topology optimization, the elasticity of the laws identified or learned) gives its
compliance $S = C^{-1}$ beside it, in the same notation: morphoGen's Voigt order
$(11, 22, 33, 23, 31, 12)$ with engineering shears $\gamma_{ij} = 2\varepsilon_{ij}$
($(11, 22, 12)$ for plane problems), $C$ in the units of the moduli and $S$ in their
inverse. For an orthotropic material in its axes,

$$S = \begin{pmatrix}
1/E_1 & -\nu_{21}/E_2 & -\nu_{31}/E_3 & & & \\
-\nu_{12}/E_1 & 1/E_2 & -\nu_{32}/E_3 & & & \\
-\nu_{13}/E_1 & -\nu_{23}/E_2 & 1/E_3 & & & \\
& & & 1/G_{23} & & \\
& & & & 1/G_{31} & \\
& & & & & 1/G_{12}
\end{pmatrix}, \qquad \frac{\nu_{12}}{E_1} = \frac{\nu_{21}}{E_2}\ \ldots$$

TFEL (MFront) and Abaqus order their shears $(12, 13, 23)$: morphoGen's $C_{44}$ (the
plane 23) is their $C_{66}$ and its $C_{66}$ (the plane 12) their $C_{44}$; the outputs
state the order. The Mandel form, $\sqrt 2$ on the shears, is $W C W$ for the stiffness
and $W^{-1} S W^{-1}$ for the compliance, $W = \mathrm{diag}(1, 1, 1, \sqrt 2, \sqrt 2,
\sqrt 2)$, still inverse to each other.

**Engineering constants** of a Voigt stiffness (engineering shears): with $S = C^{-1}$,
$E_i = 1/S_{ii}$, $\nu_{ij} = -S_{ij}/S_{ii}$ (contraction along $j$ under a stress along
$i$), $G_{23}, G_{31}, G_{12}$ the inverses of the shear terms $S_{44}, S_{55}, S_{66}$.

**Anisotropy.** The Voigt and Reuss averages of the bulk and shear moduli give the
universal anisotropy index $A_U = 5G_V/G_R + K_V/K_R - 6 \ge 0$ (Ranganathan &
Ostoja-Starzewski 2008), zero only for isotropy; the Zener ratio
$2C_{44}/(C_{11} - C_{12})$ of the mean cubic part (1 for isotropy); and the relative
distance, in the Mandel norm, to the isotropic stiffness of the Voigt averages.

**Porous media.** Meshes or images without their pores give the macroscopic stress as
the average over the volume element, the pores carrying none: $\Sigma = \varphi
\langle\sigma\rangle_s$ (the average over the solid times the solid fraction $\varphi$).
The macroscopic strain is not the average over the solid: it is the prescribed strain or
the macroscopic unknown of §25.

**Normalized values.** For a property $P$ (bulk, shear or Young's modulus,
conductivity) of a microstructure of solid fraction $\varphi$ whose solid phases have the
properties $P_i$ and fractions $f_i$: relative $P/P_s$ with $P_s = \sum f_i P_i / \varphi$
(the property of the solid); normalized $P / \sum f_i P_i$, which the rule of mixtures
bounds by 1; specific $P/\rho$ with the effective density $\rho = \sum f_i\rho_i$.
