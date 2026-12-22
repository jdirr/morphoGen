# 149. Beams of deformable sections: the first-order kinematics of Durville (`beams.elements`)

The wires are beams whose sections stay plane but deform in their plane (Durville 1998,
2021): the particle of material coordinates $(\xi_1, \xi_2)$ in the section (a disc of
radius $\rho$) and $s$ along the fibre is placed by the centre of the section and two
directors, neither unit nor orthogonal,
$$
x(\xi_1, \xi_2, s) = r(s) + \xi_\alpha\,g_\alpha(s),
$$
nine degrees of freedom per node and no rotation (the large rotations need no
parametrization). The initial configuration $X = R + \xi_\alpha G_\alpha$ (a helix, a straight
line) is free of stress. At a particle, the covariant vectors are $a = (g_1, g_2, r' +
\xi_\alpha g_\alpha')$ now and $A = (G_1, G_2, R' + \xi_\alpha G_\alpha')$ initially; with
$\Phi = [A_1\,A_2\,A_3]$, $F = [a_1\,a_2\,a_3]\,\Phi^{-1}$ and the Green-Lagrange strain $E =
(F^TF - I)/2$, taken in the orthonormal frame $Q$ of the initial section (its axis 3 along
the fibre): $\hat E = (M^T c M - I)/2$, $M = \Phi^{-1}Q$, $c_{ij} = a_i\cdot a_j$. Durville
expands $\Phi^{-1}$ to first order to integrate polynomials over the section; here
$\Phi$ is inverted at each point of a quadrature of the section, exactly.

**Poisson locking and the law.** The strain of the section is uniform across it: the
transverse strains cannot follow the axial strain that varies across the section in
bending, and a Saint-Venant-Kirchhoff law locks (too stiff by $(1-\nu)/((1+\nu)(1-2\nu))$).
Durville's remedy keeps Poisson's coupling for the strain of the centre of the section,
$\hat E_0 = \hat E(0)$, and drops it for the parts that vary across it:
$$
w = \tfrac12\,\hat E_0 : C_0 : \hat E_0 \int dA + \int \tfrac12\,(\hat E - \hat E_0) :
C_{os} : (\hat E - \hat E_0)\,dA,
$$
$C_0$ the isotropic law (Lamé's $\lambda$, $\mu$), $C_{os}$ the Young modulus on the normal
strains and, unlike Durville's $E$ on all of them, the shear modulus on the shears: a
straight wire has then the stiffnesses $EA$ in tension (its section contracting by $\nu$),
$EI$ in bending, $GJ$ in torsion (a circular section does not warp) and $GA$ in shear. The
energy is a potential: the tangent is symmetric.

**Elements.** Three nodes, quadratic along the fibre (Durville); two points of Gauss
(reduced, against shear and membrane locking); over the disc a product of three points of
Gauss-Legendre in the radius and eight in the angle (exact for the polynomials of the
strains). With $f_q = Fe_q$ (the columns of $FQ$) and $b_J = M^T C_J$ ($C_{iJ}$ the
coefficient of the nodal vector $J$ in $a_i$), the gradient of the strain is $\partial\hat
E_{pq}/\partial q_J = (b_{Jp}f_q + b_{Jq}f_p)/2$ and the geometric tangent $(b_J\cdot\hat S
b_K)\,I$; the forces and the tangents are products of small matrices over all the points.

Validated in `tests/test_beams.py`: a straight beam in tension ($EA$ within $10^{-4}$, its
section contracting by $\nu$), torsion ($GJ$, $10^{-6}$) and bending ($EI$, $10^{-6}$); a
cantilever whose end turns by a quarter of a turn bends into a quarter of a circle (the end
on the arc within $5\times10^{-3}$ of the radius, the moment $EI\theta/L$ within
$10^{-3}$); the forces of a helical fibre, free of stress at rest, the derivatives of its
energy and its tangent that of its forces.
