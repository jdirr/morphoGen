# 142. Hybrid architectures: two models blended across a transition (`models.hybrid`)

Multi-morphology architectures pass from one structure to another within a part: a
gyroid into a Schwarz P along a beam, a strut lattice at the core of a cylinder and a TPMS
around it. Yang et al. (2014) blend the functions of two TPMS with a sigmoid of the
position; `hybrid` blends any two models with implicit functions (§75), each solid the set
where its function $\varphi_i$ (negative inside, a signed or first-order distance) is
negative:

$$
\varphi = \alpha\,\tilde\varphi_1 + (1 - \alpha)\,\tilde\varphi_2, \qquad
\alpha = \frac{1}{1 + e^{G/w}}, \qquad \tilde\varphi_i = D\tanh(\varphi_i/D),
$$

$G$ the signed distance to the surface of the transition (`transition`): a plane across
an axis ($G = x_a - x_0$, `position`, by default the middle of the domain), a cylinder about
an axis ($G = r - R$) or a sphere ($G = |x - c| - R$; `radius` by default a quarter of the
smallest edge across the axis, `center` the centre of the domain); $w$ the `width` of the
transition ($\alpha$ goes from 0.9 to 0.1 over $4.4w$, a sharpness $1/w$).
The first model lies below the plane, inside the cylinder or the sphere ($G < 0$,
$\alpha \to 1$), the second beyond.

**Bounded functions.** Blending distances rather than the raw functions of the TPMS makes
the two terms comparable for any pair of models; but a first-order distance
$(\varphi - t)/|\nabla\varphi|$ grows without bound near the critical points of $\varphi$,
far from its surface (4 cells for a gyroid at a fraction 0.2), and would outweigh the
other model there. The bound $D\tanh(\varphi/D)$ keeps the zero set and the slope at the
surface ($D\tanh(x/D) = x - x^3/3D^2 + \dots$) and caps the values at $D$ (`scale`, by
default the larger median $|\varphi_i|$ of the two realizations on 4096 points of the
domain). The slope of the blend is then at most

$$
L \le \max(L_1, L_2) + \frac{D}{2w},
$$

as $|\tilde\varphi_1 - \tilde\varphi_2| \le 2D$ and $|\nabla\alpha| \le 1/4w$: the bound
that the exact measures (§104) and meshes (§75) use. Where $\alpha$ is within $10^{-6}$ of 1 or 0,
the hybrid is the first or the second model, voxel for voxel. Within the transition the
blend of two sheets is thinner than either (their walls do not overlap): the fraction of a
gyroid sheet blended into a Schwarz P sheet, both at 0.25, falls to about 0.19 there; wider
transitions smooth it. The blend is not periodic.

Validated in `tests/test_hybrid.py`: a gyroid sheet into a Schwarz P sheet along $z$,
equal to each model voxel for voxel far from the plane, the weight the sigmoid of the
distance, the level set negative exactly on the solid voxels and the points; an octet
lattice inside a cylinder and a sphere within a gyroid, the core the lattice, the bound of
the slope, a realization read back; the bounded functions (the same signs, the same values
near the surfaces, the blend within $D$); the default position, radius, centre and scale,
the errors; a run from a configuration to its STL surface.
