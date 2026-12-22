# 98. Monodisperse and polydisperse objects

A size of the objects of a model (the radius of fibres or struts, the radius of the
fibres of a plywood) is a number, the same for every object, or a distribution (§1:
constant, uniform, lognormal, truncated normal, discrete), one size per object drawn
independently of its position and shape. A constant law draws no random number: a number
gives the realizations of a fixed size.

**Laws scaled.** The law of $sX$ ($s > 0$) has the moments
$\mathbb E[(sX)^k] = s^k\,\mathbb E[X^k]$ and the same shape: uniform on $[sa, sb]$,
lognormal of mean $s\mu$ and standard deviation $s\sigma$, normal truncated to $[sa, sb]$
of mean $sm$ and deviation $s\sigma$, discrete on the values $s x_i$.

**A volume fraction and a law of sizes.** Where a volume fraction sets the size on each
realization (open foams, Delaunay networks, strut lattices), a law of the size keeps its
shape: the radii $r_i = s X_i$, $X_i$ drawn from the law, $s$ the root of
$p(s) = p_{\text{target}}$ (the fraction of the union on voxels a quarter of the mean
radius wide, increasing in $s$; Brent's method from $[s_0/4, 2 s_0]$, $s_0 =
\sqrt{p\,V / (\pi \sum_i X_i^2 l_i)}$ for struts of lengths $l_i$, or the radius of
uniform struts of the fraction over $\mathbb E[X]$ for lattices). A number with a
volume fraction stays refused: the fraction solves one radius.

**Fibres of several radii in contact.** Two fibres of radii $R_a$, $R_b$ touch where
their axes come closer than $D = R_a + R_b + g$; with $S = R_a + R_b$,
$\mathbb E[S] = 2m_1$, $\mathbb E[S^2] = 2m_2 + 2m_1^2$, $\mathbb E[S^3] = 2m_3 + 6m_2m_1$
($m_k = \mathbb E[R^k]$), and $\mathbb E[D^k]$ follow from the binomial expansion. Lines:
the contacts along an axis are a Poisson process of intensity $2\,\mathbb E[D]\,L_V\,
\mathbb E|\sin g|$ (linear in $D$). Finite fibres of length $l$: the excluded volume
$\frac43\pi\,\mathbb E[D^3] + 2\pi\,\mathbb E[D^2]\,l + 2\,\mathbb E[D]\,l^2\,
\mathbb E|\sin g|$ (Onsager's, averaged; the estimate of Toll of `random_walk_fibers` with
$\mathbb E[l]$ and $\mathbb E[l]^2$). The volume of a spherocylinder:
$\pi\,\mathbb E[R^2]\,l + \frac43\pi\,\mathbb E[R^3]$; of a curved fibre of contour length
$L$ (the chain of its segments, which overlap at the joints): the same, a little above.

**Plywoods.** A layer of fibres of radii $R_i$ at the spacing $s$, of thickness $h$, holds
the fraction $\pi\,\overline{R_i^2}/(s h)$, in expectation $\pi\,\mathbb E[R^2]/(s h)$,
with the specific surface $2\pi\,\mathbb E[R]/(s h)$; no two fibres overlap when the
largest diameter is at most $s$ and $h$. In a periodic box, the translations of the box
shift the index of a fibre of a family normal to $(a/L_u, b/L_v)$ by $a$ and $b$: the
family is $\gcd(a, b)$ fibres on the torus, each winding $|(a,b)|/\gcd(a,b)$ times
around the box, and each takes one radius.

**Lattices of struts of several radii.** In a periodic box each strut is drawn once (the
struts of opposite faces, a period apart, are one: `models.lattice.periodic_struts`).
Thin struts take the fraction $\pi\,\mathbb E[R^2]\,L_V$ to first order, $L_V$ the length
of the struts per unit volume ($3/a^2$, $4\sqrt3/a^2$ and $12\sqrt2/a^2$ for the cubic,
bcc and octet cells); the nodes, where several struts overlap, take it below by a few
percent. The spheres of the nodes of foams and networks take `node_ratio` times the
largest radius of the struts that meet there, and the frame of beams takes the radius of
each strut (§23, the frames of the networks).
