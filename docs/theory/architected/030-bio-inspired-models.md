# 30. Bio-inspired models

**Nacre** (`nacre`; Jackson, Vincent & Turner 1988; Barthelat et al. 2007). Layers of
mineral tablets of thickness $t$ separated by mortar of thickness $m$ (period $t + m$);
in each layer the tablets are the cells of a planar tessellation shrunk by half the gap
$g$: Voronoi cells of germs at least a fraction of the jamming distance of their random
sequential addition apart (sheet nacre), or bricks staggered by `overlap` tablet from one
layer to the next. The distance of a point to the sides of its cell is computed as for
the grain-boundary phase (§22), in the plane. Volume fraction of tablets:
$\frac{t}{t+m}\frac{(a - g)(b - g)}{ab}$ for bricks of $a\times b$, and
$\frac{t}{t+m}(1 - 2\sqrt\lambda\,g)$ to first order for Poisson germs of intensity
$\lambda$ (the sides of a Poisson–Voronoi tessellation of the plane are $2\sqrt\lambda$
long per unit area).

**Bouligand structures** (`bouligand`; Bouligand 1972; Weaver et al. 2012). Layers of
parallel cylinders of radius $r$ at the spacing $s$, the direction of layer $k$ being
$\theta_0 + k\,\delta$; the distance to the nearest fibre axis of the layers around a
point is the exact signed distance. Without overlaps ($2r \le s$, $2r \le h$) the fibre
fraction is $\pi r^2/(s h)$. A periodic box holds whole half-turns ($n\delta = 180°m$) and
fibre families periodic in its plane: the lines normal to $(a/L_u, b/L_v)$, $a, b$
integers, at the spacing $1/|(a/L_u, b/L_v)|$; each layer takes the family closest to
its direction (cost $(\Delta\theta/1°)^2 + (\Delta s/s/0.025)^2$), the number of layers
and the pitch those closest to the asked ones (a warning tells when they differ by more
than 5 %).

**Honeycombs and wood** (`honeycomb`; Gibson & Ashby 1997). Prisms along an axis over the
cells of a planar tessellation, with walls of thickness $t$ (each cell contributes its
half): hexagonal or square lattices, random cells, or the radial files of softwood —
rectangular cells in files of width $d$ along the tangential axis, with straight radial
walls and staggered tangential walls, whose radial size and wall thickness vary through
the growth rings from earlywood to latewood. With uniform cells the radial modulus is
several times the tangential one (4 times for $t/d = 0.1$); dense latewood bands,
continuous along the tangential axis, raise the tangential modulus. Rays, ribbons of
parenchyma cells that run radially between two files, make the structure
three-dimensional. A ray of width $w$ (one cell across for the uniseriate rays of
softwoods) and height $H$ along the grain lies on the boundary of two files: over its
height its walls replace their radial wall, and each file is narrowed by $w/2$ (the
tracheids pass beside the ray). Its cells are boxes with walls of their own thickness.
Rays are added one after the other at random, never closer than one ray cell along the
grain to a ray on the same boundary or on a neighbouring one. A periodic box holds a
whole number of them, $n = \mathrm{round}(\varphi_r L_T L_L/(w H))$ for a fraction
$\varphi_r$, and since they cross the box radially their share of the volume is exactly
$n w H/(L_T L_L)$. They stiffen the radial direction, along which their walls run
continuously, more than the tangential one. With 11 % of uniseriate rays ($t/d = 0.15$,
FFT on $80 \times 80 \times 72$ voxels), $E_R$ rises by 38 %, $E_T$ by 29 % and $E_L$ by
2 %; $E_R/E_T$ goes from 1.9 to 2.0, and to 2.4 with 22 % of biseriate rays. Across
dense latewood, rays take the place of thick-walled cells: in the `wood` template (one
ring, 10 % of rays, equal seeds) they raise $E_R$ by 30 % but lower $E_T$ by 4 to 12 %
and $E_L$ by 4 %. Walls of
hexagons or squares of width $d$ take $1 - (1 - t/d)^2$ of the volume exactly; around
the cells of Poisson germs, $2t\sqrt\lambda$ to first order. Loaded along the axis,
prismatic walls (without rays) contract
freely across it, so that $E_3^* = \varphi E_s$ exactly, whatever the cells (checked by
the FFT solver to $2\cdot10^{-3}$), while the in-plane moduli come from the bending of
the walls ($\propto (t/d)^3$ for regular hexagons).

**Haversian bone** (`osteons`). A dead-leaves model of aligned cylinders (Matheron 1968;
Jeulin 1989): osteons of radius $R$ arrive at Poisson positions of the cross-section in
random order, the last on top; uncovered points are interstitial bone. With $\lambda$
osteons per unit area for a coverage $p = 1 - e^{-\lambda\pi E[R^2]}$, the top osteon over
a point is an osteon weighted by its area and the point is uniform in it, so that the
phases take, exactly: canals (the vascular porosity) $p\rho^2$; cement lines
$p\,E[R^2 - \max(R - c, \rho R)^2]/E[R^2]$; lamellar bone the rest of $p$; interstitial
bone $1 - p$ ($\rho$: the canal ratio, $c$: the thickness of the cement lines). Measured
fractions agree within their standard errors (16 realizations, about 1400 osteons each).

**Open-cell foams and trabecular bone** (`open_foam`). Struts along the edges of the
periodic Voronoi tessellation of germs (exact cells, §19), each edge taken once (its
translates removed through the torus classes of its vertices), with spheres at the
vertices for thicker nodes. Germs: Poisson points, points of a random sequential
addition, or points moved to the centroids of their cells (Lloyd 1982; centroids
estimated on random points): centroidal tessellations have the even cells of real
foams. Cells elongated by $a$ along an axis come from the tessellation of the box
shortened by $a$, stretched back. For Poisson germs of intensity $\lambda$ the edges are
$L_V = 5.832\,\lambda^{2/3}$ long per unit volume and meet at $N_V = 24\pi^2\lambda/35 =
6.768\,\lambda$ vertices of degree 4 (Meijering 1953); stretched by $a$, isotropic
lengths grow by $F(a) = \tfrac12\left(a + \operatorname{acosh}(a)/\sqrt{a^2 - 1}\right)$
($\operatorname{acos}$ and $\sqrt{1 - a^2}$ for $a < 1$), so that
$L_V = 5.832\,(a\lambda)^{2/3}F(a)/a$; thin struts take $\pi r^2 L_V$ of the volume. The
strut radius may instead be solved on each realization for a relative density, on
voxels a quarter of the radius wide.

**Branching networks** (`branching`; Runions, Lane & Prusinkiewicz 2007; Murray 1926).
Space colonization: attraction points pull the nearest node of the tree within the
influence distance; each pulled node grows a segment of length $D$ toward the mean
direction of its points; points within the kill distance of the tree are removed;
growth stops when no point is within reach. Murray's law sets the radii from the tips:
$r^n = \sum r_{\text{child}}^n$, with $n = 3$ for the minimum work of laminar flow, $n =
2$ for the pipe model of plants (da Vinci's rule); a root feeding $N$ tips has the
radius $r_t N^{1/n}$, a symmetric branching the radius ratio $2^{-1/n}$ and the area
ratio $2^{1 - 2/n}$. On a periodic box the tree grows on the torus.
