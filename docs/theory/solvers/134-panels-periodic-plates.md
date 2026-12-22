# 134. Panels of periodic plates: their collapse by yield lines (`homogenization.panels`, `homogenization.plate_collapse`)

**The yield lines of a plate.** A plate collapses under a lateral load by hinging along
lines: across a yield line of normal $n$ the slope of its deflection jumps by $\omega$, its
curvature concentrated on the line, $\kappa = \omega\,\delta_L\, n \otimes n$, none along
it. The power of its stresses there is $\omega\, m(n)$ per unit length, with $m(n) =
\max\{n \cdot M n\}$ over the limit moments $M$ of the plate, its membrane forces zero (a
plate whose edges let it move in its plane, as classical yield-line theory has it): the
support function of the domain of its limit moments along $n \otimes n$. On the cell, the
loading path of §133 in the basis of the line — its membrane strains, their forces held at
zero; its curvature $n \otimes n$ driven, conjugate to the moment $M_{nn}$ normal to the
line; the curvatures $t \otimes t$ along it and $n \otimes t + t \otimes n$ of its twist
held at zero ($t$ along the line) — from the curvature of its first yield, doubled until
$M_{nn}$ settles, gives $m(\theta)$, $n = (\cos\theta, \sin\theta)$, at angles evenly spaced
in $[0, \pi)$ ($n$ and $-n$ make the same line), and between them its trigonometric
interpolation (`plate_collapse(..., lines=8)`, `YieldLineMoments`). The normality of the
plastic flow makes the limit moment of the path maximize $n \cdot M' n$ over the domain:
no limit moment exceeds it along $n \otimes n$. The phases yielding alike in tension and in
compression (von Mises), the domain is symmetric, $M \leftrightarrow -M$: a hogging line
(along a clamped edge, the other face in tension) carries the moment of a sagging one,
however unsymmetric the cell, and the reference plane plays no part ($N = 0$). A
homogeneous plate: $m = \sigma_y h^2/(2\sqrt3)$, in plane strain along the line ($\sigma_{tt}
= \sigma_{nn}/2$, $\sigma_{nn} = 2\sigma_y/\sqrt3$ on each half of its thickness): $2/\sqrt3$
times the plastic moment of its section in uniaxial stress, $\sigma_y h^2/4$.

**Johansen's mechanisms.** A rectangular panel $a \times b$ under a uniform pressure $q$, its
edges S, C or F (§132): its rigid segments rotate about its supported edges, the segment of
the edge $s$ at $w_s = \theta_s d_s$ ($d_s$ the distance to the edge, $\theta_s$ its
rotation), and the deflection is the least of them, $w = \min_s \theta_s d_s$: a roof whose
ridges are the yield lines — the pyramid of a square, the ridge of a rectangle along its
longer edges with its diagonals, the lines that reach a free edge, the hinge of a strip
between two opposite supports. The region of each plane, where it is the least, is a
convex polygon: the panel clipped by the half-planes $w_s \le w_t$ (Sutherland and
Hodgman). The work of the pressure is $q\sum_s A_s w_s(c_s)$ ($A_s$ and $c_s$ the area and
the centroid of the region); the power of the lines $\sum m(\theta_n)\,|\nabla w_t - \nabla
w_s|\,L$ over the lines between regions (their normal along the jump of the slope) and
$m'(\theta)\,\theta_s\,\ell_s$ over the hinges along the clamped edges ($m'$ the moment of
the hogging lines, $\ell_s$ the length of the edge). By the kinematic theorem $q \le D/W$
for any mechanism: the collapse pressure of the panel is the least over the rotations of
its segments, a minimization in three variables at most — the logarithms of the rotations
over that of the first supported edge, on a coarse grid, then by the simplex of Nelder and
Mead from the three best (`panel_collapse`). Isotropic and supported on its four edges, the
power of a panel is linear in the rotations, $D = \sum_s (m + m'_s)\,\theta_s \ell_s$ (the
projections of the lines of a segment on its axis), and the work concave: their ratio is
quasi-convex, its minimum unique (`corners="roof"`).

**Fans at the corners.** The lines of the roof run into the corners, where the moment in
hogging that a corner held down could take is not used: a clamped square collapses at 48
$m/a^2$ by its roof, 42.85 $m/a^2$ exactly (Fox 1974, Johansen's square criterion $m' =
m$). At each corner between two supported edges (`corners="fans"`, the default) a circular
fan replaces the roof: its apex $P$ on the line of the roof from the corner (at a distance
$s$, below its length to the first other plane), its radius $R$ between the distance from
$P$ to the farther edge and $s$; its arc of lines in hogging meets the edges at $A$ and $B$,
the corner within it not moving, and its cone $w = w_P(1 - r/R)$ ($w_P$ the roof at $P$)
joins the planes of the edges along the lines $PA$ and $PB$. Its cone bends along its radii,
$\kappa = (w_P/(R r))\,e_\varphi \otimes e_\varphi$, so that over its angle $[\varphi_A,
\varphi_B]$ its radii dissipate $w_P\int m(\varphi + \pi/2)\,d\varphi$ and its arc $w_P\int
m'(\varphi)\,d\varphi$ (Gauss and Legendre's 12 points); its lines $PA$ and $PB$, $m\,\theta_1
h_1$ and $m\,\theta_2 h_2$ ($h_i = \sqrt{R^2 - d_i^2}$, $d_i$ the distance from $P$ to the
edge $i$); the line of the roof from the corner to $P$, and the hinges of the clamped edges
between the corner and the arc, go. Its work: $w_P R^2(\varphi_B - \varphi_A)/6$ over its
sector, less the roof over the triangles $CAP$ and $CBP$. Along the line of the roof from a
corner the fans of two corners never meet (their triangles stay within the regions of the
planes of their edges), so that their changes of the power and of the work add up; the
rotations of the roof and the two unknowns of each fan (logistic, from three shapes) are
minimized together by BFGS (gradients by finite differences), then polished by the simplex.
A clamped square falls to 43.32 $m/a^2$ (its fans centred on its diagonals at 0.404 $a$
from the corners, of the radius 0.449 $a$), 1.1 % above Fox's; a simply supported square
without a moment in hogging, its corners held down, to 21.66 $m/a^2$, below the straight
corner levers of Jones and Wood (22.00 $m/a^2$); with $m' = m$ it stays at 24 $m/a^2$,
exact for the square criterion (the moments $M_{11} = m(1 - 4x^2/a^2)$, $M_{22} = m(1 -
4y^2/a^2)$, $M_{12} = -4mxy/a^2$ — the centre at the origin — balance $24m/a^2$ within it,
their principal moments $m$ and $m(1 - 4(x^2 + y^2)/a^2)$). For an
isotropic plate — and for Johansen's orthotropic criterion, whose power is linear in the
curvatures — the power of the lines in hogging equals that of the lines in sagging, the
flux of the slope across the boundary of the moving part ($-\int \Delta w = \oint
|\partial_n w|$): a panel clamped on its four edges with $m' = m$ collapses at exactly twice
the pressure of the simply supported one without a moment in hogging, fans or roof.

The collapse pressure is an upper bound of the limit load of the panel. Its mechanisms do
not lift the corners (valid whether they are held down or not: the corners free to lift,
those whose corners rise are left out); the membrane action of edges that hold the panel in
its plane, which raises it, is left out; and yield lines see only the moments of curvatures
of rank one — for a plate of von Mises's criterion, whose moments of twist are bounded, the
24 $m/a^2$ of a simply supported square is an upper bound only (those moments, principal
$(m, -m)$ at the corners, lie beyond its domain).

**The interface and the runs.** The tool *Plate buckling and strength*, option *collapse
of the panel by yield lines* (with the collapse of the plate and its panel): the moments of
the yield lines of the plate at eight angles, their rows in the table of the collapse (their
first yield and their reserve) and their polar figure, and the collapse pressure of the
panel with the figure of its mechanism (its segments and its lines, dashed in hogging along
the clamped edges and the arcs of the fans, a few radii of the fans) and that of Johansen's
roof alone. In `homogenize`, the runs and the RVE studies, the property `plate_collapse`
(`homogenization.collapse`: `lines`, the number of the angles, and `panel`: its `size` and
`edges`, the lines 8 by default) gives `yield_moment_x`, `yield_moment_y` (the moments of
the lines normal to $x$ and to $y$), `yield_moment_min`, `yield_moment_max` and
`panel_collapse`.

**Checked** (`tests/test_panels.py`, `tests/test_plate_collapse.py`). The roofs, to
$10^{-9}$: a simply supported rectangle at $24m/(a^2(\sqrt{3 + (a/b)^2} - a/b)^2)$, $a$ its
shorter edge (24 $m/a^2$ for a square, its segments the faces of a pyramid); its clamped
edges hinged with the moment $i\,m$, the rectangle of Johansen's reduced edges $2a/(\sqrt{1 +
i_1} + \sqrt{1 + i_3})$ and $2b/(\sqrt{1 + i_2} + \sqrt{1 + i_4})$ (48 $m/a^2$ for a square
clamped all round); a square free on one edge at $4(7 + \sqrt{13})m/(3a^2)$, the half of the
rectangle $1 \times 2$ cut along its plane of symmetry; on two adjacent edges at $4(1 +
\sqrt{10})m/(3a^2)$, its line from their corner below the diagonal (at the slope $(\sqrt{10} -
1)/3$ of the edge, the diagonal giving $6m/a^2$); a cantilever at $2m'/a^2$; strips at
$8m/a^2$ and $8(m + m')/a^2$. An orthotropic plate, Johansen's $m_x\cos^2\theta + m_y
\sin^2\theta$: the isotropic plate $m_x$ on its affine panel, its edges along $y$ times
$\sqrt{m_x/m_y}$ (the theorem of affinity), whatever its supports; stronger along $y$, its
ridge along $x$. The fans: a clamped square at 43.31899 $m/a^2$ (to $10^{-9}$ the optimum of
the closed form of its symmetric fans, $p$ and $R$ its two unknowns), between Fox's 42.851
and $0.91 \times 48$, its fans centred on its diagonals, its corners not moving, its hinges
ending at their arcs; simply supported without a moment in hogging at half that, below the
levers' 22.00; with it at 24 $m/a^2$, without fans; clamped at twice the pressure of the
panel simply supported without a moment in hogging — a rectangle $2 \times 1$, an
orthotropic square, a rectangle whose axes of orthotropy are turned by 30° — to $10^{-9}$,
each below its roof; fans only at the corners of two supported edges. The cell: a homogeneous plate at $\sigma_y h^2/(2\sqrt3)$ within $2 \times
10^{-6}$ along every direction, its moments at the hinge $m(n \otimes n + t \otimes t/2)$
within $10^{-3}$ (the moment along the line converges more slowly than the one across it,
whose plateau stops the path), at its first yield $\sigma_y h^2/(6\sqrt{1 - \nu + \nu^2})$
(plane strain of the elastic plate, $\sigma_{tt} = \nu\sigma_{nn}$), its simply supported
square panel at 24 $m/a^2$; a sandwich, its skins and its core plastic, at $(2/\sqrt3)
(\sigma_y t(c + t) + \sigma_c c^2/4)$ within $10^{-4}$, its clamped square at 43.32 $m/a^2$
with fans and 48 $m/a^2$ by its roof; a
skin on ribs, strongest across its ribs (eight times its moment along them), each line above
$n \cdot M n$ of the hinges of the others and of the limits of each moment alone (the
support function), symmetric about $x$ within $5 \times 10^{-3}$ (its tetrahedra are not),
its square panel between those of the isotropic plates of its weakest and its strongest
lines. In homogenize, the run and its configuration; the tool *Plate buckling and strength*
(`tests/test_gui_tools_mechanics.py`): the pressure of `panel_collapse` with the moments of
its table.
