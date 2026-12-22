# 159. Prismatic layers of mollusc shells (`prismatic_layer`, `automata.grain_growth`)

**The layer.** Between the organic periostracum and the inner nacre, the shell of the fan
mussel *Pinna nobilis* is a layer a few millimetres thick of calcite prisms, tens of
micrometres wide and up to millimetres long, wrapped in organic envelopes about 1 µm
thick (Bayerlein et al. 2014). Its sections normal to the growth axis $z$ (from the
periostracum to the nacre) are space-filling polygons with curved sides and triple
junctions near 120°. Along $z$, a prism smaller than its neighbours loses its sides one
by one (6, 5, 4, 3, each loss the end of a neighbour) and tapers into a cone that
vanishes, while the larger ones widen. The mean radius $\bar R$ of the sections ($R =
\sqrt{A/\pi}$) grows from about 24 to 33 µm over 1.1 to 1.8 mm of shell (3.1 to 5.5 µm per
mm on three samples), and the distribution of $R/\bar R$ is the same at every height.
The first prisms fill the cavities of an organic pattern formed on the periostracum
(Checa et al. 2005, after Bayerlein et al. 2014). The sections thus coarsen as a
two-dimensional polycrystal under normal grain growth, the height playing the role of
time (Bayerlein et al. 2014).

**Normal grain growth in the plane.** A boundary between two grains moves toward its
centre of curvature at the normal velocity $v = m\kappa$ ($m$: the reduced mobility, the
mobility times the boundary energy). Around a grain of $n$ sides whose triple junctions
keep their angles of 120°, the tangent turns by $2\pi = \oint\kappa\,ds + n\pi/3$ (each
junction turns it by $\pi/3$), so that

$$\frac{dA}{dt} = -m\oint\kappa\,ds = \frac{\pi m}{3}\,(n - 6)$$

(von Neumann 1952; Mullins 1956): the grains of more than six sides grow, those of fewer
shrink. On a periodic plane (a torus), Euler's relation $V - E + F = 0$ with triple
junctions ($3V = 2E$) gives $\sum n = 2E = 6F$: the grains have six sides on average and
there are $V = 2F$ triple junctions; the rates $dA/dt$ sum to zero, the total area of the
surviving grains being kept. The mean area $\langle A\rangle = A_{\rm tot}/N$ grows as
grains vanish, at the rate of the flux of grains through $A = 0$: with $\rho_n(A)$ the
number of grains of $n$ sides per unit area of grain, $-dN/dt = \sum_n \rho_n(0)\,\pi
m(6 - n)/3$. In the self-similar regime, where the scaled distributions of the areas and
of the sides no longer change (Mullins 1986), $\rho_n(A) = (N/\langle A\rangle)\,
\varphi_n(A/\langle A\rangle)$ and

$$\frac{d\langle A\rangle}{dt} = -\frac{A_{\rm tot}}{N^2}\frac{dN}{dt} = \frac{\pi m}{3}
\sum_{n \le 5} (6 - n)\,\varphi_n(0),$$

a constant: the mean area grows linearly with time, and the mean radius as $\bar R^2 -
\bar R_0^2 \propto t$ (the growth exponent 2 of Burke and Turnbull 1952). Its ratio to the
constant $K' = \pi m/3$ of von Neumann and Mullins depends only on the self-similar
distribution (1.08, measured below). Bayerlein et al. fitted their mean radii by lines
($\bar R - \bar R_0 \propto z$, the exponent 1), which a drag of the triple junctions
gives (Zöllner and Rios 2014); over their range, from 24 to 33 µm, the parabola through
the same ends departs from the line by at most 0.35 µm, at mid-height ($\sqrt{(24^2 +
33^2)/2} = 28.85$ against 28.5 µm), 1.2 % of the radius and below the scatter of their
data: their mean radii do not tell the two laws apart. Their shrinking prism S4 follows
von Neumann and Mullins ($dA/dz$ from about $-5.2$ µm at $n = 3$ to 0 at $n = 6$, a slope
of about 1.6 µm); their growing prism G3 lags behind it, which they ascribe to that drag.

**The model.** Germs of the plane normal to `axis`, at least `regularity` jamming
distance of their random sequential addition apart (Poisson points for 0), give Voronoi
cells (the organic pattern of the periostracum) that coarsen by curvature-driven normal
grain growth. The section at the height $z$ above the base of the domain is the
tessellation after the time $t = t_0 + c\,z/k_t$, with $c$ the growth of the mean area per
unit height (`coarsening`) and $k_t$ the rate of the mean area per unit time in the
self-similar regime of the scheme below (`MEAN_AREA_RATE`), so that, from the base,

$$\langle A\rangle(z) = \pi R_0^2 + c\,z, \qquad \frac{dA}{dz} = K'_z\,(n - 6), \qquad
K'_z = c\,\frac{k_{vN}}{k_t} = 0.925\,c,$$

with $k_{vN}$ the constant of von Neumann and Mullins of the scheme per unit time
(`VON_NEUMANN_RATE`). $t_0$ is the time at which the mean area of the cells reaches $\pi
R_0^2$ (`radius` $R_0$), having grown from that of the Voronoi cells by `precoarsening`:
1 starts the domain on the Voronoi tessellation, through the transient of the coarsening
(the mean area first grows at half the self-similar rate from germs at 0.7 jamming
distance, at 0.8 of it from Poisson germs), 2.5 and more on the self-similar sections (by
default 3). The mean radius of the self-similar sections is $\bar R = R_0/1.07$
(`RADIUS_RATIO`: the RMS radius over the mean radius, 1.068 to 1.076 over fourteen runs
of the scheme). The prisms are the grains followed from section to section (their
labels): none appears above the base, and each tapers and ends where its grain vanishes
(the height of its end is recorded). The organic walls (phase 0) are the points closer
than half of `wall_thickness` $w$ to the boundary of their prism, the calcite (phase 1)
the rest. Two walls of half thickness $a = w/2$ along boundaries meeting at the angle
$\theta$ overlap in a kite of area $a^2\cot(\theta/2)$, three of them at a triple junction
of 120° in $\sqrt3\,a^2$, so that the walls take

$$\varphi_w = w\,L_A - N_V\,\frac{\sqrt3}{4}\,w^2, \qquad N_V = \frac{2}{\langle A\rangle}$$

of a section ($L_A$: the length of the boundaries per unit area; $N_V$: the triple
junctions per unit area), the curvature of the boundaries adding nothing (the inner and
outer parallels of a curve change its area by opposite amounts). Each prism is a crystal
of calcite: its c-axis (the third axis of the crystal) about the growth axis by a von
Mises-Fisher law of concentration $2/s^2$ (for small angles, a tilt of RMS angle $s$,
`misorientation`), turned about it by a uniform angle (a fibre texture,
`orientations.fibre_orientations`).

**Threshold dynamics with interfaces finer than the cells** (`automata.grain_growth`).
The threshold dynamics of Merriman, Bence and Osher (1994), for many grains of equal
boundary energy (Esedoglu and Otto 2015), convolves the indicator of each grain with a
Gaussian of standard deviation $\sigma$ and gives each cell to the grain of the largest
value: over a step, the heat time $\sigma^2/2$, the interfaces move by their curvature
($m = 1$) and the triple junctions keep their angles of 120°; Elsey, Esedoglu and Smereka
(2010) grew millions of grains in this way. On a grid, cells of 0 and 1 pin the
interfaces: a disc of 40 cells of radius stays still under steps of $\sigma$ up to 3
cells, whose curvature moves its boundary by less than half a cell. Each cell therefore
holds its grain, the grain across its nearest interface and the fraction $f \in [1/2,
1]$ of its area on its side, that of a straight interface at the distance $f - 1/2$ cell
from its centre; the convolution of these fractions knows where the interfaces lie
within the cells. The two largest convolutions $u_1 \ge u_2$ give the new grain of the
cell, the grain across, and its distance to the new interface: across a straight
interface between two grains,

$$\frac{u_1 - u_2}{u_1 + u_2} = \operatorname{erf}\frac{d}{\sqrt2\,s}, \qquad s^2 =
\sigma^2 + \frac{h^2}{12}$$

(the Gaussian and the cell of edge $h$). A disc of 30 cells of radius then shrinks
steadily at 0.955 of the rate $2\pi$ of its curvature flow with $\sigma = 2$ cells. The
third largest convolution gives the distance to the second nearest interface. Beside the
other grains of the window, near the triple junctions and in small grains, the grain
across fills less than a half plane and these distances grow some 5 % too fast across
the interfaces (on a honeycomb of 8 cells of radius, +0.024 cell within one cell of the
walls): the signed distance to each interface is divided by its gradient, fitted by least
squares over the neighbours of the cell that know the interface (a level set given a
unit slope), which leaves 0.012 cell. The distances to a straight interface are then
within 0.02 cell up to one cell and within 0.1 cell up to three. The Gaussian follows the
coarsening: $\sigma = \bar R/4$, 2 cells at least (`RADII_PER_SIGMA`), the motion of a step
a constant fraction of the radius. With a fixed $\sigma$ of 2 cells the scheme slows as
the grains grow in cells, the errors within the cells weighing more against smaller
motions ($k_{vN}$ from 1.06 with 9 to 18 cells of radius to 0.99 with 16 to 33); with
$\sigma = \bar R/4$, $k_{vN}$ is 1.174 with 8 to 14 cells of radius and 1.195 with 16 to 28
(within 2 %), and the model asks for 8 cells per radius at least (`cell_size`, by default
`radius / 8`). The constants of the scheme in the self-similar regime:

* $k_{vN}$ (`VON_NEUMANN_RATE`) = 1.175: 1.169 to 1.182 over eleven runs from 3000
  germs (the mean area 3 to 9 times that of their cells, 8 to 14 cells of radius; the
  areas counted with the fractions of the cells, from step to step), 1.191 to 1.199 over
  three with 16 to 28 cells of radius ($\pi/3 = 1.047$ for the exact flow: steps of a
  quarter of the radius move the interfaces faster than their curvature, by a constant
  factor), the rate of the grains of six sides 0.013 to 0.017 of it;
* $k_t$ (`MEAN_AREA_RATE`) = 1.27: $1.267 \pm 0.009$ over eight periodic layers of the
  model (96 by 96 radii, from 2850 to 980 prisms), 1.23 to 1.44 over the eleven runs
  above (from 1000 to 330 grains), 1.28 to 1.33 over the three with 16 to 28 cells of
  radius; $k_t/k_{vN} = 1.08$.

**Sections and prisms at any point.** The sections are those of the cubic cells of
`cell_size` along the axis, each at the time of its height (the nearest step: a step
moves the interfaces by about $\sigma^2\kappa/2$, a few hundredths of the radius). Each
cell keeps its prism, the prisms across its two nearest interfaces and its distances to
them (16 bits up to $w/2 + 2h$). At any point, the signed distance to each interface
between two prisms that the eight cells around it know is interpolated (bilinearly in
the plane, linearly along the axis) over these cells, a cell that does not know the
interface giving its distance to its farther one (a lower bound); the point belongs to
the prism whose interfaces all lie farthest on its side, and its distance to the
boundary of the prism is that of the nearest. The interfaces are then straight between
the centres of the cells, and walls thinner than the cells keep their thickness at any
resolution: given the exact distances of the cells of a Voronoi tessellation, the walls
are within 3 % of their exact area for thicknesses from 0.1 to 3 cells. A periodic domain
gives sections periodic in their plane; along the axis the layer coarsens, its top and
bottom differing by the coarsening over its height (a periodic cell holds a slice thin
compared with $\langle A\rangle/c$). A domain that is not periodic is a window of a
periodic computation wider by three mean radii of the top on each side.

Checked (`tests/test_prismatic_layer.py`, 10 to 14 s, 17 s with the compilation of the
kernels): the disc (0.955 of $2\pi$, within 6 %) and the straight interface above; on a
periodic layer of 48 by 48 radii and $2\pi$ radii high (8 cells of radius at the base,
709 prisms, 237 at the top: the mean area tripled), six sides on average in every fifth
section (5.970 to 6.000, the pixels making a few junctions of four), the mean area linear
in the height at 1.031 of the asked rate (within 12 %; the deviations from the line
within 1.7 % of the top area), 1.4 % above $\pi R_0^2 + c z$ in the first section;
$dA/dz$ against $n$ over the prisms of sections half a radius apart that keep their sides
(1701 of them), the slope 0.990 of $K'_z$ (within 12 %), the rate of the prisms of six
sides 0.050 of the slope (below 0.08), the means of 4, 5, 7 and 8 sides 1.00, 0.94, 1.03
and 0.99 of $K'_z(n - 6)$ (within 20 %); the distributions of $R/\bar R$ of the lowest and
highest sections at the Kolmogorov-Smirnov distance 0.052, half its 95 % quantile for
independent samples (0.102), their RMS radius over their mean radius 1.065 and 1.070; the
472 prisms that end do so where their grain vanishes, their sections below 0.3 of the
mean area before their end, and none appears above the base; the angles between the
chords of the boundaries from one to three cells of the triple junctions, on the middle
section at four pixels per cell (2169 angles), of median 120.3° and within 4.6° of 120°
for half of them (21.3° for the Voronoi cells of as many Poisson germs); walls of 0.24
and 0.8 cell at 0.993 and 0.992 of $\varphi_w$ on voxels eight times finer than the cells
(within 3 %), the distance to the boundary below a voxel where the labels change (99 %;
two voxels at most); the c-axes at the RMS angle 9.5° for 10° (within 25 %); windows
along another axis; the round trips of every model.

**The shell of *Pinna nobilis*** (the template `prismatic_layer`). With the measurements
of Bayerlein et al. (2014): a mean radius of 24.3 µm at the base ($R_0$ = 26 µm), a
coarsening of 0.9 µm²/µm and walls of 1 µm. Over 1.5 mm the mean radius grows to 31.1 µm,
4.5 µm per mm (3.1 to 5.5 measured); the constant of von Neumann and Mullins is $K'_z$ =
0.83 µm, against about 1.6 µm fitted by Bayerlein et al. on their shrinking prism S4 (one
prism, the same order); the walls take 3.8 % of the volume (of a periodic slab of 260 by
260 µm), as a wall of 1 µm around prisms of 25 µm of radius would. The window of the
template, 250 by 250 by 500 µm on voxels of 1 µm, is generated in 7 s.
