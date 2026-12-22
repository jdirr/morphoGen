# 205. Multi-material sandwiches and impacts on layered armour (`models.sandwich`, `dynamics.armour`)

An armour against impacts and projectiles stacks layers that each do a share of the work
(Crouch 2017): a hard strike face of ceramic that blunts and erodes the projectile, a
backing that catches what passes and takes its energy (plates of metal, laminates of
fabrics), fibrous layers that stop it by the tension of their fibres, cores that crush and
spread the load, and the adhesives between them. The model `sandwich` stacks such layers
along an axis; `morphogen.dynamics.armour` gives the closed forms by which they are first
compared: the mass of the stack per unit area, the waves that cross its interfaces, the
yarns struck across, the velocity of a projectile that perforates.

**The stack.** The layers $k = 0, 1, \dots$ of thicknesses $t_k$ follow one another along
the axis $a$ from the lower face of the box raised by `offset`: the layer $k$ is the slab
$z_k \le x_a < z_k + t_k$, $z_{k+1} = z_k + t_k$, and the box beyond the stack is the phase
`outside`. A point is in the layer whose lower face is the last below it (a bisection over
the $z_k$), its coordinate along the axis first brought into the box when the box is
periodic. A plate is the phase of its layer (the rank of the layer from 1 by default:
layers of one material share a phase by `phase`); the other kinds of layers vary in the
plane.

**Tiles.** Square tiles of centres $s$ apart with joints $g$ wide between them: in the cell
$[0, s)^2$ of a point (its coordinates in the plane less the `offset` of the tiling, modulo
$s$), the tile is the square of side $s - g$ at its centre, $\max(|x - s/2|, |y - s/2|)
\le (s - g)/2$. Hexagonal tiles are the cells of the triangular lattice of spacing $s$
shrunk about their centres: the six neighbours of a centre lie $s$ from it along the
normals $n_j$ at 0°, 60° and 120°, so that its cell (the points nearer to it than to any
other centre) is the hexagon $|r \cdot n_j| \le s/2$, $r$ the point from the centre, $s$
across flats; the tile is the hexagon $|r \cdot n_j| \le (s - g)/2$, and the joint between
two neighbours is $g$ wide. The nearest centre is the nearer of those of the two
rectangular sublattices of the triangular one ($s$ by $\sqrt 3\, s$, shifted by half of
each), each found by rounding. For both tilings a tile and its cell are similar polygons of
widths $s - g$ and $s$, and the tiles fill

$$f = \frac{(s - g)^2}{s^2}$$

of the plane, the joints (the phase `matrix` of the layer, an adhesive or a void) the rest.
A periodic box holds whole tiles: its edges in the plane are whole numbers of $s$ for
squares; for hexagons the first is a whole number of $s$ and the second of $\sqrt 3\, s$
(two rows of the tiling).

**Layers of models.** A layer of a model is the realization of that model in the box of the
layer — the plane of the box, `box` thick along the axis (the thickness of the layer by
default), centred on the layer — whose phases become those of the sandwich by a table: the
phase 0 of the model (its voids, its matrix) is the phase `matrix` of the layer, its other
phases the phase of the layer, unless `phases` maps them to others (the warp and the weft
of a weave kept apart, named after them). In a periodic box a point of the layer is wrapped
into the box of the layer, periodic in its plane, and the models must fit that box as they
fit any periodic box: whole cells of lattices and TPMS, along the thickness too, and whole
repeats of a weave. The fibrous media are models of fibres with defaults. A nonwoven
**felt** is a Boolean model of worm-like chains (`curved_fibers`, §23) of persistence twice
their length, whose first directions follow the Gaussian girdle about the axis of Chatti et
al. (2018; §23): the angle $\theta$ to the axis has the density $\propto \sin\theta\,
e^{-(\theta - \pi/2)^2/2\sigma^2}$ with $\sigma = 0.25$ rad, the fibres mostly in the plane
of the felt and some across it. A chopped strand **mat** is a set of straight strands
without overlap whose directions lie in the plane (`hardcore_fibers`, §3). Their fibres are
a third of the smallest edge of the plane long by default, realized in a box as tall as
that edge (in a periodic box, fibres shorter than half of every edge) and cut to the layer:
the models are stationary, and the volume fraction of the layer is theirs. A **woven** layer
holds the plies of a 2D weave, a **woven_3d** layer a 3D weave (orthogonal by default;
§96, §110), in the box of the thickness of the layer.

**Implicit functions.** Each phase $\varphi$ has a function $\phi_\varphi$, negative in it
and zero on its boundary, the signed distance to it near the interfaces. The axis is cut
into intervals $I_j$, the layers and the box beyond the stack (over one period of a
periodic box, the layers cut to it), of signed distances $s_j$ along the axis (to an arc of
the circle of a periodic box). In the interval $j$, the function $\phi_\varphi^j$ of the
phase is $-\infty$ in a plate of the phase, and in the box beyond the stack when
$\varphi$ is `outside`; in a layer of tiles, the signed distance to the nearest tile and
its opposite in the joints: for a square of half-side $a = (s - g)/2$ at the offset
$(x, y)$ from its centre, with $q = (|x| - a, |y| - a)$, $\sqrt{\max(q_x, 0)^2 +
\max(q_y, 0)^2} + \min(\max(q_x, q_y), 0)$; for a hexagon of apothem $a$, the offset
folded by the symmetries of the hexagon onto the sector of one side, then its distance to
that side, a segment $2a/\sqrt 3$ long at $a$ from the centre (the nearest tile is that of
the cell of the point, the tiles being mirror images of one another across the sides of
their cells); in a layer of a model, the least of the functions of the phases of the model
that the table sends to $\varphi$; and $+\infty$ where the interval has not the phase.
With $d_j$ the distance to the lower face of $I_j$,

$$\phi_\varphi = \min\Big(\min_j \max(\phi_\varphi^j, s_j),\ \min_j
\max(\phi_\varphi^{j-1}, \phi_\varphi^j, d_j - w_j)\Big),$$

as the bands of a graded structure (§170): the first terms keep the phase of each interval
in it, the second glue two intervals along their face where both have the phase, within
$w_j$, half the thinner of the two (or less than the reach), and the last interval to the
first across the faces of a periodic box, so that a phase that continues across a face —
the struts of a core on its skin, the joints of tiles on their adhesive — has no interface
there. A glue is negative only where both functions are, and positive beyond the two
intervals of its face (farther than the width of one of them, more than $w_j$), so the
sign of $\phi_\varphi$ is that of the phase at every point, zero at most on the faces.
The exact meshes follow its zeros. A layer of a model whose functions are known on grids
only (from voxels) leaves the sandwich without functions at points; on grids, that layer
keeps the signs of its phases.

**The theory of the stack.** The share of a phase $\varphi$ in the stack is

$$c_\varphi = \frac{\sum_k t_k\, f_{k,\varphi}}{\sum_k t_k},$$

$f_{k,\varphi}$ its share in the layer $k$: 1 for the phase of a plate, $f$ and $1 - f$ for
tiles and their joints, the expected volume fraction of a model of two phases (from its
theory) or the fraction of the yarns of a weave, and their complements for the matrix. The
volume fraction of the phase 1 in the box is $\sum_k t_k f_{k,1}$ over the edge of the box
along the axis, when the stack fits in it. A layer whose share is unknown (a model without
a closed form, or whose phases are mapped) leaves the thickness of the stack alone.

**Areal density.** Armours are compared at equal mass per unit area, the areal density

$$m_A = \sum_k \rho_k\, t_k$$

of layers of densities $\rho_k$; for a realization, the densities of the phases of its
voxels summed, times the edge $h_a$ of a voxel along the axis, over the number $N_\perp$ of
columns of voxels along it, $m_A = (h_a / N_\perp) \sum_{\text{voxels}} \rho(\varphi)$. The
lengths of the domain are turned into metres when its unit is known, so that densities in
kg/m³ give kg/m².

**Waves across the layers.** A plane wave that crosses a layer is one of uniaxial strain:
its speed is $c = \sqrt{M / \rho}$, with the P-wave modulus $M = \lambda + 2\mu = E(1 -
\nu)/((1 + \nu)(1 - 2\nu))$ ($\sqrt{E/\rho}$ along a bar or a fibre), and the layer opposes
it the impedance $Z = \rho c$, the ratio of the stress to the particle velocity in the
wave: $\sigma = \mp Z v$ for a wave that travels forward or back. A wave of stress
$\sigma_I$ that meets an interface from $Z_1$ to $Z_2$ is reflected as $\sigma_R$ and
transmitted as $\sigma_T$; the stress and the velocity are continuous at the interface,
$\sigma_I + \sigma_R = \sigma_T$ and $(\sigma_I - \sigma_R)/Z_1 = \sigma_T / Z_2$, whence
(Meyers 1994)

$$\frac{\sigma_T}{\sigma_I} = \frac{2 Z_2}{Z_1 + Z_2},\qquad \frac{\sigma_R}{\sigma_I} =
\frac{Z_2 - Z_1}{Z_1 + Z_2}.$$

The flux of energy $\sigma^2 / Z$ is kept, $(\sigma_R / \sigma_I)^2 + (\sigma_T /
\sigma_I)^2 Z_1 / Z_2 = 1$. A compression that meets a softer layer ($Z_2 < Z_1$) comes back
as a tension, which breaks a ceramic on a soft backing, and a soft layer between hard ones
lets little of the stress through: the first front across a stack carries the product of
the shares transmitted at the interfaces it crossed, before any reflection comes back
(`transmitted_stresses`). Two bodies that meet at the velocity $v$, a projectile of
impedance $Z_p$ on a target of $Z_t$, take the same velocity $u$ and the same stress at
their contact, $Z_t u = Z_p (v - u)$, whence

$$\sigma = \frac{Z_p Z_t}{Z_p + Z_t}\, v$$

until a wave comes back from a free face (`impact_stress`).

**Yarns struck across.** A yarn of modulus $E$ and density $\rho$ is struck transversely at
the velocity $V$ (Smith, McCrackin & Schiefer 1958). A wave of strain $\varepsilon$ runs
along it at $c = \sqrt{E/\rho}$, drawing the yarn toward the point of impact at the
particle velocity $c\varepsilon$. Behind it the yarn is straight between the projectile and
a transverse front, which runs at $c\sqrt{\varepsilon(1 + \varepsilon)}$ with respect to
the stretched yarn (transverse waves on a string of tension $E A \varepsilon$ and of linear
density $\rho A / (1 + \varepsilon)$), hence at

$$U = c\left(\sqrt{\varepsilon(1 + \varepsilon)} - \varepsilon\right)$$

in the laboratory. At the time $t$, the inclined yarn runs from the projectile, $V t$ deep,
to the front, $U t$ away: its length $\sqrt{U^2 + V^2}\, t$ is the stretched yarn that the
front has swept, $(U + c\varepsilon)\, t$, the strain being $\varepsilon$ on both sides of
it. Squared, $V^2 = 2 U c \varepsilon + c^2 \varepsilon^2$:

$$V = c\sqrt{2\varepsilon\sqrt{\varepsilon(1 + \varepsilon)} - \varepsilon^2},$$

which grows with $\varepsilon$, as $\sqrt 2\, c\, \varepsilon^{3/4}$ for small strains
(`smith_velocity`, inverted by `smith_strain`). The yarn breaks at the impact beyond the
velocity of its failure strain (`critical_velocity`): 880 m/s for a strain wave of 8 km/s
and a failure strain of 3.5 %. Cunniff (1999) found the ballistic limits of fabric systems
of different fibres, at given areal densities, to scale with the cube root of

$$U^* = \frac{\sigma \varepsilon}{2 \rho} \sqrt{\frac{E}{\rho}},$$

the energy that a fibre stores per unit mass up to its failure (strength $\sigma$, failure
strain $\varepsilon$) times the speed at which the strain spreads along it
(`cunniff_velocity`, $U^{*1/3}$): a figure of merit of fibres, not a ballistic limit.

**Residual velocity.** A projectile that perforates a plate at $v_s$, above its ballistic
limit $v_{bl}$, leaves at

$$v_r = a \left(v_s^p - v_{bl}^p\right)^{1/p}$$

(Lambert & Jonas 1976), $a$ and $p$ fitted to tests. Recht and Ipson (1963) derive $p = 2$
and $a = m / (m + m_{pl})$ for a projectile of mass $m$ that drives out a plug of mass
$m_{pl}$: in a plastic impact the projectile and the plug take the velocity $m v_s / (m +
m_{pl})$, keeping $m / (m + m_{pl})$ of the kinetic energy, then spend the work $W$ that
shears the plug out, the same at every velocity. At the ballistic limit nothing is left, $W
= \tfrac12 m v_{bl}^2\, m / (m + m_{pl})$, so that $\tfrac12 (m + m_{pl}) v_r^2 = \tfrac12
m^2 (v_s^2 - v_{bl}^2) / (m + m_{pl})$ (`residual_velocity`; `plug_ratio` is $m_{pl} / m$).

These closed forms are those of elastic waves and of an idealized yarn: they rank the
layers and the fibres of a stack and frame what an explicit simulation of it computes
(`dynamics.explicit_test` with OpenRadioss, its metals by the laws of §204); they replace
neither that simulation nor tests.
