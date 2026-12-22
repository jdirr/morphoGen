# 157. Coextrusion in three dimensions: twisted wires, accumulative stacking (`models.coextrusion`, `models.stacking`)

**The question.** Drawing shrinks the section of a wire and stretches its length: the wire
of §156 is a prism, one section all along its axis, a two-dimensional microstructure. The
idea of the process, a hierarchy of elements assembled and reduced stage after stage, gives
three-dimensional microstructures in four ways: twisting the elements, stacking them in
three dimensions, printing the coextruded filament along a path, letting the filaments break
up. The first two are models here; the other two are discussed at the end.

**Twisted wires.** A wire twisted about its axis, or a bundle twisted before it is stacked
again and drawn through a hexagonal die (which restores the hexagon of the element and turns
the patch inside it), turns its filaments into helices: multifilamentary superconductors
(Nb-Ti, Nb₃Sn) are twisted so that the changing fields do not couple their filaments
(Wilson 1983), and rotational printing lays the fibres of a filament along helices (Raney et
al. 2018). With $L_k$ the lay length of the patch of the stage $k$ (the length over which it
turns once about the centre of its element; $L_n$ that of the wire), the section at the
height $z$ is that of the straight wire with each patch turned by $2\pi z/L_k$ about the
centre $c$ of its element, right-handed for $L_k > 0$. A point of the section finds its
element of each stage from the last one down, as in §156, after being turned back by the
angle of each patch:

$$
x \leftarrow c + R\!\left(-\frac{2\pi z}{L_k}\right)(x - c).
$$

The filaments follow nested helices, of helix angle $\arctan(2\pi r/L_k)$ at the distance $r$
from the axis of their patch; each section keeps the volume fractions of the straight wire,
and the wire is periodic along its axis when its lay lengths are commensurate. Drawing after
the twist stretches the lay length as the inverse of the area of the section: the lay lengths
of the model are those of the final wire. A patch that turns inside a hexagon of fixed
orientation sweeps the circle about it, of radius $R\,w_{k-1}$, with $R$ the distance of the
farthest corner of the patch from its centre in widths of its hexagons ($R^2 = 7/3$ for 7
elements, $19/3$ for 19, $79/3$ for 85). It stays inside its hexagon of width $w_k$ when
$2R\,w_{k-1} \le w_k$, that is when it covers a share

$$
\phi_k = N_e\,\frac{w_{k-1}^2}{w_k^2} \le \frac{N_e}{4R^2}
$$

of the hexagon at most: 0.75 for the whole patches (7, 19, 37, 61, 91 elements), 0.79 for 55
and 0.81 for 85, where a straight patch of 85 covers up to 0.88. The patch of the wire turns
in its round jacket, without such a limit. The model `coextrusion` takes the lay lengths
`twist` (the wire first) and refuses a twisted patch that would cross the sides of its
hexagon.

**Accumulative stacking.** The three-dimensional counterpart of the bundling stacks cubes: a
particle (a ball or a cube) in a cube of the matrix is the element of the stage 0, of width
$w_0$; $m \times m \times m$ elements stacked and wrapped in a wall of the matrix make an
element of the stage 1, $m^3$ of those in a new wall an element of the stage 2, and so on:
$n$ stages give $m^{3n}$ particles in a hierarchy of walls, W-0 between the particles, W-$k$
between the stacks of the stage $k$, the last, W-$n$, the can of the sample. Plastic
deformation keeps the volume: drawing shrinks a section and stretches a length, rolling thins
a sheet and spreads it, nothing shrinks a body in all three directions. The stages of a
stacking are therefore made at their own sizes: cubes cut, stacked and consolidated
(diffusion bonding, hot isostatic pressing of a canned stack), powders of coated particles
pressed, granulated, coated and pressed again, elements printed with several materials
(Skylar-Scott et al. 2019), or particles assembled into clusters of clusters. Without the
reduction of the drawing the hierarchy spans $m^n$ from the elements of the stage 0 to the
sample, and the particles are made at their final size. In one dimension, accumulative roll
bonding stacks and rolls sheets (Saito et al. 1998; the Cu-Nb nanolaminates, Carpenter et
al. 2012); an interlayer added at each cycle would make a hierarchy of layers.

With $F_k$ the fraction of the particles and of the walls W-0 … W-$(k-1)$ ($F_0$ that of the
particles, $F_{n+1} = 1$) and $\phi_k = F_k / F_{k+1}$ the share of its inner stack (of its
particle, $k = 0$) in an element of the stage $k$, the sample of side $L$ has

$$
(m\,w_{n-1})^3 = F_n\,L^3, \qquad w_{k-1} = \frac{w_k\,\phi_k^{1/3}}{m}, \qquad
d_0 = w_0 \left(\frac{6\,\phi_0}{\pi}\right)^{1/3} \text{ (balls)}, \qquad
a_0 = w_0\,\phi_0^{1/3} \text{ (cubes)}.
$$

Two neighbouring stacks of the stage $k$ are $t_k = w_k\,(1 - \phi_k^{1/3})$ apart (the
thickness of the walls W-$k$), the can is $(L - m\,w_{n-1})/2$ thick and the balls are
$w_0 - d_0$ apart at their closest ($\phi_0 \le \pi/6$). A wall costs more volume in three
dimensions than in two: walls of a twentieth of the width of their element leave
$0.95^3 = 0.857$ of it to the stack inside, against about $0.95^2 = 0.903$ of a hexagon to
its patch, and the particles fill $F_0 = \prod_k \phi_k$ of the sample, a fraction that falls
faster with the stages than that of the filaments of a wire. Without a can (its fraction 0)
the stacks fill the cube: a sample that fills a cubic box is the periodic tiling of one
element of its last stage.

The elements are cubes on cubic lattices: a point lies in the stack of a stage when each of
its coordinates does, and finds its element along each axis by itself. Along an axis, from
the last stage down, the coordinate $u$ from the centre of the stack either leaves it
($|u| > m\,w_k/2$: the wall of the stage above) or moves to the centre of its element,

$$
u \leftarrow u + \frac{m\,w_k}{2} - \left(i + \tfrac{1}{2}\right) w_k, \qquad
i = \left\lfloor \frac{u + m\,w_k/2}{w_k} \right\rfloor;
$$

the phase of the point is the wall of the highest stage it leaves along one of its three
axes, or, in an element of the stage 0 along all three, the particle or W-0. The image of a
box takes one such pass over the centres of its voxels along each axis. Phases: 0 outside the
sample, 1 the particles, $2 + k$ the walls W-$k$ (the last the can).

**The microstructures.** The particles sit on a simple cubic lattice, gathered in cubes of
$m^3$, these in cubes of $m^3$, and so on: clusters of clusters, as in a Cantor dust of a
finite number of levels. With walls in the same proportion at every stage the arrangement is
self-similar over the stages, of dimension $3 \ln m / \ln(m\,\phi^{-1/3})$, below 3 (2.2 for
the template `accumulative_stacking`, from its elements of the stage 0 to those of its last
stage). The matrix is a hierarchy of closed cells, cubic cells
within cubic cells, connected about isolated particles; with cubes and thin walls W-0, a
three-dimensional brick and mortar with joints of several thicknesses; with the roles of the
phases exchanged (the walls of the reinforcing metal), a hierarchical closed-cell lattice.

**Homogenization.** Without a can the sample is a periodic cell, and the FFT of its voxels
gives its stiffness and its conductivity (cubic symmetry). The template
`accumulative_stacking`, 512 balls of niobium in three stages of $2 \times 2 \times 2$
(5.07 % of niobium on $128^3$ voxels, 29 s), conducts 53.19 MS/m, 0.04 % below the
Hashin–Shtrikman upper bound (53.21 MS/m), the bound of the coated spheres whose coating
conducts: walls of copper at every stage carry the current around isolated particles,
whatever their hierarchy. Its bulk and shear moduli, 137.12 and 47.88 GPa, lie at the
bounds within 0.02 % (the contrast of the two metals is low), its Zener ratio 0.9995. The
hierarchy shows through the sizes of its phases: the walls are films, whose conductivity the
scattering of the electrons on their faces lowers (Fuchs 1938; Sondheimer 1952; the
counterpart of the wires of Dingle in §156) and whose strength rises as they thin, and the
walls of each stage, of their own thickness, are materials of their own. The route of §156,
scale by scale, has a spherical counterpart: each stage a stack of the homogenized stage
below in its wall, as a coated sphere, by the assemblage of composite spheres of Hashin
(1962) for the bulk modulus and the conductivity, and the generalized self-consistent scheme
(Christensen & Lo 1979) or the $n$-layered spheres (Hervé & Zaoui 1993) for the shear. It is
not implemented here, and a cube of stacks is a sphere only on average.

**Printing coextruded filaments.** Multicore–shell nozzles print a coextruded filament along
a toolpath, its section a hierarchy of cores and shells (Mueller et al. 2018); rotating
nozzles lay helical fibres in it (Raney et al. 2018); multimaterial multinozzle heads switch
its materials along the path (Skylar-Scott et al. 2019). The hierarchy of the section then
follows the path of the woodpile, the lattice or the spiral that the filament builds: the
struts of a lattice with the section of a wire, a nesting in the spirit of §137 that is not a
model here.

**Breaking up the filaments.** Annealed, a drawn filament is unstable: capillarity grows the
undulations of its radius longer than its circumference (Rayleigh 1878), the fastest of
wavelength $\lambda = 2\sqrt{2}\,\pi\,r \approx 8.89\,r$ when the matter moves along the
interface (Nichols & Mullins 1965), and the filament breaks into a chain of balls of diameter
$(6\,r^2\lambda)^{1/3} \approx 1.88\,d_0$, one every $\lambda$. Chains of balls along the
wire, in the hierarchy of its channels, would be a third three-dimensional microstructure of
the process. They fit in the hexagons of the stage 0 only when $1.88\,d_0 \le w_0$, a share
$\phi_0 \le 0.26$ of the hexagon: the filaments of the wires of §156 ($\phi_0 = 0.75$,
$d_0 = 0.91\,w_0$) cannot break into such balls without touching their neighbours, and their
breakup stays an undulation or gives particles elongated along the wire. Not a model here.

**What runs here.** `coextrusion` takes `twist`, the lay lengths of the stages, the wire
first (a number twists the wire alone, a negative one to the left); its summary gives the
helix angles at the rims of the twisted patches, and its images are computed slice by slice.
`accumulative_stacking` takes `stages`, `stack` ($m$), `fractions` (the particles, then the
walls W-0 … W-$n$, the last the can, possibly 0), `particle` (`ball` or `cube`), the `size`
and the `center` of the sample; its summary gives the widths of the elements and the
thicknesses of the walls. Both describe their phases by implicit functions, which the
conforming meshes cut and the sections sample on their plane. Those of the stacking are exact
signed distances: the elements of a stage fill the product of the stacks of the stage along
the three axes, whose signed distance follows from the signed distances $s_a$ along each axis
(the largest inside, $\sqrt{\sum_a \max(s_a, 0)^2}$ outside), the nearest particle is the
nearest along each axis, and a wall W-$k$, the elements of the stage $k$ less those of the
stage $k - 1$, takes the larger of their two functions, the second turned over. Those of the
wire are distances in its section, to the outline of the patch that the element of the stage
above holds or to the disc of the filament: exact near the interfaces and, away from them, no
less than the distance to the sides of that element plus the narrowest channel, beyond which
the patches of the other elements lie (continuous lower bounds of the distances); those of a
twisted wire turn with its patches, their slopes along the axis below $\sqrt{1 + v^2}$, with
$v$ the speed of the turns. The tests check the twisted sections against the straight ones
turned along each axis and a lay length further, the bundles of a stage turned about their
centres, the fractions of each twisted section, the sizes of the stackings, their fractions
by random points, their $m^{3n}$ particles counted, the periodicity of a sample without a can,
and the implicit functions: their values at known points, their signs against the phases,
never farther than the sampled points of the other phases, the same on grids and at points,
those of a twisted wire the functions of the straight one at the points turned back.
