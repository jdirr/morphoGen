# 196. The starchy endosperm of wheat: starch granules in cells (`models.wheat`)

**Granules.** Wheat starch has two populations of granules: A-type granules, lenticular and
larger than about 10 um, and B-type granules, near-spherical and smaller, which are more than
90 % of the granules by number but less than 30 % of the starch by volume (McNelly et al. 2024,
who cite Kamble et al. 2023 and Lindeboom et al. 2004). For the cultivar Claire, the volume
distributions measured with a Coulter counter are a normal law of mean 20.8 um and variance
33.2 um$^2$ for the A-type granules and a log-normal law of parameters $\mu = 1.905$, $\sigma =
0.388$ for the B-type ones, 22.2 % of the starch (McNelly et al. 2024, Tables 1 and 2). The
model's laws are by number: the log-normal law of the volume becomes, by number, the
log-normal law of parameters $\mu - 3\sigma^2$ and $\sigma$ (mean 4.6 um, standard deviation
1.9 um); for the A-type granules a normal law of location 16 um and scale 5.5 um truncated to
$[10, 35]$ um has the mean by volume $E[d^4]/E[d^3] = 20.8$ um. The share of the B-type
granules by number is then

$$\frac{w/E_B[d^3]}{(1 - w)/E_A[d^3] + w/E_B[d^3]} = 0.92, \qquad w = 0.222.$$

An A-type granule is a lens of rim radius $r$ and half thickness $c = \alpha r$, two caps of
the sphere of radius $R = (r^2 + c^2)/2c$, of volume $2\pi c^2(3R - c)/3$ and area $4\pi Rc$; the
thickness over the rim diameter $\alpha$ is an assumption (0.35). The specific surface of the
starch is $S_V = 6\phi\,((1 - w)\psi E_A[d^2]/E_A[d^3] + wE_B[d^2]/E_B[d^3])$, $\psi$ the area of
the lens over that of the sphere of its volume.

**Cells.** The cells of the endosperm are the Voronoi cells of germs placed at random at least
$0.6(V/n)^{1/3}$ apart, $n$ the number of cells of the equivalent diameter `cell_size`; the
walls are the points within half of their thickness of a face between two cells. The faces of
each cell are the bisectors with the germs, or their periodic images, that share a ridge of
the Voronoi tessellation of the 27 copies of the germs. A granule is inside its cell when its
support function $h$ stays below each face moved inwards by half a wall, $n\cdot(x_c - g) +
h(n) \le d - t/2$ for the faces $n\cdot(x - g) \le d$ of the cell of the germ $g$. The cell
size and the wall thickness of the defaults are assumptions.

**Placement.** The A-type granules form early in the development of the grain, the B-type ones
later (McNelly et al. 2024). The A-type granules are placed at a reduced scale inside the
cells (random sequential addition, each in the cell of its centre; a granule that finds no
room is tried again smaller), then moved, turned and grown by hard-particle Monte Carlo (§176),
a move rejected when it brings a granule into contact with another or across a face of its
cell, the growth limited by the smaller of the clearance to the neighbours and the room in the
cell. The B-type granules are then placed small in the space left and grown among the fixed
A-type ones, each in its cell; two lists of cells keep the tests local. A granule jammed short
of its size keeps the scale it reached (the summary gives the smallest of each population), so
that the starch of a realization can fall short of its fraction when the cells are small for
the granules.

**Matrix and pores.** In a vitreous endosperm the protein fills the space between the
granules and the walls. In a mealy endosperm the matrix recedes from the points farthest from
the granules and the walls: the pores are the points of the matrix whose distance to both
exceeds a coating $t$, $t$ the quantile of the distances of random points of the matrix that
gives the porosity (the distance to a granule is its implicit function, exact for the spheres
and a lower bound near the lenses, §176). A share of the granules, debonded, is separated from
the matrix by an air gap of a thickness, the weak adhesion of starch to protein in soft
wheats; the gaps add to the air spaces.

**Stiffness.** The FFT solver gives the stiffness of a voxel image of the endosperm, between
the bounds of Hashin and Shtrikman of its phases; the air spaces of a mealy endosperm lower
it, the proxy of the hardness of the grain. The moduli of starch, protein and walls are inputs:
measured values of the components of wheat are scarce, and those of the examples are
assumptions; the modulus of a hard wheat endosperm measured in compression is 4.9 GPa once the
compliance of the instrument is corrected (Delwiche et al. 2012).

Validated in `tests/test_food_particles.py`: granules without overlap, each inside its cell half
a wall from its faces (their support functions against the planes of the cells); the starch and
its two populations at their fractions, the share of the B-type granules by number near the
closed form; a vitreous endosperm without pores, the phases of its voxels those of random
points; a mealy one at its porosity (random points within 0.005, voxels within 0.01), with its
debonded granules; the bulk and shear moduli by FFT within the bounds of Hashin and Shtrikman,
lower for a porosity of 0.1; the defaults, 92 % of the granules B-type by number.
