# 203. Printability by a process, toolpaths and 3MF packages (`printing`)

The measures of §147 take the thresholds that one gives; a process gives its own, with
the references they come from, and the checks below give its verdict on a part, the map of
its faults and the part made printable (`analysis.printability` with a `process`), the
bodies and STEP files of §145 joined by the struts, slices and toolpaths of 3MF
(`io.printing`) and by the toolpaths as G-code (`io.gcode`).

**The part.** A part is the box of a realization, or a voxel image: its solid the phase 1
(the struts, plates or walls of the architected materials), or all the wires of a strand or
a rope (`solid` names another phase, or several), its voids filled by the process with
powder or resin until the part is cleaned, built layer by layer along `build` from the face
opposite to it, on the build plate. The function of a solid of several phases is the
opposite of the least function of the other phases: it vanishes on the boundary of the
solid only, not between two of its phases that touch. A periodic cell is printed as one
cell; a sample of several cells is a non-periodic domain of their size. Its lengths are in
the unit of its domain (`Domain.unit`; millimetres when it gives none, as STL and 3MF
files are read), the limits of the processes in metres (`printing.processes`). A
realization is checked on voxels a sixth of the smallest limit of the process (walls,
holes, gaps, struts), with at most $256^3$ voxels; the struts of unions of spherocylinders
are also checked exactly.

**The processes.** The file `printing/data/processes.yaml` gives ten processes in the
categories of ISO/ASTM 52900 (powder bed fusion of metals by a laser and by an electron
beam, of polymers by a laser; vat photopolymerization, by a laser or a projector, and by two
photons; material extrusion; material jetting; binder jetting; directed energy deposition
of powder and of wire) and their limits, each with its references. A value is the design
recommendation for usual conditions of the best source that gives one: journal articles,
then theses and reviewed proceedings, then the design guides of the makers of machines and
of service bureaus (read on 1 December 2026); where a study reports only what one machine
built at its limit, the recommendation is kept and the limit goes to the note of the
process. No value comes from a standard: the design standards (ISO/ASTM 52911-1 to 52911-3,
VDI 3405 Part 3) give theirs in parts that are not public. Angles are measured from the
plate, as the downskin angle of ISO/ASTM 52911-2. Thin struts stand at lower angles than
surfaces, which lose more heat downward and rest on nothing: 30° against 45° in laser
powder bed fusion of metals (Calignano 2014, in the review of Echeta et al. 2020; Thomas
2009), whence the self-supporting angle of struts `strut_overhang`, at most `overhang`. The
values are those of a process; a machine, a material and parameters of one's own replace
them.

**Thin walls and narrow pores.** The solid thinner than `min_wall` is what the opening of
the solid by a ball of diameter $w$ = `min_wall` leaves out (Matheron 1975; Serra 1982): the
points that no ball of that diameter inside the solid covers, whose local thickness is
below $w$ (Hildebrand & Rüegsegger 1997). On voxels, the centres are the voxels deeper than
$w/2$ in the solid, their depth the distance to the nearest voxel outside it less half a
voxel (the boundary lies halfway between two voxels), and a voxel is covered when it lies
within $w/2$ of a centre: a wall of $n$ voxels is seen thin within one voxel of its
thickness. Balls do not reach the convex edges and corners of thick parts (a right angle
within $(\sqrt2 - 1)\frac w2$, the corner of a cube within $(\sqrt3 - 1)\frac w2$), which are
not thin walls: the covered voxels are dilated by $(\sqrt3 - 1)\frac w2$ and the diagonal of
a voxel (on a grid, the corner of a solid block lies up to 1.4 voxels beyond the distance
of the continuum, measured for $w/2$ from 2 to 7 voxels), which also leaves out the ends of
narrow parts within that distance of thick ones. The voids narrower than `gap` (`min_hole`
for a process that gives no gap) are found the same way on the voids, the outside of the
box counted as void (padded by more than the ball): the slots, and the corners where struts
meet, in which two surfaces so close fuse. Checked: plates of 0.3 and 0.7 mm against a
limit of 0.4 mm, all thin and none; slots of 0.3 and 0.7 mm against 0.5 mm, the first
narrow (but its ends within the tolerance of the open faces), the second not; solid blocks,
for $w/2$ of 2.5, 4.5 and 5.5 voxels, none thin.

**Closed cavities, drainage and loose pieces.** The voids that no path of face-connected
voids joins to a face of the box are closed cavities, full of the powder or resin of the
process (`trapped`: an error when the process leaves material in them; the report advises
escape holes of `drain` at least). The voids that the process cuts off from the outside,
behind channels narrower than `gap`, which fuse, keep their material too (`drainage`, an
error): the voids out of reach of a ball of diameter `gap` coming from the outside, the
narrow channels themselves left to `pores`. The voids that a ball of diameter `min_hole`
does not reach lie behind channels narrower than the narrowest hole of the process, which
let the powder out slowly (a warning): the windows between the cells of a bcc lattice of
2 mm with struts of 0.5 mm are narrower than the 1 mm of laser powder bed fusion. The
reached voids are the centres of the balls that fit in the voids (the outside of the box
void, wide enough for them), the components of these centres that reach the outside, the
voxels within the radius of them, and within the tolerance of the corners (the corners of
the cavities they reach, which a ball does not enter but loose powder leaves): the drainage
of pore morphology (Hilpert & Miller 2001). The solid that no face-connected path joins to
the plate (the face of the box opposite to the build direction) floats in the powder or
falls in the resin (`islands`). Checked: a hollow cube of 4 mm, closed (one cavity, escape
holes of 2 mm advised); drilled by a hole of 0.3 mm, open but cut off for holes of 0.5 mm
(its cavity flagged, the channel a narrow pore), slow to clear when gaps of 0.2 mm stay
open; by a hole of 1 mm, drained.

**Overhangs.** A layer of voxels is built where the supported solid of the layer below lies
within $h/\tan\theta$ in its plane ($h$ the voxels along the build direction, $\theta$ the
self-supporting angle measured from the plate: `overhang`, `strut_overhang` for a union of
spherocylinders), from the first layer, which lies on the plate (Langelaar 2016, 2017, on
voxels of any size): the solid of the other layers is unsupported, and so is what lies on
it. A process that needs no supports (a powder bed that carries the part) skips the check,
and so does one that supports every overhang (material jetting); with a `bridge` span, the
unsupported regions of a layer (8-connected in its plane) that stretch at most that far and
rest on supported solid of the layer at two places at least, or all around, are bridges,
which extrusion builds between supports; a region that touches it along one edge only (the
overhang of an inclined wall or strut) is a cantilever. Checked: a staircase rising one
voxel per voxel, supported at 45° and not at 50°; an arm stretching out of a column at the
top, unsupported but its first voxel; a beam of 3 mm between two columns, a bridge for
spans of 5 mm and not of 2 mm; an arm of 2 mm out of one column and a ledge around a
column, not bridges; the lid of a tube, a bridge all around.

**Struts.** The spherocylinders of a union are checked exactly: their diameters against
`min_strut`, their inclination on the plate $\arcsin(|d\cdot b|/|d|)$ ($d$ the axis, $b$ the
build direction) against the self-supporting angle of struts (the struts more horizontal
than it need supports, unless they are horizontal, their ends within a layer, and no longer
than a bridge: an inclined strut is built from its lower end, as a cantilever), and their
slenderness against `slenderness` when the process gives one. The body diagonals of the bcc
cell rise at $\arctan(1/\sqrt2) = 35.26°$: above the 30° of the struts of laser powder bed
fusion of metals, below the 45° of material extrusion.

**Fixes.** `make_printable` removes the faults from the voxels, in this order: the walls
thinner than `min_wall` thickened to it (balls of diameter `min_wall` and half a voxel on
the ridges of the depth of their voxels, the medial axis of the thin parts, moved into the
box where a ridge lies nearer to one of its faces than half the width: a strut cut in half
by a face is thickened inward), the pores narrower than `gap` filled (the closing of the
solid by a ball of that diameter, what the process closes anyway), the closed cavities
filled, the unsupported solid removed (the part as it is built without supports), the
loose pieces removed; the volume each fix adds or removes is kept in the metadata.
Checked: after the fixes, the checks of the faults fixed pass; a strut on a face of the
box, cut to 0.2 mm, thickened to 0.4 mm.

**Reports.** A finding fails with an error (the process cannot build the part as it is:
walls and struts too thin, closed cavities full of powder or resin, loose pieces,
overhangs to support) or a warning (it builds it with defects or extra work: narrow pores,
undrained voids, a share of the solid at fault below $10^{-3}$); a part is printable when
no error is left. The map of a report gives each voxel its fault (void, solid, thin wall,
unsupported, island, narrow pore, trapped void, undrained void), for a viewer.

**The literature.** The values of the processes are recommendations; the file
`printing/data/literature.yaml` holds what the peer-reviewed literature reports on them,
64 results from 34 journal articles, theses and reviewed proceedings (no guide of a maker or
a bureau), each with its kind (a design rule of its authors, the extreme that was built,
what failed, a law), its material, its conditions and the confidence with which it was
read. A limit $v$ that is a smallest size or angle is set against the results on its
process (`printing.literature.compare`): laxer when $v$ lets through what failed ($v \le$
the largest value that failed) or less than anything built or recommended ($v <$ the
smallest of them), stricter when it asks for more than all of them ($v >$ the largest),
within otherwise; a largest size (the bridge, the slenderness) is read with $-v$, a layer
is within the range of the layers of the literature or differs from it. The limits are
kept: most results were built with parameters tuned on one machine, which the margins of a
recommendation for usual conditions leave out. In laser powder bed fusion of metals, walls
of 0.4 mm stand with the standard parameters and 0.2 to 0.3 mm fail (Kranz et al. 2015),
struts stand down to 20° from the plate (Hossain et al. 2021) against the 30° of the
process. A check that fails cites the results on its limits (`CHECK_CRITERIA`).

**The steps of the layers.** A surface at $\theta$ from the plate built in layers of thickness
$t$ is a staircase: each layer a tread of $t/\tan\theta$ and a riser of $t$. Across its mean
line, which rises at $\theta$, a tread falls by $(t/\tan\theta)\sin\theta = t\cos\theta$ and a
riser rises by $t \cos\theta$: the profile is a triangle wave of height $t\cos\theta$, whose
heights are spread evenly whatever its two slopes, so that its mean deviation from its mean
line is a quarter of its height,

$$R_a = \frac{t \cos\theta}{4},$$

the stair-step term of the roughness of Strano et al. (2013), $0$ on vertical walls and on
flat faces, $t/4$ on faces close to the plate, to which the particles stuck to the surface
add, the more on downward faces. Over a surface, $R_a$ of each face is weighted by its area
(`surface_roughness`); on a sphere, the mean of $\cos\theta$ over its area is $1/2$. Checked
against a staircase drawn point by point, within $2\times10^{-3}$, and on an octahedron, whose
faces stand at $54.7°$ from the plate along any axis.

**The walls of directed energy deposition.** $n$ tracks of width $d$, each overlapping the last
by a share $r$ of its width, build a wall $E = n d - (n - 1) r d$ thick; it must be at least
the thickness $e$ wanted plus half the accuracy $a$ of the process (Ponche et al. 2012),
whence the fewest tracks

$$n = \max\left(1, \left\lceil \frac{e + a/2 - r d}{d (1 - r)} \right\rceil\right),$$

two tracks of 0.8 mm overlapped by 0.3 for a wall of 1 mm and an accuracy of 0.2 mm: a wall
of 1.36 mm (`deposited_wall`).

**Toolpaths.** `toolpath` cuts a part into layers of the thickness of the process from the
bottom of its box and traces each at its mid-height on a grid of its plane (a quarter of
the beam spot, a fifth of the bead): the section of the solid, from the implicit function
of the realization where it has one, from its voxels otherwise; the signed distance to the
boundary of the section in the plane, from the exact Euclidean feature transform of the
grid refined to the foot of the boundary (within about a tenth of the spacing for an
implicit section, half of it for voxels); the contours, iso-lines of that distance by
marching squares, counter-clockwise around the solid and clockwise around its holes, the
first at the compensation of the beam (the radius of its spot, half a bead), each next one
a hatch distance or a bead deeper. A beam (powder bed fusion, vat photopolymerization)
fills the last contour with hatches turned by 67° from one layer to the next, clipped
exactly where they cross the contour and run in a zig-zag; beads (material extrusion,
directed energy deposition) fill it with lines at +45° and -45° in turn, spaced by the
bead over the density of the infill and joined into polylines. Material and binder jetting
print whole layers through the nozzles of a print head: they have no toolpath, and their
slices describe their layers. Checked: a box, one rectangle per layer within a tenth of the
spacing of the grid, hatches turned by 67°; a tube, two loops wound in opposite ways and no
hatch in its hole; a cubic lattice, a loop per strut cut between the planes of its nodes;
infills of density 0.4 and 1 within 5 %; two layers of different phases that touch at the
nodes of the grid, printed together, one loop around both; a strand whose layers are two
phases, the loops of the same strand of one phase.

**3MF packages.** `write_3mf` writes the parts for the machines in the format of the 3MF
Consortium, XML parts in a ZIP archive (Open Packaging Conventions): closed surfaces as
meshes of the core specification (1.4.0), their vertices merged, each body with a base
material of its own (§145); the struts of a union of
spherocylinders as a beam lattice (Beam Lattice 1.2.0: shared vertices, the radius at each
end, round caps, the spheres larger than the struts at the nodes as balls, the lattice
clipped by the box of its domain); slices (Slice 1.0.2: closed polygons per layer,
counter-clockwise around the solid); a toolpath (Toolpath 1.0, with the UUIDs of
Production 1.2): its profiles (the radius of the spot, the width and height of the
beads), one part per layer with its contours as loops, its hatches as hatch segments and
its infill as polylines, in integer units, the power of ten of the unit of the model at most a
micrometre and a hundredth of the layer. `read_3mf` reads them back and `check_3mf` lists
what breaks the rules that no schema checks (meshes closed and oriented, required
extensions, layer parts and their relationships). The Toolpath extension is recent: the
reference library lib3mf 2.5.0 does not read it, and the toolpaths are checked against the
specification only. Checked: a box read back exactly; a cubic lattice, 108 beams on 81
vertices; toolpaths read back within half a unit; broken packages caught.

**G-code.** `write_gcode` (`io.gcode`; `Toolpath.write` for `.gcode` files) writes the same
paths in the G-code of numerical control (ISO 6983), in the plain dialect of the RepRap and
Marlin firmware that many machines and programs of additive manufacturing read: in
millimetres (`G21`) and absolute coordinates (`G90`) whatever the unit of the part, each
layer reached at its top (`G0 Z`), each path by a travel (`G0`) and traced by printing moves
(`G1`) at the feed rate of its speed (mm/min: the `laserspeed` or `depositionspeed` of its
profile, or one's own), the contours closed, a dwell between two layers (`G4 P`) when one is
given. A beam is switched on before each path and off after it by commands of one's own
(`M3 S{power}` and `M5` by default), the power written as given, in the units of the
machine. Beads push filament along the axis `E`, relative (`M83`) or absolute (`M82`), a
move of length $L$ the volume of its bead over the cross-section of the filament,

$$\Delta E = \frac{w\,h\,L}{\pi d^2/4},$$

$w$ and $h$ the width and height of the bead of its profile, $d$ the diameter of the
filament (1.75 mm by default); each length is written as the difference of the rounded
sums, so that their sum stays within $10^{-5}$ mm of the exact one, and the filament is
drawn back on the travels when asked. The lengths are written to the power of ten at most a
micrometre and a hundredth of the layer, as in 3MF, with a fixed number of decimals: the
same toolpath gives the same file. `read_gcode` reads such files back, and those of other
programs: the moves, the arcs `G2` and `G3` of the plane (their centre by `I` and `J`, or
their radius `R`), the units (`G20`, `G21`), the modes (`G90`, `G91`, `M82`, `M83`), the
positions set by `G92` and the commands of the source. An arc of angle $\varphi$ and radius
$r$ is cut into the fewest equal chords whose distance to it, the sagitta
$r\,(1 - \cos(\theta/2))$ of a chord of angle $\theta$, stays within the tolerance $t$:

$$n = \left\lceil \frac{|\varphi|}{2 \arccos(1 - t/r)} \right\rceil .$$

A move prints when it moves in the plane with the source on or filament pushed; the printed
moves that follow one another make a path, and the paths at one height a layer. Checked:
the contours and hatches of a tube read back within half the last decimal written, with
their speeds, powers and dwells; the filament of an extrusion, relative and absolute, equal
to the volume of its beads within $10^{-5}$ mm; a toolpath in micrometres, millimetres and
metres written as the same moves; arcs read back on their circle, their chords within the
tolerance and no more of them than it needs.
