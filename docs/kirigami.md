# Kirigami sheets written in one line

`morphogen.kirigami` takes a cut sheet from one line of text to its mechanics. The line
notation of kirigami of Hanakata (2026, *KiriSMILES*, arXiv:2612.00034) writes a pattern
of cuts as a short string, as the line notations of chemistry write a molecule:
`V80@0,0` is a cut of 80 mm across the middle of a sheet, `P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4`
the rotating squares of Cho et al. (2014). From the string, morphoGen checks that the
sheet can be cut and clamped, reduces it to a canonical form and to the key of its
geometry, meshes the sheet with its cuts free to open, pulls it as a thin plate (its
stiffness, its buckling out of its plane, its post-buckling), as a geometrically exact
shell (the rotations of tens of degrees of the paper's actuators, §7) or as an exact
membrane held flat (the in-plane mechanisms of rotating units), writes the meshes for
other codes and the cut files of a laser cutter, and reads cut files back as strings.
The model `kirigami` makes the cut sheet a microstructure of morphoGen, a prism of its
material.

The notation, the engine and the corpus follow the paper; the code is morphoGen's own,
written from the paper; its shell is discretized as the paper's (an interior penalty on
quadratic elements), its plate differently (Morley's element for the deflection, §6). The
formulas are in the [theory notes](theory.md) (§213 to §217; §228 for the sheets of the
Archimedean tilings of §9), the
classes and functions in the [API reference](api.md), the model among the
[auxetic structures](models.md#auxetic-structures).

```python
from morphogen.kirigami import check, geometry_key, mesh_sheet, parse, simulate

design = parse("V80@0,0")  # a NotationError points at the fault of a string
print(check(design, 182.0, 100.0))  # valid, or its faults, located
print(design.canonical, geometry_key(design, 182.0, 100.0))
mesh = mesh_sheet(design, 182.0, 100.0, h_cut=0.8, h_far=6.0)  # the nodes of the cut doubled
run = simulate(design, 182.0, 100.0, delta=0.1, mesh=mesh)  # PET, ends clamped
print(run.linear)  # stiffness, buckling threshold and force, second mode, c
for row in run.table():  # the post-buckling path
    print(row["delta"], row["force"], row["deflection"])
```

## 1. The notation

A string describes only what is cut. The sheet, its size, its thickness, its material and
its loading are the context of the string: the sheet is the rectangle `[0, L] × [0, W]`
(mm), clamped at its ends `x = 0` and `x = L` and pulled along `x`, its edges `y = 0`
(`b`, the bottom) and `y = W` (`t`, the top) free. A string has one of two forms (spaces
are ignored).

**The free form** places pieces, joined by semicolons, `x` from the middle of the sheet
and `y` from its centre line, or from a free edge (`b+2.9`: 2.9 mm above the bottom edge;
`t-3.5`: 3.5 mm below the top edge; `b`, `t`: the edges):

| Piece | Meaning |
|---|---|
| `V80@x,y` | a straight slit of 80 mm centred at `(x, y)` across the pull; `H` along it; `D`, `A` at 45° and 135°; `R30:24@x,y` at any whole angle (here 30°) |
| `C(x,y;x,y;...)` | a cut along the polyline through the points |
| `K15@x`, `K15@xt` | a crack running 15 mm in from the bottom (or top) edge at `x` |
| `X(x,y;...)` | a hole: the polygon is removed |
| `+(x,y;...)` | a solid: the polygon is added back after the holes |
| `+E(a,b,deg)@x,y` | an ellipse of semi-axes `a`, `b` turned by `deg`, added back |
| `+B(p0;p1;p2;p3)w2` | a strip of width 2 along the cubic Bézier curve of four control points, added back |
| `k0.5` after a cut | a kerf: each straight segment a slot of 0.5 mm with square ends; after a group, every cut inside without its own |
| `(...){op}` | a group, wherever a piece can stand, its operations applied from left to right about the origin: `{mx}` (`x → −x`), `{my}` (`y → −y`), `{i}` (inversion), each adding the images of the pieces, and `{t20x3}`, 3 copies 20 mm apart along `x`, centred on the original |

**The lattice form** repeats a motif: `P<px>x<py>S<s>O<o>[motif]N<n>E<e>` places the
points of a lattice at `x = x₀ + i px`, `y = W/2 + o + (i s + j) py`, for `n` columns
`i` centred in the sheet (solid pads at the clamped ends) and every row `j` that reaches
it. The slits of the motif are placed in fractions of the cell (`V12@0,1/2`) and kept if
they lie within the band of the columns; any other piece is placed in mm from the
lattice point. Every cut that crosses a free edge is clipped there (an edge crack), and
every piece of a cut shorter than the trim `e` dropped. `P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4`
is a band of 9 columns of 8 mm, each column shifted by half a cell of 16 mm, holding a
slit along the pull and one across it: the rotating squares, panels of 8 mm joined by
hinges of 2 mm.

The grammar is given in full, in extended Backus-Naur form, in the docstring of
`morphogen.kirigami.notation`. A string that does not parse raises a `NotationError` (a
`ValueError`) that names the fault and its position: `expected a number (the x of a slit)
(character 4: 'V5@' ^ '')`.

**Two levels of identity.** The *canonical string* (`canonical`, `Design.canonical`)
rounds the numbers to 1 µm, reduces the fractions and sorts and removes the repeated
pieces of every group, so that it parses back to itself. The *geometry key*
(`geometry_key`, `Pattern.key`) is a hash of the cut geometry itself on an `L × W`
sheet, its coordinates rounded to 0.01 mm: the same however the design is written (the
order of the pieces and of the points of a polygon, the operations of the groups, the
free or the lattice form, points added along a straight cut) and under the two mirror
symmetries of the sheet. `same_design(a, b, L, W)` compares two strings. The key is
morphoGen's own hash: equal for equal designs here, but not the digits of other
implementations of the notation.

## 2. Can it be cut and clamped?

Every string that parses describes a pattern, but not every pattern can be cut and
tested. `check(design, L, W, min_width=1.0)` reports, each fault with its location:

| Kind | Fault |
|---|---|
| `clamped`, `outside` | a piece reaches a clamped end; a cut leaves the sheet |
| `crossing` | cuts of zero width cross or touch (where cuts meet, they must be slots: a kerf); a cut crosses itself; the sides of a hole or a solid cross (a polygon that is not simple) |
| `into_hole` | a cut of zero width runs into a hole or a slot |
| `ligament`, `edge` | a ligament narrower than `min_width` between two pieces, or between a piece and a free edge it does not open onto |
| `split`, `loose` | the clamped ends no longer joined through material; a piece cut loose from both |

Distances are exact (between the segments of the cuts and the sides of the holes and
slots); the connectivity is found on pixels of 0.1 mm (a quarter of `min_width` below
0.4 mm), the cuts of zero width drawn as lines that part the pixels on their two sides.

## 3. The corpus

`morphogen.kirigami.corpus` holds the twenty designs of the corpus of the paper, each
with its sheet and its sources: the single slit, the two parallel slits and the lift,
pitch, roll and yaw cells of the kirigami actuators of Dias et al. (2017), staggered
slits, rotating squares and triangles, the triangular and circular-arc cuts of kirigami
skins and shells (Rafsanjani et al. 2018, 2019), a grid of rectangular cuts of
machine-learning design, hierarchical, graded and random rotating squares, a multistable
star pattern and precursors of compressive 3D assembly. All can be cut and clamped; the
skins, the shell and the star have hinges of 0.43 to 0.65 mm, valid at `min_width=0.4`.

```python
from morphogen.kirigami import corpus

entry = corpus.get("rotating squares (orthogonal slits)")
entry.string, entry.length, entry.width, entry.key()
pattern = entry.pattern()  # its cuts on its own sheet
```

## 4. The model `kirigami`

The model `kirigami` makes a cut sheet a microstructure: a sheet of `length` by `width`
(by default the domain across `axis`), centred in the domain, cut by the pattern of
`string`, a prism along `axis` (the thickness of the sheet). Its material is the
rectangle less its holes and the slots of its cuts, its solids added back within it.
The cuts of zero width part no voxel; the model draws them as slots of `cut_width`, the
kerf of the cutting tool (0.2 mm by default), a slot that starts on a free edge run
`overcut` beyond it. The realization is a structure of shapes: convex polygons of at most
eight vertices, an implicit function exact near the boundary, voxels and their
sub-samples, levels sets and meshes like the other models. `theory()` gives the exact
share of the material (the oriented boundary of the arrangement of the pieces), the
number of cuts and their length per unit area of the sheet.

```python
import morphogen as mg

model = mg.models.Kirigami(string="P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4", cut_width=0.2)
domain = mg.Domain((72.0, 64.0, 2.0), periodic=False)  # a rubber sheet of 2 mm
model.theory(domain)["volume_fraction"]  # 0.96770, exact
sheet = model.generate(domain)
sheet.metadata["kirigami"]  # its canonical string, its key, its sheet
image = sheet.voxelize(voxel_size=0.1, supersampling=2)  # 0.96770 again
```

The domain is not periodic: a sheet has its ends and edges. The voxels must be finer than
the slots (`cut_width` 0.2 mm on voxels of 0.1 mm) for the cuts to part them. The
template `kirigami` is the rotating squares in a rubber sheet of 72 × 64 × 2 mm.

## 5. Meshes

`mesh_sheet(design, L, W)` meshes the sheet in linear triangles, the cuts of zero width as
lines whose nodes are then duplicated, one copy for the triangles of each side, so that
the two lips can part (the tips of the cuts inside the sheet stay single nodes); the holes
and slots are removed and the solids added back. The size of the triangles is `h_cut`
along the cuts and the sides of the pieces (by default a fiftieth of the width, at most
1 mm), `h_cut / 2` at the tips of the cuts, `h_far` far from them (ten times `h_cut`, at
most a tenth of the width), growing linearly over `grading`; `h_hinge` within the necks
narrower than `gap`. The mesher is morphoGen's own Delaunay refinement (Ruppert 1995):
the arrangement of the segments of the pattern, a conforming Delaunay triangulation
(Qhull) refined until no angle is below `min_angle` (25°) and no triangle is too large.

`SheetMesh` gives its nodes, triangles, the kinds of its boundary edges (the two clamped
ends, the free edges, the lips of the cuts, the sides of the holes), the pairs of nodes of
the lips (`lips()`), the area, angles and lengths, and writes itself for other codes:
gmsh `.msh` (2.2: the sheet, the groups of the edges and the cut lines as physical
groups), Abaqus `.inp` (S3 shells and node sets), Nastran `.bdf` (CTRIA3 and sets), VTK
`.vtk`, `.vtu` and XDMF `.xdmf` (the group of each node), linear triangles in mm, the
nodes of the cuts already duplicated. `write_mesh(mesh, path, young=..., poisson=...,
thickness=...)` adds the material and the shell section (Abaqus, Nastran).
`material_area(pattern)` is the exact area of the material.

## 6. The mechanics of the cut sheet

The sheet is a thin elastic plate of thickness `h`, Young's modulus `E` and Poisson's
ratio `ν`, pulled by `Δ` along `x` (`Material`, by default the PET of the experiments of
Dias et al. 2017: 3.5 GPa, 0.38, 0.127 mm), modelled as a plate (moderate rotations), as a
shell (rotations of tens of degrees) or as a membrane held flat. Three loading modes
(`mode`):

| Mode | In plane | Out of plane |
|---|---|---|
| `clamped` (default) | `x = 0` fixed, `x = L` displaced by `(Δ, 0)` | no deflection, no rotation at both ends |
| `roller` | the ends move only along `x`, by 0 and `Δ`, one point pinned across | no deflection at the ends, free to rotate |
| `biaxial` | `x = 0, L` by `∓Δ/2` along `x`, `y = 0, W` by `∓ΔW/2L` along `y` | no deflection on the edges, free to rotate |

The force is the virtual work of the internal forces against the field `(x/L, 0)`: the
pull on the end at equilibrium.

**The plate** (`Plate`) is that of Föppl and von Kármán: the in-plane displacement `u`
and the deflection `w`, the membrane strain `ε = sym ∇u + ∇w ⊗ ∇w / 2` and the curvature
`κ = ∇∇w`. The displacement is approximated by quadratic Lagrange elements, the deflection
by Morley's element (its values at the vertices and its slopes along the normals at the
middles of the edges): the slopes are continuous across the edges in the mean, so the
bending energy is that of the triangles and no penalty is needed (the paper uses
quadratic Lagrange elements with an interior penalty and Nitsche's terms); the two lips
of a cut, their nodes duplicated, are free edges along which the sheet folds freely, and
the clamped ends hold their normal slopes at zero exactly. A run follows the engine of the
paper:

1. the linear problem of the flat sheet for a unit displacement: its membrane forces
   `N̂` and its stiffness `k`;
2. the linear buckling `K_b φ = Δ (−K_g(N̂)) φ`: the threshold `Δ_c`, the critical force
   `F_c = k Δ_c` and the next modes (`Plate.buckling`);
3. the expansion of Koiter about the flat state: `δ₀² = c h² (Δ/Δ_c − 1)`, `c = K_b /
   (2 a₄ h²)`, `a₄` the membrane energy that the slopes of the mode leave once the in-plane
   displacement has relaxed them (`Plate.koiter`; `β₁` of `(δ₀/b)² = β₁ (Δ − Δ_c)/W`);
4. the post-buckling path by Newton's method under increasing `Δ`, the mode as an
   imperfection of `10⁻³ h` (upwards or downwards: `sign`) and the expansion as the first
   guess past the threshold, a step that does not converge halved (`Plate.run`).

**The membrane** (`Membrane`, `in_plane=True`) is the geometrically exact plane-stress
membrane of the sheet held flat: the deformation gradient `F = I + ∇u`, the
Green-Lagrange strain, the law of St Venant-Kirchhoff or the compressible neo-Hookean
law `ψ = h [μ/2 (tr C − 2 − 2 ln J) + λ′/2 (ln J)²]` (`λ′ = Eν/(1 − ν²)`, which an
inverted triangle cannot enter): the in-plane mechanisms of rotating units, which cannot
buckle when held flat.

```python
from morphogen.kirigami import Material, Plate, mesh_sheet

mesh = mesh_sheet("V80@0,0", 182.0, 100.0, h_cut=0.8, h_far=6.0)
plate = Plate(mesh)  # PET, clamped
plate.summary()  # stiffness 124.9 N/mm, threshold 2.874 um, force 0.3588 N, second 1.586, c 7.96
plate.koiter().beta1(80.0, 100.0)  # 0.698
path = plate.run(0.1, steps=20)  # path.delta, path.force, path.deflection
plate.fields(path.states[-1])["w"]  # the deflection at the vertices
plate.strain(path.states[-1])  # the largest principal strain of each triangle
```

**The single cut of the paper.** A cut of 80 mm across a PET sheet of 182 × 100 mm, its
ends clamped (Sec. V A and Table IX of the paper), on a mesh of 3353 triangles (`h_cut`
0.8 mm, `h_far` 6 mm), against the converged values of the paper:

| | morphoGen | Paper |
|---|---|---|
| stiffness `k / (EhW/L)` | 0.511 | 0.51 |
| threshold `Δ_c` | 2.874 µm | 2.908 µm |
| critical force `F_c` | 0.3588 N | 0.3624 N |
| second threshold / first | 1.586 | 1.60 |
| `c` | 7.96 | 7.2 to 8.1 |
| `β₁` | 0.698 | 0.70 |
| `δ₀` at `Δ` = 0.0117, 0.0447, 0.1 mm | 0.677, 1.598, 2.506 mm | 0.674, 1.595, 2.476 mm (FvK) |

Morley's element converges from below: the threshold rises as the mesh is refined away
from the cut (2.892, 2.897 and 2.900 µm at `h_far` 3, 2 and 1 mm), while refining the cut
alone hardly moves it (2.8737, 2.8740 and 2.8738 µm at `h_cut` 0.8, 0.5 and 0.4 mm, `h_far`
6 mm). The plate holds for moderate rotations: beyond deflections of a few millimetres it
overestimates the deflection (the shell, below).

**The shell** (`Shell`, `simulate(..., model="shell")`) is the geometrically exact
Kirchhoff-Love shell of the paper, for the rotations of tens of degrees of the multi-cut
actuators. The three components of the displacement are approximated by quadratic
elements; the membrane strain is the Green-Lagrange strain of the surface, `E = (∇φᵀ∇φ −
I)/2`, and the bending strain is measured with the normal `n` of the deformed surface,
`K_αβ = φ,αβ · n`, with the laws of the plate (or the neo-Hookean membrane). A rigid
rotation of any size costs it no energy. The slopes of the quadratic elements jump across
their edges: as in the paper, the kink between two triangles, `θ = ⟦∂_ν φ⟧ · n̄`, is
penalized on each interior edge by `⟨M_νν⟩ θ + α D θ²/2h_e` (the C0 interior penalty
method, `α = 10`, `penalty`), the lips of the cuts left free, and the clamped ends hold
their rotation by Nitsche's terms of the same form. Its forces and stiffness are the exact
derivatives of its energy, so that Newton's method converges in a few iterations per step,
each step lowering the energy. Its linear analyses are those of the plate with this bending;
past the threshold, a small transverse load in the shape of the mode breaks the symmetry.
Probes record the tilt, the in-plane rotation and the lift of segments of the sheet along
the path.

```python
from morphogen.kirigami import Shell, mesh_sheet

shell = Shell(mesh_sheet("V80@0,0", 182.0, 100.0, h_cut=0.8, h_far=6.0))  # PET, clamped
shell.summary()  # threshold 2.934 um, force 0.3663 N (the paper's engine: 2.928 um, 0.3655 N)
path = shell.run(10.0, steps=24, probes={"lip": ((91.5, 50.0), (96.0, 50.0))})
path.probes["lip"]["tilt"]  # the tilt of the segment at each step (degrees)
shell.position(path.states[-1], [(91.0, 50.0)])  # where a point of the flat sheet went
```

**Plate and shell on the single cut** (Appendix B and Table IX of the paper), on the mesh
above, against the paper's runs (its plate at `h_cut` 0.35 mm, its shell at 0.5 mm): the
largest deflection (mm) as the sheet is stretched far past its threshold.

| `Δ` (mm) | plate | paper (plate) | shell | paper (shell) |
|---|---|---|---|---|
| 0.0117 | 0.673 | 0.674 | 0.671 | 0.674 |
| 0.0447 | 1.591 | 1.595 | 1.582 | 1.590 |
| 0.1 | 2.503 | 2.476 | 2.460 | 2.462 |
| 0.171 | 3.318 | 3.258 | 3.217 | 3.227 |
| 0.2924 | 4.403 | 4.272 | 4.190 | 4.190 |
| 0.5 | 5.738 | 5.557 | 5.357 | 5.375 |
| 1.02 | 7.930 | 7.770 | 7.224 | 7.230 |
| 1.902 | 10.546 | 10.440 | 9.224 | 9.240 |
| 5.366 | 17.301 | 17.080 | 12.980 | 12.460 |
| 10 | 23.509 | 22.930 | 14.694 | 14.280 |

On the paper's mesh size (`h_cut` 0.5 mm, `h_far` 4 mm, 6006 triangles) the shell is
within 0.4 % of the paper's up to 1.9 mm, 3.1 % at 5.4 mm and 1.9 % at 10 mm: the
differences at the largest rotations shrink as the mesh is refined. The two models agree
to 1 % up to a deflection of about 3 mm; beyond, the lips of the cut turn and the plate,
which keeps the rotations to leading order only, deflects more: at
`Δ = 10 mm` (`Δ/W = 0.1`) the shell deflects 14.7 mm and the plate 23.5 mm (the
paper: 14.28 and 22.93 mm). On the same mesh, two parallel cuts of 40 mm 10 or 30 mm
apart (`(V40@5,0){mx}`, `(V40@15,0){mx}`) lift the middle of the strip between them by
2.631 and 2.306 mm at `Δ/L = 3.4·10⁻³` (the paper: 2.65 and 2.34 mm), the strip level
across. A strip with no Poisson's ratio (a beam) shortened by 30 % of its length, turning by up
to 65°, follows Euler's elastica to 0.1 %, where the plate errs by 11 %. The run of the shell to 10 mm
takes about five minutes (3353 triangles, 21,000 unknowns; the plate, about three).

**Rotating squares.** The rotating squares of the template, in rubber (2 MPa, 0.49), held
flat and stretched equally along both axes: the linear stiffness 0.340 N/mm for `h = 2 mm`
(the paper: 0.34 N/mm for hinges of 2 mm); the exact membrane then stiffens as the panels
turn and the hinges stretch, its tangent stiffness three times its initial value at
`Δ ≈ 10 mm` (`Δ/W ≈ 0.16`).

## 7. The actuators of the paper

The multi-cut actuators of Sec. VI of the paper, traced there from the designs of Dias et
al. (2017), are PET sheets (0.127 mm) stretched between clamped ends whose cuts make a
part of the sheet lift, pitch, roll or yaw by tens of degrees. Each is run with the shell
(`examples/kirigami_actuators.py`), its motion measured by probes, pairs of points on the
moving part:

* **lift**: two parallel cuts of 40 mm lift the strip between them as one bump (§6);
* **pitch**: a ribbon of 95 × 32 mm hangs on two ligaments of 4 mm at mid-length, through
  which edge cracks run from the free edges (180 × 60 mm, the corpus's `pitch actuator
  cell`): long cracks (18.75 mm, a concave cell, `(2L_c + L_∥)/W = 1.16`) make the ribbon
  turn about the cross axis, short ones (8 mm, a convex cell, 0.80) only lift it, the
  switch of Dias et al. at `(2L_c + L_∥)/W = 1`;
* **roll**: the two halves of a central panel, folded along a horizontal slit, turn about
  the pull in opposite directions (150 × 60 mm; its cuts meet, and are slots of 1 mm);
* **yaw**: an elliptical leaf hung in a window on two S-shaped strips anchored on opposite
  sides turns in its own plane (150 × 60 mm);
* **cells in series**: three pitch cells in a chain on 415 × 60 mm share the stretch; the
  supercell `[A, B; B, A]` of pitch (A) and roll (B) cells on 290 × 121 mm deploys them in
  sequence. Its string is not in the paper (a script of its repository writes it, 1474
  characters long): it is built here as the paper describes it, two rows of 60 mm, a slot
  of 1 mm between them that stops 10 mm short of the clamped ends, the cracks that meet it
  written as slots of 1 mm overlapping it, the cells at a quarter and three quarters of
  the length, the top row the inversion of the bottom one (`supercell()` in the example,
  812 characters).

```python
from morphogen.kirigami import PET, Shell, corpus, mesh_sheet

cell = corpus.get("pitch actuator cell").string  # the concave cell
shell = Shell(mesh_sheet(cell, 180.0, 60.0, h_cut=0.4), PET)  # clamped ends
ribbon = ((60.0, 30.0), (120.0, 30.0))  # along the pull, through the middle of the ribbon
at = [1.8, 5.4, 9.0]  # also stop at Delta/L = 0.01, 0.03 and 0.05
path = shell.run(0.062 * 180.0, steps=40, probes={"ribbon": ribbon}, at=at)
path.probes["ribbon"]["tilt"]  # its pitch at each step (degrees): -37.2, -62.1, -68.3 there
```

`run(..., mode=k)` seeds the path by the buckling mode `k` (0: the first), and
`mode=(0, 1)` by the sum of several, where the branch sought is not that of the first mode
(below).

| Actuator (elements at the cuts) | morphoGen | Paper |
|---|---|---|
| two cuts 10 and 30 mm apart (0.8 mm), lift of the strip at `Δ/L = 3.4·10⁻³` | 2.63 and 2.31 mm | 2.65 and 2.34 mm |
| concave pitch cell (0.4 mm), pitch of the ribbon at `Δ/L` = 0.01, 0.03, 0.05 | 37.2°, 62.1°, 68.3°, at most 68.7° (0.055) | 37°, 61°, 67°, level from 0.05 |
| the work of the stretch up to `Δ/L = 0.055` | 288 N mm | 291 N mm |
| concave pitch cell (0.8 mm), the same | 37.1°, 62.0°, 68.3°, at most 68.7° (0.059); 294 N mm | at most 26° (0.041), then unwinding; 340 N mm |
| convex pitch cell (0.8 mm), pitch of the ribbon | 0.07° at `Δ/L = 0.022`, 0.26° at 0.0255; then 3.6°, 11.7° and 13.7° at 0.03, 0.05 and 0.057 (0.4 mm: 3.8°, 11.8°, 13.7°) | below 0.1° up to 0.057 |
| roll cell (1 mm), roll of the two halves at `Δ/L = 0.15` | 53.9° and 52.5° | 54° and 53° |
| yaw cell (1 mm), yaw of the leaf at `Δ/L` = 0.07, 0.092, 0.095, 0.1 | 2.7°; past its snap at 0.084 (4.9° there), 0.1°, 0.2°, 0.6° | 3.0°, 8.0°, 10.1°, 12.9° |
| its tilt and lift at `Δ/L = 0.1` | 42.5°, 16.2 mm (below 0.5° and 19.8 mm up to 0.083) | 4.7°, about 20 mm |
| chain of three pitch cells (0.8 mm), pitch of the ribbons at `Δ/L = 0.03`; at 0.06 | 52.4°, 52.0° and 52.5°, the same way; 67.5° to 68.4° | 51°, 54° and 51°, the same way; 66 to 68° |
| supercell (0.8 mm): stretch of each cell at `Δ = 8.7 mm` | roll cells 8.70 mm, pitch cells 0.003 mm | roll cells 8.7 mm, pitch cells below 0.01 mm |
| its force per row at `Δ/L` = 0.008 and 0.071 | 0.17 and 0.50 N | 0.18 and 0.62 N |
| its pitch cells at `Δ/L` = 0.036, 0.06, 0.1; its roll cells at 0.1 | 0.05°, 3.1°, 26.5°; 68.2° (the two rows within 0.1°) | 1°, 4°, 36 to 37°; 67° |

![The motions of the actuators against the stretch, the paper's values as circles](_static/kirigami/actuators.png)

![The actuators at the end of their paths, coloured by height](_static/kirigami/actuators_shapes.png)

**The branch a path takes.** Cells that repeat have nearly equal modes, and a path takes
the branch it is seeded by (`mode`). The first three modes of the chain lie within 3.5 %
(thresholds 33.60, 34.25 and 34.78 µm): the ribbons pitching alternately, the outer two
against each other with the middle one still, and all three the same way, the paper's.
Seeded by the first, the ribbons turn by 51.0°, 52.5° and 51.1° at `Δ/L = 0.03` and by
67.1°, 67.6° and 67.0° at 0.06: the paper's angles, but alternately. Seeded by the third
(`mode=2`, with a load of 0.3 h, `imperfection=0.3`: the default, 10⁻³ h, left the sheet
flat), they turn the same way, by 52.4°, 52.0° and 52.5° at 0.03 and by 67.5° to 68.4° at
0.06, as in the paper; the two paths take the same work within 1 % (255 and 257 N mm up to
0.06). The two rows of the supercell buckle each in its own mode (15.62 and 15.64 µm, the
roll cell of one row each; the paper: 0.015 mm): seeded by the first alone, only the roll
cell of the bottom row opens; seeded by both (`mode=(0, 1)`), the two rows deploy
together, as in the paper.

**The convex cell.** As in the paper, the convex cell lifts without pitching at first: up
to `Δ/L = 0.022` its ribbon, level (tilting by less than 0.1°), lifts by 0.5 mm, while the
sheet bulges by up to 4.5 mm at the ends of the window (the paper: lifting by up to 6 mm).
Near `Δ/L = 0.026` that level path loses its stability: the lowest eigenvalue of the
tangent stiffness falls to a third of its value at 0.013 by 0.0255 and rises again once
the ribbon has pitched, which it then does, by 3.6° at 0.03 and 13.7° at 0.057, on both
meshes. The pitch is the second mode of the convex cell, 6 % above the first. Each Newton
step must here lower the energy, and a path that is no longer stable is left; the paper's
run stays level up to 0.057, where its Newton's method stopped converging, as a solver
that does not test the stability of its equilibria can.

**The concave cell on a coarser mesh.** On elements of 0.8 mm at the cuts, the concave
cell follows the path of the finer mesh within 0.1°: 66.8° at `Δ/L = 0.041` on both, 68.3°
at 0.05, the work of its stretch up to 0.055 294 N mm (288 N mm on 0.4 mm). The paper's
run on elements of that size found a stiffer path, its ribbon turning by at most 26°, at
0.041, then unwinding, with 340 N mm of work: that path is not found here, on meshes that
also halve their elements at the tips of the cuts.

**The yaw cell.** Up to `Δ/L = 0.083` the yaw cell does as in the paper: its leaf turns in
its plane, ever faster, by 2.7° at 0.07 (the paper: 3.0°) and 4.7° at 0.083, while it
stays flat (tilting by less than 0.5°) and is lifted by 20 mm (the paper: about 20 mm).
Then it snaps: past a step that only damped Newton steps cross (theory notes §217), the
leaf tumbles out of its plane, its long axis tilting by 15° at 0.085 and 42° at 0.1 while
its yaw comes undone, as the leaf of the paper's first version of the cell did (by 69°,
without the strips of the frame that join the clamped ends). The paper's leaf goes on
yawing, by 8.0° at 0.092 and 12.9° at 0.1, tilting by 4.7°. On elements of 0.5 mm the path
is the same: 2.8° at 0.07, the snap at the same stretch, 42.7° of tilt at 0.1.

**The supercell** deploys in sequence, as in the paper: its roll cells buckle first and
take up almost the whole stretch, by 8.70 mm each at `Δ = 8.7 mm` against 0.003 mm for
each pitch cell; as they open, the force carried by each row rises, from 0.17 N at `Δ/L =
0.008` to 0.50 N at 0.071 (the paper: 0.18 and 0.62 N), and the pitch cells, which deploy
under that force, start to turn: by 1.7° at 0.05, 3.1° at 0.06 and 7.2° at 0.08, then
steeply, 26.5° at 0.1, while the roll cells reach 68.2°. The two rows give the same
curves. The force rising more slowly than in the paper, the pitch cells turn later: 26.5°
at 0.1 against 36 to 37°.

**Where the angles are measured.** The paper does not give its pairs of points, and the
angles depend on them: the halves of the roll cell twist along the pull, rolling by 53.9°
and 52.5° at `Δ/L = 0.15` 9 mm beside the middle of the panel (the example's probes), by
49.0° and 48.1° 20 mm from it on the other side.

**Times**, each run on one core, four at a time: the two cuts 4 min, the concave cell 37
min (0.4 mm, 15,047 triangles, 94,926 unknowns), the convex cell 16 min, the roll cell 8
min, the yaw cell 34 min (41 min on 0.5 mm), the chain 50 min (20,180 triangles; 40 min
alternately), the supercell 74 min (30,291 triangles, 193,701 unknowns).

## 8. Cut files and solids to print

`write_svg` and `write_dxf` write the cut file of a pattern for a laser cutter, every piece
by itself: a cut as its line (a hairline of 0.01 mm), a slot as its centre line stroked
with the width of its kerf (square caps and mitred joins, which draw it exactly), a hole
as its polygon, a solid as its outline, marked (`class="hole"`, `class="solid"` in SVG;
the layers `CUTS`, `HOLES`, `SOLIDS` in DXF, beside `SHEET`); a cut that opens a free edge
starts `overcut` (1 mm) outside the sheet. `read_cut_file(path)` reads an SVG or DXF file
back as a string in the free form: lines, polylines (with their bulges), rectangles,
circles, ellipses, arcs, Bézier curves and splines, the units and transformations of SVG,
the unit of a DXF (`$INSUNITS`, mm if none), curves flattened within the tolerance in mm
whatever the unit of the file, segments that meet end to end joined; open curves are cuts,
closed curves holes or solids as the file marks them (otherwise holes, and a closed curve
wholly inside a hole a solid);
a curve stroked wider than a hairline is a slot of that kerf; the sheet is the rectangle
around the drawing, or of the size given. It reports the largest distance between the
string and the file (`deviation`: the rounding to 1 µm), the pieces read and the entities
left out. Seventeen of the twenty designs of the corpus come back from SVG and from DXF
with the same geometry key; the other three within 1 µm of their geometry: the yaw cell
(its strips read back as polygons), the unrolled shell and the circular-arc skin (their
coordinates near the rounding boundaries of the key).

`write_stl(design, path, L, W, thickness=0.5, kerf=0.2)` writes the cut sheet as a solid
of its thickness (its faces and walls; the cuts of zero width as slots of `kerf`) for 3D
printing.

## 9. Sheets of the Archimedean tilings

Avanzini & Mizzi (2026) cut sheets along the eleven Archimedean tilings, the tilings of
the plane by regular polygons whose vertices are all surrounded alike. At each vertex a
slit runs along each edge, and all the slits are turned by the same angle `α` about their
vertex: the two slits of an edge become parallel, with a ligament of width `d` between
them. `morphogen.kirigami.archimedean` builds these sheets from four lengths:
- the edge `l` of the tiling;
- the width `b` of the cuts;
- the ligament `d`, which sets the angle, `sin α = (d + b)/l`;
- the neck `p`, the material between the free end of a slit and the opposing cut (the one
  that leaves the far vertex of its edge into the same polygon), which sets the length of
  the slit.

The paper measures the neck from the free end to the centre line of the opposing cut,
`p + b` (its Supporting Information, Eq. S16), the default rule. In the octagons and
dodecagons the true gap is then a little wider than `p`; `neck_rule="clearance"` makes the
true gap `p` instead, which lengthens those slits by up to 2 %.

```python
from morphogen.kirigami import check, write_svg
from morphogen.kirigami.archimedean import ArchimedeanSheet, effective_properties, feasibility

# the kagome sheet of the paper's Table 1: l = 22.5 mm, b = d = 1 mm, p = 0.15 l
sheet = ArchimedeanSheet("3.6.3.6", edge=22.5, cut_width=1.0, ligament=1.0, neck=3.375)
sheet.slit_lengths  # {3: (16.20,), 6: (18.51,)}: into the triangles, into the hexagons
sheet.ligament_types()  # {(3, 6): 12.3}: the slenderness of the ligaments
sheet.porosity  # 0.1195, exact
sheet.issues()  # []: the conditions of the paper are met
pattern = sheet.pattern(5, 3)  # 5 x 3 cells between pads of 12 mm: 249 x 233.83 mm
check(pattern).valid  # True
write_svg(pattern, "kagome.svg")
effective_properties(sheet, young=4.415, poisson=0.49)["nu_xy"]  # -0.355 (needs mmg2d)
domain = feasibility("3.3.3.3.3.3", ligaments=[0.1, 1.0, 3.0], necks=[0.1, 1.0, 4.0])
```

A tiling is named by its vertex configuration (`3.4.6.4`), in any order, with powers
(`3^4.6`) or by its name (`kagome`, `snub square`). The sheet gives:
- the angle and the lengths of the slits;
- the overlap and slenderness of the ligaments;
- the narrowest wall between two cuts;
- the exact porosity;
- the conditions of the paper (`issues`, `feasible`; Eq. S27): necks that can be kept,
  slits that end before the far vertex of their edge, ligaments that form, a slenderness
  between 4 and 100, no cuts that overlap.

`feasibility` maps these conditions over `d` and `p`, as the paper's domains do.

`pattern(columns, rows, pad, pull)` lays out the cells of Table 1 between two solid pads.
With `pull="y"` the cell is turned a quarter, for the sheets pulled along its second side.
Every hole is a simple polygon clipped to the band of the cells and to the free edges, so
the sheet has the checks, cut files and meshes of the patterns above. The two snub tilings
leave a few small pieces loose at the free edges, which the checks report.

`effective_properties` computes the moduli and Poisson's ratios of the periodic cell in
plane stress by finite elements. For the eleven prototypes of the paper they range from
0 (the squares) to −0.94 (the honeycomb). Each is within 0.013 of the ratio that the
paper simulated (its Fig. 4); six more designs of `3.4.6.4` are within 0.02 of its
Fig. S10 (theory notes §228).

The model `archimedean_kirigami` is the periodic cell as a microstructure, a prism of the
material along its axis: `morphogen template archimedean_kirigami` writes its
configuration.

## 10. The command line

```bash
morphogen kirigami check "V80@0,0" -L 182 -W 100             # valid, or its faults (--strict: exit 1)
morphogen kirigami canonical "V5@1,0;H5@0,0"                 # H5@0,0;V5@1,0
morphogen kirigami key --corpus "orthogonal slits"           # a design of the corpus, its sheet
morphogen kirigami corpus                                    # the twenty designs
morphogen kirigami mesh "V80@0,0" -L 182 -W 100 -o sheet.msh --h-cut 0.8
morphogen kirigami export --corpus "yaw" -o yaw.svg          # .svg, .dxf, or .stl --thickness 0.5
morphogen kirigami import yaw.svg --json                     # the string of a cut file
morphogen kirigami simulate "V80@0,0" -L 182 -W 100 --delta 0.1 --table path.csv
morphogen kirigami simulate --corpus "orthogonal slits" --young 2 --poisson 0.49 \
    --thickness 2 --mode biaxial --in-plane --law neo-hookean --delta 5
morphogen kirigami simulate "V80@0,0" -L 182 -W 100 --shell --delta 10 --steps 24 \
    --probe 91.5,50,96,50 --table shell.csv                  # the shell, a lip followed
```

`--probe X1,Y1,X2,Y2` (mm from the corner of the sheet, repeatable) adds the tilt, the
in-plane rotation and the lift of a segment of the sheet to the path of the shell.

`morphogen template kirigami` writes the configuration of the model (the rotating
squares), which `morphogen run` realizes like any other.

## 11. What is checked

* The notation (`tests/test_kirigami_notation.py`): strings written differently with the
  same key (orders, operations, the free and the lattice forms, extra points, mirrors),
  strings that differ, canonical strings that parse back to themselves, the faults of the
  strings located, the lattice of the rotating squares (65 cuts, 732 mm), slots and
  their areas, ellipses and strips, the twenty keys of the corpus.
* The checks (`tests/test_kirigami_checks.py`): each fault of the paper's Fig. 12 found
  and located, polygons that are not simple, slots that may meet, the corpus valid with
  its hinges.
* The meshes and files (`tests/test_kirigami_mesh.py`): the single cut (its area, its 79
  doubled nodes, its open lips, its angles above 25°), the pitch cell (its boundary of
  1047 mm), the area of the material against the mesh, every design of the corpus meshed
  (slow), the meshes read by meshio, cut files read back to the same key, SVG and DXF
  files drawn elsewhere, the volume of the STL solid.
* The plate (`tests/test_kirigami_plate.py`): Euler's columns pinned and clamped
  (`Δ_c = π²h²/12L` and four times it, the elastica `c` = 1/3 and 4/3, the path past the
  threshold), the stiffness `EhW/L` of a stretched strip, the simply supported square
  plate under equal biaxial compression (its threshold and its double second mode at
  5/2), the forces and tangents of the plate and of both membranes against finite
  differences, the exact uniaxial stretch of both membranes, and the single cut of the
  paper (slow): its linear analyses and its post-buckling against Table IX.
* The shell (`tests/test_kirigami_shell.py`): its forces and stiffness against finite
  differences of its energy (both laws, the edges and the clamped ends), its energy
  unchanged by a rotation of 70°, the bending energy of half a cylinder, the thresholds
  of the paper's interior penalty (Table VIII) and its trend with `α`, Euler's elastica
  pinned and clamped to a shortening of 30 %, the probes of a sheet turned rigidly,
  paths stopped where asked and seeded by another mode or by the sum of two, the first
  modes of the concave and convex pitch cells (the one pitching, the other lifting),
  `simulate` and the command, the single cut against the paper's shell (slow), and the
  actuators of the example: their sheets valid, the supercell built as the paper
  describes it, their figures those of §7.
* The model and the command (`tests/test_kirigami_model.py`): the exact share of the
  material against sub-sampled voxels, the implicit function, every axis, the round trip,
  convex parts, the errors, the actions of `morphogen kirigami`.
* The sheets of the Archimedean tilings (`tests/test_archimedean_kirigami.py`):
  - the eleven tilings and the cells of Table 1;
  - the ligaments `d` wide and the necks `p` wide, measured directly;
  - the lengths of the slits in closed form (Eq. S16) and by the clearance;
  - the porosity against Monte Carlo;
  - the conditions of the paper;
  - the eleven sheets of Table 1 at their sizes, with their cut files and checks;
  - the Poisson's ratios of the eleven prototypes by finite elements, against those the
    paper simulated (Fig. 4), and of six designs of `3.4.6.4` (Fig. S10).

## References

* Cho, Y., Shin, J.-H., Costa, A., Kim, T. A., Kunin, V., Li, J., Lee, S. Y., Yang, S.,
  Han, H. N., Choi, I.-S., Srolovitz, D. J. (2014). Engineering the shape and structure
  of materials by fractal cut. *PNAS* 111, 17390–17395.
* Dias, M. A., McCarron, M. P., Rayneau-Kirkhope, D., Hanakata, P. Z., Campbell, D. K.,
  Park, H. S., Holmes, D. P. (2017). Kirigami actuators. *Soft Matter* 13, 9087–9092.
* Avanzini, S., Mizzi, L. (2026). Kirigami auxetic metamaterial sheets based on
  Archimedean tilings. *Adv. Sci.*, doi:10.1002/advs.77579.
* Brenner, S. C., Sung, L.-Y. (2005). C0 interior penalty methods for fourth order
  elliptic boundary value problems on polygonal domains. *J. Sci. Comput.* 22, 83–118.
* Engel, G., Garikipati, K., Hughes, T. J. R., Larson, M. G., Mazzei, L., Taylor, R. L.
  (2002). Continuous/discontinuous finite element approximations of fourth-order elliptic
  problems in structural and continuum mechanics with applications to thin beams and
  plates, and strain gradient elasticity. *Comput. Methods Appl. Mech. Eng.* 191,
  3669–3750.
* Grünbaum, B., Shephard, G. C. (1987). *Tilings and Patterns*. W. H. Freeman, New York.
* Hanakata, P. Z. (2026). KiriSMILES: a line notation and open platform for kirigami
  design, simulation, and AI agents. arXiv:2612.00034.
* Koiter, W. T. (1945). *Over de stabiliteit van het elastisch evenwicht*. Thesis, Delft.
* Morley, L. S. D. (1968). The triangular equilibrium element in the solution of plate
  bending problems. *Aeronaut. Q.* 19, 149–169.
* Nitsche, J. (1971). Über ein Variationsprinzip zur Lösung von Dirichlet-Problemen bei
  Verwendung von Teilräumen, die keinen Randbedingungen unterworfen sind. *Abh. Math.
  Semin. Univ. Hambg.* 36, 9–15.
* Rafsanjani, A., Bertoldi, K. (2017). Buckling-induced kirigami. *Phys. Rev. Lett.* 118,
  084301.
* Rafsanjani, A., Zhang, Y., Liu, B., Rubinstein, S. M., Bertoldi, K. (2018).
  Kirigami skins make a simple soft actuator crawl. *Sci. Robot.* 3, eaar7555.
* Ruppert, J. (1995). A Delaunay refinement algorithm for quality 2-dimensional mesh
  generation. *J. Algorithms* 18, 548–585.
* Weininger, D. (1988). SMILES, a chemical language and information system. *J. Chem. Inf.
  Comput. Sci.* 28, 31–36.
