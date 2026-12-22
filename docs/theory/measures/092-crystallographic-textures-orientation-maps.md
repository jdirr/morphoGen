# 92. Crystallographic textures and orientation maps (`texture`, `io.ebsd`, `models.ebsd`)

**Orientations.** The orientation of a crystal is the rotation `g` of §20 and §32,
`crystal = g sample`: the rows of `g` are the axes of the crystal in those of the sample,
and its Bunge angles `(φ₁, Φ, φ₂)` are those of `g = Z(φ₂) X(Φ) Z(φ₁)` (Bunge 1982). The
axes of the crystal are the edges of the cube; for the hexagonal and trigonal lattices,
`a₁ = [2‑1‑10]` along the first and `c` along the third (§86).

**Symmetries.** A rotation `S` of the point group of a crystal brings it onto itself:
`g` and `S g` are one orientation. Diffraction and the tensors of the mechanics do not
see whether a crystal has a centre of symmetry, so that the proper rotations of its Laue
class are those that count (`texture.symmetries`):

| Laue class | m‑3m | m‑3 | 6/mmm | 6/m | 4/mmm | 4/m | ‑3m | ‑3 | mmm | 2/m | ‑1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| name | `cubic` | `m-3` | `hexagonal` | `6/m` | `tetragonal` | `4/m` | `trigonal` | `-3` | `orthorhombic` | `monoclinic` | `triclinic` |
| rotations | 24 | 12 | 12 | 6 | 8 | 4 | 6 | 3 | 4 | 2 | 1 |

with the axis of highest order along the third axis of the crystal, a two-fold axis of
the trigonal class ‑3m along the first, and that of the monoclinic class along the
second.

**Disorientation.** The rotation that brings the axes of a crystal `a` onto those of a
crystal `b` is `g_b g_aᵀ`, or any `S g_b g_aᵀ S'` with the symmetries of the two crystals.
Their disorientation is the smallest of the angles of these rotations; an angle depends
on the trace alone, and `tr(S Δ S') = tr(S' S Δ)`, so that one group is enough:

```
θ(a, b) = min_S angle(S g_b g_aᵀ),      cos θ = (max_S tr(S g_b g_aᵀ) − 1) / 2.
```

The angle is taken from the rotation `M` of largest trace as `atan2(|w|/2, (tr M − 1)/2)`,
`w = (M₃₂ − M₂₃, M₁₃ − M₃₁, M₂₁ − M₁₂)`: exact to rounding for crystals that are close, where
the cosine alone gives the square root of the rounding (10⁻⁶ degrees). Two cubic crystals
are at most 62.80° apart, `tan(θ/2) = (√2 − 1)√(5 − 2√2)`; two hexagonal ones, 93.84°
(`texture.disorientation`).

**Mackenzie's distribution.** For two cubic crystals of random orientations the density
of the disorientation, per degree, is (Mackenzie 1958; Handscomb 1958)

```
p(θ) = (2/15) (1 − cos θ)                                             0 ≤ θ ≤ 45°
     = (2/15) [3(√2 − 1) sin θ − 2(1 − cos θ)]                        45° ≤ θ ≤ 60°
     = (2/15) [(3(√2 − 1) + 4/√3) sin θ − 6(1 − cos θ)]               60° ≤ θ ≤ 60.72°
     = the same − (8/5π) [2(√2 − 1) acos(X cot θ/2) + (1/√3) acos(Y cot θ/2)] sin θ
                + (8/5π) [2 acos((√2 + 1) X/√2) + acos((√2 + 1) Y/√2)] (1 − cos θ)
                                                                      60.72° ≤ θ ≤ 62.80°
X = (√2 − 1) / √(1 − (√2 − 1)² cot²(θ/2)),     Y = (√2 − 1)² / √(3 − cot²(θ/2)).
```

Up to 45° it is 24 times the density `(1 − cos θ)/π` of the angle of a random rotation;
beyond, the rotations leave the fundamental zone through its faces {100} (45°) and {111}
(60°), its edges (60.72°, `tan(θ/2) = 2 − √2`) and its corners (62.80°). Its mean is
40.74° (`texture.mackenzie`). The disorientations across the boundaries of a polycrystal
(`texture.boundary_disorientations`: the pairs of neighbouring grains, the length of
their boundary in faces of points, their angle) are compared with it: a texture, twins
(60° about ⟨111⟩) or subgrains show as a departure.

**The mean orientation of a grain.** The points of a grain have close orientations,
each known up to the symmetries. Each is replaced by the equivalent `S_k g_k` nearest to
a reference, and the mean is the rotation nearest to their weighted sum `Σ w_k S_k g_k`:
its polar factor `U Vᵀ` from the singular vectors `U Σ Vᵀ` (the determinant brought to
one), which maximizes `Σ w_k tr(Rᵀ S_k g_k)` — the sum of the cosines of the angles from
`R`, up to a constant. The reference is the point of largest weight, then the mean
itself, three times (`texture.mean_orientation`). The spread of the grain is the mean
disorientation of its points from the mean.

**Pole figures.** The normal `n` of a plane `{hkl}` of a crystal lies along `gᵀ n` in
the sample (`texture.poles`); a family has one axis for each pair of opposite normals —
3 axes {100}, 6 {110}, 4 {111}, 12 {112} and 24 {123} of the cube; the axis (0001), 3
{10‑10} and 6 {10‑11} of the hexagonal lattice (`texture.crystal_axes`, with the
formulas of §86). The axes are drawn on the disc of a projection of the upper
hemisphere, the first axis of the sample to the right, the second upwards, the third at
the centre: at the angle `t` from the third axis the radius is

```
r = tan(t/2)         stereographic (the angles are kept),
r = √2 sin(t/2)      equal area (the areas are kept).
```

The density of the poles is in multiples of that of a random texture
(`texture.pole_figure`). Each pole of axis `a` is spread by an axial von Mises–Fisher
kernel (Watson's law) whose mean over the sphere is one,

```
K(d·a) = κ cosh(κ d·a) / sinh κ,        (1/4π) ∫ K dΩ = 1,
```

so that the density of crystals of volumes `w_k` (`Σ w_k = 1`), of `m` axes each,

```
f(d) = Σ_k (w_k / m) Σ_axes K(d · g_kᵀ a),
```

has a mean of one over the sphere for any texture, and is one everywhere for a random
one. The concentration follows from the half-width `h` of the kernel, the angle at
which it is halved: `κ = ln 2 / (1 − cos h)` (10° by default: `κ = 45.6`). A single
crystal has the density `κ coth κ / m` at each of its poles.

**Inverse pole figures.** The direction of a crystal that lies along a direction `d` of
the sample is `g d`. Its equivalents by the symmetries and the inversion cover the
sphere; the one of the fundamental sector is kept (`texture.inverse_poles`):
`0 ≤ x ≤ y ≤ z` for the cube — the triangle of [001], [011] and [111] —; `z ≥ 0` and an
azimuth between 0 ([2‑1‑10]) and 30° ([10‑10]) for the hexagonal lattice. The colours of
a map (`texture.ipf_colours`) are red, green and blue at these corners: `(z − y, y − x,
√3 x)` for the cube, `(z, ρ (1 − φ/30°), ρ φ/30°)` for the hexagonal lattice, `ρ` and
`φ` the radius and the azimuth in the basal plane, the largest of the three brought to
one. The density of the figure (`texture.inverse_pole_figure`) is that of the
directions `g_k d` with all their equivalents, spread by the same kernel,

```
f(c) = Σ_k (w_k / |G|) Σ_S K(c · S g_k d),
```

in multiples of a random texture: one everywhere for a random one; for one crystal, the
kernel on its axis over the number of the axes that the symmetries make of the direction
— 24 inside the sector of the cube, 4 at [111], 3 at [001], one at the axis `c` of a
hexagonal crystal. It is drawn on the stereographic projection of the sector about the
third axis of the crystal (`texture.sector_points`: [001] at the origin, [011] on the
first axis, [111] above it), which is where the fibres of a deformation show: the axis
of a tension goes to ⟨111⟩ and ⟨100⟩ in the face-centred cubic metals.

**Orientation maps.** A map of electron backscatter diffraction (EBSD) gives, at the
points of a grid, the phase and the orientation of the crystal. The text files of the
two main acquisition systems are read and written (`io.ebsd`):

| | `.ang` (EDAX/TSL) | `.ctf` (Oxford Instruments/HKL) |
|---|---|---|
| angles | radians | degrees |
| a point that was not indexed | confidence index below 0, or angles out of range | phase 0 |
| symmetry of a phase | its point group: 43, 23, 62, 6, 42, 4, 32, 3, 22, 2, 1 | its Laue group, 1 to 11 |
| grid | square or hexagonal | square |
| axes of the orientations | those of the image turned about its normal: the first axis down the image (setting 1, the usual one), up (2), to the right (3), to the left (4) | those of the image |
| first axis of the hexagonal and trigonal crystals | `a = [2‑1‑10]` | `a* = [10‑10]` |

The axes of a map are those of its image as the systems show it: the first to the right
(along the columns), the second upwards (against the rows, numbered from the top), the
third towards the viewer, out of the sample. The orientations of the files are in axes
of the system (Britton et al. 2016), which for an `.ang` file are those of the image
turned by an angle `α` about its normal, `α = 90°, −90°, 0, 180°` for the settings 1 to
4 of the table: they are brought into the axes of the image, `g → g Z(α)ᵀ`, that is
`φ₁ → φ₁ − α`, so that the grains and their lattices are described in the same axes.
`axes: file` keeps the angles of the file; any other setting is a rotation of the axes
(`turn`, `EBSDMap.turned`). A hexagonal or trigonal crystal of a `.ctf` file is turned by 30°
about `c`, `φ₂ → φ₂ − 30°`, so that its first axis is `a`, as for the slip and twin
systems of §86: without it the prismatic planes of the file would be taken for those of
the second order. A hexagonal grid is read row by row onto a rectangular one of the same
steps, every other row half a step away from where it was measured.

**Grains.** Two neighbouring points (by a side) of the same phase belong to one grain
when their disorientation is below a threshold (5° by default), and the grains are the
connected sets of such points, found in one pass of the grid by a union–find structure
(`EBSDMap.grains`; the grain detection of Bachmann et al. 2011, without the Voronoi
decomposition that takes the points that were not indexed into account). Those of fewer
points than `min_size` are dropped, and the points without a grain — not indexed, or
dropped — take the grain of the nearest point that has one, in the lengths of the map.
A grain has the mean orientation and the spread of its indexed points, its area, and
the diameter of the disc of the same area.

**A measured polycrystal** (the model `ebsd`). A window of the map of the size of the
domain — its first rows and columns, or a window drawn at random for each realization,
so that the realizations of a study (§13) are windows of the measured microstructure —
gives a lattice of one cell through the thickness, each cell with the phase, the label
and the mean orientation of its grain, for the solvers of §12, §20, §32 and §34. What
the map does not say is assumed: the grains are columns through the thickness (the
third dimension is unknown), a window is taken as a period by the solvers (its edges do
not match: it should hold many grains), and a grain has one orientation (the spread
inside it is measured, not modelled). A map of a computed polycrystal is made the other
way (`io.ebsd.synthetic_map`: a layer of its cells, with the scatter of the
orientations and the points not indexed of an acquisition), which is how the
demonstration map of the template `ebsd` was written (`examples/ebsd_map.py`).

**The texture of a map in a computed polycrystal** (`texture: {type: measured, file,
spread}` of the tessellations, `orientations.Measured`). Where the third dimension
matters, the map gives its texture to a polycrystal of space: each cell of a Voronoi or
Laguerre tessellation takes the orientation of a grain of the map, drawn with the area
of the grain — in a section, the share of the area of the crystals of an orientation is
that of their volume (Delesse) —, then turned about a random axis by an angle of the
half-normal law of standard deviation `spread` (`texture.sample_texture`), so that a
polycrystal of more cells than the map has grains does not repeat the same orientations.
The orientations are drawn cell by cell: the texture is that of the map, not the
disorientations of its boundaries.

**The lattices along a loading path.** In finite strains the lattice of a crystal turns
(§33): with `F = F_e F_p` and the polar decomposition `F_e = R_e U_e`, its orientation is
`g R_eᵀ` — after `R_t`, where a twin has turned it (§89), `g R_tᵀ R_eᵀ`. The fields of a
path have these orientations for each crystal element (`orientation`), and
`PathResult.texture(time)` gives them with the volumes of the elements, for the pole
figures above; a material point (`simulate_point`) has the orientation of its lattice at
each step (`PathResult.orientation`). The macroscopic gradient is upper triangular
(§33): the material lines along the first axis stay along it and the planes normal to
the third stay normal to it — the grips of a tension along the first axis, the platens
of a compression along the third. For a crystal that slips on one system of direction
`l` and normal `n`, `F_p = 1 + γ l ⊗ n`, so that (Schmid & Boas 1935) the line `D` of
the tensile axis becomes `D + γ (D·n) l` in the lattice, and the normal `N` of the
platens `N − γ (N·l) n`: their components across `l` and along `n`, across `n` and
along `l`, do not change, and with the stretch `l/l₀` and the height `h/h₀`

```
tension:      l/l₀ = sin λ₀ / sin λ = sin χ₀ / sin χ       (the axis turns towards l),
compression:  h/h₀ = sin φ / sin φ₀ = cos λ / cos λ₀       (the axis turns towards n),
```

`λ`, `χ` and `φ` the angles of the axis to the slip direction, to the slip plane and to
its normal. In a polycrystal whose crystals all undergo the same extension (Taylor
1938), the tensile axis of face-centred cubic crystals goes to ⟨111⟩ and, less, to
⟨100⟩; the axis of a compression goes to ⟨110⟩. In small strains the lattices do not
turn (but for their twins): the textures of large strains are those of the paths in
finite strains. `morphogen texture FIELDS` draws the pole figures and the inverse pole
figure of the lattices of a file of the fields of a path (`.vti`, `.vtu`).

**The command** `morphogen texture MAP` reads a map, finds its grains and prints their
numbers phase by phase (`Grains.summary`: grains, mean diameters by number and by area,
spread inside the grains, the mean disorientation of the boundaries weighted by their
lengths, the largest density of the pole figures); with `-o` it writes the table of the
grains, that of the boundaries (`Grains.boundaries`: pairs of neighbouring grains of one
phase, lengths, disorientations), the map in the colours of its orientations, and the
figures (`viz.figures`: the map with its boundaries and its colour key, the pole figures
on one colour range, the inverse pole figure with the direction of each grain, the
histogram of the disorientations against Mackenzie's density); with `--convert` it
writes the map in the other format, as it is or cleaned (`--clean`: each point with the
mean orientation of its grain). The tool *Orientation map (EBSD)* of the tab Statistics
of the interface does the same from a form, and adds the polycrystal of the map to the
workspace, where the tools of the mechanics take it.

**Verification** (`tests/test_texture.py`).

| Check | Reference | Result |
|---|---|---|
| the rotations of the eleven Laue classes | their orders; closed under the product, distinct; the lower class within the higher one | exact |
| disorientations of a crystal turned about an axis (13 cases; the pair in any axes, with symmetric equivalents) | the angle folded by the symmetries: 60° about [100] → 30°, 60° about [111] → 60°, 60° about `c` → 0... | 10⁻⁶ degrees |
| the density of Mackenzie | integral 1 (10⁻⁸), mean 40.7358°, continuous at 45°, 60° and 60.72° | exact |
| 200,000 random pairs of cubic crystals | Mackenzie's density over 21 intervals; no angle above 62.80° (93.84° for hexagonal pairs) | within 4.5 standard deviations |
| the mean of the 24 (12) equivalents of an orientation; of 400 crystals scattered by 2° | the orientation itself, no spread; within 0.3° of it, the spread that of the scatter | 10⁻⁵ degrees; 5 % |
| the axes of the families of planes | 3, 6, 4, 12, 24 (cubic); 1, 3, 6 (hexagonal); the angle of (10‑11) to `c`, `atan(2c/√3a)` | exact |
| the poles of the cube orientation; the two projections | at the centre and on the axes; {111} at `tan(27.37°)` on the diagonals; `tan(t/2)` and `√2 sin(t/2)`, inverted | 10⁻¹² |
| the pole figure of 20,000 random crystals; of one crystal | one everywhere (mean within 2 × 10⁻³, values within 10 %); mean one, `κ coth κ / 3` at its {100} poles, halved at the half-width | 10⁻³ to 10⁻⁶ |
| inverse pole figures | the same for the equivalents of a crystal and for the opposite direction; red, green and blue at [001], [011], [111] and at [0001], [2‑1‑10], [10‑10] | 10⁻⁹ |
| the density of an inverse pole figure: 20,000 random crystals (cubic, hexagonal); one crystal | one everywhere (5 %); the kernel on its axis over 24 (inside the sector), 4 ([111]), 3 ([001]), 6 ([011]), 1 (`c`), 3 ([2‑1‑10]) | 2 % (the grid) |
| the boundaries of the grains of a map of two phases and unequal steps | the sides counted one by one; the disorientation of each pair with the symmetries of its phase | exact; 10⁻⁹ |
| a Voronoi polycrystal with the texture of a map | every orientation that of a grain of the map (10⁻⁵ degrees without spread; the spread given otherwise); the share of the cube component that of its area in the map | 0.02 |
| a crystal in single slip (basal slip of a hexagonal crystal, a material point in finite strains): tension to a stretch of 1.3, compression to 0.75 of the height | `l/l₀ = sin λ₀/sin λ = sin χ₀/sin χ` at every step (the axis from 40° to 29.63° of the slip direction); `h/h₀ = sin φ/sin φ₀ = cos λ/cos λ₀` (from 40° to 28.82° of the normal) | 2 × 10⁻³ (the elastic strains); 0.05° |
| 50 face-centred cubic crystals in the same isochoric extension (Taylor), to a stretch of 1.6 and to 0.6 | the inverse pole figure of the axis: ⟨111⟩ above 2.5 and ⟨110⟩ below 0.6 times random in tension (3.8 and 0.4); ⟨110⟩ above 1.6 and ⟨111⟩ below 0.5 in compression (2.2 and 0.2) | as stated |
| the texture of a polycrystal of voxels at 1 % of tension in finite strains | the lattices of its fields, one per voxel, turned by less than 5° from those of the grains; the same read from the file of the fields (single precision), and from a mesh with the volumes of its elements | 10⁻³ degrees |
| maps written and read (`.ang`, `.ctf`; two phases, 5 % of points not indexed, unequal steps) | the map: grid, steps, phases, cells, orientations | 10⁻³ and 2 × 10⁻⁴ degrees (the digits of the files) |
| files as the systems write them | a hexagonal grid of an `.ang` file; decimal commas and two phases in a `.ctf` file | exact |
| the axes of the files | a crystal along the axes of the system seen in those of the image, for `.ctf` and the four settings of `.ang`; (0, 0, 0) in a `.ctf` file: (10‑10) normal to the first axis | 10⁻¹² |
| the grains of a map of 24 known grains (orientations scattered by 1°, 4 % of the points not indexed) | 24 grains; each point inside a cell in its grain, 99.5 % of all points; mean orientations within 0.15°; the spread that of the scatter | as stated |
| the map of a layer of a polycrystal and the polycrystal of its grains | the layer, cell by cell, with its orientations | 10⁻⁶ degrees |
| a map of one crystal (any orientation) | its stiffness in the axes of the sample, by the solver and by the rotation of the tensor | 10⁻⁹ |
| windows of a map of cubic crystals, homogenized from a configuration | the bulk modulus `(C₁₁ + 2C₁₂)/3` for every window; the shear modulus within the bounds | 10⁻⁶ |
