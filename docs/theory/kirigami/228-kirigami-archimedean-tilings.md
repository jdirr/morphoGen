# 228. Kirigami of the Archimedean tilings: cuts turned about the vertices, ligaments and necks (`kirigami.archimedean`, `models.archimedean_kirigami`)

Avanzini & Mizzi (2026) cut thin sheets along the eleven Archimedean tilings, the tilings
of the plane by regular polygons whose vertices are all surrounded alike (Grünbaum &
Shephard 1987): at each vertex one slit along each of its edges, all the slits turned by
the same angle about their vertex. The polygons become blocks joined by thin ligaments,
which turn as the sheet is pulled: chiral rotating units (Grima & Evans 2000) whose
Poisson's ratio ranges, by tiling, from 0 (the squares) to almost −1 (the hexagons, the
truncated tilings). `kirigami.archimedean` builds the tilings and their cut sheets in
closed form, maps their domain of designs, writes them as cut files and computes their
moduli; the model `archimedean_kirigami` makes their periodic cell a microstructure.

**The tilings.** A tiling is named by its vertex configuration, the polygons around a
vertex in order: `3.3.3.3.3.3` (triangles), `4.4.4.4`, `6.6.6`, `3.3.3.3.6` (snub
hexagonal), `3.3.3.4.4` (elongated triangular), `3.3.4.3.4` (snub square), `3.4.6.4`,
`3.6.3.6` (kagome), `3.12.12`, `4.6.12` and `4.8.8`; `tiling_name` reads a configuration
in any rotation or direction, with powers (`3^4.6`), or a name. Each is built at unit
edge in the rectangular periodic cell of the paper's Table 1 (`1 × √3`, `1 × 1`,
`√3 × 3`, `√7 × √21`, `1 × (2 + √3)`, `√(2 + √3)` square, `(1 + √3) × (1 + √3)√3`,
`2 × 2√3`, `(2 + √3) × (2 + √3)√3`, `(3 + √3)√3 × (3 + √3)`, `(2 + √2)` square): the
points of a lattice and its motif (the hexagons of `3.3.3.3.6` turned by
`atan(√3/5) = 19.1°` from their lattice, the squares of `3.3.4.3.4` by ±15°) wrapped into
the cell, the directed edges joining the vertices at unit distance among the images of the
cells around it, and the face on the left of each directed edge `a → b` followed by the
edge leaving `b` just clockwise of `b → a`. The polygons around each vertex are checked
against the name.

**The cuts.** At a vertex `A` of an edge `AB` of length `l`, the slit runs from `A` along
`AB` turned by `α` (counterclockwise for `handedness` 1, clockwise for −1, the mirror
image; the paper's figures turn them clockwise); the slit of `B` along `BA`, turned the same
way, is parallel to it, `l sin α` away. The slits are slots `b` wide (the cut), square at
their vertex and round at their free end (the paper's Fig. 2); the material between the
two slots of an edge is a ligament of width

$$d = l\sin\alpha - b,\qquad \sin\alpha = \frac{d + b}{l}.$$

At a vertex, the slots meet in a star: the slots are capsules of radius `b/2` about their
centre lines, the round ends at the vertex covered by the other slots as the angles
between consecutive slots stay below 180°, and the sides of two consecutive slots `θᵢ`
apart meet at `(b/2)/sin(θᵢ/2)` from the vertex along their bisector.

**The necks fix the slits.** The free end of the slit of `A` must keep a neck of width `p`
(the interconnection width of the paper) from the opposing slit, the one that leaves `B`
into the same polygon. The paper measures it from the free end, the centre of the cap, to
the centre line of the opposing slit, `p + b` (its Supporting Information, Eqs. S2–S16). A
slit entering a polygon of interior angle `β = π(n − 2)/n` approaches the opposing slit,
whose centre line from `B` makes the angle `π − β + α` with `AB`: the distance of the end
`L(cos α, sin α)` to that line is `l sin(β − α) − L sin β`, and

$$L = \frac{l\sin(\beta - \alpha) - p - b}{\sin\beta}
= \sqrt{l^2 - (d + b)^2} - \frac{d + b}{\tan\beta} - \frac{p + b}{\sin\beta}$$

(`neck_rule="paper"`, the default; Eq. S16). No slit is left once
`p ≥ min_β (l sin(β − α)) − b` (Eqs. S20–S21). In the octagons of `4.8.8` and the
dodecagons of `3.12.12` and `4.6.12`, the foot of that distance falls behind `B`, where the
opposing slot ends square: the true gap to the slots of `B` is wider than `p`.
`neck_rule="clearance"` makes the true gap `p` instead: the slit is the shortest at which
its end comes within `p + b/2` of one of the slots of `B` that are not parallel to it, the
first entry of its line into the slot grown by `p + b/2` (a half strip, a rectangle at the
square end and two discs at its corners). It agrees with the paper's rule wherever the
foot falls on the slot and lengthens the slits into the dodecagons of the prototype of
`3.12.12` by 2.1 % (9.90 against 9.70 mm), those into the octagons of `4.8.8` by 0.04 %.
The slits entering the same kind of polygon are of one length (`slit_lengths`), but where
their far vertices differ under the clearance.

**Ligaments, slenderness and the conditions of the paper.** The two parallel slits of an
edge, of lengths `L_A` and `L_B`, overlap over

$$\lambda = \min(L_A,\ l\cos\alpha) - \max(0,\ l\cos\alpha - L_B),$$

the length of the ligament between them, and `λ/d` is its slenderness. A design of the
paper (`issues`, `feasible`; its Eq. S27) keeps its necks, has slits that end before the
far vertex of their edge, `L < l cos α` (the paper's `u > 0`, Eq. S24: with
`u = (d + b)/tan β + (p + b)/sin β`, which can fail only in polygons of more than four
sides, `λ = L_A + L_B − l cos α` is the paper's ligament length of Eq. S25), ligaments that
form (`λ > 0`) of a slenderness between 4 and 100, and no two cuts that overlap: the
narrowest wall between the slots of two different vertices, periodic images included (the
distance between the centre segments less `b`), is positive. It equals `min(d, p)` when the
slits meet nothing else.
`feasibility` maps these conditions over a grid of `d` and `p`, as the paper's feasibility
domains do. For the triangles at `l = 15`, `b = 1`, the ligaments are too slender at small
`d` and `p`, too stout at large `d`, and do not form when both are large.

**The exact porosity.** When the cuts do not overlap, the stars of the vertices are apart.
The star of a vertex of `k` slits is the polygon through the corners of the ends of its
slots and its `k` notches, plus `k` half discs:

$$\phi = \frac{1}{WH}\sum_{v}\Big[A\big(t_i \mp \tfrac b2 n_i,\ \text{notch}_i\big)_{i=1..k}
+ \frac{k\pi b^2}{8}\Big],$$

`t_i` the end of slit `i` and `n_i` its normal. The model `archimedean_kirigami` repeats the
cell less its slots as a prism along `axis`, with exact implicit functions, voxels, sections
and meshes. Its theory is the geometry above: the periods, `α`, the porosity, the lengths of
the slits, the slenderness, the narrowest wall and the feasibility.

**A finite sheet.** `ArchimedeanSheet.pattern(columns, rows, pad=12, pull)` lays the cells
between two solid pads at the clamped ends, as the prototypes of the paper (Table 1: 3 × 5
to 14 × 14 cells and 12 mm pads; `pull="y"` turns the cell a quarter turn, for the sheets
pulled along its second side). Each star is clipped to the band of the cells and to the free
edges. Where a concave star crosses a side, its parts are kept apart: the stretches of its
outline on one side are joined along the line between the two ends of each interval of the
line inside the star. Every hole is therefore a simple polygon, and the sheet is a pattern
of `morphogen.kirigami` with its checks, cut files (SVG, DXF) and meshes. The two snub
tilings cut a few small pieces loose at the free edges, which the checks report.

**Moduli.** `effective_properties` meshes the solid of the cell by `mmg2d` (six-node
triangles, `size` a third of the narrowest of `b`, `d` and `p`) and solves the periodic
problem of plane elasticity under the three unit strains. The plane stress of `(E, ν)` is
the plane strain of `E' = E(1 + 2ν)/(1 + ν)²` and `ν' = ν/(1 + ν)`, which have the same
modulus `E'/(1 − ν'²) = E` and Poisson's ratio `ν'/(1 − ν') = ν` in the plane. The
Poisson's ratios `ν_xy = −S₁₂/S₁₁` and `ν_yx = −S₁₂/S₂₂` leave the other stresses free.

The cuts all turn one way, so a sheet keeps the rotations of its tiling and loses its
mirrors:
- the seven tilings with a turn of a third keep it, and their elasticity in the plane is
  isotropic;
- `4.4.4.4`, `3.3.4.3.4` and `4.8.8` keep their quarter turn (`p4`): `C₁₁ = C₂₂` and
  `C₁₆ = −C₂₆ ≠ 0`, so `ν_xy = ν_yx`;
- `3.3.3.4.4` keeps only its half turn (`p2`), the only sheet whose two ratios may differ.

The snub hexagonal tiling is chiral itself, so its two senses of turn give two different
sheets.

The prototypes of Table 1 (`d = b = 1` mm, `p = 0.15 l`, the edge of each tiling, the EVA
foam of the paper `E = 4.415` MPa, `ν = 0.49`, cuts turned clockwise) have ligaments 5 to 13
times as long as they are wide. Their ratios are those that the paper simulated for them
within 0.013 (its Fig. 4, red curves read at small strain within about 0.01: geometrically
nonlinear periodic simulations, almost flat up to 10 % of strain). They lie a little above
the limits that the paper gives for slender ligaments (its Fig. 5) and approach them as the
ligaments thin:

| Tiling | `l` (mm) | Slenderness | `ν_xy` | `E_x/E` | Paper, simulated | Paper, slender limit |
|---|---|---|---|---|---|---|
| 3.3.3.3.3.3 | 17 | 6.4 | −0.292 | 1.2·10⁻³ | −0.29 | −0.3308 |
| 4.4.4.4 | 17 | 9.8 | 0.001 | 6.2·10⁻⁴ | 0.00 | 0 |
| 6.6.6 | 15 | 9.7 | −0.940 | 2.2·10⁻³ | −0.95 | −0.9982 |
| 3.3.3.3.6 (clockwise / counterclockwise) | 17 | 6.4–8.7 | −0.372 / −0.358 | 1.3·10⁻³ | −0.36 | −0.3766 |
| 3.3.3.4.4 | 22 | 9.7–13.3 | −0.148 (`ν_yx` −0.148) | 3.8·10⁻⁴ | −0.15 | −0.1544 (`ν_yx` −0.1335) |
| 3.3.4.3.4 | 23 | 10.3–12.2 | −0.228 | 3.4·10⁻⁴ | −0.23 | −0.2298 |
| 3.4.6.4 | 16.5 | 7.7–10.0 | −0.485 | 1.2·10⁻³ | −0.49 | −0.5136 |
| 3.6.3.6 | 22.5 | 12.3 | −0.355 | 5.1·10⁻⁴ | −0.36 | −0.3663 |
| 3.12.12 | 12 | 5.3–7.6 | −0.827 | 9.2·10⁻³ | −0.83 | −0.9966 |
| 4.6.12 | 9.5 | 5.2–6.3 | −0.816 | 8.3·10⁻³ | −0.82 | −0.9971 |
| 4.8.8 | 13 | 7.7–8.5 | −0.920 | 3.8·10⁻³ | −0.93 | −0.9986 |

By the clearance, the slits of `3.12.12` are longer and its ratio is −0.836, against the
paper's −0.83. The text of the paper quotes −0.95 and −0.80 for its honeycomb and `3.12.12`
prototypes (the latter at the end of the strain, where its curve has risen from −0.83); its
tests gave −0.55 and −0.57, with edge effects and some deformation out of the plane.

Six more designs of `3.4.6.4` (`l = 16.5`, `b = 1`; Supporting Information, Fig. S10) span
its domain from both edges. Their ratios, against the paper's simulations read from the
figure:

| `d`, `p` (mm) | Slenderness | `ν_xy` | Paper, simulated | Paper, tests |
|---|---|---|---|---|
| 0.5, 5.2 | 4.4–7.9 | −0.630 | −0.61 (−0.59 at 10 %) | −0.23 |
| 1, 1 | 10.9–13.2 | −0.462 | −0.47 | |
| 1, 2 | 8.8–11.1 | −0.477 | −0.48 | |
| 1, 4.2 | 4.0–6.3 | −0.526 | −0.53 (−0.55 at 10 %) | −0.30 |
| 2, 1 | 5.1–6.8 | −0.480 | −0.49 | |
| 2, 2 | 4.0–5.8 | −0.439 | −0.45 | |

The paper's tests of the four middle designs average −0.33. Its two designs at the edge of
the domain, the stoutest ligaments, deformed out of the plane.

Thinner ligaments at `l = 15`, `p = 2.25`:
- triangles: −0.319 at `d = 0.5` (slenderness 11), −0.3285 at `d = 0.25` (24), towards
  −0.3308;
- honeycomb: −0.984 at `d = 0.5` (18), −0.9962 at `d = 0.25` (36), towards −0.9982;
- `4.8.8`: −0.983 at slenderness 17 (−0.984 by the clearance, at 18);
- `3.12.12`: −0.957 at slenderness 13 to 14 (−0.970 by the clearance, its longer slits
  more slender, 15 to 19).

The kagome sheet passes the paper's −0.3663 at slenderness 15 (−0.374), so its limit
depends on the neck too. The two ratios of `3.3.3.4.4` agree within 3·10⁻⁴ for the
prototype. The construction follows the paper's Supporting Information: the angle (its
Eq. S1), the length of the slits from the neck (S16), the bound of the neck (S20–S21), the
ligaments and the conditions (S24–S27), and the cells of its Table S1 (those of Table 1).
Its simulations are periodic, like these, under uniform tractions on the edges of the cell
and meshes of `min(M/200, d/2, b/2, p/2)` (`M` the largest side of the cell).

The ratios are converged in the mesh: for the honeycomb at `d = p = 1`, element sizes from
2/3 to 1/4 give −0.95784, −0.95779, −0.95785 and −0.95786, and `E_x/E` changes by 0.25 %.
The meshes carry the exact solid fraction (10⁻⁴).

**Checked** (`tests/test_archimedean_kirigami.py`, and the tests of every model):
- the tilings: the polygons around every vertex those of its name; `V − E + F = 0` on the
  torus of the cell; the areas of the regular faces summing to the cell; the reverse of
  every edge; the cells of Table 1 at its edges (0.006 mm);
- names in every order, with powers and by name, and the configurations that are not
  Archimedean refused;
- for both turns of every tiling at the geometry of Table 1:
  - the parallel slits `d` of material apart, measured from the far vertex;
  - the neck from the end of every slit to the nearest slot of the far vertex, measured
    directly to the rectangles and half discs, equal to `p` (10⁻⁶);
  - the narrowest wall `min(d, p)`, and the design feasible;
- the closed form of the lengths for the triangles, squares, hexagons and the kagome
  sheet at three `(d, p)` (10⁻⁶), and the dodecagons beyond it;
- the exact porosity against the solid fraction of the cell on 200 000 random points
  (four standard errors), the same for both turns;
- the feasibility domain of the triangles, each condition at its place, the slits that
  cannot keep their neck and the errors;
- the eleven sheets of Table 1 at its sizes (0.02 mm) along the pull of the paper, their
  holes simple, counterclockwise, inside the band and the free edges, of the area of the
  porosity (0.2 %);
- the cut files and checks of a finite sheet, the pieces cut loose by the snub tilings;
- the model's theory, its voxels (0.01), its round trip and errors;
- the plane stress through plane strain;
- by finite elements, where `mmg2d` is present:
  - the square tiling: `ν` 0, `C₁₁ = C₂₂`, `C₁₆ = −C₂₆`, and the mesh of the exact solid
    fraction;
  - the honeycomb: `ν = −0.94 ± 0.01`, isotropic (`C₆₆ = (C₁₁ − C₁₂)/2`, 1 %, no
    coupling);
  - the other nine prototypes (slow): within 0.01 of the values above, isotropic or
    tetragonal but `3.3.3.4.4`.
