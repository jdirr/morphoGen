# 184. Polycrystals with defects: pores, precipitates, films and cracks on their sites (`models.defects`)

The defects of a polycrystal sit on its sites: in the grains, on the faces between two of
them, along the triple lines of three, at the quadruple points of four. The model
`defective_polycrystal` draws grains (a Laguerre tessellation of packed spheres of a law of
equivalent diameters, §180) and populations of defects on them.

**Sites.** The faces of the exact cells of the tessellation in its box (§19) that separate two
grains are the boundaries, with their areas and normals; their edges shared by three faces or
more are the triple lines; their vertices shared by six faces or more, the quadruple points
(about 27/4 per grain in a Poisson–Voronoi tessellation, 2 × 27.07/8). Points uniform on the
boundaries are drawn by face (with the probability of its area), by triangle of its fan (of
its area) and by barycentric coordinates; on the triple lines, by edge (of its length) and
along it.

**Particles.** A population of pores or precipitates of a law of equivalent diameters, at a
volume fraction or a number density, is placed by random sequential addition of candidates:
four times as many as wanted, each drawn on the site of the population with its own axes,
kept in a random order when it overlaps none of the particles kept before (of this
population or the earlier ones; GJK, §176), until the number is reached (the summary tells
those missing when the sites are full). On the faces, a pore or precipitate wetting the
boundary is a lens of two spherical caps meeting at the dihedral angle $\psi$ of the
boundary ($\cos(\psi/2) = \gamma_b / 2\gamma_s$): of radius $R$, each cap at the distance
$R\cos(\psi/2)$ from the boundary, its rim of radius $R\sin(\psi/2)$, its height
$R(1 - \cos(\psi/2))$, so that its thickness over its diameter is $\tan(\psi/4)$ (a sphere
at 180°) and its volume over that of the sphere of its rim
$(1 - \cos\tfrac\psi2)^2(2 + \cos\tfrac\psi2) / 2\sin^3\tfrac\psi2$; its axis along the normal
of its face (the cavities of creep, the precipitates of the boundaries). Along the triple
lines, needles along the line; at the quadruple points, spheres; in the bulk, any shape
(§177), turned at random, along the axes of the crystal of its grain or on the variants of a
family of it (`orientation: "{100}"`), at least `pfz` from the boundaries (the zones free of
precipitates, depleted of solute by the boundaries).

**Films and cracks.** A fraction of the area of the boundaries — the boundaries between two
grains drawn at random, by pairs of grains (a boundary cut by the faces of the box is several
facets of one pair), among all or those whose normal is within an angle of a direction (the
boundaries across a load, where creep cavitates and cracks) — until their area comes closest
to it, is covered by a layer of a thickness about their plane: the points within half of it
of the nearest face of their grain, when that face is chosen. A film is a phase of its own
(a liquid wetting the boundaries, a segregation), a crack a void.

The phases: 0 voids (pores and cracks), 1 grains, 2 precipitates, 3 films; the labels: the
grains, the particles, the films and the cracks, each with its crystal.

Validated in `tests/test_defects.py`: points drawn on the faces at distance zero of the
boundaries, the midpoints of the triple lines on faces, the number of quadruple points per
grain; lenses on the faces at the dihedral angle (their aspect $\tan(\psi/4)$, the theory),
centred on the faces, at the fraction asked within 5 %, needles on the triple lines, no
two particles overlapping, voids in the image; plates of the $\{100\}$ variants of their
grains, none within the free zone; cracks only on boundaries within 30° of being across z,
films on 30 % of the area of the boundaries within 0.05; the four phases of the image, the
geometry back from its dictionary, the errors.
