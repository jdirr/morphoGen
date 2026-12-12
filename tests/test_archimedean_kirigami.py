"""The kirigami of the eleven Archimedean tilings (Avanzini & Mizzi 2026, Adv. Sci.): the
tilings in the periodic cells of the paper's Table 1, their names, the cut sheet (the turn
of the cuts, the ligaments ``d`` wide, the necks ``p`` wide, the lengths of the slits in
closed form), the exact porosity against Monte Carlo, the conditions of the paper, the
finite sheets of Table 1 and their cut files, the model; the effective Poisson's ratios
by finite elements against the paper (``mmg2d``)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.kirigami.archimedean import (
    NAMES,
    NECK_RULES,
    TILINGS,
    ArchimedeanSheet,
    archimedean_tiling,
    effective_properties,
    feasibility,
    plane_stress_material,
    tiling_name,
)
from morphogen.models import ArchimedeanKirigami

S3 = math.sqrt(3.0)

# Table 1 of the paper: the edge l (mm), the grid of cells (along x, along y), the size of
# the cell and that of the sheet with its two clamping pads of 12 mm (mm), d = 1, b = 1,
# p = 0.15 l
TABLE_1 = {
    "3.3.3.3.3.3": (17.0, (14, 8), (17.0, 29.44), (238.0, 259.56)),
    "4.4.4.4": (17.0, (14, 14), (17.0, 17.0), (238.0, 262.0)),
    "6.6.6": (15.0, (9, 5), (25.98, 45.0), (233.83, 249.0)),
    "3.3.3.3.6": (17.0, (5, 3), (44.98, 77.90), (248.88, 233.71)),
    "3.3.3.4.4": (22.0, (11, 3), (22.0, 82.11), (266.0, 246.31)),
    "3.3.4.3.4": (23.0, (5, 5), (44.43, 44.43), (222.16, 246.16)),
    "3.4.6.4": (16.5, (5, 3), (45.08, 78.08), (249.39, 234.24)),
    "3.6.3.6": (22.5, (5, 3), (45.0, 77.94), (249.0, 233.83)),
    "3.12.12": (12.0, (5, 3), (44.78, 77.57), (247.92, 232.71)),
    "4.6.12": (9.5, (3, 5), (77.86, 44.95), (233.59, 248.77)),
    "4.8.8": (13.0, (5, 5), (44.38, 44.38), (221.92, 245.92)),
}


# The Poisson's ratios that the paper simulated for the prototypes (Fig. 4: its red curves
# at small strain, almost flat up to 10 %), read from the figure within about 0.01
FIGURE_4 = {
    "3.3.3.3.3.3": -0.29,
    "4.4.4.4": 0.0,
    "6.6.6": -0.95,
    "3.3.3.3.6": -0.36,
    "3.3.3.4.4": -0.15,
    "3.3.4.3.4": -0.23,
    "3.4.6.4": -0.49,
    "3.6.3.6": -0.36,
    "3.12.12": -0.83,
    "4.6.12": -0.82,
    "4.8.8": -0.93,
}
# Six designs of the rhombitrihexagonal tiling (l = 16.5, b = 1) of the Supporting
# Information (Fig. S10): (d, p) and the Poisson's ratio simulated, read from the figure
FIGURE_S10 = {
    (0.5, 5.2): -0.61,
    (1.0, 1.0): -0.47,
    (1.0, 2.0): -0.48,
    (1.0, 4.2): -0.53,
    (2.0, 1.0): -0.49,
    (2.0, 2.0): -0.45,
}


def prototype(tiling, handedness=-1, neck_rule="paper"):
    """The sheet of Table 1."""
    l = TABLE_1[tiling][0]
    return ArchimedeanSheet(tiling, l, 1.0, 1.0, 0.15 * l, handedness, neck_rule)


@pytest.mark.parametrize("name", TILINGS)
def test_the_tilings_in_the_cells_of_the_paper(name):
    """Each tiling of unit edge: the polygons around every vertex those of its name, the
    vertices, edges and faces of the cell on a torus (V - E + F = 0), the faces filling
    the cell; at the edges of Table 1, its cells."""
    t = archimedean_tiling(name)
    config = [int(x) for x in name.split(".")]
    assert all(len(t.outgoing(v)) == len(config) for v in range(t.n_vertices))
    rings = {tuple(config[k:] + config[:k]) for k in range(len(config))}
    rings |= {r[::-1] for r in rings}
    assert all(t.configuration(v) in rings for v in range(t.n_vertices))
    assert t.n_vertices - t.n_edges + len(t.face_sizes) == 0
    n = t.face_sizes.astype(float)
    assert np.sum(n / (4.0 * np.tan(np.pi / n))) == pytest.approx(np.prod(t.period))
    assert np.all(t.reverse[t.reverse] == np.arange(len(t.tails)))
    assert np.allclose(t.vectors[t.reverse], -t.vectors)
    l, _, cell, _ = TABLE_1[name]
    assert l * t.period == pytest.approx(cell, abs=0.006)


def test_names():
    """A tiling by its vertex configuration in any order, either way round, with powers,
    or by its name; the others refused."""
    assert tiling_name("3^4.6") == tiling_name("6.3.3.3.3") == "3.3.3.3.6"
    assert tiling_name("3^3.4^2") == "3.3.3.4.4"
    assert tiling_name("4.3.3.4.3") == tiling_name("3^2.4.3.4") == "3.3.4.3.4"
    assert tiling_name("6.3.6.3") == tiling_name("kagome") == "3.6.3.6"
    assert tiling_name("honeycomb") == tiling_name("hexagonal") == tiling_name("6^3") == "6.6.6"
    assert tiling_name("12.12.3") == "3.12.12" and tiling_name("8.4.8") == "4.8.8"
    assert tiling_name("Snub_Square") == "3.3.4.3.4"
    assert tiling_name("4.6.12") == tiling_name("truncated trihexagonal") == "4.6.12"
    assert sorted(NAMES) == sorted(TILINGS)
    for bad in ("5.5.5", "3.3.3.3", "3.3.6.6", "three"):
        with pytest.raises(ValueError, match="tiling"):
            tiling_name(bad)


def _slot_distance(q, start, u, length, half):
    """The distance from a point to a slot: square at ``start``, round at its free end."""
    rel = q - start
    t, r = rel @ u, rel @ np.array([-u[1], u[0]])
    rect = math.hypot(max(-t, 0.0, t - length), max(abs(r) - half, 0.0))
    return min(rect, max(math.hypot(t - length, r) - half, 0.0))


@pytest.mark.parametrize("name", TILINGS)
@pytest.mark.parametrize("handedness", [1, -1])
@pytest.mark.parametrize("rule", NECK_RULES)
def test_the_ligaments_and_the_necks(name, handedness, rule):
    """The two slits of each edge parallel, ``d`` of material between them. By the
    paper's rule, the free end of each slit ``p + b`` from the centre line of the
    opposing slit (the one that leaves the far vertex into the same polygon), and its gap
    to the slots of the far vertex (rectangles and half discs, measured directly) ``p``,
    but wider in the octagons and dodecagons; by the clearance, that gap ``p`` everywhere.
    No wall between two cuts narrower than ``d`` and ``p``; the slits that enter the same
    polygon of the same length (but where their far vertices differ, in the tilings of
    several kinds of vertex neighbourhoods)."""
    k = prototype(name, handedness, rule)
    t, b = k.base, k.cut_width
    assert math.sin(k.alpha) == pytest.approx((k.ligament + b) / k.edge)
    start, _ = k.slits()
    for e in range(len(t.tails)):
        r = t.reverse[e]
        u = k.directions[e]
        assert np.allclose(k.directions[r], -u)
        vertex = start[e] + k.edge * t.vectors[e]  # the far vertex of the edge
        gap = abs((vertex - start[e]) @ np.array([-u[1], u[0]])) - b
        assert gap == pytest.approx(k.ligament)
        tip = start[e] + k.lengths[e] * u
        others = [f for f in t.outgoing(int(t.heads[e])) if f != r]
        necks = [_slot_distance(tip, vertex, k.directions[f], k.lengths[f], 0.5 * b) - 0.5 * b
                 for f in others]  # fmt: skip
        if rule == "clearance":
            assert min(necks) == pytest.approx(k.neck)
            continue
        # the opposing slit: along the next side of the polygon at the far vertex, the
        # reverse edge turned by the interior angle (clockwise for the polygon on the left)
        beta = -handedness * math.pi * (k.entered[e] - 2.0) / k.entered[e]
        v = t.vectors[r]
        side = np.array([math.cos(beta) * v[0] - math.sin(beta) * v[1],
                         math.sin(beta) * v[0] + math.cos(beta) * v[1]])  # fmt: skip
        f = max(others, key=lambda f: float(t.vectors[f] @ side))
        assert t.vectors[f] @ side == pytest.approx(1.0)
        w = k.directions[f]
        assert abs((tip - vertex) @ np.array([-w[1], w[0]])) == pytest.approx(k.neck + b)
        if k.entered[e] < 8:
            assert min(necks) == pytest.approx(k.neck)
        else:
            assert min(necks) > k.neck - 1e-9
    assert k.min_wall == pytest.approx(min(k.ligament, k.neck))
    assert k.feasible and not k.issues()
    for n, lengths in k.slit_lengths.items():
        assert len(lengths) <= 3 and all(0.6 * k.edge < x < 0.85 * k.edge for x in lengths), n


@pytest.mark.parametrize("name", TILINGS)
def test_the_lengths_in_closed_form(name):
    """By the paper's rule, a slit entering a polygon of interior angle ``beta`` (its
    Eq. S16): ``s = sqrt(l^2 - (d + b)^2) - (d + b) / tan(beta) - (p + b) / sin(beta)``;
    none at the bound of Eq. S20, ``p = l sin(beta - alpha) - b``."""
    for d, p in ((1.0, 2.25), (0.5, 1.0), (3.0, 0.5)):
        k = ArchimedeanSheet(name, 15.0, 1.0, d, p)
        beta = math.pi * (k.entered - 2.0) / k.entered
        closed = (math.sqrt(15.0**2 - (d + 1.0) ** 2) - (d + 1.0) / np.tan(beta)
                  - (p + 1.0) / np.sin(beta))  # fmt: skip
        assert k.lengths == pytest.approx(closed)
    k = ArchimedeanSheet(name, 15.0, 1.0, 1.0, 1.0)
    beta = math.pi * (k.entered - 2.0) / k.entered
    bound = float(np.min(15.0 * np.sin(beta - k.alpha))) - 1.0
    assert np.min(ArchimedeanSheet(name, 15.0, 1.0, 1.0, bound - 0.01).lengths) > 0.0
    k = ArchimedeanSheet(name, 15.0, 1.0, 1.0, bound + 0.01)
    assert np.min(k.lengths) == 0.0 and "neck" in k.issues()[0]


def test_lengths_by_the_clearance():
    """The slits into the hexagons of the kagome sheet longer than those into its
    triangles, by either rule; by the clearance, the slits into the dodecagons of the
    truncated hexagonal tiling longer than by the paper's rule: the foot of the distance
    from their free end to the centre line of the opposing slit falls behind its vertex,
    and the nearest point is the square corner of its slot (2 % at the prototype)."""
    for rule in NECK_RULES:
        k = ArchimedeanSheet("kagome", 15.0, 1.0, 1.0, 2.25, neck_rule=rule)
        assert k.slit_lengths[6][0] / k.edge == pytest.approx(0.818, abs=1e-3)
        assert k.slit_lengths[3][0] / k.edge == pytest.approx(0.664, abs=1e-3)
    paper, clear = prototype("3.12.12"), prototype("3.12.12", neck_rule="clearance")
    assert clear.slit_lengths[12][0] / paper.slit_lengths[12][0] == pytest.approx(1.021, abs=1e-3)
    assert clear.slit_lengths[3][0] == pytest.approx(paper.slit_lengths[3][0])
    assert clear.min_wall == pytest.approx(paper.min_wall)
    with pytest.raises(ValueError, match="neck_rule"):
        ArchimedeanSheet("4.8.8", neck_rule="exact")


@pytest.mark.parametrize("name", ["3.3.3.3.6", "3.4.6.4", "3.12.12", "4.6.12", "4.8.8"])
def test_exact_porosity_against_monte_carlo(name):
    """The area of the stars of the vertices (polygons and half discs) against the solid
    fraction of the cell of the model on random points (within four standard errors),
    the same for both turns of the cuts but in the chiral snub hexagonal tiling."""
    k = prototype(name)
    model = ArchimedeanKirigami(tiling=name, edge=k.edge, ligament=1.0, neck=k.neck,
                                handedness=-1)  # fmt: skip
    samples = 200_000
    fraction = model.cell_fraction(samples, seed=1)
    phi = 1.0 - k.porosity
    assert fraction == pytest.approx(phi, abs=4.0 * math.sqrt(phi * (1 - phi) / samples))
    assert prototype(name, 1).porosity == pytest.approx(k.porosity)


def test_conditions_of_the_paper():
    """The feasibility domain of the triangular tiling (l = 15, b = 1): slender ligaments
    at small ``d`` and ``p``, stout ones at large ``d``, no ligament at large ``d`` and
    ``p`` (the parallel cuts too short to overlap); the slits that cannot leave a neck,
    the cuts that cut the sheet apart."""
    f = feasibility("3.3.3.3.3.3", ligaments=[0.1, 1.0, 3.0, 6.5], necks=[0.1, 1.0, 4.0])
    assert f["feasible"].tolist() == [[False, True, True], [True, True, False],
                                      [False, False, False], [False, False, False]]  # fmt: skip
    assert f["issues"][0, 0].startswith("ligaments too slender")
    assert f["issues"][1, 2].startswith("ligaments too stout")
    assert f["issues"][3, 2].startswith("the parallel cuts of some edges do not overlap")
    assert f["slenderness_min"][1, 0] == pytest.approx(f["slenderness_max"][1, 0])
    assert np.isnan(f["slenderness_min"][3, 2])
    k = ArchimedeanSheet("3.3.3.3.3.3", 15.0, 1.0, 1.0, 14.0)
    assert not k.feasible and "neck" in k.issues()[0]
    k = ArchimedeanSheet("6.6.6", 15.0, 1.0, 6.5, 0.5)  # (d + b) |cos(beta)| >= p + b
    assert np.all(k.lengths > k.edge * math.cos(k.alpha))
    assert "run past the far vertex" in k.issues()[0]
    k = ArchimedeanSheet("3.3.3.3.3.3", 15.0, 1.0, 1.0, 1.0)
    assert k.slenderness == pytest.approx(k.overlaps / 1.0)
    assert k.issues(slenderness=(20.0, 30.0))[0].startswith("ligaments too stout")
    with pytest.raises(ValueError, match="edge"):
        ArchimedeanSheet("4.4.4.4", 2.0, 1.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="handedness"):
        ArchimedeanSheet("4.4.4.4", 15.0, 1.0, 1.0, 0.5, handedness=0)
    with pytest.raises(ValueError, match="neck"):
        ArchimedeanSheet("4.4.4.4", 15.0, 1.0, 1.0, -0.5)


@pytest.mark.parametrize("name", TILINGS)
def test_the_sheets_of_table_1(name):
    """The prototypes of Table 1: their sizes, the cells along the pull of the paper
    between two pads of 12 mm free of cuts, every hole a simple polygon inside the
    band of the cells."""
    from morphogen.kirigami.archimedean import _area

    k = prototype(name)
    _, (nx, ny), _, (x, y) = TABLE_1[name]
    w, _ = k.period
    if abs(nx * w + 24.0 - x) < 0.02:  # pulled along x
        pattern = k.pattern(nx, ny)
        size = pattern.length, pattern.width
    else:  # along y: the cell turned a quarter, its second side along the pull
        pattern = k.pattern(ny, nx, pull="y")
        size = pattern.width, pattern.length
    assert size == pytest.approx((x, y), abs=0.02)
    lo, hi = pattern.band
    assert (lo, hi) == pytest.approx((12.0, pattern.length - 12.0))
    for hole in pattern.holes:
        pts = hole.points
        assert pts[:, 0].min() >= lo - 1e-9 and pts[:, 0].max() <= hi + 1e-9
        assert pts[:, 1].min() >= -1e-9 and pts[:, 1].max() <= pattern.width + 1e-9
        assert _area(pts) > 0.0
    total = sum(_area(h.points) for h in pattern.holes)
    assert total == pytest.approx((hi - lo) * pattern.width * k.porosity, rel=2e-3)


def test_cut_files_and_checks(tmp_path):
    """A finite sheet, checked (no fault but the small pieces that the snub tilings cut
    loose at the free edges), written as SVG and DXF."""
    from morphogen.kirigami import write_dxf, write_svg
    from morphogen.kirigami.checks import check

    pattern = prototype("3.6.3.6").pattern(2, 2)
    report = check(pattern, min_width=0.5)
    assert report.valid, report.issues
    svg = write_svg(pattern, tmp_path / "kagome.svg").read_text()
    assert svg.count('class="hole"') == len(pattern.holes)
    assert "3.6.3.6 kirigami" in svg
    assert write_dxf(pattern, tmp_path / "kagome.dxf").stat().st_size > 1000
    report = check(prototype("3.3.4.3.4").pattern(2, 2), min_width=0.5)
    assert {issue.kind for issue in report.issues} == {"loose"}
    with pytest.raises(ValueError, match="pull"):
        prototype("4.4.4.4").pattern(pull="z")


def test_the_model():
    """The model: the cell of the tiling less the slots, a prism along its axis; the
    theory in closed form, the voxels finding the exact fraction; the errors."""
    model = ArchimedeanKirigami(tiling="3^4.6", edge=17.0, ligament=1.0, neck=2.55)
    k = model.sheet
    theory = model.theory()
    assert theory["period_1"] == pytest.approx(17.0 * math.sqrt(7.0))
    assert theory["period_2"] == pytest.approx(17.0 * math.sqrt(21.0))
    assert theory["alpha_deg"] == pytest.approx(math.degrees(math.asin(2.0 / 17.0)))
    assert theory["volume_fraction"] == pytest.approx(1.0 - k.porosity)
    assert theory["slit_length_3"] == pytest.approx(min(k.slit_lengths[3]))
    assert theory["slit_length_6"] == pytest.approx(min(k.slit_lengths[6]))
    assert theory["feasible"] == 1.0 and theory["min_wall"] == pytest.approx(1.0)
    domain = model.cell_domain(1, thickness=1.0)
    s = model.generate(domain, seed=0)
    assert model.expected_count(domain) == pytest.approx(1.0)
    assert s.metadata["summary"]["porosity"] == pytest.approx(k.porosity)
    fraction = s.voxelize(voxel_size=0.25, supersampling=2).data.mean()
    assert fraction == pytest.approx(theory["volume_fraction"], abs=0.01)
    across = ArchimedeanKirigami(tiling="4.4.4.4", axis=0)
    assert across.cell_domain(1).lengths[1:] == pytest.approx(across.sheet.period)
    back = mg.models.Microstructure.from_dict(s.to_dict())
    grid = domain.grid(shape=(45, 78, 1))
    assert np.array_equal(back.voxelize(grid=grid).data, s.voxelize(grid=grid).data)
    with pytest.raises(ValueError, match="neck"):
        ArchimedeanKirigami(tiling="4.4.4.4", neck=20.0)
    with pytest.raises(ValueError, match="tiling"):
        ArchimedeanKirigami(tiling="5.5.5")
    with pytest.raises(ValueError, match="axis"):
        ArchimedeanKirigami(axis=3)


def test_plane_stress_through_plane_strain():
    """The material whose plane strain is the plane stress of (E, nu)."""
    m = plane_stress_material(4.415, 0.49)
    e, nu = m.young, m.poisson
    # the modulus and Poisson's ratio of the plane in plane strain: E' / (1 - nu'^2), nu' /
    # (1 - nu'), those of the plane in plane stress: E, nu
    assert e / (1.0 - nu**2) == pytest.approx(4.415)
    assert nu / (1.0 - nu) == pytest.approx(0.49)


def _fe(sheet, **kw):
    from morphogen.mesh.conforming import has_mmg

    if not has_mmg():
        pytest.skip("needs the mmg2d mesher")
    return effective_properties(sheet, young=4.415, poisson=0.49, **kw)


def test_finite_elements_square_and_hexagonal():
    """The prototypes of Table 1 (EVA, E = 4.415 MPa, nu = 0.49) by finite elements: the
    square tiling of Poisson's ratio 0 (the paper: 0 at any slenderness), its stiffness
    with the symmetry of a quarter turn (C11 = C22, C16 = -C26); the honeycomb almost -1
    (the paper: -0.95 for the prototype, -0.998 at high slenderness), isotropic; the
    meshes of the solid fraction of the exact porosity."""
    r = _fe(prototype("4.4.4.4"), size=0.5)
    c = r["C"]
    assert abs(r["nu_xy"]) < 0.01 and r["E_x"] == pytest.approx(r["E_y"], rel=1e-3)
    assert c[0, 0] == pytest.approx(c[1, 1], rel=1e-3)
    assert c[0, 2] == pytest.approx(-c[1, 2], rel=1e-2) and abs(c[0, 2]) > c[0, 0]
    assert r["solid_fraction"] == pytest.approx(1.0 - prototype("4.4.4.4").porosity, abs=2e-3)
    k = prototype("6.6.6")
    r = _fe(k, size=0.5)
    c = r["C"]
    assert r["nu_xy"] == pytest.approx(FIGURE_4["6.6.6"], abs=0.015)
    assert r["nu_yx"] == pytest.approx(r["nu_xy"], abs=1e-3)
    assert c[2, 2] == pytest.approx(0.5 * (c[0, 0] - c[0, 1]), rel=0.01)
    assert abs(c[0, 2]) < 1e-2 * c[0, 0] and abs(c[1, 2]) < 1e-2 * c[0, 0]
    assert r["E_x"] == pytest.approx(2.2e-3, rel=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("name", [n for n in TILINGS if n not in ("4.4.4.4", "6.6.6")])
def test_finite_elements_of_the_prototypes(name):
    """The other prototypes of Table 1: their Poisson's ratios within 0.015 of those that
    the paper simulated (Fig. 4, read from the figure), a little above its limits at high
    slenderness (Fig. 5: -0.33, -0.38, -0.15 and -0.13, -0.23, -0.51, -0.37, -0.997,
    -0.997, -0.999), their ligaments 5 to 13 times as long as they are wide; isotropic in
    the plane but for the elongated triangular tiling."""
    nu = FIGURE_4[name]
    r = _fe(prototype(name))
    assert r["nu_xy"] == pytest.approx(nu, abs=0.015)
    if name != "3.3.3.4.4":
        c = r["C"]
        assert r["nu_yx"] == pytest.approx(r["nu_xy"], abs=2e-3)
        assert c[0, 0] == pytest.approx(c[1, 1], rel=5e-3)


@pytest.mark.slow
@pytest.mark.parametrize(("d", "p"), list(FIGURE_S10))
def test_finite_elements_of_six_designs(d, p):
    """Six designs of the rhombitrihexagonal tiling, from both edges of its feasibility
    domain (the paper's Supporting Information, Fig. S10, l = 16.5): feasible, their
    Poisson's ratios within 0.025 of those the paper simulated (-0.63 against -0.61 for
    the most auxetic, d = 0.5 and p = 5.2, its slenderness 4.4)."""
    k = ArchimedeanSheet("3.4.6.4", 16.5, 1.0, d, p, -1)
    assert k.feasible
    r = _fe(k)
    assert r["nu_xy"] == pytest.approx(FIGURE_S10[(d, p)], abs=0.025)
