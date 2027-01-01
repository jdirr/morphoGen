"""The random tessellations of Jeulin (2021, ch. 7 and 8) beyond Voronoi, Laguerre and Poisson
planes: STIT tessellations against the mean values of Nagel & Weiss (2008) and the closed
forms they share with Poisson planes, Cauwe tessellations against Theorem 7.5 and the law
of their chords, and the zones of influence of other distances against Theorems 7.1 and
7.2."""

import math

import numpy as np
import pytest
from scipy import ndimage

import morphogen as mg
from morphogen.distributions import Constant, Uniform
from morphogen.domain import Grid
from morphogen.models.cauwe import CauweTessellation
from morphogen.models.geodesic import GeodesicVoronoi, flower_probability, zones
from morphogen.models.poisson_mosaic import expected_cells
from morphogen.models.stit import Cell, StitTessellation, mean_values, planar_mean_values
from morphogen.models.superposition import SuperposedTessellation, voronoi_same_cell
from morphogen.orientations import Planar


def inner(points, lower, upper, margin):
    return np.all((points > lower + margin) & (points < upper - margin), axis=-1)


# -- STIT -------------------------------------------------------------------------------


def test_cells_are_cut_exactly():
    """A box cut by planes: the volumes of its pieces add up to its own, their mean width is
    that of their widths over random directions, the edges of a polyhedron are E = V + F - 2."""
    rng = np.random.default_rng(0)
    pieces = [Cell.box([0, 0, 0], [1, 2, 3])]
    for k in range(12):
        cell = pieces.pop(int(rng.integers(len(pieces))))
        u = rng.standard_normal(3)
        u /= np.linalg.norm(u)
        proj = cell.vertices @ u
        r = rng.uniform(proj.min(), proj.max())
        pieces += [cell.clip(u, r, k), cell.clip(-u, -r, k)]
    assert sum(c.volume_area()[0] for c in pieces) == pytest.approx(6.0, rel=1e-12)
    g = rng.standard_normal((200_000, 3))
    g /= np.linalg.norm(g, axis=1)[:, None]
    for c in pieces:
        assert c.mean_width() == pytest.approx(c.widths(g).mean(), rel=0.01)
        pairs, _ = c.edges()
        assert len(pairs) == len(c.vertices) + len(c.offsets) - 2
    assert Cell.box([0, 0, 0], [1, 1, 1]).mean_width() == pytest.approx(1.5)


def test_mean_values_of_nagel_and_weiss():
    """The mean values of 2008 for the isotropic STIT: the cells of Poisson planes (``N3 =
    π S^3 / 48``, ``V3 = 48 / π S^3``, ``B3 = 3 / S``), six nodes and seven faces per cell,
    and Mecke's relations ``N0 - N1 + N2 - N3 = 0``, ``N0 N01 = 2 N1``."""
    s = 2.0
    nw = mean_values(s)
    assert nw["N3"] == pytest.approx(math.pi * s**3 / 48)
    assert nw["V3"] * nw["N3"] == pytest.approx(1.0)
    assert nw["B3"] == pytest.approx(3.0 / s)
    assert (nw["N0"] / nw["N3"], nw["N2"] / nw["N3"]) == pytest.approx((6.0, 7.0))
    assert nw["N0"] - nw["N1"] + nw["N2"] - nw["N3"] == pytest.approx(0.0, abs=1e-12)
    assert nw["N0"] * nw["N01"] == pytest.approx(2.0 * nw["N1"])
    assert nw["L_V"] == pytest.approx(math.pi * s * s / 4)  # twice that of Poisson planes
    flat = planar_mean_values(1.5)
    assert flat["N0"] == pytest.approx(2.0 * flat["N2"]) and flat["N20"] == 6.0
    # the edges make the length (the corrigendum of 2015: U1 is 2/3 of that of Poisson lines)
    assert flat["N1"] * flat["U1"] == pytest.approx(1.5)
    assert flat["U1"] == pytest.approx(2.0 / 3.0 / (1.5 * 2.0 / math.pi))
    assert flat["N0"] - flat["N1"] + flat["N2"] == pytest.approx(0.0, abs=1e-12)
    model = StitTessellation(surface_density=s)
    theory = model.theory()
    assert theory["intensity"] == pytest.approx(nw["N3"])
    assert theory["node_intensity"] == pytest.approx(nw["N0"])
    assert theory["mean_cell_contacts"] == 14.0 and theory["mean_faces"] == 6.0
    assert theory["edge_density"] == pytest.approx(2.0 * 0.5 * s * s * math.pi / 4.0)


def test_stit_shares_its_cells_and_lines_with_poisson_planes():
    """Typical cells (those whose centroid lies away from the faces of the box): 6 faces, 12
    edges and 8 vertices, as Poisson polyhedra (their sizes, of a heavy tail, need a larger
    box: the slow test); two points ``h`` apart lie in one cell with the probability
    ``exp(-S h / 2)`` (the realizations of a STIT vary much: forty small boxes)."""
    s, length, margin = 2.0, 10.0, 2.0
    model = StitTessellation(surface_density=s)
    domain = mg.Domain((length,) * 3, periodic=False)
    stats = {k: [] for k in ("faces", "edges", "vertices")}
    for seed in range(4):
        micro = model.generate(domain, seed=seed)
        cs = micro.cell_statistics()
        centre = np.array([c.vertices.mean(axis=0) for c in micro.cells])
        keep = cs["inside"] & inner(centre, 0.0, length, margin)
        for k in stats:
            stats[k].append(cs[k][keep])
    stats = {k: np.concatenate(v) for k, v in stats.items()}
    assert len(stats["faces"]) > 300
    assert stats["faces"].mean() == pytest.approx(6.0, abs=0.25)
    assert stats["edges"].mean() == pytest.approx(12.0, abs=0.5)
    assert stats["vertices"].mean() == pytest.approx(8.0, abs=0.35)
    rng = np.random.default_rng(1)
    h = np.array([0.3, 0.8, 1.5])
    same = np.zeros(len(h))
    small = mg.Domain((6.0, 6.0, 6.0), periodic=False)
    for seed in range(40):
        micro = model.generate(small, seed=500 + seed)
        x = rng.uniform(1.5, 4.5, (1500, 3))
        u = rng.standard_normal((1500, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        cells = micro.cells_at(x)
        for i, d in enumerate(h):
            same[i] += np.mean(cells == micro.cells_at(x + d * u)) / 40
    np.testing.assert_allclose(same, np.exp(-0.5 * s * h), atol=0.03)
    np.testing.assert_allclose(model.covariance(h), 0.25 + 0.25 * np.exp(-0.5 * s * h))


def test_stit_mosaic_and_walls():
    """The phases of the cells in their proportions, walls of thickness ``t`` along the faces
    leaving ``exp(-S t)`` free (a ball of radius ``t/2`` in one cell), the same realization
    for the same seed, and no periodic box."""
    model = StitTessellation(surface_density=1.5, phase_fractions=(0.3, 0.7),
                             boundary_thickness=0.2)  # fmt: skip
    domain = mg.Domain((12.0, 12.0, 12.0), periodic=False)
    free, phase1 = [], []
    for seed in range(3):
        image = model.generate(domain, seed=seed).voxelize(shape=96).data
        free.append(np.mean(image != 2))
        phase1.append(np.mean(image == 1) / np.mean(image != 2))
    assert np.mean(free) == pytest.approx(math.exp(-1.5 * 0.2), abs=0.02)
    assert np.mean(phase1) == pytest.approx(0.7, abs=0.12)
    theory = model.theory(domain)
    assert theory["volume_fraction_2"] == pytest.approx(1.0 - math.exp(-0.3))
    with pytest.raises(ValueError, match="periodic"):
        model.generate(mg.Domain.cube(4.0, periodic=True), seed=0)
    with pytest.raises(NotImplementedError, match="walls"):
        model.covariance([0.5])


def test_stit_cells_of_a_box_on_average():
    """The mean number of cells of a box is that of Poisson planes of the same surface
    density (their typical cells are the same)."""
    model = StitTessellation(surface_density=2.0)
    domain = mg.Domain((5.0, 5.0, 5.0), periodic=False)
    counts = [model.generate(domain, seed=s).n_cells for s in range(60)]
    expected = expected_cells(domain.lengths, 2.0)
    assert model.expected_count(domain) == pytest.approx(expected)
    assert np.mean(counts) == pytest.approx(expected, rel=4.0 * np.std(counts)
                                            / math.sqrt(len(counts)) / expected)  # fmt: skip


@pytest.mark.slow
def test_stit_against_nagel_and_weiss():
    """The arrangement of the cells (Nagel & Weiss 2008), counted in the middle of boxes
    (cells by their centroids, nodes and faces by their positions): per cell, 6 nodes (the
    vertices of the cells and the crossings of the traces of the two sides of a face), 7
    faces of the tessellation, so 14 neighbours, and 24 incidences of nodes on its
    boundary; the faces' area per unit volume ``S`` and their mean area ``6 / (7 S^2
    ζ3)``; the mean width of the typical cell, that of Poisson polyhedra, ``3 / S``."""
    s, length, margin = 2.0, 12.0, 2.5
    model = StitTessellation(surface_density=s)
    domain = mg.Domain((length,) * 3, periodic=False)
    cells = nodes = faces = incident = 0
    area = 0.0
    widths = []
    for seed in range(3):
        micro = model.generate(domain, seed=300 + seed)
        cs = micro.cell_statistics()
        centre = np.array([c.vertices.mean(axis=0) for c in micro.cells])
        middle = inner(centre, 0.0, length, margin)
        cells += int(middle.sum())
        widths.append(cs["mean_width"][cs["inside"] & middle])
        points, pairs = micro.incidences()
        held = inner(points, 0.0, length, margin)
        nodes += int(held.sum())
        incident += int(held[pairs[:, 1]].sum())
        con = micro.contacts()
        here = inner(con["centroid"], 0.0, length, margin)
        faces += int(here.sum())
        area += float(con["area"][here].sum())
    volume = 3 * (length - 2 * margin) ** 3
    nw = mean_values(s)
    assert nodes / cells == pytest.approx(6.0, rel=0.06)
    assert faces / cells == pytest.approx(7.0, rel=0.06)
    assert 2.0 * faces / cells == pytest.approx(nw["N32"], rel=0.06)
    assert incident / cells == pytest.approx(nw["N30"], rel=0.06)
    assert incident / nodes == pytest.approx(nw["N03"], rel=0.04)
    assert area / volume == pytest.approx(s, rel=0.08)
    assert area / faces == pytest.approx(nw["A2"], rel=0.1)
    assert np.concatenate(widths).mean() == pytest.approx(nw["B3"], rel=0.1)


def test_planar_stit_has_six_neighbours():
    """With normals in a plane, the prisms of a planar STIT: a cell has 6 neighbours on
    average (4 for Poisson lines), its 4 corners and two T-shaped nodes of its neighbours."""
    model = StitTessellation(surface_density=2.0, normals=Planar((0.0, 0.0, 1.0)))
    length = 18.0
    domain = mg.Domain((length, length, 1.0), periodic=False)
    neighbours = []
    for seed in range(3):
        micro = model.generate(domain, seed=seed)
        con = micro.contacts()
        per = np.bincount(np.concatenate([con["a"], con["b"]]), minlength=micro.n_cells)
        side = np.array([np.any(np.isin(c.ids, [-1, -2, -4, -5])) for c in micro.cells])
        centre = np.array([c.vertices.mean(axis=0) for c in micro.cells])[:, :2]
        neighbours.append(per[~side & inner(centre, 0.0, length, 3.0)])
    assert np.concatenate(neighbours).mean() == pytest.approx(6.0, abs=0.3)
    theory = model.theory(domain)
    assert theory["planar_mean_cell_contacts"] == 6.0
    assert theory["planar_cell_intensity"] == pytest.approx(4.0 / math.pi, rel=5e-3)


def test_stit_of_the_axes_makes_boxes():
    """Planes normal to the axes: the cells are boxes, divided along each axis at the rate
    of its share."""
    model = StitTessellation(surface_density=1.0, axes=(1.0, 1.0, 1.0))
    micro = model.generate(mg.Domain((6.0, 6.0, 6.0), periodic=False), seed=2)
    for cell in micro.cells:
        assert len(cell.vertices) == 8 and len(cell.offsets) == 6
        assert np.all(np.isin(np.abs(cell.normals), [0.0, 1.0]))
    assert micro.n_cells > 10


# -- Cauwe ------------------------------------------------------------------------------


def test_cauwe_reduces_to_poisson_planes():
    """Without doublets, or with doublets of a vanishing spacing, the capacity is that of
    Poisson planes of the density of the events, ``exp(-λ h)``."""
    h = np.array([0.1, 0.5, 1.0, 3.0])
    single = CauweTessellation(surface_density=1.6, doublets=0.0)
    np.testing.assert_allclose(single.cell_capacity(h), np.exp(-0.8 * h), rtol=1e-9)
    thin = CauweTessellation(surface_density=1.6, spacing=Constant(1e-9))
    np.testing.assert_allclose(thin.cell_capacity(h), np.exp(-0.4 * h), rtol=1e-6)
    # far apart: each doublet counts twice, as two independent planes
    wide = CauweTessellation(surface_density=1.6, spacing=Constant(1e6))
    np.testing.assert_allclose(wide.cell_capacity(h), np.exp(-0.8 * h), rtol=1e-6)


def test_cauwe_spacing_along_lines():
    """The law of the spacing of a doublet along a line (Eq. 7.36): for a constant spacing
    ``H``, ``1 - (H / h)^2`` beyond ``H``; and its inversion ``F_3(h) = (h^2 F_1(h))' /
    2h`` (Eq. 7.39) gives back the law in space."""
    model = CauweTessellation(surface_density=1.0, spacing=Constant(0.5))
    h = np.array([0.6, 1.0, 2.0])
    np.testing.assert_allclose(model.spacing_on_lines(h), 1.0 - (0.5 / h) ** 2, atol=2e-3)
    uniform = CauweTessellation(surface_density=1.0, spacing=Uniform(0.0, 1.0))
    x = np.linspace(0.05, 1.5, 400)
    f1 = uniform.spacing_on_lines(x)
    f3 = np.gradient(x * x * f1, x) / (2.0 * x)
    np.testing.assert_allclose(f3[5:-5], np.clip(x, 0, 1)[5:-5], atol=0.02)


def test_cauwe_capacity_chords_and_cells():
    """Theorem 7.5 on segments (two points in one cell), the generating function of the
    number of cells a segment meets (one plus the single planes and twice the doublets it
    crosses, compound Poisson: the lineal path functions of the phases), the survival of
    the chords of the cells and their mean ``1 / λ``, against the planes of realizations;
    the cells of a box on average as many as Poisson planes give."""
    model = CauweTessellation(surface_density=1.5, spacing=Uniform(0.0, 0.8),
                              phase_fractions=(0.6, 0.4))  # fmt: skip
    length = 12.0
    domain = mg.Domain((length,) * 3, periodic=False)
    rng = np.random.default_rng(7)
    h = np.array([0.3, 1.0, 2.0])
    same = np.zeros(len(h))
    path = np.zeros(len(h))  # E[q^N]: the segment in the other phases
    counts = []
    lengths = np.array([0.1, 0.4, 1.0, 2.0])
    longer, started, crossings = np.zeros(4), np.zeros(4), 0
    reps = 80
    for seed in range(reps):
        micro = model.generate(domain, seed=1000 + seed)
        counts.append(micro.cell_count())
        planes = micro.planes
        x = rng.uniform(3.0, length - 3.0, (2000, 3))
        u = rng.standard_normal((2000, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        start = x @ planes.normals.T - planes.offsets
        for i, d in enumerate(h):
            end = (x + d * u) @ planes.normals.T - planes.offsets
            cells = 1 + np.count_nonzero((start > 0) != (end > 0), axis=1)
            same[i] += np.mean(cells == 1) / reps
            path[i] += np.mean(0.6**cells) / reps
        for _ in range(12):  # lines through the middle, within the planes drawn (|t| < 9)
            x0 = rng.uniform(4.0, length - 4.0, 3)
            v = rng.standard_normal(3)
            v /= np.linalg.norm(v)
            c = planes.normals @ v
            t = np.sort((planes.offsets - planes.normals @ x0)[np.abs(c) > 1e-12]
                        / c[np.abs(c) > 1e-12])  # fmt: skip
            t = t[(t > -9.0) & (t < 9.0)]
            crossings += len(t)
            gaps = np.diff(t)
            for k, ell in enumerate(lengths):  # the chords starting where the next fits
                start = t[:-1] < 9.0 - ell
                longer[k] += np.count_nonzero(gaps[start] > ell)
                started[k] += np.count_nonzero(start)
    np.testing.assert_allclose(same, model.cell_capacity(h), atol=0.03)
    np.testing.assert_allclose(1.0 - path, model.choquet_capacity("segment", h), atol=0.02)
    np.testing.assert_allclose(longer / started, model.chord_survival(lengths), atol=0.03)
    assert crossings / (reps * 12 * 18.0) == pytest.approx(0.75, rel=0.06)
    assert np.mean(counts) == pytest.approx(model.expected_count(domain), rel=0.3)
    # the slabs between the planes of a doublet: more short chords than Poisson planes
    assert model.chord_survival(0.2) < math.exp(-0.75 * 0.2)


def test_cauwe_walls_and_theory():
    """The walls along the planes leave ``exp(-γ_e (t + p E min(H, t)))`` free; the theory
    keeps the cells of Poisson planes of the same surface density."""
    model = CauweTessellation(surface_density=1.2, spacing=Constant(0.1), doublets=0.5,
                              boundary_thickness=0.3)  # fmt: skip
    domain = mg.Domain((10.0, 10.0, 10.0), periodic=False)
    free = np.mean([np.mean(model.generate(domain, seed=s).voxelize(shape=80).data != 2)
                    for s in range(6)])  # fmt: skip
    ge = 1.2 / 1.5
    expected = math.exp(-ge * (0.3 + 0.5 * 0.1))
    assert free == pytest.approx(expected, abs=0.03)
    theory = model.theory(domain)
    assert theory["volume_fraction_2"] == pytest.approx(1.0 - expected, rel=1e-4)
    poisson = mg.models.PoissonMosaic(surface_density=1.2).theory(domain)
    assert theory["intensity"] == pytest.approx(poisson["intensity"])
    assert theory["mean_faces"] == 6.0 and theory["event_surface_density"] == pytest.approx(ge)


# -- zones of influence -----------------------------------------------------------------


@pytest.mark.parametrize("relief", [0.0, 3.0])
def test_theorem_7_2_on_the_lattice(relief):
    """Given a medium (a random speed of growth; a Gaussian relief), two voxels lie in the
    zone of one germ with the probability of the geodesic flowers of Theorem 7.2."""
    rng = np.random.default_rng(3)
    shape = (40, 40, 1)
    g = ndimage.gaussian_filter(rng.standard_normal(shape[:2]), 3.0)[:, :, None]
    cost = np.exp(0.8 * g / g.std())
    field = ndimage.gaussian_filter(rng.standard_normal(shape[:2]), 2.0)[:, :, None]
    field /= field.std()
    theta = 0.006
    q = -math.expm1(-theta)
    a, b = (15, 15, 0), (21, 19, 0)
    p = flower_probability(cost, a, b, theta, field=field, relief=relief)
    n, same = 2500, 0
    for _ in range(n):
        germs = np.argwhere(rng.random(shape) < q)
        labels, _ = zones(cost, germs, field=field, relief=relief)
        same += int(labels[a] == labels[b])
    assert same / n == pytest.approx(p, abs=4.0 * math.sqrt(p * (1 - p) / n))


def test_theorem_7_1_for_the_maximum_norm():
    """The cells of the maximum norm in the plane (squares as balls): two points ``h``
    apart along x lie in one cell with the probability ``θ ∫ exp(-θ |F(K, y)|) dy``, the
    flowers unions of squares."""
    theta, h = 1.0, 0.6
    model = GeodesicVoronoi(intensity=theta, metric="lp", p=math.inf, dimension=2,
                            cell_size=0.05)  # fmt: skip
    domain = mg.Domain((30.0, 30.0, 0.05), periodic=True)
    same = []
    for seed in range(3):
        micro = model.generate(domain, seed=seed)
        labels = micro.cell_labels[:, :, 0]
        shift = round(h / 0.05)
        same.append(np.mean(labels[:-shift:7, ::7] == labels[shift::7, ::7]))
    x = np.linspace(-4.0, 4.6, 431)
    y = np.linspace(-4.3, 4.3, 431)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    r1 = np.maximum(np.abs(xx), np.abs(yy))
    r2 = np.maximum(np.abs(xx - h), np.abs(yy))
    ox = np.clip(np.minimum(r1, h + r2) - np.maximum(-r1, h - r2), 0.0, None)
    oy = np.clip(np.minimum(r1, r2) - np.maximum(-r1, -r2), 0.0, None)
    union = 4.0 * r1**2 + 4.0 * r2**2 - ox * oy
    p = theta * np.trapezoid(np.trapezoid(np.exp(-theta * union), y, axis=1), x)
    assert np.mean(same) == pytest.approx(p, abs=0.02)


def test_one_speed_gives_the_voronoi_cells():
    """In a medium of one speed, the zones of the lattice are the Voronoi cells of the germs
    but at their boundaries; every germ has its cell, of mean volume ``1 / θ``."""
    domain = mg.Domain((6.0, 6.0, 6.0), periodic=True)
    model = GeodesicVoronoi(n_cells=30, metric="speed", cell_size=0.15)
    micro = model.generate(domain, seed=4)
    euclidean = GeodesicVoronoi(n_cells=30, metric="lp", p=2.0, cell_size=0.15)
    exact = euclidean.generate(domain, seed=4)
    assert np.mean(micro.cell_labels == exact.cell_labels) > 0.9
    assert len(np.unique(micro.cell_labels)) == 30
    assert model.theory(domain)["mean_cell_volume"] == pytest.approx(216.0 / 30)


def test_johnson_mehl_delays():
    """Germs born late in the grain of another are not born; for the L^p metrics the cell
    of a point is that of the least distance plus delay among all the germs."""
    domain = mg.Domain((5.0, 5.0, 5.0), periodic=True)
    late = GeodesicVoronoi(n_cells=60, metric="speed", delay=2.0, cell_size=0.2)
    micro = late.generate(domain, seed=1)
    assert len(np.unique(micro.cell_labels)) < 60
    model = GeodesicVoronoi(n_cells=40, metric="lp", p=1.5, delay=1.0, cell_size=0.25)
    rng = np.random.default_rng(5)
    germs = rng.random((40, 3)) * 5.0
    delays = rng.uniform(0.0, 1.0, 40)
    grid = Grid(domain, (20, 20, 20))
    labels = model._lp_labels(germs, delays, grid, periodic=True)
    pts = grid.center_points()
    d = np.abs(pts[:, None, :] - germs[None, :, :])
    d = np.minimum(d, 5.0 - d)
    brute = np.argmin(np.sum(d**1.5, axis=2) ** (1 / 1.5) + delays[None, :], axis=1)
    assert np.array_equal(labels.reshape(-1), brute)


def test_geodesic_errors():
    with pytest.raises(ValueError, match="metric"):
        GeodesicVoronoi(n_cells=5, metric="taxi")
    with pytest.raises(ValueError, match="medium"):
        GeodesicVoronoi(n_cells=5, metric="lp", medium=mg.models.Voronoi(n_cells=3))
    with pytest.raises(ValueError, match="speeds"):
        GeodesicVoronoi(
            n_cells=5, medium=mg.models.Voronoi(n_cells=3, phase_fractions=(0.5, 0.5)),
            speeds=(1.0,), cell_size=0.5,
        ).generate(mg.Domain.cube(3.0, periodic=True), seed=0)  # fmt: skip


# -- superpositions ---------------------------------------------------------------------


def test_theorem_7_1_for_poisson_voronoi_cells():
    """Two points ``h`` apart lie in one Poisson–Voronoi cell with the probability of
    Gilbert's flowers, ``θ ∫ exp(-θ |B(x_1, r_1) ∪ B(x_2, r_2)|) dy``; 1 at ``h = 0``."""
    domain = mg.Domain((10.0, 10.0, 10.0), periodic=True)
    model = mg.models.Voronoi(intensity=1.0)
    rng = np.random.default_rng(0)
    h = np.array([0.3, 0.7, 1.2])
    same = np.zeros(len(h))
    for seed in range(6):
        cells = model.generate(domain, seed=seed)
        x = rng.uniform(0.0, 10.0, (15000, 3))
        u = rng.standard_normal((15000, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        c0 = cells.cell_of(x)
        for i, d in enumerate(h):
            same[i] += np.mean(c0 == cells.cell_of(domain.wrap(x + d * u))) / 6
    np.testing.assert_allclose(same, voronoi_same_cell(h, 1.0), atol=0.01)
    assert voronoi_same_cell([0.0], 2.0)[0] == pytest.approx(1.0, abs=1e-6)
    assert voronoi_same_cell([0.0], 2.0, 2)[0] == pytest.approx(1.0, abs=1e-6)


def test_superposed_tessellations():
    """Two STITs superposed: two points lie in one class with the probability ``exp(-(S1 +
    S2) h / 2)`` (Remark 7.1: the cells of Poisson planes of the summed densities); a STIT
    on Voronoi cells: the product of the probabilities of the components."""
    rng = np.random.default_rng(2)
    h = np.array([0.3, 0.8, 1.5])
    domain = mg.Domain((6.0, 6.0, 6.0), periodic=False)
    stits = SuperposedTessellation(components=(StitTessellation(surface_density=1.0),
                                               StitTessellation(surface_density=0.6)))  # fmt: skip
    mixed = SuperposedTessellation(components=(StitTessellation(surface_density=1.0),
                                               mg.models.Voronoi(intensity=0.5)))  # fmt: skip
    for model in (stits, mixed):
        same = np.zeros(len(h))
        for seed in range(80):  # the realizations of STITs vary much
            micro = model.generate(domain, seed=seed)
            x = rng.uniform(1.5, 4.5, (600, 3))
            u = rng.standard_normal((600, 3))
            u /= np.linalg.norm(u, axis=1)[:, None]
            keys = micro.class_keys(x)
            for i, d in enumerate(h):
                same[i] += np.mean(keys == micro.class_keys(x + d * u)) / 80
        np.testing.assert_allclose(same, model.same_class(h), atol=0.03)
    np.testing.assert_allclose(stits.same_class(h), np.exp(-0.8 * h))
    theory = stits.theory()
    assert theory["intensity"] == pytest.approx(math.pi * 1.6**3 / 48.0)
    assert theory["surface_density"] == pytest.approx(1.6)
    assert "intensity" not in mixed.theory(domain)
    spheres = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.2)
    with pytest.raises(ValueError, match="tessellations"):
        SuperposedTessellation(components=(spheres,))


def test_the_cells_of_a_superposition_are_counted():
    """The labels of a superposition are numbers of 31 bits: its cells are measured as those of
    the same image numbered from 0 (voxels outside every cell, below 0, included)."""
    model = SuperposedTessellation(components=(StitTessellation(surface_density=1.0),
                                               StitTessellation(surface_density=0.6)))  # fmt: skip
    labels = model.generate(mg.Domain((6.0, 6.0, 6.0), periodic=False), seed=0).labels((16,) * 3)
    labels.data[:2] = -1
    numbers = sorted(set(labels.data.ravel().tolist()) - {-1})
    assert numbers[-1] > 10**8
    few = labels.with_data(np.searchsorted([-1, *numbers], labels.data) - 1)
    measured = mg.analysis.measure(labels, ["cells"], labels=labels)
    assert measured["n_cells_present"] == len(numbers)
    assert measured["mean_cell_volume"] == pytest.approx(6.0**3 * 14 / 16 / len(numbers))
    assert measured == mg.analysis.measure(few, ["cells"], labels=few)
