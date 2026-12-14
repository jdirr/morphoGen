"""STITs started from the cells of a Poisson-Voronoi tessellation or of a dead leaves model
(Jeulin 2021, Remark 7.2), the boundary rule of León et al. (2020) and the edge-corrected
means of their cells, the more isotropic stencil of the geodesic distances and the Laguerre
zones of a geodesic metric (§7.4.2, §7.5)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.models import model_from_config
from morphogen.models.base import Microstructure
from morphogen.models.geodesic import power_zones, zones
from morphogen.models.stit import edge_corrected_mean, simulate


def _stit(**kw):
    return model_from_config({"type": "stit_tessellation", "surface_density": 0.5, **kw})


INITIALS = {"voronoi": {"initial_intensity": 0.3}, "dead_leaves": {"initial_radius": 1.2}}


@pytest.mark.parametrize("initial", sorted(INITIALS))
def test_stit_of_cells_labels_and_round_trip(initial):
    model = _stit(initial=initial, **INITIALS[initial])
    dom = mg.Domain.cube(5.0, periodic=False)
    micro = model.generate(dom, seed=4)
    assert micro.kind == "stit_of_cells"
    assert micro.n_cells > micro.n_classes > 1
    grid = mg.Grid(dom, (14, 14, 14))
    pts = grid.center_points()
    labels = np.asarray(micro.labels(grid=grid).data).reshape(-1)
    cells = micro.cells_at(pts)
    pairs = np.unique(np.column_stack([labels, cells]), axis=0)
    assert len(pairs) == len(np.unique(labels)) == len(np.unique(cells))  # one partition
    classes = micro.classes_at(pts)  # the cells of the STIT divide the classes
    assert len(np.unique(np.column_stack([cells, classes]), axis=0)) == len(np.unique(cells))
    again = Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(again.cells_at(pts), cells)
    assert np.array_equal(again.phases_at(pts), micro.phases_at(pts))
    assert model.theory(dom)["volume_fraction"] == pytest.approx(0.5)


@pytest.mark.slow
@pytest.mark.parametrize("initial", sorted(INITIALS))
def test_stit_of_cells_one_cell_probability(initial):
    """P(x, x + h in one cell) = P_0(h) exp(-γ h / 2): P_0 that of the initial classes
    (Gilbert's Voronoi formula, r / (2 - r) for the dead leaves)."""
    model = _stit(initial=initial, **INITIALS[initial])
    dom = mg.Domain.cube(8.0, periodic=False)
    rng = np.random.default_rng(1)
    same = {0.5: [], 1.0: []}
    for seed in range(6):
        micro = model.generate(dom, seed=100 + seed)
        a = 2.0 + rng.random((4000, 3)) * 4.0  # both points inside the window
        u = rng.normal(size=(4000, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        ca = micro.cells_at(a)
        for h, out in same.items():
            out.append(np.mean(ca == micro.cells_at(a + h * u)))
    for h, out in same.items():
        assert np.mean(out) == pytest.approx(float(model.same_class(h, domain=dom)), abs=0.03)
    # the covariance of the mosaic: p^2 + p q P(h)
    c = float(model.covariance(1.0, domain=dom))
    assert c == pytest.approx(0.25 + 0.25 * float(model.same_class(1.0, domain=dom)))


def test_stit_of_voronoi_cell_intensity():
    """N_V = θ + γ E b + π γ^2 E S / 32 + π γ^3 / 48 (E b, E S of the Poisson-Voronoi cell)."""
    model = _stit(initial="voronoi", initial_intensity=1.0, surface_density=1.0)
    eb = 16.0 / 15.0 * (0.75) ** (1 / 3) * math.pi ** (5 / 3) * math.gamma(4 / 3) / 4.0
    es = (256.0 * math.pi / 3.0) ** (1 / 3) * math.gamma(5 / 3)
    nv = 1.0 + eb + math.pi * es / 32.0 + math.pi / 48.0
    assert model.cell_intensity(mg.Domain.cube(4.0)) == pytest.approx(nv, rel=1e-4)
    assert nv == pytest.approx(1.0 + 1.4580 + 0.57147 + math.pi / 48.0, rel=1e-4)


def test_stit_of_cells_validation():
    with pytest.raises(ValueError, match="initial_intensity"):
        _stit(initial="voronoi")
    with pytest.raises(ValueError, match="initial_radius"):
        _stit(initial="dead_leaves")
    with pytest.raises(ValueError, match="boundary_cells"):
        _stit(boundary_cells="keep")
    with pytest.raises(ValueError, match="boundary_cells"):
        _stit(initial="stit", initial_density=0.2, boundary_cells="frozen")


def test_leon_boundary_cells_keep_their_shapes():
    """León et al. (2020): after the initial STIT, only the cells that the faces of the window
    do not cut divide; the cells at the boundary are those of the initial STIT."""
    lower, upper = np.zeros(3), np.full(3, 6.0)
    born_at = {}
    for frozen in (True, False):
        rng = np.random.default_rng(2)
        _, _, children, leaves, born, _ = simulate(
            lower, upper, 1.5, rng, initial="stit", initial_density=0.8, division="gaussian",
            frozen_boundary=frozen, record=True,
        )  # fmt: skip
        nodes = np.flatnonzero(children[:, 0] < 0)
        touch = np.array([np.any((c.ids < 0) & (c.ids >= -6)) for c in leaves])
        assert touch.any() and (~touch).any()
        born_at[frozen] = born[nodes[touch]], born[nodes[~touch]]
    assert np.all(born_at[True][0] < 0.0)  # born in the initial STIT, never divided since
    assert np.any(born_at[True][1] >= 0.0)
    assert np.any(born_at[False][0] >= 0.0)
    model = _stit(initial="stit", initial_density=0.3, boundary_cells="keep",
                  division="gaussian")  # fmt: skip
    micro = model.generate(mg.Domain.cube(5.0, periodic=False), seed=3)
    assert micro.n_cells >= 2


def test_edge_corrected_mean():
    stats = {"weight": np.array([0.0, 1.0, 3.0]), "volume": np.array([10.0, 2.0, 6.0])}
    assert edge_corrected_mean(stats, "volume") == pytest.approx(5.0)
    with pytest.raises(ValueError):
        edge_corrected_mean({"weight": np.zeros(2), "volume": np.ones(2)}, "volume")


@pytest.mark.slow
def test_edge_corrected_means_of_the_stit_cells():
    """The Miles-Lantuéjoul weights ``1 / Π (a_i - w_i)`` of the cells inside a box: the mean
    numbers of faces and vertices of the typical cell, 6 and 8 (a Poisson polyhedron), which
    the plain means of the cells inside understate (the small cells fit more often)."""
    model = model_from_config({"type": "stit_tessellation", "surface_density": 4.0})
    dom = mg.Domain.cube(7.0, periodic=False)
    stats = [model.generate(dom, seed=s).cell_statistics() for s in range(3)]
    merged = {k: np.concatenate([s[k] for s in stats]) for k in stats[0]}
    assert edge_corrected_mean(merged, "faces") == pytest.approx(6.0, abs=0.08)
    assert edge_corrected_mean(merged, "vertices") == pytest.approx(8.0, abs=0.15)
    assert np.mean(merged["faces"][merged["inside"]]) < 5.85


def test_stencil_two_is_more_isotropic():
    """The lattice paths overstate the Euclidean distance by up to 8.2 % in a plane with the
    8 neighbours (12.8 % in space with the 26), by 2.8 % with the 16 (4.9 % with the 98)."""
    for shape, far, worst in (((101, 101, 1), 40.0, (0.083, 0.028)),
                              ((41, 41, 41), 15.0, (0.13, 0.05))):  # fmt: skip
        centre = tuple(n // 2 for n in shape)
        e = np.linalg.norm(np.indices(shape).reshape(3, -1).T - np.array(centre), axis=1)
        errors = []
        for stencil, bound in zip((1, 2), worst, strict=True):
            _, d = zones(np.ones(shape), [centre], stencil=stencil)
            r = d.reshape(-1)[e > far] / e[e > far] - 1.0
            assert r.min() > -1e-12 and r.max() < bound
            errors.append(r.max())
        assert errors[1] < 0.5 * errors[0]
    with pytest.raises(ValueError, match="stencil"):
        zones(np.ones((4, 4, 4)), [(1, 1, 1)], stencil=3)


@pytest.mark.parametrize("stencil", [1, 2])
@pytest.mark.parametrize("periodic", [False, True])
def test_power_zones_are_exact_on_the_lattice(stencil, periodic):
    """The bounded searches give the least power d^2 - R^2 of the whole searches."""
    rng = np.random.default_rng(5)
    shape = (18, 16, 14)
    cost = 0.5 + rng.random(shape)
    field = rng.normal(size=shape)
    germs = np.column_stack([rng.integers(0, n, 12) for n in shape])
    radii = rng.uniform(0.0, 4.0, 12)
    kw = {"field": field, "relief": 0.3, "periodic": periodic, "stencil": stencil}
    labels, power = power_zones(cost, germs, radii, **kw)
    full = np.stack([zones(cost, [g], **kw)[1] for g in germs])
    brute = full**2 - radii[:, None, None, None] ** 2
    assert np.array_equal(labels, np.argmin(brute, axis=0))
    assert np.allclose(power, brute.min(axis=0))
    nearest, _ = zones(cost, germs, **kw)
    assert np.array_equal(power_zones(cost, germs, 0.0, **kw)[0], nearest)


def test_geodesic_laguerre_cells_of_a_uniform_medium():
    """In a uniform medium the geodesic Laguerre zones are the Laguerre cells of the germs
    (at the voxels' centres), but for the voxels the lattice paths misplace."""
    rng = np.random.default_rng(3)
    n = 40
    germs = rng.integers(0, n, size=(60, 3))
    radii = rng.uniform(0.0, 4.0, 60)
    exact = np.empty(n**3, dtype=np.int64)
    pts = np.indices((n, n, n)).reshape(3, -1).T
    for i in range(0, n**3, 8000):
        d = pts[i : i + 8000, None, :] - germs[None]
        d = d - n * np.round(d / n)
        exact[i : i + 8000] = np.argmin(np.sum(d * d, axis=2) - radii**2, axis=1)
    agree = []
    for stencil in (1, 2):
        labels, _ = power_zones(np.ones((n, n, n)), germs, radii, periodic=True,
                                stencil=stencil)  # fmt: skip
        agree.append(np.mean(labels.reshape(-1) == exact))
    assert agree[0] > 0.9 and agree[1] > 0.95 and agree[1] > agree[0]


def test_geodesic_voronoi_laguerre_and_stencil_options():
    radius = {"type": "uniform", "low": 0.0, "high": 1.0}
    cfg = {"type": "geodesic_voronoi", "intensity": 0.3, "metric": "field", "relief": 0.5,
           "radius": radius, "stencil": 2, "cell_size": 0.25}  # fmt: skip
    model = model_from_config(cfg)
    dom = mg.Domain.cube(4.0, periodic=False)
    micro = model.generate(dom, seed=1)
    labels = np.asarray(micro.labels().data)
    assert labels.shape == (16, 16, 16) and len(np.unique(labels)) > 3
    assert "mean_cell_volume" not in model.theory(dom)  # some germs have no cell
    speed = model_from_config({**cfg, "metric": "speed", "relief": 1.0, "speeds": [1.0]})
    assert len(np.unique(np.asarray(speed.generate(dom, seed=1).labels().data))) > 3
    with pytest.raises(ValueError, match="stencil"):
        model_from_config({**cfg, "stencil": 3})
    with pytest.raises(ValueError, match="radius"):
        model_from_config({**cfg, "metric": "lp", "p": float("inf")})
    with pytest.raises(ValueError, match="radius"):
        model_from_config({**cfg, "delay": 0.5})


def _cubes(k: int):
    import itertools

    from morphogen.kernels import convex as K
    from morphogen.models.particles import Bodies, PolyhedronTable

    cube = np.array(list(itertools.product((-0.25, 0.25), repeat=3)))
    return Bodies(np.zeros((k, 3)), np.tile(np.eye(3), (k, 1, 1)), np.ones(k), np.arange(k),
                  np.ones(k), np.full(k, K.POLYHEDRON), np.tile([1.0, 1.0, 1.0, 1.0], (k, 1)),
                  np.zeros((k, 3)), np.tile(np.eye(3), (k, 1, 1)), np.arange(k),
                  PolyhedronTable.build([cube] * k))  # fmt: skip


def test_sequential_absorption_packs_denser_than_random_addition():
    """Jeulin (2021, §7.7): bodies moved to the contact of others jam later than random
    addition (identical aligned cubes of side 1/2 in a periodic box of side 4: 41 %)."""
    from morphogen.models.particles import overlapping, random_addition, sequential_absorption

    bodies, box = _cubes(210), np.full(3, 4.0)
    with pytest.raises(RuntimeError, match="jammed"):
        random_addition(bodies, box, periodic=True, gap=0.0, rng=np.random.default_rng(1),
                        max_attempts=100_000)  # fmt: skip
    pos, axes = sequential_absorption(bodies, box, periodic=True, gap=0.0,
                                      rng=np.random.default_rng(1), max_attempts=100_000,
                                      turn=False)  # fmt: skip
    assert np.allclose(axes, np.eye(3))
    bodies.centers = pos
    assert not overlapping(bodies, box, True)
    assert overlapping(bodies, box, True, gap=1e-3)  # in contact


@pytest.mark.slow
def test_concrete_by_sequential_absorption():
    """The default classes in the book's order: 40 % of aggregates in a periodic box of side
    8 (random addition jams before 35 %), without overlap."""
    from morphogen.models.concrete import Concrete
    from morphogen.models.particles import overlapping

    dom = mg.Domain.cube(8.0, periodic=True)
    micro = Concrete(volume_fraction=0.4, packing="absorption").generate(dom, seed=3)
    assert micro.metadata["summary"]["aggregate_fraction"] >= 0.4
    assert not overlapping(micro.bodies, dom.lengths, True)
    with pytest.raises(ValueError, match="jammed"):
        Concrete(volume_fraction=0.4, max_attempts=100_000).generate(dom, seed=3)
    with pytest.raises(ValueError, match="packing"):
        Concrete(packing="shaking")
