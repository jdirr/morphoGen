"""Poisson mosaics in any dimension against their closed forms: the constants of isotropic
hyperplanes, the exact numbers of cells of realizations against their means (1D to 4D),
the fractions, covariances, chords and Euler characteristics of the phases, the walls, the
periodic families, the implicit functions against the hyperplanes, and the model."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.models import poisson_mosaic as pm
from morphogen.models.base import Microstructure


def test_constants_of_isotropic_hyperplanes():
    assert pm.ball_volume(2) == pytest.approx(math.pi)
    assert pm.ball_volume(3) == pytest.approx(4.0 * math.pi / 3.0)
    assert pm.mean_abs_cosine(2) == pytest.approx(2.0 / math.pi)
    assert pm.mean_abs_cosine(3) == pytest.approx(0.5)
    assert pm.mean_spanned_volume(2, 3) == pytest.approx(math.pi / 4.0)  # E sin
    assert pm.mean_spanned_volume(3, 3) == pytest.approx(math.pi / 8.0)
    for n in (2, 3, 4, 5):  # N_V = κ_n (λ / 2)^n, λ = c_n γ (Miles 1972)
        lam = pm.mean_abs_cosine(n) * 1.7
        assert pm.isotropic_cell_intensity(n, 1.7) == pytest.approx(
            pm.ball_volume(n) * (lam / 2.0) ** n
        )
    rng = np.random.default_rng(3)
    u = rng.standard_normal((200_000, 3, 4))
    u /= np.linalg.norm(u, axis=2)[..., None]
    law = pm._Law(4)
    assert law.mean_minor(range(3)) == pytest.approx(
        np.mean(np.abs(np.linalg.det(u[:, :, :3]))), rel=0.01
    )


def test_mean_numbers_of_cells_in_boxes_of_one_to_four_dimensions():
    rng = np.random.default_rng(11)
    cases = [
        (np.array([2.0]), 1.2, 4000),
        (np.array([3.0, 2.0]), 1.5, 4000),
        (np.array([2.0, 1.5, 1.0]), 2.0, 1500),
        (np.array([1.5, 1.0, 2.0, 1.2]), 1.3, 600),
    ]
    for lengths, gamma, draws in cases:
        n = len(lengths)
        counts = np.array([
            pm.Hyperplanes.poisson(rng, np.zeros(n), lengths, gamma).count_cells(
                np.zeros(n), lengths) for _ in range(draws)])  # fmt: skip
        mean = pm.expected_cells(lengths, gamma)
        assert abs(counts.mean() - mean) < 4.0 * counts.std() / math.sqrt(draws), (n, mean)
    # space: 1 + γ (a + b + c) / 2 + π γ^2 (ab + bc + ca) / 16 + π γ^3 abc / 48
    a, b, c, g = 2.0, 1.5, 1.0, 2.0
    assert pm.expected_cells([a, b, c], g) == pytest.approx(
        1 + g * (a + b + c) / 2 + math.pi * g**2 * (a * b + b * c + c * a) / 16
        + math.pi * g**3 * a * b * c / 48
    )  # fmt: skip
    assert pm.expected_cells([a, b, c], g, axes=[1, 2, 1]) == pytest.approx(
        (1 + g * a / 4) * (1 + g * b / 2) * (1 + g * c / 4)
    )


def test_cells_of_a_box_by_their_lowest_vertices():
    """Two exact counts of the cells that meet a box agree, in one to four dimensions: the
    flats of the hyperplanes that meet it, and the lowest vertices of the cells; every
    point of the box is in one of the cells listed."""
    rng = np.random.default_rng(4)
    for lengths, gamma in (([3.0], 1.2), ([3.0, 2.0], 1.5), ([2.0, 1.5, 1.0], 2.0),
                           ([1.5, 1.0, 2.0, 1.2], 1.3)):  # fmt: skip
        lengths = np.array(lengths)
        n = len(lengths)
        for _ in range(25):
            planes = pm.Hyperplanes.poisson(rng, np.zeros(n), lengths, gamma)
            cells = planes.box_cells(np.zeros(n), lengths)
            assert len(cells) == planes.count_cells(np.zeros(n), lengths)
            keys = planes.cell_keys(rng.uniform(0.0, lengths, (500, n)))
            assert np.all(np.isin(keys, cells))


def test_exact_count_of_cells_of_a_small_arrangement():
    """Two crossing lines and one more in a square: 1 + 3 + the crossings inside."""
    planes = pm.Hyperplanes(
        [[1.0, 0.0], [0.0, 1.0], [math.sqrt(0.5), math.sqrt(0.5)]], [0.5, 0.5, 0.9], [1, 2, 4]
    )
    # crossings: (0.5, 0.5) inside; x = 0.5 with the diagonal at y = 0.773 inside; y = 0.5
    # likewise: seven cells
    assert planes.count_cells([0.0, 0.0], [1.0, 1.0]) == 7
    keys = planes.cell_keys(np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9],
                                      [0.6, 0.6], [0.45, 0.95], [0.95, 0.45]]))  # fmt: skip
    assert len(set(keys.tolist())) == 7


def test_closed_forms_of_the_phases():
    p = 0.3
    assert pm.euler_density(1, 2.0, p) == pytest.approx(2.0 * p * (1 - p))  # runs per length
    q = 1 - p
    assert pm.euler_density(2, 2.0, p) == pytest.approx(2.0 * q * (2 * q - 1 - q**3))
    np.testing.assert_allclose(pm.mosaic_covariance([0.0, 1e9], 2.0, p), [p, p * p])
    # three points: on a line, the middle one separates nothing more
    assert pm.three_point(1.0, 3.0, 2.0, p) == pytest.approx(
        p * math.exp(-3.0) + p**2 * (math.exp(-1.0) * (1 - math.exp(-2.0))
                                     + math.exp(-2.0) * (1 - math.exp(-1.0)))
        + p**3 * (1 - math.exp(-1.0)) * (1 - math.exp(-2.0))
    )  # fmt: skip
    assert pm.three_point(0.0, 0.0, 0.0, p) == pytest.approx(p)
    with pytest.raises(ValueError, match="triangle"):
        pm.three_point(1.0, 1.0, 5.0, p)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_fraction_covariance_and_chords_of_images(n):
    """Mosaics sampled on grids of one to three dimensions: the fraction p, the covariance
    p^2 + p q exp(-λ h) along an axis and the mean chord 1 / (λ q) of the phase."""
    shape = {1: (200_000,), 2: (400, 400), 3: (64, 64, 64)}[n]
    length = {1: 4000.0, 2: 80.0, 3: 16.0}[n]
    gamma = {1: 1.0, 2: 1.6, 3: 2.0}[n]
    p = 0.35
    lam = gamma * pm.mean_abs_cosine(n)
    h = length / shape[0]
    lags = np.arange(0, int(3.0 / (lam * h)), max(1, int(0.25 / (lam * h))))
    frac, cov, starts = [], np.zeros(len(lags)), []
    runs = {1: 3, 2: 4, 3: 10}[n]
    for seed in range(runs):
        image, _ = pm.mosaic_image(shape, length, surface_density=gamma, fractions=(1 - p, p),
                                   seed=seed)  # fmt: skip
        x = (image == 1).astype(float)
        frac.append(x.mean())
        line = x.reshape(shape[0], -1)
        cov += [np.mean(line[: shape[0] - k] * line[k:]) for k in lags]
        # the entries into the phase from one point of the lines to the next: a plane at
        # least between them (1 - exp(-λ h)), the phase not before and after it (q p)
        starts.append(np.mean((line[1:] - line[:-1]) > 0))
    cov /= runs
    assert np.mean(frac) == pytest.approx(p, abs=0.03)
    np.testing.assert_allclose(cov, pm.mosaic_covariance(lags * h, lam, p), atol=0.03)
    assert np.mean(starts) == pytest.approx(p * (1 - p) * (1 - math.exp(-lam * h)), rel=0.06)
    # so that the chords of the phase, of mean 1 / (λ q), are measured from the images
    lam_hat = -math.log(1 - np.mean(starts) / (p * (1 - p))) / h
    assert 1 / (lam_hat * (1 - p)) == pytest.approx(1 / (lam * (1 - p)), rel=0.08)


def test_euler_characteristics_of_the_phases_of_poisson_cuboids():
    """The cells of planes normal to the axes of a periodic box: their phases on the
    lattice of the cells (one voxel each, on the torus). The union of the closed cells of
    a phase (joined through their edges and vertices) has ``-N_V Σ_j (-1)^j C(3, j)
    q^(2^(3-j))``, ``q = 1 - p``, per unit volume; its interior (the cells joined through
    their faces: the 6-connected voxels of morphoGen's measure) the same with ``q = p``,
    which is also the union of the closed cells of the other phases (Alexander duality in
    odd dimension)."""
    from morphogen.analysis.morphology import euler_characteristic

    p = 0.45
    model = mg.models.PoissonMosaic(surface_density=4.5, axes=[1, 1, 1],
                                    phase_fractions=(1 - p, p))  # fmt: skip
    domain = mg.Domain.cube(20.0, periodic=True)  # 30 planes per axis on average
    closed = interior = cells = 0
    for seed in range(6):
        micro = model.generate(domain, seed=seed)
        centres = []
        for a in range(3):
            t = np.sort(micro.planes.offsets[np.abs(micro.planes.normals[:, a]) > 0.5])
            centres.append((t + np.append(t[1:], t[0] + 20.0)) / 2.0)  # between planes
        points = np.stack(np.meshgrid(*centres, indexing="ij"), axis=-1).reshape(-1, 3)
        lattice = micro.phases_at(points).reshape([len(c) for c in centres])
        interior += euler_characteristic(lattice, 1, periodic=True)
        closed += euler_characteristic(lattice, 0, periodic=True)  # the complement's
        cells += lattice.size
    th = model.theory(domain)
    nv = th["intensity"]
    assert nv == pytest.approx((4.5 / 3) ** 3)
    assert th["euler_density_1"] == pytest.approx(pm.euler_density(3, nv, p))
    assert th["euler_density_open_1"] == pytest.approx(pm.euler_density(3, nv, 1 - p))
    se = 1.5 / math.sqrt(cells)
    assert closed / cells == pytest.approx(th["euler_density_1"] / nv, abs=4 * se)
    assert interior / cells == pytest.approx(th["euler_density_open_1"] / nv, abs=4 * se)


def test_realizations_of_the_model_against_its_theory():
    model = mg.models.PoissonMosaic(surface_density=2.5, phase_fractions=(0.55, 0.45))
    domain = mg.Domain.cube(6.0, periodic=False)
    th = model.theory(domain)
    assert th["intensity"] == pytest.approx(math.pi * 2.5**3 / 48)
    assert th["chord_intensity"] == pytest.approx(1.25)
    assert th["integral_range"] == pytest.approx(8 * math.pi / 1.25**3)
    assert th["edge_density"] == pytest.approx(math.pi * 2.5**2 / 8)
    assert th["specific_surface"] == pytest.approx(2 * 0.55 * 0.45 * 2.5)
    assert th["mean_chord_1"] == pytest.approx(1 / (1.25 * 0.55))
    # realizations: about 130 integral ranges each
    model = mg.models.PoissonMosaic(surface_density=5.0, phase_fractions=(0.55, 0.45))
    lam, n, h = 2.5, 72, 6.0 / 72
    counts, fractions, steps = [], [], []
    for seed in range(12):
        micro = model.generate(domain, seed=seed)
        counts.append(micro.cell_count())
        image = micro.voxelize(n).data
        fractions.append(np.mean(image == 1))
        labels = micro.labels(n).data
        assert labels.dtype == np.int32 and labels.max() + 1 <= counts[-1]
        # interfaces between neighbouring voxels: a plane at least between them, cells of
        # different phases: 2 p q (1 - exp(-λ h)) per step (S_V = 4 p q λ as h -> 0)
        steps.append(np.mean([np.mean(np.diff(image, axis=a) != 0) for a in range(3)]))
    assert np.mean(counts) == pytest.approx(model.expected_count(domain), rel=0.05)
    assert np.mean(fractions) == pytest.approx(0.45, abs=0.04)
    assert np.mean(steps) == pytest.approx(2 * 0.55 * 0.45 * (1 - math.exp(-lam * h)), rel=0.05)


def test_covariance_of_the_model_with_walls():
    """Walls of thickness t along the planes (a Boolean model of slabs): their fraction 1 -
    exp(-γ t), and the covariances of the cells and the walls along an axis, within four
    standard errors of their means over realizations (the planes, infinite, make the
    fractions of a box vary as the inverse of its size)."""
    t, gamma, n, runs = 0.2, 3.0, 200, 12
    model = mg.models.PoissonMosaic(surface_density=gamma, axes=[1, 1, 1], boundary_thickness=t,
                                    phase_fractions=(0.5, 0.5))  # fmt: skip
    domain = mg.Domain.cube(20.0, periodic=True)
    th = model.theory(domain)
    free = math.exp(-gamma * t)
    assert th["volume_fraction_2"] == pytest.approx(1 - free)
    assert th["volume_fraction_1"] == pytest.approx(0.5 * free)
    assert th["wall_surface"] == pytest.approx(2 * gamma * free)
    h = 20.0 / n
    lags = np.array([0, 1, 2, 3, 5, 8, 12, 20, 40])
    values = {1: [], 2: []}
    for seed in range(runs):
        image = model.generate(domain, seed=seed).voxelize(n).data
        for k in values:
            x = (image == k).astype(np.float32)
            values[k].append([np.mean(x * np.roll(x, -lag, axis=0)) for lag in lags])
    for k, rows in values.items():
        rows = np.array(rows)
        mean, se = rows.mean(axis=0), rows.std(axis=0, ddof=1) / math.sqrt(runs)
        expected = model.covariance(lags * h, (1, 0, 0), phase=k)
        assert np.all(np.abs(mean - expected) < 4 * se + 0.003), (k, mean, expected, se)
    # the axes law: the planes normal to x alone separate points along x
    assert model.chord_intensity((1, 0, 0)) == pytest.approx(gamma / 3)


def test_periodic_families_wrap_around_the_box():
    model = mg.models.PoissonMosaic(surface_density=1.0, axes=[1, 1, 0])
    domain = mg.Domain((8.0, 6.0, 4.0), periodic=True)
    micro = model.generate(domain, seed=5)
    keys = micro.planes.keys
    for a in range(3):  # each family XORs to zero
        family = np.abs(micro.planes.normals[:, a]) > 0.5
        assert np.bitwise_xor.reduce(keys[family], initial=np.uint64(0)) == 0
    pts = np.random.default_rng(1).uniform(domain.lower, domain.upper, (500, 3))
    for a in range(3):  # the same cell on both sides of each face of the box
        low, high = pts.copy(), pts.copy()
        low[:, a], high[:, a] = domain.lower[a] + 1e-9, domain.upper[a] - 1e-9
        assert np.array_equal(micro.cell_keys(low), micro.cell_keys(high))
        assert np.array_equal(micro.phases_at(low), micro.phases_at(high))
        assert np.array_equal(
            micro.cell_keys(pts), micro.cell_keys(pts + 3 * np.eye(3)[a] * domain.lengths[a])
        )
    # columns along z: no plane normal to z, as many cells as the product of the others
    nx = np.count_nonzero(np.abs(micro.planes.normals[:, 0]) > 0.5)
    ny = np.count_nonzero(np.abs(micro.planes.normals[:, 1]) > 0.5)
    assert micro.cell_count() == max(nx, 1) * max(ny, 1)
    image = micro.labels(32).data
    assert len(np.unique(image)) <= micro.cell_count()
    assert np.all(image[:, :, 0] == image[:, :, -1])


def test_implicit_functions_against_the_planes():
    """The functions of the phases: the sign of the phase of each point, zero on the facets
    between phases, the distance to the facet near it, of slope 1 at most."""
    model = mg.models.PoissonMosaic(surface_density=1.2, phase_fractions=(0.3, 0.3, 0.4))
    micro = model.generate(mg.Domain.cube(8.0, periodic=False), seed=2)
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.0, 8.0, (4000, 3))
    funcs = micro.phase_level_sets_at(pts, 0.6)
    phase = micro.phases_at(pts)
    for k, phi in funcs.items():
        assert np.all((phi < 0) == (phase == k))
    # the distance to the nearest plane bounds |phi| and equals it near a facet between
    # two phases
    dist = micro.planes.distance(pts)  # the interfaces of a phase are on planes
    for phi in funcs.values():
        assert np.all(np.abs(phi) >= np.minimum(dist, 0.6) - 1e-9)
    # across the nearest plane, at the foot of the point, a cell of another phase: the
    # functions of the two phases are minus and plus the distance to that facet
    d = pts @ micro.planes.normals.T - micro.planes.offsets
    i = np.argmin(np.abs(d), axis=1)
    di = d[np.arange(len(pts)), i]
    across = micro.phases_at(pts - (di + np.sign(di) * 1e-7)[:, None] * micro.planes.normals[i])
    facet = (across != phase) & (np.abs(di) < 0.6)
    assert facet.sum() > 50
    rows = np.flatnonzero(facet)
    own = np.array([funcs[phase[r]][r] for r in rows])
    other = np.array([funcs[across[r]][r] for r in rows])
    np.testing.assert_allclose(own, -np.abs(di[rows]), atol=1e-9)
    np.testing.assert_allclose(other, np.abs(di[rows]), atol=1e-9)
    # slope: pairs of near points
    step = rng.normal(size=(4000, 3))
    step *= 0.05 / np.linalg.norm(step, axis=1)[:, None]
    other = micro.phase_level_sets_at(pts + step, 0.6)
    for k in funcs:
        assert np.all(np.abs(other[k] - funcs[k]) <= 0.05 * micro.lipschitz + 1e-9)
    # the grid functions are the point functions at the voxel centres
    grid = mg.Domain.cube(8.0, periodic=False).grid(shape=24)
    on_grid = micro.phase_level_set(2, grid=grid).data
    at = micro.phase_level_sets_at(grid.center_points(), 4 * float(np.max(grid.spacing)))[2]
    np.testing.assert_allclose(on_grid.reshape(-1), at, atol=1e-5)


@pytest.mark.parametrize("n", [2, 3])
def test_signed_distance_through_a_vertex(n):
    """The coordinate hyperplanes through the origin, their keys drawn until the cell of
    the negative orthant is of a phase that no other cell has: from a point of the
    positive orthant, the nearest cell of that phase is reached through the vertex, at the
    distance |x|."""
    rng = np.random.default_rng(n)
    fractions = (0.25, 0.25, 0.25, 0.25)
    corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * n, indexing="ij")).reshape(n, -1).T
    for _ in range(2000):
        planes = pm.Hyperplanes(np.eye(n), np.zeros(n), rng.integers(0, 2**63, n, np.uint64))
        phase = planes.phases(corners, fractions)
        target = phase[0]  # the negative orthant
        if np.count_nonzero(phase == target) == 1:
            break
    else:
        pytest.fail("no arrangement found")
    x = rng.uniform(0.2, 1.0, (50, n))
    funcs, nearest = planes.functions(x, fractions, band=10.0)
    np.testing.assert_allclose(funcs[:, target], np.linalg.norm(x, axis=1), rtol=1e-12)
    np.testing.assert_allclose(nearest, x.min(axis=1), rtol=1e-12)
    own = planes.phases(x, fractions)
    assert np.all(funcs[np.arange(50), own] <= 0)


def test_planar_normals_make_prisms_and_need_a_surface_density():
    with pytest.raises(ValueError, match="surface_density"):
        mg.models.PoissonMosaic(n_cells=50, normals={"type": "planar", "normal": [0, 0, 1]})
    model = mg.models.PoissonMosaic(surface_density=1.0,
                                    normals={"type": "planar", "normal": [0, 0, 1]})  # fmt: skip
    micro = model.generate(mg.Domain.cube(6.0, periodic=False), seed=4)
    image = micro.voxelize(24).data
    assert np.all(image == image[:, :, :1])  # prisms along z
    th = model.theory(mg.Domain.cube(6.0, periodic=False))
    assert "intensity" not in th and th["chord_intensity_z"] == pytest.approx(0.0, abs=1e-12)
    assert th["chord_intensity_x"] == pytest.approx(2.0 / math.pi, rel=1e-3)


def test_configuration_and_round_trip():
    with pytest.raises(ValueError, match="exactly one"):
        mg.models.PoissonMosaic()
    with pytest.raises(ValueError, match="exactly one"):
        mg.models.PoissonMosaic(n_cells=10, surface_density=1.0)
    with pytest.raises(ValueError, match="axes"):
        mg.models.PoissonMosaic(surface_density=1.0, axes=[1, 1])
    with pytest.raises(ValueError, match="phase_fractions"):
        mg.models.PoissonMosaic(surface_density=1.0, phase_fractions=(0.5, 0.6))
    with pytest.raises(ValueError, match="periodic"):
        mg.models.PoissonMosaic(surface_density=1.0).generate(mg.Domain.cube(4.0))
    model = mg.models.PoissonMosaic(n_cells=60, phase_fractions=(0.2, 0.5, 0.3),
                                    boundary_thickness=0.2)  # fmt: skip
    domain = mg.Domain.cube(5.0, periodic=False)
    assert model.theory(domain)["intensity"] == pytest.approx(60 / 125)
    assert sorted(model.active_phases()) == [0, 1, 2, 3] and not model.has_level_set
    micro = model.generate(domain, seed=9)
    back = Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(back.voxelize(20).data, micro.voxelize(20).data)
    assert np.array_equal(back.planes.keys, micro.planes.keys)
    assert set(np.unique(micro.voxelize(20).data)) <= {0, 1, 2, 3}
