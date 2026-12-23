"""Random functions on Poisson germs (Jeulin 2021, ch. 9, 11, 13, 15): the closed forms of the
book against independent formulas, and the realizations against the closed forms."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.mesh.surface import node_grid
from morphogen.models import (
    AlternateFunction,
    BooleanFunction,
    DeadLeavesFunction,
    DilutionFunction,
)
from morphogen.models.random_functions import (
    _unit_integral,
    _unit_transitive,
    cross_covariogram,
    measure,
)

UNIFORM = {"type": "uniform", "low": 0.6, "high": 1.4}


def _ball_covariogram(h):
    """``K(h) / K(0)`` of a ball of unit radius."""
    u = np.asarray(h, dtype=float)
    return np.where(u < 2.0, 1.0 - 0.75 * u + u**3 / 16.0, 0.0)


def test_sections_and_covariograms():
    """The intersection of two balls against Eq. (14.58) of the book; the discs and segments
    of the varieties at the origin; the transitive covariograms at the origin against the
    integrals of the squared profiles, and that of a Gaussian against its closed form."""
    rng = np.random.default_rng(0)
    r1, r2 = rng.uniform(0.2, 1.5, 200), rng.uniform(0.2, 1.5, 200)
    h = rng.uniform(np.abs(r1 - r2), r1 + r2)  # where the balls overlap in part
    book = (math.pi / 6) * (4 * (r1**3 + r2**3) + h**3 / 2 - 3 * h * (r1**2 + r2**2)
                            - 1.5 / h * (r1**2 - r2**2) ** 2)  # fmt: skip
    assert cross_covariogram("points", h, r1, r2) == pytest.approx(book, rel=1e-12)
    assert cross_covariogram("points", 0.0, 1.0, 0.5) == pytest.approx(measure("points", 0.5))
    for germs in ("lines", "planes"):
        assert cross_covariogram(germs, 0.0, 0.7, 0.7) == pytest.approx(measure(germs, 0.7))
        far = cross_covariogram(germs, np.array([0.5, 1.0, 3.0]), 0.7, 0.4)
        assert np.all(np.diff(far) <= 0) and far[0] <= measure(germs, 0.4)
    for germs in ("points", "lines", "planes"):
        for primary in ("power", "sphere", "cylinder", "gaussian", "hat"):
            s, g = _unit_transitive(germs, primary, 1.0)
            assert g[0] == pytest.approx(_unit_integral(germs, primary, 1.0, 2), rel=2e-3)
            assert abs(g[-1]) <= 1e-3 * g[0]  # the supports a diameter apart
    # a Gaussian of standard deviation 1/4: (pi s^2)^(3/2) exp(-h^2 / 4 s^2), but for its
    # truncation at 4 s
    s, g = _unit_transitive("points", "gaussian", 1.0)
    sig = 0.25
    exact = (math.pi * sig**2) ** 1.5 * np.exp(-(s**2) / (4 * sig**2))
    assert g[:150] == pytest.approx(exact[:150], rel=0.01)  # to h = 3 sigma
    # the hat (the Laplacian of a Gaussian): an integral of about zero over space
    assert abs(_unit_integral("points", "hat", 3.0)) < 1e-2 * _unit_integral(
        "points", "gaussian", 1.0
    )


def test_closed_forms_of_the_book():
    """Exercises 9.15.1, 9.15.3 and 13.8 and Eqs. (11.80), (13.15), (15.20), (15.23) of the
    book, against the general formulas of the models."""
    # 9.15.3 i): cones of power alpha, z0 - a |x|^alpha, Boolean islands: a Weibull law
    for alpha in (1.0, 2.0, 0.5):
        m = BooleanFunction(radius=1.2, height=2.0, exponent=alpha, intensity=0.3,
                            volume_fraction=0.3)  # fmt: skip
        a = 2.0 / 1.2**alpha
        z = np.array([0.1, 0.7, 1.5])
        weibull = np.exp(-4 / 3 * math.pi * 0.3 * ((2.0 - z) / a) ** (3 / alpha))
        assert m.distribution(z) == pytest.approx(weibull, rel=1e-10)
    # 9.15.1: cylinders of radius R and values of law G: F(z) = exp(-θ V (1 - G(z))) and
    # F(h, z1, z2) = F(z1) F(z2) F(z1 v z2)^(-r(h)): the book prints z1 ∧ z2, but one
    # cylinder over both points exceeds both levels
    m = BooleanFunction(radius=1.0, height=UNIFORM, primary="cylinder", intensity=0.2,
                        volume_fraction=0.3)  # fmt: skip
    v = 4 / 3 * math.pi
    g = lambda z: np.clip((z - 0.6) / 0.8, 0.0, 1.0)  # noqa: E731
    f = lambda z: np.exp(-0.2 * v * (1 - g(z)))  # noqa: E731
    assert m.distribution(np.array([0.7, 1.0, 1.3])) == pytest.approx(
        f(np.array([0.7, 1.0, 1.3])), abs=2e-3
    )
    h = np.array([0.3, 1.0, 1.7])
    book = f(0.8) * f(1.1) * f(1.1) ** (-_ball_covariogram(h))
    assert m.bivariate(h, 0.8, 1.1) == pytest.approx(book, abs=3e-3)
    # (11.80): dead leaves of cylinders, P(Z(x) >= z1, Z(x + h) >= z2) = [r T(z1 v z2) +
    # 2 (1 - r) T(z1) T(z2)] / (2 - r)
    d = DeadLeavesFunction(radius=1.0, height=UNIFORM, primary="cylinder", volume_fraction=0.3)
    t = lambda z: 1.0 - g(z)  # noqa: E731
    r = _ball_covariogram(h)
    book = (r * t(1.1) + 2 * (1 - r) * t(0.8) * t(1.1)) / (2 - r)
    assert d.bivariate(h, 0.8, 1.1) == pytest.approx(book, abs=3e-3)
    # 13.8: deposits z1 - a |x|^alpha, pits z2 + a |x|^alpha (z1 = 1, z2 = 0): P(Z > z) =
    # (z1 - z)^(n/alpha) / ((z1 - z)^(n/alpha) + (z - z2)^(n/alpha)); uniform for alpha = n
    z = np.array([0.1, 0.35, 0.6, 0.9])
    for alpha in (1.0, 3.0):
        s = AlternateFunction(radius=1.0, height=1.0, exponent=alpha, top=1.0,
                              volume_fraction=0.5)  # fmt: skip
        k = 3 / alpha
        exact = (1 - z) ** k / ((1 - z) ** k + z**k)
        assert s.exceedance(z) == pytest.approx(exact, rel=1e-10)
    assert s.exceedance(z) == pytest.approx(1 - z)
    # (13.15): cylinders of the same law for deposits and abrasions, theta1 = theta2
    c = AlternateFunction(radius=1.0, height={"type": "uniform", "low": 0.0, "high": 1.0},
                          primary="cylinder", top=1.0, volume_fraction=0.5)  # fmt: skip
    r = float(_ball_covariogram(0.7))
    for z1, z2 in ((0.3, 0.6), (0.5, 0.5), (0.2, 0.2)):
        t1, t2, hi, lo = 1 - z1, 1 - z2, max(z1, z2), min(z1, z2)
        book = (r * (1 - hi) * (1 - t1 - t2) + 2 * t1 * t2) / (2 - r * ((1 - hi) + lo))
        assert c.bivariate(0.7, z1, z2) == pytest.approx(book, abs=2e-3)
    # (15.20), (15.23): tokens of value 1, N(x) Poisson of mean c
    n = DilutionFunction(radius=1.0, height=1.0, primary="cylinder", coverage=1.7,
                         thresholds=[0.5, 1.5])  # fmt: skip
    p = [math.exp(-1.7) * 1.7**k / math.factorial(k) for k in range(4)]
    for k in range(4):
        assert n.count_covariance(5.0, k) == pytest.approx(p[k] ** 2)
        assert n.count_covariance(0.0, k) == pytest.approx(p[k])
        assert n.level_on_ball(1e-9, k) == pytest.approx(p[k], rel=1e-6)
    assert n.theory()["field_mean"] == pytest.approx(1.7)
    assert n.theory()["field_variance"] == pytest.approx(1.7, rel=1e-3)


def test_theory_and_thresholds():
    """The thresholds of the fractions, the floor of the Boolean islands, the infimum,
    and the dead leaves of a finite coverage."""
    m = BooleanFunction(radius=1.0, coverage=1.5, phase_fractions=[0.4, 0.35, 0.25])
    th = m.theory()
    assert th["floor_fraction"] == pytest.approx(math.exp(-1.5))
    assert [th[f"phase_fraction_{k}"] for k in range(3)] == pytest.approx([0.4, 0.35, 0.25])
    assert m.active_phases() == {0: "below the first threshold",
                                 1: "between thresholds 1 and 2",
                                 2: "above the last threshold"}  # fmt: skip
    inf = BooleanFunction(radius=1.0, coverage=1.5, operation="inf", volume_fraction=0.6)
    assert inf.theory()["volume_fraction"] == pytest.approx(0.6, abs=1e-6)
    assert inf.field_thresholds()[0] < 0.0
    d = DeadLeavesFunction(radius=1.0, coverage=2.0, volume_fraction=0.3)
    assert d.theory()["floor_fraction"] == pytest.approx(math.exp(-2.0))
    # cones of the unit ball: the mean of 1 - |x| over the ball, 1/4, on the covered part
    assert d.theory()["field_mean"] == pytest.approx(0.25 * -math.expm1(-2.0), rel=1e-6)
    assert d.summit_density() == pytest.approx(-math.expm1(-2.0) / (4 / 3 * math.pi))


def test_realizations_follow_the_laws():
    """One realization of each model: the fractions of its phases near those of the law."""
    dom = mg.Domain.cube(16.0, periodic=True)
    models = (
        BooleanFunction(radius=UNIFORM, coverage=1.5, volume_fraction=0.4),
        DeadLeavesFunction(radius=UNIFORM, primary="sphere", volume_fraction=0.4),
        AlternateFunction(radius=1.0, height=1.0, exponent=3.0, top=1.0, volume_fraction=0.4),
        DilutionFunction(radius=UNIFORM, coverage=2.0, primary="gaussian", volume_fraction=0.4),
    )
    for model in models:
        fracs = [np.mean(model.generate(dom, seed=s).voxelize(shape=40).data == 1)
                 for s in (4, 5)]  # fmt: skip
        assert np.mean(fracs) == pytest.approx(model.theory()["volume_fraction"], abs=0.05)
        micro = model.generate(dom, seed=4)
        pts = np.random.default_rng(1).random((50, 3)) * 16.0
        field = micro.field(shape=24)
        assert micro.values_at(pts).shape == (50,)
        assert np.all(np.isfinite(field.data))
    # varieties: lines and planes cross the box, which cannot be periodic
    lines = BooleanFunction(radius=0.8, coverage=1.0, germs="lines", volume_fraction=0.3)
    with pytest.raises(ValueError, match="periodic"):
        lines.generate(dom, seed=1)
    micro = lines.generate(mg.Domain.cube(10.0, periodic=False), seed=1)
    assert micro.n_functions > 0 and micro.germs == "lines"


def test_errors():
    with pytest.raises(ValueError, match="primary"):
        BooleanFunction(radius=1.0, coverage=1.0, primary="hat", volume_fraction=0.3)
    with pytest.raises(ValueError, match="germs"):
        BooleanFunction(radius=1.0, coverage=1.0, germs="curves", volume_fraction=0.3)
    with pytest.raises(ValueError, match="one of"):
        BooleanFunction(radius=1.0, coverage=1.0)
    with pytest.raises(ValueError, match="one of"):
        BooleanFunction(radius=1.0, coverage=1.0, volume_fraction=0.3, thresholds=[0.5])
    with pytest.raises(ValueError, match="exactly one"):
        DilutionFunction(radius=1.0, coverage=1.0, intensity=0.3, volume_fraction=0.3)
    with pytest.raises(ValueError, match="increasing"):
        DeadLeavesFunction(radius=1.0, thresholds=[0.5, 0.2])
    with pytest.raises(ValueError, match="phase_fractions"):
        DeadLeavesFunction(radius=1.0, phase_fractions=[0.5, 0.6])
    with pytest.raises(ValueError, match="operation"):
        BooleanFunction(radius=1.0, coverage=1.0, operation="max", volume_fraction=0.3)


def _box_points(rng, n, length):
    return rng.random((n, 3)) * length


@pytest.mark.slow
def test_boolean_function_against_its_laws():
    """The law, the covariance of a threshold (9.7) and the supremum over balls (9.8),
    computed exactly from the cones of the realizations; the varieties (9.38)."""
    length = 12.0
    dom = mg.Domain.cube(length, periodic=True)
    m = BooleanFunction(radius=UNIFORM, coverage=1.5, volume_fraction=0.4)
    t = float(m.field_thresholds()[0])
    rng = np.random.default_rng(5)
    law, cov, ball = [], [], []
    for seed in range(24):
        micro = m.generate(dom, seed=seed)
        x = _box_points(rng, 3000, length)
        v = micro.values_at(x)
        law.append([np.mean(v <= z) for z in (0.1, 0.3, 0.6)])
        e = rng.normal(size=(3000, 3))
        e /= np.linalg.norm(e, axis=1)[:, None]
        w = micro.values_at(x + 0.8 * e)
        cov.append(np.mean((v > t) & (w > t)))
        d = x[:1500, None, :] - micro.centers[None, :, :]
        d -= length * np.round(d / length)
        dist = np.linalg.norm(d, axis=2)
        for rho in (0.25, 0.5):  # the supremum of a cone over a ball: at its nearest point
            top = micro.heights * (1.0 - np.clip(dist - rho, 0.0, None) / micro.radii)
            ball.append(np.mean(np.where(dist - rho <= micro.radii, top, 0.0).max(1) <= t))
    assert np.mean(law, axis=0) == pytest.approx(m.distribution(np.array([0.1, 0.3, 0.6])),
                                                 abs=0.006)  # fmt: skip
    assert np.mean(cov) == pytest.approx(float(m.excursion_covariance(0.8)), abs=0.006)
    ball = np.reshape(ball, (-1, 2)).mean(axis=0)
    assert ball == pytest.approx([m.supremum_on_ball(0.25, t), m.supremum_on_ball(0.5, t)],
                                 abs=0.008)  # fmt: skip
    for germs in ("lines", "planes"):
        mm = BooleanFunction(radius=0.8, coverage=1.2, germs=germs, primary="sphere",
                             volume_fraction=0.3)  # fmt: skip
        box = mg.Domain.cube(10.0, periodic=False)
        vals = []
        for seed in range(30):
            v = mm.generate(box, seed=seed).values_at(_box_points(rng, 500, 10.0))
            vals.append([np.mean(v <= z) for z in (0.2, 0.5)])
        assert np.mean(vals, axis=0) == pytest.approx(mm.distribution(np.array([0.2, 0.5])),
                                                      abs=0.02)  # fmt: skip


@pytest.mark.slow
def test_dead_leaves_function_against_its_laws():
    """The law (11.75), the bivariate law (11.79), the infimum over a ball (11.95) and the
    density of the visible summits (11.105) of dead leaves of cones."""
    length = 12.0
    dom = mg.Domain.cube(length, periodic=True)
    m = DeadLeavesFunction(radius=UNIFORM, volume_fraction=0.4)
    rng = np.random.default_rng(1)
    pairs = [(0.1, 0.3), (0.3, 0.3), (0.2, 0.6)]
    law, biv, summits, ero = [], [], [], []
    ball = rng.normal(size=(300, 3))
    ball /= np.linalg.norm(ball, axis=1)[:, None]
    ball[100:] *= rng.random(200)[:, None] ** (1 / 3)
    for seed in range(16):
        micro = m.generate(dom, seed=seed)
        x = _box_points(rng, 3000, length)
        v = micro.values_at(x)
        law.append([np.mean(v > z) for z in (0.1, 0.3, 0.6)])
        e = rng.normal(size=(3000, 3))
        e /= np.linalg.norm(e, axis=1)[:, None]
        w = micro.values_at(x + 0.8 * e)
        biv.append([np.mean((v > a) & (w > b)) for a, b in pairs])
        inside = np.all((micro.centers >= 0) & (micro.centers < length), axis=1)
        idx = np.nonzero(inside)[0]
        seen = micro.heights[idx] - micro.values_at(micro.centers[idx])  # its own peak
        summits.append(np.sum(np.abs(seen) < 1e-12) / length**3)
        z = micro.values_at((x[:600, None, :] + 0.3 * ball[None]).reshape(-1, 3))
        ero.append([np.mean(z.reshape(600, -1).min(1) > q) for q in (0.1, 0.3)])
    assert np.mean(law, axis=0) == pytest.approx(m.exceedance(np.array([0.1, 0.3, 0.6])),
                                                 abs=0.006)  # fmt: skip
    expected = [float(m.bivariate(0.8, a, b)) for a, b in pairs]
    assert np.mean(biv, axis=0) == pytest.approx(expected, abs=0.006)
    assert np.mean(summits) == pytest.approx(m.summit_density(), rel=0.03)
    assert np.mean(ero, axis=0) == pytest.approx(
        [m.infimum_on_ball(0.3, 0.1), m.infimum_on_ball(0.3, 0.3)], abs=0.01
    )


@pytest.mark.slow
def test_alternate_function_against_its_laws():
    """The uniform law of exercise 13.8 (cones of power 3 in space) and the bivariate law
    (13.15) of cylinders."""
    length = 12.0
    dom = mg.Domain.cube(length, periodic=True)
    a = AlternateFunction(radius=1.0, height=1.0, exponent=3.0, top=1.0, volume_fraction=0.5)
    q = np.linspace(0.1, 0.9, 5)
    law = [[np.mean(a.generate(dom, seed=s).field(shape=40).data > z) for z in q]
           for s in range(200, 224)]  # fmt: skip
    assert np.mean(law, axis=0) == pytest.approx(1 - q, abs=0.008)
    c = AlternateFunction(radius=1.0, height={"type": "uniform", "low": 0.0, "high": 1.0},
                          primary="cylinder", top=1.0, volume_fraction=0.5)  # fmt: skip
    rng = np.random.default_rng(2)
    pairs = [(0.3, 0.6), (0.5, 0.5), (0.2, 0.2)]
    biv = []
    for seed in range(12):
        micro = c.generate(dom, seed=seed)
        x = _box_points(rng, 3000, length)
        e = rng.normal(size=(3000, 3))
        e /= np.linalg.norm(e, axis=1)[:, None]
        v, w = micro.values_at(x), micro.values_at(x + 0.7 * e)
        biv.append([np.mean((v > z1) & (w > z2)) for z1, z2 in pairs])
    expected = [float(c.bivariate(0.7, z1, z2)) for z1, z2 in pairs]
    assert np.mean(biv, axis=0) == pytest.approx(expected, abs=0.008)


@pytest.mark.parametrize("size", [(6.0, 6.0, 0.7), (1.3, 5.0, 5.0), (1.5, 1.5, 1.5)])
def test_sums_of_functions_wider_than_their_periodic_box(size):
    """Every image of a function counts in a sum, several of one wider than the box over a same
    point: the nearest one alone was added, and the mean of the function (3.0) fell with the
    thickness of the box (to 1.1 in one of a quarter of the diameter of the grains)."""
    lengths = np.array(size)
    model = DilutionFunction(radius=1.0, height=1.0, primary="cylinder", coverage=3.0,
                             thresholds=[0.5, 1.5])  # fmt: skip
    mean, expected = 0.0, 0.0
    for seed in range(4):
        micro = model.generate(mg.Domain(size, periodic=True), seed=seed)
        grid = micro.grid(voxel_size=0.13)
        points = grid.center_points()
        far = np.ceil(1.0 / lengths + 0.5).astype(int)
        count = np.zeros(len(points))
        for shift in np.ndindex(*(2 * far + 1)):
            away = points[:, None] - micro.centers + (np.asarray(shift) - far) * lengths
            count += ((away**2).sum(axis=-1) <= 1.0).sum(axis=1)
        field = micro.field(grid=grid).data
        np.testing.assert_array_equal(field.ravel(), count)
        np.testing.assert_array_equal(micro.values_at(points), count)
        part = micro.field(grid=grid.part((1, 2, 1), (4, 5, 3))).data
        np.testing.assert_array_equal(part, field[1:4, 2:5, 1:3])
        # the nodes of the meshes (one more along each axis), voxels beyond the faces
        for wider in (node_grid(grid), grid.part((-3, -2, -1), np.add(grid.shape, 2))):
            at = micro.values_at(wider.center_points())
            np.testing.assert_array_equal(micro.field(grid=wider).data.ravel(), at)
        mean += count.mean()
        expected += 4.0 * math.pi / 3.0 * micro.n_functions / np.prod(lengths)
    assert mean == pytest.approx(expected, rel=0.02)


@pytest.mark.slow
def test_dilution_function_against_its_laws():
    """The mean and the covariance (15.8, 15.10) of Gaussian bumps; the number of grains
    over a point, Poisson, its bivariate law (15.20) and the balls inside its levels
    (15.23); and Theorem 15.4 of the book, a lower bound only."""
    length = 12.0
    dom = mg.Domain.cube(length, periodic=True)
    g = DilutionFunction(radius=1.2, coverage=2.0, primary="gaussian", volume_fraction=0.3)
    stats = []
    for seed in range(16):
        f = g.generate(dom, seed=seed).field(shape=60).data.astype(float)
        f0 = f - f.mean()
        lag = [np.mean([np.mean(f0 * np.roll(f0, -k, a)) for a in range(3)]) for k in (0, 2, 4)]
        stats.append([f.mean(), *lag])
    stats = np.mean(stats, axis=0)
    assert stats[0] == pytest.approx(g.mean(), rel=0.02)
    assert stats[1:] == pytest.approx(g.covariance(np.array([0, 2, 4]) * length / 60), rel=0.06)
    n = DilutionFunction(radius=UNIFORM, height=1.0, primary="cylinder", coverage=2.0,
                         thresholds=[0.5, 1.5, 2.5])  # fmt: skip
    rng = np.random.default_rng(7)
    levels, pairs, balls, lower = [], [], [], []
    rho = 0.3
    sphere = rng.normal(size=(200, 3))
    sphere /= np.linalg.norm(sphere, axis=1)[:, None]
    sphere[60:] *= rng.random(140)[:, None] ** (1 / 3)
    for seed in range(10):
        micro = n.generate(dom, seed=seed)
        x = _box_points(rng, 4000, length)
        e = rng.normal(size=(4000, 3))
        e /= np.linalg.norm(e, axis=1)[:, None]
        n0, n1 = micro.values_at(x), micro.values_at(x + 0.6 * e)
        levels.append([np.mean(n0 == k) for k in range(3)])
        pairs.append([np.mean((n0 == k) & (n1 == k)) for k in range(3)])
        d = x[:, None, :] - micro.centers[None, :, :]
        d -= length * np.round(d / length)
        dist = np.linalg.norm(d, axis=2)
        hits, holds = dist < micro.radii + rho, dist <= micro.radii - rho
        same = np.all(hits == holds, axis=1)
        balls.append([np.mean(same & (holds.sum(1) == k)) for k in range(3)])
        near = micro.values_at((x[:500, None, :] + rho * sphere[None]).reshape(-1, 3))
        lower.append(np.mean(near.reshape(500, -1).max(1) < 2))
    c = n.mean_coverage
    poisson = [math.exp(-c) * c**k / math.factorial(k) for k in range(3)]
    assert np.mean(levels, axis=0) == pytest.approx(poisson, abs=0.008)
    assert np.mean(pairs, axis=0) == pytest.approx(
        [float(n.count_covariance(0.6, k)) for k in range(3)], abs=0.006
    )
    assert np.mean(balls, axis=0) == pytest.approx(
        [n.level_on_ball(rho, k) for k in range(3)], abs=0.004
    )
    # Theorem 15.4: P(B ⊂ {N < 2}) = Q(B) (1 + θ μ(A ⊕ B)) holds only when every grain
    # hitting B is counted: two grains hitting B apart leave N < 2 on it
    R, _, w = n._nodes()
    mu = n.theta * float(np.sum(w * 4 / 3 * math.pi * (R + rho) ** 3))
    book = math.exp(-mu) * (1 + mu)
    assert np.mean(lower) > 1.2 * book
