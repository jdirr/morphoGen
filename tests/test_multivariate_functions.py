"""Multivariate random functions (Jeulin 2021, §9.14, §11.6, §15.2–15.5) and the hybrid tokens
of spheres and cylinders (exercise 15.12.3): their laws at a point and between two points
against realizations, the independence of single germs, the rules of the phases."""

import json

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import Gamma, LogNormal, distribution_from_config
from morphogen.domain import Grid
from morphogen.models import model_from_config
from morphogen.models.multivariate_functions import (
    HybridTokens,
    MultivariateFunction,
    phase_codes,
)

U = {"type": "uniform", "low": 0.6, "high": 1.4}


def fields(model, n, size=12.0, res=40):
    """The components of ``n`` periodic realizations on grids of ``res`` voxels per edge."""
    out = []
    for seed in range(n):
        s = model.generate(mg.Domain.cube(size, periodic=True), seed=seed)
        grid = Grid(s.domain, (res, res, res))
        out.append(s._evaluate(grid))
    return out, size / res


def test_phase_rules():
    z = np.array([[0.0, 2.0, 0.0, 2.0], [0.0, 0.0, 2.0, 2.0]])
    t = np.array([1.0, 1.0])
    assert phase_codes(z, t, "bits").tolist() == [0, 1, 2, 3]
    assert phase_codes(z, t, "priority").tolist() == [0, 1, 2, 1]


def test_single_germs_make_independent_components():
    """Proposition 9.8: without germs of all the components, the joint law is the product
    of the marginals; with them, never below it (9.44)."""
    alone = MultivariateFunction(radius=U, heights=(1.0, U), combination="sup", intensity=1e-9,
                                 single_intensities=(0.15, 0.2), thresholds=(0.3, 0.4))  # fmt: skip
    f = [float(alone.component(i).distribution(t)) for i, t in enumerate((0.3, 0.4))]
    assert alone.joint_distribution([0.3, 0.4]) == pytest.approx(f[0] * f[1], rel=1e-6)
    both = MultivariateFunction(radius=U, heights=(1.0, U), combination="sup", intensity=0.15,
                                thresholds=(0.3, 0.4))  # fmt: skip
    f = [float(both.component(i).distribution(t)) for i, t in enumerate((0.3, 0.4))]
    assert both.joint_distribution([0.3, 0.4]) > f[0] * f[1]
    assert both.bivariate(0, 1, 40.0, 0.3, 0.4) == pytest.approx(f[0] * f[1], rel=1e-6)
    fractions = both.phase_fractions()
    assert fractions.sum() == pytest.approx(1.0) and np.all(fractions >= 0)


@pytest.mark.parametrize("combination", ["sup", "first", "sum"])
def test_multivariate_laws_against_realizations(combination):
    """The phases (the joint law at a point) and, between the two components ``h`` apart,
    the bivariate law (sup, first) or the cross covariance (sum)."""
    extra = {"first": {}, "sup": {"coverage": 1.0, "single_intensities": (0.0, 0.05)},
             "sum": {"coverage": 1.5}}[combination]  # fmt: skip
    model = model_from_config({"type": "multivariate_function", "combination": combination,
                               "radius": U, "heights": [1.0, U],
                               "volume_fractions": [0.4, 0.3], **extra})  # fmt: skip
    z, step = fields(model, 6)
    t = model.field_thresholds()
    codes = np.concatenate([phase_codes(f, t, "bits").ravel() for f in z])
    sim = np.bincount(codes, minlength=4) / codes.size
    assert sim == pytest.approx(model.phase_fractions(), abs=0.02)
    k = 6  # h = 1.8
    h = k * step
    if combination == "sum":
        a = np.concatenate([f[0].ravel() for f in z])
        b = np.concatenate([np.roll(f[1], -k, axis=0).ravel() for f in z])
        cov = np.mean((a - a.mean()) * (b - b.mean()))
        assert cov == pytest.approx(float(model.covariance(0, 1, h)), abs=0.03)
        means = [np.mean([f[i].mean() for f in z]) for i in range(2)]
        assert means == pytest.approx(model.means(), rel=0.05)
        return
    if combination == "sup":
        ev = [np.mean((f[0] <= t[0]) & (np.roll(f[1], -k, axis=0) <= t[1])) for f in z]
    else:
        ev = [np.mean((f[0] > t[0]) & (np.roll(f[1], -k, axis=0) > t[1])) for f in z]
    assert np.mean(ev) == pytest.approx(float(model.bivariate(0, 1, h, t[0], t[1])), abs=0.02)


def test_hybrid_tokens_against_realizations():
    """Fractions and covariances of the spheres and cylinders: ``C_ss`` reaches ``p_s`` at 0,
    which the book's answer (p. 554, one token over both points left out) does not."""
    model = HybridTokens(sphere_radius=1.0, cylinder_radius=0.7, sphere_coverage=0.4,
                         cylinder_coverage=0.5)  # fmt: skip
    ps, pc = model.fractions()
    k, res, size = 3, 48, 12.0
    h = k * size / res
    css, ccc, csc, frac = [], [], [], []
    for seed in range(8):
        s = model.generate(mg.Domain.cube(size, periodic=True), seed=seed)
        v = s.voxelize(shape=(res, res, res)).data
        frac.append(np.bincount(v.ravel(), minlength=3) / v.size)
        shifted = np.roll(v, -k, axis=0)  # horizontal: h along x
        css.append(np.mean((v == 1) & (shifted == 1)))
        ccc.append(np.mean((v == 2) & (shifted == 2)))
        csc.append(np.mean((v == 1) & (shifted == 2)))
    assert np.mean(frac, axis=0)[1:] == pytest.approx([ps, pc], abs=0.015)
    c = model.covariances(h)
    assert np.mean(css) == pytest.approx(float(c["ss"]), abs=0.012)
    assert np.mean(ccc) == pytest.approx(float(c["cc"]), abs=0.02)
    assert np.mean(csc) == pytest.approx(float(c["sc"]), abs=0.01)
    assert float(model.covariances(0.0)["ss"]) == pytest.approx(ps)
    book = (
        ps
        * ps
        * (1 - model._reduced(h, h)[0]) ** 2
        * np.exp(0.4 * model._reduced(h, h)[0] + 0.5 * model._reduced(h, h)[1])
    )
    assert np.mean(css) > float(book) + 0.02  # the book's answer misses the shared token


# -- own supports (§11.6.2–11.6.4) and multivariate alternate functions (§13.5) ---------------


def above_both(model, t, h=None):
    """``P(Z_1 > t_1, Z_2(x + h) > t_2)`` from the theory (at one point when ``h`` is None)."""
    if h is not None and model.combination != "sup":
        return float(model.bivariate(0, 1, h, t[0], t[1]))
    if model.combination != "sup":
        return model.joint_exceedance([t[0], t[1]])
    f1 = model.joint_distribution([t[0], None])
    f2 = model.joint_distribution([None, t[1]])
    f12 = model.joint_distribution(t) if h is None else float(model.bivariate(0, 1, h, *t))
    return 1.0 - f1 - f2 + f12


@pytest.mark.parametrize(
    "combination, supports",
    [("first", "own"), ("alternate", "common"), ("alternate", "own"), ("sup", "own")],
)
def test_own_supports_and_alternate_components(combination, supports):
    """Two components on the same germs, of supports of their own (independent radii) or
    alternate (deposits and pits): the joint law at a point and the cross bivariate law at
    two lags ((9.44), (11.132), (13.30)) against realizations."""
    extra = {"coverage": 1.0, "single_intensities": [0.0, 0.05]} if combination == "sup" else {}
    model = MultivariateFunction(radius=U, heights=(1.0, U), combination=combination,
                                 supports=supports, deposit_fraction=0.6,
                                 volume_fractions=(0.4, 0.3), **extra)  # fmt: skip
    zs, step = fields(model, 12 if combination == "sup" else 4, size=10.0, res=32)
    t = model.field_thresholds()
    up = [(np.stack([z[i] for z in zs]) > t[i]) for i in range(2)]
    assert abs(up[0].mean() - 0.4) < 0.03 and abs(up[1].mean() - 0.3) < 0.03
    assert abs((up[0] & up[1]).mean() - above_both(model, t)) < 0.02
    for k in (2, 5):
        emp = (up[0][..., :-k] & up[1][..., k:]).mean()
        assert abs(emp - above_both(model, t, k * step)) < 0.02, (k, emp)


def test_cylinders_of_random_heights_in_closed_form():
    """A point keeps the height of the last cylinder that covered it, or of the one that the
    alternate deposits and pits let it see: the laws are those of the heights themselves."""
    heights = U, {"type": "lognormal", "mean": 1.0, "std": 0.3}
    laws = [distribution_from_config(h) for h in heights]
    for supports in ("common", "own"):
        leaves = MultivariateFunction(radius=U, heights=heights, combination="first",
                                      supports=supports, primary="cylinder",
                                      thresholds=(1.0, 1.0))  # fmt: skip
        pits = MultivariateFunction(radius=U, heights=heights, combination="alternate",
                                    supports=supports, primary="cylinder", deposit_fraction=0.6,
                                    thresholds=(1.0, 1.0))  # fmt: skip
        top = pits.component(0).top_level
        for z in (0.25, 0.9, 1.1717):
            up = 0.6 * (1.0 - float(laws[0].cdf(z)))
            down = 0.4 * (1.0 - float(laws[0].cdf(top - z)))  # the pits that reach below z
            assert pits.joint_exceedance([z, None]) == pytest.approx(up / (up + down), abs=1e-9)
        for z1, z2 in ((0.913, 0.671), (1.1717, 1.303)):
            above = [1.0 - float(law.cdf(z)) for law, z in zip(laws, (z1, z2), strict=True)]
            assert leaves.joint_exceedance([z1, None]) == pytest.approx(above[0], abs=1e-9)
            assert leaves.joint_exceedance([None, z2]) == pytest.approx(above[1], abs=1e-9)
            if supports == "common":
                both = above[0] * above[1]
                assert leaves.joint_exceedance([z1, z2]) == pytest.approx(both, abs=1e-9)
                assert leaves.bivariate(0, 1, 0.0, z1, z2) == pytest.approx(both, abs=1e-9)
                higher = 1.0 - float(laws[1].cdf(max(z1, z2)))
                assert leaves.bivariate(1, 1, 0.0, z1, z2) == pytest.approx(higher, abs=1e-9)


@pytest.mark.parametrize("combination", ["first", "sup", "alternate"])
def test_the_fractions_of_the_components_add_up(combination):
    """The fraction of a component above its threshold is what the phases above it sum to, as asked
    where the thresholds are set by the fractions: for ``first``, those of the quantiles."""
    options = {"sup": {"coverage": 3.0}, "alternate": {"deposit_fraction": 0.6, "top": 2.0}}
    law = distribution_from_config(U)
    for asked in ({"thresholds": (0.93, 1.07)}, {"volume_fractions": (0.35, 0.2)}):
        model = MultivariateFunction(radius=U, heights=(U, U), combination=combination,
                                     primary="cylinder", **asked,
                                     **options.get(combination, {}))  # fmt: skip
        found = model.theory()
        for i, phases in ((1, (1, 3)), (2, (2, 3))):
            total = sum(found[f"phase_fraction_{k}"] for k in phases)
            assert total == pytest.approx(found[f"fraction_above_{i}"], abs=1e-12)
        if "volume_fractions" in asked:
            above = [found["fraction_above_1"], found["fraction_above_2"]]
            assert above == pytest.approx([0.35, 0.2], abs=1e-9)
        if combination == "first":
            share = [1.0 - float(law.cdf(t)) for t in model.field_thresholds()]
            assert share == pytest.approx([found["fraction_above_1"], found["fraction_above_2"]])


@pytest.mark.parametrize("supports", ["common", "own"])
@pytest.mark.parametrize("combination", ["first", "sup"])
def test_the_fractions_of_the_components_add_up_for_radii_with_a_long_tail(combination, supports):
    """Whatever the law of the radii, on supports of their own too: exactly for ``first``; for
    ``sup``, whose joint law is a sum over the shells of the largest support, to 3e-4."""
    options = {"sup": {"coverage": 1.5}, "first": {}}[combination]
    for radius in (LogNormal(1.0, 0.6), Gamma(1.0, 0.8)):
        model = MultivariateFunction(radius=radius, heights=(U, U), combination=combination,
                                     primary="cylinder", supports=supports,
                                     thresholds=(0.93, 1.07), **options)  # fmt: skip
        found = model.theory()
        for i, phases in ((1, (1, 3)), (2, (2, 3))):
            total = sum(found[f"phase_fraction_{k}"] for k in phases)
            within = 1e-12 if combination == "first" else 3e-4
            assert total == pytest.approx(found[f"fraction_above_{i}"], abs=within)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("primary", ["cylinder", "sphere"])
@pytest.mark.parametrize("combination", ["first", "sup", "alternate"])
def test_levels_below_and_above_every_value(combination, primary):
    """A function without negative values is above -1 at every point and never above infinity: the
    law of two points is that of the other one."""
    options = {"sup": {"coverage": 1.0}, "alternate": {"deposit_fraction": 0.6, "top": 1.5}}
    model = MultivariateFunction(radius=U, heights=(U, U), combination=combination,
                                 primary=primary, thresholds=(1.0, 1.0),
                                 **options.get(combination, {}))  # fmt: skip
    for i, h in ((0, 0.0), (0, 0.4), (1, 0.4)):
        alone = model.joint_distribution([0.9, None])
        if combination != "sup":  # P(Z > z_1, Z > z_2), and not at or below them
            alone = model.joint_exceedance([0.9, None])
        surely, never = (np.inf, -1.0) if combination == "sup" else (-1.0, np.inf)
        assert model.joint_distribution([-1.0, None]) == pytest.approx(0.0, abs=1e-12)
        for level, both in ((surely, alone), (surely * 2.0, alone), (never, 0.0)):
            for pair in ((level, 0.9), (0.9, level)):
                assert model.bivariate(0, i, h, *pair) == pytest.approx(both, abs=2e-3)


def test_recursion_of_the_first_germs_against_the_common_support():
    """The first germs touching the components backwards in time give the joint law of a
    dead leaves function of a common support (11.127) and the fractions of three phases."""
    model = MultivariateFunction(radius=U, heights=(1.0, U, 0.8), combination="first",
                                 volume_fractions=(0.4, 0.3, 0.5), rule="priority")  # fmt: skip
    t = model.field_thresholds()
    both = model.joint_exceedance([t[0], t[1], None])
    f = model.joint_distribution
    expected = 1.0 - f([t[0], None, None]) - f([None, t[1], None]) + f([t[0], t[1], None])
    assert abs(both - expected) < 2e-3
    own = MultivariateFunction(radius=U, heights=(1.0, U, 0.8), combination="alternate",
                               supports="own", volume_fractions=(0.4, 0.3, 0.5))  # fmt: skip
    assert abs(own.phase_fractions().sum() - 1.0) < 1e-9
    assert abs(own.joint_exceedance([own.field_thresholds()[0], None, None]) - 0.4) < 2e-3


def test_own_supports_round_trip_and_points():
    model = MultivariateFunction(radius=U, heights=(1.0, U), combination="alternate",
                                 supports="own", volume_fractions=(0.4, 0.3))  # fmt: skip
    s = model.generate(mg.Domain.cube(6.0, periodic=True), seed=2)
    assert s.radii.shape == (s.n_functions, 2) and not s.deposits.all()
    grid = Grid(s.domain, (12, 12, 12))
    c = [grid.centers(a) for a in range(3)]
    pts = np.stack(np.meshgrid(*c, indexing="ij"), -1).reshape(-1, 3)
    z = s._evaluate(grid)
    assert np.allclose(s.values_at(pts).reshape(z.shape), z)
    back = type(s)._from_geometry(s.domain, s._geometry())
    assert np.array_equal(back.values_at(pts), s.values_at(pts))
    with pytest.raises(ValueError):
        MultivariateFunction(radius=U, combination="sum", supports="own", coverage=1.0,
                             volume_fractions=(0.4, 0.3))  # fmt: skip
    with pytest.raises(ValueError):
        MultivariateFunction(radius=U, combination="alternate", coverage=1.0,
                             volume_fractions=(0.4, 0.3))  # fmt: skip


@pytest.mark.parametrize("supports", ["common", "own"])
def test_a_box_where_no_germ_falls(supports):
    """The components are zero there, and the realization is saved and read as any other."""
    model = MultivariateFunction(radius=0.1, heights=(1.0, 2.0, 1.0), coverage=1e-6,
                                 supports=supports, thresholds=(0.5, 0.5, 0.5))  # fmt: skip
    s = model.generate(mg.Domain.cube(1.0), seed=1)
    assert s.n_functions == 0 and s.n_components == 3
    for micro in (s, type(s).from_dict(json.loads(json.dumps(s.to_dict())))):
        assert not np.any(micro.values_at([[0.5, 0.5, 0.5]]))
        assert not np.any(micro.voxelize(8).data) and micro.n_phases == 8
