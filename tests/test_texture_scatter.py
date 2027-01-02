"""The scatter of finite numbers of grains and the textures of a given stiffness: against
draws, finite differences of the schemes, and a scan of linear programs."""

import math

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from scipy.special import ndtri

from morphogen.homogenization.materials import rotate_stiffness
from morphogen.homogenization.polycrystal import fibre_texture, self_consistent
from morphogen.homogenization.texture_scatter import (
    SCHEMES,
    design_texture,
    effective_grains,
    product_covariance,
    property_of,
    sampling_covariance,
    texture_closure,
    texture_scatter,
)
from morphogen.orientations import matrix_to_euler


def _cubic(c11, c12, c44):
    c = np.diag([c11 - c12] * 3 + [c44] * 3).astype(float)
    c[:3, :3] += c12
    return c


COPPER = _cubic(168.4, 121.4, 75.4)


@pytest.fixture(scope="module")
def grains():
    """The stiffnesses of 120 random orientations of copper."""
    g = Rotation.random(120, random_state=1).as_matrix()
    return rotate_stiffness(COPPER, matrix_to_euler(g))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_influences_are_the_derivatives_of_the_estimates(grains, scheme):
    w = np.random.default_rng(0).random(120)
    law = texture_scatter(grains, w, scheme=scheme)
    w = law.weights
    assert np.abs(np.einsum("n,nij->ij", w, law.influences)).max() < 1e-7
    e = 1e-5
    for i in (0, 77):
        sides = []
        for s in (e, -e):
            shifted = (1.0 - s) * w
            shifted[i] += s
            if scheme == "self-consistent":
                sides.append(self_consistent(grains, shifted, tol=1e-14).stiffness)
            else:
                sides.append(texture_scatter(grains, shifted, scheme=scheme).stiffness)
        slope = (sides[0] - sides[1]) / (2.0 * e)
        np.testing.assert_allclose(law.influences[i], slope, atol=1e-6 * np.abs(slope).max())


def test_the_scatter_of_draws_of_grains(grains):
    """The estimates of 1200 draws of 80 grains each: their standard deviations within four
    of their own errors (2 %) for Voigt's mean, exact; the self-consistent scheme within
    the first order in 1 / N too."""
    rng = np.random.default_rng(1)
    drawn = rng.integers(0, 120, (1200, 80))
    voigt = grains[drawn].mean(axis=1).std(axis=0)
    law = texture_scatter(grains, scheme="voigt")
    np.testing.assert_allclose(voigt[:3, :3], law.std(80)[:3, :3], rtol=0.08)
    found = [self_consistent(grains[i], tol=1e-6, nodes=(4, 16)).stiffness for i in drawn[:400]]
    law = texture_scatter(grains)
    np.testing.assert_allclose(np.std(found, axis=0)[:3, :3], law.std(80)[:3, :3], rtol=0.16)
    young = np.std([property_of(c, "E1") for c in found])
    assert young == pytest.approx(law.property("E1")[1] / math.sqrt(80), rel=0.16)


def test_grains_of_unequal_volumes():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert effective_grains(v) == pytest.approx(100.0 / 30.0)
    assert effective_grains(np.ones(7)) == pytest.approx(7.0)
    q = np.random.default_rng(2).standard_normal((200_000, 4))
    assert (q @ v / v.sum()).std() ** 2 == pytest.approx(1.0 / effective_grains(v), rel=0.02)


def test_the_covariance_of_uncertain_textures_and_crystals():
    """The exact formula against 400,000 draws, and against Voigt's mean of certain
    crystals."""
    rng = np.random.default_rng(3)
    n = 5
    a, p = np.full(n, 1.0 / n), rng.uniform(100.0, 200.0, (2, n))
    la = 0.03 * rng.standard_normal((n, n))
    lp = 6.0 * rng.standard_normal((2 * n, 2 * n))
    full = (lp @ lp.T).reshape(2, n, 2, n).transpose(0, 2, 1, 3)
    exact = product_covariance(a, la @ la.T, p, full)
    da = a + rng.standard_normal((400_000, n)) @ la.T
    dp = p + (rng.standard_normal((400_000, 2 * n)) @ lp.T).reshape(-1, 2, n)
    sampled = np.cov(np.einsum("mi,mri->mr", da, dp).T)
    np.testing.assert_allclose(sampled, exact, rtol=0.02)


def test_the_covariance_of_voigt_means_is_that_of_the_shares(grains):
    law = texture_scatter(grains, scheme="voigt")
    p = np.stack([grains[:, 0, 0], grains[:, 0, 1]])
    c = product_covariance(law.weights, sampling_covariance(law.weights, 50), p)
    full = law.covariance(50)
    assert c[0, 0] == pytest.approx(full[0, 0, 0, 0], rel=1e-10)
    assert c[0, 1] == pytest.approx(full[0, 0, 0, 1], rel=1e-10)


def test_the_number_of_grains_for_an_error(grains):
    law = texture_scatter(grains)
    n = law.grains_for("E1", 0.02)
    value, one = law.property("E1")
    assert one / math.sqrt(n) == pytest.approx(0.02 * value)
    assert law.std(4.0)[0, 0] == pytest.approx(0.5 * law.std(1.0)[0, 0])


def test_the_closure_of_two_components(grains):
    """The hull holds the mean of any texture, and its corners are single crystals."""
    corners, index = texture_closure(grains, "C11", "C22")
    np.testing.assert_array_equal(corners[:, 0], grains[index, 0, 0])
    w = np.random.default_rng(4).dirichlet(np.full(120, 0.05))
    point = np.array([w @ grains[:, 0, 0], w @ grains[:, 1, 1]])
    edges = np.roll(corners, -1, axis=0) - corners
    side = edges[:, 0] * (point - corners)[:, 1] - edges[:, 1] * (point - corners)[:, 0]
    assert np.all(side >= -1e-9)
    # C12 - C66 is the same in every orientation of a cubic crystal: a segment, and its two ends
    ends, index = texture_closure(grains, "C12", "C66")
    assert sorted(index) == sorted((np.argmin(grains[:, 0, 1]), np.argmax(grains[:, 0, 1])))
    assert np.ptp(ends[:, 0] - ends[:, 1]) < 1e-9 * COPPER[0, 0]
    assert len(texture_closure(grains[:1], "C11", "C22")[0]) == 1


@pytest.mark.parametrize(("bound", "count"), [(224.0, 30), (228.0, 30), (228.0, 1000)])
def test_the_texture_of_parts_of_few_grains_is_the_global_optimum(grains, bound, count):
    """Voigt's mean: for a given mean of ``C22`` its variance is linear in the shares, so a
    scan of linear programs over that mean gives the global optimum."""
    p, q = grains[:, 0, 0], grains[:, 1, 1]
    bound = min(bound, q.max() - 2.0)
    beta = -ndtri(0.01) / math.sqrt(count)
    best = -math.inf
    for m in np.linspace(bound, q.max(), 300):
        r = linprog(-p, A_ub=[q**2], b_ub=[m * m + ((m - bound) / beta) ** 2],
                    A_eq=[np.ones(120), q], b_eq=[1.0, m])  # fmt: skip
        if r.status == 0:
            best = max(best, -r.fun)
    d = design_texture(grains, "C11", {"C22": (bound, None)}, grains=count, scheme="voigt")
    assert d.feasible
    assert d.value == pytest.approx(best, rel=3e-3)
    mean, sd = d.properties["C22"]
    assert mean + ndtri(0.01) * sd >= bound * (1.0 - 1e-5)


@pytest.mark.parametrize("scheme, count", [("voigt", 20), ("voigt", 100), ("hill", 20)])
def test_the_texture_of_parts_of_few_grains_is_a_local_optimum(grains, scheme, count):
    """A modulus held in 95 % of the parts: no small change of the shares that keeps it raises the
    objective, along slopes measured by differences."""
    c, n, bound = grains[:40], 40, 135.0
    options = {"scheme": scheme, "grains": count, "failure": 0.05}
    d = design_texture(c, "G12", {"E1": (bound, None)}, **options)
    assert d.feasible

    def told(x):
        law = texture_scatter(c, x, scheme=scheme)
        mean, one = law.property("E1")
        return np.array([law.property("G12")[0], mean + ndtri(0.05) * one / math.sqrt(count)])

    x, e, step = d.weights, 1e-5, 2e-3
    here = told(x)
    slope = np.array([(told((1 - e) * x + e * np.eye(n)[i]) - here) / e for i in range(n)])
    r = linprog(np.r_[-slope[:, 0], slope[:, 0]], b_ub=[step, here[1] - bound],
                A_ub=np.vstack([np.ones(2 * n), np.r_[-slope[:, 1], slope[:, 1]]]),
                A_eq=np.r_[np.ones(n), -np.ones(n)][None], b_eq=[0.0],
                bounds=[(0, None)] * n + [(0, v) for v in x])  # fmt: skip
    assert r.status == 0 and -r.fun < 5e-5 * here[0]


@pytest.mark.parametrize("high", [None, 0.0])
@pytest.mark.parametrize("objective, held", [("C11", "C16"), ("C11", "C34"), ("C26", "C34")])
def test_couplings_that_are_zero_in_the_mean(grains, objective, held, high):
    """Bounds of zero, and an objective near it, such as the couplings of a mean: Voigt's mean
    without grains is linear in the shares, and the linear program gives the optimum."""
    d = design_texture(grains, objective, {held: (0.0, high)}, scheme="voigt")
    p, q = (np.array([property_of(x, k) for x in grains]) for k in (objective, held))
    r = linprog(-p, A_ub=np.array([-q, q])[: 1 if high is None else 2],
                b_ub=np.zeros(1 if high is None else 2), A_eq=np.ones((1, len(p))),
                b_eq=[1.0])  # fmt: skip
    assert d.feasible and d.value == pytest.approx(-r.fun, rel=1e-5)


def test_a_coupling_that_the_symmetry_of_the_sample_cancels():
    """Components of four orientations, images of one another by the two-fold axes: their C16 is
    zero to round-off, and to ask for zero asks for nothing."""
    g = Rotation.random(30, random_state=0).as_matrix()
    axes = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    c = rotate_stiffness(COPPER, matrix_to_euler(np.concatenate([g @ np.diag(d) for d in axes])))
    mix = np.tile(np.eye(30), 4) / 4.0
    assert np.abs(np.einsum("mn,n->m", mix, c[:, 0, 5])).max() < 1e-12 < np.abs(c[:, 0, 5]).max()
    free = design_texture(c, "C11", {"C22": (200.0, None)}, components=mix, scheme="voigt")
    held = {"C22": (200.0, None), "C16": (0.0, 0.0)}
    d = design_texture(c, "C11", held, components=mix, scheme="voigt")
    assert d.feasible and d.value == pytest.approx(free.value, rel=1e-6)


def test_a_bound_just_below_a_property_without_scatter(grains):
    """Every texture of a cubic crystal has the same bulk modulus, 137.0667 GPa, in every grain:
    a bound of 137.05 holds in parts of any number of grains."""
    d = design_texture(grains, "C11", {"K": (137.05, None)}, scheme="voigt", grains=30)
    assert d.feasible and d.properties["K"] == pytest.approx((137.0 + 1.0 / 15.0, 0.0), abs=1e-9)


def test_bounds_that_take_many_programs(grains, caplog):
    """Two Young's moduli that a texture can have at once: found within the programs allowed by
    default, and a warning where they are too few."""
    bounds = {"E2": (153.6, None), "E3": (150.0, None)}
    d = design_texture(grains, "G12", bounds, scheme="voigt")
    assert d.feasible and d.value == pytest.approx(67.3567, rel=1e-4) and not caplog.text
    d = design_texture(grains, "G12", bounds, scheme="voigt", max_programs=20)
    assert not d.feasible and "raise max_programs" in caplog.text


def test_a_self_consistent_texture(grains):
    """The bounds on the means hold for the scheme itself, and no mixture of the texture
    found with one more orientation does better at the first order."""
    bounds = {"E2": (130.0, None), "E3": (130.0, 150.0)}
    d = design_texture(grains, "E1", bounds)
    assert d.feasible
    again = self_consistent(grains, d.weights, nodes=(8, 32)).stiffness
    assert property_of(again, "E1") == pytest.approx(d.value, rel=1e-7)
    assert property_of(again, "E2") >= 130.0 * (1.0 - 1e-5)
    assert 130.0 * (1.0 - 1e-5) <= property_of(again, "E3") <= 150.0 * (1.0 + 1e-5)
    assert d.value > texture_scatter(grains).property("E1")[0] + 10.0


def test_a_mixture_of_fibres():
    """Two fibres along the axis 3: the share of <111> that brings E3 to a value between
    those of the two."""
    parts = [fibre_texture(x, spread=0.0) for x in ([1, 1, 1], [1, 0, 0])]
    c = np.concatenate([rotate_stiffness(COPPER, e) for e, _ in parts])
    n = len(parts[0][1])
    mix = np.zeros((2, 2 * n))
    mix[0, :n], mix[1, n:] = parts[0][1], parts[1][1]
    d = design_texture(c, "E3", {"E3": (None, 120.0)}, components=mix)
    assert d.feasible and d.value == pytest.approx(120.0, rel=1e-4)
    assert 0.0 < d.shares[0] < 1.0


def test_refusals(grains):
    with pytest.raises(ValueError, match="scheme"):
        texture_scatter(grains, scheme="sachs")
    with pytest.raises(ValueError, match="property"):
        property_of(COPPER, "E7")
    with pytest.raises(ValueError, match="components"):
        design_texture(grains, "C11", components=np.ones((2, 3)))
    with pytest.raises(ValueError, match="C11"):
        texture_closure(grains, "E1", "C22")
