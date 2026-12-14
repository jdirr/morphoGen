"""Colour dead leaves whose intensities vary in time: the coverage and the germination in a
melt (Jeulin 2021, §11.4.1-11.4.3)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import Constant, Uniform
from morphogen.models.colour_leaves import ColourDeadLeaves

RADII = (Constant(1.0), Uniform(0.4, 0.8))


def model(order, exponents=(0.0, 3.0), coverages=(1.5, 2.0)):
    return ColourDeadLeaves(phase_radius=RADII, coverages=coverages, time_exponents=exponents,
                            order=order)  # fmt: skip


@pytest.mark.parametrize("order", ["germination", "coverage"])
def test_closed_forms_are_consistent(order):
    m = model(order)
    h = np.linspace(0.0, 2.5, 11)
    p = m.fractions()
    assert p.sum() == pytest.approx(1.0)
    assert p[-1] == pytest.approx(np.exp(-3.5))  # the liquid: no leaf over the point
    for i in range(3):
        rows = sum(m.covariance(h, i, j) for j in range(3))
        np.testing.assert_allclose(rows, p[i], atol=1e-5)  # one quadrature
        np.testing.assert_allclose(m.covariance(0.0, i), p[i], atol=1e-5)
        for j in range(3):
            np.testing.assert_allclose(m.covariance(h, i, j), m.covariance(h, j, i), atol=1e-9)
    np.testing.assert_allclose(m.covariance(2.5, 0, 1), p[0] * p[1], atol=1e-6)  # independent


def test_constant_rates_give_one_tessellation_and_the_homogeneous_forms():
    """Constant intensities: the two orders agree, (11.38) and (11.42)."""
    a, b = model("germination", (0.0, 0.0)), model("coverage", (0.0, 0.0))
    h = np.linspace(0.0, 2.0, 9)
    np.testing.assert_allclose(a.fractions(), b.fractions(), atol=1e-6)
    np.testing.assert_allclose(a.covariance(h, 0, 1), b.covariance(h, 0, 1), atol=1e-6)
    c = np.array([1.5, 2.0])
    pi = c / c.sum()  # (11.39)
    np.testing.assert_allclose(b.fractions()[:2], pi * (1.0 - np.exp(-c.sum())), atol=1e-6)
    ri = b.reduced_covariogram(h)
    r = (c[:, None] * ri).sum(axis=0) / c.sum()
    q_h, q_0 = np.exp(-c.sum() * (2.0 - r)), np.exp(-c.sum())
    for i in range(2):
        first = pi[i] * (ri[i] + 2.0 * pi[i] * (1.0 - ri[i])) / (2.0 - r) * (1.0 - q_h)
        second = 2.0 * pi[i] ** 2 * (1.0 - ri[i]) / np.maximum(1.0 - r, 1e-12) * (q_0 - q_h)
        c_ii = first - second
        np.testing.assert_allclose(b.covariance(h[1:], i), c_ii[1:], atol=2e-6)


def test_the_order_weighs_the_early_or_the_late_leaves():
    germ, cov = model("germination").fractions(), model("coverage").fractions()
    assert germ[0] > 0.6 > 0.3 > cov[0]  # phase 1 falls late: seen from above
    assert germ[2] == pytest.approx(cov[2])


@pytest.mark.parametrize("order", ["germination", "coverage"])
def test_realizations(order):
    m = model(order)
    domain = mg.Domain.cube(6.0, periodic=True)
    rng = np.random.default_rng(1)
    fr, c01 = [], []
    for seed in range(12):
        micro = m.generate(domain, seed=seed)
        x = domain.lower + rng.random((3000, 3)) * domain.lengths
        p = micro.cell_phases[micro.leaf_of(x)]
        q = micro.cell_phases[micro.leaf_of((x + np.array([1.0, 0.0, 0.0])) % 6.0)]
        fr.append(np.bincount(p, minlength=3) / len(p))
        c01.append(np.mean((p == 0) & (q == 1)))
    np.testing.assert_allclose(np.mean(fr, axis=0), m.fractions(), atol=0.025)
    assert np.mean(c01) == pytest.approx(float(m.covariance(1.0, 0, 1)[0]), abs=0.02)


def test_parameters():
    with pytest.raises(ValueError, match="order"):
        model("melt")
    with pytest.raises(ValueError, match="one value per phase"):
        ColourDeadLeaves(phase_radius=RADII, coverages=(1.0,), time_exponents=(0.0, 0.0))
    with pytest.raises(ValueError, match="non-negative"):
        model("coverage", (-0.5, 0.0))
    t = model("germination").theory()
    assert t["volume_fraction"] == t["fraction_1"]
    assert set(model("coverage").active_phases()) == {0, 1, 2}
