"""Multivariate random functions (Jeulin 2021, §9.14, §11.6, §15.2–15.5) and the hybrid tokens
of spheres and cylinders (exercise 15.12.3): their laws at a point and between two points
against realizations, the independence of single germs, the rules of the phases."""

import numpy as np
import pytest

import morphogen as mg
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
