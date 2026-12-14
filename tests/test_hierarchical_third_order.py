"""The third order of the hierarchical Boolean model: the trivariate law and the third
central correlation function (Jeulin 2021, exercise 6.15.2, iv-v)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.models import model_from_config

TESS = {"type": "poisson_mosaic", "surface_density": 1.5, "phase_fractions": [0.5, 0.5]}


def model(tessellation=TESS, radius=0.4, law=None):
    law = {"type": "uniform", "low": 0.5, "high": 3.0} if law is None else law
    return model_from_config({"type": "hierarchical_boolean", "tessellation": tessellation,
                              "radius": radius, "occupancy": 0.6, "intensity": law})  # fmt: skip


def test_triple_union_of_the_spheres():
    m = model()
    h1, h2 = np.array([0.3, 0.0, 0.0]), np.array([0.1, 0.25, 0.1])
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.5, 1.0, (1_000_000, 3))
    d = [np.linalg.norm(pts - c, axis=1) for c in (np.zeros(3), h1, h2)]
    mc = np.mean(np.minimum.reduce(d) < 0.4) * 1.5**3
    assert m.triple_union(h1, h2) == pytest.approx(mc, abs=0.004)
    assert m.triple_union(h1, np.zeros(3)) == pytest.approx(float(m._union(0.3)), rel=1e-4)
    lens = 2 * m._grain_volume() - float(m._union(0.3))
    # aligned: the lens of the outer spheres lies in the middle one
    assert m.triple_union(h1, 2 * h1) == pytest.approx(3 * m._grain_volume() - 2 * lens, rel=1e-4)


def test_trivariate_law_and_central_correlation():
    m = model(law=1.5)  # one intensity in the occupied cells (the identities hold for any)
    q = 1.0 - m.theory()["volume_fraction"]
    h1, h2 = np.array([0.3, 0.0, 0.0]), np.array([0.1, 0.25, 0.1])
    assert m.trivariate(h1, h1) == pytest.approx(float(m.complement_covariance(0.3)), abs=1e-6)
    assert m.trivariate(np.zeros(3), h2) == pytest.approx(
        float(m.complement_covariance(np.linalg.norm(h2))), abs=1e-6)  # fmt: skip
    assert m.trivariate(np.zeros(3), np.zeros(3)) == pytest.approx(q, abs=1e-5)
    pairs = [float(m.complement_covariance(np.linalg.norm(v))) for v in (h1, h2, h2 - h1)]
    w3 = m.trivariate(h1, h2) - q * sum(pairs) + 2 * q**3  # E Π (1_Ac(x_i) - q)
    assert m.central_correlation(h1, h2) == pytest.approx(w3, abs=1e-9)
    assert m.central_correlation(h1, h2, contrast=2.0) == pytest.approx(8 * w3, abs=1e-9)
    p = 1.0 - q
    assert m.central_correlation([0.3, 0, 0]) == pytest.approx(float(m.covariance(0.3)) - p * p)
    s = m.same_cell_triple(h1, h2)
    perimeter = 0.3 + np.linalg.norm(h2) + np.linalg.norm(h2 - h1)
    assert s == pytest.approx(np.exp(-1.5 * perimeter / 4))
    stit = model({"type": "stit_tessellation", "surface_density": 1.5,
                  "phase_fractions": [0.5, 0.5]})  # fmt: skip
    assert stit.same_cell_triple(h1, h2) == pytest.approx(s)
    voronoi = model({"type": "voronoi", "intensity": 0.05, "phase_fractions": [0.5, 0.5]})
    with pytest.raises(NotImplementedError):
        voronoi.trivariate(h1, h2)


def test_realizations():
    m = model()
    q = 1.0 - m.theory()["volume_fraction"]
    h1, h2 = np.array([0.3, 0.0, 0.0]), np.array([0.1, 0.25, 0.1])
    rng = np.random.default_rng(3)
    est = np.zeros(2)
    for seed in range(4):
        micro = m.generate(mg.Domain.cube(10.0, periodic=False), seed=seed)
        x = rng.uniform(0.5, 8.5, (20000, 3))
        a = [~micro.contains(x + v) for v in (np.zeros(3), h1, h2)]
        est += [np.mean(a[0] & a[1] & a[2]) / 4, np.mean(np.prod([b - q for b in a], 0)) / 4]
    assert est[0] == pytest.approx(m.trivariate(h1, h2), abs=0.025)
    assert est[1] == pytest.approx(m.central_correlation(h1, h2), abs=0.005)
