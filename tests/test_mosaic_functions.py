"""Mosaic random functions (Jeulin 2021, ch. 8) and the sums of Poisson mosaics: the law at a
point, the central covariance (8.14), (8.26), the third-order correlation (8.19), (8.22),
(8.27) and the laws of the supremum and the infimum along a segment (8.28)–(8.29), against
realizations; the same value of a cell on grids and at points, the round trip."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import Discrete, Gamma, Uniform
from morphogen.models import model_from_config
from morphogen.models.mosaic_functions import MosaicFunction, MosaicRandomFunction

SIZE = 10.0
SKEWED = Discrete((1.0, 2.0), (0.8, 0.2))  # E[(Z - EZ)^3] = 0.2 * 0.8 * 0.6 = 0.096


def domain(periodic=False):
    return mg.Domain.cube(SIZE, periodic=periodic)


def moments(model, offsets, n_real=12, n_pts=6000, periodic=False):
    """``E[Π_k (Z(x + o_k) - E Z)]`` over random ``x`` and realizations, for the offsets."""
    rng = np.random.default_rng(5)
    acc = []
    m = model.mean()
    for seed in range(n_real):
        s = model.generate(domain(periodic), seed=seed)
        x = rng.uniform(2.0, SIZE - 2.0, (n_pts, 3))
        prod = np.ones(n_pts)
        for o in offsets:
            prod *= s.values_at(x + np.asarray(o, dtype=float)) - m
        acc.append(prod.mean())
    return float(np.mean(acc)), float(np.std(acc) / np.sqrt(n_real))


def test_law_at_a_point_and_covariance():
    """``G`` at a point and ``W_2(h) = D^2[Z] exp(-λ |h|)``, ``λ = γ / 2`` (8.14), (8.22)."""
    model = MosaicFunction(surface_densities=(2.0,), values=(Gamma(1.0, 0.5),), thresholds=(1.2,))
    s = model.generate(domain(), seed=3)
    z = s.values_at(np.random.default_rng(1).uniform(0, SIZE, (40000, 3)))
    assert set(np.unique(s.phases_at(np.array([[1.0, 1.0, 1.0]])))) <= {0, 1}
    assert abs(np.mean(z) - model.mean()) < 0.1
    for h in (0.5, 1.5):
        w, err = moments(model, [(0, 0, 0), (h, 0, 0)])
        assert abs(w - float(model.covariance(h))) < 3 * err + 0.01, (h, w, err)
    assert np.isclose(float(model.same_cell(np.array([1.0, 0, 0]))), np.exp(-1.0))


def test_third_order_of_a_skewed_law():
    """``W_3(h_1, h_2) = s(h_1, h_2) E[(Z - E Z)^3]``: the halved perimeter of the triangle
    of the three points (8.19), (8.22)."""
    model = MosaicFunction(surface_densities=(2.0,), values=(SKEWED,), volume_fraction=0.2)
    assert np.isclose(model.third_central(), 0.096)
    h1, h2 = (0.8, 0.0, 0.0), (0.0, 0.6, 0.0)
    w3, err = moments(model, [(0, 0, 0), h1, h2], n_real=16)
    expected = float(model.third_order(np.array(h1), np.array(h2)))
    assert np.isclose(expected, 0.096 * np.exp(-0.5 * (0.8 + 0.6 + 1.0)))
    assert abs(w3 - expected) < 3 * err + 0.003, (w3, expected, err)


def test_sum_of_mosaics_planes_normal_to_the_axes():
    """Two Poisson cuboid mosaics summed: ``W_2 = Σ D^2[Z_i] r_i(h)`` (8.26) and ``W_3 = Σ
    E[(Z_i - E Z_i)^3] s_i`` (8.27); a periodic box."""
    model = MosaicFunction(surface_densities=(1.0, 4.0), values=(SKEWED, Uniform(0.0, 1.0)),
                           axes=(1.0, 1.0, 1.0), phase_fractions=(0.3, 0.4, 0.3))  # fmt: skip
    assert model.supports_periodic and model.n_phases == 3
    h = np.array([0.9, 0.3, 0.0])
    r1, r2 = np.exp(-(1.0 / 3) * 1.2), np.exp(-(4.0 / 3) * 1.2)
    assert np.isclose(float(model.covariance(h)), 0.16 * r1 + r2 / 12.0)
    w, err = moments(model, [(0, 0, 0), h], n_real=16, periodic=True)
    assert abs(w - float(model.covariance(h))) < 3 * err + 0.01
    th = model.theory()
    assert abs(sum(th[f"phase_{k}_fraction"] for k in range(3)) - 1.0) < 1e-9
    assert abs(th["phase_1_fraction"] - 0.4) < 0.01


def test_supremum_and_infimum_along_segments():
    """``P(Z^∨(l) < z) = G(z) exp(-λ l (1 - G(z)))`` and ``P(Z^∧(l) ≥ z) = T(z) exp(-λ l G(z))``
    along x for planes normal to the axes (8.28)–(8.29)."""
    model = MosaicFunction(surface_densities=(3.0,), values=(Uniform(0.0, 1.0),),
                           axes=(1.0, 1.0, 1.0), volume_fraction=0.5)  # fmt: skip
    rng = np.random.default_rng(2)
    length, z, sup, inf = 1.5, 0.6, [], []
    t = np.linspace(0.0, length, 120)
    for seed in range(10):
        s = model.generate(domain(), seed=seed)
        x0 = rng.uniform(0.0, SIZE - length, (800, 3))
        pts = x0[:, None, :] + t[None, :, None] * np.array([1.0, 0.0, 0.0])
        v = s.values_at(pts.reshape(-1, 3)).reshape(len(x0), len(t))
        sup.append(np.mean(v.max(axis=1) < z))
        inf.append(np.mean(v.min(axis=1) >= z))
    assert abs(np.mean(sup) - float(model.segment_supremum(length, z))) < 0.03
    assert abs(np.mean(inf) - float(model.segment_infimum(length, z))) < 0.03


def test_cells_keep_their_values_on_grids_points_and_round_trip():
    model = MosaicFunction(surface_densities=(1.5,), values=(SKEWED,), volume_fraction=0.2)
    s = model.generate(domain(), seed=4)
    grid = s.grid((16, 16, 16))
    c = [grid.centers(a) for a in range(3)]
    pts = np.stack(np.meshgrid(*c, indexing="ij"), -1).reshape(-1, 3)
    f = s.field(grid=grid).data
    assert np.allclose(s.values_at(pts).reshape(f.shape), f, atol=1e-6)
    back = MosaicRandomFunction._from_geometry(s.domain, s._geometry())
    assert np.array_equal(back.values_at(pts), s.values_at(pts))
    assert np.array_equal(s.voxelize(grid=grid).data, (f > s.thresholds[0]).astype(np.uint8))
    periodic = MosaicFunction(surface_densities=(1.0,), axes=(1.0, 0.0, 1.0), thresholds=(0.5,))
    sp = periodic.generate(domain(True), seed=1)
    a = sp.values_at(np.array([[0.2, 3.0, 4.0], [0.2 + SIZE, 3.0 - SIZE, 4.0]]))
    assert a[0] == a[1]


def test_config_and_errors():
    m = model_from_config({"type": "mosaic_function", "surface_densities": [1.0, 2.0],
                           "values": [{"type": "uniform", "low": 0, "high": 1}],
                           "volume_fraction": 0.4})  # fmt: skip
    assert m.n_terms == 2 and np.isclose(m.variance(), 2.0 / 12.0)
    with pytest.raises(ValueError):
        MosaicFunction(surface_densities=(1.0,), thresholds=(0.5,), volume_fraction=0.2)
    with pytest.raises(ValueError):
        MosaicFunction(surface_densities=(1.0, 2.0), values=(SKEWED,) * 3, volume_fraction=0.2)
    with pytest.raises(ValueError):
        MosaicFunction(volume_fraction=0.3).generate(domain(True))
    with pytest.raises(NotImplementedError):
        m.bivariate(1.0, 0.5, 0.5)
