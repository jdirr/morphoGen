"""Boolean aggregates of boxes (Jeulin 2021, exercise 14.3.1, (14.72)-(14.74))."""

import math

import numpy as np
import pytest
from scipy import ndimage

import morphogen as mg
from morphogen.models.box_aggregates import BoxAggregates, _overlap, ramp_integral


def direct(m, box, n=2001):
    """(14.33): the integral of ``1 - exp(-θ μ(B' ∩ (A' ⊕ Ǩ)_x))`` on a grid."""
    a, b = m._edges()
    c = np.asarray(box, dtype=float)[: len(a)]
    axes = []
    for i in range(len(a)):
        half = 0.5 * (a[i] + c[i] + b[i])
        x = np.linspace(-half, half, n)
        axes.append((x, _overlap(x, a[i] + c[i], b[i])))
    u = axes[0][1]
    for _, f in axes[1:]:
        u = np.multiply.outer(u, f)
    out = 1.0 - np.exp(-m.grain_intensity * u)
    for x, _ in axes[::-1]:
        out = np.trapezoid(out, x, axis=-1)
    return float(out)


@pytest.mark.parametrize(
    ("dimension", "edges", "germs"),
    [
        (2, (0.8, 0.4), (0.6, 0.3)),
        (2, (0.5, 0.5), (0.9, 0.2)),
        (3, (0.8, 0.4, 0.5), (0.6, 0.3, 0.7)),
    ],
)
def test_dilated_measure_against_the_quadrature(dimension, edges, germs):
    m = BoxAggregates(edges=edges, germ_edges=germs, grain_intensity=30.0, dimension=dimension)
    n = 2001 if dimension == 2 else 301
    for box in ((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.1, 0.3, 0.2)):
        assert m.dilated_measure(box) == pytest.approx(direct(m, box, n), rel=2e-4)


def test_equal_grains_and_germ_boxes_give_14_74():
    ax, ay, theta = 0.5, 0.3, 25.0
    m = BoxAggregates(edges=(ax, ay), germ_edges=(ax, ay), grain_intensity=theta)
    lam = theta * ax * ay
    n = np.arange(1, 80)
    series = float(np.sum((-lam) ** n / (n * np.array([math.factorial(k) for k in n], float))))
    for cx, cy in ((0.0, 0.0), (0.2, 0.1)):
        expected = ((2 * ax + cx) * (2 * ay + cy) - cx * cy * math.exp(-lam)
                    - 2 / theta * (1 - math.exp(-lam)) * (cx / ax + cy / ay)
                    + 4 / theta * series)  # fmt: skip
        assert m.dilated_measure((cx, cy)) == pytest.approx(expected, rel=1e-9)


def test_limits_and_identities():
    assert ramp_integral(3, 2.0) == pytest.approx(
        sum((-2.0) ** k / (math.factorial(k) * (k + 1) ** 3) for k in range(60))
    )
    dense = BoxAggregates(edges=(0.8, 0.4), germ_edges=(0.6, 0.3), grain_intensity=1e7)
    assert dense.dilated_measure((0.1, 0.2)) == pytest.approx(1.5 * 0.9, rel=1e-3)  # B' ⊕ A' ⊕ K
    sparse = BoxAggregates(edges=(0.8, 0.4), germ_edges=(0.6, 0.3), grain_intensity=1e-4)
    one = 1e-4 * 0.18 * (0.9 * 0.6)  # θ μ(B') μ(A' ⊕ K): at most one grain
    assert sparse.dilated_measure((0.1, 0.2)) == pytest.approx(one, rel=1e-3)
    m = BoxAggregates(edges=(0.8, 0.4), germ_edges=(0.6, 0.3), grain_intensity=30.0)
    c = m.covariance([0.0, 5.0])
    assert c[0] == pytest.approx(0.3, abs=2e-3) and c[1] == pytest.approx(0.09, abs=1e-6)
    assert m.capacity((0.0, 0.0)) == pytest.approx(0.3)


def test_planar_realizations():
    m = BoxAggregates(edges=(0.8, 0.4), germ_edges=(0.6, 0.3), grain_intensity=30.0)
    domain = mg.Domain(size=(16.0, 16.0, 0.05), periodic=True)
    vs, js = 16.0 / 512, np.array([0, 8, 16])
    fr, seg, cx = [], np.zeros(3), np.zeros(3)
    for seed in range(3):
        ph = m.generate(domain, seed=seed).voxelize((512, 512, 1)).data[:, :, 0] == 1
        pore = (~ph).astype(np.uint8)
        fr.append(ph.mean())
        seg += [ndimage.minimum_filter(pore, size=(j + 1, 1), mode="wrap").mean() / 3 for j in js]
        cx += [np.mean(ph & np.roll(ph, -j, axis=0)) / 3 for j in js]
    assert np.mean(fr) == pytest.approx(0.3, abs=0.03)
    expected = [1.0 - m.capacity((j * vs, 0.0)) for j in js]
    np.testing.assert_allclose(seg - seg[0], np.array(expected) - expected[0], atol=0.01)
    np.testing.assert_allclose(cx - cx[0], m.covariance(js * vs) - 0.3, atol=0.01)


def test_boxes_in_space():
    m = BoxAggregates(edges=(0.8, 0.4, 0.5), germ_edges=(0.6, 0.3, 0.7), grain_intensity=30.0,
                      dimension=3, volume_fraction=0.3)  # fmt: skip
    micro = m.generate(mg.Domain.cube(5.0, periodic=True), seed=1)
    assert micro.voxelize(80).data.mean() == pytest.approx(0.3, abs=0.04)
    assert m.theory()["grains_per_aggregate"] == pytest.approx(30.0 * 0.6 * 0.3 * 0.7)


def test_parameters():
    with pytest.raises(ValueError, match="dimension"):
        BoxAggregates(dimension=1)
    with pytest.raises(ValueError, match="germ_edges"):
        BoxAggregates(germ_edges=(0.5,))
    with pytest.raises(ValueError, match="volume fraction or the intensity"):
        BoxAggregates(volume_fraction=None)
    assert BoxAggregates(volume_fraction=None, intensity=2.0).theta == 2.0
