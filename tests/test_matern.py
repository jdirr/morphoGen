"""Matérn's hard-core processes (Jeulin 2021, §5.4, definitions i and ii) as methods of the
hard-core spheres: the intensities after thinning, their limits, and the pair correlation
functions of Stoyan & Stoyan against realizations."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.models import HardcoreSpheres
from morphogen.models.hardcore import matern_fraction, matern_thinning


def test_intensities_and_limits():
    """``λ = θ e^(-θV)`` (I) and ``(1 - e^(-θV))/V`` (II); the fractions of spheres at
    most ``1/(8e)`` and ``1/8``; a thinning that leaves no pair within the hard core."""
    d, r = 1.0, 0.5
    v = 4.0 / 3.0 * math.pi
    assert matern_fraction(1.0 / v, d, r, "matern_i") == pytest.approx(1.0 / (8.0 * math.e))
    assert matern_fraction(1e6, d, r, "matern_ii") == pytest.approx(1.0 / 8.0, rel=1e-6)
    m = HardcoreSpheres(radius=0.5, volume_fraction=0.03, method="matern_i")
    assert m.theory()["largest_fraction"] == pytest.approx(1.0 / (8.0 * math.e))
    theta = m.matern_theta()
    assert theta * math.exp(-theta * v) * v / 8.0 == pytest.approx(0.03)
    rng = np.random.default_rng(1)
    pts = rng.random((4000, 3)) * 12.0
    for kind in ("matern_i", "matern_ii"):
        keep = matern_thinning(pts, rng.random(4000), 1.0, kind, boxsize=12.0)
        assert not cKDTree(pts[keep], boxsize=12.0).query_pairs(1.0)
    with pytest.raises(ValueError, match="below"):
        HardcoreSpheres(radius=0.5, volume_fraction=0.2, method="matern_ii")
    with pytest.raises(ValueError, match="one radius"):
        HardcoreSpheres(radius={"type": "uniform", "low": 0.4, "high": 0.6},
                        volume_fraction=0.05, method="matern_ii")  # fmt: skip
    with pytest.raises(ValueError, match="pair_correlation"):
        HardcoreSpheres(radius=0.5, volume_fraction=0.2).pair_correlation(1.0)


def test_fractions_and_pair_correlations_of_realizations():
    """The volume fraction and ``g(r)`` of the centres in shells beyond the hard core."""
    size = 18.0
    for method, fraction in (("matern_i", 0.035), ("matern_ii", 0.09)):
        m = HardcoreSpheres(radius=0.5, volume_fraction=fraction, method=method)
        fractions, pairs, counts = [], np.zeros(3), 0.0
        edges = np.array([1.0, 1.25, 1.6, 2.2])
        for seed in range(12):
            c = m.generate(mg.Domain.cube(size, periodic=True), seed=seed).spheres.centers
            fractions.append(len(c) * math.pi / 6.0 / size**3)
            tree = cKDTree(c, boxsize=size)
            within = np.array([len(tree.query_pairs(e)) for e in edges])
            pairs += np.diff(within)
            counts += len(c) ** 2 / size**3
        assert np.mean(fractions) == pytest.approx(fraction, rel=0.05)
        shells = 4.0 / 3.0 * math.pi * np.diff(edges**3)
        g = 2.0 * pairs / (counts * shells)
        r = np.linspace(edges[:-1], edges[1:], 41)  # the shell means of g, weighted by r²
        theory = np.sum(m.pair_correlation(r) * r * r, axis=0) / np.sum(r * r, axis=0)
        assert g == pytest.approx(theory, abs=0.06)
