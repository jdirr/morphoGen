"""Multi-component Boolean models (Jeulin 2021, §6.14): the lens of two balls, the fractions
of the components and of the phases, the cross covariances (6.61) against realizations, the
independence of single grains (Proposition 6.7) and the union of components (6.62)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import Constant, Uniform
from morphogen.models import BooleanSpheres, MultiBoolean
from morphogen.models.multi_boolean import lens_volume


def test_lens_of_two_balls():
    """Nested, apart, and two equal balls ``π (4R + d)(2R - d)² / 12``."""
    assert lens_volume(1.0, 0.5, 0.2) == pytest.approx(4.0 / 3.0 * math.pi * 0.125)
    assert lens_volume(1.0, 0.5, 1.6) == 0.0
    d = np.array([0.3, 1.0, 1.7])
    assert lens_volume(1.0, 1.0, d) == pytest.approx(math.pi * (4.0 + d) * (2.0 - d) ** 2 / 12.0)
    assert lens_volume(0.7, 1.2, 1.1) == pytest.approx(lens_volume(1.2, 0.7, 1.1))
    # against a quadrature of the slab areas along the axis
    a, b, dd = 0.8, 0.5, 0.9
    z = np.linspace(-a, a, 200001)
    area = math.pi * np.minimum(np.maximum(a * a - z * z, 0.0),
                                np.maximum(b * b - (z - dd) ** 2, 0.0))  # fmt: skip
    assert lens_volume(a, b, dd) == pytest.approx(np.trapezoid(area, z), rel=1e-6)


def test_fractions_covariances_and_unions_in_closed_form():
    """Each component a Boolean model of intensity ``θ + θ_i``; ``Q_ii`` that of the
    Boolean spheres; ``Q_ij = q_i q_j`` for single grains alone (Proposition 6.7); the union
    of components with equal radii the Boolean model of their balls (6.62)."""
    m = MultiBoolean(radii=(1.0, Uniform(0.4, 0.8)), intensity=0.05,
                     single_intensities=(0.0, 0.1))  # fmt: skip
    spheres = BooleanSpheres(radius=Uniform(0.4, 0.8), intensity=0.15)
    assert m.component_fraction(1) == pytest.approx(spheres.theory()["volume_fraction"])
    h = np.array([0.0, 0.3, 0.9, 2.0])
    assert m.cross_covariance(1, 1, h) == pytest.approx(spheres.covariance(h), rel=1e-6)
    assert sum(m.phase_fractions()) == pytest.approx(1.0)
    assert m.cross_covariance(0, 1, 0.0) == pytest.approx(
        1.0 - m.missed([0]) - m.missed([1]) + m.missed([0, 1])
    )  # at h = 0: the intersection
    single = MultiBoolean(radii=(1.0, 0.5), intensity=0.0, single_intensities=(0.05, 0.2))
    assert single.complement_covariance(0, 1, h) == pytest.approx(
        single.missed([0]) * single.missed([1])
    )
    equal = MultiBoolean(radii=(0.7, 0.7, 0.7), intensity=0.2)
    union = BooleanSpheres(radius=0.7, intensity=0.2)
    assert equal.theory()["volume_fraction"] == pytest.approx(union.theory()["volume_fraction"])
    fractions = equal.phase_fractions()  # concentric equal balls: one component holds all
    assert fractions[1] == pytest.approx(union.theory()["volume_fraction"])
    assert fractions[2] == pytest.approx(0.0, abs=1e-12) and fractions[3] == pytest.approx(0.0)
    m = MultiBoolean(radii=(Constant(1.0), Constant(0.6)), volume_fraction=0.3)
    assert m.theory()["volume_fraction"] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="single_intensities"):
        MultiBoolean(radii=(1.0, 0.5), intensity=0.1, single_intensities=(0.1,))
    with pytest.raises(ValueError, match="cover more"):
        MultiBoolean(radii=(1.0, 0.5), volume_fraction=0.01, single_intensities=(1.0, 0.0))


@pytest.mark.slow
def test_phases_and_cross_covariance_of_realizations():
    """The fractions of the phases and ``C_12(h) = P(x ∈ A_1, x + h ∈ A_2)`` along the axes
    of periodic realizations."""
    m = MultiBoolean(radii=(Uniform(0.8, 1.4), Uniform(0.6, 1.6)), volume_fraction=0.35,
                     single_intensities=(0.0, 0.02))  # fmt: skip
    n, size = 80, 16.0
    lags = (0, 4, 8, 16)
    fractions, cross = [], []
    for seed in range(8):
        img = m.generate(mg.Domain.cube(size, periodic=True), seed=seed).voxelize(shape=n).data
        fractions.append([np.mean(img == k) for k in range(3)])
        a1 = (img == 1).astype(float)
        a2 = ((img == 2) | (img == 1) & _second(m, seed, n, size)).astype(float)
        cross.append([np.mean(a1 * np.roll(a2, k, axis=ax)) for k in lags for ax in range(3)])
    assert np.mean(fractions, axis=0) == pytest.approx(m.phase_fractions(), abs=0.01)
    theory = np.repeat(m.cross_covariance(0, 1, np.array(lags) * size / n), 3)
    assert np.mean(cross, axis=0) == pytest.approx(theory, abs=0.01)


def _second(model, seed, n, size):
    """The second component itself (where the first covers it too): its own union."""
    micro = model.generate(mg.Domain.cube(size, periodic=True), seed=seed)
    return micro.parts[1].voxelize(shape=n).data == 1
