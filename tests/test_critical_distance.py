"""Critical distances (morphogen.homogenization.critical_distance): El Haddad's length,
the point, line and volume methods, the inverse searches and the means over balls."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, optimize

from morphogen.homogenization import critical_distance as cd
from morphogen.homogenization.fatigue import Crossland, fatigue
from morphogen.image import VoxelImage


def _profile(scale: float = 0.05):
    """A stress decaying from 3 at the root to 1 far from it (``1 + 2 / sqrt(1 + r /
    scale)``), as a field of points (n x 3: the depth along x) with two components."""
    return lambda points: (
        (1.0 + 2.0 / np.sqrt(1.0 + points[:, 0] / scale))[:, None] * np.ones((1, 2))
    )


def test_el_haddad_length_and_the_methods():
    # Santus et al. (2018), 42CrMo4+QT at R = 0.1: 7.2 MPa sqrt(m), 2 x 337 MPa: 0.0363 mm
    assert cd.critical_length(7.2, 674.0) * 1e3 == pytest.approx(0.036324, rel=1e-4)
    with pytest.raises(ValueError):
        cd.critical_length(-1.0, 100.0)
    with pytest.raises(ValueError):
        cd.CriticalDistance(0.1, "area")
    assert cd.CriticalDistance(0.1, "point").reach == pytest.approx(0.05)
    assert cd.CriticalDistance(0.1, "line").reach == pytest.approx(0.2)
    assert cd.CriticalDistance(0.1, "volume").reach == pytest.approx(0.154)
    field = _profile()
    point = cd.CriticalDistance(0.1, "point").along(field, [0, 0, 0], [2, 0, 0])
    assert point == pytest.approx([1.0 + 2.0 / math.sqrt(2.0)] * 2, rel=1e-12)
    line = cd.CriticalDistance(0.1, "line").along(field, [0, 0, 0], [1, 0, 0])
    exact = 1.0 + 2.0 * 0.05 * 2.0 * (math.sqrt(1.0 + 0.2 / 0.05) - 1.0) / 0.2
    assert line == pytest.approx([exact] * 2, rel=1e-9)
    with pytest.raises(ValueError):
        cd.CriticalDistance(0.1, "volume").along(field, [0, 0, 0], [1, 0, 0])
    assert cd.distance_from_config({"length": 0.2}) == cd.CriticalDistance(0.2, "volume")


def test_the_radius_of_the_volume_method():
    # the mean of the largest principal stress of a crack at its threshold over the half ball
    # ahead of its front is the plain limit at 1.54 L (Bellett et al. 2005): 1.535 L
    def principal(theta):
        return np.cos(theta / 2.0) * (1.0 + np.sin(np.abs(theta) / 2.0))

    def mean(radius):
        total = integrate.dblquad(
            lambda theta, r: principal(theta) / np.sqrt(2.0 * np.pi * r) * r * 2.0
            * np.sqrt(radius * radius - r * r), 0.0, radius, -np.pi / 2, np.pi / 2)[0]  # fmt: skip
        return total / (2.0 / 3.0 * np.pi * radius**3)

    # K = sqrt(pi L) sigma_0 with L = 1: the radius where the mean is sigma_0 = 1
    radius = optimize.brentq(lambda r: math.sqrt(math.pi) * mean(r) - 1.0, 0.5, 3.0)
    assert radius == pytest.approx(1.535, abs=2e-3)
    assert cd.REACH["volume"] == pytest.approx(radius, rel=4e-3)


def test_inverse_searches_and_the_lengths_of_lives():
    field = _profile()

    def read(length, method="point", load=100.0):
        return load * cd.CriticalDistance(length, method).along(field, [0, 0, 0], [1, 0, 0])[0]

    # the plain strength read at L = 0.3 under 100 MPa by the point method
    target = read(0.3)
    assert cd.inverse_length(read, target) == pytest.approx(0.3, rel=1e-8)
    assert cd.inverse_length(lambda length: read(length, "line"), read(0.3, "line")) == (
        pytest.approx(0.3, rel=1e-8))  # fmt: skip
    # two notches: a sharper one (scale 0.02) and a blunter one read one stress at L = 0.2
    sharp, blunt = _profile(0.02), _profile(0.2)

    def reading(profile, load):
        return lambda length: load * cd.CriticalDistance(length).along(
            profile, [0, 0, 0], [1, 0, 0])[0]  # fmt: skip

    sigma = 250.0
    sharp_load = sigma / reading(sharp, 1.0)(0.2)
    blunt_load = sigma / reading(blunt, 1.0)(0.2)
    length, strength = cd.two_notches(reading(sharp, sharp_load), reading(blunt, blunt_load))
    assert length == pytest.approx(0.2, rel=1e-8)
    assert strength == pytest.approx(sigma, rel=1e-8)
    law = cd.length_of_life([1e4, 1e5, 1e6], [0.2, 0.1, 0.05])
    assert law(1e5) == pytest.approx(0.1, rel=1e-12)
    assert law.exponent == pytest.approx(-math.log10(2.0), rel=1e-12)
    with pytest.raises(ValueError):
        cd.length_of_life([1e5, 1e5], [0.1, 0.2])


def test_means_over_balls():
    n, h = 40, 0.025
    x = (np.arange(n) + 0.5) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    # a linear field: its mean over any ball inside the grid is its value at the centre
    linear = np.stack([2 * X + 3 * Y - Z, np.ones_like(X)], axis=-1)
    mean = cd.ball_mean(linear, 0.1, spacing=h)
    inner = (slice(10, 30),) * 3
    assert np.abs(mean[inner] - linear[inner]).max() < 1e-12
    # a periodic cosine: its mean over a ball is 3 (sin x - x cos x) / x^3 times its value
    k = 2 * np.pi / (n * h)
    wave = np.cos(k * X)
    kr = k * 0.2
    factor = 3 * (math.sin(kr) - kr * math.cos(kr)) / kr**3
    mean = cd.ball_mean(wave[..., None], 0.2, spacing=h, periodic=True)[..., 0]
    assert (mean / wave)[wave > 0.5].mean() == pytest.approx(factor, rel=2e-3)
    # the same over the points of a coarser grid, periodic in their box
    m, g = 20, 0.05
    y = (np.arange(m) + 0.5) * g
    P = np.stack(np.meshgrid(y, y, y, indexing="ij"), axis=-1).reshape(-1, 3)
    k = 2 * np.pi / (m * g)
    kr = k * 0.2
    coarse = np.cos(k * P[:, 0])
    cloud = cd.ball_mean(coarse[:, None], 0.2, points=P, volumes=np.full(len(P), g**3),
                         box=(np.zeros(3), np.full(3, m * g)))[:, 0]  # fmt: skip
    factor = 3 * (math.sin(kr) - kr * math.cos(kr)) / kr**3
    assert (cloud / coarse)[coarse > 0.5].mean() == pytest.approx(factor, rel=1e-2)
    # voids are left out, and so are the points of the other phases
    two = np.where(X < 0.5, 1.0, 3.0)
    phases = (X < 0.5).astype(int)
    split = cd.ball_mean(two[..., None], 0.2, spacing=h, phases=phases)[..., 0]
    assert np.allclose(split, two)
    holed = two.copy()
    holed[:, :, :5] = np.nan
    out = cd.ball_mean(holed[..., None], 0.2, spacing=h)[..., 0]
    assert np.isnan(out[:, :, :5]).all() and np.isfinite(out[:, :, 5:]).all()
    with pytest.raises(ValueError):
        cd.ball_mean(linear, 0.1)


def test_fatigue_of_a_cell_read_over_balls():
    # a hot spot in a uniform field: averaged over balls of the solid, its peak falls, and a
    # uniform field is left as it is
    n = 16
    history = np.zeros((2, n, n, n, 6))
    history[0, ..., 0], history[1, ..., 0] = 100.0, -100.0
    history[0, 8, 8, 8, 0], history[1, 8, 8, 8, 0] = 400.0, -400.0
    history[:, :2] = np.nan  # voids
    image = VoxelImage(np.ones((n, n, n), dtype=np.uint8), spacing=(0.1, 0.1, 0.1),
                       periodic=True)  # fmt: skip
    law = Crossland.from_limits(300.0, 180.0)
    peak = fatigue(history, law, support=image)
    read = fatigue(history, law, support=image, distance=cd.CriticalDistance(0.2, "volume"))
    assert np.nanmax(read.utilization) < 0.5 * np.nanmax(peak.utilization)
    assert np.isnan(read.utilization[:2]).all()
    far = (slice(2, 4), slice(None), slice(None))
    assert np.allclose(read.utilization[far], peak.utilization[far])
    with pytest.raises(ValueError):
        fatigue(history, law, distance=cd.CriticalDistance(0.2, "volume"))
    with pytest.raises(ValueError):
        fatigue(history, law, support=image, distance=cd.CriticalDistance(0.2, "point"))
