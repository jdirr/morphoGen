"""The statistics of the interfaces of a composition (validation.coarsening) on shapes whose area,
curvature and genus are known, and the published record of a mixture that coarsens."""

from __future__ import annotations

import numpy as np
import pytest

from morphogen.models.spinodal import Spinodal, cahn_hilliard
from morphogen.validation.coarsening import coarsened_mixture, interface_statistics


def _radius(n: int) -> np.ndarray:
    axis = np.arange(n) - n / 2
    return np.sqrt(axis[:, None, None] ** 2 + axis[None, :, None] ** 2 + axis[None, None, :] ** 2)


def test_a_diffuse_sphere():
    """The area ``4πR²``, the mean curvature ``−1/R`` (the phase 1 convex, the normal inward) and
    the genus less one, −1, of one sphere; the curvature nearly the same everywhere (the levels
    of the band are spheres of slightly different radii)."""
    n, radius = 64, 20.0
    s = interface_statistics(np.tanh((radius - _radius(n)) / 3.0))
    assert s.length == pytest.approx(n**3 / (4.0 * np.pi * radius**2), rel=0.01)
    assert s.mean_curvature / s.length == pytest.approx(-1.0 / radius, rel=0.01)
    assert s.curvature_deviation / s.length < 0.06 / radius
    assert s.genus / s.length**3 * n**3 == pytest.approx(-1.0, rel=0.01)
    assert s.fraction == pytest.approx(4.0 / 3.0 * np.pi * radius**3 / n**3, rel=0.01)


def test_the_gyroid():
    """A gyroid: balanced phases, no mean curvature on average, the genus 5 of its cubic cell
    (the Euler characteristic −8: ``g − 1 = 4``) and its area, 3.09 per unit cell."""
    n = 48
    x = 2.0 * np.pi * np.arange(n) / n
    x, y, z = np.meshgrid(x, x, x, indexing="ij")
    level = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    s = interface_statistics(np.tanh(2.0 * level), window=0.3)
    assert abs(s.mean_curvature) < 1e-6 and s.fraction == pytest.approx(0.5, abs=0.02)
    assert n / s.length == pytest.approx(3.09, rel=0.01)
    assert s.genus / s.length**3 * n**3 == pytest.approx(4.0, rel=0.02)
    assert s.curvature_deviation < 0.05
    assert s.phase[0] == pytest.approx(1.0) and s.curvature[0] == pytest.approx(1.0, rel=0.3)


def test_what_is_refused():
    with pytest.raises(ValueError, match="3D"):
        interface_statistics(np.zeros((8, 8)))
    with pytest.raises(ValueError, match="window"):
        interface_statistics(np.zeros((8, 8, 8)), window=1.5)
    with pytest.raises(ValueError, match="no interface"):
        interface_statistics(np.ones((8, 8, 8)))


def test_the_published_record():
    """Forty instants; the length growing as the cube root of the time, the scaled statistics
    steady; two pairs of autocorrelations, those of the phases alike at the two instants."""
    data = coarsened_mixture()
    history = data["history"]
    assert {len(v) for v in history.values()} == {40}
    late = history["time"] >= 1e5
    time, cube = history["time"][late], history["length"][late] ** 3
    assert np.allclose(np.polyval(np.polyfit(time, cube, 1), time), cube, rtol=0.01)
    assert np.all(np.abs(history["curvature_deviation"] - 0.319) < 0.006)
    assert np.all(np.abs(history["genus"] - 0.130) < 0.003)
    first, last = data["curves"].values()
    assert len(data["distance"]) == len(first["phase"]) == 51
    assert np.abs(first["phase"] - last["phase"]).max() < 0.01
    assert first["phase"][0] == first["curvature"][0] == 1.0


def _aged(points: int, age: float, *, steps=None, seed: int = 0):
    """A symmetric mixture of ``points``³ at an ``age`` (``1/ω_m``), nine points per wavelength."""
    model = Spinodal(resolution=9)
    c = 0.05 * np.random.default_rng(seed).uniform(-1.0, 1.0, (points,) * 3)
    return cahn_hilliard(c - c.mean(), model.kappa, age * 4.0 * model.kappa, steps=steps)


def test_the_steps_of_the_model_are_short_enough():
    """At the age 30, the default steps (0.2 at most) against steps of 0.05: the same length and
    curvature of the interfaces, within the 8 % by which a box of five lengths parts from
    itself; steps of 1 leave them wrinkled, their curvature nearly twice as spread."""
    default, fine, coarse = (
        interface_statistics(_aged(40, 30.0, steps=n)) for n in (None, 600, 30)
    )
    assert default.length == pytest.approx(fine.length, rel=0.08)
    assert default.curvature_deviation == pytest.approx(fine.curvature_deviation, rel=0.08)
    assert coarse.curvature_deviation > 1.5 * default.curvature_deviation


@pytest.mark.slow
def test_a_coarsened_mixture_against_the_published_one():
    """A box of 64³ at the age 160, some six lengths wide: the spread of the mean curvature, the
    genus and the autocorrelation of the phases of the published 1024³, within the scatter of so
    small a box."""
    s = interface_statistics(_aged(64, 160.0))
    data = coarsened_mixture()
    assert s.curvature_deviation == pytest.approx(0.319, abs=0.045)
    assert s.genus == pytest.approx(0.130, abs=0.010)
    assert abs(s.mean_curvature) < 0.05
    near = data["distance"] <= 2.0
    published = data["curves"][41.887]["phase"][near]
    found = np.interp(data["distance"][near], s.distance, s.phase)
    assert np.sqrt(np.mean((found - published) ** 2)) < 0.02
