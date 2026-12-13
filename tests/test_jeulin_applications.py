"""Applications of the random functions of Jeulin (2021): the three-phase media of current
collectors by a Boolean random function of flat primary functions (§9.11.2), and the images
in transmission of grains deposited in a thick slice, a dilution random function of their
chords (§15.6)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.models.thick_slice import ThickSlice, box_chords
from morphogen.models.three_phase_boolean import ThreePhaseBoolean


def test_three_phases_in_closed_form():
    """The fractions of p. 295; the bivariate law at 0 (the fractions on its diagonal), far
    (the products) and its margins; the book's cross covariance ``C23`` without its factor
    ``4π/3`` against the corrected one."""
    m = ThreePhaseBoolean()
    q0, p1, p2 = m.fractions()
    v1, v12, v3 = (4.0 / 3.0 * math.pi * r**3 for r in (1.0, 1.4, 0.8))
    assert p1 == pytest.approx(1.0 - math.exp(-0.06 * v1), rel=1e-9)
    assert q0 == pytest.approx(math.exp(-(0.02 * v1 + 0.04 * v12 + 0.03 * v3)), rel=1e-9)
    assert q0 + p1 + p2 == pytest.approx(1.0)
    assert np.allclose(m.bivariate(0.0), np.diag([q0, p1, p2]), atol=1e-12)
    far = np.array([q0, p1, p2])
    assert np.allclose(m.bivariate(10.0), np.outer(far, far), atol=1e-12)
    for h in (0.3, 0.9, 1.8):
        b = m.bivariate(h)
        assert np.allclose(b.sum(axis=1), far) and np.allclose(b, b.T)
    h = 0.8  # the book: q1 p3 exp(θ2 (R1 + R2)^3 r12 + θ1 R1^3 r1) - Q3, without 4π/3
    r1 = 1.0 - 3.0 * h / 4.0 + h**3 / 16.0
    lens = m._mean_mixed(h)  # E[V1 + V12 - L], so L = V1 + V12 - that
    r12 = (v1 + v12 - lens) / v12
    q1 = 1.0 - p1
    book = q1 * q0 * math.exp(0.04 * 1.4**3 * r12 + 0.02 * r1) - m.bivariate(h)[0, 0]
    ours = q1 * q0 * math.exp(0.04 * v12 * r12 + 0.02 * v1 * r1) - m.bivariate(h)[0, 0]
    assert ours == pytest.approx(m.bivariate(h)[2, 0], rel=1e-9)
    assert abs(book - ours) > 0.02


def test_three_phases_against_realizations():
    m = ThreePhaseBoolean()
    expected = m.bivariate(0.8)
    got = np.zeros((3, 3))
    for seed in range(2):
        img = (
            m.generate(mg.Domain.cube(16.0, periodic=True), seed=seed)
            .voxelize(shape=(80, 80, 80))
            .data
        )
        shifted = np.roll(img, -4, axis=0)  # 0.8
        got += [[np.mean((img == i) & (shifted == j)) for j in range(3)] for i in range(3)]
    assert np.allclose(got / 2, expected, atol=0.012)
    assert m.lineal_path(0.0, 0) == pytest.approx(m.fractions()[0])
    assert m.lineal_path(1.0, 1) < m.lineal_path(0.5, 1) < 1.0 - m.fractions()[1] + 1e-12


def test_the_chords_of_a_box():
    """An aligned box casts its thickness on its footprint; turned, the integral of its
    chords is its volume."""
    centres = -3.0 + (np.arange(240) + 0.5) * 0.025  # the centres of pixels
    x, y = np.meshgrid(centres, centres, indexing="ij")
    t = box_chords(x, y, np.zeros(3), np.eye(3), np.array([1.0, 0.5, 0.3]))
    assert t.max() == pytest.approx(0.6) and np.sum(t > 0) * 0.025**2 == pytest.approx(
        2.0, rel=0.03
    )
    frame = ThickSlice(orientation="isotropic")._frames(np.random.default_rng(2), 1)[0]
    t = box_chords(x, y, np.zeros(3), frame, np.array([1.0, 0.5, 0.3]))
    assert np.sum(t) * 0.025**2 == pytest.approx(8 * 1.0 * 0.5 * 0.3, rel=0.02)


@pytest.mark.parametrize("kind", [{"orientation": "aligned"}, {"orientation": "planar"},
                                  {"grain": "sphere", "radius": 1.0}])  # fmt: skip
def test_images_of_thick_slices(kind):
    """The mean and the covariance of the images, ``θ_A μ E V`` and ``θ_A μ^2 g(h)`` (15.16):
    aligned boxes in closed form, spheres by quadrature (``g(0) = 2π R^4``), turned boxes by
    the numerical method of §15.6.3."""
    m = ThickSlice(intensity=0.05, **kind)
    if "grain" in kind:
        assert float(m.transitive_covariogram(0.0)) == pytest.approx(2.0 * math.pi, rel=1e-4)
    dom = mg.Domain(size=(40.0, 40.0, 6.0), periodic=True)
    images = [m.projection(m.generate(dom, seed=s), (160, 160)) for s in range(4)]
    assert np.mean([i.mean() for i in images]) == pytest.approx(m.mean(dom), rel=0.04)
    for h, shift in ((0.0, 0), (1.0, 4)):
        cov = np.mean([np.mean((i - i.mean()) * (np.roll(i, -shift, axis=0) - i.mean()))
                       for i in images])  # fmt: skip
        assert cov == pytest.approx(float(m.covariance(h, dom)), rel=0.08, abs=0.02)
