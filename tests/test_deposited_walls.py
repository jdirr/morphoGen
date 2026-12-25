"""Deposited walls as built (morphogen.printing.deposited_walls): the covariance of the drawn
relief against its law, a wall identified again from its own faces, with points missing and
the shape of a part on top; the closed forms of the thicknesses of plates of variable section,
and the stiffness of their voxels against them."""

import math

import numpy as np
import pytest

from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.materials import VOID
from morphogen.image import VoxelImage
from morphogen.printing import DepositedWall, FaceRelief, section_moduli
from morphogen.printing.deposited_walls import COUPONS_316L

WALL = DepositedWall(
    2.7, 0.7, FaceRelief(0.06, 8.0, 1.2, 1.0, 0.012), FaceRelief(0.18, 0.9, 0.7, 1.9, 0.02),
    period=2, correlation=-0.2,
)  # fmt: skip


@pytest.mark.parametrize("face", [WALL.left, FaceRelief(0.1, 0.6, 1.5, 1.0)])
def test_drawn_relief_follows_its_law(face):
    """The covariance of a draw of 60 x 40 mm at lags along, up and across both, within what
    the size of the draw leaves; the deviation within 5 %."""
    shape, h = (600, 400), (0.1, 0.1)
    f = face.field(shape, h, np.random.default_rng(1))
    assert abs(f.mean()) < 1e-12
    assert f.std() == pytest.approx(face.rms, rel=0.05)
    for i, j in ((5, 0), (0, 5), (10, 0), (0, 10), (6, 6)):
        drawn = np.mean(f * np.roll(f, (i, j), axis=(0, 1)))
        law = face.covariance(0.1 * i, 0.1 * j)
        assert drawn == pytest.approx(law, abs=0.08 * face.rms**2)


def test_wall_identified_from_its_faces():
    """A wall of 100 x 42 mm drawn, its two faces wound on a slow shape and a fifth of the inner
    one not seen: its thickness, layer, relief and correlation found again."""
    right, left, h = WALL.faces(100.0, 42.0, 0.1, seed=3)
    x = h[0] * np.arange(right.shape[0])[:, None]
    slow = 0.2 * np.sin(2 * np.pi * x / 100.0)
    left = np.where(np.random.default_rng(0).random(left.shape) < 0.2, np.nan, left)
    found = DepositedWall.measured(right + slow, left + slow, h, layer=0.72)
    assert found.thickness == pytest.approx(2.7, abs=0.01)
    assert found.layer == pytest.approx(0.7, rel=0.005)
    assert found.correlation == pytest.approx(-0.2, abs=0.08)
    for face, true in ((found.right, WALL.right), (found.left, WALL.left)):
        assert face.rms == pytest.approx(true.rms, rel=0.12)
        assert face.up == pytest.approx(true.up, rel=0.15)
        assert face.exponent == pytest.approx(true.exponent, abs=0.35)
        assert face.ripple == pytest.approx(true.ripple, abs=0.004)
    assert found.left.along == pytest.approx(0.9, rel=0.1)
    assert found.right.along == pytest.approx(8.0, rel=0.4)  # a dozen streaks along the wall
    # a wall without a ripple of two layers: none found
    flat = DepositedWall(2.7, 0.7, FaceRelief(0.06, 8.0, 1.2), FaceRelief(0.18, 0.9, 0.7, 1.9))
    none = DepositedWall.measured(*flat.faces(100.0, 42.0, 0.1, seed=4), layer=0.7)
    assert none.right.ripple < 0.004 and none.left.ripple < 0.004


def test_faces_and_voxels_agree():
    """The voxels between two drawn faces hold their mean thickness; the ripple of the two faces
    of a wall without random relief has the period of two layers and thickens the wall."""
    right, left, h = WALL.faces(20.0, 14.0, 0.1, seed=5)
    image = WALL.image(20.0, 14.0, 0.1, seed=5)
    assert image.data.shape[:2] == right.shape and image.spacing == pytest.approx((*h, 0.1))
    assert (left - right).mean() == pytest.approx(2.7, abs=1e-12)
    np.testing.assert_allclose(image.data.sum(axis=2) * 0.1, left - right, atol=0.11)
    assert image.data.sum() * 0.1 / image.data[:, :, 0].size == pytest.approx(2.7, abs=0.005)
    bare = DepositedWall(2.0, 0.5, FaceRelief(0, 1, 1, ripple=0.1), FaceRelief(0, 1, 1, ripple=0.1))
    right, left, h = bare.faces(1.0, 10.2, 0.05)
    t = (left - right)[0]
    assert len(t) * h[1] == pytest.approx(10.0)
    assert t.max() == pytest.approx(2.2, abs=0.01) and t.min() == pytest.approx(1.8, abs=0.01)
    np.testing.assert_allclose(np.roll(t, 20), t, atol=1e-12)
    assert DepositedWall.from_dict(WALL.to_dict()) == WALL


def test_sections_in_closed_form():
    """A sinusoidal thickness: ``sqrt(t² - a²)`` in tension across the waves, the mean along
    them; ``t (1 - q²)^(5/6) / (1 + q²/2)^(1/3)`` in bending, ``q = a / t``; one face alone
    waving, the bending of the mid-surface added: ``1 / t_eff = <1/t + 12 e² / t³>``."""
    t0, a, n = 2.0, 0.5, 720
    wave = np.cos(2 * np.pi * np.arange(n) / n)
    t = np.repeat((t0 + a * wave)[:, None], 4, axis=1)
    m = section_moduli(t)
    q = a / t0
    assert m["mean"] == pytest.approx(t0) and m["least"] < 1.51
    assert m["tension_along"] == pytest.approx(math.sqrt(t0**2 - a**2))
    assert m["tension_up"] == pytest.approx(t0)
    assert m["bending_along"] == pytest.approx(
        t0 * (1 - q * q) ** (5 / 6) / (1 + q * q / 2) ** (1 / 3)
    )
    assert m["bending_up"] == pytest.approx(np.mean(t[:, 0] ** 3) ** (1 / 3))
    small = np.repeat((t0 + 0.02 * wave)[:, None], 4, axis=1)
    one = section_moduli(small, 0.5 * small)
    # four times the loss of the same thickness on a straight mid-surface, to second order
    both = section_moduli(small)
    ratio = (t0 - one["tension_along"]) / (t0 - both["tension_along"])
    assert ratio == pytest.approx(4.0, rel=0.01)
    with pytest.raises(ValueError, match="thicknesses"):
        section_moduli(np.zeros((3, 3)))


def test_stiffness_of_a_rippled_wall():
    """The voxels of a wall whose thickness waves by 0.6 mm about 2 mm over 24 mm, homogenized at
    two resolutions and extrapolated to voxels of no size (the steps of their faces carry no
    load), against the sections: ``sqrt(4 - 0.36) = 1.908`` mm across the waves, 2 mm along
    them."""
    stiffness = []
    for h in (0.1, 0.05):
        n, m = round(24.0 / h), round(3.0 / h)
        t = 2.0 + 0.6 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)
        y = (np.arange(m) + 0.5 - 0.5 * m) * h
        metal = np.repeat((np.abs(y)[None, :] < 0.5 * t[:, None])[:, None, :], 2, axis=1)
        result = homogenize(VoxelImage(metal.astype(np.uint8), (h, h, h)),
                            {0: VOID, 1: Material(young=1.0, poisson=0.0)},
                            properties=("stiffness",), solver="fft", tol=1e-5)  # fmt: skip
        stiffness.append(3.0 * np.diag(result["stiffness.periodic"]["tensor"])[:2])
    along, up = 2.0 * stiffness[1] - stiffness[0]
    expected = section_moduli(np.repeat(t[:, None], 2, axis=1))
    assert expected["tension_along"] == pytest.approx(math.sqrt(4 - 0.36), abs=1e-6)
    assert along == pytest.approx(expected["tension_along"], rel=0.003)
    assert up == pytest.approx(expected["tension_up"], rel=0.003)


def test_measured_walls_and_arguments():
    """The walls shipped: thicker than the 2 mm of the drawing, rougher inside than outside."""
    for n, wall in COUPONS_316L.items():
        assert 2.6 < wall.thickness < 3.2, n
        assert wall.left.rms > 2.5 * wall.right.rms
        assert DepositedWall.from_dict(wall.to_dict()) == wall
    for bad in ({"rms": -1.0}, {"along": 0.0}, {"exponent": 2.5}, {"ripple": -0.1}):
        with pytest.raises(ValueError, match="FaceRelief"):
            FaceRelief(**{"rms": 0.1, "along": 1.0, "up": 1.0, **bad})
    for bad in ({"thickness": 0.0}, {"period": 0}, {"correlation": 2.0}):
        with pytest.raises(ValueError, match="DepositedWall"):
            DepositedWall(**{"thickness": 1.0, "layer": 0.5, "right": WALL.right,
                             "left": WALL.left, **bad})  # fmt: skip
    with pytest.raises(ValueError, match="one shape"):
        DepositedWall.measured(np.zeros((4, 4)), np.zeros((4, 5)), 0.1, layer=0.5)
    with pytest.raises(ValueError, match="a tenth"):
        DepositedWall.measured(np.full((9, 9), np.nan), np.zeros((9, 9)), 0.1, layer=0.5)
