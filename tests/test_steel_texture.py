"""The texture of a stretched steel sheet (``validation.steel_texture``) on orientations made
here: the measured one (11 MB) is compared in ``examples/steel_texture.py``."""

import numpy as np
import pytest

from morphogen.io.popla import MeasuredPoleFigure
from morphogen.orientations import random_orientations
from morphogen.validation import steel_texture as st


def _figures(values=None):
    polar, azimuth = np.arange(0, 91, 5.0), np.arange(0, 360, 5.0)
    return [MeasuredPoleFigure("", plane, polar, azimuth,
                               np.ones((19, 72)) if values is None else values[i])
            for i, plane in enumerate(((1, 1, 0), (2, 0, 0), (2, 1, 1)))]  # fmt: skip


def _sheets(orientations):
    n = len(orientations)
    return st.SheetTextures(start=_figures(), figures={}, orientations=orientations,
                            weights=np.ones(n) / n, strains={}, vpsc={})  # fmt: skip


def test_the_figures_of_known_orientations():
    like = _figures()
    # the cube texture: {200} along the three axes of the sheet
    cube = st.pole_figures(np.zeros((1, 3)), like, halfwidth=8.0)[1]
    assert cube[0, 0] == pytest.approx(cube[18, 0], rel=1e-6) == pytest.approx(cube[18, 18])
    # the peak of the kernel is kappa = ln 2 / (1 - cos 8), shared by the three axes
    kappa = np.log(2) / (1 - np.cos(np.radians(8.0)))
    assert cube[0, 0] == pytest.approx(kappa / 3, rel=1e-3) and cube[9, 9] < 1e-3
    # one turned crystal, and the mirrors of a rolled sheet
    turned = np.array([[20.0, 35.0, 10.0]])
    alone = st.pole_figures(turned, like, symmetric=False)
    sheet = st.pole_figures(turned, like)
    for one, mean, figure in zip(alone, sheet, like, strict=True):
        flip = one[:, (36 - np.arange(72)) % 72]  # the azimuth to 180 degrees less it
        np.testing.assert_allclose(mean, (one + flip + one[:, -np.arange(72) % 72]
                                          + one[:, (np.arange(72) + 36) % 72]) / 4)  # fmt: skip
        assert (figure.areas() * one).sum() == pytest.approx(1.0, abs=0.05)
    # weights are shares
    two = np.array([[20.0, 35.0, 10.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(st.pole_figures(two, like, weights=[3.0, 0.0])[0], sheet[0])


def test_the_comparison_of_changes():
    rng = np.random.default_rng(1)
    start = _figures(1 + 0.1 * rng.random((3, 19, 72)))
    change = [np.outer(np.cos(np.radians(2 * f.polar)), np.cos(np.radians(2 * f.azimuth)))
              for f in start]  # fmt: skip
    before = [np.full((19, 72), 1.2)] * 3
    after = [b + 2.0 * c for b, c in zip(before, change, strict=True)]
    measured = [MeasuredPoleFigure("", f.indices, f.polar, f.azimuth, f.density + c)
                for f, c in zip(start, change, strict=True)]  # fmt: skip
    got = st.compare(after, before, measured, start)
    assert got["correlation"] == pytest.approx(1.0) and got["pace"] == pytest.approx(0.5)
    assert got["change"] == pytest.approx(2 * got["measured"])
    assert got["explained"] == pytest.approx(0.0, abs=1e-12)


def test_the_path_of_a_sheet():
    path = st.deformation("PSRD", (0.1, 0.33), 10)
    times = np.array(path.times)
    assert times[-1] == pytest.approx(0.33) and 0.1 in times and np.diff(times).min() > 0.009
    last = np.array(path.values[-1])
    np.testing.assert_allclose(last[:3], np.expm1(0.33 * np.array([1.0, -0.1, -0.9])))
    for rates in st.PATHS.values():
        assert sum(rates) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="positive"):
        st.deformation("RD", (0.0,), 4)


def test_the_law_of_voce():
    """The strength of the systems when four of them share the slip equally."""
    (name, family), _ = st.material().crystal_plasticity.families
    tau0, q, b, _, _, k, n = family
    slip = 0.3
    strength = tau0 + k + 4 * q * (1 - np.exp(-b * slip / 4))
    assert name == "bcc110" and n == 20
    assert strength == pytest.approx(111 + 137 * (1 - np.exp(-389 * slip / 137)))


def test_a_cube_crystal_stays_and_a_tension_turns_the_others():
    """Balanced biaxial tension keeps a crystal of the cube orientation, by symmetry; uniaxial
    tension of a random body-centred cubic aggregate turns <110> towards its axis."""
    still = st.stretch(_sheets(np.zeros((1, 3))), "BB", [0.1], n=1, steps=4)
    from morphogen.texture import disorientation

    assert disorientation(still["orientations"][0.1], np.zeros((1, 3)))[0] < 1e-3
    from morphogen.texture import poles

    data = _sheets(random_orientations(np.random.default_rng(2), 400))
    got = st.stretch(data, "RD", [0.15], n=4, steps=6, seed=3)

    def nearest(orientations):  # the mean angle from <110> to the axis
        c = np.abs(poles(orientations, (1, 1, 0), plane=False)[..., 0]).max(axis=1)
        return np.degrees(np.arccos(np.clip(c, 0, 1))).mean()

    assert nearest(got["orientations"][0.15]) < nearest(got["start"]) - 1.0
    stress = got["stress"][0.15]
    assert stress[0] - stress[2] > 300 and abs(stress[3:]).max() < 60
