"""Walls crushed between plates (morphogen.lattices.crushing, theory note §518): the buckling
load of a strip clamped between rough plates (Euler), the modulus of a small array and its
sides held, the work of the plates against the energy stored and dissipated, and the walls of
a folded honeycomb that touch."""

import math

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.lattices.crushing import CrushingCurve, WallCrushing, folded_array, noisy_walls
from morphogen.models import MiuraOrigami

MODEL = MiuraOrigami(facet_angle=49.1, fold_angle=60.0, thickness=0.05)


def strip(length, width, thickness, n, bow):
    """A flat strip along z, its mid-surface bowed by half a cosine of amplitude ``bow``."""
    z = np.linspace(0.0, length, n + 1)
    y = bow * 0.5 * (1.0 - np.cos(2.0 * np.pi * z / length))
    faces = [np.stack([np.full(n + 1, x), y + s * thickness / 2, z], axis=1)
             for s in (-1, 1) for x in (0.0, width)]  # fmt: skip
    nodes = np.concatenate(faces)
    k, m = np.arange(n), n + 1
    face = np.stack([k, k + 1, m + k + 1, m + k], axis=1)
    return nodes, np.hstack([face, face + 2 * m])


def test_strip_clamped_between_rough_plates():
    """Euler's load of a clamped strip, 4 pi^2 E I / L^2, as long as its ends stay flat on the
    plates; they lift off once the strip bows by about its thickness, roll on their edges,
    and the load falls towards that of hinged ends, a quarter of it."""
    length, width, thickness = 1.0, 0.1, 0.02
    nodes, elements = strip(length, width, thickness, 16, bow=0.02 * thickness)
    material = Material(young=1.0, poisson=0.3, hyperelasticity={"model": "neo_hookean"})
    specimen = WallCrushing(nodes, elements, thickness, material, section=width * thickness)
    assert specimen.modulus() == pytest.approx(1.0, rel=0.01)
    critical = math.pi**2 / 3.0 * (thickness / length) ** 2
    curve = specimen.crush(0.01, step=5e-4, viscosity=1e-5)
    assert curve.complete and curve.strain[-1] == pytest.approx(0.01)
    assert curve.at(5e-4) == pytest.approx(5e-4, rel=0.06)  # still straight
    assert curve.peak()[1] == pytest.approx(critical, rel=0.05)
    assert 0.25 * critical < curve.at(0.01) < 0.8 * critical


def test_small_array():
    """One cell, coarse: the slope of the path is the modulus, the sides held stiffen it and
    hold their mean displacement, and the plates give the energy stored and dissipated."""
    options = dict(divisions=(4, 3), imperfection=0.0)
    free = folded_array(MODEL, 1, plates="smooth", **options)
    held = {h: folded_array(MODEL, 1, plates="smooth", held=h, **options) for h in ("x", "y", "xy")}
    moduli = {h: a.modulus() for h, a in held.items()}
    assert free.modulus() < moduli["x"] < moduli["y"] <= moduli["xy"]
    assert folded_array(MODEL, 1, **options).modulus() > free.modulus()  # no sliding
    array = held["y"]
    seen = []
    curve = array.crush(0.06, step=0.01, viscosity=1e-4, keep=(0.03, 0.06),
                        progress=lambda *now: seen.append(now))  # fmt: skip
    assert curve.complete and len(seen) == len(curve.strain)
    assert curve.stress[0] == pytest.approx(moduli["y"] * curve.strain[0], rel=0.15)
    strain, stress = np.r_[0.0, curve.strain], np.r_[0.0, curve.stress]
    work = np.trapezoid(stress, strain)
    assert curve.energy[-1] + curve.dissipated[-1] == pytest.approx(work, rel=0.03)
    assert curve.dissipated[-1] < 0.05 * work
    move = curve.positions[0.06] - array.shells.nodes
    for nodes, axis in array.held:
        assert abs(move[nodes, axis].mean()) < 1e-12
    height = curve.positions[0.06][:, 2]  # the plates push; some ends of the walls lift off
    assert height.max() == pytest.approx(0.94 * array.height, rel=1e-3)
    assert abs(height.min()) < 1e-3 * array.height
    assert set(curve.positions) == {0.03, 0.06}


@pytest.mark.slow
def test_walls_that_touch():
    """One cell of thick walls folded far, crushed to 30 %: its walls touch without going
    through one another, and carry a fifth more at least than without contact."""
    model = MiuraOrigami(facet_angle=49.1, fold_angle=45.0, thickness=0.1)
    options = dict(held="y", divisions=(4, 3), plates="smooth")
    curves = [
        folded_array(model, 1, contact=contact, **options).crush(0.3, step=0.03, viscosity=2e-3)
        for contact in (True, False)
    ]
    touching, apart = curves
    assert touching.complete and apart.complete
    assert touching.touches[0] == 0.0 and touching.touches[-1] > 0.02
    assert np.all(apart.touches == 0.0)
    assert touching.at(0.1) == pytest.approx(apart.at(0.1), rel=1e-3)  # not touching yet
    assert touching.at(0.3) > 1.2 * apart.at(0.3)


def test_time_limit_and_refusals():
    array = folded_array(MODEL, 1, divisions=(3, 2), held="xy")
    curve = array.crush(0.2, time_limit=0.0)
    assert not curve.complete and len(curve.strain) <= 1
    for strain in (0.0, 1.0):
        with pytest.raises(ValueError, match="nominal strain"):
            array.crush(strain)
    with pytest.raises(ValueError, match="viscosity"):
        array.crush(0.1, viscosity=0.0)
    with pytest.raises(ValueError, match="held"):
        folded_array(MODEL, 1, held="z")
    with pytest.raises(ValueError, match="plates"):
        folded_array(MODEL, 1, plates="sticky")
    with pytest.raises(ValueError, match="imperfection"):
        folded_array(MODEL, 1, imperfection=-1.0)


def test_imperfection():
    array = folded_array(MODEL, 1, divisions=(4, 3), imperfection=0.0)
    walls = array.walls
    nodes = noisy_walls(walls, 1e-3, seed=4)
    np.testing.assert_array_equal(nodes, noisy_walls(walls, 1e-3, seed=4))
    move = nodes - walls.nodes
    ends = np.concatenate(array.ends)
    assert np.all(move[ends] == 0.0)
    plain = walls.shells[~walls.joint]
    assert 0.2e-3 < np.linalg.norm(move, axis=1)[np.setdiff1d(plain, ends)].std() < 1.5e-3
    assert abs(walls.thickness / MODEL.wall_thickness - 1.0) < 1e-12


def test_reading_a_curve():
    strain = np.linspace(0.01, 0.1, 10)
    stress = np.array([1.0, 2.0, 3.0, 2.99, 2.5, 2.0, 2.2, 2.6, 3.5, 4.0])
    curve = CrushingCurve(strain, stress, 0 * strain, 0 * strain, 0 * strain)
    assert curve.peak() == (pytest.approx(0.03), 3.0)
    assert curve.at(0.005) == pytest.approx(0.5) and math.isnan(curve.at(0.2))
    assert curve.mean(0.05, 0.06) == pytest.approx(2.25)
    assert math.isnan(CrushingCurve(strain, strain, *(3 * [strain])).peak()[0])
    assert curve.rows()[2]["stress"] == 3.0 and len(curve.rows()) == 10
    with pytest.raises(ValueError, match="strains of the path"):
        curve.mean(0.05, 0.2)
