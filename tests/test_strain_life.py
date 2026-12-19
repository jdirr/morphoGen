"""Strain–life (:mod:`morphogen.homogenization.strain_life`).

The curve and its inverse, Morrow's mean stress, Smith, Watson and Topper's parameter, the
torsion curve after von Mises and the cyclic curve of the compatibility; the fits of
ASTM E606 with stresses and of the four constants with strains alone, both finding the
constants of their tests again; rainflow counts of a sine, of small cycles on a large one
and of two levels; a von Mises plasticity whose stabilized cycles follow the cyclic curve
at a material point; the three criteria on the cycles that calibrate them (a uniaxial
strain whose transverse strains are the elastic and plastic parts of the curve, a
torsion), any frame, the rainflow count equal to the block for a proportional cycle and
shorter for one whose torsion cycles twice; the criteria of strain in the fatigue of
points, from mappings, and along the path of a cell that yields.
"""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from morphogen.homogenization import Material, homogenize, path_fatigue, simulate_point
from morphogen.homogenization.fatigue import criterion_from_config, fatigue
from morphogen.homogenization.paths import LoadingPath
from morphogen.homogenization.strain_life import (
    BrownMiller,
    FatemiSocie,
    SmithWatsonTopper,
    StrainLife,
    _invert,
    curve_from_config,
    cyclic_plasticity,
    fit_strain_life,
    rainflow,
    strain_criterion_from_config,
)
from morphogen.image import VoxelImage

CURVE = StrainLife(200e3, 1000.0, -0.09, 0.6, -0.6, 0.3)
ANGLES = np.linspace(0.0, 2.0 * np.pi, 73)
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


def _uniaxial(amplitude):
    """A uniaxial cycle of the curve: the axial strain, the transverse strains of its
    elastic (ν) and plastic (1/2) parts, the stress of the cyclic curve."""
    stress = CURVE.stress(amplitude)
    elastic = stress / CURVE.modulus
    plastic = amplitude - elastic
    wave = np.sin(ANGLES)
    strain = np.zeros((ANGLES.size, 6))
    strain[:, 0] = amplitude * wave
    strain[:, 1] = strain[:, 2] = -(CURVE.poisson * elastic + 0.5 * plastic) * wave
    stresses = np.zeros((ANGLES.size, 6))
    stresses[:, 0] = stress * wave
    return strain, stresses


def _torsion(gamma, tau=100.0, twice=False):
    wave = np.sin(2 * ANGLES if twice else ANGLES)
    strain = np.zeros((ANGLES.size, 6))
    strain[:, 5] = 0.5 * gamma * wave
    stresses = np.zeros((ANGLES.size, 6))
    stresses[:, 5] = tau * wave
    return strain, stresses


def _rotate(history, matrix):
    out = np.zeros_like(history)
    for t, row in enumerate(history):
        tensor = np.zeros((3, 3))
        for k, (i, j) in enumerate(VOIGT):
            tensor[i, j] = tensor[j, i] = row[k]
        turned = matrix @ tensor @ matrix.T
        out[t] = [turned[i, j] for i, j in VOIGT]
    return out


def test_curve_and_its_inverses():
    lives = np.array([1e2, 1e4, 1e6])
    amplitudes = CURVE.amplitude(lives)
    assert CURVE.life(amplitudes) == pytest.approx(lives, rel=1e-9)
    assert CURVE.amplitude(1e4) == pytest.approx(1000 / 200e3 * 2e4**-0.09 + 0.6 * 2e4**-0.6)
    # Morrow: a mean stress shortens the life of an amplitude
    assert CURVE.life(0.003, mean=200.0) < CURVE.life(0.003)
    assert CURVE.swt(1e4) == pytest.approx(1000**2 / 200e3 * 2e4**-0.18 + 600 * 2e4**-0.69)
    g, tau, b0, gamma, c0 = CURVE.torsion
    assert g == pytest.approx(200e3 / 2.6) and tau == pytest.approx(1000 / math.sqrt(3))
    assert gamma == pytest.approx(0.6 * math.sqrt(3)) and (b0, c0) == (-0.09, -0.6)
    assert CURVE.shear_amplitude(1e4) == pytest.approx(tau / g * 2e4**b0 + gamma * 2e4**c0)
    k, n = CURVE.hardening
    assert n == pytest.approx(0.15) and k == pytest.approx(1000 / 0.6**0.15)
    stress = CURVE.stress(0.005)
    assert stress / 200e3 + (stress / k) ** (1 / n) == pytest.approx(0.005, rel=1e-9)
    # the cyclic curve's amplitude at the life of the curve is Basquin's stress
    assert CURVE.stress(CURVE.amplitude(1e4)) == pytest.approx(1000 * 2e4**-0.09, rel=1e-6)
    assert _invert(CURVE.terms(), 0.0) == math.inf and _invert(CURVE.terms(), 10.0) == 0.5
    assert curve_from_config({"modulus": 200e3, "strength": 1000, "exponent": -0.09,
                              "ductility": 0.6, "ductility_exponent": -0.6}) == CURVE  # fmt: skip
    for bad in ({"modulus": 200e3}, {"modulus": 200e3, "strength": 1000, "exponent": 0.1,
                                     "ductility": 0.6, "ductility_exponent": -0.6}):  # fmt: skip
        with pytest.raises(ValueError):
            curve_from_config(bad)


def test_fits_find_their_constants():
    lives = np.array([3e2, 1e3, 4e3, 2e4, 1e5, 6e5])
    strain = CURVE.amplitude(lives)
    stress = CURVE.stress(strain)
    measured = fit_strain_life(strain, lives, stress, modulus=200e3)
    assert measured.strength == pytest.approx(1000.0, rel=1e-9)
    assert measured.exponent == pytest.approx(-0.09, rel=1e-9)
    assert measured.ductility == pytest.approx(0.6, rel=1e-9)
    assert measured.ductility_exponent == pytest.approx(-0.6, rel=1e-9)
    assert measured.cyclic == pytest.approx(CURVE.hardening, rel=1e-9)
    alone = fit_strain_life(strain, lives, modulus=200e3)
    assert alone.strength == pytest.approx(1000.0, rel=1e-5)
    assert alone.ductility_exponent == pytest.approx(-0.6, rel=1e-5)
    runout = np.zeros(lives.size, dtype=bool)
    runout[-1] = True
    assert fit_strain_life(strain, lives, modulus=200e3, runout=runout).strength == pytest.approx(
        1000.0, rel=1e-4)  # fmt: skip
    with pytest.raises(ValueError, match="three failures"):
        fit_strain_life(strain[:3], [1e3, 1e3, 1e3], modulus=200e3)


def test_rainflow():
    t = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    ranges, counts = rainflow(3.0 * np.sin(t + 1.0))
    assert counts.sum() == pytest.approx(1.0) and ranges == pytest.approx(6.0, rel=1e-3)
    # two small cycles inside a large one
    series = np.array([0.0, 10.0, 4.0, 6.0, 2.0, 8.0, -10.0, -4.0, -6.0])
    ranges, counts = rainflow(series)
    tally: dict[float, float] = {}
    for size, count in zip(ranges, counts, strict=True):
        tally[float(size)] = tally.get(float(size), 0.0) + count
    assert tally == {2.0: 2.0, 6.0: 1.0, 20.0: 1.0}
    # a torsion twice as fast as a tension: two cycles of it in the period
    ranges, counts = rainflow(np.sin(2 * t))
    assert counts.sum() == pytest.approx(2.0) and np.allclose(ranges, 2.0)


def test_plasticity_follows_the_cyclic_curve():
    material = Material(young=200e3, poisson=0.3, plasticity=cyclic_plasticity(CURVE))
    for amplitude in (0.002, 0.006, 0.015):
        steps = 48
        times = np.linspace(0.0, 5.0, 5 * steps + 1)
        values = np.zeros((times.size, 6))
        values[:, 0] = amplitude * np.sin(2 * np.pi * times)
        path = LoadingPath(tuple(times), values, (True,) + (False,) * 5, (), (1,))
        stress = np.asarray(simulate_point(material, path).stress)[-steps - 1 :, 0]
        assert 0.5 * (stress.max() - stress.min()) == pytest.approx(CURVE.stress(amplitude),
                                                                    rel=0.02)  # fmt: skip


def test_criteria_on_their_cycles():
    amplitude = 0.004
    strain, stress = _uniaxial(amplitude)
    swt = SmithWatsonTopper(CURVE)
    expected = _invert(CURVE.swt_terms(), CURVE.stress(amplitude) * amplitude)
    assert swt.life(strain, stress) == pytest.approx(expected, rel=1e-4)
    found = swt.critical_plane(strain, stress)
    assert abs(found["normal"][0]) == pytest.approx(1.0, abs=1e-3)
    # Brown and Miller: the uniaxial cycle of the curve lasts the curve's life
    brown = BrownMiller(CURVE, s=0.3)
    assert brown.life(strain, stress) == pytest.approx(CURVE.life(amplitude), rel=1e-3)
    # Fatemi and Socie without the normal stress: the torsion curve
    gamma = 0.006
    tstrain, tstress = _torsion(gamma)
    plain = FatemiSocie(CURVE, yield_stress=400.0, k=0.0)
    assert plain.life(tstrain, tstress) == pytest.approx(
        _invert(CURVE.shear_terms(), gamma), rel=1e-5)  # fmt: skip
    # in a torsion the normal stress of the planes of the largest shear is nought
    opened = FatemiSocie(CURVE, yield_stress=400.0, k=1.0)
    assert opened.life(tstrain, tstress) == pytest.approx(plain.life(tstrain, tstress), rel=3e-3)
    # in a tension it opens them: a shorter life than without it
    assert opened.life(strain, stress) < plain.life(strain, stress)
    # any frame
    turn = Rotation.from_euler("zyx", [30, 50, -20], degrees=True).as_matrix()
    for law in (swt, brown, opened):
        assert law.life(_rotate(strain, turn), _rotate(stress, turn)) == pytest.approx(
            law.life(strain, stress), rel=2e-3)  # fmt: skip
    # the rainflow count: the block's life for a proportional cycle, shorter for a
    # torsion twice as fast
    counted = FatemiSocie(CURVE, yield_stress=400.0, k=1.0, counting="rainflow", planes=200)
    assert counted.life(tstrain, tstress) == pytest.approx(opened.life(tstrain, tstress),
                                                           rel=0.01)  # fmt: skip
    fast_strain, fast_stress = _torsion(gamma, twice=True)
    assert counted.life(fast_strain, fast_stress) == pytest.approx(
        0.5 * opened.life(fast_strain, fast_stress), rel=0.02)  # fmt: skip
    assert swt.limit == pytest.approx(CURVE.swt(1e6))
    with pytest.raises(ValueError, match="counting"):
        FatemiSocie(CURVE, yield_stress=400.0, counting="cycles")


def test_criteria_of_strain_in_the_fatigue_of_points():
    strain, stress = _uniaxial(0.004)
    law = criterion_from_config({
        "criterion": "smith_watson_topper", "cycles": 1e5,
        "curve": {"modulus": 200e3, "strength": 1000, "exponent": -0.09, "ductility": 0.6,
                  "ductility_exponent": -0.6},
    })  # fmt: skip
    assert isinstance(law, SmithWatsonTopper) and law.cycles == 1e5
    points = fatigue(np.stack([stress, 0.5 * stress], axis=1), law,
                     strain=np.stack([strain, 0.5 * strain], axis=1))  # fmt: skip
    assert points.life[0] == pytest.approx(float(law.life(strain, stress)))
    assert points.life[1] > points.life[0] and points.utilization[0] > points.utilization[1]
    with pytest.raises(ValueError, match="reads the strains"):
        fatigue(stress, law)
    with pytest.raises(ValueError, match="shape of the stresses"):
        fatigue(stress, law, strain=strain[:10])
    for spec, match in [
        ({"criterion": "fatemi_socie", "curve": {"modulus": 1.0}}, "strain–life"),
        ({"criterion": "fatemi_socie", "curve": CURVE}, "yield_stress"),
        ({"criterion": "brown_miller", "curve": CURVE, "k": 1.0}, "unknown"),
    ]:
        with pytest.raises(ValueError, match=match):
            strain_criterion_from_config(spec)


def test_criteria_of_strain_along_the_path_of_a_cell():
    """A cell of two phases that yields under a cycle of strain: the strains and the
    stresses of its points read by a criterion of strain, the lives of the softer phase
    shorter."""
    data = np.zeros((4, 4, 4), np.uint8)
    data[:2] = 1
    image = VoxelImage(data, periodic=True)
    soft = Material(young=200e3, poisson=0.3, plasticity=cyclic_plasticity(CURVE))
    hard = Material(young=200e3, poisson=0.3)
    cycle = {"times": [0, 1, 2, 3, 4, 5], "increments": [4, 4, 4, 4, 4],
             "strain": {"11": [0.0, 0.006, -0.006, 0.006, -0.006, 0.006]}}  # fmt: skip
    out = homogenize(image, {0: soft, 1: hard}, properties=[], paths={"cycle": cycle},
                     fields="steps")  # fmt: skip
    law = SmithWatsonTopper(CURVE)
    res = path_fatigue(out["cycle.periodic"], {0: law, 1: law}, cycle=(3, 5))
    assert np.all(np.isfinite(res.life))
    assert np.nanmin(res.life[2:]) < np.nanmin(res.life[:2])  # the softer phase yields more
    assert res.components()["life"] == pytest.approx(np.nanmin(res.life))
