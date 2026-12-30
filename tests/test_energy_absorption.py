"""The measures of the energy absorbed by a crushed cellular solid (theory notes, §434),
against curves whose efficiency is known in closed form."""

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.contact import compression
from morphogen.homogenization import Material, energy_absorption, simulate_point
from morphogen.homogenization.behaviours import Plasticity


def foam(strain, s0=2.0, ec=0.5, h=40.0):
    """A plateau ``s0``, then a linear rise ``h (e - ec)`` from ``ec``."""
    return s0 + h * np.maximum(strain - ec, 0.0)


def test_a_plateau_and_its_densification():
    """``W(e) = s0 e`` up to ``ec``, then ``s0 e + h x²/2`` with ``x = e - ec``: the
    efficiency has its maximum at ``ec`` for a rise with ``h > s0 / ec``."""
    e = np.linspace(0.0, 0.8, 1601)
    steep = energy_absorption(e, foam(e))
    assert steep.densification_strain == pytest.approx(0.5, abs=6e-4) and not steep.rising
    assert steep.plateau_stress == pytest.approx(2.0, rel=1e-12)
    assert steep.largest_efficiency == pytest.approx(0.5, rel=1e-3)
    assert steep.plateau_end == pytest.approx(0.5 + 0.6 / 40.0, rel=1e-9)
    assert steep.absorbed == pytest.approx(2.0 * 0.8 + 20.0 * 0.3**2, rel=1e-6)
    assert steep.absorbed_to_densification == pytest.approx(1.0, rel=2e-3)
    # a smooth one: s = s0 / (1 - e/L) has the efficiency -L y ln y with y = 1 - e/L, whose
    # maximum L/exp(1) is at e = L (1 - 1/exp(1)); between the points of a coarse curve
    e = np.linspace(0.0, 0.75, 26)
    smooth = energy_absorption(e, 1.5 / (1.0 - e / 0.9))
    assert smooth.densification_strain == pytest.approx(0.9 * (1.0 - np.exp(-1.0)), abs=2e-3)
    assert smooth.largest_efficiency == pytest.approx(0.9 * np.exp(-1.0), rel=2e-3)


def test_a_curve_that_stops_too_early():
    """A power law ``s = a e^m`` has the efficiency ``e / (m + 1)``: it rises to the end of
    the curve, which is no densification."""
    e = np.linspace(0.0, 0.35, 701)
    found = energy_absorption(e, 5.0 * e**2)
    assert found.rising and found.densification_strain is None
    assert found.absorbed_to_densification is None
    assert found.largest_efficiency == pytest.approx(0.35 / 3.0, rel=1e-4)
    assert found.plateau_stress is None and found.plateau_end is None
    names = found.values()
    assert names["densification reached"] is False and "densification strain" not in names
    assert energy_absorption(e, 5.0 * e**2, window=(0.1, 0.3)).plateau_stress == pytest.approx(
        5.0 * (0.3**3 - 0.1**3) / 3.0 / 0.2, rel=1e-5)  # fmt: skip


def test_signs_unloadings_and_uneven_steps():
    e = np.linspace(0.0, 0.8, 1601)
    s = foam(e)
    whole = energy_absorption(e, s, density=0.25)
    assert whole.absorbed_per_mass == pytest.approx(whole.absorbed / 0.25)
    # the signs of a mechanical path, then an unloading: the same measures
    back = energy_absorption(-np.r_[e, 0.7, 0.6], -np.r_[s, 1.0, 0.0])
    assert back.values() == energy_absorption(e, s).values()
    # an unloading on the way and back along the same line changes nothing
    k = 600
    turn = energy_absorption(np.r_[e[: k + 1], e[k] - 0.05, e[k:]], np.r_[s[: k + 1], 0.0, s[k:]])
    assert turn.plateau_stress == pytest.approx(2.0, rel=1e-9)
    assert turn.absorbed == pytest.approx(whole.absorbed, rel=1e-12)
    assert len(turn.rows()) == len(e)
    # the plateau stress is the mean over the compression, not over the points
    uneven = np.unique(np.r_[np.linspace(0, 0.21, 200), 0.3, 0.45])
    assert energy_absorption(uneven, uneven).plateau_stress == pytest.approx(0.3, rel=1e-3)
    # a yield peak that falls has its largest efficiency at first at no densification
    soft = energy_absorption([0, 0.01, 0.02, 0.05], [0, 5.0, 0.5, 5.0])
    assert soft.densification_strain is None and not soft.rising
    for wrong, match in (((e, s[1:]), "as many"), ((0 * e, s), "goes into compression"),
                         ((e, np.r_[s[1:], np.nan]), "finite")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            energy_absorption(*wrong)


def test_of_a_path_and_of_a_sample_between_platens():
    """A perfectly plastic point pressed at a constant volume: the nominal stress
    ``σ_Y / (1 + H)`` of the nominal strain ``H`` (the elastic strains being small)."""
    metal = Material(young=2e6, poisson=0.3, plasticity=Plasticity(10.0))
    # (its yield in a short segment of its own: the curve is linear between its steps)
    path = {"times": [0, 1e-3, 1, 1.1], "increments": [1, 60, 2],
            "strain": {"33": [0, -1e-5, -0.6, None]}}  # fmt: skip
    res = simulate_point(metal, path, kinematics="finite")
    found = res.absorption()
    exact = 10.0 * np.log(0.8 / 0.6) / 0.2
    assert found.plateau_stress == pytest.approx(exact, rel=2e-3)
    assert res.value("plateau") == pytest.approx(found.plateau_stress)
    assert res.value("plateau", time=1.0) == pytest.approx(found.plateau_stress)
    # its efficiency, (1 - e) ln(1/(1 - e)), has its maximum 1/e at e = 1 - 1/e = 0.632:
    # past the end of the path
    assert found.rising and res.value("efficiency") == pytest.approx(0.4 * np.log(2.5), rel=3e-3)
    with pytest.raises(ValueError, match=r"no densification up to the compression 0\.6"):
        res.value("densification")
    path["strain"]["33"][2] = -0.8
    path["increments"] = [1, 160, 2]
    crushed = simulate_point(metal, path, kinematics="finite")
    assert crushed.value("densification") == pytest.approx(1.0 - np.exp(-1.0), abs=2e-3)
    pulled = simulate_point(metal, {"times": [0, 1], "strain": {"33": 0.1}})
    with pytest.raises(ValueError, match="is not compressed"):
        pulled.absorption()
    elastic = {0: Material(young=100.0, poisson=0.0)}
    block = compression(box_mesh((1, 1, 1)), elastic, -0.02, steps=2, kinematics="small",
                        self_contact=False, points="nodes")  # fmt: skip
    measures = block.absorption(density=2.0)
    assert measures.absorbed == pytest.approx(0.5 * 0.02 * abs(block.stress[-1]), rel=0.02)
    assert measures.rising and measures.absorbed_per_mass == pytest.approx(measures.absorbed / 2)
