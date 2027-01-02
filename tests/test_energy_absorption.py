"""The measures of the energy absorbed by a crushed cellular solid (theory notes, §434),
against curves whose efficiency is known in closed form."""

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.contact import compression
from morphogen.homogenization import Material, energy_absorption, simulate_point
from morphogen.homogenization.absorption import (
    compression_test,
    plastic_compression,
    plastic_law,
)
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


def test_energy_to_a_compression():
    e = np.linspace(0.0, 0.8, 81)
    found = energy_absorption(e, 1.0 + 2.0 * e)
    assert found.energy_to(0.5) == pytest.approx(0.75, rel=1e-12)
    assert found.energy_to(0.503) == pytest.approx(0.503 + 0.503**2, rel=1e-4)
    assert found.mean_stress(0.2, 0.4) == pytest.approx(found.plateau_stress)
    assert found.energy_to(0.8) == found.absorbed
    for wrong in (-0.1, 0.81):
        with pytest.raises(ValueError, match="the curve goes from"):
            found.energy_to(wrong)
    with pytest.raises(ValueError, match="increasing"):
        found.mean_stress(0.4, 0.2)
    # the scatter of a measure just before the end of a curve makes no densification
    e = np.linspace(0.0, 0.5, 1001)
    s = 2.0 + np.where(e > 0.497, 0.1, 0.0)
    noisy = energy_absorption(e, s)
    assert noisy.rising and noisy.densification_strain is None


def test_three_numbers_make_a_law():
    """The law found from the modulus, the mean stress and the energy of a known one; the
    closed form of its curve against a point in finite strains, whatever its Poisson's ratio."""
    law = Plasticity(yield_stress=11.0, hardening=2.5)
    e = np.linspace(0.0, 0.5, 2001)
    curve = energy_absorption(e, plastic_compression(94.0, law, e))
    found = plastic_law(94.0, curve.mean_stress(0.2, 0.4), curve.energy_to(0.5))
    assert (found.yield_stress, found.hardening) == pytest.approx((11.0, 2.5), rel=1e-4)
    path = {"times": [0, 1], "strain": {"11": [0, -0.5]}, "increments": 20}
    point = simulate_point(Material(94.0, 0.4, plasticity=law), path, kinematics="finite")
    assert -point.stress[1:, 0] == pytest.approx(
        plastic_compression(94.0, law, -point.strain[1:, 0]), rel=1e-8
    )
    # a flat nominal stress is a true stress that falls: the nearest law has no hardening
    flat = plastic_law(2109.0, 78.0, 39.0)
    curve = energy_absorption(e, plastic_compression(2109.0, flat, e))
    assert flat.hardening == pytest.approx(0.0, abs=1e-3)
    assert curve.mean_stress(0.2, 0.4) == pytest.approx(78.0, rel=0.06)
    assert curve.energy_to(0.5) == pytest.approx(39.0, rel=0.06)
    for arguments in ((94.0, -1.0, 2.0), (0.0, 10.0, 2.0)):
        with pytest.raises(ValueError, match="above zero"):
            plastic_law(*arguments)
    with pytest.raises(ValueError, match="linear isotropic hardening"):
        plastic_compression(94.0, Plasticity(yield_stress=1.0, isotropic=((1.0, 2.0),)), e)


def test_the_curve_of_a_test():
    """A toe, the displacement of the machine and the noise of the cell taken off a curve: the
    modulus, the yield stress and the energy of the solid come back."""
    e = np.linspace(0.0, 0.5, 4001)
    s = np.where(e < 0.03, 2000.0 * e, 60.0 + 20.0 * (e - 0.03))
    exact = compression_test(e, s, elastic=(0.0, 0.005))
    assert exact.modulus == pytest.approx(2000.0) and abs(exact.toe) < 1e-9
    assert exact.yield_strain == pytest.approx(0.032, abs=1e-4)  # (the knee, and the offset)
    assert exact.yield_stress == pytest.approx(60.04, rel=1e-4)
    compliance = 7e-5  # of the machine, strain per unit stress
    seen = e + compliance * s + 0.01 * (1.0 - np.exp(-s / 5.0))
    noise = np.random.default_rng(3).normal(0.0, 0.05, s.size)
    found = compression_test(seen, s + noise, compliance=compliance)
    assert found.toe == pytest.approx(0.01, abs=5e-4)
    assert found.modulus == pytest.approx(2000.0, rel=0.03)
    assert found.yield_stress == pytest.approx(exact.yield_stress, rel=0.01)
    assert found.curve.energy_to(0.48) == pytest.approx(exact.curve.energy_to(0.48), rel=0.005)
    assert found.values()["modulus"] == found.modulus
    # left in, the displacement of the machine softens the modulus by its own compliance
    soft = compression_test(seen, s + noise)
    assert soft.modulus == pytest.approx(1.0 / (1.0 / 2000.0 + compliance), rel=0.04)
    # a soft solid whose stress is linear in the logarithmic strain: its nominal stress stiffens,
    # and its modulus is that of the strains given
    soft = plastic_compression(25.0, Plasticity(4.0), e)
    assert compression_test(e, soft, elastic=(0.0, 0.01)).modulus == pytest.approx(25.0, rel=0.02)
    assert compression_test(e, soft).modulus > 1.15 * 25.0
    # the signs of a mechanical path; a curve that stops before its yield
    turned = compression_test(-e, -s, elastic=(0.0, 0.005))
    assert turned.values() == exact.values()
    early = compression_test(e[:200], s[:200])
    assert early.yield_stress is None and "yield stress" not in early.values()
    for arguments, options, match in (
        ((e[:2], s[:2]), {}, "three at least"),
        ((e, -s), {}, "rises into compression"),
        ((e, s), {"elastic": (0.6, 0.7)}, "between the elastic strains"),
        ((e, s), {"compliance": -1.0}, "compliance"),
    ):
        with pytest.raises(ValueError, match=match):
            compression_test(*arguments, **options)


def test_the_energy_of_each_phase():
    """Two layers in parallel share the strain: each absorbs its fraction of the energy that it
    absorbs alone; in a composite, the works of the phases add up to that of the whole."""
    from morphogen.homogenization.bloch import voxel_tet_mesh
    from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
    from morphogen.homogenization.nonlinear import NonlinearFEProblem
    from morphogen.image import VoxelImage

    laws = {0: Material(94.0, 0.4, plasticity=Plasticity(11.0, 2.0)),
            1: Material(940.0, 0.4, plasticity=Plasticity(55.0, 2.0))}  # fmt: skip
    path = {"times": [0, 1], "strain": {"33": [0, -0.2]}, "increments": 5}
    data = np.zeros((4, 1, 1), dtype=np.uint8)
    data[:1] = 1
    layers = NonlinearFFTProblem(VoxelImage(data, 1.0), laws, kinematics="finite").run(path)
    for phase, share in ((0, 0.75), (1, 0.25)):
        alone = simulate_point(laws[phase], path, kinematics="finite").work()
        assert layers.value(f"W_{phase}") == pytest.approx(share * alone, rel=2e-3)
    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[1:3, 1:, :2] = 1
    image = VoxelImage(data, 1.0)
    for problem in (NonlinearFFTProblem(image, laws, integration="full", kinematics="finite"),
                    NonlinearFEProblem(voxel_tet_mesh(image).quadratic(), laws)):  # fmt: skip
        found = problem.run(path)
        works = np.array([series["work"] for series in found.phases.values()])
        assert works.shape == (2, 6) and np.all(np.diff(works, axis=1) > 0)
        total = [found.work(upto=k) for k in range(6)]
        assert works.sum(axis=0) == pytest.approx(total, rel=1e-6)
    one = NonlinearFFTProblem(image, {0: laws[0], 1: laws[0]}).run(path)
    assert one.value("W_0") + one.value("W_1") == pytest.approx(one.work(), rel=1e-6)
