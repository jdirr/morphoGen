"""Nonlinear behaviours along loading paths: von Mises elasto-(visco)plasticity, the
material point, and the periodic element whose macroscopic strain components are
degrees of freedom (finite elements)."""

import json
import re

import numpy as np
import pytest
import yaml

import morphogen as mg
from helpers import box_mesh, laminate_path
from morphogen import cli
from morphogen.config import ConfigError, load_config
from morphogen.homogenization import (
    Loading,
    LoadingPath,
    Material,
    NonlinearFEProblem,
    Plasticity,
    homogenize,
    make_problem,
    simulate_point,
)
from morphogen.homogenization import nonlinear as nl
from morphogen.homogenization.behaviours import state_width, update_points
from morphogen.homogenization.elements import tensor_to_voigt

E, NU = 200e3, 0.3


def plastic(expansion=0.0, **kwargs):
    return Material(young=E, poisson=NU, expansion=expansion, plasticity=Plasticity(**kwargs))


def _upper(components) -> np.ndarray:
    """The upper triangular displacement gradient of the components 11 22 33 23 31 12."""
    out = np.zeros((3, 3))
    out[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]] = components
    return out


def test_plasticity_parameters():
    spec = {
        "young": 70e3,
        "poisson": 0.33,
        "plasticity": {
            "yield": 100,
            "hardening": 500,
            "isotropic": [{"Q": 80, "b": 20}],
            "kinematic": [{"C": 1e4, "D": 100}, [2e3, 0]],
            "norton": {"K": 50, "n": 5},
        },
    }
    m = Material.from_config(spec)
    assert m.plastic and m.plasticity.viscous
    assert m.plasticity.kinematic == ((1e4, 100.0), (2e3, 0.0))
    assert Material.from_config(m.to_config()) == m
    assert Material.from_config({"bulk": 1e3, "shear": 500, "plasticity": {"R0": 1}}).plastic
    for bad, match in [
        ({"yield": -1}, "yield"),
        ({"R0": 1, "norton": {"K": 1}}, "norton"),
        ({"R0": 1, "norton": {"K": 1, "n": 0.5}}, "n >= 1"),
        ({"R0": 1, "isotropic": [[1, 1]] * 4}, "at most"),
        ({"R0": 1, "kinematic": {"C": 1, "D": -1}}, "kinematic"),
        ({"R0": 1, "unknown": 2}, "unknown"),
        ({"hardening": 3}, "yield stress"),
    ]:
        with pytest.raises(ValueError, match=match):
            Plasticity.from_config(bad)
    with pytest.raises(ValueError, match="isotropic elastic"):
        Material(stiffness=np.diag([3.0, 3, 3, 1, 1, 1]), plasticity={"yield": 1.0})
    with pytest.raises(ValueError, match="void"):
        Material(void=True, plasticity={"yield": 1.0})


def test_loading_paths():
    p = LoadingPath.from_spec(
        {"times": [0, 1, 3], "increments": [2, 4], "strain": {"11": [0.01, -0.01]},
         "stress": {"21": 5.0}, "temperature": 20}
    )  # fmt: skip
    assert p.controls == (True, False, False, False, False, False)
    assert p.values[1][0] == 0.01 and p.values[2][5] == 5.0 and p.temperature == (0, 20, 20)
    assert np.allclose(p.schedule(), [0.5, 1, 1.5, 2, 2.5, 3])
    values, temp = p.at(2.0)
    assert values[0] == pytest.approx(0.0) and values[5] == 5.0 and temp == 20
    assert LoadingPath.from_spec(p.to_dict()) == p
    parsed = LoadingPath.parse("t=0,1,3 n=2,4 E11=0,0.01,-0.01 S12=5 dT=20")
    assert parsed == p
    tension = LoadingPath.uniaxial(2, times=[0, 10], stress=100.0, increments=5)
    assert not any(tension.controls) and tension.values[-1][2] == 100.0
    for bad, match in [
        ({"times": [0, 1, 1]}, "increasing"),
        ({"times": [0, 1], "strain": {"11": [0.1, 0.2]}}, "natural state"),
        ({"times": [0, 1], "strain": {"11": 1}, "stress": {"11": 1}}, "twice"),
        ({"times": [0, 1], "strain": {"14": 1}}, "unknown component"),
        ({"times": [0, 1, 2], "strain": {"11": [0, 1, 2, 3]}}, "one value per time"),
        ({"times": [0, 1], "increments": [1, 2]}, "increments"),
        ({"strain": {"11": 1}}, "times"),
    ]:
        with pytest.raises(ValueError, match=match):
            LoadingPath.from_spec(bad)
    with pytest.raises(ValueError, match="unknown item"):
        LoadingPath.parse("t=0,1 X11=1")


def test_material_point():
    """Uniaxial responses against closed forms: linear isotropic and kinematic
    hardening and Voce's saturation are integrated exactly; Norton's creep; the
    Armstrong-Frederick hardening converges at first order in the step."""
    tension = LoadingPath.uniaxial(0, times=[0, 1], strain=0.01, increments=20)
    res = simulate_point(plastic(yield_stress=300.0, hardening=2000.0, kinematic=[(3000, 0)]),
                         tension)  # fmt: skip
    s = res.stress[:, 0]
    exact = np.where(s <= 300, s / E, s / E + (s - 300) / 5000.0)
    assert np.allclose(res.strain[:, 0], exact, rtol=0, atol=1e-15)
    assert np.abs(res.stress[:, 1:]).max() < 1e-9 and res.iterations.max() <= 2
    voce = plastic(yield_stress=300.0, isotropic=[(200.0, 30.0)])
    res = simulate_point(voce, LoadingPath.uniaxial(0, times=[0, 1], strain=0.05, increments=25))
    s, p = res.stress[:, 0], res.plastic
    assert np.allclose(p, np.maximum(res.strain[:, 0] - s / E, 0.0), atol=1e-12)
    assert np.allclose(s[p > 0], 300 + 200 * (1 - np.exp(-30 * p[p > 0])), rtol=1e-10)
    # creep under 100 MPa (reached in 1 s) for 1000 s: deps_p/dt = (sigma / K)^n
    creep = plastic(yield_stress=0.0, viscosity=500.0, exponent=4.0)
    res = simulate_point(creep, LoadingPath.uniaxial(0, times=[0, 1, 1001], stress=100.0,
                                                     increments=[10, 100]))  # fmt: skip
    rate = (100.0 / 500.0) ** 4
    expected = rate / 5.0 + rate * 1000.0  # the ramp, then the hold
    assert res.plastic[-1] == pytest.approx(expected, rel=1e-4)
    errors = []
    af = plastic(yield_stress=300.0, kinematic=[(1e5, 500.0)])
    for n in (40, 400):
        res = simulate_point(af, LoadingPath.uniaxial(0, times=[0, 1], strain=0.02, increments=n))
        s, ep = res.stress[:, 0], res.plastic
        exact = 300 + 1e5 / 500 * (1 - np.exp(-500 * ep))
        errors.append(np.abs(s - exact)[ep > 0].max())
    assert errors[1] < 0.15 * errors[0]


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_stresses_that_no_strain_gives(kinematics):
    """A point drawn by its stress beyond what its material bears: its path ends there, and says
    when. (Its strain grew until any stress was within the round-off of its own: a path in two
    was given a strain of 1e10 with another stress than the one prescribed.)"""
    perfect = plastic(yield_stress=200.0)
    saturated = plastic(yield_stress=80.0, isotropic=[(320.0, 56.0)])
    kinematic = plastic(yield_stress=70.0, kinematic=[(25990.0, 113.0)])  # 70 + 230 MPa
    for material, limit in ((perfect, 200.0), (saturated, 400.0), (kinematic, 300.0)):
        for component, share in ((0, 1.0), (5, 3**-0.5)):
            for factor in (1.02, 1.5):
                for n in (1, 7):
                    path = LoadingPath.uniaxial(component, times=[0, 1], increments=n,
                                                stress=factor * share * limit)  # fmt: skip
                    with pytest.raises(RuntimeError, match="no convergence at time") as failure:
                        simulate_point(material, path, kinematics=kinematics)
                    time = float(str(failure.value).split("at time ")[1].split()[0])
                    if material is perfect and kinematics == "small":
                        assert time == pytest.approx(1 / factor, abs=1e-3)
                    assert time < 1 / factor + 0.2
    # below its limit, a point goes on
    path = LoadingPath.uniaxial(0, times=[0, 1], stress=199.0, increments=3)
    assert simulate_point(perfect, path, kinematics=kinematics).stress[-1, 0] == pytest.approx(199)


def test_corners_with_little_hardening():
    """Loadings by the stress that turn back, with a hardening of 1/100 to 1e-6 of the modulus: the
    first correction, that of the plastic tangent, is as many times too long. Near its
    saturation, a law heated and drawn along all its components ended there, or went on with
    strains of 1e11."""
    for ratio in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        for n in (1, 2, 3, 6):
            material = plastic(yield_stress=200.0, hardening=ratio * E)
            path = LoadingPath.uniaxial(0, times=[0, 1, 2, 3], stress=[0, 210.0, 0.0, -220.0],
                                        increments=n)  # fmt: skip
            res = simulate_point(material, path)
            first, second = np.interp([1, 2], res.times, res.strain[:, 0])
            assert first - 210 / E == pytest.approx(second) == pytest.approx(10 / (ratio * E))
            assert res.plastic[-1] == pytest.approx(20 / (ratio * E))
    voce = Plasticity(yield_stress=200.0, isotropic=[(200.0, 1.5)])
    material = Material(young=E, poisson=NU, expansion=1e-5, plasticity=voce)
    stress = np.array([-210.0, -34.0, -144.0, -162.0, -48.0, -96.0])
    normal, double = np.array([1, 1, 1, 0, 0, 0]), np.array([1, 1, 1, 2, 2, 2])
    deviator = stress - stress[:3].mean() * normal
    mises = np.sqrt(1.5 * deviator @ (double * deviator))
    p = -np.log(1 - (mises - 200) / 200) / 1.5
    strain = (1 + NU) / E * double * stress - NU / E * stress[:3].sum() * normal
    strain += 1.5 * p / mises * double * deviator + 1e-5 * 100 * normal
    for n in (1, 2, 5, 10):
        path = LoadingPath((0, 1, 2), (np.zeros(6), stress, stress / 2), (False,) * 6,
                           (0, 100, 0), (n,))  # fmt: skip
        res = simulate_point(material, path)
        top = [np.interp(1, res.times, res.strain[:, c]) for c in range(6)]
        assert np.allclose(top, strain, rtol=1e-6, atol=0) and res.plastic[-1] == pytest.approx(p)


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_unloaded_to_no_stress(kinematics):
    """A point loaded within its elastic domain and unloaded to zero, by its stress or by its
    strain, then held there: it comes back to no strain, but for the round-off of the strain that
    it takes off, which ends the corrections of a stress without a scale. (They went on down to
    the smallest numbers, by twenty of them, where Gurson's law divided by zero.)"""
    metal = plastic(yield_stress=300.0, hardening=1000.0)
    porous = {"criterion": "gurson", "yield": 300.0, "porosity": 0.01, "hardening": 1000.0}
    for material in (metal, Material(young=E, poisson=NU, porous_plasticity=porous)):
        for n in (1, 2, 5, 10):
            path = {"times": [0, 1, 2, 3], "increments": n}
            for load in ({"stress": {"11": [0, 100.0, 0, 0]}}, {"stress": {"12": [0, 150.0, 0, 0]}},
                         {"strain": {"11": [0, 5e-4, 0, 0]}}):  # fmt: skip
                res = simulate_point(material, path | load, kinematics=kinematics)
                assert res.iterations.max() <= 3 and np.abs(res.strain[n]).max() > 4e-4
                assert np.abs(res.strain[2 * n :]).max() < 1e-14


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_evaluations_of_a_path_that_ends(kinematics, monkeypatch):
    """A creep held beyond its rupture, a metal drawn beyond its yield: the corrections of a step
    that fail are left after a few halvings, and the whole path takes some hundreds of evaluations
    of the law."""
    calls, update = [], nl._update
    monkeypatch.setattr(nl, "_update", lambda *a, **k: calls.append(1) or update(*a, **k))
    creep = Material(young=150e3, poisson=NU,
                     plasticity={"yield": 0.0, "norton": {"K": 800.0, "n": 5.0}},
                     damage={"law": "kachanov", "A": 500.0, "r": 4.0, "k": 6.0})  # fmt: skip
    held = {"11": [0, 250.0, 250.0], "12": [0, 125.0, 125.0]}
    for material, path in (
        (creep, {"times": [0, 0.1, 3.0], "increments": [10, 5], "stress": held}),
        (plastic(yield_stress=200.0), {"times": [0, 1], "increments": 7, "stress": {"11": 300.0}}),
    ):
        calls.clear()
        with pytest.raises(RuntimeError, match=r"no convergence at time 0\.6"):
            simulate_point(material, path, kinematics=kinematics)
        assert len(calls) < 800


def test_a_porous_point_by_any_increments():
    """A porous metal (Rousselier) drawn along its three axes under a shear stress, in finite
    strains: its shear strain is the same, to the order of the increments, for any number of them.
    (Its first plastic correction, that of a nearly singular tangent, was halved down to any
    residual a little smaller, by thirty halvings: the shear strain went to -8, -16 or -70.)"""
    for (yielded, porosity, hardening, sigma1), strain, shear, exact in (
        ((250.0, 0.01, 500.0, 200.0), (0.05, 0.025, 0.025), 75.0, 0.1508),
        ((250.0, 0.05, 100.0, 200.0), (0.01, 0.01, 0.01), 125.0, 0.1293),
        ((100.0, 0.005, 100.0, 300.0), (0.02, 0.0, 0.02), 50.0, 0.3414),
    ):
        law = {"criterion": "rousselier", "yield": yielded, "porosity": porosity, "D": 2.0,
               "hardening": hardening, "sigma1": sigma1}  # fmt: skip
        material = Material(young=E, poisson=NU, porous_plasticity=law)
        path = {"times": [0, 1], "strain": dict(zip(("11", "22", "33"), strain, strict=True)),
                "stress": {"12": shear}}  # fmt: skip
        for n in (1, 4, 10, 50):
            res = simulate_point(material, {**path, "increments": n}, kinematics="finite")
            assert res.stress[-1, 5] == pytest.approx(shear)
            assert 0.99 * exact < res.strain[-1, 5] < (1 + min(0.7, 2.5 / n)) * exact


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_a_soft_metal_cooled_as_it_is_unloaded(kinematics):
    """Thermal strains of six hundred times the strain at the yield: where the temperature and the
    stress turn back together, in finite strains, the pressures out of balance make the shears of
    the plastic tangent far too long. The end is the elastic unloading, by any increments."""
    metal = Plasticity(yield_stress=0.3, isotropic=[(0.3, 70.0)])
    material = Material(young=7e4, poisson=0.337, expansion=2.4e-5, plasticity=metal)
    left = {"small": [0.02511, -0.00837, -0.01674], "finite": [0.0302, -0.0100, -0.0195]}
    for n in (1, 2, 3, 6, 10, 30):
        path = {"times": [0, 1, 2], "temperature": [0, 100, 0], "increments": n,
                "stress": {"11": [0, 0.48, 0.24], "33": [0, -0.12, -0.06]}}  # fmt: skip
        res = simulate_point(material, path, kinematics=kinematics)
        assert res.strain[-1, :3] == pytest.approx(left[kinematics], abs=1e-4)
        top = np.array([np.interp(1, res.times, res.strain[:, c]) for c in range(3)])
        assert top - res.strain[-1, :3] == pytest.approx(0.0024 * np.ones(3), rel=0.05)
        assert res.plastic[-1] == pytest.approx(np.interp(1, res.times, res.plastic))


@pytest.mark.parametrize("kinematics", ["small", "finite"])
@pytest.mark.parametrize("criterion", ["elliptic", "gurson"])
def test_an_elastic_cycle_of_a_heated_porous_metal(criterion, kinematics):
    """A porous metal heated and pulled below its yield, then unloaded and heated again, ends with
    its thermal strain alone, by any increments: the first trial of a step holds the change of the
    temperature. (Without it, the pressure of the strains held yielded the pores, and the point
    ended in finite strains with strains of 1.5 to 26 for 0.0021.)"""
    law = {"criterion": criterion, "yield": 150.0, "porosity": 0.003, "hardening": 10.0,
           **({"C": 1.7, "F": 0.2} if criterion == "elliptic" else {})}  # fmt: skip
    material = Material(young=350e3, poisson=0.37, expansion=7e-6, porous_plasticity=law)
    path = {
        "times": [0, 1, 2, 3],
        "stress": {"22": [0, 90, 45, 0]},
        "temperature": [0, 120, 30, 300],
    }
    swelling = 7e-6 * 300 if kinematics == "small" else np.expm1(7e-6 * 300)
    for n in (1, 5, 10):
        res = simulate_point(material, {**path, "increments": n}, kinematics=kinematics)
        assert res.strain[-1] == pytest.approx([swelling] * 3 + [0.0] * 3, abs=1e-9)
        assert not res.plastic.any() and res.info["cuts"] == 0


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_a_damaging_bar_held_and_cooled(kinematics):
    """A bar of a metal that damages, held along its axis, pulled across it at half its yield and
    cooled by 500 K, by any increments: a step starts from the elastic strains of the temperature,
    those of the free components beside an axis that is held. (From their thermal strains alone,
    the point was triaxial, and a single increment broke it, with strains of 1e5.)"""
    material = Material(young=E, poisson=NU, expansion=2e-5,
                        plasticity={"yield": 250.0, "hardening": 500.0},
                        damage={"law": "lemaitre", "S": 1.0, "s": 2.0})  # fmt: skip
    path = {"times": [0, 1], "strain": {"11": 0.0}, "stress": {"22": 125.0},
            "temperature": [0, -500.0]}  # fmt: skip
    ends = {n: simulate_point(material, {**path, "increments": n}, kinematics=kinematics)
            for n in (1, 2, 5, 60)}  # fmt: skip
    for res in ends.values():
        assert res.info["cuts"] == 0 and res.plastic[-1] < 5e-4  # (the damage)
        assert res.strain[-1] == pytest.approx(ends[60].strain[-1], abs=2e-3)
        assert res.stress[-1] == pytest.approx(ends[60].stress[-1], abs=0.5)
    # the thermal strain, 0.01, and half of the plastic one along each free axis (von Mises)
    assert ends[60].strain[-1, 1:3].mean() == pytest.approx(-0.01 - 0.5 * 0.0092, abs=2e-4)
    assert ends[60].stress[-1, 0] == pytest.approx(292.8, rel=2e-2)


def test_a_strained_point_that_is_heated():
    """In finite strains the elastic answer to a temperature multiplies the gradient: a concrete
    strained by 8 %, damaged at 60 %, heated by 480 K and unloaded in part ends with the stresses
    asked for in one increment as in many. (Added to the gradient, it left the point elsewhere, or
    without an equilibrium.) Free of stress, the heated point is ``exp(alpha T) F``."""
    law = {"law": "mazars", "threshold": 7.3e-4, "tension": [0.8, 680.0],
           "compression": [1.2, 136.0]}  # fmt: skip
    concrete = Material(young=E, poisson=NU, expansion=2.17e-4, damage=law)
    path = {"times": [0, 1, 2, 3], "temperature": [0, -390, -390, 80],
            "strain": {"12": [0, 4e-3, 0, 9e-4]},
            "stress": {"11": [0, 0, 79, 60], "22": [0, 0, -54, 17], "33": [0, 0, -54, 21],
                       "23": [0, 0, 12, -40], "31": [0, 0, -24, -39]}}  # fmt: skip
    ends = [simulate_point(concrete, {**path, "increments": n}, kinematics="finite")
            for n in (1, 3, 20)]  # fmt: skip
    for res in ends:
        assert res.stress[-1, :5] == pytest.approx([60, 17, 21, -40, -39], abs=1e-4)
        assert res.strain[-1] == pytest.approx(ends[-1].strain[-1], abs=1e-6)
        assert np.abs(res.strain).max() < 0.1

    metal = plastic(yield_stress=150.0, hardening=200.0, expansion=1e-4)
    path = {"times": [0, 1, 2, 3], "temperature": [0, 0, 0, 900], "increments": [60, 4, 1],
            "stress": {"11": [0, -300, 0, 0], "12": [0, 90, 0, 0]}}  # fmt: skip
    res = simulate_point(metal, path, kinematics="finite")
    unloaded, heated = (np.eye(3) + _upper(res.strain[res.times == t][-1]) for t in (2.0, 3.0))
    assert np.abs(unloaded - np.eye(3)).max() > 0.3 and res.info["cuts"] == 0
    assert heated == pytest.approx(np.exp(1e-4 * 900) * unloaded, abs=1e-9)
    assert res.plastic[-1] == res.plastic[res.times == 2.0][-1]


def test_stretches_and_shears_that_are_prescribed():
    """The bound of the stretches of a point, a thousandth to a thousand, is for those that its
    stresses give: a point pressed to a two-thousandth of its length, or sheared five thousand
    times, by its strains has the stresses of its law (Hencky's, and the shear modulus times the
    shear), and one pressed as far by its stress has no solution there. Free along its axes, a
    point sheared twenty thousand times has the stretches of the least energy."""
    hencky, bulk, shear = Material(young=100.0, poisson=0.3), 100 / 1.2, 100 / 2.6
    for stretch in (0.0011, 0.0009, 0.0005):
        for n in (1, 10):
            path = {"times": [0, 1], "increments": n,
                    "strain": {"11": stretch - 1.0, "22": 0.0, "33": 0.0}}  # fmt: skip
            res = simulate_point(hencky, path, kinematics="finite")
            pressure = (bulk + 4 / 3 * shear) * np.log(stretch) / stretch
            assert res.stress[-1, 0] == pytest.approx(pressure, rel=1e-6)
    rubber = Material(hyperelasticity={"model": "neo_hookean", "mu": 2.0, "bulk": 10.0})
    held = dict.fromkeys(("11", "22", "33", "23", "31"), 0.0)
    path = {"times": [0, 1], "strain": {**held, "12": 5000.0}, "increments": 2}
    res = simulate_point(rubber, path, kinematics="finite")
    assert res.stress[-1, 5] == pytest.approx(2.0 * 5000.0)
    path = {"times": [0, 1], "strain": {"12": 20000.0}, "increments": 20}
    res = simulate_point(hencky, path, kinematics="finite")
    np.testing.assert_allclose(1.0 + res.strain[-1, :3], [32.0152, 32.0152, 0.05125], rtol=2e-5)
    stress = {"11": 100 * np.log(5e-4) / 5e-4}
    come = r"the stretches, sought from 1/1000 to 1000, had come to "
    with pytest.raises(RuntimeError, match=rf"no convergence at time 0\.4.*{come}1/(9|1000)"):
        path = {"times": [0, 1], "stress": stress, "increments": 10}
        simulate_point(hencky, path, kinematics="finite")
    rubber = Material(hyperelasticity={"model": "neo_hookean", "mu": 1.0, "bulk": 10.0})
    for increments in (1, 10, 50):
        path = {"times": [0, 1], "stress": {"11": 1.6e4}, "increments": increments}
        with pytest.raises(RuntimeError, match=come + "[1-9]"):
            simulate_point(rubber, path, kinematics="finite")


def test_a_metal_sheared_by_hundreds():
    """As a disc twisted under pressure, here free along its axes: von Mises' criterion gives its
    nominal shear stress, that of its yield over the shear, which the round-off of the strains lets
    known to a few thousandths. Where this would leave nothing of it, the path ends, and the error
    says why."""
    path = {"times": [0, 1], "increments": 20}
    for young, limit, hardening, shear in (
        (200e3, 250.0, 1000.0, 400.0),
        (70e3, 100.0, 100.0, 300.0),
        (120e3, 400.0, 0.0, 300.0),
    ):
        law = {"yield": limit, "hardening": hardening}
        metal = Material(young=young, poisson=0.3, plasticity=law)
        res = simulate_point(metal, {**path, "strain": {"12": shear}}, kinematics="finite")
        nominal, stretch = res.stress[-1, 5], 1.0 + res.strain[-1, 1]
        equivalent = nominal * np.hypot(shear, np.sqrt(3.0) * stretch)
        assert equivalent == pytest.approx(limit + hardening * res.plastic[-1], rel=5e-3)
        assert np.abs(res.stress[-1, :5]).max() < 0.1 * nominal
    # the last shear, about: it depends on the increments, and on the round-off of the platform
    for limit, last in ((1.0, 300), (12.0, 550), (60.0, 850)):
        soft = Material(young=120e3, poisson=0.3, plasticity={"yield": limit, "hardening": 0.0})
        reason = r"\(the round-off of a strain of (.*) is .*% of the stresses\)"
        with pytest.raises(RuntimeError, match=r"no convergence at time .*" + reason) as error:
            simulate_point(soft, {**path, "strain": {"12": 1500.0}}, kinematics="finite")
        assert float(re.search(reason, str(error.value))[1]) == pytest.approx(last, rel=0.5)


def test_a_point_crushed_beyond_what_it_bears():
    """The nominal stress of a bar of Saint-Venant and Kirchhoff, E l (l² - 1) / 2 at the stretch l,
    is the least at l = 1 / sqrt(3), and the pressure of a neo-Hookean cube, K (1 - J) J^(2/3), the
    largest at J = 0.4. Pressed farther, the point ends with an error that says when, by any
    increments, and not in the state turned inside out that bears this stress too."""
    bar = Material(young=100.0, poisson=0.3, hyperelasticity={"model": "saint_venant_kirchhoff"})
    cube = Material(hyperelasticity={"model": "neo_hookean", "mu": 1.0, "bulk": 10.0})
    pressed = {"11": -1.0, "22": -1.0, "33": -1.0}
    for material, axes, largest in (
        (bar, {"11": -1.0}, 100 / 27**0.5),
        (cube, pressed, 6 * 0.4 ** (2 / 3)),
    ):
        for n in (1, 10):
            path = {"times": [0, 1], "increments": n}
            for factor in (1.04, 2.0):
                stress = {c: factor * largest * v for c, v in axes.items()}
                with pytest.raises(RuntimeError, match="no convergence at time") as error:
                    simulate_point(material, {**path, "stress": stress}, kinematics="finite")
                time = float(str(error.value).split("at time ")[1].split()[0])
                assert time == pytest.approx(1 / factor, rel=2e-3)
                assert "(" not in str(error.value)  # (far from the bounds of the stretches)
            stress = {c: 0.98 * largest * v for c, v in axes.items()}
            res = simulate_point(material, {**path, "stress": stress}, kinematics="finite")
            stretch = 1.0 + res.strain[-1, 0]
            assert res.stress[-1, 0] == pytest.approx(-0.98 * largest)
            if material is bar:
                assert 1 / 3**0.5 < stretch < 1.0
                assert 50 * stretch * (stretch**2 - 1) == pytest.approx(-0.98 * largest)
            else:
                assert 0.4 < stretch**3 < 1.0


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_a_brittle_point_that_opens_at_once(kinematics):
    """A brittle point whose cracks close, pushed and sheared, free along its other axes: a crack
    opens at once there, by some tens of times the strain of the point, and no step is short enough
    to have an equilibrium nearby. The point goes on, to the same end by any number of increments,
    and not to the strains of 1e6 where the nominal stresses of a broken point vanish."""
    linear = {"threshold": 4e-4, "ultimate": 1.3e-2, "split": "spectral", "softening": "linear"}
    smooth = {**linear, "ultimate": 9.1e-3, "softening": "exponential"}
    for law, along, shear, opening in (
        (linear, -0.002, 0.008, {"small": 0.26495, "finite": 0.30051}),
        (smooth, -0.00215, 0.00996, {"small": 0.31488, "finite": 0.36487}),
    ):
        material = Material(young=E, poisson=NU, damage=law)
        for n in (1, 5, 50):
            path = {"times": [0, 1], "increments": n, "strain": {"22": along, "12": shear}}
            res = simulate_point(material, path, kinematics=kinematics)
            assert res.strain[-1, 0] == pytest.approx(opening[kinematics], rel=1e-3)
            assert np.abs(res.stress[-1, [0, 2, 3, 4]]).max() < 1e-6 * np.abs(res.stress).max()
            assert np.diff(res.strain[:, 0]).max() > 0.1 and np.abs(res.strain).max() < 0.5


def test_consistent_tangent():
    """The tangent of the implicit update against finite differences (symmetric part)."""
    m = plastic(yield_stress=200.0, hardening=500.0, isotropic=[(100.0, 20.0)],
                kinematic=[(5e4, 300.0), (1e4, 0.0)], viscosity=80.0, exponent=6.0)  # fmt: skip
    params = m.plasticity.params(*m.lame)[None]
    rng = np.random.default_rng(1)
    width = state_width(2)
    for viscous in (True, False):
        par = params.copy()
        if not viscous:
            par[0, 4:6] = 0.0
        old = np.zeros((1, width))
        old[0, :6] = rng.normal(0, 2e-3, 6)
        old[0, 6] = 0.01
        for k in range(2):  # deviatoric backstresses
            x = rng.normal(0, 30.0, 6)
            x[:3] -= x[:3].mean()
            old[0, 7 + 6 * k : 13 + 6 * k] = x
        strain = rng.normal(0, 4e-3, 6)
        strain[0] += 6e-3

        def update(eps, old=old, par=par):
            new = np.zeros_like(old)
            sig, tan = np.zeros((1, 6)), np.zeros((1, 6, 6))
            data = (
                np.zeros((1, 6, 6)),
                np.zeros((1, 6)),
                par,
                2,
                np.zeros((1, 1, 6)),
                np.zeros((1, 1, 7)),
                np.zeros((1, 1, 1)),
                np.zeros(1, dtype=np.int64),
            )
            failed = update_points(np.array([1]), np.array([0]), np.array([0]), data, eps[None],
                                   0.0, 0.5, old, new, sig, tan, 0, 1.0)  # fmt: skip
            assert failed == 0
            return sig[0], tan[0], new[0]

        _, tan, new = update(strain)
        assert new[6] > old[0, 6]  # a plastic step
        fd = np.zeros((6, 6))
        h = 1e-7
        for j in range(6):
            d = np.zeros(6)
            d[j] = h
            fd[:, j] = (update(strain + d)[0] - update(strain - d)[0]) / (2 * h)
        assert np.allclose(tan, 0.5 * (fd + fd.T), rtol=1e-4, atol=1e-4 * np.abs(fd).max())


def test_homogeneous_element():
    """A homogeneous volume element follows its material point exactly, with linear and
    quadratic elements under periodic and kinematic conditions, along a cyclic path that
    mixes strain and stress components with a change of temperature."""
    m = Material(young=E, poisson=NU, expansion=1e-5, plasticity=Plasticity(
        300.0, isotropic=[(200.0, 30.0)], kinematic=[(5e4, 300.0)], viscosity=150.0,
        exponent=6.0))  # fmt: skip
    path = {"times": [0, 10, 20, 30], "increments": [8, 8, 8],
            "strain": {"11": [0.01, -0.01, 0.0]}, "stress": {"12": [40, -40, 0]},
            "temperature": [50, 50, 0]}  # fmt: skip
    ref = simulate_point(m, path)
    for order, bc in [(1, "periodic"), (1, "kubc"), (2, "periodic")]:
        mesh = box_mesh((2, 2, 2), order=order, perturb=0.2)
        res = NonlinearFEProblem(mesh, {0: m}, bc).run(path)
        assert np.allclose(res.stress, ref.stress, rtol=0, atol=2e-6 * np.abs(ref.stress).max())
        assert np.allclose(res.strain, ref.strain, rtol=0, atol=1e-9)
        assert res.plastic[-1] == pytest.approx(ref.plastic[-1], rel=1e-6)
        assert res.phases[0]["plastic"][-1] == pytest.approx(ref.plastic[-1], rel=1e-6)


def test_elastic_paths_match_condensation():
    """With linear behaviours, a path reaches the solution of the condensed linear
    problem in one Newton iteration."""
    m0 = Material(young=2.8, poisson=0.39, expansion=95e-6)
    m1 = Material(young=89.0, poisson=0.3, expansion=5.5e-6)
    rng = np.random.default_rng(3)
    mesh = box_mesh((3, 3, 3), phase=lambda c: (rng.random(len(c)) < 0.35).astype(int),
                    perturb=0.2)  # fmt: skip
    mats = {0: m0, 1: m1}
    loading = Loading.mixed(strain={"11": 0.01}, stress={"22": 0, "33": 0, "23": 0, "31": 0,
                            "12": 0.002}, temperature=50.0)  # fmt: skip
    for bc in ("periodic", "kubc"):
        sol = make_problem(mesh, mats, "elastic", bc).solve(loading)
        res = NonlinearFEProblem(mesh, mats, bc).run(
            {"times": [0, 1], "increments": 1, "strain": {"11": 0.01}, "stress": {"12": 0.002},
             "temperature": 50.0}
        )  # fmt: skip
        assert np.allclose(res.strain[-1], tensor_to_voigt(sol.strain, strain=True), atol=1e-14)
        assert np.allclose(res.stress[-1], tensor_to_voigt(sol.stress, strain=False), atol=1e-12)
        assert res.iterations.tolist() == [1]


def test_plastic_laminate():
    """A periodic laminate of an elasto-viscoplastic and an elastic layer: the finite
    element solution is uniform in each layer and follows the exact laminate response
    along a cyclic path with a shear stress and a change of temperature."""
    soft = Material(young=70e3, poisson=0.33, plasticity=Plasticity(
        100.0, isotropic=[(80.0, 20.0)], kinematic=[(2e4, 200.0)], viscosity=50.0,
        exponent=5.0))  # fmt: skip
    hard = Material(young=E, poisson=NU, expansion=12e-6)
    path = {"times": [0, 1, 2, 3], "increments": [6, 6, 6],
            "strain": {"11": [0.006, -0.004, 0.003]}, "stress": {"12": [20, -20, 0]},
            "temperature": [30, 30, 0]}  # fmt: skip
    strain, stress = laminate_path([soft, hard], [0.5, 0.5], path)
    mesh = box_mesh((2, 2, 4), upper=(1.0, 1.0, 1.0), phase=lambda c: (c[:, 2] > 0.5).astype(int))
    res = NonlinearFEProblem(mesh, {0: soft, 1: hard}, "periodic").run(path, fields=True)
    assert np.allclose(res.stress, stress, rtol=0, atol=2e-6 * np.abs(stress).max())
    assert np.allclose(res.strain, strain, rtol=0, atol=1e-8)
    assert sorted(res.fields) == [1.0, 2.0, 3.0]
    fields = res.fields[3.0]
    soft_p = fields["p"][res.support.phase == 0]
    assert np.ptp(soft_p) < 1e-6 * soft_p.max() and np.all(fields["p"][res.support.phase == 1] == 0)
    assert res.phases[0]["plastic"][-1] == pytest.approx(soft_p.mean(), rel=1e-9)


def test_steps_are_divided():
    """A step that does not converge is divided; Voce's saturation is integrated
    exactly whatever the steps."""
    m = plastic(yield_stress=300.0, isotropic=[(200.0, 30.0)])
    mesh = box_mesh((1, 1, 1))
    res = NonlinearFEProblem(mesh, {0: m}, "periodic", max_newton=1).run(
        LoadingPath.uniaxial(0, times=[0, 1], strain=0.05, increments=1)
    )
    assert res.info["cuts"] > 0 and res.n_steps > 1
    s = res.stress[-1, 0]
    p = res.plastic[-1]
    assert s == pytest.approx(300 + 200 * (1 - np.exp(-30 * p)), rel=1e-6)
    with pytest.raises(RuntimeError, match="no convergence"):
        NonlinearFEProblem(mesh, {0: m}, "periodic", max_newton=0, max_cuts=2).run(
            LoadingPath.uniaxial(0, times=[0, 1], strain=0.05, increments=1)
        )


def test_prediction_of_a_step():
    """The prediction of a step from the steps before it (``nonlinear._predicted``): at
    the first order it is exact for unknowns that follow a straight line in time, at the
    second for a parabola, whatever the steps. The next step is predicted at the second
    order where it would have predicted the last step clearly better than the first, on
    a response that does not turn (``nonlinear._second_order``)."""
    rng = np.random.default_rng(0)
    b = 1.0 + 0.2 * rng.normal(size=7)  # the fluctuation: q(t) = b t + c t^2
    c = 0.1 * rng.normal(size=7)
    h = 1.0 + 0.2 * rng.normal(size=2)  # the macroscopic unknowns likewise
    k = 0.1 * rng.normal(size=2)
    times = np.array([0.0, 0.3, 0.8, 1.0, 1.7])

    def step(i, curved=1.0):
        """The converged step from ``times[i - 1]`` to ``times[i]`` (segment 0)."""
        t0, t1 = times[i - 1], times[i]
        dq = b * (t1 - t0) + curved * c * (t1**2 - t0**2)
        de = h * (t1 - t0) + curved * k * (t1**2 - t0**2)
        return (0, t1 - t0, dq, de)

    last, target = step(2, 0.0), step(3, 0.0)  # a straight line
    dq, de = nl._predicted(target[1], last)
    assert np.allclose(dq, target[2], rtol=1e-13) and np.allclose(de, target[3], rtol=1e-13)
    before, last, target = step(2), step(3), step(4)  # a parabola, unequal steps
    dq, de = nl._predicted(target[1], last, before)
    assert np.allclose(dq, target[2], rtol=1e-12, atol=1e-13)
    assert np.allclose(de, target[3], rtol=1e-12, atol=1e-13)
    first = nl._predicted(target[1], last)[0]
    assert 0.01 < np.linalg.norm(first - target[2]) / np.linalg.norm(target[2]) < 0.25
    assert nl._second_order(target, last, before)

    def steps(*rates):
        """Steps of one unit of time whose unknowns move at these rates."""
        return [(0, 1.0, rate * np.ones(3), rate * np.ones(1)) for rate in rates]

    # rates 4, 5, then 6: the second order is exact, the first one a sixth off
    one, two, three = steps(4.0, 5.0, 6.0)
    assert nl._second_order(three, two, one)
    # a response that turns: rates 1, 2, then 2 again (the first order predicts 2, the
    # second 3); rates 1, 2, then 3 (the second order is exact, but the first one is a
    # third off for the fluctuation and for the macroscopic unknowns: too far)
    one, two, three = steps(1.0, 2.0, 2.0)
    assert not nl._second_order(three, two, one)
    one, two, three = steps(1.0, 2.0, 3.0)
    assert not nl._second_order(three, two, one)
    # the steps of another segment of the path, or too few steps: the first order
    elsewhere = (1, *before[1:])
    assert not nl._second_order(target, last, elsewhere)
    assert not nl._second_order(target, last, None)
    assert not nl._second_order(target, None, None)
    assert np.array_equal(nl._predicted(target[1], last, elsewhere)[0], first)


def test_secant_of_the_condensed_block():
    """The condensed block of the macroscopic unknowns kept from an earlier linearization,
    updated by the secant of a correction (``nonlinear._secant``): the updated block maps
    the step to the change of the condensed residual. Symmetric, it stays symmetric
    positive definite (BFGS), a secant whose curvature along the step is far from that
    of the block being damped (Powell: a fifth of it at least, five times at most);
    otherwise it changes along the step only (Broyden), by five times its image at
    most."""
    rng = np.random.default_rng(1)
    m, p = rng.normal(size=(2, 5, 5))
    true = m @ m.T + 5.0 * np.eye(5)  # the block of the tangents as they are
    kept = true + 0.2 * p @ p.T  # the one of an earlier linearization
    step, before = rng.normal(size=(2, 5))
    new = nl._secant(kept, step, before, before + true @ step, True)
    assert np.allclose(new @ step, true @ step, rtol=1e-12)
    assert np.allclose(new, new.T, rtol=0, atol=1e-13 * np.abs(new).max())
    assert np.linalg.eigvalsh(new).min() > 0.0
    # the secants of a full set of steps: the block of the tangents, along these steps
    block = kept
    steps = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    for s in steps.T:
        block = nl._secant(block, s, before, before + true @ s, True)
    assert np.allclose(block @ steps[:, -1], true @ steps[:, -1], rtol=1e-12)
    assert np.linalg.norm(block - true) < np.linalg.norm(kept - true)
    # secants far from the block: a curvature of the other sign, or fifty times larger
    energy = step @ kept @ step
    for factor, bound in ((-1.0, 0.2), (50.0, 5.0)):
        damped = nl._secant(kept, step, before, before + factor * (kept @ step), True)
        assert step @ damped @ step == pytest.approx(bound * energy, rel=1e-12)
        assert np.allclose(damped, damped.T, rtol=0, atol=1e-13 * np.abs(damped).max())
        assert np.linalg.eigvalsh(damped).min() > 0.0
    assert nl._secant(kept, np.zeros(5), before, before, True) is kept
    skew = true + rng.normal(size=(5, 5))  # a block that is not symmetric
    new = nl._secant(kept, step, before, before + skew @ step, False)
    assert np.allclose(new @ step, skew @ step, rtol=1e-12)
    other = rng.normal(size=5)
    other -= (other @ step) / (step @ step) * step
    assert np.allclose(new @ other, kept @ other, rtol=1e-12)
    damped = nl._secant(kept, step, before, before + 100.0 * (kept @ step), False)
    moved = np.linalg.norm((damped - kept) @ step)
    assert moved == pytest.approx(5.0 * np.linalg.norm(kept @ step), rel=1e-12)
    assert np.allclose(damped @ other, kept @ other, rtol=1e-12)
    assert nl._secant(kept, np.zeros(5), before, before, False) is kept


def test_homogenize_paths(tmp_path):
    soft = plastic(yield_stress=100.0, hardening=1000.0)
    mats = {0: soft, 1: Material(young=E, poisson=NU)}
    mesh = box_mesh((2, 2, 2), phase=lambda c: (c[:, 0] > 0.5).astype(int))
    paths = {"tension": {"times": [0, 1], "increments": 4, "strain": {"11": 0.004}}}
    out = homogenize(mesh, mats, bcs=["periodic", "kubc", "mixed"], properties=[], paths=paths)
    assert sorted(out) == ["tension.kubc", "tension.periodic"]
    res = out["tension.periodic"]
    assert res.n_steps == 4 and res.components()["E11"] == pytest.approx(0.004)
    assert res.row()["property"] == "tension" and len(res.rows()) == 5
    image = mg.image.VoxelImage(np.zeros((4, 4, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="conforming mesh"):  # images: FFT, periodic only
        homogenize(image, mats, bcs=["kubc"], properties=[], paths=paths)
    with pytest.raises(ValueError, match="antipodal or kinematic"):
        NonlinearFEProblem(mesh, mats, "subc")
    # command line, on a mesh file
    mesh_file = tmp_path / "box.vtu"
    mg.io.save_mesh(mesh, mesh_file)
    (tmp_path / "mats.yaml").write_text(
        yaml.safe_dump({0: soft.to_config(), 1: {"young": E, "poisson": NU}}), encoding="utf-8"
    )
    report = tmp_path / "report.json"
    code = cli.main([
        "homogenize", str(mesh_file), "--materials", str(tmp_path / "mats.yaml"),
        "--property", "bulk_modulus", "--path", "tension: t=0,1 n=4 E11=0.004",
        "--curves", str(tmp_path / "curves"), "--periodic", "-o", str(report),
    ])  # fmt: skip
    assert code == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["paths"]["tension.periodic"]["S11"] == pytest.approx(res.stress[-1, 0], rel=1e-6)
    assert (tmp_path / "curves" / "box_tension_periodic.csv").exists()


def test_configuration_paths():
    base = {
        "model": {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.2},
        "domain": {"size": 4.0, "periodic": True},
        "mesh": {"size": 1.0},
        "homogenization": {
            "materials": {0: {"young": 7e4, "poisson": 0.33, "plasticity": {"yield": 100}},
                          1: {"young": 4e5, "poisson": 0.2}},
            "paths": {"tension": {"times": [0, 1], "strain": {"11": 0.01}}},
            "nonlinear": {"tolerance": 1e-7, "max_iterations": 20},
        },
    }  # fmt: skip
    cfg = load_config(base).homogenization
    assert cfg.properties == [] and cfg.method == "fe"
    assert cfg.options()["nonlinear"] == {"newton_tol": 1e-7, "max_newton": 20}
    bad = [
        ({"paths": {"bulk_modulus": {"times": [0, 1]}}}, "not a valid name"),
        ({"paths": {"a": {"times": [1, 0]}}}, "increasing"),
        ({"loadings": {"tension": {"strain": {"11": 0.01}}}}, "both a loading and a path"),
        ({"nonlinear": {"tol": 1}}, "unknown"),
        ({"boundary_conditions": ["subc"], "materials": {0: {"young": 1, "poisson": 0.3}}},
         "periodic, antipodal or kubc"),
        ({"method": "fft", "boundary_conditions": ["kubc"]}, "the FFT solver is periodic"),
        ({"nonlinear": {"integration": "simpson"}}, "integration"),
    ]  # fmt: skip
    for change, match in bad:
        data = json.loads(json.dumps(base))
        data["homogenization"].update(change)
        if change.get("method") == "fft":
            data.pop("mesh")
            data["voxels"] = {"shape": 8}
        with pytest.raises(ConfigError, match=match):
            load_config(data)
    # the integration of the elements of a mesh: every point, or their mean dilatation
    data = json.loads(json.dumps(base))
    data["homogenization"].update(integration="reduced", nonlinear={"integration": "full"})
    options = load_config(data).homogenization.options()
    assert options["integration"] == "bbar" and options["nonlinear"] == {"integration": "full"}
    # loading paths on voxels (FFT)
    data = json.loads(json.dumps(base))
    data.pop("mesh")
    data["voxels"] = {"shape": 8}
    data["homogenization"].update(method="fft", nonlinear={"integration": "full"})
    cfg = load_config(data).homogenization
    assert cfg.method == "fft" and cfg.options()["nonlinear"] == {"integration": "full"}
