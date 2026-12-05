"""The flow stresses of :mod:`morphogen.homogenization.flow_stress` against their closed
forms: the laws of Johnson and Cook, Zerilli and Armstrong, Cowper and Symonds, Ludwik,
Swift, Hockett and Sherby (their yield stresses, rates and temperatures); a bar pulled at a
material point (the stress on the flow stress of its plastic strain, rate and temperature
at every step, the heating of its plastic work, the rate effect against the quasi-static
curve); the failure of Johnson and Cook (the strain to failure of a tension and of a shear,
a broken point); the consistent tangents by differences; the configurations and their
errors; a composite of a plastic matrix by the FFT solver, in small and finite strains; the
constants of Johnson and Cook identified on curves at two rates."""

import copy
import math

import numpy as np
import pytest

from morphogen.homogenization import homogenize
from morphogen.homogenization.flow_stress import FLOW_LAWS, FlowStress
from morphogen.homogenization.identification import (
    Reference,
    get_parameter,
    identify_references,
)
from morphogen.homogenization.laws import analytic_model
from morphogen.homogenization.materials import Material, materials_from_config
from morphogen.homogenization.nonlinear import simulate_point
from morphogen.image import VoxelImage

E, NU = 200e3, 0.29
#: The constants of Johnson & Cook (1983) of their 4340 steel (MPa, K), its heat capacity
#: per unit volume (7830 kg/m3 x 477 J/(kg K), in MPa/K) and its constants of failure
#: (Johnson & Cook 1985)
STEEL = {"law": "johnson_cook", "A": 792.0, "B": 510.0, "n": 0.26, "C": 0.014, "m": 1.03,
         "melting": 1793.0, "room": 294.0}  # fmt: skip
RHO_C = 7830 * 477 * 1e-6
FAILURE = {"D1": 0.05, "D2": 3.44, "D3": -2.12, "D4": 0.002, "D5": 0.61}


def metal(**flow):
    return Material(young=E, poisson=NU, flow_stress=flow)


def tension(end, duration=1.0, increments=100, axis="11"):
    return {"times": [0, duration], "increments": increments, "strain": {axis: [0, end]}}


# -- the laws ------------------------------------------------------------------------------


def test_closed_forms_of_the_laws():
    """Each law against its formula, at plastic strains, rates and temperatures."""
    p = np.array([0.0, 0.01, 0.1, 0.5])
    jc = FlowStress.from_config(STEEL)
    hot = 294.0 + 0.4 * (1793.0 - 294.0)
    expected = (792 + 510 * p**0.26) * (1 + 0.014 * math.log(1000.0)) * (1 - 0.4**1.03)
    np.testing.assert_allclose(jc.yield_stress(p, 1000.0, hot), expected, rtol=1e-13)
    np.testing.assert_allclose(jc.yield_stress(p, 0.5), 792 + 510 * p**0.26, rtol=1e-13)
    assert jc.yield_stress(0.1, 1.0, 2000.0) == 0.0 and jc.yield_stress(0.0, 1.0, 250.0) == 792.0
    # Zerilli & Armstrong: the yield stress of bcc metals, the hardening of fcc ones, thermal
    za = {"law": "zerilli_armstrong", "C3": 0.0028, "C4": 0.000115}
    fcc = FlowStress.from_config({**za, "structure": "fcc", "C0": 46.5, "C2": 890.0})
    t, r = 400.0, 1e3
    arg = math.exp(-0.0028 * t + 0.000115 * t * math.log(r))
    np.testing.assert_allclose(fcc.yield_stress(p, r, t), 46.5 + 890 * np.sqrt(p) * arg)
    bcc = FlowStress.from_config({"law": "zerilli_armstrong", "structure": "bcc", "C0": 0.0,
                                  "C1": 1033.0, "C3": 0.00698, "C4": 0.000415, "C5": 266.0,
                                  "n": 0.289})  # fmt: skip
    arg = math.exp(-0.00698 * t + 0.000415 * t * math.log(r))
    np.testing.assert_allclose(bcc.yield_stress(p, r, t), 1033 * arg + 266 * p**0.289)
    # Cowper & Symonds, Ludwik, Swift, Hockett & Sherby
    cs = FlowStress.from_config({"law": "cowper_symonds", "A": 250.0, "B": 400.0, "n": 0.4,
                                 "D": 40.4, "q": 5.0})  # fmt: skip
    np.testing.assert_allclose(cs.yield_stress(p, 100.0),
                               (250 + 400 * p**0.4) * (1 + (100 / 40.4) ** 0.2))  # fmt: skip
    np.testing.assert_allclose(cs.yield_stress(p), 250 + 400 * p**0.4)
    sw = FlowStress.from_config({"law": "swift", "K": 550.0, "e0": 0.005, "n": 0.22})
    np.testing.assert_allclose(sw.yield_stress(p), 550 * (0.005 + p) ** 0.22)
    hs = FlowStress.from_config({"law": "hockett_sherby", "A": 150.0, "S": 400.0, "b": 6.0,
                                 "m": 0.8})  # fmt: skip
    np.testing.assert_allclose(hs.yield_stress(p), 400 - 250 * np.exp(-6 * p**0.8))
    lu = FlowStress.from_config({"law": "ludwik", "A": 200.0, "B": 300.0, "n": 0.5})
    np.testing.assert_allclose(lu.yield_stress(p), 200 + 300 * np.sqrt(p))
    # the derivatives of the flow stress by differences, for every law
    laws = [jc, fcc, bcc, cs, sw, hs, lu]
    assert sorted({law.law for law in laws}) == sorted(FLOW_LAWS)
    for law in laws:
        x = np.array([0.003, 0.05, 0.4])
        rate, temp = np.array([5.0, 300.0, 3e4]), np.array([300.0, 500.0, 800.0])
        _, sp, sr, st = law.flow(x, rate, temp)
        for k, (d, analytic) in enumerate(((1e-7, sp), (1e-4, sr), (1e-4, st))):
            args = [x, rate, temp]
            up = list(args)
            down = list(args)
            up[k], down[k] = (
                args[k] + d * np.maximum(args[k], 1e-3),
                args[k] - d * np.maximum(args[k], 1e-3),
            )
            fd = (law.flow(*up)[0] - law.flow(*down)[0]) / (up[k] - down[k])
            np.testing.assert_allclose(analytic, fd, rtol=1e-5, atol=1e-6, err_msg=law.law)


def test_a_bar_pulled_fast_and_heated():
    """A 4340 steel pulled at 1000/s, its plastic work heating it: at every step its stress
    is the flow stress of its plastic strain, plastic strain rate and temperature, the
    temperature rising by the work 0.9 sigma dp / (rho c); the bar is uniaxial (its lateral
    stresses vanish). The same bar pulled slowly at a constant temperature follows the
    quasi-static curve A + B p^n, and the fast one, without its heating, the same curve
    times 1 + C ln(pdot) where the plastic strain rate has reached that of the pull."""
    m = metal(**STEEL, heat_capacity=RHO_C)
    rate = 1000.0
    r = simulate_point(m, tension(0.3, 0.3 / rate, 150), tangent="full")
    p, s, t = r.plastic, r.stress[:, 0], np.asarray(r.times)
    dp, dt = np.diff(p), np.diff(t)
    law = m.flow_stress
    heat = np.concatenate([[0.0], np.cumsum(0.9 / RHO_C * s[1:] * dp)])
    on = dp > 0
    flow = law.yield_stress(p[1:], dp / dt, 294.0 + heat[1:])
    np.testing.assert_allclose(s[1:][on], flow[on], rtol=1e-9)
    assert np.abs(r.stress[:, 1:]).max() < 1e-6 * s.max()
    assert 60.0 < heat[-1] < 100.0  # some 80 K at a plastic strain of 0.29
    slow = simulate_point(metal(**STEEL), tension(0.2), tangent="full")
    p2 = slow.plastic
    np.testing.assert_allclose(slow.stress[p2 > 0, 0], 792 + 510 * p2[p2 > 0] ** 0.26,
                               rtol=1e-10)  # fmt: skip
    cold = simulate_point(metal(**STEEL), tension(0.3, 0.3 / rate, 150), tangent="full")
    pc = cold.plastic
    late = pc > 0.1  # the plastic strain rate at that of the pull, within 0.5 %
    np.testing.assert_allclose(cold.stress[late, 0],
                               (792 + 510 * pc[late] ** 0.26) * (1 + 0.014 * math.log(rate)),
                               rtol=1e-4)  # fmt: skip
    assert s[-1] < cold.stress[-1, 0]  # the heating softens the bar


def test_zerilli_armstrong_bar_at_temperatures():
    """An iron of Zerilli and Armstrong (bcc) pulled at 100/s at two temperatures of the
    path: its stress is that of the law at each temperature, lower when hot."""
    iron = {"law": "zerilli_armstrong", "structure": "bcc", "C0": 50.0, "C1": 1033.0,
            "C3": 0.00698, "C4": 0.000415, "C5": 266.0, "n": 0.289,
            "temperature": 300.0}  # fmt: skip
    m = metal(**iron)
    out = []
    for dtemp in (0.0, 200.0):
        path = {"times": [0, 0.001, 0.002], "increments": [5, 100],
                "strain": {"11": [0, 0.0, 0.2]}, "temperature": [0, dtemp, dtemp]}  # fmt: skip
        r = simulate_point(m, path, tangent="full")
        p, t = r.plastic, np.asarray(r.times)
        dp = np.diff(p)
        rate = np.where(np.diff(t) > 0, dp / np.where(np.diff(t) > 0, np.diff(t), 1.0), 0.0)
        flow = m.flow_stress.yield_stress(p[1:], rate, 300.0 + dtemp)
        on = dp > 0
        np.testing.assert_allclose(r.stress[1:, 0][on], flow[on], rtol=1e-9)
        out.append(r.stress[-1, 0])
    assert out[1] < 0.8 * out[0]


# -- failure -------------------------------------------------------------------------------


@pytest.mark.parametrize(("axis", "triaxiality"), [("11", 1 / 3), ("12", 0.0)])
def test_failure_of_johnson_cook(axis, triaxiality):
    """A steel pulled (triaxiality 1/3) or sheared (0) slowly at its room temperature breaks
    when its plastic strain reaches D1 + D2 exp(D3 sigma*): its stress then falls to the
    residual stiffness about its plastic strain, and stays there."""
    m = metal(**STEEL, failure=FAILURE)
    strain = 0.05 + 3.44 * math.exp(-2.12 * triaxiality)
    end = 1.4 * strain if axis == "11" else 2.8 * math.sqrt(3.0) * strain
    r = simulate_point(m, tension(end, 10.0, 400, axis), tangent="full")  # below 1/s
    k = 0 if axis == "11" else 5
    s, p = r.stress[:, k], r.plastic
    broken = np.flatnonzero(np.abs(s[1:]) < 1.0) + 1  # at most 1e-6 E (e - e_p): 0.5 MPa
    assert broken.size and np.all(np.diff(broken) == 1) and broken[-1] == len(s) - 1
    first = broken[0]
    assert p[first - 1] < strain <= p[first] + 1e-12
    assert np.all(p[first:] == p[first]) and np.abs(s[first - 1]) > 500.0
    assert m.flow_stress.failure_strain(triaxiality) == pytest.approx(strain)
    # none in compressions beyond -1/3; at least 1e-6
    assert np.isinf(m.flow_stress.failure_strain(-0.5))
    assert m.flow_stress.failure_strain(30.0) == pytest.approx(0.05 + 3.44 * math.exp(-63.6))


# -- tangents ------------------------------------------------------------------------------


def _tangent_error(law, e, old, dt, e_old, scale, dtemp=0.0):
    _, c, new = law.step(e, e_old, old, dt, dtemp)
    h = 1e-7 * np.abs(e).max()
    worst = 0.0
    for k in range(6):
        d = np.zeros(6)
        d[k] = h
        up = law.step(e + d, e_old, old, dt, dtemp)[0]
        down = law.step(e - d, e_old, old, dt, dtemp)[0]
        worst = max(worst, np.abs(c[:, :, k] - (up - down) / (2 * h)).max() / scale)
    return worst, new


@pytest.mark.parametrize(
    "flow",
    [
        {**STEEL, "heat_capacity": RHO_C, "failure": FAILURE},
        {"law": "zerilli_armstrong", "structure": "fcc", "C0": 46.5, "C2": 890.0,
         "C3": 0.0028, "C4": 0.000115, "heat_capacity": 3.4},
        {"law": "zerilli_armstrong", "structure": "bcc", "C0": 50.0, "C1": 1033.0,
         "C3": 0.00698, "C4": 0.000415, "C5": 266.0, "n": 0.289, "heat_capacity": 3.5},
        {"law": "cowper_symonds", "A": 250.0, "B": 400.0, "n": 0.4, "D": 40.4, "q": 5.0},
        {"law": "swift", "K": 550.0, "e0": 0.005, "n": 0.22},
        {"law": "hockett_sherby", "A": 150.0, "S": 400.0, "b": 6.0, "m": 0.8},
    ],
)  # fmt: skip
def test_tangents_by_differences(flow):
    """The consistent tangent of each law, its rate and its heating, against centred
    differences of the stresses of points loaded every way; quasi-static too."""
    rng = np.random.default_rng(3)
    law = analytic_model(metal(**flow), finite=False)
    assert law.symmetric and law.n_state == 9
    zero = np.zeros((8, 6))
    e1 = 4e-3 * rng.standard_normal((8, 6))
    state = law.step(e1, zero, np.zeros((8, law.n_state)), 1e-3, 50.0)[2]
    e2 = e1 + 6e-3 * rng.standard_normal((8, 6))
    for dt in (1e-3, 0.0):
        error, new = _tangent_error(law, e2, state, dt, e1, E, 80.0)
        assert error < 2e-6, (flow["law"], dt)
        assert np.all(new[:, 6] >= state[:, 6]) and new[:, 6].max() > state[:, 6].max()


def test_a_broken_point_keeps_its_residual_stiffness():
    law = analytic_model(metal(**STEEL, failure=FAILURE, residual=1e-4), finite=False)
    old = np.zeros((1, law.n_state))
    old[0, 8] = 1.0  # broken
    old[0, 0] = 0.01
    e = np.array([[0.02, 0.0, 0.0, 0.0, 0.0, 0.0]])
    s, c, new = law.step(e, e, old, 1.0)
    elastic = Material(young=E, poisson=NU).matrix("elastic")
    np.testing.assert_allclose(c[0], 1e-4 * elastic)
    np.testing.assert_allclose(s[0], 1e-4 * elastic @ (e[0] - [0.01, 0, 0, 0, 0, 0]))
    assert np.array_equal(new, old)


# -- configurations ------------------------------------------------------------------------


def test_configurations_and_errors():
    for spec in (
        {**STEEL, "heat_capacity": RHO_C, "failure": FAILURE, "temperature": 500.0},
        {"law": "zerilli_armstrong", "structure": "fcc", "C0": 46.5, "C2": 890.0,
         "C3": 0.0028, "C4": 0.000115, "taylor_quinney": 0.8, "heat_capacity": 3.4},
        {"law": "swift", "K": 550.0, "e0": 0.005, "n": 0.22, "residual": 1e-3},
    ):  # fmt: skip
        flow = FlowStress.from_config(spec)
        assert flow.to_config() == spec and FlowStress.from_config(flow.to_config()) == flow
    m = Material.from_config({"young": E, "poisson": NU, "flow_stress": STEEL})
    assert m.analytic and m.nonlinear and not m.plastic
    assert Material.from_config(m.to_config()) == m
    assert FlowStress.from_config({**STEEL, "T0": 400.0}).initial_temperature == 400.0
    assert FlowStress.from_config(STEEL).initial_temperature == 294.0
    jc = FlowStress.from_config({"law": "johnson_cook", "A": 300.0})
    assert jc.B == 0.0 and jc.n == 1.0 and jc.m is None and jc.heating == 0.0
    base = {"young": E, "poisson": NU}
    for spec, match in (
        ({"law": "johnson_cook"}, "needs"),
        ({"law": "plastic", "A": 1.0}, "flow_stress.law"),
        ({**STEEL, "K": 3.0}, "unknown keys"),
        ({**STEEL, "m": None}, "melting point"),
        ({**STEEL, "melting": 200.0}, "above the room"),
        ({**STEEL, "A": -1.0}, "flow_stress.A"),
        ({"law": "zerilli_armstrong", "C0": 1.0}, "structure"),
        ({"law": "zerilli_armstrong", "structure": "fcc", "C0": 1.0, "C1": 2.0}, "bcc metals"),
        ({"law": "zerilli_armstrong", "structure": "bcc", "C2": 2.0, "C1": 1.0}, "fcc"),
        ({"law": "zerilli_armstrong", "structure": "fcc", "C2": 2.0}, "C0 > 0"),
        ({"law": "hockett_sherby", "A": 300.0, "S": 200.0, "b": 1.0}, "saturation"),
        ({"law": "swift", "K": 1.0, "e0": 0.0, "n": 0.2}, "flow_stress.e0"),
        ({"law": "cowper_symonds", "A": 1.0, "D": 40.0}, "needs"),
        ({**STEEL, "taylor_quinney": 1.5}, "taylor_quinney"),
        ({**STEEL, "heat_capacity": 0.0}, "heat_capacity"),
        ({**STEEL, "failure": [1.0, 2.0]}, "five constants"),
        ({**STEEL, "failure": {"D6": 1.0}}, "unknown keys"),
        ({**STEEL, "failure": {"D1": -1.0, "D2": 0.5}}, "D1 \\+ D2 > 0"),
        ({"law": "ludwik", "A": 200.0, "failure": FAILURE}, "D5 needs"),
        ({**STEEL, "residual": 0.0}, "residual"),
        ({**STEEL, "temperature": -3.0}, "temperature"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            Material.from_config({**base, "flow_stress": spec})
    with pytest.raises(ValueError, match="one behaviour"):
        Material.from_config({**base, "flow_stress": STEEL, "plasticity": {"yield": 100.0}})
    with pytest.raises(ValueError, match="one behaviour"):
        Material.from_config({**base, "flow_stress": STEEL,
                              "viscoelasticity": {"shear": [[0.2, 1.0]]}})  # fmt: skip
    with pytest.raises(ValueError, match="isotropic elastic material"):
        Material.from_config({"conductivity": 1.0, "flow_stress": STEEL})


# -- in the solvers ------------------------------------------------------------------------


def test_composite_of_a_rate_sensitive_matrix():
    """Stiff particles in a matrix of Johnson and Cook pulled at 1000/s by the FFT solver,
    in small and finite strains: stiffer than the same composite pulled slowly by the rate
    factor of its matrix (about 1 + C ln 1000), the plastic strain of the matrix in the
    outputs, the particles elastic."""
    data = np.zeros((8, 8, 8), np.uint8)
    data[2:6, 2:6, 2:6] = 1
    image = VoxelImage(data, periodic=True)
    matrix = {"young": E, "poisson": NU, "flow_stress": {**STEEL, "C": 0.05}}
    particle = {"young": 2 * E, "poisson": 0.25}
    materials = materials_from_config({0: matrix, 1: particle})
    out = {}
    for kinematics in ("small", "finite"):
        for name, duration in (("slow", 1.0), ("fast", 0.03 / 1000.0)):
            path = {name: tension(0.03, duration, 6)}
            res = homogenize(image, materials, properties=[], paths=path,
                             nonlinear={"kinematics": kinematics})[f"{name}.periodic"]  # fmt: skip
            out[kinematics, name] = res
        slow, fast = out[kinematics, "slow"], out[kinematics, "fast"]
        ratio = fast.stress[-1, 0] / slow.stress[-1, 0]
        assert 1.15 < ratio < 1 + 0.05 * math.log(1000.0) + 0.01, kinematics
        assert slow.phases[0]["plastic"][-1] > 0.01 and slow.phases[1]["plastic"][-1] == 0.0
    small, finite = out["small", "slow"], out["finite", "slow"]
    np.testing.assert_allclose(finite.stress[-1, 0], small.stress[-1, 0], rtol=0.05)


# -- identification ------------------------------------------------------------------------


def test_johnson_cook_identified_on_two_rates():
    """The constants A, B, n, C of a steel found again from its curves at 0.01/s and
    1000/s, starting far from them; a parameter that is not of its law is refused."""
    true = {"young": E, "poisson": NU,
            "flow_stress": {"law": "johnson_cook", "A": 792.0, "B": 510.0, "n": 0.26,
                            "C": 0.014}}  # fmt: skip
    references = []
    for duration in (10.0, 1e-4):
        path = {"times": [0, duration], "increments": 30, "strain": {"11": [0, 0.1]}}
        r = simulate_point(Material.from_config(true), path)
        references.append(Reference(path, r.times, r.stress, [0]))
    start = copy.deepcopy(true)
    start["flow_stress"].update(A=600.0, B=300.0, n=0.4, C=0.03)
    out = identify_references(start, references, ["A", "B", "n", "C"])
    expected = {"A": 792.0, "B": 510.0, "n": 0.26, "C": 0.014}
    for name, value in expected.items():
        assert out.values[name] == pytest.approx(value, rel=1e-6), name
    assert out.error < 1e-8
    with pytest.raises(ValueError, match="of the flow stress johnson_cook"):
        get_parameter(start, "C3")
