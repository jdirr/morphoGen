"""Phases and hardness of a steel over many thermal cycles (laser.multicycle)."""

import itertools

import numpy as np
import pytest

from morphogen.laser.metallurgy import C_FERRITE, andrews_ms, maynier_hardness
from morphogen.laser.multicycle import (
    MulticycleSteel,
    astm_number,
    bainite_start,
    continuous_cooling,
    ferrite_grain,
    ferrite_pearlite_hardness,
    grange_ae,
)

WELD = {"C": 0.07, "Si": 0.89, "Mn": 1.51}
#: EN3B steel (Collins et al. 2023): its composition, its austenite grains (ASTM 5.6, µm) and
#: its hardness against the cooling rate (K/s), read off their Fig. 5a to about 2 HV
EN3B = {"C": 0.18, "Si": 0.16, "Mn": 0.73, "Ni": 0.04, "Cr": 0.06, "Mo": 0.01}
EN3B_GRAIN = 51.8
EN3B_HARDNESS = {0.1: 129, 0.2: 129, 0.5: 131, 1: 138, 2: 144, 5: 154, 10: 166, 20: 181, 50: 224}


def _run(model, points, state=None):
    """The state after a history of one point, ``(time, temperature)`` pairs."""
    state = model.initial_state(1) if state is None else state
    for (t0, a), (t1, b) in itertools.pairwise(points):
        model.step(state, np.array([float(a)]), np.array([float(b)]), t1 - t0)
    return state


def _phases(model, state):
    return {k: float(v[0]) for k, v in model.fractions(state).items()}


def test_transformation_temperatures():
    """Grange's Ae1 and Ae3 and Kirkaldy's Bs, by hand for the steel EN3B."""
    ae1, ae3 = grange_ae(0.18, EN3B)
    # (1333 - 25x0.73 + 40x0.16 - 26x0.04 + 42x0.06 - 32) / 1.8 and
    # (1570 - 323x0.18 - 25x0.73 + 80x0.16 - 32x0.04 - 3x0.06 - 32) / 1.8
    assert ae1 == pytest.approx(717.017, abs=0.01)
    assert ae3 == pytest.approx(818.306, abs=0.01)
    assert float(bainite_start(0.18, EN3B)) == pytest.approx(597.96, abs=0.01)
    assert float(astm_number(EN3B_GRAIN)) == pytest.approx(5.6, abs=0.01)


def test_ferrite_laws():
    """Hodgson & Gibbs's grain and Pickering's strength, by hand."""
    # Ceq = 0.07 + 1.51/6 = 0.32167: -0.4 + 6.37 Ceq + (24.2 - 59 Ceq)/2 + 22 (1 - exp(-0.3))
    assert float(ferrite_grain(20.0, 4.0, WELD)) == pytest.approx(9.962, abs=0.005)
    # (294 + 27.7x1.51 + 83x0.89 + 385x0.05 + 7.7/sqrt(0.01)) / 3.2
    assert float(ferrite_pearlite_hardness(WELD, 10.0, 0.05)) == pytest.approx(158.11, abs=0.02)


@pytest.mark.parametrize("rate", [0.1, 5.0, 40.0, 400.0])
def test_fractions_sum_to_one(rate):
    out = continuous_cooling(MulticycleSteel(WELD), rate)
    assert out["matrix"] == 0.0
    total = sum(out[k] for k in ("ferrite", "pearlite", "bainite", "martensite", "austenite"))
    assert total == pytest.approx(1.0, abs=1e-9)


def test_slow_cooling_follows_the_lever_rule():
    """Cooled slowly the steel is ferrite and pearlite, by the lever rule at Ae1."""
    out = continuous_cooling(MulticycleSteel(EN3B, grain=30.0), 0.02)
    ae1, ae3 = grange_ae(0.18, EN3B)
    eutectoid = 0.18 + (ae3 - ae1) * 1.8 / 323.0
    assert out["ferrite"] == pytest.approx((eutectoid - 0.18) / (eutectoid - C_FERRITE), abs=1e-3)
    assert out["ferrite"] + out["pearlite"] == pytest.approx(1.0, abs=1e-6)


def test_quench():
    """Cooled too fast for anything else, Koistinen & Marburger's martensite at Maynier's
    hardness, a little softer by the austenite left and by its own tempering on the way."""
    model = MulticycleSteel(WELD, grain=100.0, ambient=20.0)
    out = continuous_cooling(model, 1e5)
    ms = float(andrews_ms(0.07, model.composition))
    assert out["martensite"] == pytest.approx(1.0 - np.exp(-0.011 * (ms - 20.0)), abs=2e-3)
    hard = float(maynier_hardness(0.07, model.composition, 1e5)[0])
    assert 0.96 * hard < out["hardness"] < hard


def test_isothermal_bainite():
    """Held at one temperature under Bs, the time to a fraction X is that of Li et al.:
    F S(X) / (2^(0.29 G) (Bs - T)^2 exp(-Q/RT)), whatever the steps."""
    grain, held = 40.0, 520.0
    model = MulticycleSteel(WELD, grain=grain)
    x = (np.arange(200000) + 0.5) / 400000  # up to X = 1/2
    s = np.sum(1.0 / (x ** (0.4 * (1 - x)) * (1 - x) ** (0.4 * x))) / 400000
    factor = np.exp(-10.23 + 10.18 * 0.07 + 0.85 * 1.51)
    under = float(bainite_start(0.07, WELD)) - held
    speed = 2 ** (0.29 * float(astm_number(grain))) * under**2
    half = factor * s / (speed * np.exp(-115060.0 / (8.314 * (held + 273.15))))
    for steps in (20, 200):
        state = _run(model, [(0.0, 20.0), (1e-3, 950.0), (2e-3, held)])
        points = [(half * k / steps, held) for k in range(steps + 1)]
        phases = _phases(model, _run(model, points, state))
        assert phases["bainite"] / (1.0 - phases["ferrite"]) == pytest.approx(0.5, abs=0.01)


def test_growth_of_the_austenite():
    """At one temperature the grains follow Hodgson & Gibbs's isothermal law."""
    model = MulticycleSteel(WELD, first_grain=10.0)
    state = _run(model, [(0.0, 20.0), (1e-6, 1100.0)] + [(k * 0.5, 1100.0) for k in range(1, 21)])
    grown = (10.0**7 + 1.45e27 * 10.0 * np.exp(-400000.0 / (8.314 * 1373.15))) ** (1 / 7)
    assert float(state["size"][0]) == pytest.approx(grown, rel=1e-3)


def test_a_new_cycle_forgets_or_keeps():
    """Heated above Ac3 the point forgets its past; under Ac1 it keeps its phases, its
    martensite tempered; between them it keeps the share that the lever rule leaves."""
    model = MulticycleSteel(WELD, grain=60.0)
    quench = [(0.0, 20.0), (0.1, 1000.0), (1.0, 20.0)]
    hard = float(model.hardness(_run(model, quench))[0])
    slow = [(1.0, 20.0), (2.0, 950.0), (4000.0, 20.0)]
    again = _run(model, slow, _run(model, quench))
    alone = _run(model, [(0.0, 20.0), (1.0, 950.0), (3999.0, 20.0)])
    assert _phases(model, again) == pytest.approx(_phases(model, alone), abs=1e-9)
    assert float(model.hardness(again)[0]) == pytest.approx(float(model.hardness(alone)[0]))

    first = _run(model, quench)
    before = _phases(model, first)
    warm = _run(model, [(1.0, 20.0), (2.0, 600.0), (60.0, 600.0), (61.0, 20.0)], first)
    after = _phases(model, warm)
    assert after["martensite"] == pytest.approx(before["martensite"], abs=1e-9)
    assert float(model.hardness(warm)[0]) < hard - 20.0

    between = 0.5 * (model.a1 + model.a3)
    share = float(model.austenite(between, 0.07)[0])
    part = _run(model, [(1.0, 20.0), (2.0, between)], _run(model, quench))
    assert float(part["austenite"][0]) == pytest.approx(share, abs=1e-6)
    assert float(part["old_martensite"][0]) == pytest.approx(
        (1.0 - share) * before["martensite"], rel=1e-6
    )


def test_phases_are_conserved_when_reheated_half_way():
    """Austenite left between bainite and martensite, heated again under Ac1 where ferrite and
    pearlite form, or again and again anywhere: the phases still sum to one."""
    model = MulticycleSteel(WELD, grain=60.0)
    warm = [(0.0, 20.0), (0.1, 1000.0), (2.0, 560.0), (3.0, 480.0), (4.0, 715.0), (60.0, 715.0)]
    assert sum(_phases(model, _run(model, warm)).values()) == pytest.approx(1.0, abs=1e-9)
    draw = np.random.default_rng(3)
    t = np.cumsum(draw.uniform(0.2, 8.0, 400))
    path = [(0.0, 20.0), *zip(t, draw.uniform(100.0, 1250.0, 400), strict=True)]
    for model in (MulticycleSteel(WELD), MulticycleSteel(EN3B, grain=20.0)):
        state = model.initial_state(1)
        for (t0, a), (t1, b) in itertools.pairwise(path):
            model.step(state, np.array([a]), np.array([b]), t1 - t0)
            phases = _phases(model, state)
            assert min(phases.values()) >= 0.0
            assert sum(phases.values()) == pytest.approx(1.0, abs=1e-9)


def test_new_martensite_is_not_tempered():
    """Martensite that replaces a tempered one has the hardness of a quench."""
    model = MulticycleSteel(WELD, grain=100.0)
    quench = [(0.0, 20.0), (1e-3, 1000.0), (2e-2, 20.0)]
    fresh = float(model.hardness(_run(model, quench))[0])
    state = _run(model, [(0.0, 20.0), (1.0, 650.0), (600.0, 650.0), (601.0, 20.0)],
                 _run(model, quench))  # fmt: skip
    assert float(model.hardness(state)[0]) < fresh - 30.0
    assert float(model.hardness(_run(model, quench, state))[0]) == pytest.approx(fresh, rel=1e-6)


def test_steps_do_not_matter():
    """A cooling in few steps or in many gives the same phases."""
    model = MulticycleSteel(WELD, grain=25.0, step_limit=5.0)
    out = []
    for steps in (6, 60, 600):
        t = np.linspace(0.0, 24.0, steps + 1)
        points = [(-1.0, 20.0), *zip(t, 980.0 - 40.0 * t, strict=True)]
        out.append(_phases(model, _run(model, points)))
    for other in out[:2]:
        assert other == pytest.approx(out[2], abs=0.02)


def test_hardness_of_a_steel_against_its_cooling_rate():
    """EN3B, not used to write the model, nothing fitted: its measured hardness from 0.1 to
    50 K/s within 30 HV, 15 HV in the mean of the squares, and more bainite with the rate."""
    model = MulticycleSteel(EN3B, grain=EN3B_GRAIN)
    out = [continuous_cooling(model, r, start=900.0) for r in EN3B_HARDNESS]
    error = np.array([o["hardness"] for o in out]) - np.array(list(EN3B_HARDNESS.values()))
    assert np.abs(error).max() < 30.0
    assert np.sqrt(np.mean(error**2)) < 15.0
    bainite = [o["bainite"] for o in out]
    assert max(bainite[:7]) < 0.01 < bainite[7] < bainite[8]
    assert (np.diff([o["hardness"] for o in out]) > 0).all()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"ac1": 900.0, "ac3": 800.0}, "Ac1 < Ac3"),
        ({"grain": 0.0}, "grain"),
        ({"step_limit": 0.0}, "step_limit"),
    ],
)
def test_errors(options, message):
    with pytest.raises(ValueError, match=message):
        MulticycleSteel(WELD, **options)
