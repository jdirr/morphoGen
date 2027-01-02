"""The pressure pulses of explosions (morphogen.dynamics.blast): the parameters of the
polynomials of Shin et al. against the worked examples of their report and, for charges on
the ground, the measurements compiled by Kingery; the pulses, their impulses and tables; the
oblique rule; the pulse under water and the impulse of a plate that moves (Fleck & Deshpande
2004); the limits of the reflection of a shock; the errors."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morphogen.dynamics.blast import (
    WATER,
    BlastWave,
    Pulse,
    reflected_ratio,
    taylor_transmission,
    underwater_pulse,
)

#: Shin et al. 2014, Table 4-4: mass (kg), scaled distance, incident pressure (MPa) and
#: impulse (MPa ms), reflected ones, time of arrival (ms)
REPORT = [
    (25, 0.25, 11.87, 0.3885, 155.8, 12.304, 0.1529),
    (25, 1.00, 0.9994, 0.4239, 5.746, 1.602, 1.563),
    (1000, 0.25, 11.87, 1.328, 155.8, 42.08, 0.5229),
    (1000, 1.00, 0.9994, 1.450, 5.746, 5.477, 5.344),
]


@pytest.mark.parametrize("row", REPORT)
def test_parameters_of_the_report(row):
    mass, z, *values = row
    wave = BlastWave(mass, z * mass ** (1 / 3))
    assert wave.scaled_distance == pytest.approx(z)
    found = [
        wave.incident_pressure / 1e6,
        wave.incident_impulse / 1e3,
        wave.reflected_pressure / 1e6,
        wave.reflected_impulse / 1e3,
        wave.arrival * 1e3,
    ]
    assert found == pytest.approx(values, rel=6e-4)


def test_charges_on_the_ground_follow_the_measurements():
    """Swisdak 1994, 1 kg on the ground at 1, 5 and 20 m: incident and reflected pressures
    (kPa) and impulses (kPa ms), the duration (ms)."""
    table = {
        1.0: (1354, 8152, 236.3, 884.7, 1.72),
        5.0: (43.23, 100.9, 59.31, 125.6, 3.793),
        20.0: (6.102, 12.44, 15.89, 28.67, 5.94),
    }
    for distance, (p, pr, i, ir, t) in table.items():
        wave = BlastWave(1.0, distance, burst="ground")
        assert wave.incident_pressure / 1e3 == pytest.approx(p, rel=0.15)
        assert wave.reflected_pressure / 1e3 == pytest.approx(pr, rel=0.2)
        assert wave.incident_impulse == pytest.approx(i, rel=0.2)
        assert wave.reflected_impulse == pytest.approx(ir, rel=0.12)
        assert wave.duration * 1e3 == pytest.approx(t, rel=2e-3)


def test_the_two_fits_join():
    near, far = BlastWave(1.0, 0.5 - 1e-9), BlastWave(1.0, 0.5)
    for name in ("incident_pressure", "reflected_pressure", "incident_impulse",
                 "reflected_impulse", "arrival"):  # fmt: skip
        assert getattr(near, name) == pytest.approx(getattr(far, name), rel=2e-3)


def test_scaling_equivalence_and_range():
    one, thousand = BlastWave(1.0, 1.0), BlastWave(1000.0, 10.0)
    assert thousand.incident_pressure == pytest.approx(one.incident_pressure)
    assert thousand.reflected_impulse == pytest.approx(10.0 * one.reflected_impulse)
    assert BlastWave(1.0, 1.0, equivalence=1.3).air_mass == pytest.approx(1.3)
    assert BlastWave(1.0, 1.0, burst="ground").air_mass == pytest.approx(1.8)
    assert BlastWave(1.0, 0.1).duration is None
    assert "positive duration" in one.summary()
    with pytest.raises(ValueError, match="scaled distance"):
        BlastWave(1.0, 0.05)
    with pytest.raises(ValueError, match="scaled distance"):
        BlastWave(1.0, 1.0).impulse_at(50.0)
    with pytest.raises(ValueError, match="burst"):
        BlastWave(1.0, 1.0, burst="under")
    with pytest.raises(ValueError, match="mass"):
        BlastWave(-1.0, 1.0)


def test_oblique_points_of_a_panel():
    wave = BlastWave(0.1, 0.12)
    assert wave.impulse_at(0.0) == pytest.approx(wave.reflected_impulse)
    assert wave.pressure_at(0.0) == pytest.approx(wave.reflected_pressure)
    values = wave.impulse_at([0.0, 0.05, 0.1, 0.1425])
    assert np.all(np.diff(values) < 0)
    # far to the side the wave passes along the wall: its incident impulse
    far = BlastWave(1.0, 0.1)
    slant = BlastWave(1.0, math.hypot(0.1, 30.0))
    assert far.impulse_at(30.0) == pytest.approx(slant.incident_impulse, rel=0.01)


@pytest.mark.parametrize("shape", ["friedlander", "exponential", "triangle"])
def test_pulses_keep_their_impulse(shape):
    pulse = Pulse(2e6, 150.0, shape, 3e-4 if shape == "friedlander" else None)
    t = np.linspace(0.0, 3e-3, 300001)
    assert np.trapezoid(pulse.pressure(t), t) == pytest.approx(150.0, rel=1e-3)
    assert pulse.pressure(0.0) == pytest.approx(2e6)
    assert pulse.pressure(-1e-6) == 0.0
    rows = pulse.table(60)
    assert np.trapezoid(rows[:, 1], rows[:, 0]) == pytest.approx(150.0, rel=1e-12)
    assert rows[0] == pytest.approx([0.0, 2e6], rel=0.01)
    assert rows[-1, 1] == 0.0
    assert np.all(np.diff(rows[:, 0]) > 0)


def test_the_limits_of_a_friedlander_pulse():
    assert Pulse(1.0, 0.5, "friedlander", 1.0).decay == pytest.approx(0.0, abs=1e-6)
    b = Pulse(1.0, 1e-3, "friedlander", 1.0).decay
    assert 1 / b - (1 - math.exp(-b)) / b**2 == pytest.approx(1e-3, rel=1e-9)
    with pytest.raises(ValueError, match="peak x"):
        Pulse(1.0, 0.6, "friedlander", 1.0)
    with pytest.raises(ValueError, match="duration for the shape"):
        Pulse(1.0, 0.6, "friedlander")
    with pytest.raises(ValueError, match="no duration"):
        Pulse(1.0, 0.6, "exponential", 1.0)
    with pytest.raises(ValueError, match="one of"):
        Pulse(1.0, 0.6, "square")


def test_the_pulse_of_a_wave():
    wave = BlastWave(0.06, 0.2)
    pulse = wave.pulse()
    assert pulse.shape == "friedlander"
    assert (pulse.peak, pulse.impulse) == (wave.reflected_pressure, wave.reflected_impulse)
    assert pulse.duration == wave.duration
    assert wave.pulse(reflected=False).peak == wave.incident_pressure
    assert BlastWave(1.0, 0.1).pulse().shape == "exponential"  # no duration known there
    assert wave.pulse(shape="triangle").duration == pytest.approx(
        2 * wave.reflected_impulse / wave.reflected_pressure
    )


def test_plates_under_water():
    """The example of Fleck & Deshpande (2004): θ = 0.1 ms, a face of 78 kg/m²."""
    found = taylor_transmission(1e-4, 78.0, WATER)
    assert found["psi"] == pytest.approx(1.79, abs=0.01)
    assert found["time"] / 1e-4 == pytest.approx(0.74, abs=0.005)
    assert found["share"] == pytest.approx(0.267, abs=0.001)
    # (in the air the factor of that face is 0.0005: it takes all the impulse)
    assert taylor_transmission(1e-4, 78.0)["share"] == pytest.approx(1.0, abs=0.005)
    same = taylor_transmission(1e-3, 1000.0, (1000.0, 1000.0))
    near = taylor_transmission(1e-3, 1000.0 * (1 - 1e-5), (1000.0, 1000.0))
    assert same["share"] == pytest.approx(math.exp(-1))
    assert near["share"] == pytest.approx(same["share"], rel=1e-4)


def test_pulses_under_water():
    pulse = underwater_pulse(1.0, 1.0)
    assert pulse.peak == pytest.approx(52.4e6)
    assert pulse.decay == pytest.approx(0.084e-3)
    assert underwater_pulse(8.0, 2.0).peak == pytest.approx(52.4e6)
    assert underwater_pulse(8.0, 2.0).decay == pytest.approx(0.168e-3)
    with pytest.raises(ValueError, match="the law covers"):
        underwater_pulse(1.0, 100.0)


def test_reflection_of_a_plane_shock():
    assert reflected_ratio(1.0) == pytest.approx(2.0, abs=1e-4)
    assert reflected_ratio(1e12) == pytest.approx(8.0, abs=1e-4)
    # the fits follow it while the air is an ideal gas
    wave = BlastWave(1.0, 2.0)
    ratio = wave.reflected_pressure / wave.incident_pressure
    assert ratio == pytest.approx(float(reflected_ratio(wave.incident_pressure)), rel=0.07)
