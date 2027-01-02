"""The response of clamped panels to an impulse (morphogen.dynamics.panel_response): the
resistance of their sections; the third stage against the closed forms of Qiu, Deshpande &
Fleck (2004) for discs and the outlines that it equals; the crushing of the core against the
closed form of its energy, and its inertia; the energy balance; the simulations published of
solid plates and sandwich panels; the strengths of a core from its cell, its curve, or the
estimates; the errors, the command line."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from morphogen.cli import main
from morphogen.dynamics.blast import BlastWave
from morphogen.dynamics.panel_response import (
    CORES,
    ClampedPanel,
    Core,
    Section,
    blow_of,
    crush_core,
    panel_response,
    stop_panel,
)
from morphogen.homogenization.flow_stress import FlowStress

S, RHO = 300e6, 8000.0


def test_the_section_of_a_solid_plate():
    """|M|/M0 + (N/N0)² = 1: a hinge that lengthens by e per radian works σ (H²/4 + e²) up to
    e = H/2, then σ H e."""
    section = ClampedPanel("strip", 1.0, 0.02, S, RHO).section(S)
    assert section.moment == pytest.approx(S * 0.02**2 / 4, rel=1e-4)
    assert section.tension == pytest.approx(S * 0.02)
    e = np.array([0.0, 0.004, 0.01, 0.03])
    exact = S * np.array([1e-4, 1e-4 + 1.6e-5, 2e-4, 0.02 * 0.03])
    assert section.work(e) == pytest.approx(exact, rel=1e-4)


def test_the_section_of_a_sandwich():
    """The plastic moment and tension of Fleck & Deshpande for two equal faces."""
    h, c, along, crush = 0.01, 0.1, 15e6, 0.3
    panel = ClampedPanel("strip", 1.0, h, S, RHO, Core(800.0, 10e6, along), c)
    section = panel.section(S, crush=crush)
    height = (1 - crush) * c
    assert section.moment == pytest.approx(
        along * (1 - crush) * c * c / 4 + S * h * (height + h), rel=1e-4
    )
    assert section.tension == pytest.approx(2 * S * h + along * c)
    # unequal faces: the mean of the two senses of bending is the plastic moment of either
    uneven = replace(panel, faces=(0.01, 0.02)).section(S)
    assert uneven.tension == pytest.approx(3 * S * h + along * c)
    turned = replace(panel, faces=(0.02, 0.01)).section(S)
    assert uneven.moment == pytest.approx(turned.moment, rel=1e-6)
    assert uneven.work([0.0, 0.02]) == pytest.approx(turned.work([0.0, 0.02]), rel=1e-6)
    # a section of a known moment and tension: two thin faces
    known = ClampedPanel("strip", 1.0, h, S, RHO, Core(800.0, 10e6), c, moment=3e5, tension=6e6)
    assert known.section(S).work([0.0, 0.01, 0.1]) == pytest.approx([3e5, 3e5, 6e5])
    assert known.section(S, crush=0.5).moment == pytest.approx(3e5 * 0.06 / 0.11)


@pytest.mark.parametrize("scaled", [1e-4, 1e-3, 3e-3])
def test_discs_against_the_closed_form(scaled):
    """Qiu, Deshpande & Fleck: a monolithic disc of the circumscribed square yield locus."""
    radius, h = 1.0, 0.01
    disc = ClampedPanel("circle", radius, h, S, RHO)
    velocity = scaled * radius * math.sqrt(RHO * S) / (RHO * h)
    stop = stop_panel(disc, velocity, disc.section(S, locus="circumscribed"))
    slender = (radius / h) ** 2
    deflection = h * (math.sqrt(1 + 2 / 3 * (scaled * slender) ** 2) - 1)
    time = radius * math.sqrt(RHO / S / 6) * math.atan(math.sqrt(2 / 3) * scaled * slender)
    assert stop.deflection == pytest.approx(deflection, rel=1e-4)
    assert stop.time == pytest.approx(time, rel=1e-4)
    # the yield loci bound the deflection of the exact one
    exact = stop_panel(disc, velocity, disc.section(S)).deflection
    largest = stop_panel(disc, velocity, disc.section(S, locus="inscribed")).deflection
    assert stop.deflection < exact < largest


def test_outlines():
    """A square stops as the disc that it holds; a long rectangle as a strip."""
    disc = ClampedPanel("circle", 1.0, 0.01, S, RHO)
    section = disc.section(S)
    found = {
        b: stop_panel(ClampedPanel("rectangle", (1.0, b), 0.01, S, RHO), 50.0, section).deflection
        for b in (1.0, 3.0, 200.0)
    }
    strip = stop_panel(ClampedPanel("strip", 1.0, 0.01, S, RHO), 50.0, section).deflection
    assert found[1.0] == pytest.approx(stop_panel(disc, 50.0, section).deflection, rel=1e-9)
    assert found[1.0] < found[3.0] < found[200.0]
    assert found[200.0] == pytest.approx(strip, rel=2e-3)
    assert ClampedPanel("rectangle", 1.0, 0.01, S, RHO).area == pytest.approx(4.0)
    assert ClampedPanel("rectangle", (1.0, 3.0), 0.01, S, RHO).area == pytest.approx(12.0)
    assert disc.area == pytest.approx(math.pi)


def test_the_crushing_of_a_light_core():
    """Without mass in the core: the work of its crushing stress, by either model, and the
    time of Fleck & Deshpande, Î²/2 in units of ε c / v0."""
    front, v0, c = 80.0, 100.0, 0.1
    core = Core(1e-6, 4e6, 0.0, 0.8)
    lost = front * v0**2 / 4
    for model in ("shock", "static"):
        found = crush_core(v0, front, front, core, c, model)
        assert found.velocity == pytest.approx(v0 / 2)
        assert found.energy == pytest.approx(lost)
        assert found.strain == pytest.approx(lost / (4e6 * c), rel=2e-3)
        assert found.time == pytest.approx(front * v0 / 2 / 4e6, rel=2e-3)
        assert not found.slapped
    weak = replace(core, crushing=1e6)
    for model in ("shock", "static"):  # the front face arrives with speed to lose
        found = crush_core(v0, front, front, weak, c, model)
        assert found.slapped
        assert found.strain == pytest.approx(0.8)
        pull = 2 * 1e6 / front
        time = (v0 - math.sqrt(v0**2 - 2 * pull * 0.08)) / pull
        assert found.time == pytest.approx(time, rel=2e-3)


def test_the_inertia_of_a_core():
    """The shock in a heavy core: the energy lost is that of the collision, part of it in the
    shock itself, so that the core is crushed less than by its stress alone (Fleck & Deshpande:
    ε_c = ε_D/2 (ρ+1)/(ρ+2) Î²  for the static one)."""
    front, v0, c = 80.0, 100.0, 0.1
    core = Core(400.0, 5e6, 0.0, 0.8)
    ratio = core.density * c / front
    static = crush_core(v0, front, front, core, c, "static")
    squared = (front * v0) ** 2 / (front * c * core.crushing)
    assert static.strain == pytest.approx(0.5 * (ratio + 1) / (ratio + 2) * squared)
    assert static.velocity == pytest.approx(v0 / (2 + ratio))
    shock = crush_core(v0, front, front, core, c)
    assert shock.energy == pytest.approx(static.energy)
    assert shock.strain < static.strain
    finer = crush_core(v0, front, front, core, c, points=3000)
    assert shock.strain == pytest.approx(finer.strain, rel=1e-4)
    assert shock.time == pytest.approx(finer.time, rel=1e-3)
    # the momentum balance of the back face over the whole crushing: its speed gained
    with pytest.raises(ValueError, match="crushing"):
        crush_core(v0, front, front, core, c, "slow")


def test_the_energy_of_the_impulse():
    core = Core.estimate("square_honeycomb", 0.05, S, RHO)
    panel = ClampedPanel("rectangle", (0.5, 0.8), (0.006, 0.004), S, RHO, core, 0.05)
    found = panel_response(panel, 4000.0)
    front = panel.masses[0]
    given = 0.5 * 4000.0**2 / front * panel.area
    assert sum(found.energy.values()) == pytest.approx(given, rel=1e-12)
    assert found.velocities == pytest.approx((4000.0 / front, 4000.0 / panel.areal_mass))
    assert found.front == pytest.approx(found.back + found.core.strain * 0.05)
    assert found.bounds[0] < found.back < found.bounds[1]
    assert found.summary()["deflection of the back face"] == found.back
    plate = panel_response(ClampedPanel("strip", 0.5, 0.01, S, RHO), 4000.0)
    assert plate.core is None
    assert plate.back == plate.front
    assert list(plate.energy) == ["plate"]


def test_a_disc_simulated():
    """Qiu, Deshpande & Fleck 2004: 0.095 R at the impulse 1e-3, within the bounds."""
    s, c = 500e6, 0.03
    core = Core(0.1 * RHO, 0.05 * s, 0.05 * s, 0.5)
    panel = ClampedPanel("circle", 1.0, 0.1 * c, s, RHO, core, c)
    found = panel_response(panel, 1e-3 * math.sqrt(RHO * s))
    assert found.bounds[0] < 0.095 < 1.05 * found.bounds[1]
    assert found.back == pytest.approx(0.095, rel=0.2)


#: Xue & Hutchinson 2004 (read on their figures): the deflection of the back face over the
#: half-width of plates of steel 304 of the mass 0.02 ρ L, at their impulses / (M √(σ_Y/ρ))
IMPULSES = (0.1875, 0.25, 0.3125, 0.375)
SIMULATED = {
    None: (0.150, 0.193, 0.235, 0.277),
    "pyramidal": (0.136, 0.190, 0.238, 0.286),
    "square_honeycomb": (0.108, 0.157, 0.202, 0.247),
}


@pytest.mark.parametrize("kind", list(SIMULATED))
def test_wide_plates_simulated(kind):
    def flow(strain, rate):
        return 205e6 * (max(strain, 0.002) / 0.002) ** 0.17

    mass = 0.02 * RHO
    if kind is None:
        panel, error = ClampedPanel("strip", 1.0, 0.02, flow, RHO), 0.03
    else:
        core = Core.estimate(kind, 0.04, flow(0.05, 0.0), RHO)
        panel, error = ClampedPanel("strip", 1.0, 0.008, flow, RHO, core, 0.1), 0.2
    for scaled, simulated in zip(IMPULSES, SIMULATED[kind], strict=True):
        found = panel_response(panel, scaled * mass * math.sqrt(205e6 / RHO))
        assert found.back == pytest.approx(simulated, rel=error)


def test_strengths_of_the_rate():
    """A Cowper–Symonds factor makes the panel stiffer, at the rate of its deflection."""
    law = {"law": "ludwik", "A": S, "B": 0.0, "n": 1.0}
    still = ClampedPanel("circle", 0.5, 0.01, FlowStress.from_config(law), RHO)
    fixed = replace(still, strength=S)
    assert panel_response(still, 3000.0).back == pytest.approx(panel_response(fixed, 3000.0).back)
    fast = replace(still, strength=lambda e, r: S * (1 + (r / 40.0) ** 0.2))
    found = panel_response(fast, 3000.0)
    assert found.strength == pytest.approx(S * (1 + (found.rate / 40.0) ** 0.2), rel=1e-4)
    assert found.back < panel_response(fixed, 3000.0).back
    core = Core(300.0, 5e6, 10e6)
    panel = ClampedPanel("circle", 0.5, 0.005, S, RHO, core, 0.05)
    slow = panel_response(panel, 3000.0)
    quick = panel_response(panel, 3000.0, core_rate=lambda r: 1 + (r / 4000.0) ** 0.2)
    assert quick.core.strain < slow.core.strain
    assert quick.back < slow.back


def test_the_blow_of_a_charge():
    wave = BlastWave(0.1, 0.12)
    for outline, size in (("strip", 0.1), ("circle", 0.1), ("rectangle", (0.1, 0.1))):
        panel = ClampedPanel(outline, size, 0.002, 140e6, 2700.0)
        mean, middle = blow_of(wave, panel)
        assert middle == pytest.approx(wave.reflected_impulse)
        assert wave.impulse_at(0.1) < mean < middle
    far = BlastWave(100.0, 20.0)
    mean, middle = blow_of(far, panel)
    assert mean == pytest.approx(middle, rel=1e-3)
    sandwich = replace(panel, core=Core(300.0, 3e6), core_thickness=0.03)
    mean, middle = blow_of(wave, sandwich)
    even = panel_response(sandwich, mean)
    local = panel_response(sandwich, mean, centre=middle)
    assert local.core.strain > even.core.strain


def test_notes():
    core = Core(100.0, 0.3e6, 0.0, 0.8)
    panel = ClampedPanel("circle", 0.15, 0.002, 140e6, 2700.0, core, 0.03)
    notes = " ".join(panel_response(panel, 1500.0).notes)
    assert "crushed through" in notes
    assert "the stages are not apart" in notes
    plate = ClampedPanel("circle", 0.15, 0.002, 140e6, 2700.0)
    assert "may tear" in " ".join(panel_response(plate, 3000.0).notes)


def test_cores_estimated():
    """Fleck & Deshpande 2004: struts and plates that yield, or buckle when slender."""
    for kind in CORES:
        core = Core.estimate(kind, 0.1, S, RHO)
        assert core.density == pytest.approx(800.0)
        assert core.densification == pytest.approx(0.625)
        assert core.crushing <= 0.1 * S
    assert Core.estimate("pyramidal", 0.1, S, RHO).crushing == pytest.approx(0.05 * S)
    slender = Core.estimate("pyramidal", 0.01, S, RHO)
    assert slender.crushing == pytest.approx(math.pi**2 * 1e-4 / (96 * math.sqrt(2) * 0.002) * S)
    plates = Core.estimate("corrugated", 0.04, S, RHO)
    assert plates.crushing == pytest.approx(math.pi**2 * 0.04**3 / (96 * 0.002) * S)
    with pytest.raises(ValueError, match="one of"):
        Core.estimate("paper", 0.1, S, RHO)
    with pytest.raises(ValueError, match="relative_density"):
        Core.estimate("foam", 0.6, S, RHO)


def test_a_core_of_a_curve():
    strain = np.linspace(0.0, 0.8, 161)
    stress = np.where(strain < 0.02, strain / 0.02 * 3e6, 3e6)
    stress = stress + 3e7 * np.maximum(strain - 0.6, 0.0)
    core = Core.from_curve(strain, stress, 250.0, along=2e6)
    assert 0.55 < core.densification < 0.75
    assert core.crushing == pytest.approx(3e6, rel=0.1)
    assert core.along == 2e6
    short = Core.from_curve([0.0, 0.02, 0.3], [0.0, 3e6, 3e6], 250.0)
    assert short.densification == pytest.approx(0.3)


def test_a_core_of_a_cell():
    """Walls across the panel: crushed at their area times their strength; along the span
    nothing in their normal direction and their area out of the plane."""
    pytest.importorskip("clarabel")
    image = np.zeros((8, 2), dtype=int)
    image[3:5] = 1
    core = Core.from_cell(image, 100e6, 2700.0, size=(1.0, 0.25))
    assert core.density == pytest.approx(675.0)
    assert core.crushing == pytest.approx(25e6 * 2 / math.sqrt(3), rel=0.01)  # plane strain
    assert core.along == pytest.approx(12.5e6, rel=0.01)
    assert core.densification == pytest.approx(0.8 - 1.75 * 0.25)
    solid = np.repeat(image[:, :, None], 2, axis=2)
    other = Core.from_cell(solid, {1: 100e6}, {1: 2700.0}, across=1, size=(1.0, 0.25, 0.25),
                           densification=0.5)  # fmt: skip
    assert other.along == pytest.approx(12.5e6, rel=0.02)
    assert other.densification == 0.5
    with pytest.raises(ValueError, match="no strength"):
        Core.from_cell(image, {2: 1.0}, 2700.0)
    with pytest.raises(ValueError, match="across"):
        Core.from_cell(image, 1.0, 2700.0, across=2)


def test_errors():
    core = Core(100.0, 1e6)
    for args, match in (
        (("oval", 1.0, 0.01, S, RHO), "outline"),
        (("circle", (1.0, 2.0), 0.01, S, RHO), "size"),
        (("circle", 1.0, 0.0, S, RHO), "faces"),
        (("circle", 1.0, 0.01, -S, RHO), "strength"),
        (("circle", 1.0, (0.01, 0.01, 0.01), S, RHO, core, 0.1), "faces"),
        (("circle", 1.0, 0.01, S, RHO, core), "core_thickness"),
        (("circle", 1.0, 0.01, S, RHO, None, 0.1), "core_thickness"),
    ):
        with pytest.raises(ValueError, match=match):
            ClampedPanel(*args)
    with pytest.raises(ValueError, match="or neither"):
        ClampedPanel("circle", 1.0, 0.01, S, RHO, moment=1.0)
    with pytest.raises(ValueError, match="densification"):
        Core(100.0, 1e6, 0.0, 1.2)
    with pytest.raises(ValueError, match="impulse"):
        panel_response(ClampedPanel("circle", 1.0, 0.01, S, RHO), 0.0)
    with pytest.raises(ValueError, match="one of"):
        Section.of([[0.0, 1.0, 1.0]], locus="round")


def test_command_line(capsys):
    panel = ["--size", "0.1425", "--faces", "0.002", "0.002", "--strength", "140e6",
             "--density", "2700"]  # fmt: skip
    core = ["--core-thickness", "0.03", "--core", "square_honeycomb", "--relative-density", "0.1"]
    charge = ["--charge", "0.1", "--distance", "0.12"]
    assert main(["blast", *charge, "--json"]) == 0
    alone = json.loads(capsys.readouterr().out)
    assert alone["reflected impulse"] == pytest.approx(BlastWave(0.1, 0.12).reflected_impulse)
    assert main(["blast", *charge, *panel, *core, "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    estimate = Core.estimate("square_honeycomb", 0.1, 140e6, 2700.0)
    same = ClampedPanel("rectangle", 0.1425, 0.002, 140e6, 2700.0, estimate, 0.03)
    mean, middle = blow_of(BlastWave(0.1, 0.12), same)
    expected = panel_response(same, mean, centre=middle)
    assert found["deflection of the back face"] == pytest.approx(expected.back)
    given = ["--core-thickness", "0.03", "--core-density", "100", "--core-crushing", "3e5"]
    assert main(["blast", "--impulse", "1500", *panel, *given]) == 0
    captured = capsys.readouterr()
    assert "compression of the core" in captured.out
    assert "crushed through" in captured.err
    for wrong, match in (
        ([], "--charge"),
        (["--charge", "1"], "--distance"),
        (["--impulse", "10"], "--size"),
        ([*charge, "--size", "0.1"], "--faces"),
        ([*charge, *panel, "--core-thickness", "0.03"], "--core-crushing"),
        ([*charge, *panel, "--core-thickness", "0.03", "--core", "foam"], "--relative-density"),
    ):
        assert main(["blast", *wrong]) == 2
        assert match in capsys.readouterr().err
