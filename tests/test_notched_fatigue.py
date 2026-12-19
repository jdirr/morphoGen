"""The notched bars of validation.notched_fatigue: their meshes and elastic fields, the
lengths of Santus et al. (2018) found again, and the lives of a synthetic notched series."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from morphogen.homogenization.critical_distance import CriticalDistance
from morphogen.homogenization.fatigue import FiniteLife
from morphogen.homogenization.sn_curves import SNCurve
from morphogen.validation import multiaxial_fatigue as mf
from morphogen.validation import notched_fatigue as nf


def _section_integrals(field: nf.NotchField, kind: str) -> float:
    """The axial force or the torque on the net section over its nominal value."""
    net = 0.5 * field.mesh.bar.net
    x, w = np.polynomial.legendre.leggauss(200)
    r = 0.5 * net * (x + 1.0)
    s = field.bisector(net - r)
    if kind == "axial":
        return float(np.sum(s[:, 2] * 2 * math.pi * r * w) * 0.5 * net / (math.pi * net**2))
    torque = math.pi * field.mesh.bar.net**3 / 16.0
    return float(np.sum(s[:, 3] * r * 2 * math.pi * r * w) * 0.5 * net / torque)


def test_meridian_mesh_and_the_fields_of_a_notch():
    bar = nf.NotchedBar(20.0, 14.0, 90.0, 0.21)
    mesh = nf.meridian_mesh(bar)
    # the volume of the half bar, pi times the integral of the square of its radius
    xi, eta, w = nf._gauss(3)
    _, _, radius, det = nf._geometry(mesh, xi, eta)
    volume = float(np.sum(2 * math.pi * radius * det * w))
    s = np.linspace(0.0, bar.perimeter, 400001)
    surface = bar.profile(s)
    exact = math.pi * np.trapezoid(surface[:, 0] ** 2, surface[:, 1])
    assert volume == pytest.approx(exact, rel=1e-6)
    fields = {kind: nf.notch_field(bar, kind, young=206e3, poisson=0.33, mesh=mesh)
              for kind in ("axial", "torsion")}  # fmt: skip
    for kind, field in fields.items():
        assert _section_integrals(field, kind) == pytest.approx(1.0, abs=1e-4)
    # the stresses at the root: free of the normal stress, the largest at the root
    root = fields["axial"].bisector(0.0)[0]
    assert abs(root[0]) < 2e-3 * root[2]
    assert fields["axial"].peak == pytest.approx(5.547, rel=2e-3)
    assert fields["torsion"].peak == pytest.approx(2.617, rel=2e-3)
    # a mesh twice as fine changes them by less than 0.05 %
    finer = nf.meridian_mesh(bar, first=0.21 / 80, growth=1.06)
    assert nf.notch_field(bar, "axial", young=206e3, poisson=0.33, mesh=finer).peak == (
        pytest.approx(fields["axial"].peak, rel=5e-4))  # fmt: skip
    # far from the notch (three outer diameters) the stress is the nominal one of the outer
    # section, as Saint-Venant's decay leaves it
    end = np.flatnonzero(mesh.nodes[mesh.elements[:, 8], 1] > 0.75 * bar.half_length)
    far = fields["axial"].stresses(end, np.zeros(end.size), np.zeros(end.size))
    assert far[:, 2] == pytest.approx((14.0 / 20.0) ** 2, rel=1e-3)
    # the mean over a ball about the root: below the peak, above the nominal stress
    ball = fields["axial"].ball(0.1)
    assert 1.0 < ball[2] < root[2]
    assert ball[2] < nf.read(fields["axial"], CriticalDistance(0.1 / 1.54, "point"))[2]
    # a root radius too large for a flank makes a groove: its arc meets the outer surface
    groove = nf.NotchedBar(20.0, 14.0, 60.0, 8.0)
    assert len(groove.corners) == 1
    assert groove.profile([groove.corners[0]])[0] == pytest.approx(
        [10.0, 8.0 * math.sin(math.acos(1.0 - 3.0 / 8.0))])  # fmt: skip
    for wrong in ({"outer": 20.0, "net": 20.0, "angle": 60.0, "radius": 1.0},
                  {"outer": 28.0, "net": 20.0, "angle": 135.0, "radius": 0.05,
                   "cutout": (30.0, 12.0)}):  # fmt: skip
        with pytest.raises(ValueError):
            nf.NotchedBar(**wrong)


def test_lengths_of_santus_found_again():
    rows = {(r["ratio"], r["notch"], r["method"]): r for r in nf.santus_lengths(("line", "point"))}
    for ratio in (-1.0, 0.1):
        for method in ("line", "point"):
            row = rows[(ratio, "sharp", method)]
            assert row["length"] == pytest.approx(row["published"], rel=0.02)
    blunt = rows[(-1.0, "blunt", "point")]
    assert blunt["length"] == pytest.approx(blunt["published"], rel=0.025)
    assert rows[(-1.0, "sharp", "point")]["threshold"] == pytest.approx(0.0433, rel=2e-3)


def test_specimens_told_apart_by_their_ratio():
    def test(family, mean, amplitude):
        return mf.Test(source="cost", material="GJS600", reference=nf.PEDRANZ_2023,
                       family=family, specimen=f"{family}_1", cycles=1e6, notched=True,
                       axial=mf.Wave(mean, amplitude))  # fmt: skip

    assert nf.specimen_of(test("Sharp_axial", 0.0, 100.0)).bar.angle == 60.0
    assert nf.specimen_of(test("Sharp_axial", 122.2, 100.0)).bar.angle == 90.0
    assert nf.specimen_of(test("Blunt_multi", 0.0, 100.0)).bar.radius == 1.0
    assert nf.specimen_of(test("Plain_axial", 0.0, 100.0)) is None


def test_lives_of_a_synthetic_notched_series():
    """Two notches in tension and in torsion built on intrinsic curves read at one length,
    and tests of tension and torsion in phase whose lives Crossland gives at that length:
    the lengths, the curves and the lives found again."""
    length = 0.2
    young, poisson = nf.ELASTIC[nf.PEDRANZ_2023]
    tension = SNCurve(strength=300.0, slope=8.0)
    torsion = SNCurve(strength=250.0, slope=12.0)
    point = CriticalDistance(length, "point")
    lives = np.array([1e5, 2e5, 5e5, 1e6, 2e6, 4e6])
    scatter = np.array([1.03, 0.97, 1.02, 0.98, 1.01, 0.99])
    tests = []
    for family, kind, curve in (("Sharp_axial", "axial", tension),
                                ("Blunt_axial", "axial", tension),
                                ("Sharp_torsion", "torsion", torsion),
                                ("Blunt_torsion", "torsion", torsion)):  # fmt: skip
        spec = next(s for s in nf.SPECIMENS if s.material == "GJS600"
                    and s.family == family and s.ratio != 0.1)  # fmt: skip
        field = nf.specimen_fields(spec.bar, young, poisson)[kind]
        factor = nf.read(field, point)[nf._component(kind)]
        for i, (n, noise) in enumerate(zip(lives, scatter, strict=True)):
            amplitude = float(curve.stress(n)) / factor
            wave = mf.Wave(0.0, amplitude)
            tests.append(mf.Test(source="cost", material="GJS600", reference=nf.PEDRANZ_2023,
                                 family=family, specimen=f"{family}_{i}", cycles=n * noise,
                                 notched=True, axial=wave if kind == "axial" else mf.Wave(),
                                 shear=wave if kind == "torsion" else mf.Wave()))  # fmt: skip
    series = nf.calibrate(tests, nf.CALIBRATIONS[2], draws=400)
    for kind, curve in (("axial", tension), ("torsion", torsion)):
        assert series.lengths[kind].lengths == pytest.approx(length, rel=0.05)
        assert series.lengths[kind].strength == pytest.approx(
            [float(curve.stress(n)) for n in series.lengths[kind].lives], rel=0.02)  # fmt: skip
    # tests of tension and torsion in phase on the multiaxial notch, their lives Crossland's
    spec = next(s for s in nf.SPECIMENS if s.family == "Sharp_multi")
    fields = nf.specimen_fields(spec.bar, young, poisson)
    unit_axial = nf.read(fields["axial"], point)
    unit_torsion = nf.read(fields["torsion"], point)
    law = FiniteLife("crossland", bending=tension, torsion=torsion)
    for i, n in enumerate((3e5, 1.5e6)):
        crossland = law.at(n)
        steps = np.linspace(0.0, 2.0 * np.pi, 73)[:-1]
        unit = np.sin(steps)[:, None] * (unit_axial + unit_torsion)[None, :]
        amplitude = crossland.limit / float(crossland.equivalent(unit))
        tests.append(mf.Test(source="cost", material="GJS600", reference=nf.PEDRANZ_2023,
                             family="Sharp_multi", specimen=f"Sharp_multi_{i}", cycles=n,
                             notched=True, axial=mf.Wave(0.0, amplitude),
                             shear=mf.Wave(0.0, amplitude)))  # fmt: skip
    rows = [r for r in nf.notched_life_ratios(tests, ("crossland",), draws=400)
            if r["family"] == "Sharp_multi"]  # fmt: skip
    found = {r["reading"]: [] for r in rows}
    for r in rows:
        found[r["reading"]].append(r["ratio"])
    assert np.allclose(found["mode I"], 1.0, rtol=0.02)
    assert np.allclose(found["modes"], 1.0, rtol=0.02)
    # at the root, lives far too short (or shorter than any searched)
    assert all(np.isnan(value) or value < 0.3 for value in found["root"])
    assert not any(r["calibrated"] for r in rows)


def test_bending_plates_and_grooves_against_the_papers():
    """The stress concentration factors of the papers' notches found again: bending and
    torsion of Meneghetti et al.'s Ti-6Al-4V bars (Table 3), tension and torsion of Susmel &
    Taylor's En3B bars (2008, Table 1-3: a groove deeper than its arc among them) and plates
    (2007, Tables 2-3, the ends free to turn); the moment that the net section carries in
    bending, and the force across a plate's net width."""
    young, poisson = nf.ELASTIC[nf.MENEGHETTI_2018]
    sharp = nf.specimen_fields(nf._SN12, young, poisson)
    assert sharp["bending"].peak == pytest.approx(5.85, rel=5e-3)
    assert sharp["torsion"].peak == pytest.approx(3.19, rel=5e-3)
    blunt = nf.specimen_fields(nf._BN12, young, poisson)  # a U-notch, its flanks across
    assert blunt["bending"].peak == pytest.approx(1.39, rel=5e-3)
    assert blunt["torsion"].peak == pytest.approx(1.21, rel=5e-3)
    # the bending moment of the net section: pi times the integral of sigma_zz r^2 dr
    net = 0.5 * nf._SN12.net
    x, w = np.polynomial.legendre.leggauss(200)
    r = 0.5 * net * (x + 1.0)
    s = sharp["bending"].bisector(net - r)
    moment = math.pi * np.sum(s[:, 2] * r**2 * w) * 0.5 * net
    assert moment == pytest.approx(math.pi * nf._SN12.net**3 / 32.0, rel=1e-4)
    young, poisson = nf.ELASTIC[nf.SUSMEL_2008]
    for radius, (axial, torsion) in ((0.2, (3.8, 2.0)), (1.25, (1.8, 1.3)), (4.0, (1.3, 1.1))):
        fields = nf.specimen_fields(nf.NotchedBar(8.0, 5.0, 60.0, radius), young, poisson)
        assert fields["axial"].peak == pytest.approx(axial, rel=0.04)
        assert fields["torsion"].peak == pytest.approx(torsion, rel=0.04)
    plates = {s.family: s for s in nf.SPECIMENS if s.reference == nf.SUSMEL_2007}
    for family, gross in (("V_notch", 16.2), ("U_notch", 6.1), ("Hole_8mm", 3.4),
                          ("Hole_3_5mm", 3.1)):  # fmt: skip
        field = nf.specimen_fields(plates[family])["axial"]
        assert field.peak == pytest.approx(gross, rel=0.015)
    field = nf.specimen_fields(plates["U_notch"])["axial"]
    bar = plates["U_notch"].bar
    r = 0.25 * bar.net * (x + 1.0)  # across the net width, from the other edge
    force = np.sum(field.bisector(0.5 * bar.net - r)[:, 2] * w) * 0.25 * bar.net
    assert force == pytest.approx(0.5 * bar.outer, rel=1e-4)  # the gross width, 25 mm


def test_plates_of_braun_et_al_and_the_factors_of_their_paper():
    """Braun et al.'s plates as tested (2024, Fig. 2: an edge notch across from a cutout as
    deep, the net section 6 mm wide on the plate's axis): 5.01 and 1.65 with their ends free
    to turn, 6.48 and 2.16 held at their ends in grips that do not turn (the sections beside
    the notch, narrowed by the cutout alone, are off the axis). The paper's factors, 5.75 and
    1.87, are those of the same notches on both edges of the plate, its middle a plane of
    symmetry, whatever holds its ends."""
    young, poisson = nf.ELASTIC[nf.BRAUN_2024]
    plates = {s.family: s for s in nf.SPECIMENS if s.reference == nf.BRAUN_2024}
    x, w = np.polynomial.legendre.leggauss(200)
    for family, tested, held, paper in (("V_notched", 5.007, 6.476, 5.75),
                                        ("U_notched", 1.648, 2.164, 1.87)):  # fmt: skip
        spec = plates[family]
        assert nf.specimen_fields(spec)["axial"].peak == pytest.approx(tested, rel=2e-3)
        clamped = nf.notch_field(spec.bar, "plane", young=young, poisson=poisson,
                                 ends="clamped")  # fmt: skip
        assert clamped.peak == pytest.approx(held, rel=2e-3)
        both = dataclasses.replace(spec.bar, outer=14.0, net=6.0, cutout=None,
                                   symmetric_axis=True)  # fmt: skip
        for ends in ("traction", "clamped"):
            field = nf.notch_field(both, "plane", young=young, poisson=poisson, ends=ends)
            assert field.peak == pytest.approx(paper, rel=5e-3)
            r = 1.5 * (x + 1.0)  # across the half of the net width, from the middle
            force = np.sum(field.bisector(3.0 - r)[:, 2] * w) * 1.5
            assert force == pytest.approx(3.0, rel=1e-4)
    with pytest.raises(ValueError, match="plane of symmetry"):
        nf.NotchedBar(14.0, 6.0, 0.0, 2.0, cutout=(30.0, 1.0), symmetric_axis=True)
    with pytest.raises(ValueError, match="plane of symmetry"):
        nf.NotchedBar(14.0, 6.0, 0.0, 2.0, symmetric_outer=True, symmetric_axis=True)


def test_readings_along_the_bisector_stay_within_the_ligament():
    """The line method reads ``2 L`` deep: its table stops at the longest length that the
    ligament holds, a longer one read as that one. Across the 6 mm of Braun et al.'s plates
    the mean is then the nominal stress; Susmel & Taylor's bars hold 2.5 mm."""
    spec = next(s for s in nf.SPECIMENS
                if s.reference == nf.BRAUN_2024 and s.family == "V_notched")  # fmt: skip
    field = nf.specimen_fields(spec)["axial"]
    at = nf.reader(field, "line")
    direct = nf.read(field, CriticalDistance(2.0, "line"))[2]
    assert at(2.0)[2] == pytest.approx(direct, rel=1e-3)
    assert at(10.0)[2] == pytest.approx(at(3.0)[2], rel=1e-12)
    assert at(10.0)[2] == pytest.approx(1.0, abs=2e-3)
    young, poisson = nf.ELASTIC[nf.SUSMEL_2008]
    bar = nf.specimen_fields(nf.NotchedBar(8.0, 5.0, 60.0, 0.2), young, poisson)["axial"]
    at = nf.reader(bar, "line")
    assert at(5.0)[2] == pytest.approx(at(1.25)[2], rel=1e-12)
    assert np.all(np.isfinite(at(np.array([1e-4, 0.1, 1.0, 5.0]))))


def test_lengths_of_susmel_and_taylor_found_again():
    """The lengths of the point method found from the papers' curves of plain and V-notched
    En3B: the plates' power laws ``67.4 N^-0.342`` (R = -1) and ``6.9 N^-0.193`` (R = 0.1),
    and the bars' exponent -0.565 (Susmel & Taylor 2007, Eqs. 17 and 22; 2008, Table 6)."""
    by_ratio = {c.ratio: c for c in nf.CALIBRATIONS if c.reference == nf.SUSMEL_2007}
    for ratio, law in ((-1.0, lambda n: 67.4 * n**-0.342), (0.1, lambda n: 6.9 * n**-0.193)):
        lengths = nf.calibrate([], by_ratio[ratio]).lengths["axial"]
        assert lengths(2e6) == pytest.approx(law(2e6), rel=0.02)
    assert nf.calibrate([], by_ratio[-1.0]).lengths["axial"](1e4) == pytest.approx(
        67.4 * 1e4**-0.342, rel=0.02)  # fmt: skip
    bars = next(c for c in nf.CALIBRATIONS if c.reference == nf.SUSMEL_2008)
    lengths = nf.calibrate([], bars).lengths["axial"]
    exponent = math.log(lengths(1e6) / lengths(1e4)) / math.log(100.0)
    assert exponent == pytest.approx(-0.565, abs=0.015)


def test_lives_of_a_synthetic_series_in_tension_alone():
    """U-notched plates whose lives the plain curve gives at the length that the published
    V-notch curve finds: their lives found again by the uniaxial path, and at the root far
    shorter."""
    calibration = next(c for c in nf.CALIBRATIONS
                       if c.reference == nf.SUSMEL_2007 and c.ratio == -1.0)  # fmt: skip
    series = nf.calibrate([], calibration)
    spec = next(s for s in nf.SPECIMENS if s.reference == nf.SUSMEL_2007
                and s.family == "U_notch")  # fmt: skip
    at = nf.reader(nf.specimen_fields(spec)["axial"], "point")
    tests = []
    for i, n in enumerate((3e4, 3e5, 1.5e6)):
        factor = float(at(series.lengths["axial"](n))[2])
        amplitude = float(series.bending.stress(n)) / factor
        tests.append(mf.Test(source="cost", material="En3B", reference=nf.SUSMEL_2007,
                             family="U_notch", specimen=f"U_notch_{i}", cycles=n,
                             notched=True, axial=mf.Wave(0.0, amplitude)))  # fmt: skip
    rows = [r for r in nf.notched_life_ratios(tests) if r["reference"] == nf.SUSMEL_2007]
    found = {r["reading"]: [] for r in rows}
    for r in rows:
        found[r["reading"]].append(r["ratio"])
    assert np.allclose(found["mode I"], 1.0, rtol=1e-4)
    assert all(np.isnan(value) or value < 0.3 for value in found["root"])
