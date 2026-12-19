"""The notched bars of validation.notched_fatigue: their meshes and elastic fields, the
lengths of Santus et al. (2018) found again, and the lives of a synthetic notched series."""

from __future__ import annotations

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
    with pytest.raises(ValueError):
        nf.NotchedBar(20.0, 14.0, 60.0, 8.0)  # its arc ends beyond the outer radius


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
    young, poisson = nf.ELASTIC["GJS600"]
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
