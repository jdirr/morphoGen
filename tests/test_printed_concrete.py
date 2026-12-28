"""The interlaboratory study of printed concrete (:mod:`morphogen.validation.printed_concrete`):
the table of its specimens holds no person and no laboratory, and its ratios are those published;
the cohesive crack in bending converges with its grid, tends to its limits and agrees with the
phase field; strengths identified are found again; the predictions of a synthetic mix are exact;
the database is read, checked and written again on a small one made here."""

from __future__ import annotations

import csv
import math
import sqlite3
from importlib import resources

import numpy as np
import pytest

from morphogen.validation import printed_concrete as pc


@pytest.fixture(scope="module")
def tests():
    return pc.printed_concrete_tests()


@pytest.fixture(scope="module")
def curves():
    """The curves of bending, and a splitting strength of 1.1 f_t, without a phase field."""
    lengths = np.geomspace(0.125, 128.0, 6)
    bending = pc.StrengthCurves.compute(lengths, names=("bending3", "bending4"))
    flat = np.full(len(lengths), 1.1)
    return pc.StrengthCurves(lengths, {**bending.ratios, "splitting": flat, "cylinder": flat})


def test_the_table_is_anonymous_and_complete(tests):
    text = resources.files("morphogen.validation").joinpath("data/printed_concrete_tests.csv")
    lines = [x for x in text.read_text(encoding="utf-8").splitlines() if not x.startswith("#")]
    rows = list(csv.DictReader(lines))
    assert len(rows) == len(tests) == 3849
    assert {t.mix for t in tests} == set(range(1, 35))
    codes = set("UVW./")
    for row in rows:  # numbers, but for the test and the orientation
        assert row.pop("test") in pc.TESTS
        code = row.pop("orientation")
        assert code == "CAST" or set(code) <= codes
        for value in row.values():
            assert value == "" or math.isfinite(float(value))
    density = [t.density for t in tests if math.isfinite(t.density)]
    assert 1900 < np.percentile(density, 10) < np.percentile(density, 90) < 2400


def test_the_means_are_those_published(tests):
    """Table 2 of Wolfs et al. (2025), over the laboratories; its uniaxial tests along and across
    the layers are exchanged there, by the codes of the database."""

    def over_mixes(test, orientation):
        found: dict[int, list[float]] = {}
        for t in tests:
            if t.test == test and t.orientation == orientation and t.depth < 60:
                found.setdefault(t.mix, []).append(t.value)
        return np.mean([np.mean(v) for v in found.values()])

    assert over_mixes("tension", "W") == pytest.approx(1.21, abs=0.01)
    assert over_mixes("tension", "U") == pytest.approx(2.40, abs=0.01)
    assert over_mixes("bending3", "CAST") == pytest.approx(8.18, rel=0.05)
    assert over_mixes("bending3", "U.W") == pytest.approx(6.50, rel=0.06)


def test_series_keep_the_age_of_their_reference(tests):
    cast = pc.test_series(tests, "bending3", "CAST")
    weak = pc.test_series(tests, "bending3", "U.W", reference=cast)
    assert len(cast) == 31 and len(weak) == 28
    for mix, s in weak.items():
        assert abs(s.age - cast[mix].age) <= 0.111 * cast[mix].age
        assert len(s.values) >= 3
        assert s.uncertainty == pytest.approx(s.mean * s.scatter / math.sqrt(len(s.values)))


def test_the_crack_converges_and_tends_to_its_limits():
    lengths = (0.25, 4.0, 64.0)
    for inner in (None, 1.0):
        coarse, fine = (pc.CrackPlane(inner=inner, pixels=n) for n in (30, 60))
        for x in lengths:
            assert coarse.strength(x) == pytest.approx(fine.strength(x), rel=0.005)
    beam = pc.CrackPlane()
    values = [beam.strength(x) for x in (0.1, 0.25, 4.0, 64.0, 1e4)]
    assert values == sorted(values)
    assert values[0] == pytest.approx(1.07, abs=0.03)  # brittle: the elastic strength
    assert 2.7 < values[-1] < 3.05  # tough: the whole depth pulls at f_t, 3 f_t
    # the softening that keeps more of its stress at small openings holds more
    laws = [beam.strength(4.0, softening=s) for s in ("cornelissen", "exponential", "linear")]
    assert laws == sorted(laws)


def test_the_elastic_beam_of_the_crack():
    """The condensed half beam: the compliance of the plane is symmetric, and the stiffness that
    of a beam in bending and shear."""
    beam = pc.CrackPlane(span=8.0, pixels=24)
    assert np.allclose(beam._pushed, beam._pushed.T, atol=1e-9 * np.abs(beam._pushed).max())
    closed = np.linalg.solve(beam._pushed, -beam._moved)  # the forces that close the plane
    stiffness = 2.0 * (beam._stiffness + beam._reaction @ closed)
    bending, shear = 8.0**3 / (48.0 / 12.0), 1.2 * 8.0 / 4.0 * 2.4
    assert stiffness == pytest.approx(1.0 / (bending + shear), rel=0.03)


def test_bad_inputs():
    with pytest.raises(ValueError, match="inner"):
        pc.CrackPlane(inner=3.0)
    with pytest.raises(ValueError, match="softening"):
        pc.CrackPlane(pixels=8).strength(1.0, softening="bilinear")
    with pytest.raises(ValueError, match="too brittle"):
        pc.CrackPlane(pixels=8).strength(0.1)
    with pytest.raises(ValueError, match="names"):
        pc.StrengthCurves.compute([1.0], names=("torsion",))
    with pytest.raises(ValueError, match="porosity"):
        pc.porous_moduli(0.5)


@pytest.mark.slow
@pytest.mark.parametrize("inner", [None, 1.0])
def test_the_phase_field_agrees_with_the_crack(inner):
    """A beam with a weak layer no wider than the band of a crack, against one cohesive crack of
    the strength and the energy of the layer: 8 % above it at this width of the field (4 % at
    two thirds of it)."""
    exact = pc.CrackPlane(inner=inner).strength(4.0)
    value = pc.bending_ratio(2.4, inner=inner, layer=(0.6, 0.6)) / 0.6
    assert 0.0 < value / exact - 1.0 < 0.1


def test_a_strength_is_found_again(curves):
    for bulk, layer, exponent in ((4.0, 2.0, 1.0), (8.0, 7.0, 0.0), (3.0, 1.5, 0.5)):
        toughness = 0.1 * (layer / bulk) ** exponent
        nominal = curves.nominal("bending3", bulk, 30e3, 0.1, 40.0)
        assert curves.tensile("bending3", nominal, 30e3, 0.1, 40.0) == pytest.approx(bulk)
        weak = curves.nominal("bending3", layer, 30e3, toughness, 40.0)
        found = curves.tensile("bending3", weak, 30e3, 0.1, 40.0, proportional=bulk,
                               exponent=exponent)  # fmt: skip
        assert found == pytest.approx(layer)
    assert curves.ratio("tension", 1e6) == 1.0
    with pytest.raises(ValueError, match="outside the curves"):
        curves.tensile("bending3", 1e3, 30e3, 0.1, 40.0)


def _specimens(test, orientation, value, count=4, mix=1):
    inner = 40.0 if test == "bending4" else math.nan
    return [
        pc.ConcreteTest(
            mix=mix,
            test=test,
            orientation=orientation,
            age=28.0,
            depth=40.0,
            width=40.0,
            span=120.0,
            inner=inner,
            value=value * (1.0 + e),
            density=2100.0,
        )
        for e in np.linspace(-0.05, 0.05, count)
    ]


def test_a_mix_made_by_the_model_is_predicted(curves):
    """Specimens drawn from two strengths: the predictions fall on them, those of a mix without
    beams across the layers are refused, and nothing of the target enters its prediction."""
    young, bulk, layer = 30e3, 5.0, 3.0
    weak = 0.1 * layer / bulk
    made = []
    for mix in (1, 2):  # the median modulus needs two mixes
        made += _specimens("modulus", "CAST", young, mix=mix)
    made += _specimens("bending3", "CAST", curves.nominal("bending3", bulk, young, 0.1, 40.0))
    made += _specimens("bending3", "U.W", curves.nominal("bending3", layer, young, weak, 40.0))
    mix = pc.concretes(made)[1]
    assert mix.strengths(curves, 0.1) == pytest.approx((bulk, layer), rel=1e-6)
    for test, code, f, energy in (
        ("bending4", "CAST", bulk, 0.1),
        ("bending4", "U.W", layer, weak),
        ("splitting", "W/U", layer, weak),
        ("splitting", "V/W", bulk, 0.1),
        ("tension", "W", layer, weak),
    ):
        expected = curves.nominal(test, f, young, energy, 40.0)
        target = _specimens(test, code, 1.3 * expected)
        found = pc.predict(mix, pc.test_series(target, test, code)[1], curves)
        assert found.simulated == pytest.approx(expected, rel=1e-6)
        assert found.relative_error == pytest.approx(1.0 / 1.3 - 1.0, rel=1e-6)
        assert found.inputs > 0 and found.data > 0
    alone = pc.Concrete(mix.cast, None, young, 0.05)
    with pytest.raises(ValueError, match="across the layers"):
        pc.predict(alone, pc.test_series(target, "tension", "W")[1], curves)


def test_bias_of_comparisons():
    items = [pc.compare(s, [d]) for s, d in ((2.0, 1.0), (1.0, 2.0), (3.0, 3.0))]
    mean, error, scatter = pc.bias(items)
    assert mean == pytest.approx(1.0)
    assert scatter == pytest.approx(math.log(2.0))
    assert error == pytest.approx(scatter / math.sqrt(3.0))
    with pytest.raises(ValueError, match="two"):
        pc.bias(items[:1])


def test_moduli_with_pores():
    """Spheres take twice their volume at a Poisson's ratio of 0.2 (exactly); tubes their volume
    along them and three times it across."""
    found = pc.porous_moduli(0.01)
    assert found["round"] == pytest.approx((0.98, 0.98))
    assert found["gaps"] == pytest.approx((0.99, 0.97))


def test_whole_numbers_keep_their_zeros():
    assert pc._written(2150.0, 0) == "2150"
    assert pc._written(40.0, 2) == "40"
    assert pc._written(4.50, 3) == "4.5"
    assert pc._written(math.nan, 2) == ""


def test_the_database_is_checked(tmp_path):
    wrong = tmp_path / pc.PRINTED_CONCRETE["file"]
    with sqlite3.connect(wrong) as base:
        base.execute("create table t (x)")
    assert pc._md5(wrong) != pc.PRINTED_CONCRETE["md5"]
    pc._check("bending3", 1.5 * 1000 * 120 / (40 * 40**2), 1000.0, 40.0, 40.0, 120.0, math.nan)
    with pytest.raises(ValueError):
        pc._check("bending3", 10.0, 1000.0, 40.0, 40.0, 120.0, math.nan)
