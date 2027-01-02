"""The interlaboratory study of printed concrete (:mod:`morphogen.validation.printed_concrete`):
the table of its specimens holds no person and no laboratory, and its ratios are those published;
the cohesive crack in bending converges with its grid, tends to its limits and agrees with the
phase field; strengths identified are found again; the predictions of a synthetic mix are exact;
the database is read, checked and written again on a small one made here. In compression: the
ratios of two directions, the order of the pores of a published scan, and cells with pores."""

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


def test_the_ratio_of_two_series():
    def series(**means):
        return {
            int(k[1:]): pc.Series(int(k[1:]), "compression", "U", np.array([v, v]), 40.0, 28.0)
            for k, v in means.items()
        }

    first, second = series(m1=20.0, m2=40.0, m3=50.0), series(m1=10.0, m2=80.0, m4=1.0)
    ratio = pc.strength_ratio(first, second)  # 2 and 1/2, the mixes 3 and 4 alone
    assert ratio.mean == pytest.approx(1.0) and (ratio.count, ratio.above) == (2, 1)
    assert ratio.scatter == pytest.approx(math.sqrt(2.0) * math.log(2.0))
    assert ratio.uncertainty == pytest.approx(math.log(2.0))
    with pytest.raises(ValueError, match="two mixes"):
        pc.strength_ratio(first, series(m3=1.0))


def test_compression_is_weakest_across_the_filaments(tests):
    u = pc.test_series(tests, "compression", "U", reference=None)
    found = {}
    for code in "VW":
        other = pc.test_series(tests, "compression", code, reference=u)
        found[code] = pc.strength_ratio(u, other)
    assert found["V"].mean == pytest.approx(1.158, abs=0.005)
    assert (found["V"].count, found["V"].above) == (32, 24)
    assert found["W"].mean == pytest.approx(1.074, abs=0.005)


def test_the_order_of_pores_from_their_shares():
    from morphogen.orientations import PlanarVonMises

    rng = np.random.default_rng(0)
    axes = PlanarVonMises(direction=(0, 1, 0), order=0.5).sample(rng, 200_000)
    angle = np.degrees(np.arccos(np.abs(axes[:, 1])))
    shares = [np.mean(angle < 30), np.mean((angle >= 30) & (angle < 60)), np.mean(angle >= 60)]
    assert pc.pore_order(shares) == pytest.approx(0.5, abs=0.005)
    assert pc.pore_order(shares[::-1]) == -pc.pore_order(shares)
    assert pc.pore_order([0.3, 0.4, 0.3]) == 0.0
    weak = pc.pore_order([0.34, 1 / 3, 0.98 / 3])
    assert weak == pytest.approx(math.pi / (2 * math.sqrt(3)) * (0.34 - 0.98 / 3), rel=1e-3)
    orders = [pc.pore_order(s) for s in pc.FILAMENT_PORES["shares"]]
    np.testing.assert_allclose(orders, [0.122, 0.019, -0.041, -0.023], atol=1e-3)
    for bad in ([0.7, 0.0, 0.6], [1.0, 0.0, 0.0]):
        with pytest.raises(ValueError, match="pore_order"):
            pc.pore_order(bad)


def _cell(semi_axes, n=12, size=3.0):
    """A periodic cell with one ellipsoidal pore at its centre, its semi-axes in mm."""
    from morphogen.image import VoxelImage

    x = (np.arange(n) + 0.5) * size / n - 0.5 * size
    grid = np.meshgrid(x, x, x, indexing="ij")
    inside = sum((g / a) ** 2 for g, a in zip(grid, semi_axes, strict=True)) < 1.0
    return VoxelImage((~inside).astype(np.uint8), spacing=(size / n,) * 3, periodic=True)


def test_a_solid_cell_has_the_strength_of_its_concrete():
    solid = pc.cell_strengths(_cell((1e-3,) * 3, n=4), axes=(0,))
    assert solid[0] == pytest.approx(59.5, rel=0.01)


def test_pores_weaken_a_cell_across_them():
    pore = (1.1, 0.7, 0.45)
    image = _cell(pore)
    found = pc.cell_strengths(image, step=1.25e-4)
    assert 59.5 > found[0] > found[1] > found[2] > 40.0  # the weakest pressed on its flat side
    turned = pc.cell_strengths(_cell((pore[1], pore[2], pore[0])), axes=(2,), step=1.25e-4)
    assert turned[0] == pytest.approx(found[0], rel=1e-3)
