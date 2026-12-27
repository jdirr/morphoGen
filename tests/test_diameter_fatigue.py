"""The fatigue of printed 316L against its diameter (:mod:`morphogen.validation.diameter_fatigue`):
the workbooks read from small files of their form, the fits of the groups whose tests are read
off the paper's figures against its Table 9, the calculator of the authors against the model it
departs from, the sizes of the specimens, the laws of the mean stress, and the explanations on
specimens drawn from a law where one of them holds."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from morphogen.homogenization.random_fatigue_limit import RandomLimit, staircase
from morphogen.validation import diameter_fatigue as df
from morphogen.validation import materials_commons
from test_alsi_foam import _xlsx

HEADS = ["Specimen", "Stress [MPa]", "Strain [me]", "Cycles", "Run-out", "Frequency [kHz]",
         "Test Amplitude", "Test Date"]  # fmt: skip


def _row(name, stress, cycles, runout, frequency=19.8):
    return [name, stress, 1e3 * stress / 165.0, cycles, runout, frequency, 55.0, 45000.0]


#: Invented tests in the form of the workbook of all the tests
ROWS = [
    ["Fatigue tests", None, None, None],
    HEADS,
    _row("AM316-1.5-T1-1", 150.0, 2.5e5, "No"),
    _row("AM316-1.5-B1-30", 120.0, 1.2e8, "Yes"),
    _row("AM316-1.5-B1-32", 140.0, 3.0e6, "No"),
    _row("AM316-1.5-B1-31", 130.0, 1.0e8, "Yes"),
    _row("AM316-1.5-B1-9", 130.0, 1.0, "No", 0.0),  # no test
    _row("AM316-5.0-B1-31", 100.0, 7.0e6, "No"),
    _row("AM316-5.0-1VC1-2", 110.0, 2.0e6, "No"),
    [None, None, None, None],
    _row("AM316-5.0-2VC1-1", 90.0, 1.1e8, "Yes"),
]
#: An invented fit in the form of the authors' calculator
SHEET = [
    ["Random fatigue limit"],
    [],
    [None, "B0", 21.0, "Eta", 100.0, None, None, "Weibull"],
    [None, "slope B1", -1.8, "Beta", 12.0],
    [None, "err-stdev", 0.3],
    [None, None, None, None, None, None, "LLIKE_S", "LLIKE_N"],
    [None, None, None, None, None, None, -80.5, -12.25],
    [],
    [None, None, None, None, "Mean", 101.5],
    [None, None, None, None, "Standard Deviation", 9.5],
]


def test_the_tests_are_read_from_their_workbook(tmp_path):
    (tmp_path / "Fatigue Testing_All Data.xlsx").write_bytes(
        _xlsx({"Notes": [["text"]], "Compiled Data": ROWS})
    )
    tests = df.tests(tmp_path)
    assert len(tests) == 7
    first = tests[0]
    assert (first.specimen, first.diameter, first.series, first.number) == (
        "AM316-1.5-T1-1", 1.5, "T1", 1)  # fmt: skip
    assert (first.stress, first.cycles, first.runout, first.frequency) == (
        150.0, 2.5e5, False, 19.8)  # fmt: skip
    assert [t.number for t in df.series(tests, 1.5)] == [1, 30, 32, 31]
    assert [t.series for t in df.series(tests, 5.0)] == ["B1"]
    assert [t.series for t in df.series(tests, 5.0, as_built=False)] == ["1VC1", "2VC1"]
    stairs = df.staircase_tests(tests, 1.5)
    assert [(t.stress, t.runout) for t in stairs] == [(120.0, True), (130.0, True), (140.0, False)]
    # the same from a copy of the dataset, and what is missing said
    copy = tmp_path / "copy" / "Fatigue Testing" / "Data"
    copy.mkdir(parents=True)
    (copy / "Fatigue Testing_All Data.xlsx").write_bytes(_xlsx({"Compiled Data": ROWS}))
    assert df.tests(tmp_path / "copy") == tests
    with pytest.raises(FileNotFoundError, match="fetch"):
        df.tests(tmp_path / "nowhere.xlsx")
    (tmp_path / "other.xlsx").write_bytes(_xlsx({"Sheet": ROWS}))
    with pytest.raises(KeyError, match="Compiled Data"):
        df.tests(tmp_path / "other.xlsx")


def test_the_calculator_is_read_and_adds_the_quantiles(tmp_path):
    path = tmp_path / "RFL Analysis_CCV-2.5.xlsm"
    path.write_bytes(_xlsx({"RFL": SHEET}))
    fit = df.calculator(tmp_path, 2.5)
    assert fit == df.Calculator(21.0, -1.8, 0.3, 100.0, 12.0, -12.25, 101.5, 9.5)
    # with little error, or one limit for all, it is the random fatigue-limit model
    tests = [
        df.Test("a", 2.5, "B1", 1, 150.0, 4e5, False),
        df.Test("b", 2.5, "B1", 2, 110.0, 5e6, False),
        df.Test("c", 2.5, "B1", 3, 95.0, 1e8, True),
    ]
    stress, cycles, runout = zip(*[(t.stress, t.cycles, t.runout) for t in tests], strict=True)
    ln2 = math.log(2.0)
    small = df.Calculator(21.0, -1.8, 1e-5, 100.0, 12.0)
    model = RandomLimit(21.0 - ln2, -1.8, 1e-5, 100.0, 1.0 / 12.0)
    assert small.log_likelihood(tests) == pytest.approx(
        model.log_likelihood(stress, cycles, runout), abs=1e-3
    )
    assert small.strength_moments() == pytest.approx(model.strength_moments(1e8), rel=1e-4)
    one = df.Calculator(21.0, -1.8, 0.3, 90.0, 1e7)
    model = RandomLimit(21.0 - ln2, -1.8, 0.3, 90.0, 0.0, "constant")
    assert one.log_likelihood(tests) == pytest.approx(
        model.log_likelihood(stress, cycles, runout), rel=1e-4
    )
    # with both, its scatters add up where those of independent variables add their squares
    p = (np.arange(200000) + 0.5) / 200000
    limits = 100.0 * (-np.log1p(-p)) ** (1.0 / 12.0)
    excess = np.exp((math.log(2e8) - 21.0 - 0.3 * stats.norm.ppf(p)) / -1.8)
    assert fit.strength_moments() == pytest.approx(
        ((limits + excess).mean(), (limits + excess).std()), rel=1e-3
    )
    apart = RandomLimit(21.0 - ln2, -1.8, 0.3, 100.0, 1.0 / 12.0).strength_moments(1e8)
    assert fit.strength_moments()[1] > apart[1]
    path.write_bytes(_xlsx({"RFL": [[*r[:7], "Normal"] if "B0" in r else r for r in SHEET]}))
    with pytest.raises(ValueError, match="Weibull"):
        df.calculator(path)


def test_the_workbooks_are_fetched_from_their_folder(tmp_path, monkeypatch):
    class File:
        def __init__(self, path):
            self.path = path

    listed = [File(p) for p in (df.TESTS_FILE, *df.CALCULATOR_FILES.values(), "/other.pdf")]
    asked = []

    def folder(dataset, path, timeout):
        assert (dataset, path) == (2564, "/Fatigue Testing/Data")
        return listed

    def fetch(dataset, file, directory, timeout):
        asked.append(file.path)

    monkeypatch.setattr(materials_commons, "folder", folder)
    monkeypatch.setattr(materials_commons, "fetch", fetch)
    assert df.fetch(tmp_path) == tmp_path
    assert asked == [df.TESTS_FILE, *df.CALCULATOR_FILES.values()]
    asked.clear()
    df.fetch(tmp_path, calculators=False)
    assert asked == [df.TESTS_FILE]
    listed.clear()
    with pytest.raises(FileNotFoundError, match="2564"):
        df.fetch(tmp_path)


def test_the_groups_of_eight_against_the_paper():
    # Table 9 of the paper: 116.0 ± 4.9, 170.0 ± 12.9, 179.0 ± 3.8 MPa; the tests read off its
    # figures 8 and 9, seven of the eight for the last
    expected = {
        "relieved": (0.5, 0.2),
        "surface removed": (3.5, 1.5),
        "contour removed": (1.5, 1.7),
    }
    for name, (of_mean, of_deviation) in expected.items():
        tests = df.FIGURE_TESTS[name]
        mean, deviation = df.fit(tests, starts=2).model.strength_moments(df.CYCLES)
        assert mean == pytest.approx(df.GROUPS[name].strength[0], abs=of_mean)
        assert deviation == pytest.approx(df.GROUPS[name].strength[1], abs=of_deviation)
    # its staircase of the relieved specimens is the mean and the deviation of their stresses
    stress = [s for s, _, _ in df.FIGURE_TESTS["relieved"]]
    failed = [not r for _, _, r in df.FIGURE_TESTS["relieved"]]
    levels = df.staircase_levels(stress)
    assert levels == pytest.approx(df.GROUPS["relieved"].staircase, abs=0.05)
    assert staircase(stress, failed).mean == pytest.approx(levels[0])


def test_the_sizes_of_the_specimens():
    area, volume = df.stressed_sizes(5.0)
    assert (area, volume) == pytest.approx((math.pi * 75.0, math.pi * 93.75))
    assert area / df.stressed_sizes(1.5)[0] == pytest.approx(10.0)
    assert volume / df.stressed_sizes(1.5)[1] == pytest.approx(100.0 / 3.0)
    # without inertia the force is the same along the axis: a high modulus leaves the gauge, the
    # modulus 1 a volume of the section of the gauge over the whole length
    assert df.stressed_sizes(5.0, 4e4, frequency=0.1) == pytest.approx((area, volume), rel=0.03)
    half = 7.5 + math.sqrt(44.0**2 - 39.5**2)
    assert df.stressed_sizes(5.0, 1.0, frequency=0.1)[1] == pytest.approx(
        2.0 * half * math.pi * 6.25, rel=1e-4
    )
    # the fillets hardly change the ratios of the strengths
    for modulus in (4.0, 16.0):
        whole = [df.stressed_sizes(d, modulus)[0] for d in (5.0, 1.5)]
        assert (whole[0] / whole[1] / 10.0) ** (1.0 / modulus) == pytest.approx(1.0, abs=0.01)


def test_the_laws_of_the_mean_stress():
    assert df.corrected(90.0, 0.0, 100.0, "Goodman") == pytest.approx(90.0 * (1 - 100.0 / 565.0))
    assert df.corrected(90.0, 0.0, 100.0, "Gerber") == pytest.approx(
        90.0 * (1 - (100.0 / 565.0) ** 2)
    )
    back = df.corrected(90.0, 0.0, 100.0, "Smith-Watson-Topper")
    assert back * (back + 100.0) == pytest.approx(90.0**2)
    for law in df.MEAN_STRESS_LAWS:
        there = df.corrected(90.0, 292.0, 69.0, law)
        assert there > 90.0
        assert df.corrected(there, 69.0, 292.0, law) == pytest.approx(90.0)
    assert df.haigh((90.0, 292.0), (116.0, 143.0), 143.0) == pytest.approx(116.0)
    assert df.haigh((90.0, 292.0), (116.0, 143.0), 217.5) == pytest.approx(103.0)
    with pytest.raises(ValueError, match="law"):
        df.corrected(90.0, 0.0, 100.0, "Soderberg")
    assert df.murakami_ratio(3803.0, 11335.0) == pytest.approx(0.913, abs=5e-4)


def test_a_prediction_against_its_measure():
    # symmetrical intervals: that of a difference of two normal estimates
    p = df.Prediction(
        "a", "x", "y", df.Estimate(100.0, 97.0, 103.0), df.Estimate(106.0, 102.0, 110.0)
    )
    assert p.difference == df.Estimate(6.0, 1.0, 11.0)
    assert p.excluded
    near = df.Prediction("a", "x", "y", df.Estimate(100.0, 97.0, 103.0),
                         df.Estimate(104.0, 100.0, 108.0))  # fmt: skip
    assert not near.excluded
    drawn = df.Estimate(100.0, 90.0, 105.0).draws(40000, np.random.default_rng(0))
    assert np.quantile(drawn, [0.025, 0.5, 0.975]) == pytest.approx([90.0, 100.0, 105.0], abs=0.4)


@pytest.fixture(scope="module")
def drawn():
    """Specimens of a law where the size alone makes the strength, tested as the paper's: the
    diameters part by the weakest link on their areas, the relieved specimens are as the 5 mm."""
    model = RandomLimit(19.7, -1.65, 0.2, 90.0, 0.12)
    plan = np.repeat([80.0, 90.0, 100.0, 110.0, 120.0, 140.0, 160.0, 180.0], 5)
    tests = []
    for d in df.GAUGES:
        ratio = df.stressed_sizes(d)[0] / df.stressed_sizes(5.0)[0]
        # the size as a scale of the limits: the error is small
        limit = model.limit * ratio ** (-model.spread)
        scaled = RandomLimit(model.intercept, model.slope, 0.05, limit, model.spread)
        stress = plan * limit / model.limit
        life, runout = scaled.sample(stress, stop=1e8, seed=int(10 * d))
        tests += [df.Test(f"X-{d}-B1-{k}", d, "B1", k, *t)
                  for k, t in enumerate(zip(stress, life, runout, strict=True))]  # fmt: skip
    return tests


def test_the_weakest_link_predicts_specimens_drawn_from_it(drawn):
    fits = {f"{d:.1f}": df.fit(df.series(drawn, d), starts=2) for d in (5.0, 1.5)}
    found = df.weakest_link(fits, "5.0", "1.5")
    assert found.value == pytest.approx(fits["5.0"].strength(1e8, size=0.1), rel=1e-6)
    assert found.low < fits["1.5"].strength(1e8) < found.high
    assert found.value > 1.1 * fits["5.0"].strength(1e8)
    # by the volume, more than by the area
    assert df.weakest_link(fits, "5.0", "1.5", by="volume").value > 1.05 * found.value
    with pytest.raises(ValueError, match="area"):
        df.weakest_link(fits, "5.0", "1.5", by="length")


@pytest.mark.slow
def test_the_explanations_on_specimens_drawn_from_the_weakest_link(drawn):
    fits = {f"{d:.1f}": df.fit(df.series(drawn, d), starts=2) for d in df.GAUGES}
    fits["relieved"] = fits["5.0"]  # the residual stress does nothing
    found = df.explain(fits, draws=4000)
    assert set(found.measured) == {"5.0", "2.5", "1.5", "relieved"}
    assert len(found.predictions) == 12 + 6 + 1 + 4
    assert not found.find("weakest link, area", "1.5", "5.0").excluded
    assert not found.find("weakest link, area", "2.5", "5.0").excluded
    # the fillets and the standing wave change little
    assert df.weakest_link(fits, "5.0", "1.5", gauge=False).value == pytest.approx(
        found.find("weakest link, area", "1.5", "5.0").predicted.value, rel=0.02
    )
    # the laws of the mean stress give the relieved specimens a gain that they do not have
    assert found.find("Goodman", "relieved").excluded
    assert found.slope.value == pytest.approx(0.0, abs=1e-9)
    assert found.slope.low < 0.0 < found.slope.high
    # what the measure of the 2.5 mm would need gives its strength back
    for law in df.MEAN_STRESS_LAWS:
        again = df.corrected(found.measured["5.0"].value, 292.0, found.needed[law].value, law)
        assert again == pytest.approx(found.measured["2.5"].value)
    with pytest.raises(KeyError, match="Soderberg"):
        found.find("Soderberg", "1.5")
    # one law of the three diameters together, against the three apart: the size is all
    apart = sum(fits[f"{d:.1f}"].log_likelihood for d in df.GAUGES)
    by = {name: df.pooled(drawn, by=name, starts=2) for name in ("area", None)}
    assert 2.0 * (apart - by["area"].log_likelihood) < stats.chi2.ppf(0.99, 10)
    assert 2.0 * (apart - by[None].log_likelihood) > stats.chi2.ppf(0.9999, 10)
