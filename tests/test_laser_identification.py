"""The laws of plastic sheets from measured fields: their stresses against those of the
finite elements, their derivatives against finite differences, the laws of one and two
phases found again in simulated tests, and the readers of the public tests."""

import io
import os
import zipfile

import numpy as np
import pytest

from morphogen.behaviours import FieldTest, HyperelasticSheet, identify_fields
from morphogen.laser import (
    FlowLaw,
    Membrane,
    PlasticSheet,
    Specimen,
    law_error,
    make_pattern,
    pattern_test,
    tensile_test,
    track_labels,
    yld2000_profile,
)
from morphogen.laser.identification import HILL_NAMES, YLD_NAMES, _barlat_data, _criterion
from morphogen.laser.mechanics import _point
from morphogen.laser.patterns import Beam
from morphogen.validation import (
    notched_sheets,
    polyurethane_curves,
    polyurethane_field_test,
)

ALPHA = notched_sheets.TRUTH["yld2000"]["alpha"]
HILL = dict(zip(HILL_NAMES, (1.9, 1.3, 2.0), strict=True))
SHEETS = {
    "von Mises, Ludwik": PlasticSheet(FlowLaw("ludwik", 164.0, 459.0, 0.43)),
    "von Mises, Voce": PlasticSheet(FlowLaw("voce", 300.0, 350.0, 10.0)),
    "Hill, Swift": PlasticSheet(FlowLaw.hollomon(280.0, 986.0, 0.24), HILL),
    "Yld2000-2d": PlasticSheet.from_alpha(FlowLaw("ludwik", 164.0, 459.0, 0.43), ALPHA),
}


@pytest.fixture(scope="module")
def paths():
    """Strain paths of 40 points over 15 steps, turning and unloading, up to 25 %."""
    rng = np.random.default_rng(0)
    G = rng.normal(size=(40, 2, 2))
    G /= np.linalg.norm(G, axis=(1, 2))[:, None, None]
    t = np.linspace(0.0, 1.0, 16)[1:, None, None, None]
    return np.eye(2) + 0.15 * t * G + 0.05 * np.sin(5.0 * t) * G[::-1]


@pytest.mark.parametrize("name", SHEETS)
def test_stresses_are_those_of_the_finite_elements(name, paths):
    """The same path through the kernel of the membrane (another code, its return
    mapping iterated in its own unknowns)."""
    law = SHEETS[name]
    P = law.piola(paths, angle=30.0, derivatives=False)[0]
    f = law.flow
    flow = np.array([f.code, f.sigma0, f.a, f.b, 0, 0, 0, 0, 0, f.offset, 0.0])
    aniso = np.array(law.criterion(30.0))
    C, m = np.empty((3, 3)), np.empty(3)
    for i in range(paths.shape[1]):
        old, Fn, p, lam = np.zeros(3), np.eye(2), 0.0, 1.0
        for k in range(len(paths)):
            F, new = paths[k, i].copy(), np.zeros(3)
            p, lam, ok = _point(F, Fn, old, p, lam, flow, aniso, law.young, law.poisson, new, C, m)
            assert ok
            sigma = np.array([[new[0], new[2]], [new[2], new[1]]])
            nominal = lam * np.linalg.det(F) * sigma @ np.linalg.inv(F).T
            np.testing.assert_allclose(P[k, i], nominal, atol=1e-5)
            old, Fn = new, F


@pytest.mark.parametrize("name", SHEETS)
def test_derivatives_of_the_stresses_match_finite_differences(name, paths):
    """With respect to each parameter, along the whole path (a kink where a point yields
    within the step of the difference is left out)."""
    law = SHEETS[name]
    dP = law.piola(paths, angle=30.0)[1]
    for j, value in enumerate(law.values):
        ends = []
        for step in (1e-5, -1e-5):
            x = law.values.copy()
            x[j] = value * (1.0 + step)
            ends.append(law.with_values(x).piola(paths, angle=30.0, derivatives=False)[0])
        gap = np.abs((ends[0] - ends[1]) / (2e-5 * value) - dP[j]).max(axis=(0, 2, 3))
        assert np.quantile(gap, 0.9) < 1e-5 * np.abs(dP[j]).max(), law.names[j]


def test_the_quantities_of_yld2000_and_its_coefficients():
    """The seven quantities against the profile of the mechanics, the coefficients back
    from them, and von Mises where all are those of an isotropic sheet."""
    law = SHEETS["Yld2000-2d"]
    profile = yld2000_profile(ALPHA, 6.0)
    ours = law.profile((0.0, 45.0, 90.0))
    along = profile["stress"][0]
    np.testing.assert_allclose(ours["r"], [profile["r"][k] for k in (0, 1, 2)], rtol=1e-6)
    np.testing.assert_allclose(
        ours["stress"], [profile["stress"][k] / along for k in (0, 1, 2)], rtol=1e-6
    )
    assert law.anisotropy["s45"] == pytest.approx(ours["stress"][1], rel=1e-9)
    assert law.anisotropy["r90"] == pytest.approx(ours["r"][2], rel=1e-9)
    again = PlasticSheet(law.flow, law.anisotropy, 6.0)
    np.testing.assert_allclose(_barlat_data(again.coefficients[:8], 6.0),
                               _barlat_data(law.coefficients[:8], 6.0), rtol=1e-8)  # fmt: skip
    round_ = PlasticSheet(law.flow, dict.fromkeys(YLD_NAMES, 1.0), 2.0)
    s = np.array([200.0, -50.0, 80.0])
    f = _criterion(s, round_.coefficients, np.empty(3), np.empty((3, 3)), np.zeros(8),
                   np.zeros((8, 3)), 0)  # fmt: skip
    assert f == pytest.approx(np.sqrt(200**2 + 50**2 + 200 * 50 + 3 * 80**2), rel=1e-9)


def test_hill_ratios_come_back():
    r = SHEETS["Hill, Swift"].profile((0.0, 45.0, 90.0))["r"]
    np.testing.assert_allclose(r, [1.9, 1.3, 2.0], rtol=1e-9)


def test_parameters_are_named_kept_and_checked():
    law = PlasticSheet(FlowLaw("voce", 300.0, 200.0, 10.0), HILL, free=("sigma0", "r45"))
    assert law.names == ("sigma0", "r45")
    new = law.with_values([350.0, 0.9])
    assert (new.flow.sigma0, new.flow.a, new.anisotropy["r45"]) == (350.0, 200.0, 0.9)
    with pytest.raises(ValueError):
        PlasticSheet(law.flow, HILL, free=("s45",))
    with pytest.raises(ValueError):
        PlasticSheet(law.flow, {"r0": 1.0})


def test_law_error_is_that_of_the_curves():
    law = FlowLaw("voce", 300.0, 200.0, 10.0)
    other = FlowLaw("voce", 330.0, 220.0, 10.0)
    assert law_error(other, law, 0.1) == pytest.approx(0.1, rel=1e-9)
    assert law_error(PlasticSheet(law), law, 0.1) == 0.0


# -- treated sheets ----------------------------------------------------------------------

BASE = PlasticSheet(FlowLaw("voce", 300.0, 350.0, 10.0))
TRACK = PlasticSheet(FlowLaw("voce", 1000.0, 300.0, 30.0))
START = (
    PlasticSheet(FlowLaw("voce", 400.0, 250.0, 15.0)),
    PlasticSheet(FlowLaw("voce", 700.0, 250.0, 15.0)),
)


def corrugated(specimen):
    path = make_pattern("corrugated", specimen.band(), beam=Beam(power=1.0, speed=1.0, radius=0.5),
                        count=1, amplitude=1.2, period=10.0)  # fmt: skip
    return track_labels(path, 1.2)


def test_both_laws_of_a_treated_sheet_from_the_fields_of_the_finite_elements():
    """The exact gradients of a corrugated track in its base metal: both laws come back
    exactly, whatever the start, from one test."""
    sheet = Specimen(kind="strip", length=20.0, width=5.0, thickness=1.0, element=0.5)
    labels = corrugated(sheet)
    mesh = sheet.mesh()
    points = mesh.gauss()[0]
    lab = labels(points.reshape(-1, 2)).reshape(points.shape[:2])
    pick = lambda a, b: np.where(lab, a, b).astype(float)[..., None]  # noqa: E731
    law = [
        pick(getattr(TRACK.flow, k), getattr(BASE.flow, k)) for k in ("code", "sigma0", "a", "b")
    ]
    membrane = Membrane(mesh, law, young=BASE.young, thickness=1.0)
    result = tensile_test(sheet, membrane, max_strain=0.05, step=0.002, max_step=0.004,
                          record_history=True)  # fmt: skip
    F = np.stack([h[2] for h in result.history[1:]]).reshape(len(result.force) - 1, -1, 2, 2)
    box = {"ends": (0.0, 20.0), "sides": (0.0, 5.0), "mesh": (10, 5)}
    test = FieldTest(points.reshape(-1, 2), F, result.force[1:], 0.0625, 1.0,
                     labels=lab.ravel(), **box)  # fmt: skip
    fit = identify_fields(START, test)
    assert fit.converged
    truth = np.concatenate([BASE.values, TRACK.values])
    np.testing.assert_allclose(fit.values, truth, rtol=1e-5)
    assert fit.names[3] == "sigma0[1]"


def test_a_treated_sheet_read_by_a_camera():
    """The same through displacements read on a grid and their windows: the laws within a
    few per cent with windows inside each phase, worse with windows across the borders."""
    sheet = Specimen(kind="strip", length=20.0, width=5.0, thickness=1.0, element=0.25)
    test = pattern_test(sheet, (BASE, TRACK), corrugated(sheet), max_strain=0.04, step=0.002,
                        max_step=0.004)  # fmt: skip
    assert test.strains[0] > 0.04 and test.strains[1] > 0.01
    errors = {}
    for inside in (True, False):
        measured = test.measured(0.125, 0.6, order=2 if inside else 1, inside=inside)
        fit = identify_fields(START, measured)
        errors[inside] = [law_error(a, b, p) for a, b, p in
                          zip(fit.laws, (BASE, TRACK), test.strains, strict=True)]  # fmt: skip
    assert max(errors[True]) < 0.06
    assert errors[True][0] < 0.5 * errors[False][0]
    noisy = test.measured(0.25, 0.8, noise=1e-3, seed=1)
    again = test.measured(0.25, 0.8, noise=1e-3, seed=1)
    exact = test.measured(0.25, 0.8)
    np.testing.assert_array_equal(noisy.gradients, again.gradients)
    assert 1e-4 < np.std(noisy.gradients - exact.gradients) < 1e-2


def test_pattern_tests_that_make_no_sense_are_refused():
    sheet = Specimen(kind="strip", length=10.0, width=5.0, thickness=1.0, element=1.0)
    with pytest.raises(ValueError, match="one law for each label"):
        pattern_test(sheet, (BASE,), lambda x: np.ones(len(x), int))
    with pytest.raises(ValueError, match="same elasticity"):
        soft = PlasticSheet(BASE.flow, young=7e4)
        pattern_test(sheet, (BASE, soft), lambda x: (x[:, 0] > 5).astype(int))
    with pytest.raises(ValueError, match="track"):
        track_labels([], 1.0)
    test = pattern_test(sheet, (BASE,), lambda x: np.zeros(len(x), int), max_strain=0.004)
    with pytest.raises(ValueError, match="margins"):
        test.measured(0.5, 2.0, margin=6.0)


# -- the public tests --------------------------------------------------------------------


def notched_archive(folder, law):
    """An archive like that of the record: a uniform stretch along y of a sheet of 24 x 20
    points, a column of which is outside the specimen, over three steps."""
    x = np.arange(20) * 0.5
    y = 100.0 - np.arange(24) * 0.5
    X, Y = np.meshgrid(x, y)
    X[:, -1] = np.nan
    inside = np.isfinite(X)
    table = lambda a: "\n".join(  # noqa: E731
        ",".join("" if np.isnan(v) else f"{v:.17g}" for v in row) for row in np.atleast_2d(a)
    )
    files = {"X": table(X), "Y": table(np.where(inside, Y, np.nan)),
             "area": table(np.where(inside, 0.25 * 1.5, np.nan))}  # fmt: skip
    force, stretch = [], (1.01, 1.03, 1.06)
    path = np.array([np.diag([s**-0.5, s]) for s in stretch])[:, None]
    P = law.piola(path, angle=60.0, derivatives=False)[0]
    for k, s in enumerate(stretch):
        F = np.where(inside, 1.0, np.nan)
        for name, v in (("c11", s**-0.5), ("c12", 0.0), ("c21", 0.0), ("c22", s)):
            files[f"F/{name}/{k}"] = table(v * F)
        files[f"Ux/{k}"], files[f"Uy/{k}"] = table((s**-0.5 - 1) * X), table((s - 1) * Y * F)
        force.append(P[k, 0, 1, 1] * 19 * 0.5 * 1.5)
    files["FGlob"] = "\n".join(f"{v:.17g}" for v in force)
    with zipfile.ZipFile(folder / "yld2000.zip", "w") as z:
        for name, text in files.items():
            z.writestr(f"vfm_dataset_1.0/yld2000/30/{name}.csv", text)
    return force


def test_the_reader_of_the_notched_sheets(tmp_path):
    """The grids, the trimmed rows, the missing points, the angle; the gradients of the
    archive and those of its displacements."""
    law = notched_sheets.truth("yld2000")
    force = notched_archive(tmp_path, law)
    test = notched_sheets.notched_test(tmp_path, "yld2000/30")
    assert test.points.shape == (8 * 19, 2) and test.angle == 60.0 and test.axis == 1
    assert test.length == pytest.approx(8 * 0.5)
    assert test.areas == pytest.approx(0.25)
    np.testing.assert_allclose(test.force, force)
    again = notched_sheets.notched_test(tmp_path, "yld2000/30", window=2.0, every=2)
    assert len(again.force) == 2
    np.testing.assert_allclose(again.gradients, test.gradients[[0, 2]], atol=1e-10)
    fit = identify_fields(law, test, fields="uniform")
    assert fit.force_error() < 1e-6
    with pytest.raises(ValueError, match="one of"):
        notched_sheets.notched_test(tmp_path, "yld2000/0")


def test_the_archives_are_fetched_once_and_checked(tmp_path, monkeypatch):
    import hashlib

    data = {"von_mises.zip": b"a sheet", "yld2000.zip": b"three sheets"}
    sums = {n: (len(d), hashlib.md5(d).hexdigest()) for n, d in data.items()}
    monkeypatch.setattr(notched_sheets, "ARCHIVES", sums)
    asked = []

    def request(url, timeout):
        asked.append(url)
        return io.BytesIO(data[url.split("/")[-2]])

    monkeypatch.setattr(notched_sheets, "request", request)
    paths = notched_sheets.fetch(tmp_path)
    assert [p.read_bytes() for p in paths.values()] == list(data.values())
    notched_sheets.fetch(tmp_path)
    assert len(asked) == 2
    data["yld2000.zip"] = b"another file"
    (tmp_path / "yld2000.zip").unlink()
    with pytest.raises(OSError, match="MD5"):
        notched_sheets.fetch(tmp_path)


def _data(name):
    folder = os.environ.get(name, "")
    return pytest.mark.skipif(
        not os.path.isdir(folder), reason=f"{name}: the folder of the files of the record"
    )


@pytest.mark.slow
@_data("MORPHOGEN_NOTCHED_SHEETS")
def test_the_laws_of_the_notched_sheets():
    """The errors recorded, on the files of the record."""
    folder = os.environ["MORPHOGEN_NOTCHED_SHEETS"]
    truth = notched_sheets.truth("von_mises")
    for fields in ("uniform", "sensitivity"):
        fit = notched_sheets.identified(folder, "von_mises", fields=fields)
        recorded = notched_sheets.IDENTIFIED["von_mises/noisy", fields]
        assert law_error(fit.law, truth, 0.18) == pytest.approx(recorded, abs=2e-4)
    fit = notched_sheets.identified(folder, "yld2000")
    ours, exact = fit.law.profile(), notched_sheets.truth("yld2000").profile()
    np.testing.assert_allclose(ours["stress"], exact["stress"], rtol=0.004)
    assert ours["stress_b"] == pytest.approx(exact["stress_b"], rel=0.006)
    np.testing.assert_allclose(ours["r"], exact["r"], atol=0.1)


@pytest.mark.slow
@_data("MORPHOGEN_POLYURETHANE")
def test_the_law_of_the_t_shaped_specimen():
    """Yeoh's law from the fields of the T-shaped specimen, read in tension beside the
    dumb-bells of the same adhesive, which it was not fitted to."""
    pytest.importorskip("h5py")
    test = polyurethane_field_test(os.environ["MORPHOGEN_POLYURETHANE"])
    fit = identify_fields(HyperelasticSheet({"c10": 2.0, "c20": 0.01, "c30": 0.01}), test)
    np.testing.assert_allclose(fit.values, [3.63, -4.95, 4.20], atol=0.02)
    for strain in (0.02, 0.05, 0.1, 0.2, 0.3):
        bells = [np.interp(strain, c.strain, c.nominal) for c in polyurethane_curves()
                 if c.break_strain >= strain]  # fmt: skip
        assert float(fit.law.tension(1.0 + strain)) == pytest.approx(np.mean(bells), rel=0.12)
