"""Multiaxial fatigue tests of open records (:mod:`morphogen.validation.multiaxial_fatigue`):
the workbooks of COST CA23109, the archive of Chen et al. (2024) and the workbook of
Karolczuk & Kurek (2025) read from small files of their forms (the columns by their heads,
the fills of the spreadsheet, the rows moved to their workbook, the series left out, a
byte-order mark, a path missing and a name a digit short, the load paths and the tests
without a crack); the cycle of a test over the common period of its sinusoids, its kind;
the error indices of the criteria at the fatigue limit, nought for the criterion a series
was built on; the lives predicted on S–N curves fitted to the series' own tests, those of
the criterion they were built on found again, each criterion judging the tests but those of
its own two curves; the records fetched and checked by their sums, from a second host where
the first refuses the file."""

from __future__ import annotations

import hashlib
import io
import math
import urllib.error
import zipfile

import numpy as np
import pytest

from morphogen.homogenization.fatigue import Crossland, FiniteLife
from morphogen.homogenization.sn_curves import SNCurve
from morphogen.validation import multiaxial_fatigue as mf
from test_alsi_foam import _xlsx

HEADS = [
    "Authors", "Article year", "Article DOI / Reference", "Specimen name",
    "Number of cycles to failure", "Run out (Yes/No)", "Failure type", "Geometry picture",
    "Geometry type", "Notched", "A (mm)", "B (mm)", "Hole diameter (mm)", "Diameter (mm)",
    "Area (mm^2)", "Bending moment of inertia (mm^4)", "Torsional moment of inertia (mm^4)",
    "Phase RADIAL load (°)", "Phase AXIAL load (°)", "Phase TORSIONAL load (°)",
    "Freq RADIAL load [Hz]", "Freq AXIAL load[Hz]", "Freq TORSIONAL load [Hz]",
    "Load ratio (RADIAL)", "Load ratio (AXIAL)", "Load ratio (TORSIONAL)",
    "Mean RADIAL stress  (MPa)", "Amplitude RADIAL stress  (MPa)", "Mean AXIAL stress  (MPa)",
    "Amplitude AXIAL stress  (MPa)", "derived from (AXIAL/BENDING) load",
    "Mean SHEAR stress  (MPa)", "Amplitude SHEAR stress  (MPa)",
]  # fmt: skip
SUMMARY = ["Article DOI / Reference", "Authors", "Article year", "Material name",
           "Young's modulus (MPa)", "Poisson's ratio (-)", "Tensile strength (MPa)",
           "Yield strength (MPa)", "Tensile fatigue limit (MPa)",
           "Torsional fatigue limit (MPa)", "Number of Cycles (cycles)", "Stress ratio R",
           "K"]  # fmt: skip


def _row(reference, specimen, cycles, runout=True, *, axial=(0.0, 0.0), shear=(0.0, 0.0),
         hoop=(0.0, 0.0), phases=(0.0, 0.0, 0.0), freqs=(20.0, 20.0, 20.0), notched="No",
         derived="AXIAL"):  # fmt: skip
    """A row of the sheet Dataset: the means and amplitudes of the axial, shear and hoop
    stresses, the phases and frequencies of the hoop, axial and shear sinusoids."""
    row = [None] * len(HEADS)
    values = {
        "Authors": "Someone", "Article year": 1990.0, "Article DOI / Reference": reference,
        "Specimen name": specimen, "Number of cycles to failure": float(cycles),
        "Run out (Yes/No)": "Yes" if runout else "No", "Notched": notched,
        "Phase RADIAL load (°)": phases[0], "Phase AXIAL load (°)": phases[1],
        "Phase TORSIONAL load (°)": phases[2], "Freq RADIAL load [Hz]": freqs[0],
        "Freq AXIAL load[Hz]": freqs[1], "Freq TORSIONAL load [Hz]": freqs[2],
        "Mean RADIAL stress  (MPa)": hoop[0], "Amplitude RADIAL stress  (MPa)": hoop[1],
        "Mean AXIAL stress  (MPa)": axial[0], "Amplitude AXIAL stress  (MPa)": axial[1],
        "derived from (AXIAL/BENDING) load": derived,
        "Mean SHEAR stress  (MPa)": shear[0], "Amplitude SHEAR stress  (MPa)": shear[1],
    }  # fmt: skip
    for key, value in values.items():
        row[HEADS.index(key)] = value
    return row


def _write(folder, books: dict[str, tuple[list, list]]):
    """The twelve workbooks of the record in ``folder``: those of ``books`` (their rows of
    Summary and Dataset), the others empty."""
    for name in mf.COST_FILES:
        summary, rows = books.get(name, ([], []))
        data = _xlsx({"Summary": [SUMMARY, *summary], "Dataset": [HEADS, *rows]})
        (folder / name).write_bytes(data)


def _limits_series(reference, f, t, k=1.0):
    """A series of tests at Crossland's limit of ``f`` and ``t``: the two that calibrate it,
    in-phase combinations of ratio ``k`` and one a quarter of a cycle apart."""
    law = Crossland.from_limits(f, t)
    rows = [_row(reference, "SPECIMEN_1", 1e6, axial=(0.0, f)),
            _row(reference, "SPECIMEN_1", 1e6 + 1, shear=(0.0, t))]  # fmt: skip
    for ratio in (0.5, k, 2.0):  # σ_a = ratio τ_a, in phase: sqrt(J2)_a + α σ_a / 3 = t
        tau = t / (math.sqrt(ratio**2 / 3 + 1) + law.alpha * ratio / 3)
        rows.append(_row(reference, "SPECIMEN_1", 1e6 + 2, axial=(0.0, ratio * tau),
                         shear=(0.0, tau)))  # fmt: skip
    # a quarter of a cycle apart: sqrt(J2)_a = max(σ_a / sqrt(3), τ_a)
    tau = t / (1 + law.alpha * 1.2 / 3)
    rows.append(_row(reference, "SPECIMEN_1", 1e6, axial=(0.0, 1.2 * tau), shear=(0.0, tau),
                     phases=(0.0, 0.0, 90.0)))  # fmt: skip
    return rows


def test_cost_workbooks_read(tmp_path):
    rows = _limits_series("10.1/a", 400.0, 260.0)
    rows.append(_row("10.1/a", "Notch_1", 2e5, runout=False, axial=(50.0, 300.0),
                     notched="Yes", derived="BENDING", freqs=(20.0, 20.0, 30.0),
                     shear=(0.0, 100.0)))  # fmt: skip
    # the CX18 tests at the end of a series of 30NCD16, two of them in CX18's workbook too
    ncd = _limits_series("10.1016/0142-1123(92)90087-S", 710.0, 450.0)
    cx = _limits_series("10.1016/0142-1123(92)90087-S", 310.0, 179.0)
    tail = [*cx[:2], _row("10.1016/0142-1123(92)90087-S", "SPECIMEN_1", 1e6,
                          axial=(0.0, 230.0), shear=(0.0, 133.0))]  # fmt: skip
    _write(tmp_path, {
        "Ti6Al4V.xlsx": ([["10.1/a", "Someone", 1990.0, "Ti", 1.1e5, 0.3, 1e3, 9e2, 400.0,
                           260.0, 1e6, -1.0, None]], rows),
        "30NCD16.xlsx": ([], ncd + [ncd[0]] * 4 + tail),
        "CX18.xlsx": ([], cx),
    })  # fmt: skip
    tests = mf.cost_tests(tmp_path)
    ti = [t for t in tests if t.material == "Ti6Al4V"]
    assert len(ti) == 7 and {t.family for t in ti} == {"SPECIMEN", "Notch"}
    # the fills of the spreadsheet: one life for a specimen of a source
    assert {t.cycles for t in ti if t.family == "SPECIMEN"} == {1e6}
    notched = ti[-1]
    assert notched.notched and notched.bending and not notched.runout
    assert notched.axial == mf.Wave(50.0, 300.0, 0.0, 20.0)
    assert notched.shear.frequency == 30.0 and notched.blocks == 2
    # the rows of 30NCD16 from the eleventh on are CX18's, once
    ncd16 = [t for t in tests if t.material == "30NCD16"]
    cx18 = [t for t in tests if t.material == "CX18"]
    assert len(ncd16) == 10 and len(cx18) == len(cx) + 1
    assert mf.cost_summaries(tmp_path) == [{
        "material": "Ti6Al4V", "reference": "10.1/a", "authors": "Someone", "tension": 400.0,
        "torsion": 260.0, "cycles": 1e6}]  # fmt: skip
    with pytest.raises(FileNotFoundError, match="fetch the record"):
        mf.cost_tests(tmp_path / "nowhere")


def test_cycles_of_waves():
    in_phase = mf.Test("cost", "m", "r", "f", "s", 1e5, axial=mf.Wave(0.0, 200.0),
                       shear=mf.Wave(0.0, 100.0))  # fmt: skip
    history = in_phase.history(36)
    assert history.shape == (37, 6) and in_phase.blocks == 1
    assert history[:, 0].max() == pytest.approx(200.0, rel=1e-3)
    assert in_phase.proportional and in_phase.kind == "proportional"
    apart = mf.Test("cost", "m", "r", "f", "s", 1e5, axial=mf.Wave(0.0, 200.0),
                    shear=mf.Wave(0.0, 100.0, 90.0))  # fmt: skip
    assert not apart.proportional and apart.kind == "non-proportional"
    # the common period of sinusoids of 20 and 30 Hz: two cycles of the slowest
    async_ = mf.Test("cost", "m", "r", "f", "s", 1e5, axial=mf.Wave(0.0, 200.0, 0.0, 20.0),
                     shear=mf.Wave(0.0, 100.0, 0.0, 30.0))  # fmt: skip
    assert async_.blocks == 2
    history = async_.history(24)
    assert history.shape[0] == 24 * 3 + 1
    np.testing.assert_allclose(history[0], history[-1], atol=1e-9)
    mean = mf.Test("cost", "m", "r", "f", "s", 1e5, axial=mf.Wave(100.0, 200.0))
    assert mean.kind == "mean stress" and mean.uniaxial and not mean.fully_reversed()
    torsion = mf.Test("cost", "m", "r", "f", "s", 1e5, shear=mf.Wave(0.0, 100.0))
    assert torsion.kind == "torsion" and torsion.torsional
    static = mf.Test("cost", "m", "r", "f", "s", 1e5, axial=mf.Wave(100.0, 0.0))
    np.testing.assert_allclose(static.history()[:, 0], 100.0)


def test_errors_at_the_fatigue_limit(tmp_path):
    rows = _limits_series("10.1/a", 400.0, 260.0)
    excluded = [_row("Gough HJ.", "SPECIMEN_7", 1e7, axial=(0.0, 300.0))]
    _write(tmp_path, {"34Cr4.xlsx": ([], rows), "GGG60.xlsx": ([], excluded)})
    tests = mf.cost_tests(tmp_path)
    series = mf.limit_series(tests)
    assert len(series) == 1  # GGG60's Gough is left out
    found = series[0]
    assert (found.bending, found.torsion, found.repeated) == (400.0, 260.0, None)
    assert len(found.calibration) == 2 and found.cycles == 1e6
    errors = mf.limit_errors(tests, steps=144)
    crossland = [r for r in errors if r["criterion"] == "crossland"]
    assert len(crossland) == 4
    assert max(abs(r["index"]) for r in crossland) < 2e-3  # the series' own criterion
    assert {r["kind"] for r in crossland} == {"proportional", "non-proportional"}
    sines = [r for r in errors if r["criterion"] == "sines"]
    assert all(math.isnan(r["index"]) and "repeated" in r["reason"] for r in sines)
    table = mf.summary(errors)
    entry = next(e for e in table if e["criterion"] == "crossland" and e["proportional"])
    assert entry["count"] == 3 and abs(entry["mean"]) < 2e-3
    assert not any(e["criterion"] == "sines" for e in table)
    # without its own tension and torsion, a series takes the summary of its publication
    _write(tmp_path, {"34Cr4.xlsx": ([["10.1/a", "Someone", 1990.0, "34Cr4", 2e5, 0.3,
                                       8e2, 6e2, 400.0, 260.0, 1e6, -1.0, None]],
                                     rows[2:])})  # fmt: skip
    tests = mf.cost_tests(tmp_path)
    assert mf.limit_series(tests) == []
    summaries = mf.cost_summaries(tmp_path)
    errors = mf.limit_errors(tests, summaries=summaries, steps=144)
    crossland = [r for r in errors if r["criterion"] == "crossland"]
    assert len(crossland) == 4 and all(r["summary"] for r in crossland)
    assert max(abs(r["index"]) for r in crossland) < 2e-3


def _chen_archive(path, tests: dict[str, tuple[np.ndarray, float]], missing=(), short=()):
    """An archive of the form of Chen et al. (2024): its table of the tests under stress
    control (the properties of 7075-T651) and their paths, one with a byte-order mark;
    ``missing`` names in the table without a path, ``short`` names a digit short."""
    folder = "A Deep Learning Dataset for Metal Multiaxial Fatigue Life Prediction/"
    lines = ["load,E(Gpa),TS(Mpa),ss(Mpa),m,,Nf(label)"]
    with zipfile.ZipFile(path, "w") as archive:
        for k, (name, (sampled, cycles)) in enumerate(tests.items()):
            lines.append(f"{name}.csv,72,560,504,0.306,,{math.log10(cycles)}")
            text = "\n".join(f"{a:.10f} ,{b:.10f} ,,,,,," for a, b in sampled).encode()
            stored = name + ("1" if name in short else "") + ".csv"
            archive.writestr(f"{folder}All data_Stress/{stored}",
                             (b"\xef\xbb\xbf" if k == 0 else b"") + text)  # fmt: skip
        lines += [f"{name}.csv,72,560,504,0.306,,4.0" for name in missing]
        archive.writestr(f"{folder}data_all_stress-controlled.csv", "\n".join(lines))
        archive.writestr(f"{folder}data_all_strain-controlled.csv", lines[0])


def _sine(axial, shear, phase=0.0, mean=(0.0, 0.0), steps=240):
    angle = np.linspace(0.0, 2 * np.pi, steps + 1)
    return np.column_stack([mean[0] + axial * np.sin(angle),
                            mean[1] + shear * np.sin(angle + np.radians(phase))])  # fmt: skip


def test_chen_archive_and_lives_found_again(tmp_path):
    bending, torsion = SNCurve(300.0, 9.0, 1e5), SNCurve(190.0, 9.0, 1e5)
    law = FiniteLife("crossland", bending=bending, torsion=torsion)
    rng = np.random.default_rng(0)
    tests = {}
    for k, stress in enumerate((260.0, 300.0, 340.0, 380.0)):
        scatter = 10.0 ** (0.002 * rng.standard_normal(2))
        tests[f"7075-T651-1-{k}"] = (_sine(stress, 0.0), bending.life(stress) * scatter[0])
        shear = 0.63 * stress
        tests[f"7075-T651-2-{k}"] = (_sine(0.0, shear), torsion.life(shear) * scatter[1])
    for k, (axial, shear, phase) in enumerate([(200.0, 120.0, 0.0), (230.0, 140.0, 90.0)]):
        sampled = _sine(axial, shear, phase)
        history = np.zeros((sampled.shape[0], 6))
        history[:, 0], history[:, 5] = sampled[:, 0], sampled[:, 1]
        tests[f"7075-T651-3-{k}"] = (sampled, float(law.life(history)))
    _chen_archive(tmp_path / mf.CHEN_ARCHIVE, tests, missing=["7075-T651-9-1"],
                  short=["7075-T651-3-1"])  # fmt: skip
    found = mf.chen_tests(tmp_path)
    assert len(found) == len(tests) and {t.material for t in found} == {"7075-T651"}
    assert found[0].properties == {"young": 72.0, "tensile": 560.0, "yield": 504.0,
                                   "poisson": 0.306}  # fmt: skip
    assert found[0].path.shape == (241, 2) and found[0].uniaxial
    with pytest.raises(ValueError, match="control"):
        mf.chen_tests(tmp_path, "load")
    rows = mf.life_ratios(found, criteria=("crossland", "findley"), draws=400)
    crossland = [r for r in rows if r["criterion"] == "crossland"]
    assert len(crossland) == 2
    for row in crossland:
        assert row["ratio"] == pytest.approx(1.0, rel=0.05)
    assert {r["kind"] for r in crossland} == {"proportional", "non-proportional"}
    table = mf.summary(rows, key="ratio", by=("criterion",))
    assert next(e for e in table if e["criterion"] == "crossland")["within_2"] == 1.0


KAROLCZUK_HEADS = ["Label", "phase shift", "Sig_a, MPa", "Sig_m, MPa", "R_sig", "Tau_a, MPa",
                   "Tau_m, MPa", "R_tau", "Nexp, cycles", "Crack?", "Load path"]  # fmt: skip


def _karolczuk_row(path, label, cycles, *, axial=(0.0, 0.0), shear=(0.0, 0.0), phase=0.0,
                   crack=1.0):  # fmt: skip
    """A row of the workbook of Karolczuk & Kurek: the amplitude and the mean of the axial
    and of the shear stress (MPa), each with its ratio (``-`` where the stress is absent),
    the phase of the shear stress, the life and whether the test found a crack."""

    def ratio(amplitude, mean):
        return (mean - amplitude) / (mean + amplitude) if amplitude else "-"

    return [float(label), phase, *axial, ratio(*axial), *shear, ratio(*shear), float(cycles),
            crack, float(path)]  # fmt: skip


def test_karolczuk_record_and_lives_found_again(tmp_path):
    bending, torsion = SNCurve(450.0, 7.0, 1e5), SNCurve(300.0, 8.0, 1e5)
    law = FiniteLife("crossland", bending=bending, torsion=torsion)
    rng = np.random.default_rng(2)
    rows, labels = [], {}

    def add(path, cycles, **stresses):
        labels[path] = labels.get(path, 0) + 1
        rows.append(_karolczuk_row(path, labels[path], cycles, **stresses))

    for stress in (350.0, 450.0, 550.0, 700.0):  # the two curves, with a small scatter
        add(1, bending.life(stress) * 10.0 ** (0.002 * rng.standard_normal()),
            axial=(stress, 0.0))  # fmt: skip
    for stress in (230.0, 300.0, 370.0, 450.0):
        add(2, torsion.life(stress) * 10.0 ** (0.002 * rng.standard_normal()),
            shear=(stress, 0.0))  # fmt: skip
    # repeated tensions, in phase and apart, fully reversed and with means: Crossland's lives
    loads = [(7, (a, a), (0.0, 0.0), 0.0) for a in (250.0, 300.0, 350.0)]
    loads += [(path, (a, mean * a), (a, mean * a), phase) for a in (220.0, 280.0)
              for path, mean, phase in ((3, 0.0, 0.0), (5, 0.0, 90.0), (16, 1 / 3, 0.0),
                                        (22, 1 / 3, 90.0))]  # fmt: skip
    for path, axial, shear, phase in loads:
        test = mf.Test("karolczuk", "m", "r", "f", "s", 1.0, axial=mf.Wave(axial[1], axial[0]),
                       shear=mf.Wave(shear[1], shear[0], phase))  # fmt: skip
        add(path, float(law.life(test.history())), axial=axial, shear=shear, phase=phase)
    add(9, 1e7, shear=(200.0, 200.0), crack=0.0)  # a torsion from zero that ran out
    (tmp_path / mf.KAROLCZUK_FILE).write_bytes(_xlsx({"Sheet1": [KAROLCZUK_HEADS, *rows]}))
    tests = mf.karolczuk_tests(tmp_path)
    assert len(tests) == len(rows) == 20
    first = tests[0]
    assert (first.source, first.material, first.reference) == (
        "karolczuk", mf.KAROLCZUK_MATERIAL, mf.KAROLCZUK_PAPER)  # fmt: skip
    assert (first.family, first.specimen) == ("path 1", "1-1")
    assert first.axial == mf.Wave(0.0, 350.0) and first.shear == mf.Wave()
    assert {t.family: t.kind for t in tests} == {
        "path 1": "uniaxial", "path 2": "torsion", "path 7": "mean stress",
        "path 3": "proportional", "path 5": "non-proportional", "path 16": "proportional",
        "path 22": "non-proportional", "path 9": "mean stress"}  # fmt: skip
    apart = next(t for t in tests if t.family == "path 22")
    assert apart.shear.phase == 90.0 and apart.axial.mean == pytest.approx(220.0 / 3)
    assert [t.runout for t in tests] == [False] * 19 + [True]
    with pytest.raises(FileNotFoundError, match="fetch the record"):
        mf.karolczuk_tests(tmp_path / "nowhere")
    found = mf.life_ratios(tests, criteria=("crossland", "sines"), draws=400)
    # each criterion judges the tests but those of its two curves
    crossland = [r for r in found if r["criterion"] == "crossland"]
    assert {r["family"] for r in crossland} == {"path 3", "path 5", "path 7", "path 9",
                                                "path 16", "path 22"}  # fmt: skip
    assert {r["family"] for r in found if r["criterion"] == "sines"} == {
        "path 1", "path 3", "path 5", "path 9", "path 16", "path 22"}  # fmt: skip
    for row in crossland:
        if not row["runout"]:
            assert row["ratio"] == pytest.approx(1.0, rel=0.05)
    table = mf.summary(found, key="ratio", by=("criterion", "kind"))
    entry = next(e for e in table if (e["criterion"], e["kind"]) == ("crossland", "mean stress"))
    assert entry["count"] == 3 and entry["within_2"] == 1.0  # the run-out left out


def test_a_repository_offline_for_maintenance(monkeypatch, tmp_path):
    """Its page, sent with the status 200 in place of the file, is a server that cannot be
    reached; any other page is still not the file of the record."""
    sent = []
    monkeypatch.setattr(mf.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(sent[-1]))

    def fetch():
        return mf._download("https://host/book", tmp_path / "book.xlsx", 6, "0" * 32, 1.0)

    sent.append(b"\n<!DOCTYPE html>\n<html><h1>Maintenance</h1>Please come back later.</html>")
    with pytest.raises(ConnectionError, match=r"book\.xlsx: .* offline for maintenance"):
        fetch()
    for other in (b"<html><h1>This file has moved</h1></html>", b"maintenance.csv"):
        sent.append(other)
        with pytest.raises(OSError, match="MD5 sum") as error:
            fetch()
        assert not isinstance(error.value, ConnectionError)
    assert not list(tmp_path.iterdir())


def test_karolczuk_fetched_from_its_hosts(monkeypatch, tmp_path):
    book, served = b"a workbook", {}

    def urlopen(request, timeout):
        assert request.get_header("User-agent") == mf.USER_AGENT
        reply = served[request.full_url]
        if isinstance(reply, int):
            raise urllib.error.HTTPError(request.full_url, reply, "Forbidden", None, None)
        return io.BytesIO(reply)

    monkeypatch.setattr(mf.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(mf, "KAROLCZUK_URLS", ("https://first/book", "https://copy/book"))
    monkeypatch.setattr(mf, "KAROLCZUK_SIZE", len(book))
    monkeypatch.setattr(mf, "KAROLCZUK_SHA256", hashlib.sha256(book).hexdigest())
    served.update({"https://first/book": 403, "https://copy/book": book})  # a challenge
    path = mf.fetch_karolczuk(tmp_path)
    assert path == tmp_path / mf.KAROLCZUK_FILE and path.read_bytes() == book
    served["https://copy/book"] = b"another one"
    assert mf.fetch_karolczuk(tmp_path).read_bytes() == book  # kept, checked by its sum
    path.unlink()
    served["https://first/book"] = b"<html>a page of the challenge</html>"
    with pytest.raises(OSError, match="served by none") as error:
        mf.fetch_karolczuk(tmp_path)
    assert "SHA-256" in str(error.value) and "403" not in str(error.value)
    served["https://first/book"] = book
    assert mf.fetch_karolczuk(tmp_path).read_bytes() == book
    assert not list(tmp_path.glob(".*.download"))


def test_records_fetched_and_checked(monkeypatch, tmp_path):
    served = {}

    def urlopen(request, timeout):
        assert request.get_header("User-agent") == mf.USER_AGENT
        return io.BytesIO(served[request.full_url])

    monkeypatch.setattr(mf.urllib.request, "urlopen", urlopen)
    book = b"a workbook"
    served[mf.COST_URL.format("S65A.xlsx")] = book
    digest = hashlib.md5(book, usedforsecurity=False).hexdigest()
    monkeypatch.setitem(mf.COST_FILES, "S65A.xlsx", (len(book), digest))
    paths = mf.fetch_cost(tmp_path, "S65A.xlsx")
    assert paths["S65A.xlsx"].read_bytes() == book
    served[mf.COST_URL.format("S65A.xlsx")] = b"another one"
    assert mf.fetch_cost(tmp_path, ["S65A.xlsx"])["S65A.xlsx"].read_bytes() == book  # kept
    paths["S65A.xlsx"].unlink()
    with pytest.raises(OSError, match="MD5"):
        mf.fetch_cost(tmp_path, "S65A.xlsx")
    with pytest.raises(ValueError, match="not a workbook"):
        mf.fetch_cost(tmp_path, "other.xlsx")
    archive = b"an archive"
    served[mf.CHEN_URL] = archive
    monkeypatch.setattr(mf, "CHEN_SIZE", len(archive))
    monkeypatch.setattr(mf, "CHEN_MD5", hashlib.md5(archive, usedforsecurity=False).hexdigest())
    assert mf.fetch_chen(tmp_path).read_bytes() == archive


def _strain_archive(path, tests: dict[str, tuple[np.ndarray, float]]):
    """An archive of the form of Chen et al. (2024) holding tests under strain control of
    one material (the properties of E355): the paths of the axial and engineering shear
    strains and the lives."""
    folder = "A Deep Learning Dataset for Metal Multiaxial Fatigue Life Prediction/"
    lines = ["load,E(Gpa),TS(Mpa),ss(Mpa),m,,Nf(label)"]
    with zipfile.ZipFile(path, "w") as archive:
        for name, (sampled, cycles) in tests.items():
            lines.append(f"{name}.csv,208.6,473,318.4,0.29,,{math.log10(cycles)}")
            text = "\n".join(f"{a:.10f} ,{b:.10f} ,,,,,," for a, b in sampled).encode()
            archive.writestr(f"{folder}All data_Strain/{name}.csv", text)
        archive.writestr(f"{folder}data_all_strain-controlled.csv", "\n".join(lines))
        archive.writestr(f"{folder}data_all_stress-controlled.csv", lines[0])


def test_strain_life_of_tests_under_strain_control(tmp_path):
    """Lives drawn from a strain–life curve: the uniaxial tests found again by Smith,
    Watson and Topper and by Brown and Miller through the material point of the cyclic
    curve (within the fit of its plasticity), the torsion curve fitted, Fatemi and Socie's
    k fitted, the multiaxial tests predicted, the tests that calibrate left out of the
    statistics, a material without uniaxial tests given its reason."""
    from morphogen.homogenization.strain_life import StrainLife, _invert

    curve = StrainLife(208.6e3, 900.0, -0.09, 0.4, -0.6, 0.29)
    tests = {}
    for k, amplitude in enumerate((0.003, 0.004, 0.006, 0.008)):
        tests[f"E355-u-{k}"] = (_sine(amplitude, 0.0, steps=96), curve.life(amplitude))
    for k, gamma in enumerate((0.005, 0.007, 0.010)):
        tests[f"E355-t-{k}"] = (_sine(0.0, gamma, steps=96),
                                float(_invert(curve.shear_terms(), gamma)))  # fmt: skip
    tests["E355-p-0"] = (_sine(0.003, 0.005, steps=96), 4000.0)
    tests["E355-n-0"] = (_sine(0.003, 0.005, 90.0, steps=96), 3000.0)
    _strain_archive(tmp_path / mf.CHEN_ARCHIVE, tests)
    found = mf.chen_tests(tmp_path, "strain")
    assert {t.material for t in found} == {"E355"} and found[0].control == "strain"
    assert not found[-2].asynchronous and found[-1].kind == "non-proportional"
    rows = mf.strain_life_ratios(found, steps=48, blocks=2)
    by = {(r["specimen"], r["criterion"]): r for r in rows}
    for k in range(4):
        for name in ("smith_watson_topper", "brown_miller"):
            row = by[(f"E355-u-{k}", name)]
            assert row["calibrated"] and row["ratio"] == pytest.approx(1.0, rel=0.15), (k, name)
    fs = by[("E355-t-0", "fatemi_socie")]
    assert fs["calibrated"] and 0.0 <= fs["k"] <= 3.0
    assert fs["ratio"] == pytest.approx(1.0, rel=0.15)
    multi = [r for r in rows if r["specimen"] in ("E355-p-0", "E355-n-0")]
    assert len(multi) == 6 and all(np.isfinite(r["ratio"]) and not r["calibrated"] for r in multi)
    table = mf.summary(rows, key="ratio", by=("criterion",))
    assert all(e["count"] == 2 for e in table if e["criterion"] == "fatemi_socie")
    # without three uniaxial tests, no curve: the reason
    few = [t for t in found if not t.specimen.startswith("E355-u-")]
    rows = mf.strain_life_ratios(few, steps=48, blocks=2)
    assert all(math.isnan(r["ratio"]) and "three" in r["reason"] for r in rows)
