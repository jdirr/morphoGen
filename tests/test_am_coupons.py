"""Coupons of FatigueData-AM2022 (:mod:`morphogen.validation.am_coupons`): the workbook read
from a small file of its form (the columns by their heads, the two rows of heads of the
parameters, the steps of the processing, a load ratio given as a range, a material named by a
number, a dataset of another kind); the stresses of a test from its amplitude; the selection
by material, process, surface, pressing, loading, ratio, notch and environment, the
architectured datasets left out; the S–N curves of synthetic coupons found again per study and
pooled; the record fetched and checked by its sum."""

from __future__ import annotations

import hashlib
import io
import math

import numpy as np
import pytest

from morphogen.validation import am_coupons as ac
from test_alsi_foam import _xlsx

GROUPS = [None, "metadata", None, None, None, None, None, None, None, "fatigue", None,
          "materials", "AM"] + [None] * 17 + ["processing", "testing"] + [None] * 9 + [
          None, None, "static mechanical properties", None, None, None, "rating score"]  # fmt: skip
HEADS = [
    "dataset id", "title", "authors", "source of the publication", "year of publication",
    "institution", "country and region", "funding agency", "DOI", "types of fatigue data",
    "method of extraction", "name of the material", "types of AM", "AM machine",
    "power \n(W)", "scan speed \n(mm/s)", "hatch space \n(μm)", "layer thickness \n(μm)",
    "preheat temperature \n(°C)", "direciton of specimen \n(°)", "AM environment",
    "scan pattern", "layer scan rotation \n(°)", "voltage \n(V)", "current \n(A)",
    "speed function", "powder feed rate \n(g/s)", "wire feed rate \n(mm/s)",
    "types of feedstock", "size of feedstock \n(μm)", "processing sequence and parameters",
    "types of fatigue tests", "fatigue temperature \n(°C)", "fatigue environment",
    "load ratio", "frequency \n(Hz)", "fatigue machine", "fatigue standard", "load control",
    "specimens description", "critical cross-section size of specimens\n(mm)",
    "stress concentration factor of specimens", "Young's modulus \n(GPa)",
    "yield strength \n(MPa)", "ultimate tensile strength \n(MPa)", "elongation \n(%)",
    "rating score",
]  # fmt: skip
AS_BUILT = "HT 850 C, 2 hour; SURF as-built"


def _dataset(number, doi="10.1/a", material="Ti-6Al-4V", process="L-PBF",
             processing=AS_BUILT, loading="uniaxial", ratio=0.1, kt=1.0, temperature=25.0,
             environment="air", kind="sn", direction=90.0):  # fmt: skip
    row = [None] * len(HEADS)
    values = {
        "dataset id": float(number), "title": f"Study {doi}", "year of publication": 2021.0,
        "DOI": doi, "types of fatigue data": kind, "name of the material": material,
        "types of AM": process, "direciton of specimen \n(°)": direction,
        "processing sequence and parameters": processing, "types of fatigue tests": loading,
        "fatigue temperature \n(°C)": temperature, "fatigue environment": environment,
        "load ratio": ratio, "load control": "force",
        "specimens description": "circular cross-section; with drawing",
        "stress concentration factor of specimens": kt,
    }  # fmt: skip
    for head, value in values.items():
        row[HEADS.index(head)] = value
    return row


#: The datasets of the small workbook: the selection by default keeps 1, 7 and 12
DATASETS = [
    _dataset(1),
    _dataset(2, processing="HT 850 C, 2 hour; SURF machine"),
    _dataset(3, processing="HIP 920 C, 2 hour, 1000 bar; SURF as-built"),
    _dataset(4, ratio=-1.0),
    _dataset(5, kt=2.5),
    _dataset(6, loading="rotating bending fatigue"),
    _dataset(7, loading="uniaxial; resonance", doi="10.1/b", processing="NHT; SURF as-built"),
    _dataset(8, ratio="0, 0.1"),
    _dataset(9, material=304.0, process="P-DED"),
    _dataset(10, doi="10.1016/j.addma.2021.101916"),  # the scaffolds of EXCLUDED
    _dataset(11, kind="en"),
    _dataset(12, doi="10.1/b", processing="SURF as-built", direction=None),
    _dataset(13, processing="HT 800 C, 2 hour"),  # no step of the surface
    _dataset(14, processing="SURF as-built; SURF polish"),
    _dataset(15, temperature=400.0),
    _dataset(16, process="L-PBF + HIP", processing="SURF as-built"),
]


def _workbook(points=None) -> bytes:
    """A workbook of the record's form: two tests per dataset of S–N data by default."""
    sn = [["dataset id", "life\nN (cycle)", "stress amplitude\nσa (MPa)", "runout"]]
    if points is None:
        pairs = ((1.0e5, 135.0, 0.0), (1.0e7, 90.0, 1.0))
        kind = HEADS.index("types of fatigue data")
        points = [(row[0], *pair) for row in DATASETS if row[kind] == "sn" for pair in pairs]
    sn += [list(point) for point in points]
    return _xlsx({
        "S-N": sn,
        "e-N": [["dataset id", "life\nN (cycle)", "strain amplitude\nεa (mm/mm)", "runout"],
                [11.0, 1.0e4, 0.004, 0.0]],
        "parameter": [GROUPS, HEADS, *DATASETS],
    })  # fmt: skip


def _record(tmp_path, points=None):
    path = tmp_path / "FatigueData-AM2022.xlsx"
    path.write_bytes(_workbook(points))
    return path


def test_the_workbook_read(tmp_path):
    path = _record(tmp_path)
    found = ac.tests(path)
    assert list(map(repr, found)) == list(map(repr, ac.tests(tmp_path)))  # its folder
    assert len(found) == 2 * 15 and {t.dataset for t in found} == set(range(1, 17)) - {11}
    first, run_out = found[0], found[1]
    assert (first.dataset, first.study, first.cycles, first.amplitude) == (1, "10.1/a", 1e5, 135)
    assert not first.runout and run_out.runout
    assert first.ratio == 0.1 and first.maximum == pytest.approx(300.0)
    assert first.mean == pytest.approx(135.0 * 1.1 / 0.9)
    assert first.processing == (("HT", "850 C, 2 hour"), ("SURF", "as-built"))
    assert first.surface == ("as-built",) and not first.hip
    assert (first.material, first.process, first.loading) == ("Ti-6Al-4V", "L-PBF", "uniaxial")
    assert (first.kt, first.temperature, first.environment) == (1.0, 25.0, "air")
    assert first.direction == 90.0 and first.year == 2021 and first.title == "Study 10.1/a"
    by = {}
    for test in found:
        by.setdefault(test.dataset, test)  # the first test of each dataset
    assert by[3].hip and by[16].hip and by[13].surface == ()
    assert math.isnan(by[8].ratio) and math.isnan(by[8].maximum)  # a range of ratios
    assert by[4].maximum == pytest.approx(135.0) and by[4].mean == 0.0
    assert by[9].material == "304" and math.isnan(by[12].direction)


def test_the_workbook_checked(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch"):
        ac.tests(tmp_path)
    path = _record(tmp_path, points=[(11.0, 1.0e5, 100.0, 0.0)])
    with pytest.raises(ValueError, match="en data"):
        ac.tests(path)
    path = _record(tmp_path, points=[(99.0, 1.0e5, 100.0, 0.0)])
    with pytest.raises(KeyError, match="no dataset"):
        ac.tests(path)
    path.write_bytes(_xlsx({"S-N": [["dataset id"]], "parameter": [["id"]]}))
    with pytest.raises(KeyError, match="dataset id"):
        ac.tests(path)


def test_the_selection(tmp_path):
    found = ac.tests(_record(tmp_path))
    assert {t.dataset for t in ac.select(found)} == {1, 7, 12}
    assert {t.dataset for t in ac.select(found, exclude={})} == {1, 7, 10, 12}
    assert ac.excluded(next(t for t in found if t.dataset == 10)).startswith("gyroid")
    assert ac.excluded(found[0]) == ""
    assert {t.dataset for t in ac.select(found, ratio=-1.0)} == {4}
    assert {t.dataset for t in ac.select(found, surface=None)} == {1, 2, 7, 12, 13, 14}
    assert {t.dataset for t in ac.select(found, hip=True)} == {3}
    assert {t.dataset for t in ac.select(found, plain=False)} == {1, 5, 7, 12}
    assert {t.dataset for t in ac.select(found, ambient=False)} == {1, 7, 12, 15}
    assert {t.dataset for t in ac.select(found, loadings=None)} == {1, 6, 7, 12}
    assert {t.dataset for t in ac.select(found, loadings=("uniaxial",))} == {1, 12}
    assert {t.dataset for t in ac.select(found, loadings="uniaxial")} == {1, 12}
    assert {t.dataset for t in ac.select(found, process=None, hip=None)} == {1, 3, 7, 12, 16}
    assert {t.dataset for t in ac.select(found, material="304", process="P-DED")} == {9}
    # a table of its own in place of EXCLUDED
    assert {t.dataset for t in ac.select(found, exclude={("10.1/b", None): "no"})} == {1, 10}
    assert {t.dataset for t in ac.select(found, exclude={("10.1/b", 7): "no"})} == {1, 10, 12}


def _coupons(study: str, strength: float, count: int, rng) -> list[ac.Test]:
    """Coupons at R = 0.1 of a Basquin curve of slope 5 through ``strength`` (the largest
    stress) at 10⁶ cycles, scattered by 0.15 decade, stopped at 5 × 10⁶ cycles: the lowest
    stresses run out."""
    out = []
    for stress in np.linspace(1.6, 0.7, count) * strength:
        life = 1e6 * (strength / stress) ** 5 * 10.0 ** (0.15 * rng.standard_normal())
        out.append(ac.Test(dataset=1, study=study, cycles=min(life, 5e6),
                           amplitude=0.45 * stress, runout=life > 5e6, ratio=0.1))  # fmt: skip
    return out


def test_the_strengths_of_synthetic_coupons():
    rng = np.random.default_rng(3)
    strong, weak = _coupons("10.1/b", 300.0, 24, rng), _coupons("10.1/a", 200.0, 24, rng)
    rows = ac.strengths(strong + weak + _coupons("10.1/c", 250.0, 2, rng), draws=1000)
    assert [row.group for row in rows] == ["10.1/a", "10.1/b", "10.1/c", "pooled"]
    a, b, c, pooled = rows
    assert a.tests == b.tests == 24 and pooled.tests == 50 and a.cycles == 1e6
    assert a.runouts == sum(t.runout for t in weak) > 0
    assert a.median == pytest.approx(200.0, rel=0.05) and b.median == pytest.approx(300.0, rel=0.05)
    for row in (a, b):
        assert row.slope == pytest.approx(5.0, rel=0.2)
        assert row.scatter == pytest.approx(0.15, rel=0.4)
    assert a.characteristic < 0.95 * a.median and a.longest == pytest.approx(5e6)
    assert math.isnan(c.median) and "three tests" in c.reason and c.fit is None
    assert math.isnan(c.outlasting(100.0))
    assert a.median < pooled.median < b.median and pooled.scatter > a.scatter
    assert pooled.outlasting(pooled.median) == pytest.approx(0.5, abs=1e-6)
    assert pooled.outlasting(0.8 * pooled.median) > 0.5 > pooled.outlasting(1.2 * pooled.median)
    amplitude = ac.fit(strong, stress="amplitude", draws=1000)
    assert amplitude.strength(1e6) == pytest.approx(0.45 * b.median, rel=0.03)
    with pytest.raises(ValueError, match="maximum"):
        ac.fit(strong, stress="range")


def test_the_record_fetched_and_checked(monkeypatch, tmp_path):
    served = {}

    def urlopen(request, timeout):
        assert request.get_header("User-agent") == ac.USER_AGENT
        return io.BytesIO(served[request.full_url])

    monkeypatch.setattr(ac.urllib.request, "urlopen", urlopen)
    book = _workbook()
    digest = hashlib.md5(book, usedforsecurity=False).hexdigest()
    monkeypatch.setitem(ac.FILES, "FatigueData-AM2022.xlsx", (41023484, len(book), digest))
    served[ac.URL.format(41023484)] = book
    path = ac.fetch(tmp_path / "record")
    assert path.read_bytes() == book and len(ac.tests(path)) == 30
    served[ac.URL.format(41023484)] = b"another file"
    assert ac.fetch(tmp_path / "record").read_bytes() == book  # kept, not fetched again
    path.unlink()
    with pytest.raises(OSError, match="MD5"):
        ac.fetch(tmp_path / "record")
    assert not any((tmp_path / "record").iterdir())  # nothing left behind
