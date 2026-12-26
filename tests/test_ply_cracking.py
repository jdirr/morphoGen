"""The cracked cross-ply laminates of TU Delft and of NASA
(:mod:`morphogen.validation.ply_cracking`): the workbooks read, and the stiffness and the growth
of the cracks computed against those measured."""

import dataclasses
import urllib.error

import numpy as np
import pytest

from morphogen.validation import ply_cracking as pc


def _book(path, sheets):
    from test_alsi_foam import _xlsx

    path.write_bytes(_xlsx(sheets))


def _sheet(columns, heads=2):
    """The rows of a sheet: two of headings, one of units, the columns below."""
    width = len(columns)
    rows = [["Specimen #1"] + [None] * (width - 1)] * heads + [["[mm-1]"] * width]
    depth = max(len(c) for c in columns)
    return rows + [[c[k] if k < len(c) else None for c in columns] for k in range(depth)]


def test_specimens_of_the_workbooks(tmp_path):
    # the layouts of the record, a few rows of each, some of the numbers as text
    def pairs(count, step, *values):
        columns = []
        for k in range(count):
            shift = 0.001 * k
            columns += [["500", 1000.0, 1500.0], *([v + shift for v in vs] for vs in values)]
            columns += [[None]] * (step - 1 - len(values))
        return _sheet(columns)

    density, modulus, share = [0.0125, 0.025, 0.05], [1.0, 0.99, 0.98], [0.0, 0.1, 0.2]
    thick = {74: 3, 70: 7, 66: 6, 63: 4}
    _book(tmp_path / "Figure 8.xlsx",
          {f"{p}% of UTS": pairs(n, 3, density) for p, n in thick.items()})  # fmt: skip
    _book(tmp_path / "Figure 2.xlsx",
          {f"{p}% of UTS": pairs(n, 2, modulus) for p, n in thick.items()})  # fmt: skip
    edges = {f"{p}% of UTS": pairs(n, 2, share) for p, n in thick.items()}
    edges["66% of UTS"] = _sheet([["--"], ["--"]] + [["500", 600], [0.1, 0.2]] * 5)
    _book(tmp_path / "Figure 12(a).xlsx", edges)
    thin = ("77%  of UTS", "70% of UTS", "63% of UTS")
    _book(tmp_path / "Figure 9.xlsx", {name: pairs(2, 4, density) for name in thin})
    _book(tmp_path / "Figure 3.xlsx", {name: pairs(2, 2, modulus) for name in thin})
    columns = [c for k in range(6) for c in ([0.1, 0.2 + k], [0.99, 0.98 - 0.01 * k])]
    _book(tmp_path / "Figure 14(b).xlsx", {"Sheet1": _sheet(columns)})
    read = pc.specimens(tmp_path)
    assert len(read) == 26
    by = {(s.laminate, s.level, s.number): s for s in read}
    s = by["thick", 70, 7]
    np.testing.assert_allclose(s.density, [[500, 0.0185], [1000, 0.031], [1500, 0.056]])
    np.testing.assert_allclose(s.opened[:, 1], [0.006, 0.106, 0.206])
    assert s.pairs is None and s.stress == 507.0
    np.testing.assert_allclose(s.load, [507.0 * 1.5, 0.0, 0.0])
    assert s.at(1250.0) == pytest.approx(0.991)  # interpolated
    assert s.at(1250.0, window=300.0) == pytest.approx(0.991)  # the mean of two readings
    assert by["thick", 66, 1].opened is None and len(by["thick", 66, 2].opened) == 2
    # the thin ones at 70 %: no history of the modulus, its values against the density
    s = by["thin", 70, 2]
    assert s.stiffness is None and s.opened is None
    np.testing.assert_allclose(s.pairs, [[0.1, 0.99], [3.2, 0.95]])
    assert by["thin", 77, 1].stiffness is not None


def test_fetch_checks_the_record(tmp_path, monkeypatch):
    import hashlib
    import io

    body = b"a workbook"
    entry = ("key", len(body), hashlib.md5(body, usedforsecurity=False).hexdigest())
    monkeypatch.setattr(pc, "FILES", {"Figure 2.xlsx": entry})
    asked = []

    def reply(request, timeout):
        asked.append(request.full_url)
        return io.BytesIO(body)

    monkeypatch.setattr("urllib.request.urlopen", reply)
    path = pc.fetch(tmp_path)["Figure 2.xlsx"]
    assert path.read_bytes() == body and asked == [pc._URL + "key"]
    pc.fetch(tmp_path)
    assert len(asked) == 1  # kept


def test_growth_found_again():
    # coupons grown by a known law, at two levels: the law and their modulus
    from morphogen.laminates.cracking import CrackGrowth

    curve = pc.growth_of("thin")
    assert isinstance(curve, CrackGrowth)
    cycles = np.linspace(500.0, 2e5, 40)
    made = []
    for level in (77, 70, 63):
        s = pc.Specimen("thin", level, 1, np.zeros((1, 2)))
        rho = curve.under_cycles(cycles, s.load, pc.RATIO, 0.02, 5.5)
        made.append(dataclasses.replace(
            s, density=np.column_stack([cycles, rho]),
            stiffness=np.column_stack([cycles, curve.modulus(rho)]),
            pairs=np.column_stack([rho, curve.modulus(rho)])))  # fmt: skip
    law, rows = pc.predict_growth(made, (77, 63))
    assert law.exponent == pytest.approx(5.5, abs=1e-2)
    assert [r.fitted for r in rows] == [True, False, True]
    assert max(r.rms for r in rows) < 1e-3 and max(r.stiffness_rms for r in rows) < 1e-4
    compared = pc.compare_stiffness(made)
    assert len(compared) == 120
    assert max(abs(r.measured - r.cracks) for r in compared) < 1e-12
    with pytest.raises(ValueError, match="one laminate"):
        pc.predict_growth([made[0], pc.Specimen("thick", 70, 1, made[0].density)], (70,))
    with pytest.raises(ValueError, match="not one of"):
        pc.laminate("other")


def test_nasa_coupon():
    # its cracks alone explain half its loss: 5 points too stiff, without its delaminations
    # nor its notch
    rho, measured = (np.array(pc.NASA_L1S19[k]) for k in ("density", "stiffness"))
    computed = pc.growth_of("nasa").modulus(rho)
    assert np.all(computed > measured)
    assert (computed - measured).mean() == pytest.approx(0.0527, abs=5e-4)
    lost = (computed[0] - computed[-1]) / (measured[0] - measured[-1])
    assert lost == pytest.approx(0.64, abs=0.02)


def test_coupons_of_delft(tmp_path):
    """The record itself, fetched (skipped without the network)."""
    try:
        pc.fetch(tmp_path)
    except urllib.error.HTTPError as error:
        if error.code in (404, 410):
            raise
        pytest.skip(f"4TU.ResearchData cannot be reached: {error}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        pytest.skip(f"4TU.ResearchData cannot be reached: {error}")
    read = pc.specimens(tmp_path)
    thick, thin = ([s for s in read if s.laminate == name] for name in ("thick", "thin"))
    assert (len(thick), len(thin)) == (20, 6)
    # the thin laminates crack without delaminating: nothing fitted, within a point or so while
    # their cracks multiply, and up to three once they are saturated and the modulus still falls
    rows = pc.compare_stiffness(thin)
    for s in thin:
        of = [r for r in rows if r.specimen is s]
        densest = max(r.density for r in of)
        error = np.array([r.cracks - r.measured for r in of if r.density <= 0.9 * densest])
        assert len(error) > 25 and np.sqrt(np.mean(error**2)) < 0.016
        assert abs(of[-1].cracks - of[-1].measured) < 0.03
    # the thick ones, between their cracks alone and the delaminations of their edges throughout
    rows = pc.compare_stiffness(thick)
    assert len(rows) == 19  # the edges of one were not measured
    measured, cracks, edges = (np.array([getattr(r, k) for r in rows])
                               for k in ("measured", "cracks", "edges"))  # fmt: skip
    assert np.mean((measured > edges - 0.005) & (measured < cracks + 0.005)) > 0.8
    assert np.sqrt(np.mean((edges - measured) ** 2)) == pytest.approx(0.0126, abs=1e-3)
    assert np.sqrt(np.mean((cracks - measured) ** 2)) == pytest.approx(0.0379, abs=1e-3)
    # the law fitted at two levels, on the coupons of the others
    law, rows = pc.predict_growth(thick, (70, 66))
    assert law.exponent == pytest.approx(7.5, abs=0.1)
    assert np.mean([r.rms for r in rows if not r.fitted]) < 0.075
    law, rows = pc.predict_growth(thin, (70, 63))
    assert law.exponent == pytest.approx(4.9, abs=0.1)
    assert max(r.stiffness_rms for r in rows if r.stiffness_rms is not None) < 0.035
