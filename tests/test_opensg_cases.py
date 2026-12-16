"""OpenSG's test suite as a benchmark (morphogen.validation.opensg_cases): the record (the
commit, the sums of the files), the files fetched and checked, the reference blocks mapped
onto OpenSG's results (their signs, parts and indices), morphoGen's values of the SGs of
solids, plates and laminates in OpenSG's axes and orders, the measure of their differences
and the beam cases for a beam solver, on a small suite of the same form served by a
stand-in of the server; with ``MORPHOGEN_OPENSG_CASES`` (a folder to fetch them into), the
cases of OpenSG's test suite themselves; with OpenSG installed, the cross-check."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.homogenization.apparent import make_problem, stiffness_tensor, thermal_expansion
from morphogen.io.opensg import CYCLIC, opensg_executable, write_opensg
from morphogen.mesh.triangles import TriMesh, rectangle_mesh
from morphogen.validation import opensg_cases as oc

MATERIALS = {
    1: Material(young=70e3, poisson=0.3, expansion=2.3e-5),
    2: Material(young=3.5e3, poisson=0.35, expansion=6e-5),
}


def _section() -> TriMesh:
    plane = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (4, 4), phase=2)
    centre = plane.nodes[plane.elements].mean(axis=1)
    phase = np.where(np.hypot(*(centre - 0.5).T) < 0.3, 1, 2)
    return TriMesh(plane.nodes, plane.elements, phase, plane.lower, plane.upper, periodic=True)


def _block(title: str, values) -> str:
    """A block of a reference file of OpenSG's test suite: a matrix, or named values."""
    head = f" {title}\n --------------------------------------------\n"
    if isinstance(values, dict):
        return head + "".join(f"  {k} =  {v:16.7E}\n" for k, v in values.items()) + "\n"
    rows = np.atleast_2d(values)
    return head + "".join("".join(f"{v:19.7E}" for v in row) + "\n" for row in rows) + "\n"


LAYUP = (
    "n_model: 2\nrefined: 1\nmsg: solid\nsg: {reference_fraction: 0.5}\n"
    "nodes:\n- [-1.0]\n- [0.0]\n- [1.0]\nelements:\n- [1, 2]\n- [2, 3]\n"
    "materials:\n- name: ply\n  elastic: {E: [140.0, 10.0, 10.0], G: [5.0, 5.0, 3.5], "
    "nu: [0.3, 0.3, 0.45]}\n  cte: [1.0e-6, 3.0e-5, 3.0e-5]\n"
    "sets:\n  element:\n  - {name: a, labels: [1]}\n  - {name: b, labels: [2]}\n"
    "sections:\n- {elementSet: a, material: ply, angle: 0.0, thickness: 1.0}\n"
    "- {elementSet: b, material: ply, angle: 90.0, thickness: 1.0}\n"
)


@pytest.fixture
def suite(tmp_path, monkeypatch):
    """A suite of three cases of the form of OpenSG's (a solid section with its stiffness
    and expansion, a laminate with its ABD and thermal resultants of the opposite sign, a
    beam section with a matrix), served by a stand-in of the server, the sums of the record
    those of its files; the requests made."""
    section = _section()
    sg_text = write_opensg(tmp_path / "w" / "s.yaml", section, MATERIALS).read_bytes()
    problem = make_problem(section, MATERIALS, "elastic", "periodic", tol=1e-12)
    c, _ = stiffness_tensor(problem)
    a, _ = thermal_expansion(problem)
    c = oc.to_opensg_axes(c, CYCLIC)
    a = oc._strain(oc.to_opensg_axes(a, CYCLIC))
    names = ("alpha11", "alpha22", "alpha33", "2alpha23", "2alpha13", "2alpha12")
    solid_ref = _block("The Effective Stiffness Matrix", c) + _block(
        "Thermal Coefficients", dict(zip(names, a, strict=True)))  # fmt: skip
    from morphogen.io.opensg import read_opensg

    (tmp_path / "w" / "layup.yaml").write_text(LAYUP)
    laminate, middle = read_opensg(tmp_path / "w" / "layup.yaml").laminate()
    abd, thermal = oc.moved_stiffness(laminate.abd, middle, laminate.thermal_resultants)
    plate_ref = _block("The Effective Stiffness Matrix", abd) + _block(
        "Thermal Stress Resultants",
        dict(zip(("N11T", "N22T", "N12T", "M11T", "M22T", "M12T"), -thermal, strict=True)),
    )
    beam_sg = write_opensg(tmp_path / "w" / "b.yaml", section, MATERIALS, model="beam")
    files = {
        "yaml/solid/s/s.yaml": sg_text,
        "yaml/solid/s/ref/s.k": solid_ref.encode(),
        "yaml/plate/p/1dsg.yaml": LAYUP.encode(),
        "yaml/plate/p/ref/p.k": plate_ref.encode(),
        "yaml/beam/b/b.yaml": beam_sg.read_bytes(),
        "yaml/beam/b/ref/b.txt": b"1 0 0 0\n0 2 0 0\n0 0 3 0\n0 0 0 4\n",
    }
    blocks = {"s": [{"key": "const_law", "title": "The Effective Stiffness Matrix", "sign": 1,
                     "part": None},
                    {"key": "cte_eff", "title": "Thermal Coefficients", "sign": 1,
                     "part": None}],
              "p": [{"key": "const_law", "title": "The Effective Stiffness Matrix", "sign": 1,
                     "part": [0, 6, 0, 6], "index": None},
                    {"key": "thermal.resultants", "title": "Thermal Stress Resultants",
                     "sign": -1, "part": None, "index": [0, 1, 2, 3, 4, 5]}]}  # fmt: skip
    manifest = {"cases": [
        {"case": "s", "yaml": "yaml/solid/s/s.yaml",
         "benchmark": [{"kind": "ref", "k": "yaml/solid/s/ref/s.k", "blocks": blocks["s"]}]},
        {"case": "p", "yaml": "yaml/plate/p/1dsg.yaml",
         "benchmark": [{"kind": "ref", "k": "yaml/plate/p/ref/p.k", "blocks": blocks["p"]}]},
        {"case": "b", "yaml": "yaml/beam/b/b.yaml",
         "benchmark": [{"kind": "text", "file": "yaml/beam/b/ref/b.txt", "key": "const_law"}]},
    ]}  # fmt: skip
    files["manifest.json"] = json.dumps(manifest).encode()
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    monkeypatch.setattr(oc, "MANIFEST", ("manifest.json", len(files["manifest.json"]),
                                         sha["manifest.json"]))  # fmt: skip
    record = {c["case"]: tuple(sha[f] for f in [c["yaml"]] + [b.get("k") or b["file"]
                                                               for b in c["benchmark"]])
              for c in manifest["cases"]}  # fmt: skip
    monkeypatch.setattr(oc, "FILES", record)
    monkeypatch.setattr(oc, "BEAMS", ("b",))
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        assert url.startswith(oc._RAW)
        return io.BytesIO(files[url[len(oc._RAW) :]])

    monkeypatch.setattr(oc.urllib.request, "urlopen", urlopen)
    return tmp_path / "cases", asked, files


def test_the_record():
    """The commit, the sums of the manifest and of the files of every case, the cases
    compared by default (all but the large ones)."""
    assert re.fullmatch(r"[0-9a-f]{40}", oc.COMMIT) and oc.COMMIT in oc._RAW
    assert len(oc.MANIFEST[2]) == 64 and oc.MANIFEST[0] == "manifest.json"
    assert len(oc.FILES) == 36
    assert all(re.fullmatch(r"[0-9a-f]{64}", s) for sums in oc.FILES.values() for s in sums)
    assert set(oc.BEAMS) <= set(oc.FILES) and set(oc.SLOW) <= set(oc.FILES)
    assert not set(oc.CASES) & set(oc.SLOW) and set(oc.BEAMS) - set(oc.SLOW) <= set(oc.CASES)
    assert len(oc.CASES) == 34 and set(oc.DIFFERENCES) <= set(oc.CASES)


def test_files_fetched_checked_and_kept(suite):
    """The manifest and the files of the cases fetched once, kept while their sums are
    right, refused when a sum is wrong or a case unknown."""
    directory, asked, files = suite
    got = oc.fetch(directory, ["s", "p"])
    assert sorted(got) == ["p", "s"] and len(asked) == 5
    assert got["s"].sg.read_bytes() == files["yaml/solid/s/s.yaml"]
    assert [p.name for p in got["p"].references] == ["reference.k"]
    oc.fetch(directory, "s")
    assert len(asked) == 5  # kept
    (directory / "s" / "reference.k").write_text("changed")
    oc.fetch(directory, "s")
    assert len(asked) == 6  # fetched again
    with pytest.raises(ValueError, match="not a case"):
        oc.fetch(directory, ["nothing"])
    oc.FILES["s"] = ("0" * 64, *oc.FILES["s"][1:])
    (directory / "s" / "s.yaml").unlink()
    with pytest.raises(OSError, match="SHA-256"):
        oc.fetch(directory, "s")


def test_references_and_comparisons(suite):
    """The blocks of the references mapped onto OpenSG's results (the sign of the thermal
    resultants, the classical part of a refined law), morphoGen's values of a section of a
    solid and of a laminate in OpenSG's axes and orders, the same; a reference changed is
    found."""
    directory, _, _ = suite
    got = oc.fetch(directory, ["s", "p"])
    refs = oc.references(got["p"])
    assert [r.key for r in refs] == ["const_law", "thermal.resultants"]
    assert refs[0].part == (0, 6, 0, 6) and refs[1].index == tuple(range(6))
    solution = oc.solve(got["p"].read())
    assert solution.values["const_law"].shape == (8, 8)
    assert "laminate" in solution.route
    for name in ("s", "p"):
        result = oc.compare(got[name])
        assert result.agrees and result.scaled < 1e-7 and not result.note, result
    assert oc.compare(got["s"]).entries == 42
    text = got["s"].references[0].read_text()
    first = text.splitlines()[2].split()[0]  # C11
    got["s"].references[0].write_text(text.replace(first, f"{1.001 * float(first):.7E}", 1))
    assert not oc.compare(got["s"]).agrees
    table = oc.table([oc.compare(got["p"])])
    assert table.startswith("| case |") and "`p`" in table


def test_differences():
    """OpenSG's scaled difference (by the diagonal of a matrix, by the largest value of a
    vector) and the largest relative difference of the entries that count."""
    ref = np.diag([4.0, 1.0])
    ref[0, 1] = ref[1, 0] = 1e-9
    new = ref.copy()
    new[0, 1] = new[1, 0] = 2e-9
    scaled, relative = oc.differences(new, ref)
    assert scaled == pytest.approx(5e-10) and relative == 0.0
    new[1, 1] = 1.01
    assert oc.differences(new, ref)[1] == pytest.approx(0.01)
    assert oc.differences([1.0, 2.0], [1.0, 4.0]) == (0.5, 0.5)
    with pytest.raises(ValueError, match="shapes"):
        oc.differences([1.0], [1.0, 2.0])


def test_beam_cases(suite):
    """A beam case for a beam solver: the mesh of its section, its materials, its axis (z)
    and its reference matrix; the cases of the other models refused. morphoGen's beam of
    the SG: that of the section about its middle (OpenSG's reference axis), its thermal
    resultants of OpenSG's sign; a segment without periodic ends refused."""
    from morphogen.homogenization.beam_sections import section_stiffness

    directory, _, _ = suite
    case = oc.beam_case("b", directory)
    assert isinstance(case.mesh, TriMesh) and case.axis == 2 and not case.split
    assert case.image is None and sorted(case.materials) == [1, 2]
    np.testing.assert_allclose(np.diag(case.reference), [1, 2, 3, 4])
    np.testing.assert_allclose(case.mesh.nodes.min(axis=0), [-0.5, -0.5])
    with pytest.raises(ValueError, match="beam case"):
        oc.beam_case("s", directory)
    solution = oc.solve(case.sg)
    assert solution.route == "beam section (3-node triangles)"
    direct = section_stiffness(_section(), MATERIALS, reference=(0.5, 0.5), tol=1e-12)
    np.testing.assert_allclose(solution.values["const_law"], direct["stiffness"], rtol=1e-9,
                               atol=1e-12 * direct["stiffness"].max())  # fmt: skip
    np.testing.assert_allclose(solution.values["thermal.resultants"],
                               -direct["thermal_resultants"], rtol=1e-9,
                               atol=1e-12 * np.abs(direct["thermal_resultants"]).max())  # fmt: skip
    case.sg.aperiodic = True
    with pytest.raises(ValueError, match="aperiodic"):
        oc.solve(case.sg)


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("MORPHOGEN_OPENSG_CASES"),
    reason="MORPHOGEN_OPENSG_CASES: a folder to fetch OpenSG's cases into",
)
def test_the_cases_of_opensg():
    """The cases of OpenSG's test suite (fetched from GitHub): morphoGen agrees with their
    references within OpenSG's tolerance, except where :data:`DIFFERENCES` explains why
    (another discretization), within the differences measured."""
    bounds = {"plate_rhc_tri3_r0": 2e-4, "plate_rhc_tri3_r1": 2e-4,
              "plate_void_quad4_2d": 0.15, "cond_square_pack_quad4": 0.012,
              "beam_prism_quad4_r0": 0.18, "beam_isorect_quad9_r1": 0.04,
              "beam_prism_hex8_periodic": 0.18, "beam_void_quad4_2d": 0.012,
              "thermal_beam_two_material_eb": 0.02,
              "thermal_beam_box_spar_timo": 0.035}  # fmt: skip
    results = oc.compare_cases(os.environ["MORPHOGEN_OPENSG_CASES"])
    assert len(results) == len(oc.CASES)
    for result in results:
        if result.name in oc.DIFFERENCES:
            assert result.scaled < bounds[result.name], result
        else:
            assert result.agrees and result.scaled < 1e-7, result


@pytest.mark.slow
@pytest.mark.skipif(opensg_executable() is None,
                    reason="OpenSG (opensg, or MORPHOGEN_OPENSG) not found")  # fmt: skip
def test_cross_check(tmp_path):
    """morphoGen and OpenSG on the cell and the section that morphoGen writes: the same to
    the digits that OpenSG prints, but the transverse shear of the plate (another theory),
    within 1 % on its diagonal."""
    check = oc.cross_check(tmp_path)
    for name, (scaled, _) in check.rows.items():
        assert scaled < (1e-2 if name == "plate_shear" else 1e-7), (name, scaled)
    mine, theirs = check.values["plate_shear"]
    assert np.abs(np.diag(mine) / np.diag(theirs) - 1).max() < 0.01
    assert check.version
