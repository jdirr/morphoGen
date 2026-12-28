"""The validation of morphoGen against experiments (docs/theory.md §220, §221 and §224): the
notched beams of mortar shipped with it and their processing, the mixed-mode tests of the
same benchmark (the measured edges, forces and torques, image after image) and their
processing, the comparison of a simulation with them in the terms of ASME V&V 20, and what
the bending specimen measures as the tests do (the deflection of a yoke, the fracture
energy of RILEM, the softening laws of the phase-field cohesive zone model); the
dumb-bells of a polyurethane adhesive shipped with it, models scored on the groups of
tests held out, and the range of stability of a fitted law; the snippets of the page of
verification and validation (docs/verification.md)."""

from __future__ import annotations

import hashlib
import io
import math
import re
from pathlib import Path

import numpy as np
import pytest

from morphogen.behaviours import HyperelasticSheet, identify_fields
from morphogen.fracture.bending import BendingSpecimen, beam_stiffness, rilem_fracture_energy
from morphogen.fracture.pfczm import SOFTENING, _omega
from morphogen.homogenization import Hyperelasticity
from morphogen.validation import (
    MIXED_MODE_TESTS,
    MORTAR_BEAMS,
    POLYURETHANE,
    compare,
    cross_validate,
    fetch_mixed_mode_tests,
    fetch_mortar_beams,
    fetch_polyurethane_curves,
    input_uncertainty,
    loading_stiffness,
    mixed_mode,
    mixed_mode_tests,
    mortar,
    mortar_beams,
    numerical_uncertainty,
    polyurethane,
    polyurethane_curves,
    polyurethane_field_test,
    prepare_mixed_mode_tests,
    prepare_mortar_beams,
    prepare_polyurethane_curves,
    read_raw_beam,
    stable_range,
    trajectory_errors,
)

# -- the beams ----------------------------------------------------------------------------


def test_the_six_beams_of_mortar():
    """The curves shipped: six beams in the order of Carpiuc's tests, their peaks between 1.4
    and 1.9 kN, the two beams out of water for a week the strongest (as the thesis says),
    their fracture energies by RILEM those of the thesis less 2 to 4 %, in the same order."""
    beams = mortar_beams()
    assert [b.test for b in beams] == [1, 2, 3, 4, 5, 6]
    assert [b.name for b in beams] == ["ep4", "ep6", "ep20", "ep5", "ep3", "ep7"]
    assert [b.hours for b in beams] == [168.0] * 3 + [12.0] * 3
    assert all(2.8 < b.mass < 3.1 for b in beams)
    peaks = np.array([b.peak for b in beams])
    assert np.all((peaks > 1400.0) & (peaks < 1850.0))
    assert set(np.argsort(peaks)[-2:]) == {0, 1}
    assert peaks.mean() == pytest.approx(1605.0, abs=1.0)
    table = MORTAR_BEAMS["fracture_energies"]
    ours = np.array([b.fracture_energy() for b in beams])
    theirs = np.array([table[b.test] for b in beams])
    assert np.all((ours / theirs > 0.95) & (ours / theirs < 0.985))
    assert list(np.argsort(ours)) == list(np.argsort(theirs))
    assert theirs.mean() == pytest.approx(MORTAR_BEAMS["mortar"]["fracture_energy"][0], 1e-3)
    for beam in beams:
        k = beam.stiffness()
        assert 60e3 < k < 90e3, beam.name
        assert beam.peak_deflection == pytest.approx(beam.deflection[np.argmax(beam.force)])
        assert np.all(np.isfinite(beam.deflection)) and beam.deflection.max() > 1.5


def _raw_file(name: str, mass: float, fall: bool = False) -> str:
    """A raw file of a beam: an elastic rise to 1500 N at 0.03 mm, a linear softening to zero
    at 1 mm, sampled at 10 Hz; with ``fall``, a sensor that falls at the end."""
    number = name[2:]
    d = np.concatenate([np.linspace(0.0, 0.03, 301), np.linspace(0.03, 1.0, 2001)[1:]])
    f = np.where(d <= 0.03, 5e4 * d, 1500.0 * (1.0 - d) / 0.97)
    sensor = 0.001 - d
    if fall:
        sensor = np.append(sensor, sensor[-1] + 2.0)
        f = np.append(f, 0.0)
        d = np.append(d, d[-1])
    t = 0.1 * np.arange(len(d))
    lines = ["Time measurement;Déplacement;Primary load measurement;Capteur;;;",
             "(s);(mm);(N);(mm);m(kg);date_sorti_ep;no_ep"]  # fmt: skip
    for k in range(len(d)):
        extra = f"; {mass:.3f};171115;{number}" if k == 0 else ";;"
        lines.append(f"{t[k]:g};{-61.0 + 0.5 * d[k]:.5f};{f[k]:.5f};{sensor[k]:.5f}{extra}")
    return "\r\n".join(lines) + "\r\n"


def test_the_processing_of_the_raw_files(tmp_path):
    """The raw files read and processed: the deflection from the first reading of the sensor,
    the curve cut where the sensor falls, the peak kept, the work and the fracture energy of
    the processed curve those of the raw one, the text read back as it was written."""
    for name, (file, _) in mortar.RAW_FILES.items():
        text = _raw_file(name, 2.9, fall=name == "ep3")
        (tmp_path / file).write_bytes(text.encode("latin-1"))
    raw = read_raw_beam(tmp_path / mortar.RAW_FILES["ep3"][0])
    assert raw["name"] == "ep3" and raw["mass"] == 2.9 and raw["out_of_water"] == "171115"
    assert len(raw["time"]) == 2302 and raw["force"].max() == pytest.approx(1500.0)
    text = prepare_mortar_beams(tmp_path, tmp_path / "out.csv")
    assert (tmp_path / "out.csv").read_text(encoding="utf-8") == text
    beams = mortar._parse(text)
    assert [b.name for b in beams] == ["ep4", "ep6", "ep20", "ep5", "ep3", "ep7"]
    area = 0.5 * 1500.0 * 1.0  # N mm, the triangle
    for beam in beams:
        assert beam.mass == 2.9
        assert beam.peak == pytest.approx(1500.0) and beam.peak_deflection == pytest.approx(0.03)
        assert beam.deflection[0] == 0.0 and beam.deflection[-1] == pytest.approx(1.0)
        assert beam.work() == pytest.approx(area, rel=2e-3)
        assert beam.stiffness() == pytest.approx(5e4, rel=1e-6)
        weight = 2.9 * 210.0 / 284.0 * 9.81
        assert beam.fracture_energy() == pytest.approx((area + weight) / 2450.0, rel=2e-3)
        assert len(beam.force) < 0.45 * 2302  # two by two, ten by ten in the tail
    with pytest.raises(ValueError, match="not of ep4"):
        (tmp_path / mortar.RAW_FILES["ep4"][0]).write_bytes(
            _raw_file("ep5", 2.9).encode("latin-1"))  # fmt: skip
        prepare_mortar_beams(tmp_path)
    with pytest.raises(ValueError, match="not a raw file"):
        (tmp_path / "bad.csv").write_text("a\nb\nc;d\n", encoding="latin-1")
        read_raw_beam(tmp_path / "bad.csv")


def test_the_slope_of_the_first_loading():
    """The slope of the first loading between 20 % and 60 % of the peak, whatever cycles
    of unloading follow it; the curves and the bounds checked."""
    d = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 5.0, 6.0])
    f = 10.0 * np.array([0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 4.0, 5.0, 3.0])
    assert loading_stiffness(d, f) == pytest.approx(10.0)
    assert np.polyfit(d, f, 1)[0] < 8.0  # the whole curve
    with pytest.raises(ValueError, match="same length"):
        loading_stiffness(d[:-1], f)
    with pytest.raises(ValueError, match="low < high"):
        loading_stiffness(d, f, 0.6, 0.2)
    with pytest.raises(ValueError, match="fewer than two"):
        loading_stiffness([0.0, 1.0], [0.0, 10.0])


def test_the_raw_files_fetched_and_checked(tmp_path, monkeypatch):
    """The raw files downloaded once, each checked against the MD5 sum that Zenodo publishes:
    a file of the right sum kept without a download, one of a wrong sum refused."""
    payload = {file: _raw_file(name, 3.0).encode("latin-1")
               for name, (file, _) in mortar.RAW_FILES.items()}  # fmt: skip
    sums = {name: (file, hashlib.md5(payload[file]).hexdigest())
            for name, (file, _) in mortar.RAW_FILES.items()}  # fmt: skip
    monkeypatch.setattr(mortar, "RAW_FILES", sums)
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(payload[url.split("/")[-2]])

    monkeypatch.setattr(mortar.urllib.request, "urlopen", urlopen)
    paths = fetch_mortar_beams(tmp_path)
    assert len(paths) == 6 and len(asked) == 6 and all(p.is_file() for p in paths)
    assert "zenodo.org/api/records/3233491/files/" in asked[0]
    fetch_mortar_beams(tmp_path)
    assert len(asked) == 6  # all kept
    first = sorted(sums)[0]
    sums[first] = (sums[first][0], "0" * 32)
    with pytest.raises(OSError, match="MD5"):
        fetch_mortar_beams(tmp_path)
    assert not (tmp_path / sums[first][0]).exists()


# -- the mixed-mode tests ----------------------------------------------------------------------


def test_the_first_two_mixed_mode_tests():
    """The tests shipped: every correlated image of each (668 and 228) from the unloaded
    reference, times growing by 50 and 100 s, the edges of the two faces, the residuals of
    their affine fits those of the correlation's noise in test 1 and nil in test 2 (its files
    already affine), the forces recorded up to the last images, within the capacity of the
    machine, the peaks of the shear of the first propagations (4.08 and 4.18 kN), the
    provenance and the licence."""
    tests = mixed_mode_tests()
    assert sorted(tests) == [1, 2, 3, 4, 5]
    for number, images, period in ((1, 668, 50.0), (2, 228, 100.0)):
        test = tests[number]
        assert len(test.time) == len(test.image) == images and test.steps == images - 1
        assert test.image[0] == 0 and test.time[0] == 0.0 and test.time[1] == 150.0
        assert np.all(np.diff(test.time) > 0.0)
        assert np.allclose(np.diff(test.time[1:]), period)
        assert np.allclose(test.time[1:], 5.0 * (test.image[1:] - 1))
        for key, edge in test.edges.items():
            assert key[0] in (1, 2) and key[1] in ("top", "bottom")
            assert edge.shape == (images, 4) and np.all(edge[0] == 0.0)
            assert np.abs(edge[:, :2]).max() < 0.5 and np.abs(edge[:, 2:]).max() < 2e-3
        assert np.allclose(test.edge("top"), 0.5 * (test.edges[1, "top"] + test.edges[2, "top"]))
        residuals = np.concatenate(list(test.residuals.values()))
        if number == 1:
            assert 1e-3 < np.median(residuals) < 2.7e-3 and residuals.max() < 6e-3
        else:
            assert residuals.max() < 1e-5
        recorded = np.isfinite(test.force[:, 0])
        assert recorded.sum() == images - 1 - number and not recorded[-1]
        assert np.all(test.force[0] == 0.0) and np.all(np.isfinite(test.torque))
        assert np.nanmax(np.abs(test.force)) < 20.0 and np.abs(test.torque).max() < 5.0
    peaks = {n: np.max(tests[n].force[: end + 1, 0]) for n, end in ((1, 300), (2, 91))}
    assert peaks[1] == pytest.approx(4.0838) and peaks[2] == pytest.approx(4.1827)
    assert np.nanmin(tests[1].force[:, 1]) < -13.0  # test 1 under compression
    assert "10.5281/zenodo.3233491" in MIXED_MODE_TESTS["sources"][0]
    assert "CC BY 4.0" in MIXED_MODE_TESTS["sources"][0]
    assert MIXED_MODE_TESTS["mortar"] == MORTAR_BEAMS["mortar"]
    assert all(1 <= page <= 8 for page in MIXED_MODE_TESTS["pages"].values())
    text = (Path(mixed_mode.__file__).parent / "data" / "mixed_mode_tests.csv").read_text()
    assert len(text.encode()) < 300_000 and "CC BY 4.0" in text
    assert all(str(record) in text for record in mixed_mode.RAW_RECORDS.values())


def test_the_three_more_mixed_mode_tests():
    """The tests of the two later records: every correlated image of each (281, 92 and 335), a
    reference at rest, the residuals of the edges within the noise of the correlation, the
    peaks of the shear force, the tensile force that the record of NP2 repeats from the shear
    left out, no torque, the notches of each."""
    tests = mixed_mode_tests()
    names = {number: test.name for number, test in tests.items()}
    assert names == {1: "IT3", 2: "IT2", 3: "IT1", 4: "P4", 5: "NP2"}
    peaks = {3: (6.8439, 68), 4: (4.4917, 85), 5: (5.6010, 127)}
    for number, images, period, first in ((3, 281, 100, 0), (4, 92, 50, 760), (5, 335, 50, 0)):
        test = tests[number]
        assert len(test.time) == len(test.image) == images and test.image[0] == first
        steps = np.diff(test.time[1:])
        assert np.all(steps > 0.0) and np.median(steps) == period
        for edge in test.edges.values():
            assert edge.shape == (images, 4) and np.all(edge[0] == 0.0)
        residuals = np.concatenate(list(test.residuals.values()))
        assert 0.5e-3 < np.median(residuals) < 2.7e-3 and residuals.max() < 5e-3
        assert np.all(test.force[0, :1] == 0.0) and np.all(np.isnan(test.torque))
        peak, image = peaks[number]
        assert np.nanmax(test.force[:, 0]) == pytest.approx(peak, abs=1e-4)
        assert np.nanargmax(test.force[:, 0]) == image
        length = test.notches["length"]
        assert (test.phases(2.5) == 0).sum() == 2 * 2 * length / 2.5
    assert np.all(np.isnan(tests[5].force[:, 1])) and np.isfinite(tests[5].force[:, 0]).sum() == 334
    assert np.nanmax(tests[4].force[:, 1]) == pytest.approx(14.7643)
    for number, record in mixed_mode.RAW_RECORDS.items():
        assert any(f"zenodo.{record}" in source for source in MIXED_MODE_TESTS["sources"]), number


def test_the_sections_and_the_motions_of_the_mixed_mode_tests():
    """The section of each test on pixels (its notches on whole pixels, refused otherwise) and
    the motion of its edges as the section specimen prescribes it, image after image."""
    tests = mixed_mode_tests()
    one, two = tests[1].phases(2.5), tests[2].phases(1.25)
    assert one.shape == (80, 60) and two.shape == (160, 120)
    assert (one == 0).sum() == 10 * 2 and (two == 0).sum() == 2 * 32 * 4
    assert np.all(one[-10:, 29:31] == 0) and np.all(one[:-10] == 1)
    assert np.all(two[:32, 58:62] == 0) and np.all(two[-32:, 58:62] == 0)
    with pytest.raises(ValueError, match="does not divide"):
        tests[1].phases(2.0)
    test = tests[2]
    motion = test.motion("top", images=[10, 50])
    x = np.array([-100.0, 0.0, 100.0])
    a, c, b, t = test.edge("top")[50]
    assert np.allclose(motion(2, x, 75.0 + 0 * x), np.column_stack([a + b * x, c + t * x]))
    bottom = test.edges[2, "bottom"][10]
    assert np.allclose(test.motion("bottom", 2)(10, x, x)[:, 1], bottom[1] + bottom[3] * x)
    with pytest.raises(ValueError, match="edge"):
        test.edge("left")
    with pytest.raises(ValueError, match="face"):
        test.edge("top", 3)
    with pytest.raises(ValueError, match="images"):
        test.motion("top", images=[0, 500])


def _edge_file(images: list[int], y: np.ndarray, table: np.ndarray, noise: float, named: bool):
    """A raw file of the boundary conditions of an edge: the unloaded reference, then the
    affine fields of ``table`` (images, 4) at the nodes ``y``, plus a noise that has no affine
    part."""
    rng = np.random.default_rng(len(images))
    head = "Etat initial photo_31_HAUT" if named else "Etat initial "
    lines = [head, "Coord_Y    UY_H     UZ_H"] + [f"{v:.6f} 0.000000 0.000000" for v in y]
    basis = np.column_stack([np.ones_like(y), y])
    for k, image in enumerate(images, start=1):
        a, c, b, t = table[k]
        e = noise * rng.standard_normal((len(y), 2))
        e -= basis @ np.linalg.lstsq(basis, e, rcond=None)[0]
        lines += [f"photo_{image} nr{k} HAUT", "Coord_Y    UY_H     UZ_H"]
        lines += [f"{v:.6f} {a + b * v + e[i, 0]:.9f} {c + t * v + e[i, 1]:.9f}"
                  for i, v in enumerate(y)]  # fmt: skip
    return "\n".join(lines) + "\n"


#: The images between two correlated ones of the small tests
STRIDES = {1: 10, 2: 20, 3: 20, 4: 10, 5: 10}


def _raw_tests(folder, steps: int = 6) -> dict:
    """Raw files of five small tests in ``folder``: the tables of their edges and their
    forces."""
    from scipy.io import savemat

    y = np.linspace(-92.0, 92.0, 41)
    truth = {}
    for number, stride in STRIDES.items():
        images = [31 + stride * k for k in range(steps)]
        for face in (1, 2):
            for edge in ("top", "bottom"):
                table = np.zeros((steps + 1, 4))
                scale = 1.0 if edge == "top" else -0.5
                rates = [2e-3, 1e-3 * face, 1e-6, -3e-6 * number]
                table[1:] = scale * np.outer(np.arange(1, steps + 1), rates)
                text = _edge_file(images, y, table, 1e-3 if number == 1 else 0.0, face == 1)
                if number == 4:  # its reference is a photograph, once misspelt
                    head = "fphoto_21HAUT" if face == 2 else "photo_21HAUT"
                    text = "\n".join([head, *text.splitlines()[1:]]) + "\n"
                name = mixed_mode.RAW_FILES[f"test{number}_face{face}_{edge}"][0]
                (folder / name).write_bytes(text.encode("latin-1"))
                truth[number, face, edge] = table
        forces = np.column_stack(
            [np.linspace(0.0, 2.5, steps - 1), np.linspace(0.0, -4.0, steps - 1)]
        )
        if number == 3:
            rows = [r"{\rtf1\ansi\ansicpg1252", r"{\fonttbl\f0 Helvetica;}", r"\f0 \cf0 shear \\"]
            rows += [f"{f:.6f}\t   {g:.6f}\\" for f, g in forces] + ["}"]
            (folder / "IT1_forces.rtf").write_text("\n".join(rows), encoding="latin-1")
        elif number in (4, 5):
            if number == 5:  # the tensile force of the record repeats the shear force
                forces[:, 1] = forces[:, 0]
            rows = ["Shear_force    Tensile_force"] + [f"  {f:.6f} {g:.6f} " for f, g in forces]
            name = mixed_mode.RAW_FILES[f"test{number}_forces"][0]
            (folder / name).write_text("\n".join(rows), encoding="latin-1")
            if number == 5:
                forces[:, 1] = np.nan
        elif number == 1:
            rows = ["Shear_force             Tensile_force"]
            rows += [f"{f:.6f}\t{g:.6f}".replace(".", ",") for f, g in forces] + ["", ""]
            (folder / "Test1_Forces.txt").write_text("\n".join(rows), encoding="latin-1")
        else:
            savemat(folder / "Test2_Forces.mat", {"cons": forces})
        truth[number, "forces"] = forces
        if number < 3:
            time = np.arange(0.0, 5.0 * images[-1] + 10.0, 1.0)
            torques = np.column_stack([time, 1e-4 * time, 0 * time, 0 * time])
            np.savetxt(folder / f"Test{number}_Torques.txt", torques, fmt="%.7e")
    return truth


def test_the_processing_of_the_raw_files_of_the_mixed_mode_tests(tmp_path):
    """Raw files of five small tests, read and processed: the affine motion of each edge found
    again within the rounding of the file (0.01 µm), the residual of the noise added to the
    nodes, the times of the images, the forces with empty fields past their last, the torque
    interpolated where there is one; the reference that is a photograph and the forces in rich
    text read, the tensile force that repeats the shear left out; the text read back as
    written; files that are not those of the tests refused."""
    truth = _raw_tests(tmp_path)
    raw = mixed_mode.read_raw_edge(tmp_path / "Test1_Face_2_BC_top.txt")
    assert raw["image"][0] == 0 and list(raw["image"][1:3]) == [31, 41]
    assert raw["u"].shape == (7, 41, 2) and np.all(raw["u"][0] == 0.0)
    text = prepare_mixed_mode_tests(tmp_path, tmp_path / "out.csv")
    assert (tmp_path / "out.csv").read_text(encoding="utf-8") == text
    tests = mixed_mode._parse(text)
    for number, stride in STRIDES.items():
        test = tests[number]
        start = (21, 100.0) if number == 4 else (0, 0.0)
        assert (test.image[0], test.time[0]) == start and test.steps == 6
        assert test.time[1] == 150.0 and np.allclose(np.diff(test.time[1:]), 5.0 * stride)
        for face in (1, 2):
            for edge in ("top", "bottom"):
                table = truth[number, face, edge]
                assert np.allclose(test.edges[face, edge][:, :2], table[:, :2], atol=6e-6)
                assert np.allclose(test.edges[face, edge][:, 2:], table[:, 2:], atol=6e-9)
                residual = test.residuals[face, edge][1:]
                if number == 1:
                    assert np.all((residual > 0.5e-3) & (residual < 2.5e-3))
                else:
                    assert np.all(residual < 1e-5)
        assert np.allclose(test.force[:5], truth[number, "forces"], atol=1e-4, equal_nan=True)
        assert np.all(np.isnan(test.force[5:]))
        if number < 3:
            assert np.allclose(test.torque, 1e-4 * test.time, atol=1e-4)
        else:
            assert np.all(np.isnan(test.torque))
    with pytest.raises(ValueError, match="not a file of boundary"):
        (tmp_path / "bad.txt").write_text("photo_31 nr1\n1 2 3\n", encoding="latin-1")
        mixed_mode.read_raw_edge(tmp_path / "bad.txt")
    with pytest.raises(ValueError, match="same nodes"):
        (tmp_path / "bad.txt").write_text(
            "Etat initial\n0 0 0\n1 0 0\nphoto_31 nr1\n0 1 1\n", encoding="latin-1"
        )
        mixed_mode.read_raw_edge(tmp_path / "bad.txt")
    with pytest.raises(ValueError, match="two forces"):
        (tmp_path / "bad.txt").write_text("a b\n1,0 2,0 3,0\n", encoding="latin-1")
        mixed_mode.read_raw_forces(tmp_path / "bad.txt")
    with pytest.raises(ValueError, match="columns"):
        mixed_mode._parse("test,image\n1,0\n")


def test_the_raw_files_of_the_mixed_mode_tests_fetched_and_checked(tmp_path, monkeypatch):
    """The 27 raw files downloaded once from the three records of Zenodo, each checked against
    its MD5 sum: a file of the right sum kept without a download, one of a wrong sum refused."""
    payload = {file: f"{name}\n".encode() for name, (file, _) in mixed_mode.RAW_FILES.items()}
    sums = {name: (file, hashlib.md5(payload[file]).hexdigest())
            for name, (file, _) in mixed_mode.RAW_FILES.items()}  # fmt: skip
    monkeypatch.setattr(mixed_mode, "RAW_FILES", sums)
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(payload[url.split("/")[-2]])

    monkeypatch.setattr(mixed_mode.urllib.request, "urlopen", urlopen)
    paths = fetch_mixed_mode_tests(tmp_path)
    assert len(paths) == len(asked) == 27 and all(p.is_file() for p in paths)
    records = [url.split("zenodo.org/api/records/")[1].split("/files/")[0] for url in asked]
    assert records == ["3233491"] * 12 + ["2625006"] * 5 + ["2624327"] * 10
    fetch_mixed_mode_tests(tmp_path)
    assert len(asked) == 27
    first = sorted(sums)[0]
    sums[first] = (sums[first][0], "0" * 32)
    with pytest.raises(OSError, match="MD5"):
        fetch_mixed_mode_tests(tmp_path)
    assert not (tmp_path / sums[first][0]).exists()


# -- the comparison -------------------------------------------------------------------------


def test_the_comparison_of_asme_vv20():
    """E = S - D, u_val from its three parts, the interval E +- k u_val and whether it holds
    zero; repeated measurements give their mean and the deviation of their mean."""
    c = compare(110.0, 100.0, numerical=3.0, inputs=4.0, data=0.0)
    assert c.error == 10.0 and c.relative_error == pytest.approx(0.1)
    assert c.uncertainty == pytest.approx(5.0)
    assert c.interval() == pytest.approx((0.0, 20.0)) and c.consistent()
    assert not c.consistent(coverage=1.9) and c.interval(1.0) == pytest.approx((5.0, 15.0))
    tests = [95.0, 100.0, 105.0, 100.0]
    c = compare(90.0, tests, instrument=1.0)
    spread = np.std(tests, ddof=1) / 2.0
    assert c.measured == 100.0 and c.data == pytest.approx(math.hypot(spread, 1.0))
    assert c.to_dict()["model_error_interval"] == pytest.approx(list(c.interval()))
    assert c.to_dict()["consistent"] is False
    assert compare(1.0, [2.0]).data == 0.0 and compare(1.0, 2.0, data=0.5).data == 0.5
    u = input_uncertainty({"f_t": 400.0, "G_F": 2.0}, {"f_t": 0.3, "G_F": 50.0})
    assert u == pytest.approx(math.hypot(120.0, 100.0))
    assert numerical_uncertainty(0.02, -50.0) == pytest.approx(0.5)
    assert numerical_uncertainty(0.02, 50.0, coverage=1.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="same inputs"):
        input_uncertainty({"a": 1.0}, {"b": 1.0})
    with pytest.raises(ValueError, match="standard uncertainty"):
        compare(1.0, 2.0, numerical=-1.0)
    with pytest.raises(ValueError, match="finite"):
        compare(1.0, [2.0, math.nan])
    with pytest.raises(ValueError, match="gci"):
        numerical_uncertainty(-0.1, 1.0)


def test_the_errors_over_whole_histories():
    """A global quantity: its largest difference over the instants relative to the largest
    magnitude of the reference (absolute where the reference is zero throughout); a field:
    the largest absolute difference over the points and the instants; the names that both
    hold only."""
    reference = {"force": np.array([0.0, 10.0, -20.0, 5.0]),
                 "zero": np.zeros(4),
                 "field": np.array([[0.0, 0.0], [0.1, 0.2], [0.3, 0.4], [0.3, 0.5]]),
                 "only_here": np.ones(4)}  # fmt: skip
    other = {"force": np.array([0.0, 10.5, -19.0, 5.0]),
             "zero": np.array([0.0, 1e-3, -2e-3, 0.0]),
             "field": reference["field"] + np.array([[0.0, 0.0], [0.0, 1e-4], [-3e-4, 0.0],
                                                     [0.0, 0.0]])}  # fmt: skip
    errors = trajectory_errors(reference, other)
    assert set(errors) == {"force", "zero", "field"}
    assert errors["force"] == pytest.approx(1.0 / 20.0)
    assert errors["zero"] == pytest.approx(2e-3)
    assert errors["field"] == pytest.approx(3e-4)
    assert trajectory_errors(reference, reference) == {"force": 0.0, "zero": 0.0, "field": 0.0,
                                                       "only_here": 0.0}  # fmt: skip
    with pytest.raises(ValueError, match="in common"):
        trajectory_errors({"a": [1.0]}, {"b": [1.0]})
    with pytest.raises(ValueError, match="same shape"):
        trajectory_errors({"a": [1.0, 2.0]}, {"a": [1.0]})
    with pytest.raises(ValueError, match="finite"):
        trajectory_errors({"a": [1.0, 2.0]}, {"a": [1.0, math.nan]})


# -- the bending specimen as the tests measure it --------------------------------------------


def test_the_fracture_energy_of_rilem():
    d = np.array([0.0, 1.0, 3.0])
    f = np.array([0.0, 10.0, 0.0])
    assert rilem_fracture_energy(d, f, 5.0) == pytest.approx(3.0)
    assert rilem_fracture_energy(d, f, 5.0, weight=2.0) == pytest.approx(4.2)
    with pytest.raises(ValueError, match="ligament"):
        rilem_fracture_energy(d, f, 0.0)
    with pytest.raises(ValueError, match=r"same length|one length"):
        rilem_fracture_energy(d, f[:2], 1.0)


def test_the_yoke_measures_the_beam_without_its_indentation():
    """The deflection of a yoke on the neutral axis of a slender beam is that of Timoshenko's
    beam within 1 %, on two meshes; that of the nose, which adds the indentation of the
    nose and supports, drifts as the mesh is refined. Across a notch, the yoke reads the two
    nodes either side of it."""
    young, nu, depth, span = 1000.0, 0.25, 10.0, 100.0
    theory = beam_stiffness(young, nu, depth, span, plane="stress")
    noses = []
    for h in (1.0, 0.5):
        phases = np.ones((round(110.0 / h), round(depth / h)), dtype=int)
        spec = BendingSpecimen(phases, h, {1: {"young": young, "poisson": nu}}, length=2 * h,
                               span=span, plane="stress", gauge=0.5 * depth)  # fmt: skip
        r = spec.run(0.1, 1)
        assert r.gauge_stiffness == pytest.approx(theory, rel=0.01)
        assert r.summary()["gauge_stiffness"] == r.gauge_stiffness
        noses.append(r.stiffness)
    assert noses[1] < noses[0] - 0.004 * theory
    phases = np.ones((40, 10), dtype=int)
    phases[19:21, :5] = 0
    mats = {0: None, 1: {"young": young, "poisson": nu}}
    spec = BendingSpecimen(phases, 1.0, mats, length=2.0, span=36.0, gauge=4.0)
    assert len(spec.gauge[1]) == 2  # either side of the notch
    spec = BendingSpecimen(phases, 1.0, mats, length=2.0, span=36.0, gauge=5.0)
    assert len(spec.gauge[1]) == 1  # the tip of the notch
    r = BendingSpecimen(phases, 1.0, mats, length=2.0, span=36.0).run(0.1, 1)
    assert r.gauge is None and math.isnan(r.gauge_stiffness)
    with pytest.raises(ValueError, match="gauge"):
        BendingSpecimen(phases, 1.0, mats, length=2.0, span=36.0, gauge=20.0)


def test_the_softening_laws_of_the_degradation():
    """The degradations of the three laws: 1 sound, 0 broken, the slope -a_1 at the origin
    (the damage starts at the strength, whatever the law), decreasing; their derivatives
    against finite differences."""
    d = np.linspace(0.0, 0.995, 41)
    a1, e = 25.0, 1e-6
    for law, (p, a2, a3) in SOFTENING.items():
        om, om_d, om_dd, om_a, om_da = _omega(d, a1, p, a2, a3)
        assert om[0] == 1.0 and _omega(np.array([1.0]), a1, p, a2, a3)[0][0] == 0.0, law
        assert om_d[0] == pytest.approx(-a1) and np.all(np.diff(om) < 0.0), law
        inner = slice(1, -1)
        fd = (_omega(d + e, a1, p, a2, a3)[0] - _omega(d - e, a1, p, a2, a3)[0]) / (2 * e)
        assert np.allclose(om_d[inner], fd[inner], rtol=1e-6, atol=1e-8), law
        fd = (_omega(d + e, a1, p, a2, a3)[1] - _omega(d - e, a1, p, a2, a3)[1]) / (2 * e)
        assert np.allclose(om_dd[inner], fd[inner], rtol=1e-5, atol=1e-6), law
        fd = (_omega(d, a1 + e, p, a2, a3)[0] - _omega(d, a1 - e, p, a2, a3)[0]) / (2 * e)
        assert np.allclose(om_a, fd, rtol=1e-6, atol=1e-10), law
        fd = (_omega(d, a1 + e, p, a2, a3)[1] - _omega(d, a1 - e, p, a2, a3)[1]) / (2 * e)
        assert np.allclose(om_da, fd, rtol=1e-5, atol=1e-8), law
    linear = _omega(d, a1)
    assert all(
        np.allclose(x, y) for x, y in zip(linear, _omega(d, a1, *SOFTENING["linear"]), strict=True)
    )


def test_a_notched_beam_by_the_three_softening_laws():
    """A notched beam broken by each law at the same strength and toughness: the same elastic
    slope; the steeper the first descent of the law (linear 1/2, exponential 1, Cornelissen
    1.35 times f_t² / G_c), the lower the peak; the energy of the crack G_c times the
    ligament within the bias of the pixels (1 + h / 2l = 1.25 at most), the work along the
    yoke above it (the damage, driven by the stress, is not that of least energy)."""
    h, depth, span = 1.0, 10.0, 40.0
    phases = np.ones((44, 10), dtype=int)
    phases[21:23, :5] = 0
    peaks, slopes = {}, []
    for law in SOFTENING:
        mats = {0: None, 1: {"young": 1000.0, "poisson": 0.2, "strength": 1.0,
                             "toughness": 0.05, "softening": law}}  # fmt: skip
        spec = BendingSpecimen(phases, h, mats, length=2 * h, span=span, plane="stress",
                               gauge=0.5 * depth)  # fmt: skip
        r = spec.run(1.0, 60, stop=0.03)
        peaks[law] = r.peak
        slopes.append(r.gauge_stiffness)
        crack = r.crack_energy[-1] / (0.05 * 5.0)
        work = rilem_fracture_energy(r.gauge, r.force, 5.0) / 0.05
        assert 0.95 < crack < 1.25 and crack < work < 1.4, (law, crack, work)
    assert slopes == pytest.approx([slopes[0]] * 3, rel=1e-9)
    assert peaks["linear"] > peaks["exponential"] > peaks["cornelissen"]
    with pytest.raises(ValueError, match="softening"):
        BendingSpecimen(phases, h, {0: None, 1: {"young": 1.0, "strength": 1.0,
                                                 "toughness": 1.0, "softening": "bilinear"}},
                        length=1.0, span=span)  # fmt: skip


# -- the polyurethane adhesive ------------------------------------------------------------


def test_the_eighteen_dumb_bells_of_polyurethane():
    """The curves shipped: six dumb-bells at each of the three rates, each up to its break
    at its largest stress, the slowest broken at 28 % on average (as the paper says) and the
    faster ones later; at a given strain the dumb-bells within a few per cent of each other
    and the rates within 2 %; the nominal stress the Cauchy stress over the stretch."""
    curves = polyurethane_curves()
    assert [c.name for c in curves] == [f"e{b}-{k}" for b in (1, 2, 3) for k in range(1, 7)]
    assert [c.batch for c in curves] == [1] * 6 + [2] * 6 + [3] * 6
    assert [c.rate for c in curves] == [0.1] * 6 + [1.0] * 6 + [10.0] * 6
    for c in curves:
        assert c.strain[0] > 0.0 and np.all(np.diff(c.strain) > 0.0), c.name
        assert c.stress[-1] == c.stress.max() and c.break_strain == c.strain[-1], c.name
        assert np.allclose(c.nominal * c.stretch, c.stress) and np.all(c.stretch > 1.0)
    breaks = {b: np.array([c.break_strain for c in curves if c.batch == b]) for b in (1, 2, 3)}
    assert breaks[1].mean() == pytest.approx(0.28, abs=0.005)
    assert 0.18 < breaks[1].min() and breaks[1].max() < 0.38
    assert breaks[1].mean() < breaks[2].mean() < breaks[3].mean() < 0.55
    at = np.array([np.interp(0.1, c.strain, c.stress) for c in curves])
    assert at.std(ddof=1) / at.mean() < 0.05
    means = np.array([at[k : k + 6].mean() for k in (0, 6, 12)])
    assert means.max() / means.min() < 1.02
    assert POLYURETHANE["rates"] == {1: 0.1, 2: 1.0, 3: 10.0}


def _raw_arrays(peak: float) -> np.ndarray:
    """A raw array of a dumb-bell: strains from below zero, a stress that rises to its break
    at the strain ``peak`` and drops after it, as the machine records it."""
    strain = np.linspace(-0.004, 0.6, 303)
    stress = np.where(strain <= peak, 10.0 * strain / (1.0 + strain), 0.1)
    return np.vstack([strain, stress])


def test_the_processing_of_the_raw_curves(tmp_path):
    """The curves made again from the files of Zenodo: each array's points of positive
    strain up to its largest stress, averaged by blocks with its first and last points kept
    as they are, the batches and the rates read from the files, the text written as
    returned; blocks of one point keep them all."""
    peaks = {}
    for batch, file in enumerate(polyurethane.POLYURETHANE_FILES, start=1):
        arrays = {f"e{k}": _raw_arrays(0.2 + 0.05 * k + 0.01 * batch) for k in range(1, 7)}
        np.savez(tmp_path / file, **arrays)
        peaks |= {f"e{batch}-{k}": a for k, a in enumerate(arrays.values(), start=1)}
    text = prepare_polyurethane_curves(tmp_path, tmp_path / "out.csv")
    assert (tmp_path / "out.csv").read_text(encoding="utf-8") == text
    curves = polyurethane._parse(text)
    assert [c.name for c in curves] == list(peaks)
    assert [c.rate for c in curves] == [0.1] * 6 + [1.0] * 6 + [10.0] * 6
    for c in curves:
        strain, stress = peaks[c.name]
        top = int(np.argmax(stress)) + 1
        kept = int(np.sum(strain[:top] > 0.0))
        assert len(c.strain) == 2 + -(-(kept - 2) // polyurethane.BLOCK), c.name
        assert c.strain[0] == pytest.approx(strain[strain > 0.0][0], abs=1e-6)
        assert c.strain[-1] == pytest.approx(strain[top - 1], abs=1e-6)
        assert c.stress[-1] == pytest.approx(stress.max(), abs=1e-5)
        assert np.all(np.diff(c.strain) > 0.0)
        # the mean of a block of points of a smooth curve: on the curve, within its bend
        assert np.allclose(c.stress, 10.0 * c.strain / (1.0 + c.strain), atol=2e-4)
    every = polyurethane._parse(prepare_polyurethane_curves(tmp_path, block=1))
    strain, stress = peaks["e2-3"]
    top = int(np.argmax(stress)) + 1
    assert len(every[8].strain) == int(np.sum(strain[:top] > 0.0))


def test_the_raw_curves_fetched_and_checked(tmp_path, monkeypatch):
    """The three files downloaded once, each checked against the MD5 sum that Zenodo
    publishes: a file of the right sum kept without a download, one of a wrong sum refused
    and removed."""
    payload = {file: f"curves of {file}".encode() for file in polyurethane.POLYURETHANE_FILES}
    sums = {file: hashlib.md5(data).hexdigest() for file, data in payload.items()}
    monkeypatch.setattr(polyurethane, "POLYURETHANE_FILES", sums)
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(payload[url.split("/")[-2]])

    monkeypatch.setattr(polyurethane.urllib.request, "urlopen", urlopen)
    paths = fetch_polyurethane_curves(tmp_path)
    assert [p.name for p in paths] == ["e1.npz", "e2.npz", "e3.npz"] and len(asked) == 3
    assert "zenodo.org/api/records/18617429/files/e1.npz/content" in asked[0]
    fetch_polyurethane_curves(tmp_path)
    assert len(asked) == 3  # all kept
    sums["e2.npz"] = "0" * 32
    with pytest.raises(OSError, match="MD5"):
        fetch_polyurethane_curves(tmp_path)
    assert not (tmp_path / "e2.npz").exists() and (tmp_path / "e1.npz").exists()


def test_the_reader_of_the_t_shaped_specimen(tmp_path):
    """Files like those of the record: the image 0 undeformed, the rows counted downwards,
    the displacements in pixels; the gradients, the scale, the held sides, and the law whose
    force was written found again."""
    h5py = pytest.importorskip("h5py")
    law = HyperelasticSheet({"c10": 1.2, "c01": 0.4})
    x, y = np.meshgrid(np.arange(100, 300, 5.0), np.arange(500, 900, 5.0))
    nodes = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)])
    stretch = np.linspace(1.0, 1.3, 7)
    scale = polyurethane.T_SPECIMEN["pixel"]
    with h5py.File(tmp_path / "TPS_2.hdf5", "w") as file:
        file["region/nodes"] = nodes
        for k, s in enumerate(stretch):
            u = np.column_stack([(s**-0.5 - 1) * nodes[:, 0], (s - 1) * (nodes[:, 1] - 900.0),
                                 0 * nodes[:, 0]])  # fmt: skip
            file[f"output/u/{k:05d}"] = u
    force = law.tension(stretch[1:]) * 200 * scale * 2.3
    np.savetxt(tmp_path / "force_vfm.csv", force, header="force [N]", comments="")
    test = polyurethane_field_test(tmp_path)
    assert test.gradients.shape == (6, 3200, 2, 2) and test.held == (True, False)
    assert test.thickness == 2.3 and test.length == pytest.approx(400 * scale)
    expected = np.array([np.diag([s**-0.5, s]) for s in stretch[1:]])
    np.testing.assert_allclose(test.gradients[:, 17], expected, atol=1e-9)
    half = polyurethane_field_test(tmp_path, every=2, held=(False, False))
    np.testing.assert_allclose(half.force, force[1::2])
    fit = identify_fields(HyperelasticSheet({"c10": 1.0, "c01": 1.0}), half)
    np.testing.assert_allclose(fit.values, [1.2, 0.4], rtol=1e-6)
    double = polyurethane_field_test(tmp_path, pixel=2 * scale, every=3, held=(False, False))
    fit = identify_fields(HyperelasticSheet({"c10": 1.0, "c01": 1.0}), double)
    np.testing.assert_allclose(fit.values, [0.6, 0.2], rtol=1e-6)


# -- held-out groups and the stable range ---------------------------------------------------


def test_models_scored_on_the_groups_they_did_not_see():
    """Each group scored by the model fitted on the others: one item at a time by default,
    or groups by key or by a function of the item, in the order of their first item; the
    model never sees the items that score it."""
    items = [1.0, 2.0, 4.0, 7.0]
    seen = []

    def fit(some):
        seen.append(list(some))
        return float(np.mean(some))

    def score(model, some):
        return abs(model - float(np.mean(some)))

    # leaving one out of n, the score is n / (n - 1) times the gap to the mean of all
    out = cross_validate(items, fit, score)
    assert out == pytest.approx({k: 4.0 / 3.0 * abs(x - 3.5) for k, x in enumerate(items)})
    assert seen == [[2.0, 4.0, 7.0], [1.0, 4.0, 7.0], [1.0, 2.0, 7.0], [1.0, 2.0, 4.0]]
    out = cross_validate(items, fit, score, groups=["x", "y", "x", "z"])
    assert list(out) == ["x", "y", "z"]
    assert out == pytest.approx({"x": 2.0, "y": 2.0, "z": 14.0 / 3.0})
    assert cross_validate(items, fit, score, groups=lambda x: x > 3.0) == {False: 4.0, True: 4.0}
    with pytest.raises(ValueError, match="one group per item"):
        cross_validate(items, fit, score, groups=["x", "y"])
    with pytest.raises(ValueError, match="two groups"):
        cross_validate(items, fit, score, groups=lambda x: 0)


def test_the_stable_range_of_a_uniaxial_response():
    """The stretch of the first maximum of a nominal stress: for the incompressible
    Mooney-Rivlin solid with C10 < 0 < C01, the root of λ⁴ + 2λ = 3 C01 / |C10| (1.2982 for
    the parameters of the virtual fields method), in closed form and by the law of
    morphoGen; the last stretch of a response that keeps rising; the curves checked."""
    c10, c01 = POLYURETHANE["virtual_fields"]["c10"], POLYURETHANE["virtual_fields"]["c01"]
    root = np.roots([1.0, 0.0, 0.0, 2.0, -3.0 * c01 / abs(c10)])
    root = float(root[(abs(root.imag) < 1e-12) & (root.real > 1.0)].real[0])
    assert root == pytest.approx(1.29821, abs=1e-5)
    lam = np.linspace(1.0, 2.0, 20001)
    closed = 2.0 * c10 * (lam - lam**-2) + 2.0 * c01 * (1.0 - lam**-3)
    assert stable_range(lam, closed) == pytest.approx(root, abs=1e-4)
    law = Hyperelasticity("mooney_rivlin", POLYURETHANE["virtual_fields"]).law(bulk=1e4)
    nominal = law.nominal_stress("uniaxial", lam, incompressible=True)
    assert np.allclose(nominal, closed, rtol=1e-6, atol=1e-9)
    assert stable_range(lam, nominal) == pytest.approx(root, abs=1e-4)
    assert stable_range(lam, lam - 1.0 / lam**2) == 2.0  # the neo-Hookean solid
    with pytest.raises(ValueError, match="same length"):
        stable_range(lam, closed[:-1])
    with pytest.raises(ValueError, match="increasing"):
        stable_range(lam[::-1], closed)


# -- the page of verification and validation -------------------------------------------------


def test_the_snippets_of_the_page_of_verification_and_validation():
    """docs/verification.md: the three grids of the beams of mortar give the observed order,
    the extrapolated peak and the band of the finest grid that the page states; the
    comparison of V&V 20 its error, uncertainty and interval, which holds zero at k = 2 and
    not at k = 1."""
    page = Path(__file__).resolve().parents[1] / "docs" / "verification.md"
    if not page.is_file():  # an installed package without its sources
        pytest.skip("the documentation is not here")
    text = page.read_text(encoding="utf-8")
    namespace: dict = {"__name__": "verification"}
    for block in re.findall(r"^```python\n(.*?)^```$", text, flags=re.M | re.S):
        exec(compile(block, str(page), "exec"), namespace)
    grids, result = namespace["grids"], namespace["result"]
    assert grids["order"] == pytest.approx(0.93, abs=0.005) and not grids["oscillating"]
    assert grids["extrapolated"] == pytest.approx(1709.0, abs=0.5)
    assert grids["gci"] == pytest.approx(0.035, abs=5e-4)
    assert result.error == pytest.approx(153.4)
    assert result.uncertainty == pytest.approx(103.0, abs=0.5)
    low, high = result.interval(2.0)
    assert low == pytest.approx(-52.0, abs=0.5) and high == pytest.approx(359.0, abs=0.5)
    assert result.consistent(2.0) and not result.consistent(1.0)


# -- the digital rock physics benchmark (Andrä et al. 2013) ------------------------------------


def test_digital_rocks_fetched_and_read(tmp_path, monkeypatch):
    """The files of the benchmark fetched from its supplement, each checked against its MD5
    sum (a wrong sum refused, the file removed), kept when already there; the Fontainebleau
    image read in the order of its axes (x fastest), the box and the centres of the sphere
    pack, and the pack itself: the union of its grains in its periodic box, its fraction
    that of its spheres where they do not overlap."""
    import gzip

    from morphogen.validation import digital_rocks as dr

    shape = (4, 3, 2)
    monkeypatch.setattr(dr, "FONTAINEBLEAU_SHAPE", shape)
    volume = np.arange(24, dtype=np.uint8).reshape(2, 3, 4) % 2  # (z, y, x) as stored
    centres = np.array([[2.0, 2.0, 2.0], [7.0, 7.0, 7.0], [2.0, 7.0, 7.0]])
    payload = {
        "segmented-exxon.raw.gz": gzip.compress(volume.tobytes()),
        "final_loc_cn1.dat": "\n".join(f"{x} {y} {z} 4" for x, y, z in centres).encode(),
        "Box_DIM.dat": b"Reference State: Lx:10.0 Ly:10.0 Lz:10.0\nRelaxed State: Lx:9 Ly:9 Lz:9\n",
    }
    sums = {name: (file, hashlib.md5(payload[file.split("/")[-1]]).hexdigest())
            for name, (file, _) in dr.RAW_FILES.items()}  # fmt: skip
    monkeypatch.setattr(dr, "RAW_FILES", sums)
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(payload[url.split("/")[-1]])

    monkeypatch.setattr(dr.urllib.request, "urlopen", urlopen)
    paths = dr.fetch_digital_rocks(tmp_path)
    assert len(asked) == 3 and "fkrzikalla/drp-benchmarks/master/images/" in asked[0]
    dr.fetch_digital_rocks(tmp_path)
    assert len(asked) == 3  # kept
    image = dr.fontainebleau(paths["fontainebleau"])
    assert image.shape == shape and image.spacing == (7.5e-6,) * 3 and not image.periodic
    assert np.array_equal(image.data, volume.transpose(2, 1, 0))
    assert dr.read_box(paths["sphere_box"]) == (10.0, 10.0, 10.0)
    read, coordination = dr.read_centres(paths["sphere_centres"])
    assert np.allclose(read, centres) and coordination.tolist() == [4, 4, 4]
    pack = dr.sphere_pack(paths["sphere_centres"], paths["sphere_box"], radius=1.5)
    assert pack.domain.periodic and tuple(pack.domain.lengths) == (10.0, 10.0, 10.0)
    fraction = pack.voxelize(shape=80).data.mean()
    assert fraction == pytest.approx(3 * 4 / 3 * math.pi * 1.5**3 / 1000.0, rel=0.02)
    sums["sphere_box"] = (sums["sphere_box"][0], "0" * 32)
    (tmp_path / "Box_DIM.dat").unlink()
    with pytest.raises(OSError, match="MD5"):
        dr.fetch_digital_rocks(tmp_path)
    assert not (tmp_path / "Box_DIM.dat").exists()


def test_digital_rocks_references():
    """The table of the paper: each mid-range and half-range those of the values of its
    codes, to the precision with which the table shows them (0.1, 1 mD)."""
    from morphogen.validation.digital_rocks import REFERENCES, spread

    for sample, props in REFERENCES.items():
        assert 0.1 < props["porosity"] < 0.4
        for name, ref in props.items():
            if name == "porosity":
                continue
            mid, half = spread(ref["codes"].values())
            shown = 1.0 if name == "permeability" else 0.1  # the precision of the values
            assert mid == pytest.approx(ref["M"], abs=shown), (sample, name)
            assert half == pytest.approx(ref["spread"], abs=shown / ref["M"] + 1e-3), (sample, name)
    from morphogen.validation.digital_rocks import LINDQUIST

    assert all(len(v) == 4 for v in LINDQUIST.values())  # the four blocks
    # as the paper states: the coordination rises from 3.37 to 3.75 with the porosity, the
    # channels shorten from 198 to 131 µm; its "15 %" block images at 18 %
    assert np.all(np.diff(LINDQUIST["coordination"]) > 0)
    assert np.all(np.diff(LINDQUIST["channel_length"]) < 0)
    assert LINDQUIST["image_porosity"][2] == pytest.approx(0.18)


def test_rock_properties_of_known_images():
    """The formation factor and the dry moduli of images whose answers are known: a layer
    of pores conducts along its plane as its fraction and not across it (F = 1/φ along x
    and y, infinite along z, the isotropic F that of the mean of the conductivities),
    mirrored or not; a rock without pores has the moduli of quartz. The image mirrored
    along an axis and its blocks; Arns et al.'s values interpolated within their bins."""
    from morphogen.image import VoxelImage
    from morphogen.validation import digital_rocks as dr

    data = np.ones((6, 6, 8), dtype=np.uint8)
    data[:, :, 2:4] = 0  # a layer of pores, 2 voxels of 8
    image = VoxelImage(data, spacing=(1.0, 1.0, 1.0), periodic=False)
    for boundary in ("periodic", "mirrored"):
        out = dr.formation_factor(image, boundary=boundary)
        assert out["porosity"] == pytest.approx(0.25)
        assert out["conductivity"] == pytest.approx([0.25, 0.25, 0.0], abs=1e-6)
        assert out["formation_factors"][:2] == pytest.approx([4.0, 4.0], rel=1e-5)
        assert out["formation_factors"][2] == math.inf
        assert out["formation_factor"] == pytest.approx(6.0, rel=1e-5)
    layer = dr.formation_factor(image, boundary="layer")["conductivity"]  # within 1/n
    assert 0.25 * (1 - 1 / 6) < layer[0] < 0.25 and layer[2] == 0.0
    brine = VoxelImage(np.zeros((5, 5, 5), dtype=np.uint8), spacing=(1.0, 1.0, 1.0))
    assert dr.formation_factor(brine, boundary="layer")["conductivity"] == pytest.approx([1.0] * 3)
    with pytest.raises(ValueError, match="boundary"):
        dr.formation_factor(image, boundary="open")
    solid = VoxelImage(np.ones((4, 4, 4), dtype=np.uint8), spacing=(1.0, 1.0, 1.0))
    moduli = dr.dry_moduli(solid)
    assert moduli["porosity"] == 0.0
    assert moduli["bulk_modulus"] == pytest.approx(37.0, rel=1e-6)
    assert moduli["shear_modulus"] == pytest.approx(44.0, rel=1e-6)
    twice = dr.mirrored(image, 2)
    assert twice.shape == (6, 6, 16) and twice.periodic
    assert np.array_equal(np.asarray(twice.data)[:, :, 8:], data[:, :, ::-1])
    blocks = dr.subsamples(image, 2)
    assert len(blocks) == 8 and all(b.shape == (3, 3, 4) and b.periodic for b in blocks)
    assert sum(np.asarray(b.data).sum() for b in blocks) == data.sum()
    with pytest.raises(ValueError, match="divisions"):
        dr.subsamples(image, 7)
    at = dr.arns(0.150)
    assert at["formation_factor"] == pytest.approx(1.0 / 0.0311)
    assert (at["bulk_modulus"], at["shear_modulus"]) == (23.56, 25.42)
    assert dr.arns(0.1467)["bulk_modulus"] == pytest.approx(23.88, abs=0.01)
    with pytest.raises(ValueError, match="porosity"):
        dr.arns(0.25)


def test_the_permeability_of_a_layer_of_pores():
    """Plane layers of pores of 6 voxels in 10: ``φ h² / 12`` along them (Poiseuille), none across,
    whatever the refinement and the way to close the box; the unit is the millidarcy."""
    from morphogen.image import VoxelImage
    from morphogen.validation import digital_rocks as dr

    data = np.ones((4, 4, 10), dtype=np.uint8)
    data[:, :, 2:8] = 0
    image = VoxelImage(data, spacing=(2e-6,) * 3)
    exact = 0.6 * (6 * 2e-6) ** 2 / 12 / 9.869233e-16
    for boundary, refine in (("mirrored", 1), ("periodic", 2)):
        out = dr.permeability(image, boundary=boundary, refine=refine, tol=1e-5)
        assert out["porosity"] == pytest.approx(0.6) and out["refine"] == refine
        assert out["permeabilities"] == pytest.approx([exact, exact, 0.0], rel=0.02, abs=1e-3)
        assert out["permeability"] == pytest.approx(2 * exact / 3, rel=0.02)
    one = dr.permeability(image, axes=(1,), tol=1e-5)
    assert one["permeabilities"] == pytest.approx([exact], rel=0.02)
    with pytest.raises(ValueError, match="boundary"):
        dr.permeability(image, boundary="open")
    with pytest.raises(ValueError, match="refine"):
        dr.permeability(image, refine=0)


def test_the_permeability_between_layers_of_fluid():
    """A long slit between layers of fluid: that of Poiseuille less the losses at its two ends. A
    pore that leaves the image where it does not enter it is closed by the joined faces, open
    between the layers."""
    from morphogen.image import VoxelImage
    from morphogen.validation import digital_rocks as dr

    data = np.ones((60, 1, 12), dtype=np.uint8)
    data[:, :, 3:9] = 0
    slit = VoxelImage(data, spacing=(1e-6,) * 3)
    exact = 0.5 * 6e-6**2 / 12 / dr.MILLIDARCY
    found = [dr.permeability(slit, boundary="layer", axes=(0,), layers=n, tol=1e-4)["permeability"]
             for n in (15, 30)]  # fmt: skip
    assert 0.9 * exact < found[0] < exact
    assert found[1] == pytest.approx(found[0], rel=0.005)  # the fluid itself resists nothing
    bent = np.ones((40, 1, 12), dtype=np.uint8)
    bent[:20, :, 1:5] = bent[20:, :, 7:11] = bent[18:22, :, 1:11] = 0
    pore = VoxelImage(bent, spacing=(1e-6,) * 3)
    closed = dr.permeability(pore, boundary="periodic", axes=(0,), tol=1e-4)["permeability"]
    opened = dr.permeability(pore, boundary="layer", axes=(0,), tol=1e-4)["permeability"]
    assert abs(closed) < 1e-3 * opened


def test_the_castlegate_plug_read(tmp_path, monkeypatch):
    """The first slices of the plug out of its archive of several bzip2 streams, their voxels
    gathered by majority; an archive without the cube, or cut short, refused."""
    import bz2
    import tarfile

    from morphogen.validation import digital_rocks as dr

    side, rng = 9, np.random.default_rng(0)
    data = rng.integers(0, 2, (side,) * 3, dtype=np.uint8)
    monkeypatch.setattr(dr, "PLUG", {**dr.PLUG, "side": side})

    def archive(name, content):
        blob = io.BytesIO()
        with tarfile.open(fileobj=blob, mode="w") as out:
            member = tarfile.TarInfo("cube.raw")
            member.size = len(content)
            out.addfile(member, io.BytesIO(content))
        raw = blob.getvalue()
        half = len(raw) // 2
        (tmp_path / name).write_bytes(bz2.compress(raw[:half]) + bz2.compress(raw[half:]))
        return tmp_path / name

    image = dr.read_plug(archive("plug", data.tobytes()), slices=2, block=4)
    assert image.shape == (2, 2, 2) and image.spacing == (9e-6,) * 3
    share = data[4:8, 0:4, 4:8].sum()
    assert image.data[1, 0, 1] == (2 * share >= 64)
    with pytest.raises(ValueError, match="fewer"):
        dr.read_plug(tmp_path / "plug", slices=3, block=4)
    with pytest.raises(ValueError, match="no cube"):
        dr.read_plug(archive("other", b"1234"))
    payload = archive("whole", data.tobytes()).read_bytes()
    file = ("https://example.org/plug", len(payload), hashlib.sha256(payload).hexdigest())
    monkeypatch.setitem(dr.PLUG, "file", file)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "plug").write_bytes(payload)
    assert dr.fetch_plug(tmp_path / "data") == tmp_path / "data" / "plug"


# -- Mechanical MNIST (Lejeune 2020) ------------------------------------------------------------


def test_mechanical_mnist_fetched_and_read(tmp_path, monkeypatch):
    """The two archives of the benchmark fetched from OpenBU, checked against their MD5 sums
    and kept; the bitmaps and the reaction forces read from them without extracting them,
    the moduli on the grid of the section (y up)."""
    import zipfile

    from morphogen.validation import mechanical_mnist as mm

    bitmaps = np.arange(2 * 784).reshape(2, 784) % 256
    reactions = np.tile(np.arange(13) * 0.1, (2, 1))
    blobs = {}
    archives = (
        ("MNIST_input_files.zip", "MNIST_input_files/mnist_img_test.txt", bitmaps),
        ("FEA_rxnforce_results.zip", "FEA_rxnforce_results/summary_rxny_test_all.txt", reactions),
    )
    for name, member, table in archives:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr(member, "\n".join(" ".join(f"{v:g}" for v in row) for row in table))
            z.writestr("__MACOSX/" + member, "junk")
        blobs[name] = buffer.getvalue()
    sums = {key: (file, uuid, hashlib.md5(blobs[file]).hexdigest())
            for key, (file, uuid, _) in mm.RAW_FILES.items()}  # fmt: skip
    monkeypatch.setattr(mm, "RAW_FILES", sums)
    by_uuid = {uuid: blobs[file] for file, uuid, _ in sums.values()}
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(by_uuid[url.split("/")[-2]])

    monkeypatch.setattr(mm.urllib.request, "urlopen", urlopen)
    paths = mm.fetch_mechanical_mnist(tmp_path)
    assert len(asked) == 2 and asked[0].startswith(
        "https://open.bu.edu/server/api/core/bitstreams/"
    )
    mm.fetch_mechanical_mnist(tmp_path)
    assert len(asked) == 2  # kept
    read = mm.read_bitmaps(paths["images"])
    assert read.shape == (2, 28, 28) and np.array_equal(read.reshape(2, -1), bitmaps)
    assert np.allclose(mm.read_reactions(paths["reactions"], rows=1), reactions[:1])
    e = mm.moduli(read[0])
    assert e[0, 27] == pytest.approx(1 + 99 * read[0, 0, 0] / 255)  # the top left pixel
    with pytest.raises(ValueError, match="no member"):
        mm.read_reactions(paths["reactions"], axis="x")


def test_mechanical_mnist_reaction_closed_forms():
    """The block of a uniform bitmap pulled by its top, Poisson's ratio 0: the reaction ``E d
    W / L`` exactly, linear in the modulus (1 and 100); Poisson's ratio 0.3: between the plane
    strain of a free strip, ``E / (1 - nu^2)``, and that of a confined one, ``(1 - nu) E / ((1
    + nu)(1 - 2 nu))``; the pixels divided, the same."""
    from morphogen.validation.mechanical_mnist import uniaxial_reaction

    black, white = np.zeros((28, 28)), np.full((28, 28), 255.0)
    assert uniaxial_reaction(black, 0.01, refine=1, poisson=0.0) == pytest.approx(0.01, rel=1e-8)
    assert uniaxial_reaction(white, 0.01, refine=1, poisson=0.0) == pytest.approx(1.0, rel=1e-8)
    f = uniaxial_reaction(black, 0.01, refine=2)
    nu = 0.3
    assert 0.01 / (1 - nu**2) < f < 0.01 * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    digit = np.zeros((28, 28))
    digit[6:22, 12:16] = 255.0  # a stiff bar along the pull, in series with the ends
    assert f < uniaxial_reaction(digit, 0.01, refine=1) < 2 * f


def _r_data(objects: dict) -> bytes:
    """An R data file (``save()``, format 3, XDR) of named objects: logical matrices,
    reals, strings and named lists, as R writes them (a few references to symbols)."""
    import struct

    out = [b"RDX3\nX\n", struct.pack(">3i", 3, 263425, 197888), struct.pack(">i", 5), b"UTF-8"]
    symbols: list[str] = []

    def i(v):
        out.append(struct.pack(">i", v))

    def char(text):
        i(0x00040009)
        data = text.encode()
        i(len(data))
        out.append(data)

    def symbol(name):
        if name in symbols:  # a reference to the symbol already written
            i(((symbols.index(name) + 1) << 8) | 0xFF)
            return
        symbols.append(name)
        i(1)
        char(name)

    def attributes(pairs):
        for tag, value in pairs.items():
            i(0x00000402)  # a pairlist node with a tag
            symbol(tag)
            item(value)
        i(254)

    def item(value, attrs=None):
        attr_flag = (1 << 9) if attrs else 0
        if isinstance(value, dict):
            i(19 | attr_flag | (1 << 9))
            i(len(value))
            for v in value.values():
                item(v)
            attributes({**(attrs or {}), "names": list(value)})
            return
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            i(16 | attr_flag)
            i(len(value))
            for v in value:
                char(v)
        elif isinstance(value, np.ndarray) and value.dtype == bool:
            dim = None
            if value.ndim == 2:
                dim, value = value.shape, value.T.ravel()  # by columns
                attrs = {**(attrs or {}), "dim": np.array(dim, dtype=np.int32)}
                attr_flag = 1 << 9
            i(10 | attr_flag)
            i(len(value))
            out.append(value.astype(">i4").tobytes())
        elif isinstance(value, np.ndarray) and value.dtype.kind == "i":
            i(13 | attr_flag)
            i(len(value))
            out.append(value.astype(">i4").tobytes())
        else:
            value = np.atleast_1d(np.asarray(value, dtype=float))
            i(14 | attr_flag)
            i(len(value))
            out.append(value.astype(">f8").tobytes())
        if attrs:
            attributes(attrs)

    for name, value in objects.items():
        i(0x00000402)
        symbol(name)
        item(value)
    i(254)
    return b"".join(out)


def test_heather_read_without_r(tmp_path, monkeypatch):
    """Diggle's heather from the archive of spatstat.data: R's data file read without R (a
    named list of windows, their logical masks stored by columns), each version an image
    of the plane one pixel thick, x along the columns of the mask; the archive fetched
    from CRAN and checked against its MD5 sum (kept when already there, a wrong sum
    refused, the second URL tried)."""
    import bz2
    import tarfile

    from morphogen.validation import heather as hv

    mask = np.array([[True, False, False], [True, True, False]])  # rows along y
    window = {"type": "mask", "xrange": [0.0, 1.5], "yrange": [0.0, 1.0], "units": ["metre"],
              "xstep": 0.5, "ystep": 0.5, "m": mask}  # fmt: skip
    raw = _r_data({"heather": {"coarse": window, "medium": window, "fine": window}})
    objects = hv.read_rdata(bz2.compress(raw))
    assert np.array_equal(objects["heather"]["coarse"]["m"], mask)
    assert objects["heather"]["fine"]["type"] == ["mask"]
    member = tmp_path / "heather.rda"
    member.write_bytes(bz2.compress(raw))
    archive = tmp_path / "src" / hv.ARCHIVE
    archive.parent.mkdir()
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(member, arcname=hv.MEMBER)
    payload = archive.read_bytes()
    monkeypatch.setattr(hv, "MD5", hashlib.md5(payload).hexdigest())
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        if url == hv.URLS[0]:
            raise OSError("moved to the archive")
        return io.BytesIO(payload)

    monkeypatch.setattr(hv.urllib.request, "urlopen", urlopen)
    path = hv.fetch_heather(tmp_path / "data")
    assert asked == list(hv.URLS) and path.read_bytes() == payload
    hv.fetch_heather(tmp_path / "data")
    assert len(asked) == 2  # kept
    image = hv.heather(path, "medium")
    assert image.shape == (3, 2, 1) and image.spacing[:2] == (0.5, 0.5)
    assert image.data[:, :, 0].tolist() == [[1, 1], [0, 1], [0, 0]]  # (x, y)
    with pytest.raises(ValueError, match="resolution"):
        hv.heather(path, "huge")
    monkeypatch.setattr(hv, "MD5", "0" * 32)
    path.unlink()
    with pytest.raises(OSError, match="MD5"):
        hv.fetch_heather(tmp_path / "data")
    assert not path.exists()
    with pytest.raises(ValueError, match="R data"):
        hv.read_rdata(b"not R")
