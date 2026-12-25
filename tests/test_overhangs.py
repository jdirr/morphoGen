"""The channel and the overhang of NIST's Overhang Part X4 (morphogen.validation.overhangs):
the law fitted on the measured channel and its error on the face at 45°, the part as drawn, and
the whole chain on a synthetic scan: built by the model, meshed, moved, written and read."""

import math
import zipfile

import numpy as np
import pytest

from morphogen.printing import as_built_part
from morphogen.validation import overhangs


def test_the_law_fits_the_channels_and_gives_the_face():
    rows = overhangs.compare()
    assert [r["part"] for r in rows] == [1, 2, 3, 4]
    assert all(7.5 < r["rms"] < 10.0 for r in rows)
    assert all(65.0 < r["offset"] < 71.0 and -53.0 < r["walls"] < -24.0 for r in rows)
    assert all(210.0 < r["sink"] < 265.0 and 340.0 < r["dross"] < 400.0 for r in rows)
    assert all(-37.5 < r["height"] < -27.5 for r in rows)
    assert all(13.0 < abs(r["face_error"]) < 21.0 for r in rows)
    # an offset equal on every surface, or the dross alone, fit the channel worse
    even = overhangs.compare(in_plane=False)
    alone = overhangs.compare(sink=False)
    assert all(a["rms"] > r["rms"] for a, r in zip(even, rows, strict=True))
    assert all(a["rms"] > 2.5 * r["rms"] for a, r in zip(alone, rows, strict=True))
    assert all(r["sink"] == 0.0 for r in alone)
    # but the face at 45° does not tell the melt under the layers from the dross
    assert all(abs(a["face_error"]) < 22.0 for a in alone)
    process = overhangs.process()
    assert process.in_plane and process.layer == 0.02
    assert process.offset == pytest.approx(0.068, abs=0.001)
    assert process.sink == pytest.approx(0.237, abs=0.002)
    assert process.dross == pytest.approx(0.375, abs=0.003)
    assert process.dross_exponent == pytest.approx(11.1, abs=0.1)


def test_the_part_as_drawn():
    image = overhangs.drawn(0.1)
    solid = np.asarray(image.data) < 0
    channel = math.pi * overhangs.RADIUS**2 * overhangs.LENGTH
    opening = 0.5 * 4.0 * 4.0 * 3.0  # the triangle under the face at 45°, over the step
    assert image.shape == (90, 50, 50)
    assert solid.sum() * 1e-3 == pytest.approx(225.0 - channel - opening, rel=0.007)
    around = overhangs.drawn(0.1, margin=0.2)
    assert around.origin == (-0.2, -0.2, -0.2)
    assert not (np.asarray(around.data)[0] < 0).any()
    assert (np.asarray(around.data) < 0).sum() == solid.sum()


def test_a_synthetic_scan_gives_its_law_back(tmp_path):
    from scipy.spatial.transform import Rotation

    measure = pytest.importorskip("skimage.measure")
    process = overhangs.process().replace(layer=0.0)
    image = as_built_part(overhangs.drawn(0.05, margin=0.3), process, field="level_set")
    points, faces, _, _ = measure.marching_cubes(
        np.asarray(image.data, float), 0.0, spacing=image.spacing
    )
    points = points + np.asarray(image.origin) + 0.5 * np.asarray(image.spacing)
    turn = Rotation.from_rotvec([0.003, -0.002, 0.004]).as_matrix()
    corners = (points @ turn.T + [0.2, -0.1, -0.4])[faces]
    records = np.zeros(len(corners), overhangs._RECORD)
    records["corners"] = corners
    stl = bytes(80) + np.uint32(len(corners)).tobytes() + records.tobytes()
    (tmp_path / "scan.stl").write_bytes(stl)
    with zipfile.ZipFile(tmp_path / "scan.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("part/scan.stl", stl)
    scan = overhangs.read_scan(tmp_path / "scan.zip")
    same = overhangs.read_scan(tmp_path / "scan.stl", triangles=len(corners) // 2)
    assert scan.areas.sum() == pytest.approx(2.0 * same.areas.sum(), rel=0.01)
    measured = overhangs.offsets(overhangs.align(scan))
    assert measured.walls == pytest.approx((68.4, 68.4), abs=1.5)
    assert measured.floors == pytest.approx((0.0, 0.0), abs=1.5)
    fit = overhangs.calibrate(measured)
    assert fit.rms < 1.5 and abs(fit.height) < 1.5
    assert fit.surface.offset == pytest.approx(process.offset, abs=0.001)
    assert fit.surface.sink == pytest.approx(process.sink, abs=0.003)
    assert fit.surface.dross == pytest.approx(process.dross, rel=0.03)
    assert fit.surface.dross_exponent == pytest.approx(process.dross_exponent, rel=0.05)
    (row,) = overhangs.compare([measured])
    assert abs(row["face_error"]) < 6.0
    with pytest.raises(ValueError, match="binary STL"):
        (tmp_path / "text.stl").write_text("solid")
        overhangs.read_scan(tmp_path / "text.stl")
    with zipfile.ZipFile(tmp_path / "empty.zip", "w") as archive:
        archive.writestr("readme.txt", "nothing")
    with pytest.raises(ValueError, match="0 STL files"):
        overhangs.read_scan(tmp_path / "empty.zip")


def test_the_files_of_the_record(tmp_path):
    assert set(overhangs.FILES) == {"part1", "part2", "part3", "part4", "drawing"}
    assert all(len(sha) == 64 and size > 0 for _, size, sha in overhangs.FILES.values())
    with pytest.raises(ValueError, match="not a file of the record"):
        overhangs.fetch(tmp_path, "part5")
