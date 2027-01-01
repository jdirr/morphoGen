"""The micro-tensile specimen of IN625 of AM Bench 2022
(:mod:`morphogen.validation.ambench_microtensile`): its scan and its map read from a small
archive of their form, its mesh, the strengths of its grains, and the tension of it and of the
large bars."""

import io
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from morphogen.homogenization.laws import DuctileDamage
from morphogen.homogenization.nonlinear import ArcLength
from morphogen.validation import _remote
from morphogen.validation import ambench_microtensile as am

#: Two crystals by the Bunge angles (radians) whose edge and diagonal <111> lie along X, of
#: the lowest and the highest factors of Taylor among the simple directions
EDGE = (np.pi / 2, 0.0, 0.0)
DIAGONAL = (np.pi / 2 + np.arctan(np.sqrt(0.5)), 0.0, 0.0)


def _bar_of_voxels(count=60, depth=30, width=24, room=5):
    solid = np.zeros((count, depth + 2 * room, width + 2 * room), dtype=bool)
    solid[:, room : room + depth, room : room + width] = True
    solid[: count // 6, room : room + depth, room - 3 : room + width + 3] = True  # a fillet
    return solid


def test_the_mesh_of_a_scan_has_its_areas():
    solid = _bar_of_voxels()
    made = am.specimen(solid, (12, 4, 3), voxel=2.0)
    areas = 4.0 * solid.sum(axis=(1, 2))
    assert made.stations[[0, -1]] == pytest.approx([0.0, 2.0 * 59])
    assert made.areas[[0, 6, 12]] == pytest.approx(areas[[0, 30, 59]])
    assert made.mesh.volumes().sum() == pytest.approx(np.trapezoid(made.areas, made.stations))
    # a uniform stretch: its elongation, that over the length of a neck, and its widths
    made = replace(made, ends=(20.0, 100.0), area=400.0)
    elongation, stretch, widths = made.measure(made.mesh.nodes * np.array([0.1, -0.02, -0.03]))
    assert elongation == pytest.approx(0.1) and made.reach == pytest.approx(20 * am.REACH)
    assert stretch == pytest.approx(np.full(49, np.log(1.1)))
    assert widths == pytest.approx(np.full(49, 0.97))


def test_the_large_bar():
    made = am.bar((8, 2, 2))
    assert made.areas[0] == pytest.approx(made.area) and made.areas[-1] > 1.4 * made.area
    assert made.stations[-1] == pytest.approx(4740.0)
    assert np.all(np.asarray(made.mesh.upper)[1:] > made.mesh.nodes[:, 1:].max(axis=0))
    # an eighth: its first section is the middle of the neck, and moves with its image
    assert made.places[0] == 0.0 and made.reach == pytest.approx(am.REACH * 1958.4, rel=1e-3)
    x = made.mesh.nodes[:, 0]
    moved = np.column_stack([np.minimum(x, 100.0), 0 * x, 0 * x])
    first = np.interp(0.5 * made.reach, made.stations, np.minimum(made.stations, 100.0))
    assert made.measure(moved)[1][0] == pytest.approx(np.log1p(2 * first / made.reach))


def test_the_layers_under_the_face():
    face = np.random.default_rng(0).random((200, 40))
    assert np.array_equal(am.interior(face, 5), np.repeat(face[None], 5, axis=0))
    layers = am.interior(face, 8, 3, thickness=256.0, layer=64.0)
    assert layers.shape == (8, 200, 40) and layers.mean() == pytest.approx(face.mean())
    assert np.allclose(layers[0], face)  # half a layer: the first cell
    assert not np.allclose(layers[1], face) and np.allclose(layers[1], layers[2])
    assert np.array_equal(layers, am.interior(face, 8, 3, thickness=256.0, layer=64.0))
    assert not np.allclose(layers, am.interior(face, 8, 4, thickness=256.0, layer=64.0))
    # over the cells of a mesh: the means of the parts of the layers in each
    made = am.specimen(_bar_of_voxels(), (6, 4, 2))
    places = np.arange(0.5, 60.0)
    half = np.where(places < 30.0, 1.0, 2.0)[None, :, None] * np.ones((4, 1, 40))
    values = am.on_elements(made, places, half)
    centres = made.mesh.nodes[made.mesh.elements[:, :4]].mean(axis=1)[:, 0]
    assert np.allclose(values, np.where(centres < 29.5, 1.0, 2.0), atol=0.06)


HEADER = """# GRID: SqrGrid
# XSTEP: 0.250000
# YSTEP: 0.250000
# NCOLS_ODD: {columns}
# NCOLS_EVEN: {columns}
# NROWS: {rows}
"""


@pytest.fixture
def record(tmp_path, monkeypatch):
    """The record of a gauge of 60 images between others, and of a map of two grains, the
    metal between two bands that are not indexed."""
    image = pytest.importorskip("PIL.Image")
    solid = _bar_of_voxels()
    scan, chart = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(scan, "w") as archive:
        for k in range(70):
            # (the scratched end last)
            plane = solid[59 - (k - 4)] if 4 <= k < 64 else np.ones_like(solid[0])
            data = io.BytesIO()
            image.fromarray(plane.astype(np.uint8) * 255).save(data, "TIFF")
            archive.writestr(f"1_binarized/{k + 1:04d}.tif", data.getvalue())
    rows, columns = 4 * 30, 4 * 80
    lines = []
    for i in range(rows):
        for j in range(columns):
            angles = EDGE if j < columns // 2 else DIAGONAL
            sure = 0.9 if 4 * 4 <= i < 4 * 26 else 0.0
            lines.append("{:.5f} {:.5f} {:.5f} {:.3f} {:.3f} 1.0 {:.3f} 0 1 0.6".format(
                *angles, 0.25 * j, 0.25 * i, sure))  # fmt: skip
    with zipfile.ZipFile(chart, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("EBSD data/map.ang",
                         HEADER.format(rows=rows, columns=columns) + "\n".join(lines))  # fmt: skip
    asked = []

    def nested(url, member, *, block=0):
        asked.append(member)
        return zipfile.ZipFile(io.BytesIO({am.SCAN: scan, am.MAP: chart}[member].getvalue()))

    monkeypatch.setattr(_remote, "nested", nested)
    monkeypatch.setattr(am, "GAUGE", (4, 64))
    monkeypatch.setattr(am, "on_map", lambda places: np.asarray(places, dtype=float) + 10.0)
    return tmp_path / "record", solid, asked


def test_the_record_and_the_strengths_of_its_grains(record):
    folder, solid, asked = record
    paths = am.fetch(folder)
    found = am.read_scan(paths["scan"])
    assert np.array_equal(found, solid[:, 5:35, 2:32])  # cut to its box, the scratch first
    am.fetch(folder)
    assert len(asked) == 2  # nothing is read again
    places, values = am.strengths(paths["map"], count=10)
    assert values.shape == (len(places), 10) and places[1] - places[0] == 2.0
    soft, hard = 6**0.5 / am.BULK_FACTOR, None
    before, after = values[places < 28.0], values[places > 32.0]
    assert before == pytest.approx(np.full_like(before, soft), rel=1e-4)
    hard = after[0, 0]  # (<110> in the plane of the map: the highest factor, 3/2 √6)
    assert after == pytest.approx(np.full_like(after, hard), rel=1e-4)
    assert soft < hard <= 1.5 * 6**0.5 / am.BULK_FACTOR + 1e-6


def test_a_specimen_necks_where_its_grains_are_soft():
    """A bar of one section whose left part is 10 % softer, against the same bar of one
    metal: weaker, it necks there and earlier."""
    solid = np.ones((120, 20, 20), dtype=bool)
    made = am.specimen(solid, (10, 2, 2), voxel=1.0)
    made = replace(made, ends=(10.0, 110.0), area=400.0)
    centres = made.mesh.nodes[made.mesh.elements[:, :4]].mean(axis=1)[:, 0]
    soft = np.where(np.abs(centres - 36.0) < 12.0, 0.9, 1.0)
    graded = am.pull(made, soft, elongation=0.4, until=0.5, increments=25)
    whole = am.pull(made, elongation=0.12, until=None, increments=8)
    assert 24.0 <= graded.neck <= 48.0
    at, peak = graded.peak
    # (its soft part hardens less too: s σ(s p))
    assert 0.87 * 951 < peak < 0.95 * 951 and at < 0.2
    # before any neck, the curve of the metal: σ(ε) exp(-ε), within its elastic volume
    p = np.log1p(whole.elongation[-1]) - 0.007
    flow = am.ALLOY["yield"] + sum(q * (1 - np.exp(-b * p)) for q, b in am.ALLOY["hardening"])
    assert whole.stress[-1] == pytest.approx(flow / (1 + whole.elongation[-1]), rel=0.01)
    stretched = np.log1p(whole.elongation[-1])
    assert whole.necking[-1] == pytest.approx(np.full(41, stretched), abs=0.01)
    # what the neck has lost where it is asked for, and nothing past the end
    elongation, stress, width = graded.at_necking(0.4)
    assert at < elongation < graded.elongation[-1] and stress < peak
    # (several sections of the neck are equally thin: rounding picks the one whose width is given,
    # and only their mean tells how much the neck has narrowed)
    neck = graded.necking[-1] > 0.98 * graded.necking[-1].max()
    lost = [np.interp(elongation, graded.elongation, 1.0 - w) for w in graded.widths[:, neck].T]
    assert min(lost) - 1e-9 <= width <= max(lost) + 1e-9
    assert np.mean(lost) == pytest.approx(1 - np.exp(-0.2), abs=0.02)
    assert np.isnan(graded.at_necking(0.9)).all()


def test_the_law_is_that_of_the_large_bars():
    """The law fitted on the bars gives back their mean curve past yield, within 4 %, and at
    their elongation at the fracture the reduction of the area kept as :data:`FRACTURE`."""
    found = am.pull(am.bar((11, 4, 3)), elongation=0.75, until=0.9)
    curve = am.BAR_CURVE[am.BAR_CURVE[:, 0] > 0.025]
    computed = np.interp(curve[:, 0], found.elongation, found.stress)
    assert np.abs(computed / curve[:, 1] - 1.0).max() < 0.05
    assert found.peak[1] == pytest.approx(947.5, rel=0.01)
    necking = np.interp(am.BAR_FRACTURE[0], found.elongation, found.necking.max(axis=1))
    assert necking == pytest.approx(am.FRACTURE, abs=0.02)


def test_a_bar_pulled_into_its_fracture():
    """A coarse bar whose neck breaks by a nonlocal damage, along its arc length: once the
    damage starts the load falls while the neck goes on opening — never by the elastic
    unloading of the whole bar, which would leave its neck as it is (and which the path took,
    down to a compression, when it counted the plastic strain as given back)."""
    damage = DuctileDamage("lemaitre", S=1.0, threshold=0.6, closure=0.0, length=100.0,
                           residual=1e-3)  # fmt: skip
    found = am.pull(am.bar((4, 2, 2)), damage=damage, elongation=0.6, until=None, increments=40,
                    control=ArcLength(floor=0.6, largest=8), solver="direct")  # fmt: skip
    assert found.info["ended"] == "the stress below its floor"
    neck, top = found.necking.max(axis=1), int(np.argmax(found.stress))
    assert found.peak[1] == pytest.approx(952.0, rel=0.01)
    assert neck[-1] > neck[top] + 0.2 and np.all(np.diff(neck[top:]) > -0.01)
    assert 0.0 < found.stress[-1] < 0.6 * found.stress[top]


def test_the_measures_of_the_challenge():
    """The curve of the specimen bears out its largest stress and its elongations."""
    k = int(np.argmax(am.CURVE[:, 1]))
    assert am.CURVE[k, 1] == pytest.approx(am.MEASURED["strength"], abs=2.0)
    assert am.CURVE[k, 0] == pytest.approx(am.MEASURED["uniform"], abs=0.01)
    assert am.CURVE[-1, 0] == am.MEASURED["fracture"]
