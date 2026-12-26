"""The scans of printed lattices (validation.printed_lattices) on synthetic ones: a small cube of
struts whose surface moves by a known law about a known build direction, tilted, strained, blurred
and noisy, whose law, direction and strain the measure finds again; the surfaces moved by a law;
the files of the dataset, without the network; the seventeen measures shipped."""

from __future__ import annotations

import io
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import morphogen.validation.printed_lattices as pl
from morphogen.domain import Domain, Grid
from morphogen.lattices.asbuilt import AsBuilt
from morphogen.mesh.surface import SurfaceMesh

#: The law of the synthetic scans (mm) and their build direction in the axes of the design
LAW = AsBuilt(layer=0.0, coverage=(0.0, 0.0, 0.0), beads=0.0, offset=-0.04, dross=0.2,
              dross_exponent=3.0, build=(0.0, -1.0, 0.0))  # fmt: skip


def _struts(half: float, radius: float, spacing: float) -> pl.Design:
    """A cube of 2 x 2 x 2 body-centred cells of struts, cut at its sides."""
    count = int(np.ceil(2.0 * (half + 1.0) / spacing))
    side = count * spacing
    grid = Grid(Domain(size=(side,) * 3, origin=(-0.5 * side,) * 3), (count,) * 3)
    axis = -0.5 * side + (np.arange(count) + 0.5) * spacing
    x = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    distance = np.full(grid.shape, np.inf)
    middles = np.array([(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * half / 2
    for middle in middles:
        near = np.all(np.abs(x - middle) < half / 2 + 1.0, axis=-1)
        for diagonal in np.array([(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]) / np.sqrt(3.0):
            to = x[near] - middle
            along = np.clip(to @ diagonal, -half * np.sqrt(3.0) / 2, half * np.sqrt(3.0) / 2)
            away = np.linalg.norm(to - along[:, None] * diagonal, axis=1) - radius
            distance[near] = np.minimum(distance[near], away)
    box = np.abs(x).max(axis=-1) - half
    distance = np.maximum(np.minimum(distance, 5.0), box)
    return pl.Design(distance.astype(np.float32), grid, np.full(3, half))


@pytest.fixture(scope="module")
def design() -> pl.Design:
    return _struts(5.0, 0.6, 0.1)


def _scan(design, surface, *, turn, strain, voxel=0.1, noise=600.0, seed=0):
    """The grey levels of a scan (z, y, x) of the ``design`` moved by a law, the design turned by
    ``turn`` and stretched by ``1 + strain``."""
    count = int(np.ceil(2.0 * (design.half[0] * 1.55 + 0.5) / voxel))
    axis = (np.arange(count) - 0.5 * (count - 1)) * voxel
    x = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    at = (x @ turn.as_matrix()) @ np.linalg.inv(np.eye(3) + strain)
    distance = design.at(at)
    near = np.abs(distance) < 0.6
    if surface is not None:
        u = -design.normals(at[near]) @ surface.direction
        distance[near] -= surface.offset + surface.dross_at(u)
    grey = 12_000.0 + 36_000.0 / (1.0 + np.exp(np.clip(distance / (0.4 * voxel), -40.0, 40.0)))
    grey += np.random.default_rng(seed).normal(0.0, noise, len(grey))
    return np.rint(grey).astype(np.uint16).reshape((count,) * 3)


@pytest.fixture(scope="module")
def measured(design) -> dict:
    turn = Rotation.from_euler("zyx", (25.0, 12.0, -8.0), degrees=True)
    strain = np.diag([0.002, -0.001, 0.0])
    volume = _scan(design, LAW, turn=turn, strain=strain)
    return pl.measure(volume, 0.1, design) | {"turn": turn.as_matrix(), "volume": volume}


def test_the_law_and_the_build_direction_of_a_synthetic_scan_found_again(measured):
    """The direction is that of the build in the axes of the scan (the placement may be any of
    those that a cubic lattice allows); the offset, the dross and the exponent of the law, the
    translation apart, come back; the slope about the build explains far more than about the
    others."""
    profile, law = measured["profile"], measured["law"]
    build = measured["placement"].rotation.T @ profile.build
    assert build @ (measured["turn"] @ LAW.direction) > 0.999
    explained = sorted(profile.explained)
    assert explained[2] > 0.5 and explained[2] > 3.0 * explained[1]
    assert law["offset"] == pytest.approx(LAW.offset, abs=0.006)
    down = np.linspace(0.3, 0.85, 12)
    found = law["dross"] * down ** law["exponent"]
    assert np.allclose(found, LAW.dross_at(down), atol=0.015)
    assert law["residual"] < 0.006
    assert profile.share.sum() == pytest.approx(1.0) and np.all(np.diff(profile.u) > 0.0)


def test_the_placement_and_the_strain_of_a_synthetic_scan(design, measured):
    """The strain of the part is the opposite of the one that lays the scan on its design, known
    to 0.15 % on a cube of 1 cm: the law moves the surface by tens of micrometres, which the
    strain takes a part of. The residual falls when it is allowed; a point goes to its place."""
    placement = measured["placement"]
    assert placement.residuals[1] <= placement.residuals[0]
    part = np.sort(np.linalg.eigvalsh(-placement.strain))
    assert np.allclose(part, [-0.001, 0.0, 0.002], atol=1.6e-3)
    assert np.allclose(placement.rotation @ placement.rotation.T, np.eye(3), atol=1e-9)
    corner = placement.apply(np.zeros((1, 3)))
    assert np.abs(corner).max() < 0.2


def test_the_densities_and_the_threshold_of_a_synthetic_scan(design, measured):
    gas, metal = pl.grey_levels(measured["volume"])
    assert gas == pytest.approx(12_000.0, abs=1500.0) and metal == pytest.approx(
        48_000.0, abs=800.0
    )
    built, drawn = measured["densities"]
    assert drawn == pytest.approx(design.volume / 1000.0)
    # the mean deviation times the area of the surface is the volume gained
    assert built - drawn == pytest.approx(measured["mean"] * _area(design) / 1000.0, abs=0.004)
    assert 0.0 < measured["sharpness"] < 0.02


def test_the_cells_of_a_scan_laid_on_the_design(design, measured):
    """The scan read in the frame of its design holds the cells of the design moved by the law
    (seen in that frame) once the translation that the fit found with the law is taken back:
    the voxels that differ are few."""
    options = {name: measured[name] for name in ("level", "centre")}
    build, placement = measured["profile"].build, measured["placement"]
    placement = replace(placement, shift=placement.shift + measured["law"]["shift"] * build)
    scan = pl.scanned_image(measured["volume"], 0.1, placement, spacing=0.1, cells=1, **options)
    surface = LAW.replace(build=tuple(build))
    moved = pl.moved_image(design, surface, 0.1)
    drawn = pl.moved_image(design, None, 0.1)
    assert scan.data.shape == moved.data.shape == (50, 50, 50) and scan.periodic
    differ = np.mean(scan.data != moved.data)
    assert differ < 0.012 and differ < 0.6 * np.mean(scan.data != drawn.data)
    assert scan.data.mean() == pytest.approx(moved.data.mean(), abs=0.006)


def _area(design) -> float:
    h = 0.02
    inside = [float(np.clip(0.5 - (design.distance + s * h) / design.spacing, 0, 1).sum())
              for s in (-1.0, 1.0)]  # fmt: skip
    return (inside[0] - inside[1]) * design.spacing**3 / (2.0 * h)


def test_a_strained_scan_as_drawn_has_no_deviation(design):
    """No law: the strain alone is found, to 0.03 %, and no deviation is left."""
    strain = np.diag([0.002, -0.001, 0.0])
    # a little tilted, that the sides of the cube do not lie along rows of voxels
    turn = Rotation.from_euler("zyx", (5.0, 3.0, 2.0), degrees=True)
    volume = _scan(design, None, turn=turn, strain=strain, seed=3)
    points, inside, _ = pl.scan_surface(volume, 0.1)
    placement = pl.place(points, design)
    assert np.allclose(np.sort(np.linalg.eigvalsh(-placement.strain)), [-1e-3, 0, 2e-3], atol=3e-4)
    dev = pl.deviations(points, design, placement)
    assert abs(dev.mean) < 0.004 and np.std(dev.distance) < 0.02
    assert inside == pytest.approx(design.volume, rel=0.005)
    profile = pl.slope_profile(dev, build=(0.0, 0.0, 2.0))
    assert np.allclose(profile.build, (0.0, 0.0, 1.0)) and np.abs(profile.mean).max() < 0.02


def test_one_law_for_several_profiles():
    """Profiles of one law, each moved by its own translation: the law found, and their moves."""
    u = np.linspace(-0.95, 0.95, 20)
    moves = (-0.05, 0.02)
    law = -0.03 + 0.18 * np.maximum(u, 0.0) ** 2.5
    profiles = [
        pl.SlopeProfile(np.eye(3)[2], u, law + move * u, 0 * u, np.full(20, 0.05), (0.0, 0.0, 1.0))
        for move in moves
    ]
    found = pl.fit_law(profiles)
    assert found["offset"] == pytest.approx(-0.03) and found["dross"] == pytest.approx(0.18)
    assert found["exponent"] == 2.5 and np.allclose(found["shift"], moves)
    assert found["residual"] < 1e-12
    assert pl.fit_law(profiles[0])["shift"] == pytest.approx(-0.05)


def test_the_cells_of_a_design_moved_by_a_law(design):
    """A cell as drawn holds the density of the design; an offset adds its thickness times the
    area; the dross adds metal under the struts, along the build direction."""
    drawn = pl.moved_image(design, None, 0.1)
    assert drawn.data.shape == (50, 50, 50) and drawn.periodic
    whole = pl.moved_image(design, None, 0.1, cells=2)
    assert whole.data.shape == (100, 100, 100)
    assert drawn.data.mean() == pytest.approx(design.volume / 1000.0, abs=0.012)
    thick = pl.moved_image(design, LAW.replace(offset=0.05, dross=0.0), 0.1, level_set=True)
    thin = pl.moved_image(design, LAW.replace(offset=0.0, dross=0.0), 0.1, level_set=True)
    near = np.abs(thin.data) < 0.1
    assert np.allclose(thick.data[near], thin.data[near] - 0.05, atol=1e-5)
    built = pl.moved_image(design, LAW.replace(offset=0.0), 0.1)
    assert built.data.mean() > drawn.data.mean()


def test_the_design_of_a_surface_file(tmp_path):
    from morphogen.io.meshes import write_stl

    corners = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
             (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]  # fmt: skip
    write_stl(tmp_path / "box.stl", SurfaceMesh(7.0 + corners * (4.0, 3.0, 2.0), np.array(faces)))
    box = pl.read_design(tmp_path / "box.stl", spacing=0.1, margin=0.5)
    assert np.allclose(box.half, (2.0, 1.5, 1.0)) and box.volume == pytest.approx(24.0, rel=0.01)
    assert np.allclose(box.at([(2.2, 0.0, 0.0), (1.7, 0.0, 0.0)]), (0.2, -0.3), atol=0.01)
    assert np.allclose(box.normals([(0.0, 1.6, 0.0)]), (0.0, 1.0, 0.0), atol=0.01)


# -- the files, without the network -----------------------------------------------------------


def test_the_slices_of_a_scan_fetched_and_binned(tmp_path, monkeypatch):
    """One slice in two, averaged over squares of two pixels, from the folder whose name is
    misspelt in the dataset; the voxel from the resolution of the slices; not fetched twice."""
    tifffile = pytest.importorskip("tifffile")
    from morphogen.validation.materials_commons import PublishedFile

    rng = np.random.default_rng(0)
    planes = rng.integers(0, 60_000, (6, 9, 8), dtype=np.uint16)
    payload = {}
    for k, plane in enumerate(planes):
        buffer = io.BytesIO()
        tifffile.imwrite(buffer, plane, resolution=(25.4 / 0.03, 25.4 / 0.03), resolutionunit=2)
        payload[f"slice{k:04d}.tif"] = buffer.getvalue()
    asked = []

    def folder(dataset, path="/", *, timeout=1.0):
        assert dataset == 2723
        if path == "/316L":
            return [PublishedFile(2723, "/316L/Gryoid_35", 7), PublishedFile(2723, "/316L/x", 8)]
        assert path == "/316L/Gryoid_35/Slices"
        return [PublishedFile(2723, f"{path}/{n}", 1, 1, "a") for n in [*payload, "notes.txt"]]

    def content(file, *, timeout=1.0):
        asked.append(file.name)
        return payload[file.name]

    monkeypatch.setattr(pl, "folder", folder)
    monkeypatch.setattr(pl, "content", content)
    path = pl.fetch_scan(tmp_path, "316L", "gyroid", 35)
    volume, voxel = pl.read_scan(path)
    assert volume.shape == (3, 4, 4) and voxel == pytest.approx(0.06)
    assert np.allclose(volume[1], planes[2, :8].reshape(4, 2, 4, 2).mean(axis=(1, 3)), atol=0.51)
    assert sorted(asked) == ["slice0000.tif", "slice0002.tif", "slice0004.tif"]
    assert pl.fetch_scan(tmp_path, "316L", "Gyroid", 35) == path and len(asked) == 3
    with pytest.raises(ValueError, match="no such lattice"):
        pl.fetch_scan(tmp_path, "316L", "gyroid", 20)


def test_the_surface_drawn_fetched(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(pl, "fetch", lambda *a, **k: asked.append(a) or tmp_path / "x.stl")
    pl.fetch_design(tmp_path, "octet", 20)
    assert asked == [(2723, "/stl/binary/Octet_20_1.stl", tmp_path)]


# -- the measures shipped ---------------------------------------------------------------------


def test_the_measures_shipped():
    """The seventeen lattices: complete profiles, one build direction each, clearly the axis
    that explains the most; the laws those of the profiles; every steel its surface."""
    table = pl.measured_lattices()
    assert set(table) == set(pl.LATTICES) and len(table) == 17
    for key, row in table.items():
        assert len(row["u"]) == len(row["mean_um"]) == len(row["scatter_um"]) == 20, key
        assert sum(row["share"]) == pytest.approx(1.0, abs=2e-3)
        first, second = sorted(row["explained"])[::-1][:2]
        assert first > 1.5 * second, key
        assert np.linalg.norm(row["build"]) == pytest.approx(1.0, abs=2e-3)
        assert row["law"]["dross"] > 0.0, key
        built, drawn = row["core"]  # 4340 lighter than drawn, 316L heavier, in every lattice
        assert (0.90 < built / drawn < 0.98) if key[0] == "4340" else (1.03 < built / drawn < 1.2)
        assert drawn == pytest.approx(key[2] / 100.0, abs=0.012), key
        profile = pl.SlopeProfile(np.eye(3)[2], np.array(row["u"]), 1e-3 * np.array(row["mean_um"]),
                                  1e-3 * np.array(row["scatter_um"]), np.array(row["share"]),
                                  tuple(row["explained"]))  # fmt: skip
        law = pl.fit_law(profile)
        assert 1e3 * law["offset"] == pytest.approx(row["law"]["offset"], abs=1.0), key
    for alloy in ("316L", "4340"):
        surface = pl.steel_surface(alloy)
        assert surface.dross > 0.0 and surface.beads == 0.0 and surface.layer == 0.0
    with pytest.raises(ValueError, match="no lattice"):
        pl.steel_surface("Ti-6Al-4V")
    json.dumps(list(table.values()))
