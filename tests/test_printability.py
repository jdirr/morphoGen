"""The printability of parts by additive manufacturing (theory.md §147)."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen import pipeline
from morphogen.analysis.printability import DIRECTIONS, _overhangs, printability
from morphogen.config import ConfigError, load_config
from morphogen.image import VoxelImage
from morphogen.mesh.surface import surface_mesh
from morphogen.models.part import Part
from morphogen.models.tpms import TPMS

DOMAIN = mg.Domain(size=(10.0, 10.0, 10.0), periodic=False)


def _cylinder(n=64, axis=0):
    grid = DOMAIN.grid(n)
    c = grid.center_points()
    across = [a for a in range(3) if a != axis]
    phi = np.hypot(c[:, across[0]] - 5.0, c[:, across[1]] - 5.0) - 2.0
    return grid, phi.reshape(grid.shape)


def test_overhangs_of_a_horizontal_cylinder():
    """The faces of a horizontal cylinder within 45 degrees of straight down are a quarter
    of its side: the overhangs of its smooth surface tend to that share of its area off
    the plate; its terraced voxels show half of it, which the smoothed distance of a voxel
    image restores; built along its axis it has none."""
    lateral, caps = 2 * math.pi * 2 * 10, 2 * math.pi * 4
    expected = 0.25 * lateral / (lateral + caps)
    shares = []
    for n in (64, 128):
        grid, phi = _cylinder(n)
        surface = surface_mesh(VoxelImage.from_grid(phi.astype(np.float32), grid,
                                                    name="level_set"), closed=True)  # fmt: skip
        over, off = _overhangs(surface, 2, 1, 0.0, 45.0, 1e-6)
        shares.append(over / off)
    assert abs(shares[1] - expected) < abs(shares[0] - expected) < 0.02
    grid, phi = _cylinder(64)
    image = VoxelImage.from_grid((phi <= 0).astype(np.uint8), grid, name="phase")
    report = printability(image)
    assert report.overhang_fraction == pytest.approx(expected, abs=0.015)
    assert report.orientations["+x"] < 0.01 and report.best_build in ("+x", "-x")
    assert report.islands == 1 and not report.printable  # floating above the plate
    assert report.wall_median == pytest.approx(4.0, abs=0.5)


def test_islands_and_trapped_powder():
    """A plate with a cube standing on it hollowed by a closed cavity, and a floating
    cube: one island, one trapped void, not printable; built from the top, the plate is
    the island."""
    grid = DOMAIN.grid(40)
    c = grid.center_points().reshape(40, 40, 40, 3)
    data = np.zeros((40, 40, 40), np.uint8)
    data[:, :, :8] = 1  # the plate, 2 high
    data[(np.abs(c - [5, 5, 4]) < 2.0).all(axis=-1)] = 1  # a cube on the plate
    data[(np.abs(c - [5, 5, 4.5]) < 1.0).all(axis=-1)] = 0  # its closed cavity
    data[(np.abs(c - [2, 2, 8.5]) < 0.6).all(axis=-1)] = 1  # a floating cube
    report = printability(VoxelImage.from_grid(data, grid, name="phase"))
    assert report.components == 2 and report.islands == 1 and report.trapped_voids == 1
    assert 0 < report.island_fraction < 0.05
    assert report.trapped_fraction == pytest.approx(8.0 / (1000.0 - data.sum() / 64.0 - 8.0
                                                           + 8.0), rel=0.2)  # fmt: skip
    assert not report.printable and any("cavit" in w for w in report.warnings)
    top = printability(VoxelImage.from_grid(data, grid, name="phase"), build="-z")
    assert top.islands == 2  # nothing reaches the upper face: the plate and the cube float


def test_walls_holes_and_resolution():
    """A gyroid sheet: walls thinner than three voxels are flagged under-resolved, thin
    walls and narrow holes against the process; finer voxels resolve them."""
    model = TPMS(surface="gyroid", variant="sheet", volume_fraction=0.2, cell_size=5.0)
    micro = model.generate(DOMAIN)
    coarse = printability(micro, shape=40, min_wall=1.0, min_hole=10.0)
    assert coarse.under_resolved and coarse.thin_fraction > 0.5
    assert coarse.narrow_fraction == pytest.approx(1.0)
    assert any("refine" in w for w in coarse.warnings)
    fine = printability(micro, shape=128, min_wall=0.1)
    assert not fine.under_resolved and fine.thin_fraction == 0.0
    assert fine.wall_median == pytest.approx(coarse.wall_median, rel=0.5)
    assert set(fine.orientations) == set(DIRECTIONS)


def test_a_sandwich_part_is_printable():
    """A sandwich panel of a gyroid core between skins: built on its lower skin, no island
    and no trapped void; overhangs inside its core."""
    part = Part(infill={"type": "tpms", "surface": "gyroid", "variant": "sheet",
                        "volume_fraction": 0.25, "cell_size": 5.0}, skins=(1.0, 1.0))  # fmt: skip
    domain = mg.Domain(size=(10.0, 10.0, 6.0), periodic=False)
    report = printability(part.generate(domain), shape=(80, 80, 48))
    assert report.islands == 0 and report.trapped_voids == 0 and report.printable
    assert report.needs_supports
    assert "printable" in report.summary()


def test_in_a_run(tmp_path):
    """A run with the checks: the report of each realization and its columns; errors."""
    config = {
        "model": {"type": "tpms", "surface": "schwarz_p", "volume_fraction": 0.3,
                  "cell_size": 5.0},
        "domain": {"size": 10.0, "periodic": False},
        "voxels": {"shape": 32},
        "printability": {"min_wall": 0.5, "build": "+z"},
    }  # fmt: skip
    outdir = pipeline.run(load_config({**config, "outputs": {"directory": str(tmp_path)}}))
    reports = list(outdir.rglob("*_printability.json"))
    assert reports and json.loads(reports[0].read_text())["build"] == "+z"
    row = pipeline.read_rows(outdir / "results.csv")[0]
    assert "printability.printable" in row and "printability.overhang_fraction" in row
    for bad, message in (
        ({"build": "+w"}, "build"),
        ({"overhang_angle": 95}, "overhang_angle"),
        ({"min_wall": -1}, "min_wall"),
        ({"colour": "red"}, "colour"),
    ):
        with pytest.raises(ConfigError, match=message):
            load_config({**config, "printability": bad})
    with pytest.raises(ConfigError, match="voxel"):
        load_config({k: v for k, v in config.items() if k != "voxels"})
