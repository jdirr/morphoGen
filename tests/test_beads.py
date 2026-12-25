"""Printed beads (morphogen.models.beads, morphogen.printing.beads): the section of a bead,
the distance to one, the volume fractions of the cells against their closed forms, their
stiffness against the exact modulus along the beads, the periods of the patterns, and the
solid of a toolpath and of its G-code."""

import math

import numpy as np
import pytest
from tests.test_toolpaths import FFF, solid

import morphogen as mg
from morphogen.homogenization.apparent import homogenize
from morphogen.homogenization.materials import VOID, Material
from morphogen.homogenization.postprocess import engineering_constants
from morphogen.models.base import Microstructure
from morphogen.models.beads import (
    BeadStructure,
    PrintedBeads,
    bead_area,
    bead_width,
    rounding_for_voids,
)
from morphogen.printing import printed_solid, toolpath

BOX = mg.Domain(size=(4.0, 3.0, 2.0), periodic=False, unit="mm")


def one(rounding=1.0, **kwargs) -> BeadStructure:
    return BeadStructure(BOX, [[1.0, 1.5, 1.0]], [[3.0, 1.5, 1.0]], 0.8, 0.4, rounding=rounding,
                         **kwargs)  # fmt: skip


def test_section_of_a_bead():
    assert bead_area(0.5, 0.2, 0.0) == pytest.approx(0.1)
    assert bead_area(0.5, 0.2, 1.0) == pytest.approx(0.2 * 0.3 + math.pi * 0.01)
    assert bead_width(bead_area(0.5, 0.2, 0.7), 0.2, 0.7) == pytest.approx(0.5)
    assert rounding_for_voids(1 - bead_area(0.5, 0.2, 0.6) / 0.1, 0.5, 0.2) == pytest.approx(0.6)
    with pytest.raises(ValueError, match="at most"):
        rounding_for_voids(0.2, 0.5, 0.2)
    with pytest.raises(ValueError, match="too small"):
        bead_width(0.001, 0.2)


def test_distance_to_a_bead():
    bead = one()
    points = [[2.0, 1.5, 1.0], [2.0, 1.5, 1.5], [2.0, 2.5, 1.0], [3.9, 1.5, 1.0], [2, 2.1, 1.3]]
    corner = math.hypot(0.6 - 0.2, 0.3) - 0.2  # from the axis of the rounded side
    assert np.allclose(bead.level_set_at(points), [-0.2, 0.3, 0.6, 0.5, corner])
    assert bead.contains(points).tolist() == [True, False, False, False, False]
    sharp = one(rounding=0.0)
    assert np.allclose(sharp.level_set_at([[2, 2.1, 1.3]]), math.hypot(0.2, 0.1))


def test_volume_of_a_bead():
    bead = one()
    ends = 2 * math.pi * sum(  # half discs of the width of the section at each height
        w * 0.5 * (0.2 + math.sqrt(0.04 - z * z)) ** 2
        for z, w in [(0.4 * (k + 0.5) / 400 - 0.2, 0.4 / 400) for k in range(400)])  # fmt: skip
    exact = 2.0 * float(bead_area(0.8, 0.4)) + ends
    measured = bead.voxelize(voxel_size=0.02).data.mean() * BOX.volume
    assert measured == pytest.approx(exact, rel=5e-3)
    assert bead.deposited_volume() == pytest.approx(2.0 * float(bead_area(0.8, 0.4)))
    assert bead.summary()["segments"] == 1


def test_grids_points_labels_and_files_agree():
    bead = BeadStructure(BOX, [[1, 1, 0.5], [1, 0.5, 0.9]], [[3, 2, 0.5], [1, 2.5, 0.9]], 0.6, 0.4,
                         phase=[1, 2], names={1: "perimeter", 2: "infill"})  # fmt: skip
    image = bead.voxelize(voxel_size=0.1)
    points = bead.grid(voxel_size=0.1).center_points()
    assert np.array_equal(bead.phase_of(points), image.data.ravel())
    labels = bead.labels(voxel_size=0.1).data
    assert np.array_equal(bead.cell_phases[labels], image.data)
    assert bead.phase_names == {0: "void", 1: "perimeter", 2: "infill"}
    for phase in (0, 1, 2):
        values = bead.phase_level_set(phase, voxel_size=0.1).data
        assert np.array_equal(values <= 0, image.data == phase) or np.mean(
            (values <= 0) != (image.data == phase)) < 1e-3  # fmt: skip
    again = Microstructure.from_dict(bead.to_dict())
    assert np.array_equal(again.voxelize(voxel_size=0.1).data, image.data)
    # the axis 3 of the material of each segment lies along it
    from morphogen.orientations import euler_to_matrix

    axes = euler_to_matrix(bead.orientations[:2])[:, 2]
    along = (bead.end - bead.start) / np.linalg.norm(bead.end - bead.start, axis=1)[:, None]
    assert np.allclose(np.abs(np.einsum("ij,ij->i", axes, along)), 1.0)


@pytest.mark.parametrize("options", [
    {"angles": (0,)}, {"angles": (45, -45), "gap": 0.25}, {"angles": (0, 60, -60), "infill": 0.5},
    {"angles": (90,), "gap": -0.1}, {"pattern": "grid", "infill": 0.4},
    {"angles": (0,), "gap": 0.1, "stagger": 0.5, "rounding": 0.4},
])  # fmt: skip
def test_volume_fractions_of_the_cells(options):
    model = PrintedBeads(width=0.5, height=0.25, **options)
    cell = model.cell()
    image = model.generate(cell).voxelize(voxel_size=0.0125)
    assert image.data.mean() == pytest.approx(model.theory(cell)["volume_fraction"], abs=0.006)


@pytest.mark.parametrize("pattern", ["triangles", "trihexagon", "cubic", "quarter_cubic", "octet",
                                     "gyroid"])  # fmt: skip
def test_cells_of_the_patterns(pattern):
    model = PrintedBeads(width=0.4, height=0.2, pattern=pattern, infill=0.25)
    cell = model.cell()
    beads = model.generate(cell)
    laid = model.theory()["deposited_fraction"]
    assert beads.summary()["deposited_fraction"] == pytest.approx(laid, rel=0.03)
    # the crossings are laid twice: the solid is a little less than the material laid
    solid_part = beads.voxelize(voxel_size=0.04).data.mean()
    assert 0.8 * laid < solid_part < 1.03 * laid
    # the cell is periodic: the beads seen across its faces are those of two cells
    double = mg.Domain(size=tuple(2 * v for v in cell.size), periodic=True)
    rng = np.random.default_rng(0)
    points = rng.random((4000, 3)) * cell.lengths
    twice = model.generate(double)
    assert np.mean(beads.contains(points) != twice.contains(points)) < 0.01
    assert np.mean(beads.contains(points) != twice.contains(points + cell.lengths)) < 0.01


def test_boxes_that_do_not_fit():
    model = PrintedBeads(width=0.5, height=0.25, angles=(45, -45))
    with pytest.raises(ValueError, match="cell"):
        model.generate(mg.Domain(size=(1.0, 1.0, 0.5), periodic=True))
    with pytest.raises(ValueError, match="multiple of 2 layers"):
        model.generate(mg.Domain(size=(*model.cell().size[:2], 0.75), periodic=True))
    free = model.generate(mg.Domain(size=(1.3, 2.1, 0.6), periodic=False))
    assert free.summary()["layers"] == 3
    for bad in ({"pattern": "concentric"}, {"gap": 0.1, "infill": 0.5}, {"gap": -0.5},
                {"pattern": "grid", "gap": 0.1}, {"rounding": 1.2}, {"infill": 0.0},
                {"width": 0.1}, {"stagger": 0.123456}):  # fmt: skip
        with pytest.raises(ValueError):
            PrintedBeads(**({"width": 0.5, "height": 0.25} | bad))
    assert PrintedBeads.from_config(model.to_config()) == model


def _constants(model, voxel, cell=None):
    image = model.generate(cell or model.cell()).voxelize(voxel_size=voxel)
    out = homogenize(image, {0: VOID, 1: Material(young=1.0, poisson=0.35)},
                     properties=("stiffness",), tol=1e-5)  # fmt: skip
    return image.data.mean(), engineering_constants(out["stiffness.periodic"]["tensor"])


def test_stiffness_along_the_beads_is_their_fraction():
    """Prisms of one isotropic material, their sides free, share the strain along them: the
    modulus of the bundle is exactly their area fraction, and their Poisson's ratio stays."""
    for stagger in (0.0, 0.5):
        model = PrintedBeads(width=0.5, height=0.25, angles=(0,), stagger=stagger)
        _, ly, lz = model.cell().size
        fraction, e = _constants(model, 0.25 / 8, mg.Domain(size=(0.0625, ly, lz)))
        assert e["E1"] == pytest.approx(fraction, rel=1e-4)
        assert e["nu12"] == pytest.approx(0.35, abs=1e-3)
        assert e["E2"] < e["E1"] and e["E3"] < e["E1"]
    # sharp beads side by side leave nothing between them
    fraction, e = _constants(PrintedBeads(width=0.5, height=0.25, rounding=0.0), 0.0625)
    assert fraction == 1.0 and e["E1"] == pytest.approx(1.0) and e["E3"] == pytest.approx(1.0)


def test_the_solid_of_a_toolpath():
    path = toolpath(solid((8.0, 6.0, 0.8)), FFF, perimeters=1, infill=1.0, resolution=0.05)
    beads = printed_solid(path, separate=True)
    assert beads.phase_names == {0: "void", 1: "perimeter", 2: "infill"}
    assert np.allclose(beads.domain.lower, 0.0, atol=0.01)
    assert np.allclose(beads.domain.upper, (8.0, 6.0, 0.8), atol=0.01)
    assert beads.length() == pytest.approx(path.length(), rel=1e-6)
    fraction = np.mean(printed_solid(path).voxelize(voxel_size=0.05).data > 0)
    full = float(bead_area(0.45, 0.2)) / (0.45 * 0.2)
    assert full - 0.03 < fraction < full + 0.04
    # sparser, lighter; wider, heavier
    sparse = toolpath(solid((8.0, 6.0, 0.8)), FFF, perimeters=1, infill=0.3, pattern="grid")
    assert np.mean(printed_solid(sparse).voxelize(voxel_size=0.05).data) < 0.6 * fraction
    with pytest.raises(ValueError, match="extrusion"):
        printed_solid(toolpath(solid((1.0, 1.0, 0.1)), "pbf_lb_m"))


def test_the_solid_of_a_file_of_gcode(tmp_path):
    path = toolpath(solid((8.0, 6.0, 0.8)), FFF, perimeters=1, infill=0.4)
    file = path.write(tmp_path / "part.gcode", speed=40.0)
    given = printed_solid(file, width=0.45, height=0.2)
    direct = printed_solid(path, domain=given.domain)
    assert np.mean(given.voxelize(voxel_size=0.05).data
                   != direct.voxelize(voxel_size=0.05).data) < 6e-3  # fmt: skip
    # the filament pushed, w h per unit length, is the material laid
    beads = printed_solid(file)
    assert np.allclose(beads.height, 0.2)
    assert np.allclose(bead_area(beads.width, beads.height), 0.45 * 0.2, rtol=2e-3)
    assert beads.deposited_volume() == pytest.approx(0.45 * 0.2 * beads.length(), rel=1e-3)


def test_a_window_of_a_long_part_is_a_period():
    """A bar pulled along its beads: the window of a toolpath homogenizes to the fraction of
    its section that the beads fill, as the cell does."""
    pitch = 0.9
    path = toolpath(solid((40.0, 4.0, 0.4)), FFF, perimeters=1, infill=0.5, resolution=0.05)
    period = 2 * math.sqrt(2) * pitch
    window = mg.Domain(size=(period, 4.2, 0.4), origin=(10 * period / 2, -0.1, 0.0), periodic=True)
    beads = printed_solid(path, domain=window)
    points = np.random.default_rng(1).random((5000, 3)) * [period, 4.2, 0.4] + window.lower
    whole = printed_solid(path)
    assert np.mean(beads.contains(points) != whole.contains(points)) < 0.01
