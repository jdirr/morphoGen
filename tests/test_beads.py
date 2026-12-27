"""Printed beads (morphogen.models.beads, morphogen.printing.beads): the section of a bead,
the distance to one, the volume fractions of the cells against their closed forms, their
stiffness against the exact modulus along the beads, the periods of the patterns, and the
solid of a toolpath and of its G-code."""

import itertools
import math

import numpy as np
import pytest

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
from test_toolpaths import FFF, solid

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


BONDS = [{"bonded_width": 0.4, "bonded_height": 0.15}, {"bonded_width": 0.3},
         {"bonded_width": 0.5, "bonded_height": 0.25},
         {"bonded_height": 0.2, "rounding": 0.6}]  # fmt: skip


@pytest.mark.parametrize("bonds", BONDS)
@pytest.mark.parametrize("lines", [
    {"angles": (0,)}, {"angles": (0,), "stagger": 0.5}, {"angles": (45, -45)},
    {"angles": (0, 90), "gap": 0.25}, {"angles": (0,), "gap": -0.05},
])  # fmt: skip
def test_volume_fractions_of_bonded_beads(lines, bonds):
    model = PrintedBeads(width=0.5, height=0.25, **lines, **bonds)
    cell = model.cell()
    image = model.generate(cell).voxelize(voxel_size=0.0125)
    assert image.data.mean() == pytest.approx(model.theory(cell)["volume_fraction"], abs=0.006)
    without = PrintedBeads(width=0.5, height=0.25, rounding=model.rounding, **lines)
    assert model.theory()["volume_fraction"] >= without.theory()["volume_fraction"] - 1e-12
    assert np.all(image.data >= without.generate(cell).voxelize(voxel_size=0.0125).data)


def test_bonds_beside_the_flats():
    """What a bond fills: between two beads of a layer up to its height, over the width of
    one between two layers, and nothing on the free sides of the beads."""
    h, w = 0.25, 0.5
    ends = np.array([[[0, y, z], [2, y, z]] for y in (1.0, 1.5) for z in (0.5, 0.75)], dtype=float)
    ends[:, 1, 0] += 1.0
    options = {"rounding": 1.0, "bonded_width": 0.4, "bonded_height": 0.15}
    beads = BeadStructure(BOX, ends[:, 0], ends[:, 1], w, h, **options)
    plain = BeadStructure(BOX, ends[:, 0], ends[:, 1], w, h)
    joint, layers = [1.5, 1.25, 0.5 + 0.07], [1.5, 1.0 + 0.19, 0.625]
    points = [joint, [1.5, 1.25, 0.5 + 0.08], layers, [1.5, 1.0 + 0.21, 0.625],
              [1.5, 1.0 - 0.248, 0.5 + 0.07], [1.5, 1.0 - 0.19, 0.75 + 0.1249]]  # fmt: skip
    assert beads.contains(points).tolist() == [True, False, True, False, False, False]
    assert not plain.contains(points).any()
    # a path cut in two segments has no bond with itself
    cut = BeadStructure(
        BOX, [[1, 1.5, 1], [2, 1.5, 1]], [[2, 1.5, 1], [3, 1.5, 1]], w, h, **options
    )
    line = BeadStructure(BOX, [[1, 1.5, 1]], [[3, 1.5, 1]], w, h)
    assert np.array_equal(cut.voxelize(voxel_size=0.02).data, line.voxelize(voxel_size=0.02).data)
    again = Microstructure.from_dict(beads.to_dict())
    assert np.array_equal(
        again.voxelize(voxel_size=0.05).data, beads.voxelize(voxel_size=0.05).data
    )
    with pytest.raises(ValueError, match="bonded_width"):
        PrintedBeads(width=w, height=h, bonded_width=0.6)
    with pytest.raises(ValueError, match="bonded_height"):
        BeadStructure(BOX, ends[:, 0], ends[:, 1], w, h, bonded_height=-0.1)


def test_functions_and_labels_of_bonded_beads():
    """The functions of the phases have the signs of the image, each bead keeps its half of a
    bond, and no slope is above the bound given to the meshes."""
    start = [[0.5, 1.2, 0.5], [0.5, 1.7, 0.5], [2.0, 0.5, 0.75]]
    end = [[3.5, 1.2, 0.5], [3.5, 1.7, 0.5], [2.0, 2.5, 0.75]]
    beads = BeadStructure(BOX, start, end, 0.5, 0.25, phase=[1, 2, 2], bonded_width=0.4,
                          bonded_height=0.2)  # fmt: skip
    voxel = 0.02
    image, labels = beads.voxelize(voxel_size=voxel).data, beads.labels(voxel_size=voxel).data
    assert np.array_equal(beads.cell_phases[labels], image)
    for phase in (0, 1, 2):
        values = beads.phase_level_set(phase, voxel_size=voxel).data
        assert np.mean((values <= 0) != (image == phase)) < 2e-3
        for axis in range(3):  # near the surfaces
            step = np.abs(np.diff(values, axis=axis)) / voxel
            near = np.minimum(*(np.abs(np.delete(values, k, axis=axis)) for k in (0, -1)))
            assert step[near < 3 * voxel].max() <= beads.lipschitz + 0.01
    points = beads.grid(voxel_size=voxel).center_points()
    assert np.array_equal(beads.phase_of(points), image.ravel())
    bond = beads.contains([[1.0, 1.44, 0.59], [1.0, 1.46, 0.59]])
    assert bond.all()
    assert beads.label_of([[1.0, 1.44, 0.59], [1.0, 1.46, 0.59]]).tolist() == [0, 1]


def test_the_rounding_that_leaves_the_voids():
    model = PrintedBeads(width=0.5, height=0.25, angles=(0,))
    exact = rounding_for_voids(0.05, 0.5, 0.25)
    assert model.with_voids(0.05).rounding == pytest.approx(exact)
    bonded = PrintedBeads(width=0.5, height=0.25, bonded_width=0.4, bonded_height=0.15)
    found = bonded.with_voids(0.05)
    assert found.rounding > exact and found.bonded_width == 0.4
    assert found.theory()["volume_fraction"] == pytest.approx(0.95)
    with pytest.raises(ValueError, match="leave from"):
        bonded.with_voids(0.2)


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


def test_the_bonds_of_a_toolpath():
    """The paths of a part: more solid with wider bonds, within the envelope of the beads."""
    path = toolpath(solid((3.0, 3.0, 0.8)), FFF, unit="mm", infill=0.5, pattern="grid")
    plain = printed_solid(path)
    width, height = plain.width.max(), plain.height.max()
    some = printed_solid(path, bonded_width=0.8 * width, bonded_height=0.5 * height)
    whole = printed_solid(path, bonded_width=10 * width, bonded_height=10 * height)
    assert np.array_equal(whole.bonds()[0], whole.width)  # at most the size of each bead
    images = [np.asarray(b.voxelize(voxel_size=0.02).data) for b in (plain, some, whole)]
    assert np.all(images[1] >= images[0]) and np.all(images[2] >= images[1])
    assert images[0].mean() < images[1].mean() < images[2].mean()
    sharp = printed_solid(path, rounding=0.0).voxelize(voxel_size=0.02).data
    assert np.all(images[2] <= sharp)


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


def _gcode(folder, moves, filament=1.75):
    """A file of G-code of ``(z, points, width, height)`` paths in turn, the section of whose
    beads has half-round sides."""
    lines, section = ["G21", "G90", "M83"], 0.25 * math.pi * filament**2
    for z, points, width, height in moves:
        points = np.asarray(points, dtype=float)
        lines.append(f"G0 X{points[0, 0]:.4f} Y{points[0, 1]:.4f} Z{z:.4f}")
        for a, b in itertools.pairwise(points):
            pushed = float(np.linalg.norm(b - a)) * float(bead_area(width, height)) / section
            lines.append(f"G1 X{b[0]:.4f} Y{b[1]:.4f} E{pushed:.6f}")
    file = folder / "file.gcode"
    file.write_text("\n".join(lines) + "\n")
    return file


def _layer(z, height, turned, width=0.4, pitch=0.4):
    """Lines side by side over a square of 6 mm, along x or y."""
    lines = []
    for v in np.arange(5.0, 11.0, pitch):
        line = np.array([[5.0, v], [11.0, v]])
        lines.append((z, line[:, ::-1] if turned else line, width, height))
    return lines


@pytest.mark.parametrize("heights", [(0.3, 0.2, 0.2, 0.2), (0.2, 0.1, 0.1), (0.1, 0.2, 0.2),
                                     (0.2, 0.2, 0.12, 0.08, 0.2)])  # fmt: skip
def test_layers_of_several_heights_in_gcode(tmp_path, heights):
    """Each bead goes down to the layer below, the first to the bed."""
    tops, moves = np.cumsum(heights), []
    for k, (top, height) in enumerate(zip(tops, heights, strict=True)):
        moves += _layer(top, height, k % 2)
    beads = printed_solid(_gcode(tmp_path, moves))
    assert np.allclose(beads.width, 0.4, atol=2e-3)
    assert np.allclose(np.unique(beads.height.round(4)), np.unique(heights), atol=2e-4)
    assert beads.domain.lower[2] == pytest.approx(0.0, abs=1e-6)


def test_what_else_a_file_of_gcode_holds(tmp_path):
    """A line to purge the nozzle higher than the first layer, sparse lines, a bridge, a part
    above the bed, and a path that pushes too little to fill its layer."""
    part = [m for k in range(4) for m in _layer(0.2 * (k + 1), 0.2, k % 2, pitch=1.6)]
    purge = [(0.3, [[1.0, 1.0], [1.0, 15.0]], 0.5, 0.3)]
    bridge = [(0.8, [[11.0, 11.5], [15.0, 11.5]], 0.4, 0.2)]
    beads = printed_solid(_gcode(tmp_path, purge + part + bridge))
    assert beads.height[0] == pytest.approx(0.3) and beads.width[0] == pytest.approx(0.5, abs=2e-3)
    assert np.allclose(beads.height[1:], 0.2) and np.allclose(beads.width[1:], 0.4, atol=2e-3)
    high = [(z + 5.0, *rest) for z, *rest in part]
    assert np.allclose(printed_solid(_gcode(tmp_path, high)).height, 0.2)
    # a third of the section of a round bead: a strand of this section on the layer below
    thin = (0.8, [[5.0, 5.2], [11.0, 5.2]], 0.2, 0.2)
    file = _gcode(tmp_path, [*part, thin])
    text = file.read_text().splitlines()
    pushed = float(text[-1].split("E")[1]) / 3.0
    file.write_text("\n".join([*text[:-1], f"{text[-1].split('E')[0]}E{pushed:.6f}"]) + "\n")
    beads = printed_solid(file)
    area = float(bead_area(0.2, 0.2)) / 3.0
    assert float(bead_area(beads.width[-1], beads.height[-1])) == pytest.approx(area, rel=1e-3)
    assert beads.width[-1] == pytest.approx(beads.height[-1])
    assert beads.start[-1, 2] - 0.5 * beads.height[-1] == pytest.approx(0.6)


def test_an_infill_every_other_layer_in_gcode(tmp_path):
    """Lines twice as high as the perimeters between which they lie, their ends on them."""
    moves, square = [], np.array([[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]], dtype=float)
    for k in range(1, 7):
        moves.append((0.2 * k, square, 0.4, 0.2))
        if k % 2 == 0:
            for v in np.arange(2.0, 20.0, 2.0):
                line = np.array([[0.0, v], [20.0, v]])
                moves.append((0.2 * k, line[:, ::-1] if k % 4 else line, 0.5, 0.4))
    beads = printed_solid(_gcode(tmp_path, moves))
    walls = np.isclose(beads.width, 0.4, atol=5e-3)
    assert walls.sum() == 6 * 4 and np.allclose(beads.height[walls], 0.2)
    assert np.allclose(beads.width[~walls], 0.5, atol=5e-3)
    assert np.allclose(beads.height[~walls], 0.4)


def test_sparse_lines_in_thin_layers_of_gcode(tmp_path):
    """Lines that cross those of the layer below over less than a twentieth of their length do
    not rest on the layer under it, nor does the skin above them."""
    moves, tops = [], 0.1 * np.arange(1, 6)
    for k, top in enumerate(tops):
        pitch = 0.4 if k == 4 else 8.0  # a solid layer on lines at 5 %
        for v in np.arange(0.5 * pitch, 32.0, pitch):
            line = np.array([[0.0, v], [32.0, v]])
            moves.append((top, line[:, ::-1] if k % 2 else line, 0.4, 0.1))
    beads = printed_solid(_gcode(tmp_path, moves))
    assert np.allclose(beads.height, 0.1, atol=1e-3) and np.allclose(beads.width, 0.4, atol=5e-3)


def test_beads_much_wider_than_high_in_gcode(tmp_path):
    moves = [m for k in range(4) for m in _layer(0.05 * (k + 1), 0.05, k % 2, 1.2, 1.2)]
    beads = printed_solid(_gcode(tmp_path, moves))
    assert np.allclose(beads.height, 0.05, atol=1e-3) and np.allclose(beads.width, 1.2, atol=0.01)


@pytest.mark.parametrize("raised", [0.15, 5.0])
def test_a_part_above_the_bed_in_gcode(tmp_path, raised):
    """Its first layer, higher than the others, hangs: as wide as the beads above it, also over
    a raft of wider lines."""
    moves = _layer(raised + 0.3, 0.3, 0)
    for k in range(3):
        moves += _layer(raised + 0.5 + 0.2 * k, 0.2, (k + 1) % 2)
    beads = printed_solid(_gcode(tmp_path, moves))
    first = np.isclose(beads.start[:, 2] + 0.5 * beads.height, raised + 0.3)
    assert np.allclose(beads.height[first], 0.3, atol=2e-3)
    assert np.allclose(beads.height[~first], 0.2, atol=1e-3)
    raft = [m for k in range(2) for m in _layer(0.3 * (k + 1), 0.3, k % 2, 0.8, 1.2)]
    part = [m for k in range(3) for m in _layer(1.0 + 0.2 * k, 0.2, k % 2, 0.4, 1.6)]
    beads = printed_solid(_gcode(tmp_path, raft + part))
    assert np.allclose(beads.width, [0.8] * len(raft) + [0.4] * len(part), atol=0.01)


def test_a_spiral_of_gcode(tmp_path):
    """A wall in one path that rises all the time: as high as a turn."""
    turn = np.linspace(0.0, 2 * np.pi, 101)
    ring = np.stack([10 + 5 * np.cos(turn), 10 + 5 * np.sin(turn)], axis=1)
    lines = _gcode(tmp_path, [(0.2, ring, 0.4, 0.2)]).read_text().splitlines()
    pushed = float(lines[-1].split("E")[1])
    for k in range(3 * 100):  # three turns after the first layer
        x, y = ring[(k + 1) % 100]
        lines.append(f"G1 X{x:.4f} Y{y:.4f} Z{0.2 + 0.002 * (k + 1):.4f} E{pushed:.6f}")
    file = tmp_path / "spiral.gcode"
    file.write_text("\n".join(lines) + "\n")
    beads = printed_solid(file)
    late = beads.start[:, 2] > 0.4  # the first turn grows from nothing
    assert late.sum() > 150
    assert np.allclose(beads.height[late], 0.2, atol=5e-3)
    assert np.allclose(beads.width[late], 0.4, atol=0.02)
    top = beads.start[:, 2] + 0.5 * beads.height  # it climbs all along, not turn by turn
    assert np.allclose(top[100:], 0.2 + 0.002 * np.arange(1, 301), atol=1e-6)


@pytest.mark.parametrize("pattern", ["cubic", "quarter_cubic", "octet", "gyroid"])
def test_every_cell_holds_its_pattern(pattern):
    for infill in (0.15, 0.4, 0.6, 1.0):
        for height in (0.1, 0.2, 0.3):
            model = PrintedBeads(width=0.4, height=height, pattern=pattern, infill=infill)
            assert model.generate(model.cell()).n_segments > 0
    exact = PrintedBeads(width=0.4, height=0.2, pattern="cubic", tolerance=1e-9)
    with pytest.raises(ValueError, match="no whole number of layers"):
        exact.cell()


def test_stagger_between_layers_of_a_repeated_direction():
    """The second of two layers along x shifts over the first, as those of other turns do."""
    model = PrintedBeads(width=0.5, height=0.25, angles=(0, 0, 90), stagger=0.5, infill=0.5)
    beads = model.generate(model.cell())
    rows = [np.unique(np.mod(beads.start[np.isclose(beads.start[:, 2], z), 1], 1.0).round(6))
            for z in (0.125, 0.375, 0.875, 1.125)]  # fmt: skip
    assert [r.tolist() for r in rows] == [[0.5], [0.0], [0.5], [0.0]]
    bonded = PrintedBeads(width=0.5, height=0.25, angles=(0, 0, 90), stagger=0.5, bonded_width=0.4)
    image = bonded.generate(bonded.cell()).voxelize(voxel_size=0.0125)
    assert image.data.mean() == pytest.approx(bonded.theory()["volume_fraction"], abs=0.006)
    # a direction repeated in the list is a longer turn of the same pattern
    once = PrintedBeads(width=0.5, height=0.25, angles=(0, 90), stagger=0.25)
    twice = PrintedBeads(width=0.5, height=0.25, angles=(0, 90, 0, 90), stagger=0.25)
    points = np.random.default_rng(0).random((2000, 3)) * [0.5, 0.5, 2.0]
    assert once.cell().size == twice.cell().size == (0.5, 0.5, 2.0)
    assert np.array_equal(once.generate(once.cell()).contains(points),
                          twice.generate(twice.cell()).contains(points))  # fmt: skip


@pytest.mark.parametrize("angles", [(0, 180), (45, -135), (0, 0, 180), (0, 90, 180, 270)])
def test_stagger_between_layers_laid_in_opposite_directions(angles):
    """A bead runs the same place both ways: the layers shift as those of one direction."""
    model = PrintedBeads(width=0.5, height=0.25, angles=angles, stagger=0.2, bonded_width=0.38)
    beads = model.generate(model.cell())
    lengths = np.array(beads.domain.lengths)
    points = np.random.default_rng(2).random((200_000, 3)) * lengths + beads.domain.lower
    exact = model.theory()["volume_fraction"]
    assert beads.contains(points).mean() == pytest.approx(exact, abs=0.003)
    if angles == (0, 180):
        rows = [np.mod(beads.start[np.isclose(beads.start[:, 2], z), 1], 0.5)[0]
                for z in 0.25 * np.arange(10) + 0.125]  # fmt: skip
        steps = np.mod(np.diff(rows), 0.5)
        assert np.allclose(steps, steps[0]) and 0.05 < steps[0] < 0.45


def test_the_functions_of_beads_that_overlap():
    """Infill that runs into the perimeter: each place has one phase, that of the image, and no
    function is zero over a volume."""
    path = toolpath(solid((3.0, 3.0, 0.4)), FFF, unit="mm", infill=0.4)
    beads = printed_solid(path, separate=True, bonded_width=0.4)
    image = beads.voxelize(voxel_size=0.025).data
    values = {p: beads.phase_level_set(p, voxel_size=0.025).data for p in (0, 1, 2)}
    for phase, value in values.items():
        assert np.mean((value < 0) != (image == phase)) < 2e-3
        assert np.mean(value == 0) < 1e-3
    # the perimeters keep all their place
    alone = toolpath(solid((3.0, 3.0, 0.4)), FFF, unit="mm", infill=0.0)
    walls = printed_solid(alone, domain=beads.domain).voxelize(voxel_size=0.025).data
    assert np.all(image[walls > 0] == 1)


def test_the_unit_of_the_box():
    path = toolpath(solid((3.0, 3.0, 0.4)), FFF, unit="mm", infill=0.4)
    beads = printed_solid(path)
    box = mg.Domain(size=(3000.0, 3000.0, 400.0), periodic=False, unit="um")
    small = printed_solid(path, domain=box, bonded_width=0.4)
    points = np.random.default_rng(0).random((2000, 3)) * [3.0, 3.0, 0.4]
    assert small.width.max() == pytest.approx(1000 * beads.width.max())
    assert small.bonded_width.max() == pytest.approx(400.0)
    same = printed_solid(path, bonded_width=0.4)
    assert np.mean(small.contains(1000.0 * points) != same.contains(points)) < 1e-3
