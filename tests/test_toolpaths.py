"""Toolpaths (morphogen.printing.toolpaths): the layers of a solid box (one rectangle each,
at the beam compensation from the faces, hatches filling it, turned by 67 degrees from one
layer to the next, in a zig-zag), of a hollow cylinder (two loops wound opposite ways, no
hatch in the hole), of a strut lattice (a loop per strut cut), of an extrusion (perimeters
and an infill of the density asked); voxel images and parts without an implicit function;
the 3MF packages of toolpaths read back."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.config import load_config
from morphogen.io.printing import check_3mf, read_3mf
from morphogen.mesh.surface import SurfaceMesh
from morphogen.models.base import Microstructure
from morphogen.printing import toolpaths
from morphogen.printing.processes import Process
from morphogen.printing.toolpaths import Toolpath, process_kind, toolpath

#: A powder bed process (lengths in metres): layers of 50 µm, a spot of 80 µm, hatches
#: 100 µm apart
LASER = Process(name="test_lpbf", title="a test laser", category="PBF-LB/M", layer=50e-6,
                spot=80e-6, hatch=100e-6)  # fmt: skip
#: An extrusion process: layers of 0.2 mm, a nozzle of 0.4 mm, lines 0.45 mm apart
FFF = Process(name="test_fff", title="a test extruder", category="MEX-TRB/P", layer=0.2e-3,
              spot=0.4e-3, hatch=0.45e-3)  # fmt: skip


class Implicit(Microstructure):
    """A part given by its implicit function (negative inside), exact at any point."""

    kind = "test_implicit"

    def __init__(self, domain, function):
        super().__init__(domain)
        self.function = function

    def level_set_at(self, points, reach=np.inf):
        return np.clip(self.function(np.asarray(points, dtype=float).reshape(-1, 3)), -reach, reach)

    def voxelize(self, shape=None, *, voxel_size=None, grid=None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        inside = self.function(grid.center_points()) < 0
        return mg.VoxelImage.from_grid(inside.astype(np.uint8).reshape(grid.shape), grid)

    def _geometry(self):
        return {}

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        raise NotImplementedError


class VoxelsOnly(Implicit):
    """The same part known by its voxels only."""

    kind = "test_voxels"

    def level_set_at(self, points, reach=np.inf):
        raise NotImplementedError


def solid(size, origin=(0.0, 0.0, 0.0)) -> Implicit:
    domain = mg.Domain(size=size, origin=origin, periodic=False, unit="mm")
    return Implicit(domain, lambda p: -np.ones(len(p)))


def tube(size, outer, inner) -> Implicit:
    """A tube along z at the centre of a box."""

    def function(p):
        r = np.hypot(p[:, 0] - 0.5 * size[0], p[:, 1] - 0.5 * size[1])
        return np.maximum(r - outer, inner - r)

    return Implicit(mg.Domain(size=size, periodic=False, unit="mm"), function)


def area(loop: np.ndarray) -> float:
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def directions(hatches: np.ndarray) -> np.ndarray:
    d = hatches[:, 1] - hatches[:, 0]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


# -- laser -------------------------------------------------------------------------------------


def test_solid_box_layers_contours_and_hatches():
    width, depth = 2.0, 1.5
    tp = toolpath(solid((width, depth, 0.3)), LASER)
    r, s = 0.04, 0.1  # the radius of the spot (offset) and the hatch distance
    assert isinstance(tp, Toolpath) and tp.kind == "laser" and tp.unit == "mm"
    assert tp.layer == pytest.approx(0.05) and len(tp.layers) == 6
    np.testing.assert_allclose([lay.ztop for lay in tp.layers], 0.05 * np.arange(1, 7))
    assert tp.zbottom == pytest.approx(0.0)
    assert tp.profiles == {"contour": {"spotradius": pytest.approx(0.04)},
                           "hatch": {"spotradius": pytest.approx(0.04)}}  # fmt: skip
    h = r / 2  # the spacing of the grid: a quarter of the spot
    inner = (width - 2 * r) * (depth - 2 * r)
    for k, lay in enumerate(tp.layers):
        (contour,) = lay.contours
        assert area(contour) > 0  # counter-clockwise
        np.testing.assert_allclose(contour.min(axis=0), [r, r], atol=h / 10)
        np.testing.assert_allclose(contour.max(axis=0), [width - r, depth - r], atol=h / 10)
        assert area(contour) == pytest.approx(inner, abs=4 * h * h)  # corners cut by a cell
        # the hatches turn by 67 degrees from one layer to the next, in a zig-zag
        u = directions(lay.hatches)
        angle = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 180
        np.testing.assert_allclose(angle, (67 * k) % 180, atol=1e-9)
        assert lay.angle == pytest.approx((67 * k) % 180)
        np.testing.assert_allclose((u[1:] * u[:-1]).sum(axis=1), -1.0, atol=1e-9)
        # they fill the contour: the length of their chords times their spacing
        length = np.linalg.norm(lay.hatches[:, 1] - lay.hatches[:, 0], axis=1).sum()
        assert length * s == pytest.approx(inner, rel=0.08)
    first = tp.layers[0].hatches  # along x, spaced along y
    np.testing.assert_allclose(first[:, :, 0].min(), r, atol=1e-9)
    np.testing.assert_allclose(first[:, :, 0].max(), width - r, atol=1e-9)
    assert abs(len(first) * s - (depth - 2 * r)) <= s
    assert np.all(np.abs(np.diff(first[:, 0, 1]) - s) < 1e-9)
    # the box of the toolpath, its length, its slices
    lo, hi = tp.bounds()
    np.testing.assert_allclose(lo, [r, r, 0.0], atol=1e-9)
    np.testing.assert_allclose(hi, [width - r, depth - r, 0.3], atol=1e-9)
    assert tp.length() == pytest.approx(sum(lay.length() for lay in tp.layers))
    slices = tp.to_slices()
    assert len(slices) == 6 and all(len(polygons) == 1 for _, polygons in slices)


def test_layers_from_the_bottom_of_the_domain_and_options():
    part = solid((1.0, 1.0, 0.31), origin=(0.0, 0.0, 1.0))
    tp = toolpath(part, LASER, layer=0.1, contours=3, hatch=0.08, angle=90.0,
                  profiles={"hatch": {"laserpower": 200}})  # fmt: skip
    np.testing.assert_allclose([lay.ztop for lay in tp.layers], [1.1, 1.2, 1.3])
    assert tp.zbottom == pytest.approx(1.0)
    lay = tp.layers[1]
    assert lay.ranks == [0, 1, 2] and lay.angle == pytest.approx(90.0)
    # contours a hatch distance apart, the hatches inside the last one
    for rank, contour in enumerate(lay.contours):
        np.testing.assert_allclose(contour.min(axis=0), 0.04 + 0.08 * rank, atol=1e-3)
    assert lay.hatches[:, :, 1].min() == pytest.approx(0.2, abs=1e-6)
    assert tp.profiles["hatch"] == {"spotradius": pytest.approx(0.04), "laserpower": 200.0}
    assert [len(p) for _, p in tp.to_slices()] == [1, 1, 1]  # the outer contours only
    with pytest.raises(ValueError, match="unknown parameter"):
        toolpath(solid((1.0, 1.0, 0.1)), LASER, profiles={"hatch": {"power": 200}})
    with pytest.raises(ValueError, match="kind"):
        toolpath(solid((1.0, 1.0, 0.1)), LASER, kind="binder")
    no_spot = Process(name="x", title="x", category="PBF-LB/M", layer=50e-6)
    with pytest.raises(ValueError, match="no beam spot"):
        toolpath(solid((1.0, 1.0, 0.1)), no_spot)
    hatches_only = toolpath(solid((1.0, 1.0, 0.1)), no_spot, offset=0.05, hatch=0.1, contours=0)
    assert all(not lay.contours and len(lay.hatches) for lay in hatches_only.layers)


def test_kinds_of_the_processes():
    """A beam for powder bed fusion and vat photopolymerization, beads for extrusion and
    directed energy deposition; jetting prints whole layers, with no toolpath."""
    assert [process_kind(n) for n in ("lpbf", "ebm", "sls", "sla", "2pp")] == ["laser"] * 5
    assert [process_kind(n) for n in ("fff", "ded", "ded_wire")] == ["extrusion"] * 3
    for name in ("polyjet", "bjt"):
        with pytest.raises(ValueError, match="print head"):
            toolpath(solid((1.0, 1.0, 0.1)), name)
    beads = toolpath(solid((20.0, 20.0, 1.0)), "ded")  # layers of 0.4 mm, beads of 2.2 mm
    assert beads.kind == "extrusion" and len(beads.layers) == 2
    assert beads.profiles["perimeter"]["beadwidth"] == pytest.approx(2.2)


def test_hollow_cylinder():
    outer, inner, r = 1.5, 0.8, 0.04
    tp = toolpath(tube((4.0, 4.0, 0.2), outer, inner), LASER)
    h = r / 2
    assert len(tp.layers) == 4
    for lay in tp.layers:
        loops = sorted(lay.contours, key=area)
        assert len(loops) == 2
        hole, rim = loops
        assert area(hole) < 0 < area(rim)  # clockwise around the hole
        np.testing.assert_allclose(np.hypot(*(hole - 2.0).T), inner + r, atol=h / 10)
        np.testing.assert_allclose(np.hypot(*(rim - 2.0).T), outer - r, atol=h / 10)
        # no hatch crosses the hole: the nearest point of each to the axis
        a, b = lay.hatches[:, 0] - 2.0, lay.hatches[:, 1] - 2.0
        t = np.clip(-(a * (b - a)).sum(axis=1) / ((b - a) ** 2).sum(axis=1), 0.0, 1.0)
        nearest = np.linalg.norm(a + t[:, None] * (b - a), axis=1)
        assert len(lay.hatches) and nearest.min() >= inner + r - h / 10


def test_strut_lattice_loops_per_strut():
    lattice = mg.models.StrutLattice(cell="cubic", cell_size=2.0, strut_radius=0.2).generate(
        mg.Domain(size=4.0, periodic=False, unit="mm")
    )
    tp = toolpath(lattice, LASER, layer=0.1)
    assert len(tp.layers) == 40
    for lay in tp.layers:
        zmid = lay.ztop - 0.05
        wound = [area(c) for c in lay.contours]
        if np.min(np.abs(zmid - np.array([0.0, 2.0, 4.0]))) < 0.2:
            # the struts along x and y in the plane of the nodes: one region, 4 holes
            assert sum(a > 0 for a in wound) == 1 and sum(a < 0 for a in wound) == 4
        else:
            # the 9 vertical struts cut: quarter discs at the corners, half discs on the
            # faces, a disc at the centre
            assert len(wound) == 9 and all(a > 0 for a in wound)
            centres = np.array([c.mean(axis=0) for c in lay.contours])
            assert np.all(np.min(np.abs(centres[:, :, None] - [0.0, 2.0, 4.0]), axis=2) < 0.15)
            assert max(wound) == pytest.approx(np.pi * 0.16**2, rel=0.01)


# -- extrusion ---------------------------------------------------------------------------------


def test_extrusion_perimeters_and_infill():
    bead = 0.45
    for density in (0.4, 1.0):
        tp = toolpath(solid((10.0, 8.0, 0.6)), FFF, infill=density)
        assert tp.kind == "extrusion" and len(tp.layers) == 3
        assert set(tp.profiles) == {"perimeter", "infill"}
        assert tp.profiles["infill"] == {"beadwidth": pytest.approx(0.45),
                                         "beadheight": pytest.approx(0.2)}  # fmt: skip
        for k, lay in enumerate(tp.layers):
            assert lay.angle == pytest.approx(45.0 if k % 2 == 0 else 135.0)
            assert len(lay.hatches) == 0 and lay.ranks == [0, 1]
            for rank, loop in enumerate(lay.contours):
                inset = bead / 2 + rank * bead
                np.testing.assert_allclose(loop.min(axis=0), [inset, inset], atol=1e-6)
                np.testing.assert_allclose(loop.max(axis=0), [10 - inset, 8 - inset], atol=1e-6)
            # the lines of the infill, the moves between them left out, cover the region
            # inside the last perimeter at the density asked
            u = np.array([np.cos(np.radians(lay.angle)), np.sin(np.radians(lay.angle))])
            lines, count = 0.0, 0
            for p in lay.polylines:
                e = np.diff(p, axis=0)
                n = np.linalg.norm(e, axis=1)
                along = np.abs(e @ u) > (1 - 1e-9) * n
                lines += n[along].sum()
                count += int(along.sum())
            assert lines * bead / area(lay.contours[-1]) == pytest.approx(density, rel=0.05)
            assert len(lay.polylines) < count  # lines joined into polylines
            points = np.concatenate(lay.polylines)
            assert points.min() >= 1.5 * bead - 1e-9
            assert points[:, 0].max() <= 10 - 1.5 * bead + 1e-9


# -- voxels ------------------------------------------------------------------------------------


def test_voxel_images_and_parts_without_implicit_function():
    image = mg.VoxelImage(np.ones((40, 30, 6), dtype=np.uint8), spacing=(0.05, 0.05, 0.05))
    tp = toolpath(image, LASER, unit="mm")
    assert len(tp.layers) == 6
    (contour,) = tp.layers[0].contours
    np.testing.assert_allclose(contour.min(axis=0), [0.04, 0.04], atol=1e-6)
    np.testing.assert_allclose(contour.max(axis=0), [1.96, 1.46], atol=1e-6)
    with pytest.raises(ValueError, match="own voxels"):
        toolpath(image, LASER, resolution=0.01)
    # a level set image of the same box: the same contour
    level = image.with_data(np.full(image.shape, -1.0, dtype=np.float32), name="level_set")
    (same,) = toolpath(level, LASER, unit="mm").layers[0].contours
    np.testing.assert_allclose(same.min(axis=0), [0.04, 0.04], atol=1e-6)
    # a part known by its voxels only: its sections within about half a node of the grid
    # (the staircase of the pixels)
    outer, inner, r, h = 1.5, 0.8, 0.04, 0.02
    voxels = VoxelsOnly(mg.Domain(size=(4.0, 4.0, 0.1), periodic=False, unit="mm"),
                        tube((4.0, 4.0, 0.1), outer, inner).function)  # fmt: skip
    for lay in toolpath(voxels, LASER).layers:
        hole, rim = sorted(lay.contours, key=area)
        np.testing.assert_allclose(np.hypot(*(hole - 2.0).T), inner + r, atol=0.6 * h)
        np.testing.assert_allclose(np.hypot(*(rim - 2.0).T), outer - r, atol=0.6 * h)
    with pytest.raises(TypeError, match="microstructure or a voxel image"):
        toolpath(np.ones((3, 3, 3)), LASER)


def test_the_phases_of_a_solid_that_touch_are_traced_together():
    """A solid of several phases is traced around their union, not along their interface where
    it is at the nodes of the layers; by default the solid is the phase 1."""
    layers = ({"thickness": 1.25}, {"thickness": 2.0})
    domain = mg.Domain(size=(8.0, 4.0, 1.0), periodic=False, unit="mm")
    part = mg.models.Sandwich(layers=layers, axis=0, offset=1.0).generate(domain, seed=1)
    for solid, span in ((None, (1.0, 2.25)), ((1, 2), (1.0, 4.25)), (2, (2.25, 4.25))):
        path = toolpath(part, LASER, layer=0.5, resolution=0.5, solid=solid)
        for lay in path.layers:
            (contour,) = lay.contours
            x = contour[:, 0]
            np.testing.assert_allclose([x.min(), x.max()], span, atol=0.06)


def test_profiles_for_the_paths_of_another_program(tmp_path, caplog):
    """The profiles of the paths of a file have the names that its author gives them, those of a
    program that adds its own paths too: written as given, with a warning that tells a
    misspelled one."""
    data = {
        "model": {"type": "tpms", "surface": "gyroid", "cell_size": 1.0, "volume_fraction": 0.4},
        "domain": {"size": 1.0, "unit": "mm"},
        "outputs": {
            "directory": str(tmp_path),
            "toolpath": {"process": "lpbf", "resolution": 0.1, "layer": 0.25,
                         "profiles": {"contour": {"laserpower": 100.0},
                                      "supports": {"laserpower": 80.0}}}},
    }  # fmt: skip
    with caplog.at_level("WARNING", "morphogen"):
        config = load_config(data)
    told = [text for text in caplog.messages if "profiles" in text]
    assert len(told) == 1 and "outputs.toolpath.profiles: supports: written as given" in told[0]
    assert set(config.outputs.toolpath["profiles"]) == {"contour", "supports"}


def test_the_layers_of_a_coat_whatever_their_batches(monkeypatch):
    """The coat of a gyroid is made by distances between voxels: its layers, voxelized some at a
    time, are those of the whole; the gyroid itself, whose function is known at any point, is
    traced along it."""
    gyroid = {"type": "tpms", "surface": "gyroid", "cell_size": 2.0, "volume_fraction": 0.3}
    domain = mg.Domain.cube(2.0, unit="mm")
    part = mg.models.Coating(model=gyroid, thickness=0.2).generate(domain, seed=1)
    options = {"layer": 0.2, "resolution": 0.05}
    at_once = toolpath(part, LASER, solid=2, **options)
    monkeypatch.setattr(toolpaths, "MAX_SAMPLES", 2 * 40 * 40)  # two layers
    by_two = toolpath(part, LASER, solid=2, **options)
    assert len(at_once.layers) == len(by_two.layers) == 10
    for a, b in zip(at_once.layers, by_two.layers, strict=True):
        assert len(a.contours) == len(b.contours) > 0
        for loop, same in zip(a.contours, b.contours, strict=True):
            np.testing.assert_array_equal(loop, same)
    coated, alone = (toolpath(p, LASER, **options) for p in (part, part.inner))
    for a, b in zip(coated.layers, alone.layers, strict=True):
        for loop, same in zip(a.contours, b.contours, strict=True):
            np.testing.assert_array_equal(loop, same)


# -- 3MF ---------------------------------------------------------------------------------------


def test_toolpath_round_trip_through_3mf(tmp_path):
    profiles = {"contour": {"laserpower": 150, "laserspeed": 800},
                "hatch": {"laserpower": 200, "laserspeed": 1000}}  # fmt: skip
    tp = toolpath(tube((4.0, 4.0, 0.2), 1.5, 0.8), LASER, profiles=profiles)
    path = tp.write(tmp_path / "tube.3mf", seed=5)
    assert check_3mf(path) == []
    data = read_3mf(path)
    read = data["toolpath"]
    unit = read["unitfactor"]
    assert read["profiles"]["hatch"]["laserpower"] == 200.0
    assert read["profiles"]["contour"]["spotradius"] == pytest.approx(0.04)
    assert len(read["layers"]) == len(tp.layers)
    for lay, back in zip(tp.layers, read["layers"], strict=True):
        assert back["ztop"] == pytest.approx(lay.ztop, abs=unit / 2)
        loops = [s["points"] for s in back["segments"] if s["type"] == "loop"]
        (hatches,) = [s["points"] for s in back["segments"] if s["type"] == "hatch"]
        assert len(loops) == len(lay.contours)
        for a, b in zip(lay.contours, loops, strict=True):
            np.testing.assert_allclose(b, a, atol=unit / 2 + 1e-12)
        np.testing.assert_allclose(hatches, lay.hatches, atol=unit / 2 + 1e-12)
    # no mesh given: the box of the part, coarse, and its outer contours as slices
    (stack,) = data["slicestacks"]
    assert [len(p) for p in stack["polygons"]] == [2] * len(tp.layers)
    # an extrusion, written with the surface of the part
    fff = toolpath(solid((10.0, 8.0, 0.4)), FFF, infill=0.5)
    corners = np.array([[0, 0, 0], [10, 0, 0], [10, 8, 0], [0, 8, 0], [0, 0, 0.4], [10, 0, 0.4],
                        [10, 8, 0.4], [0, 8, 0.4]])  # fmt: skip
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6],
                      [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])  # fmt: skip
    path = fff.write(tmp_path / "block.3mf", mesh=SurfaceMesh(corners, faces))
    assert check_3mf(path) == []
    data = read_3mf(path)
    kinds = [(s["type"], s["profile"]) for s in data["toolpath"]["layers"][0]["segments"]]
    assert kinds[:2] == [("loop", "perimeter"), ("loop", "perimeter")]
    assert set(kinds[2:]) == {("polyline", "infill")}
    assert data["slicestacks"] == [] and len(data["meshes"]) == 1
    # without the mesh: the outer perimeters as slices (the inner ones nested in them would
    # read as holes wound the wrong way)
    alone = fff.write(tmp_path / "alone.3mf")
    assert check_3mf(alone) == []
    assert [len(p) for p in read_3mf(alone)["slicestacks"][0]["polygons"]] == [1, 1]
    with pytest.raises(ValueError, match=r"\.3mf"):
        fff.write(tmp_path / "block.stl")
