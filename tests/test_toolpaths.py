"""Toolpaths (morphogen.printing.toolpaths): the layers of a solid box (one rectangle each,
at the beam compensation from the faces, hatches filling it, turned by 67 degrees from one
layer to the next, in a zig-zag), of a hollow cylinder (two loops wound opposite ways, no
hatch in the hole), of a strut lattice (a loop per strut cut), of an extrusion (perimeters
and an infill of the density asked); voxel images and parts without an implicit function;
the travels between the paths, and their order that shortens them, against the shortest of
small sets of paths; the 3MF packages of toolpaths read back."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.io.printing import check_3mf, read_3mf
from morphogen.mesh.surface import SurfaceMesh
from morphogen.models.base import Microstructure, model_from_config
from morphogen.printing import toolpaths
from morphogen.printing.processes import Process
from morphogen.printing.toolpaths import Toolpath, ToolpathLayer, process_kind, toolpath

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
    assert [process_kind(n) for n in ("fff", "ded", "ded_wire", "waam")] == ["extrusion"] * 4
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


# -- the order of the paths --------------------------------------------------------------------


def lattice(size=6.0, height=0.4) -> Implicit:
    """The vertical struts of a square lattice, one of them hollow: many small sections."""

    def function(p):
        d = np.hypot(*(p[:, :2] % 1.0 - 0.5).T) - 0.3
        hollow = np.all(np.floor(p[:, :2]) == 2, axis=1)
        return np.where(hollow, np.maximum(d, -d - 0.25), d)

    return Implicit(mg.Domain(size=(size, size, height), periodic=False, unit="mm"), function)


def shortest(paths, closed, start) -> float:
    """The shortest travel from ``start`` through small sets of paths, open ones run either
    way, closed ones entered at any vertex: every order (dynamic programming over the sets
    of paths done, Held & Karp)."""
    entries = [p if closed else p[[0, -1]] for p in paths]
    exits = [p if closed else p[[-1, 0]] for p in paths]
    full = (1 << len(paths)) - 1
    best = {(1 << i, i): np.linalg.norm(e - start, axis=1) for i, e in enumerate(entries)}
    for done in range(1, full):  # a set comes after its subsets
        for i in range(len(paths)):
            if (done, i) not in best:
                continue
            for j in range(len(paths)):
                if done >> j & 1:
                    continue
                gaps = np.linalg.norm(exits[i][:, None] - entries[j][None], axis=2)
                ways = (best[done, i][:, None] + gaps).min(axis=0)
                key = (done | 1 << j, j)
                best[key] = np.minimum(best.get(key, np.inf), ways)
    return min(float(best[full, i].min()) for i in range(len(paths)))


def test_travel_of_a_layer_and_of_a_toolpath():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    hatches = np.array([[[0.0, 3.0], [4.0, 3.0]], [[4.0, 4.0], [0.0, 4.0]]])
    line = np.array([[0.0, 9.0], [5.0, 9.0], [5.0, 11.0]])
    low = ToolpathLayer(ztop=1.0, contours=[square], hatches=hatches, polylines=[line])
    # from the first point of the square, where it closes: 3, then 1 and 5
    assert low.travel() == pytest.approx(9.0)
    high = ToolpathLayer(ztop=3.0, contours=[square + 5.0])
    assert high.travel() == 0.0
    empty = ToolpathLayer(ztop=2.0)
    assert Toolpath("mm", 1.0, [low]).travel() == pytest.approx(9.0)
    # to the next layer from (5, 11) to (5, 5), an empty one between them
    assert Toolpath("mm", 1.0, [low, empty, high]).travel() == pytest.approx(15.0)
    assert Toolpath("mm", 1.0, []).travel() == Toolpath("mm", 1.0, [empty]).travel() == 0.0


@pytest.mark.parametrize("closed", [False, True])
def test_order_against_the_shortest(closed):
    """Up to 6 paths drawn at random, after a layer that ends at a given point: the travel
    found is never below the shortest one, equal to it in most cases, and never longer than
    as traced."""
    rng = np.random.default_rng(4)
    ratios = []
    for _ in range(40):
        paths = []
        for _ in range(rng.integers(2, 7)):
            angles = np.linspace(0, 2 * np.pi, rng.integers(3, 7), endpoint=False)
            ring = rng.uniform(0.1, 0.7) * np.c_[np.cos(angles), np.sin(angles)]
            paths.append(5 * rng.random(2) + ring if closed else 5 * rng.random((3, 2)))
        start = 5 * rng.random(2)
        before = ToolpathLayer(ztop=1.0, contours=[np.tile(start, (3, 1))])
        layer = ToolpathLayer(ztop=2.0, **{"contours" if closed else "polylines": paths})
        traced = Toolpath("mm", 1.0, [before, layer])
        found = traced.ordered().travel()
        assert found <= traced.travel()
        ratios.append(found / shortest(paths, closed, start))
    ratios = np.array(ratios)
    assert ratios.min() > 1 - 1e-9 and ratios.max() < 1.3
    assert np.mean(ratios < 1 + 1e-9) > 0.6


def same_paths(a: ToolpathLayer, b: ToolpathLayer) -> None:
    """Whether two layers hold the same paths: loops up to their first point, wound the
    same way, of the same rank; lines up to their direction."""

    def loops(layer):
        out = []
        for rank, c in zip(layer.ranks, layer.contours, strict=True):
            first = np.lexsort(c.T)[0]
            out.append((rank, *np.roll(c, -first, axis=0).ravel()))
        return sorted(out)

    def lines(paths):
        return sorted(min(tuple(p.ravel()), tuple(p[::-1].ravel())) for p in paths)

    assert loops(a) == loops(b)
    assert lines(a.hatches) == lines(b.hatches) and lines(a.polylines) == lines(b.polylines)
    assert (a.ztop, a.angle) == (b.ztop, b.angle)


@pytest.mark.parametrize("process, options", [(LASER, {"contours": 2}), (FFF, {"hatch": 0.1})])
def test_ordered_toolpaths_keep_their_paths(process, options):
    traced = toolpath(lattice(), process, layer=0.1, **options)
    ranks = toolpath(lattice(), process, layer=0.1, order="ranks", **options)
    free = traced.ordered("free")
    for tp in (ranks, free):
        assert tp.kind == traced.kind and tp.profiles == traced.profiles
        assert tp.length() == pytest.approx(traced.length())
        for a, b in zip(traced.layers, tp.layers, strict=True):
            same_paths(a, b)
    # the contours rank by rank, or not
    assert all(lay.ranks == sorted(lay.ranks) for lay in ranks.layers)
    assert any(lay.ranks != sorted(lay.ranks) for lay in free.layers)
    # the lines of a lattice cross its struts one after the other: most of the travel goes
    assert ranks.travel() < 0.5 * traced.travel()
    assert free.travel() < ranks.travel()
    # as traced by default, untouched by the order; the same order again
    again = toolpath(lattice(), process, layer=0.1, **options)
    for a, b, c in zip(traced.layers, again.layers, traced.ordered("free").layers, strict=True):
        for x, y in zip(a.contours, b.contours, strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a.hatches, b.hatches)
        same_paths(a, c)
    assert traced.ordered("free").travel() == free.travel()


def test_order_of_simple_parts_and_errors():
    # a zig-zag through a box leaves little to shorten; never longer
    box = toolpath(solid((2.0, 1.5, 0.2)), LASER)
    assert box.ordered().travel() <= box.travel()
    # layers without ranks or without paths
    dots = [np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]]) + np.array([x, 0]) for x in (0, 5, 1)]
    layers = [ToolpathLayer(ztop=1.0, contours=dots), ToolpathLayer(ztop=2.0)]
    new = Toolpath("mm", 1.0, layers).ordered()
    assert new.layers[0].ranks is None
    np.testing.assert_allclose([c[:, 0].min() for c in new.layers[0].contours], [0.0, 1.0, 5.0])
    assert new.travel() == pytest.approx(5.0)  # 9 as traced
    with pytest.raises(ValueError, match="order is one of ranks, free"):
        toolpath(solid((1.0, 1.0, 0.1)), LASER, order="shortest")
    with pytest.raises(ValueError, match="order is one of ranks, free"):
        box.ordered("nearest")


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


GYROID = {"type": "tpms", "cell_size": 2.0, "volume_fraction": 0.2}
LEAVES = {"type": "transparent_dead_leaves", "radius": 0.6, "volume_fraction": 0.4}


@pytest.mark.parametrize(
    ("model", "coat", "periodic"),
    [
        (GYROID, 0.3, True),
        (GYROID, 0.3, False),
        (LEAVES, None, True),
        (LEAVES, 0.3, True),
        ({**LEAVES, "radius": 2.5}, None, True),
    ],
)
def test_layers_voxelized_in_batches(model, coat, periodic, monkeypatch):
    """Structures read by their voxels, a few layers at a time: coats measured on the voxels
    and leaves that come back through the faces of the box, also wider than it, give in each
    layer the paths of the image of the box made at once."""
    solid = 1 if coat is None else (1, 2)
    config = model if coat is None else {"type": "coating", "model": model, "thickness": coat}
    part = model_from_config(config).generate(mg.Domain.cube(4.0, periodic=periodic), seed=1)
    monkeypatch.setattr(toolpaths, "MAX_SAMPLES", 6 * 40 * 40)
    whole = toolpath(part.voxelize((40, 40, 40)), LASER, layer=0.1, solid=solid)
    parts = toolpath(part, LASER, layer=0.1, resolution=0.1, solid=solid)
    for got, want in zip(parts.layers, whole.layers, strict=True):
        assert [len(c) for c in got.contours] == [len(c) for c in want.contours]
        for a, b in zip([*got.contours, got.hatches], [*want.contours, want.hatches], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-9)


def test_the_voxels_held_at_once_are_told(monkeypatch, caplog):
    """A coat measured on the voxels needs the layers around those of a batch, many voxels in a
    wide section: they are told once. A structure read one layer at a time says nothing."""
    monkeypatch.setattr(toolpaths, "MAX_SAMPLES", 40 * 40)
    for config, told in ((GYROID, 0), ({"type": "coating", "model": GYROID, "thickness": 0.3}, 1)):
        caplog.clear()
        part = model_from_config(config).generate(mg.Domain.cube(4.0, periodic=False), seed=1)
        assert len(toolpath(part, LASER, layer=0.1, resolution=0.1).layers) == 40
        assert caplog.text.count("19200 voxels in memory at once") == told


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
