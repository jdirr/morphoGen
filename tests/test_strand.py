"""Stranded structures: helical wires in layers about an axis (models/strand.py)."""

import dataclasses
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.analysis.printability import make_printable, printability
from morphogen.io.printing import part_surface
from morphogen.mesh.distance import is_closed
from morphogen.models.base import Microstructure
from morphogen.models.strand import (
    RopeStructure,
    Strand,
    StrandStructure,
    WireRope,
    cell_length,
    closure_radius,
    layers_from_config,
    same_lay_distance,
    solve_strand,
)
from morphogen.morphology import volume_fraction
from morphogen.printing.toolpaths import toolpath

CROSS = [
    {"wires": 1, "radius": 0.53},
    {"wires": 6, "radius": 0.5, "lay_length": 20.0, "direction": "S"},
    {"wires": 12, "radius": 0.5, "lay_length": 35.0, "direction": "Z"},
]
SEALE = [
    {"wires": 1, "radius": 0.6},
    {"wires": 9, "radius": 0.35, "lay_length": 25.0},
    {"wires": 9, "radius": 0.55, "lay_length": 25.0, "offset": 20.0},
]


def _closest(wire, points, lower, upper, n=40001):
    """The distance from points to the centreline of a wire, by dense sampling refined by
    Newton's method on the height."""
    z = np.linspace(lower, upper, n)
    d, i = cKDTree(wire.frames(z)[0]).query(points)
    zi = z[i]
    for _ in range(5):
        h = 1e-4
        d0 = ((points - wire.frames(zi)[0]) ** 2).sum(1)
        d1 = ((points - wire.frames(zi + h)[0]) ** 2).sum(1)
        dm = ((points - wire.frames(zi - h)[0]) ** 2).sum(1)
        g, hh = (d1 - dm) / (2 * h), (d1 - 2 * d0 + dm) / h**2
        zi = zi - np.where(hh > 0, g / np.where(hh > 0, hh, 1), 0)
    return np.minimum(d, np.sqrt(((points - wire.frames(zi)[0]) ** 2).sum(1)))


def test_the_image_of_a_strand_of_many_phases():
    """A phase per layer, twelve of them: the image has those of the points (its kernel wrote the
    distances to the wires of each phase after an array of one number)."""
    layers = [{"wires": 1, "radius": 0.2}]
    layers += [{"wires": min(6 * k, 24), "radius": 0.19, "lay_length": 30.0 + 5.0 * k,
                "direction": "ZS"[k % 2]} for k in range(1, 12)]  # fmt: skip
    strand = Strand(layers).generate(mg.Domain.cube(12.0, periodic=False), seed=1)
    image = strand.voxelize(shape=48)
    assert set(np.unique(image.data)) == set(range(13))
    points = image.grid().center_points()
    np.testing.assert_array_equal(strand.phases_at(points), image.data.ravel())


def test_radii_of_the_layers():
    """Straight wires pack hexagonally; a layer closes where its wires touch side by side
    (r / sin(π/n) when straight, farther when laid); a crossing layer lies on the envelope
    below; the wires of an equal lay sink into the valleys and touch the two below; given
    radii report the depth of their overlaps."""
    g = solve_strand([{"wires": 1, "radius": 0.5}, {"wires": 6, "radius": 0.5}])
    assert g.radii[1] == pytest.approx(1.0) and g.status == ("core", "on layer 0")
    assert closure_radius(6, 0.5, math.inf) == pytest.approx(1.0)
    c = 20.0 / (2 * math.pi)
    r = closure_radius(6, 0.5, c)
    assert r > 1.0 and same_lay_distance(r, r, c, [math.pi / 3])[0] == pytest.approx(1.0)
    g = solve_strand(CROSS)
    assert g.status == ("core", "closed", "closed")
    assert g.radii[2] >= g.radii[1] + 1.0 - 1e-12
    g = solve_strand(SEALE)
    assert g.status[2] == "in the valleys of layer 1" and g.radii[2] < g.radii[1] + 0.9
    wires = g.wires()
    outer = wires[-1].frames(np.linspace(0, 25, 20001))[0]
    inner = min(cKDTree(w.frames(np.linspace(0, 25, 20001))[0]).query(outer)[0].min()
                for w in wires if w.layer == 1)  # fmt: skip
    assert inner == pytest.approx(0.9, abs=1e-6)
    over = solve_strand([{"wires": 1, "radius": 0.5}, {"wires": 6, "radius": 0.5,
                          "helix_radius": 0.95}])  # fmt: skip
    assert over.status[1] == "given" and over.overlaps[1] == pytest.approx(0.05)


def test_lay_angles_and_periods():
    """A lay angle gives the lay length at the radius of the helices; the cell length of a
    tolerance makes the lay lengths periodic, each group of one lay by the common divisor of
    its numbers of wires; a cell too far from the periods is refused."""
    g = solve_strand([{"wires": 1, "radius": 0.5},
                      {"wires": 6, "radius": 0.5, "lay_angle": 15.0}])  # fmt: skip
    assert math.degrees(g.lay_angles[1]) == pytest.approx(15.0, rel=1e-6)
    length = cell_length(CROSS, 1e-9)
    assert length == pytest.approx(7 * 20.0 / 6)
    g = solve_strand(CROSS, length)
    assert g.changes == (0.0, 0.0, 0.0)
    g = solve_strand(CROSS, 20.0)
    assert g.layers[1].lay_length == pytest.approx(20.0) and g.changes[1] == 0.0
    assert g.layers[2].lay_length == pytest.approx(12 * 20.0 / 7)
    assert g.changes[2] == pytest.approx(abs(12 * 20.0 / 7 - 35.0) / 35.0)
    with pytest.raises(ValueError, match="cell_length"):
        solve_strand(CROSS, 4.0, tolerance=0.01)
    with pytest.raises(ValueError, match="radius or the diameter"):
        layers_from_config([{"wires": 6}])
    with pytest.raises(ValueError, match="unknown keys"):
        layers_from_config([{"wires": 1, "radius": 1, "pitch": 3}])
    # a key left empty is not given, a wrong value is named
    layer = {"wires": 6, "radius": 1, "lay_angle": 10}
    empty = dict.fromkeys(("diameter", "lay_length", "direction", "offset", "phase"))
    assert layers_from_config([{**empty, **layer}]) == layers_from_config([layer])
    for key, value in (("offset", "a"), ("helix_radius", "a"), ("phase", 1.5)):
        with pytest.raises(ValueError, match=rf"layers\[0\].{key}: expected"):
            layers_from_config([{**layer, key: value}])


def test_distances_and_fractions():
    """The signed distance to the wires is exact within the sag of their polylines; the
    voxels hold the area of the metal across the axis; the phases are those of the
    layers."""
    model = Strand(layers=CROSS)
    length = model.cell_length()
    domain = mg.Domain(size=(6.0, 6.0, length), periodic=True)
    micro = model.generate(domain)
    assert isinstance(micro, StrandStructure) and micro.implicit_phases() == [0, 1, 2, 3]
    rng = np.random.default_rng(1)
    points = np.column_stack([rng.uniform(0, 6, 3000), rng.uniform(0, 6, 3000),
                              rng.uniform(0, length, 3000)])  # fmt: skip
    local = micro.to_local(points)
    keep = np.hypot(local[:, 0], local[:, 1]) < 2.4
    points, local = points[keep], local[keep]
    f = -micro.phase_level_sets_at(points, 1.0)[0]  # all but the matrix
    exact = np.min([_closest(w, local, -0.5 * length, 1.5 * length) - w.radius
                    for w in micro.geometry.wires()], axis=0)  # fmt: skip
    near = np.abs(exact) < 0.8
    assert np.max(np.abs(f[near] - exact[near])) < 1e-3 * 0.5 * 1.01
    # phase 1, as in every structure: the core
    axis = np.hypot(local[:, 0], local[:, 1]) - 0.53
    first, held = micro.level_set_at(points, reach=1.0), micro.phases_at(points)
    clear = (np.abs(axis) < 0.8) & (held <= 1)  # (out of the other wires)
    assert np.max(np.abs(first - axis)[clear]) < 1e-3
    assert np.array_equal(first < 0, held == 1)
    assert np.array_equal(micro.contains(points), held == 1)
    image = micro.voxelize(shape=(90, 90, 300))
    theory = model.theory(domain)
    assert float(np.mean(image.data > 0)) == pytest.approx(theory["volume_fraction"], rel=5e-3)
    core = float(np.mean(image.data == 1))
    assert core == pytest.approx(math.pi * 0.53**2 / 36.0, rel=0.06)  # 16 voxels across
    exact = volume_fraction(micro, 1)  # the exact measures of a structure of polylines
    assert exact.value == pytest.approx(math.pi * 0.53**2 / 36.0, abs=4.0 * exact.error)
    assert theory["wires"] == 19 and micro.summary()["status"] == ["core", "closed", "closed"]


def test_functions_in_long_voxels():
    """The cells that list the wires are no finer than a quarter of the distance asked for: in long
    voxels they took 45 GB for this strand, each cell with all the wires around it."""
    micro = Strand(layers=CROSS).generate(mg.Domain((6.0, 6.0, 40.0), periodic=False), 0)
    points = micro.grid(shape=(7, 6, 3)).center_points()
    start, end, radius, phase, _ = micro.segments()
    along = end - start
    s = np.einsum("pnk,nk->pn", points[:, None] - start, along) / (along**2).sum(axis=1)
    foot = start + np.clip(s, 0.0, 1.0)[..., None] * along
    distance = np.linalg.norm(points[:, None] - foot, axis=2) - radius
    d = np.array([distance[:, phase == p].min(axis=1) for p in (1, 2, 3)])
    expected = {0: -d.min(axis=0)}
    for p in (1, 2, 3):
        expected[p] = d[p - 1] - np.minimum(0.0, np.delete(d, p - 1, axis=0).min(axis=0))
    for p, values in expected.items():
        image = micro.phase_level_set(p, shape=(7, 6, 3)).data
        np.testing.assert_allclose(image.ravel(), values, atol=1e-5)
    cells = micro._accelerator(4.0 * 40.0 / 3 + 2 * 0.53)
    assert len(cells.items) < 1000 * len(start)


def test_merge_axis_and_round_trip():
    """All the wires one phase: volume fractions by supersampling; the strand along another
    axis is the same strand turned; a realization written and read back."""
    model = Strand(layers=CROSS[:2], merge=True, axis=0)
    length = model.cell_length()
    domain = mg.Domain(size=(length, 4.0, 4.0), periodic=True)
    micro = model.generate(domain)
    assert micro.implicit_phases() == [0, 1]
    frac = micro.voxelize(shape=(60, 40, 40), supersampling=2)
    assert frac.data.dtype == np.float32
    assert float(frac.data.mean()) == pytest.approx(model.theory(domain)["volume_fraction"],
                                                    rel=1e-2)  # fmt: skip
    back = Microstructure.from_dict(micro.to_dict())
    pts = np.random.default_rng(0).uniform([0, 0, 0], [length, 4, 4], size=(500, 3))
    assert np.array_equal(back.phase_of(pts), micro.phase_of(pts))
    config = model.to_config()
    assert Strand.from_config(config) == model
    with pytest.raises(ValueError, match="exceeds the cross-section"):
        Strand(layers=CROSS).generate(mg.Domain(size=(3.0, 3.0, 20.0), periodic=False))


def test_wire_rope():
    """Six strands about a core strand: they close side by side (their axes farther out than
    on the core), or lie on a larger core; over a cell of the period of the rope the wires
    at its top face are those at its bottom face (each strand the next), their tangents
    too; the voxels hold the area of the metal (the lengths of the nested helices); the
    phases are those of the layers of the core strand, then of the strands."""
    model = WireRope()
    free = model.geometry()
    assert free.status == "closed"
    assert free.helix_radius > free.core.outer_radius + free.strand.outer_radius
    big = WireRope(core=[{"wires": 1, "radius": 2.0}]).geometry()
    assert big.status == "on the core"
    assert big.helix_radius == pytest.approx(2.0 + big.strand.outer_radius)
    length = model.cell_length()
    side = 2.1 * free.outer_radius
    domain = mg.Domain(size=(side, side, length), periodic=True)
    geometry = model.geometry(domain)
    wires = geometry.wires()
    assert len(wires) == geometry.n_wires == 49
    bottom = [w.frames(np.array([0.0])) for w in wires]
    top = [w.frames(np.array([length])) for w in wires]
    d, i = cKDTree([b[0][0] for b in bottom]).query([t[0][0] - [0.0, 0.0, length] for t in top])
    assert np.max(d) < 1e-9 and len(set(i)) == len(wires)
    assert max(float(np.max(np.abs(t[1][0] - bottom[k][1][0])))
               for t, k in zip(top, i, strict=True)) < 1e-9  # fmt: skip
    micro = model.generate(domain)
    assert isinstance(micro, RopeStructure)
    assert micro.phase_names == {0: "matrix", 1: "core strand, core", 2: "core strand, layer 1",
                                 3: "strands, core", 4: "strands, layer 1"}  # fmt: skip
    image = micro.voxelize(shape=(80, 80, 420))
    theory = model.theory(domain)
    assert float(np.mean(image.data > 0)) == pytest.approx(theory["volume_fraction"], rel=0.01)
    back = Microstructure.from_dict(micro.to_dict())
    pts = np.random.default_rng(2).uniform([0, 0, 0], [side, side, length], size=(400, 3))
    assert np.array_equal(back.phase_of(pts), micro.phase_of(pts))
    assert WireRope.from_config(model.to_config()) == model
    with pytest.raises(ValueError, match="direction"):
        WireRope(direction="X")


THICK = [{"wires": 1, "radius": 0.8}, {"wires": 6, "radius": 0.75, "lay_length": 24.0}]
THIN = [{"wires": 1, "radius": 0.45}, {"wires": 6, "radius": 0.43, "lay_length": 9.0}]


@pytest.mark.parametrize("model", [
    Strand(layers=THICK),
    WireRope(strand=THIN, strands=3, core=[{"wires": 1, "radius": 0.4}], lay_length=30.0),
], ids=["strand", "wire_rope"])  # fmt: skip
def test_the_part_of_a_strand_is_all_its_wires(model, tmp_path):
    """Printed or exported as one closed surface, a strand is all its wires, whatever the
    phases of its layers: its surface, its checks, the part made printable and its toolpath
    are those of the same strand of one phase (``merge``)."""
    pytest.importorskip("skimage")
    domain, shape = mg.Domain(size=8.0, periodic=False, unit="mm"), 32
    micro = model.generate(domain)
    merged = dataclasses.replace(model, merge=True).generate(domain)
    assert micro.solid_phases == tuple(micro.implicit_phases()[1:]) and len(micro.solid_phases) > 1
    assert merged.solid_phases == (1,)
    surface, same = part_surface(micro, shape=shape), part_surface(merged, shape=shape)
    assert is_closed(surface)
    assert np.array_equal(surface.vertices, same.vertices)
    assert np.array_equal(surface.faces, same.faces)
    wires = float(np.mean(micro.voxelize(shape).data > 0))
    assert surface.volume() / 8.0**3 == pytest.approx(wires, rel=0.05)
    file = mg.export(micro, tmp_path / "part.stl", shape=shape)
    assert mg.io.read_stl(file).volume() == pytest.approx(surface.volume(), rel=1e-4)
    # the voxels and the surface of the checks are those of the same solid
    report = printability(micro, shape=shape)
    assert report.solid_fraction == pytest.approx(wires)
    assert report.surface_area == pytest.approx(surface.area())
    assert report.to_dict() == printability(merged, shape=shape).to_dict()
    options = {"voxel_size": 0.25, "fixes": ("trapped",)}
    fixed = make_printable(micro, "mex", **options).data
    assert np.array_equal(fixed, make_printable(merged, "mex", **options).data)
    paths = [toolpath(m, "pbf_lb_m", layer=2.0, resolution=0.1) for m in (micro, merged)]
    for one, other in zip(paths[0].layers, paths[1].layers, strict=True):
        assert one.contours and len(one.contours) == len(other.contours)
        assert all(map(np.array_equal, one.contours, other.contours))


def test_a_strand_without_a_phase_1():
    """The layers may leave the phase 1 out: its functions are refused as those of the other
    structures without one (the callers then go on without them), the part is all the wires."""
    pytest.importorskip("skimage")
    domain = mg.Domain(size=8.0, periodic=False)
    layers = [layer | {"phase": k} for k, layer in enumerate(CROSS[:2], start=2)]
    micro = Strand(layers=layers).generate(domain)
    points = domain.center + np.zeros((1, 3))
    assert micro.solid_phases == (2, 3) and micro.phases_at(points) == 2
    assert not micro.contains(points)
    with pytest.raises(NotImplementedError, match="without a phase 1"):
        micro.level_set(8)
    with pytest.raises(NotImplementedError, match="without a phase 1"):
        micro.level_set_at(points)
    same = part_surface(Strand(layers=CROSS[:2]).generate(domain), shape=32)
    assert np.array_equal(part_surface(micro, shape=32).vertices, same.vertices)


def test_the_part_of_a_coated_strand_is_its_wires():
    """A coating is no part of the solid of the structure that it covers, whose phases are
    all kept: the wires of a strand, the phase 1 of the other structures."""
    pytest.importorskip("skimage")
    domain, strand = mg.Domain(size=8.0, periodic=False), Strand(layers=CROSS[:2])
    coated = mg.models.Coating(model=strand, thickness=0.3, phase=9).generate(domain, seed=1)
    assert coated.implicit_phases() == [0, 1, 2, 9] and coated.solid_phases == (1, 2)
    wires = part_surface(strand.generate(domain), shape=32)
    assert part_surface(coated, shape=32).volume() == pytest.approx(wires.volume(), rel=0.02)
    spheres = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.2)
    coated = mg.models.Coating(model=spheres, thickness=0.3).generate(domain, seed=1)
    assert coated.implicit_phases() == [0, 1, 2] and coated.solid_phases == (1,)
