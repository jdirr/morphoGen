"""Infill patterns (morphogen.models.infills): the length of bead that each lays at a given
density, the meetings of their lines and planes, the gyroid; and the patterns of the toolpaths
(morphogen.printing.toolpaths): the length laid in a large part, the lines kept inside the
last perimeter, the default zig-zag unchanged."""

import itertools
import math

import numpy as np
import pytest
from tests.test_toolpaths import FFF, solid, tube

import morphogen as mg
from morphogen.models import infills
from morphogen.printing.toolpaths import toolpath

STRAIGHT = tuple(infills.MULTIPLES)


@pytest.mark.parametrize("pattern", STRAIGHT)
def test_families_lay_one_line_per_spacing(pattern):
    """The lengths of the families per unit area, 1 / pitch each, sum to 1 / spacing."""
    for phase in (0.0, 0.13, 0.5):
        families = infills.line_families(pattern, 0.7, phase, direction=20.0, width=0.1)
        assert sum(1.0 / f.pitch for f in families) == pytest.approx(1.0 / 0.7)
        assert families[0].angle == 20.0


def _meetings(families):
    """The distances of the crossings of the first two families to the nearest line of the
    third, over its pitch."""
    a, b, c = families
    out = []
    for i, j in itertools.product(range(-2, 3), repeat=2):
        rows = np.stack([a.normal, b.normal])
        x = np.linalg.solve(rows, [(i + a.shift) * a.pitch, (j + b.shift) * b.pitch])
        t = x @ c.normal / c.pitch - c.shift
        out.append(abs(t - round(t)))
    return np.array(out)


def test_three_lines_meet_in_triangles_and_two_in_trihexagon():
    assert np.allclose(_meetings(infills.line_families("triangles", 1.0)), 0.0, atol=1e-9)
    assert np.allclose(_meetings(infills.line_families("trihexagon", 1.0)), 0.5, atol=1e-9)
    # the sections of the cubes go from one to the other with the height
    assert np.allclose(_meetings(infills.line_families("cubic", 1.0, 0.0)), 0.0, atol=1e-9)
    assert np.allclose(_meetings(infills.line_families("cubic", 1.0, 1.0 / 6.0)), 0.5, atol=1e-9)


def _planes(pattern, spacing=1.0, direction=0.0):
    """The planes through the lines of each family at two heights: unit normals, distances
    between the planes and offsets at the origin."""
    rise, dz = infills.rise(pattern, spacing), 0.05
    low = infills.line_families(pattern, spacing, 0.1, direction=direction)
    high = infills.line_families(pattern, spacing, 0.1 + dz / rise, direction=direction)
    out = []
    for f, g in zip(low, high, strict=True):
        climb = ((g.shift - f.shift + 0.5) % 1.0 - 0.5) * f.pitch / dz  # of the line, along n
        n = np.array([*f.normal, -climb])
        size = np.linalg.norm(n)
        out.append((n / size, f.pitch / size, (f.shift * f.pitch - climb * 0.1 * rise) / size))
    return out


def test_the_planes_of_the_cubes_are_square_to_one_another():
    planes = _planes("cubic")
    for (a, da, _), (b, db, _) in itertools.combinations(planes, 2):
        assert a @ b == pytest.approx(0.0, abs=1e-9)
        assert da == pytest.approx(db)
    # the walls of a cube of side d hold an area 3 / d per unit volume, whose sections by the
    # layers have the length 3 / d * sin(angle of the walls with the layers)
    d = planes[0][1]
    assert 3.0 / d * math.sqrt(2.0 / 3.0) == pytest.approx(1.0)


@pytest.mark.parametrize(("pattern", "rest"), [("octet", 0.0), ("quarter_cubic", 0.5)])
def test_the_planes_of_octet_and_quarter_cubic(pattern, rest):
    planes = _planes(pattern)
    normals = np.array([n for n, _, _ in planes])
    # the normals {111}: the cosines of their angles are ±1/3
    cosines = np.abs(normals @ normals.T)[np.triu_indices(4, 1)]
    assert np.allclose(cosines, 1.0 / 3.0)
    signs = next(s for s in itertools.product((1, -1), repeat=4)
                 if s[0] == 1 and np.allclose(np.array(s) @ normals, 0.0))  # fmt: skip
    total = sum(s * c / d for s, (_, d, c) in zip(signs, planes, strict=True))
    assert abs(total - rest - round(total - rest)) == pytest.approx(0.0, abs=1e-9)


def test_the_two_lines_of_a_pair_stay_a_bead_apart():
    for phase in np.linspace(0.0, 1.0, 41):
        lines = infills.line_families("octet", 1.0, phase, width=0.3)
        for a, b in (lines[:2], lines[2:]):
            gap = (a.shift - b.shift) % 1.0 * a.pitch
            assert min(gap, a.pitch - gap) >= 0.3 - 1e-9


def test_the_mean_length_of_the_sections_of_the_gyroid():
    x = np.linspace(0.0, 1.0, 129)
    gx, gy = np.meshgrid(x, x, indexing="ij")
    lengths = []
    for phase in (np.arange(400) + 0.5) / 400:
        a, b = infills.level_segments(infills.gyroid_function(gx, gy, phase, 1.0), x, x)
        lengths.append(np.linalg.norm(b - a, axis=1).sum())
    assert np.mean(lengths) == pytest.approx(infills.GYROID_LENGTH, rel=2e-3)


def test_level_segments_of_a_circle_and_of_a_saddle():
    x = np.linspace(-1.0, 1.0, 101)
    gx, gy = np.meshgrid(x, x, indexing="ij")
    a, b = infills.level_segments(np.hypot(gx, gy) - 0.7, x, x)
    assert np.linalg.norm(b - a, axis=1).sum() == pytest.approx(1.4 * math.pi, rel=1e-3)
    a, b = infills.level_segments(np.array([[-1.0, 1.0], [1.0, -2.0]]), x[:2], x[:2])
    assert len(a) == 2  # the middle is negative: the two positive corners are cut off
    assert np.linalg.norm(b - a, axis=1).max() < 0.02 * math.sqrt(2.0)


def test_clip_segments():
    a, b, k = infills.clip_segments([[-1, 0.5], [0.2, 0.2], [2, 2], [0.5, -1]],
                                    [[3, 0.5], [0.4, 0.4], [3, 3], [0.5, 0.5]],
                                    (0, 0), (1, 1))  # fmt: skip
    assert k.tolist() == [0, 1, 3]
    assert np.allclose(a, [[0, 0.5], [0.2, 0.2], [0.5, 0]])
    assert np.allclose(b, [[1, 0.5], [0.4, 0.4], [0.5, 0.5]])


# -- toolpaths -------------------------------------------------------------------------------


def _length(polylines) -> float:
    return sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in polylines)


@pytest.mark.parametrize("pattern", [p for p in infills.PATTERNS if p != "zigzag"])
def test_patterns_lay_the_density_asked(pattern):
    size, density = 40.0, 0.25
    # as many layers as span whole rises of the patterns that follow the height
    rise = infills.rise(pattern, 0.45 / density)
    layer, count = (0.2, 1) if rise is None else (rise / 8.0, 8)
    path = toolpath(solid((size, size, count * layer)), FFF, layer=layer, perimeters=1,
                    infill=density, pattern=pattern, resolution=0.15)  # fmt: skip
    assert len(path.layers) == count
    inner = size - 2 * 0.225
    laid = np.mean([_length(lay.polylines) for lay in path.layers]) * 0.45 / inner**2
    if pattern == "concentric":  # squares at 1, 2... spacings inside the perimeter
        spacing = 0.45 / density
        density = sum(4 * (inner - 2 * k * spacing) for k in range(1, 11)) * 0.45 / inner**2
    assert laid == pytest.approx(density, rel=0.04)
    for lay in path.layers:
        points = np.concatenate(lay.polylines)
        assert points.min() > 0.225 - 0.02 and points.max() < size - 0.225 + 0.02


def test_patterns_stay_inside_a_tube():
    part = tube((12.0, 12.0, 0.4), 5.5, 2.0)
    for pattern in infills.PATTERNS:
        path = toolpath(part, FFF, perimeters=1, infill=0.4, pattern=pattern)
        for lay in path.layers:
            assert lay.polylines
            for line in lay.polylines:
                s = np.linspace(0.0, 1.0, 5)[:, None, None]
                points = (line[:-1] + s * np.diff(line, axis=0)).reshape(-1, 2)
                r = np.hypot(*(points - 6.0).T)
                assert r.min() > 2.0 + 0.225 - 0.1 and r.max() < 5.5 - 0.225 + 0.1


def test_the_default_is_the_zigzag_and_lines_are_the_same_unjoined():
    part = solid((10.0, 10.0, 0.4))
    default = toolpath(part, FFF, infill=0.5)
    zigzag = toolpath(part, FFF, infill=0.5, pattern="zigzag", overlap=1.0)
    lines = toolpath(part, FFF, infill=0.5, pattern="lines")
    for a, b, c in zip(default.layers, zigzag.layers, lines.layers, strict=True):
        assert a.angle == b.angle == c.angle
        assert len(a.polylines) == len(b.polylines) == 1
        assert np.array_equal(a.polylines[0], b.polylines[0])
        kept = {tuple(np.round(np.sort(p, axis=0).ravel(), 6)) for p in c.polylines}
        joined = a.polylines[0].reshape(-1, 2, 2)
        assert all(tuple(np.round(np.sort(p, axis=0).ravel(), 6)) in kept for p in joined)


def test_concentric_loops_are_closed_and_evenly_spaced():
    path = toolpath(solid((10.0, 10.0, 0.2)), FFF, perimeters=1, infill=0.5, pattern="concentric")
    loops = path.layers[0].polylines
    assert all(np.array_equal(p[0], p[-1]) for p in loops)
    halves = sorted((float(np.ptp(p[:, 0])) / 2 for p in loops), reverse=True)
    assert np.allclose(5.0 - np.array(halves), 0.225 + 0.9 * (1 + np.arange(len(loops))), atol=0.02)


@pytest.mark.parametrize(("perimeters", "overlap"), [(2, 1.0), (2, 0.0), (0, 1.0)])
def test_concentric_loops_fill_the_part(perimeters, overlap):
    """At the density 1, each loop beside the next from the last perimeter or the outline."""
    path = toolpath(solid((10.0, 10.0, 0.2)), FFF, unit="mm", perimeters=perimeters,
                    overlap=overlap, pattern="concentric")  # fmt: skip
    layer = path.layers[0]
    halves = [float(np.ptp(p[:, 0])) / 2 for p in (*layer.contours, *layer.polylines)]
    depths = 5.0 - np.sort(halves)[::-1]
    assert np.allclose(depths, 0.225 + 0.45 * np.arange(len(depths)), atol=0.02)
    assert depths[-1] > 5.0 - 0.7


def test_overlap_moves_the_ends_of_the_infill():
    part = solid((10.0, 10.0, 0.2))
    for overlap, depth in ((1.0, 0.225), (0.5, 0.45), (0.0, 0.675)):
        path = toolpath(part, FFF, perimeters=1, infill=0.5, overlap=overlap)
        assert np.concatenate(path.layers[0].polylines).min() == pytest.approx(depth, abs=0.01)
    # the perimeters are not moved
    assert path.layers[0].contours[0].min() == pytest.approx(0.225, abs=0.01)


def test_options_that_do_not_go_together():
    part = solid((5.0, 5.0, 0.2))
    with pytest.raises(ValueError, match="infill pattern"):
        toolpath(part, FFF, pattern="spaghetti")
    with pytest.raises(ValueError, match="does not turn"):
        toolpath(part, FFF, pattern="gyroid", angle=30.0)
    with pytest.raises(ValueError, match="overlap"):
        toolpath(part, FFF, overlap=1.5)
    with pytest.raises(ValueError, match="extrusion"):
        toolpath(part, "pbf_lb_m", pattern="grid")
    with pytest.raises(ValueError, match="extrusion"):
        toolpath(part, "pbf_lb_m", overlap=0.5)
    turned = toolpath(solid((5.0, 5.0, 0.4)), FFF, pattern="grid", infill=0.3, angle=30.0)
    assert [lay.angle for lay in turned.layers] == [45.0, 75.0]


def test_patterns_are_public():
    assert mg.models.infills.PATTERNS[0] == "zigzag"
