"""Parts and channels as built (morphogen.printing.asbuilt): the displacement of flat faces and
of channels against their closed forms, the struts of the lattices found again, the section to
draw for a round channel built round by the independent model on voxels."""

import math

import numpy as np
import pytest
from scipy import ndimage

import morphogen as mg
from morphogen.domain import Domain, Grid
from morphogen.dynamics.armour import areal_density
from morphogen.image import VoxelImage
from morphogen.lattices import AsBuilt, Roughness, strut_image
from morphogen.mesh.surface import SurfaceMesh
from morphogen.models import TPMS
from morphogen.models.laminate import Laminate
from morphogen.printing import (
    as_built_channel,
    as_built_part,
    compensated_channel,
    part_offset_for_density,
    printability,
)
from morphogen.printing.asbuilt import displacement

#: The process of the four parts of NIST (morphogen.validation.overhangs), rounded, no steps
PROCESS = AsBuilt(layer=0.0, offset=0.07, in_plane=True, sink=0.24, dross=0.4, dross_exponent=12.0,
                  beads=0.0, coverage=(0.0,) * 3)  # fmt: skip


def level_set(size, shape, function, *, origin=(0.0, 0.0, 0.0), periodic=False):
    grid = Grid(Domain(size=size, origin=origin, periodic=periodic), shape)
    axes = [origin[a] + (np.arange(shape[a]) + 0.5) * size[a] / shape[a] for a in range(3)]
    values = function(*np.meshgrid(*axes, indexing="ij"))
    return VoxelImage.from_grid(values, grid, name="level_set")


def height_below(image, x, y, top):
    """The height at which the metal over an opening ends, between voxels."""
    i = int((x - image.origin[0]) / image.spacing[0])
    j = int((y - image.origin[1]) / image.spacing[1])
    z = image.origin[2] + (np.arange(image.shape[2]) + 0.5) * image.spacing[2]
    v = np.asarray(image.data[i, j], float)
    k = int(np.nonzero((v[:-1] >= 0) & (v[1:] < 0) & (z[1:] < top + 0.2))[0][-1])
    return z[k] + (z[k + 1] - z[k]) * v[k] / (v[k] - v[k + 1])


def test_flat_faces_move_by_their_slope():
    assert displacement(PROCESS, [-1.0, 0.0, 1.0]) == pytest.approx([0.0, 0.07, 0.64])
    beaded = PROCESS.replace(beads=0.5)
    assert displacement(beaded, 1.0) == pytest.approx(0.64)  # its dross to its full depth

    # a gap under a roof at 2.5 mm
    def gap(x, y, z):
        return np.minimum(np.minimum(y - 1.0, 5.0 - y), np.minimum(z - 0.5, 2.5 - z))

    part = level_set((0.2, 6.0, 3.0), (4, 120, 60), gap)
    built = as_built_part(part, PROCESS, field="level_set")
    assert height_below(built, 0.1, 3.0, 2.5) == pytest.approx(2.5 - 0.64, abs=0.003)
    # beside the wall too: the roof comes down along it
    assert height_below(built, 0.1, 1.2, 2.5) == pytest.approx(2.5 - 0.64, abs=0.05)
    # the walls by the offset, the floor where it was drawn
    row = np.asarray(built.data[1, :, 24], float)  # z = 1.225
    y = (np.arange(120) + 0.5) * 0.05
    assert np.interp(0.0, row[15:30], y[15:30]) == pytest.approx(1.07, abs=0.002)
    column = np.asarray(built.data[1, 60], float)
    z = (np.arange(60) + 0.5) * 0.05
    assert np.interp(0.0, column[5:15], z[5:15]) == pytest.approx(0.5, abs=0.002)
    # the dross deeper than the gap fills it, past its middle
    thin = level_set((0.2, 6.0, 3.0), (4, 120, 60),
                     lambda x, y, z: np.minimum(gap(x, y, z), 0.25 - np.abs(z - 2.25)))  # fmt: skip
    filled = as_built_part(thin, PROCESS)
    assert filled.data[:, 40:80].all()
    assert as_built_part(thin, PROCESS.replace(dross=0.1)).data[1, 60].sum() < 60

    # a face at 45°, built along two directions
    for build, sign in (("+z", 1.0), ("-z", -1.0)):
        wedge = level_set((0.2, 4.0, 4.0), (4, 80, 80),
                          lambda x, y, z: ((y - 2.0) - (z - 2.0)) / math.sqrt(2.0))  # fmt: skip
        built = as_built_part(wedge, PROCESS.replace(build=build), field="level_set", plate=False)
        u = sign * math.sqrt(0.5)
        y = (np.arange(80) + 0.5) * 0.05
        face = np.interp(0.0, np.asarray(built.data[1, :, 40], float)[20:70], y[20:70])
        assert face - y[40] == pytest.approx(math.sqrt(2.0) * displacement(PROCESS, u), abs=2e-3)


@pytest.mark.parametrize("angle", [0.0, 40.0])
def test_channels_have_their_closed_form(angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    process = PROCESS.replace(build=(s, 0.0, c))
    channel = as_built_channel(1.0, process, angle=angle)
    n, length = 200, 3.0
    h = length / n
    part = level_set((4 * h, length, length), (4, n, n),
                     lambda x, y, z: 1.0 - np.hypot(y - 1.5, z - 1.5))  # fmt: skip
    image = as_built_part(part, process, plate=False)
    area = float((image.data[1] == 0).sum()) * h**2
    assert area == pytest.approx(channel.area, rel=0.004)
    top = displacement(process, c)
    floor = displacement(process, -c)
    assert channel.height == pytest.approx(2.0 - top - floor, abs=1e-3)
    assert channel.hydraulic_diameter == pytest.approx(4 * channel.area / channel.perimeter)
    assert not channel.closed
    # the same from a phase image, its staircase smoothed
    phases = part.with_data((part.data < 0).astype(np.uint8), name="phase")
    again = as_built_part(phases, process, plate=False)
    assert float((again.data[1] == 0).sum()) * h**2 == pytest.approx(channel.area, rel=0.02)


def test_channels_without_dross_and_closed_ones():
    plain = PROCESS.replace(sink=0.0, dross=0.0, in_plane=False)
    channel = as_built_channel(1.0, plain, points=3600)
    assert channel.area == pytest.approx(math.pi * 0.93**2, rel=1e-5)
    assert channel.hydraulic_diameter == pytest.approx(1.86, rel=1e-5)
    assert (channel.width, channel.height) == pytest.approx((1.86, 1.86))
    drawn = compensated_channel(0.93, plain)
    assert drawn.drawn == pytest.approx(np.full(720, 1.0), abs=1e-5)
    small = as_built_channel(0.5, PROCESS)
    assert small.closed
    assert (small.area, small.height, small.hydraulic_diameter) == (0.0, 0.0, 0.0)
    assert not as_built_channel(0.5, PROCESS, angle=90.0).closed  # upright: no roof
    with pytest.raises(ValueError, match="radius"):
        as_built_channel(0.0, PROCESS)
    with pytest.raises(ValueError, match="angle"):
        as_built_channel(1.0, PROCESS, angle=100.0)
    with pytest.raises(ValueError, match="points"):
        as_built_channel(1.0, PROCESS, points=4)
    with pytest.raises(ValueError, match="offset"):
        compensated_channel(0.05, PROCESS.replace(offset=-0.1))


@pytest.mark.parametrize(
    ("radius", "angle", "options"),
    [(1.0, 0.0, {}), (0.5, 0.0, {"in_plane": False}), (1.0, 40.0, {}),
     (1.0, 0.0, {"offset": -0.05}), (1.0, 0.0, {"sink": 0.0, "dross_exponent": 3.0})],
)  # fmt: skip
def test_the_section_to_draw_is_built_round(radius, angle, options):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    process = PROCESS.replace(build=(s, 0.0, c), **options)
    channel = compensated_channel(radius, process, angle=angle)
    assert channel.built == pytest.approx(np.full(720, radius))
    side = radius + process.offset
    assert channel.drawn[0] == pytest.approx(side, abs=1e-3)
    assert channel.drawn[180] > side  # a peak
    length, n = 2.0 * radius + 1.8, 220
    h = length / n

    def level(x, y, z):
        y, z = y - 0.5 * length, z - 0.5 * length
        at = np.arctan2(z, y) % (2.0 * np.pi)
        return np.interp(at, channel.theta, channel.drawn, period=2.0 * np.pi) - np.hypot(y, z)

    part = level_set((4 * h, length, length), (4, n, n), level)
    image = as_built_part(part, process, plate=False)
    area = float((image.data[1] == 0).sum()) * h**2
    assert area == pytest.approx(math.pi * radius**2, rel=0.015)
    # as drawn, it is larger than the circle by what the metal takes
    assert 0.5 * float(np.mean(channel.drawn**2)) * 2.0 * math.pi > 1.02 * math.pi * radius**2


@pytest.mark.parametrize("angle", [0.0, 45.0])
def test_a_strut_is_that_of_the_lattices(angle):
    # the strut along x, the build direction tilted instead
    r, length, h, width = 0.2, 1.2, 0.01, 1.0
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    shape = (int(length / h), int(width / h), int(width / h))
    drawn = level_set((length, width, width), shape,
                      lambda x, y, z: np.hypot(y - 0.5, z - 0.5) - r)  # fmt: skip
    dense = AsBuilt(layer=0.03, offset=-0.02, sink=0.05, dross=0.1, dross_exponent=3.0, beads=0.0,
                    coverage=(0.0,) * 3)  # fmt: skip

    def section(image):
        return float(image.data.mean() * image.size[0] * image.size[1])

    def strut(surface, seed):
        return strut_image(2 * r, angle, surface, length=length, voxel_size=h, seed=seed)

    built = as_built_part(drawn, dense.replace(build=(s, 0.0, c)), plate=False)
    assert built.data.mean() == pytest.approx(section(strut(dense, 0)), rel=0.006)
    # with the powder: as many particles and beads on average, and as much metal
    powder = dense.replace(sink=0.0, beads=0.75, coverage=(0.15, 0.3, 0.6))
    rows = []
    for seed in range(3):
        a = strut(powder, seed)
        b = as_built_part(drawn, powder.replace(build=(s, 0.0, c)), plate=False, seed=seed)
        long = a.metadata["length"] / length
        rows.append([b.data.mean() / section(a),
                     b.metadata["particles"] * long / a.metadata["particles"],
                     b.metadata["beads"] * long / a.metadata["beads"]])  # fmt: skip
    mean = np.mean(rows, axis=0)
    assert mean[0] == pytest.approx(1.0, abs=0.02)
    assert mean[1:] == pytest.approx([1.0, 1.0], abs=0.12)


def test_the_layers_and_the_plate():
    # a sphere on the plate: nothing below it, its layers sections at their mid-heights
    def sphere(x, y, z):
        return np.sqrt((x - 1.2) ** 2 + (y - 1.2) ** 2 + (z - 1.2) ** 2) - 1.0

    ball = level_set((2.4, 2.4, 2.4), (96,) * 3, sphere)
    smooth = AsBuilt(layer=0.2, offset=0.0, dross=0.0, beads=0.0, coverage=(0.0,) * 3)
    image = as_built_part(ball, smooth)
    sections = image.data.sum(axis=(0, 1)) * 0.025**2
    assert not sections[:8].any() and not sections[88:].any()
    for k in range(10):  # the layers from the lowest point, at 0.2 mm
        layer = sections[8 + 8 * k : 16 + 8 * k]
        z = (k + 0.5) * 0.2 - 1.0
        assert np.ptp(layer) == 0
        assert layer[0] == pytest.approx(math.pi * (1.0 - z**2), rel=0.02)
    sagging = as_built_part(ball, smooth.replace(layer=0.0, dross=0.3))
    assert not sagging.data[:, :, :8].any()
    hanging = as_built_part(ball, smooth.replace(layer=0.0, dross=0.15), plate=False)
    assert hanging.data[48, 48, 3:8].all()
    # a periodic part: no plate, its layers whole across the period
    cell = level_set((1.0, 1.0, 1.0), (50,) * 3,
                     lambda x, y, z: 0.3 - np.hypot(y - 0.5, z - 0.5), periodic=True)  # fmt: skip
    layered = as_built_part(cell, smooth.replace(layer=0.11))  # nine layers: 0.111
    assert layered.periodic
    changes = np.any(np.diff(layered.data[0].astype(int), axis=1) != 0, axis=0)
    assert changes.sum() <= 9
    with pytest.raises(ValueError, match="plate"):
        as_built_part(cell, smooth, plate=True)
    with pytest.raises(ValueError, match="axes"):
        as_built_part(cell, smooth.replace(build=(1.0, 0.0, 1.0)))


def test_structures_and_surfaces_of_triangles():
    process = PROCESS.replace(offset=0.02, sink=0.02, dross=0.05)
    micro = mg.models.StrutLattice(cell="bcc", cell_size=1.0, strut_radius=0.12).generate(
        mg.Domain(size=1.0, periodic=True, unit="mm"))  # fmt: skip
    drawn, built = micro.voxelize(64), as_built_part(micro, process, shape=64)
    assert built.shape == (64, 64, 64) and built.periodic
    assert built.data.mean() > drawn.data.mean()
    assert built.metadata["surface"]["sink"] == 0.02
    void = as_built_part(micro, process.replace(offset=0.0, sink=0.0, dross=0.0), phase=0, shape=64)
    assert void.data.mean() == pytest.approx(1.0 - drawn.data.mean(), abs=0.002)
    # a cube of triangles: a layer of the offset on its sides, its lower face on the plate
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    from morphogen.mesh.surface import SurfaceMesh

    cube = SurfaceMesh(corners, faces)
    if cube.volume() < 0:
        cube = SurfaceMesh(corners, faces[:, ::-1])
    solid = as_built_part(cube, process, voxel_size=0.02)
    count = np.asarray(solid.data).sum(axis=(1, 2)) > 0
    assert solid.data.sum() * solid.voxel_volume == pytest.approx(1.04**2, rel=0.03)
    assert count.sum() * solid.spacing[0] == pytest.approx(1.04, abs=0.03)
    islands = ndimage.label(solid.data)[1]
    assert islands == 1


@pytest.mark.parametrize(
    ("unit", "mm", "mass"), [("mm", 1.0, 1.329), ("um", 1000.0, 1.329), ("", 1.0, 1329.0)]
)
def test_the_unit_of_the_part(unit, mm, mass):
    """A wall drawn 0.2 mm thick is 0.3 mm thick as built, under the 0.4 mm of laser powder bed
    fusion, and weighs 4430 kg/m³ x 0.3 mm = 1.329 kg/m², in mm as in µm; without a unit, it is
    checked in mm, and its mass is in the units of its lengths."""
    wall = Laminate(Domain(size=mm, periodic=False, unit=unit), 1, [0.4 * mm], [0.6 * mm])
    process = PROCESS.replace(offset=0.05 * mm, sink=0.0, dross=0.0)
    for part in (wall, wall.voxelize(40)):
        built = as_built_part(part, process, shape=40)
        report = printability(built, "pbf_lb_m")
        assert [f.check for f in report.findings if not f.passed] == ["walls"]
        assert areal_density(built, {1: 4430.0}, axis=1) == pytest.approx(mass)


def test_refusals():
    part = level_set((1.0,) * 3, (20,) * 3, lambda x, y, z: z - 0.5)
    with pytest.raises(TypeError, match="AsBuilt"):
        as_built_part(part, {"offset": 0.1})
    with pytest.raises(TypeError, match="triangle surface"):
        as_built_part(np.zeros((4, 4, 4)), PROCESS)
    with pytest.raises(ValueError, match="field"):
        as_built_part(part, PROCESS, field="labels")
    with pytest.raises(ValueError, match="roughness"):
        as_built_part(part, PROCESS.replace(roughness=Roughness(0.01)))
    with pytest.raises(ValueError, match="do not resolve the powder"):
        as_built_part(part, PROCESS.replace(coverage=(0.1, 0.1, 0.1)))
    with pytest.raises(ValueError, match="no solid"):
        as_built_part(part.with_data(np.ones(part.shape)), PROCESS)
    with pytest.raises(ValueError, match="level set"):
        as_built_part(part.with_data(np.ones(part.shape), name="stress"), PROCESS)


def test_offset_of_a_weighed_density():
    """A bar of 1 mm in a cell of 2.5 mm, along the build direction, of known area at each
    offset; the periodic cell of a sheet with the dross of its process, thicker then thinner
    than it; a cube given as a triangle surface, whose density is over its box as drawn."""
    x = np.abs((np.arange(50) + 0.5) * 0.05 - 1.25)
    bar = np.repeat((np.maximum.outer(x, x) < 0.5)[:, :, None], 50, axis=2)
    image = VoxelImage(bar.astype(np.uint8), (0.05,) * 3, periodic=True)
    plain = AsBuilt(offset=0.0, sink=0.0, dross=0.0, beads=0.0, coverage=(0.0, 0.0, 0.0), layer=0.0)
    wider = part_offset_for_density(image, plain, (1.4 / 2.5) ** 2)
    assert wider == pytest.approx(0.2, abs=0.03)
    surface = plain.replace(dross=0.1, dross_exponent=3.0)
    cell = TPMS(surface="gyroid", variant="sheet", cell_size=5.0, volume_fraction=0.2).generate(
        Domain.cube(5.0), 0
    )
    drawn = as_built_part(cell, surface, shape=48).data.mean()
    assert drawn > 0.21
    for weighed in (0.27, 0.15):
        offset = part_offset_for_density(cell, surface, weighed, shape=48)
        built = as_built_part(cell, surface.replace(offset=offset), shape=48)
        assert built.data.mean() == pytest.approx(weighed, abs=2e-3)
        assert (offset > 0) == (weighed > drawn)
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6],
             [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]  # fmt: skip
    corners = [[x, y, z] for z in (0.0, 4.0) for x, y in ((0, 0), (4, 0), (4, 4), (0, 4))]
    cube = SurfaceMesh(np.array(corners, dtype=float), np.array(faces))
    thinner = part_offset_for_density(cube, plain, (3.6 / 4.0) ** 3, shape=64, plate=False)
    assert thinner == pytest.approx(-0.2, abs=0.02)
    for density in (0.0, 1.0):
        with pytest.raises(ValueError, match="relative density"):
            part_offset_for_density(cell, surface, density)
