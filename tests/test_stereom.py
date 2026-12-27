"""The stereom of echinoderms (theory.md §402) and the sea urchin of Jessop et al. (2024)."""

import json
import math
import os

import numpy as np
import pytest
from scipy import ndimage

import morphogen as mg
from morphogen import analysis
from morphogen.models import stereom as st
from morphogen.models.base import Microstructure
from morphogen.models.stereom import Stereom, StereomStructure
from morphogen.validation import sea_urchin

SCAN = os.environ.get("MORPHOGEN_STEREOM", "")
#: Three layers, one of them graded, merging over 30 um
PLATE = Stereom(
    layers=(
        {"type": "disordered", "volume_fraction": [0.55, 0.4]},
        "diamond",
        {"type": "primitive", "volume_fraction": [0.3, 0.5]},
    ),
    transition=30.0,
    n_waves=32,
)


def test_the_distribution_of_the_nodal_functions():
    """Against the values at random points of the cell; the surfaces halve their cells."""
    u, v, w = np.random.default_rng(0).uniform(0.0, 2.0 * math.pi, (3, 400_000))
    values = {
        "primitive": np.cos(u) + np.cos(v) + np.cos(w),
        "diamond": np.sin(u + v + w) + 2.0 * np.sin(u) * np.sin(v) * np.sin(w),
    }
    for surface, f in values.items():
        assert st.nodal_fraction(surface, 0.0) == pytest.approx(0.5, abs=1e-6)
        levels = np.array([-1.2, -1.0, -0.5, 0.3, 0.9])
        assert st.nodal_fraction(surface, levels) == pytest.approx(
            [(f <= t).mean() for t in levels], abs=0.004)  # fmt: skip
        fractions = np.array([0.1, 0.31, 0.5, 0.8])
        assert st.nodal_fraction(surface, st.nodal_level(surface, fractions)) == pytest.approx(
            fractions, abs=1e-4)  # fmt: skip


def test_the_kernels_against_the_functions():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 5.0, (50, 3))
    u, v, w = 2.0 * math.pi * x.T
    for surface, f in (
        ("primitive", np.cos(u) + np.cos(v) + np.cos(w)),
        ("diamond", np.sin(u + v + w) + 2.0 * np.sin(u) * np.sin(v) * np.sin(w)),
    ):
        lattice = st.Lattice(surface, np.eye(3), np.zeros(3), [], [], [])
        assert lattice.at_points(x)[0] == pytest.approx(f, abs=1e-12)


@pytest.mark.parametrize(("periodic", "axis"), [(False, 2), (True, 0)])
def test_the_fraction_at_each_height(periodic, axis):
    """That asked, on average over realizations: in the layers, graded or not, and across their
    transitions, the faces of a periodic box included."""
    size = [200.0, 200.0, 200.0]
    size[axis] = 240.0
    domain = mg.Domain(size=tuple(size), periodic=periodic, unit="um")
    model = Stereom(PLATE.layers, axis=axis, transition=30.0, n_waves=32)
    heights = np.array(
        [1.0, 20.0, 60.0, 75.0, 80.0, 85.0, 120.0, 155.0, 160.0, 170.0, 220.0, 239.0]
    )
    points = np.random.default_rng(1).uniform(0.0, 1.0, (len(heights) * 150, 3)) * domain.lengths
    points[:, axis] = np.repeat(heights, 150)
    runs = [model.generate(domain, seed) for seed in range(200)]
    found = np.mean([m.contains(points).reshape(-1, 150).mean(axis=1) for m in runs], axis=0)
    expected = runs[0].fraction_at(heights)
    assert found == pytest.approx(expected, abs=0.015)
    if not periodic:
        assert expected[[1, 6, 10]] == pytest.approx([0.55 - 0.15 / 4, 0.31, 0.45], abs=1e-9)
    # the mean over the box, integrated exactly
    fine = (np.arange(24000) + 0.5) / 100.0
    assert model.theory(domain)["volume_fraction"] == pytest.approx(
        runs[0].fraction_at(fine).mean(), abs=1e-7)  # fmt: skip


@pytest.mark.parametrize(("surface", "angle"), [("primitive", 77.0), ("diamond", 90.0)])
def test_the_correlation_of_a_displaced_lattice(surface, angle):
    """The closed form of the harmonics, over realizations of the displacements and of the
    position of the lattice, and what is left of it at long range."""
    axes = st.lattice_axes(1.0, angle)
    cosines = (axes.T @ axes)[np.triu_indices(3, 1)]
    assert np.degrees(np.arccos(cosines)) == pytest.approx([angle] * 3)
    shifts = np.array([[0.1, 0.05, 0.0], [0.2, -0.2, 0.1], [0.5, 0.3, 0.4], axes[:, 0],
                       2.0 * axes[:, 0] + axes[:, 1]])  # fmt: skip
    if surface == "diamond":
        shifts[3:] = 0.5 * (axes[:, 0] + axes[:, 1]), axes[:, 0] + axes[:, 1]
    domain = mg.Domain.cube(10.0, periodic=False)
    products, variance = np.zeros(len(shifts)), 0.0
    for seed in range(800):
        rng = np.random.default_rng(seed)
        waves = st._displacement_waves(rng, 128, 0.15, 1.0, domain)
        offset = rng.uniform(0.0, 2.0 * math.pi, 3)
        lattice = st.Lattice(surface, np.linalg.inv(axes), offset, *waves)
        x = rng.uniform(0.0, 10.0, (50, 3))
        # one call for all the shifts: thousands of small parallel ones crawl on busy cores
        f = lattice.at_points(np.concatenate([x, *(x + r for r in shifts)]))[0]
        f, shifted = f[: len(x)], f[len(x) :].reshape(len(shifts), -1)
        variance += (f**2).mean()
        products += (f * shifted).mean(axis=1)
    expected = st.nodal_correlation(surface, shifts, 1.0, 0.15, 1.0, angle)
    assert products / variance == pytest.approx(expected, abs=0.03)
    # far away, only the Bragg peaks are left
    far = 40.0 * axes[:, 0]
    order = st.long_range_order(surface, 0.15, 1.0, angle)
    assert st.nodal_correlation(surface, far, 1.0, 0.15, 1.0, angle)[0] == pytest.approx(order)
    if angle == 90.0:
        assert order == pytest.approx(math.exp(-12.0 * math.pi**2 * 0.15**2))


def test_the_displacement_field():
    """Its root mean square along each axis and its correlation, in free and periodic boxes."""
    points = np.random.default_rng(0).uniform(0.0, 6.0, (200, 3))
    for periodic in (False, True):
        domain = mg.Domain.cube(6.0, periodic=periodic)
        square, product = np.zeros(3), 0.0
        for seed in range(300):
            waves = st._displacement_waves(np.random.default_rng(seed), 64, 0.3, 1.0, domain)
            lattice = st.Lattice("primitive", np.eye(3), np.zeros(3), *waves)
            d = lattice.displacement(points)
            square += (d**2).mean(axis=0)
            product += (d * lattice.displacement(points + np.eye(3)[1])).mean()
        assert np.sqrt(square / 300) == pytest.approx([0.3] * 3, rel=0.05)
        assert product / 300 / 0.09 == pytest.approx(math.exp(-0.5), abs=0.05)


def test_a_crystal_in_a_periodic_box():
    """Aligned cells without disorder: the TPMS of the same fraction, shifted."""
    domain = mg.Domain.cube(2.0)
    layer = {"type": "primitive", "cell_size": 1.0, "volume_fraction": 0.4, "angle": 90.0,
             "disorder": 0.0, "tilt": 0.0, "twist": 0.0}  # fmt: skip
    for kind, planes, surface in (("primitive", [1, 0, 0], "schwarz_p"),
                                  ("diamond", [0, 1, 0], "schwarz_d")):  # fmt: skip
        model = Stereom(layers=({**layer, "type": kind, "planes": planes},))
        micro = model.generate(domain, 1)
        assert micro.lattice_error == pytest.approx(0.0, abs=1e-12)
        assert model.theory()["long_range_order"] == 1.0
        image = micro.voxelize(64)
        assert image.data.mean() == pytest.approx(0.4, abs=0.004)
        tpms = mg.models.TPMS(
            surface=surface, variant="network", cell_size=1.0, volume_fraction=0.4
        )
        other = tpms.generate(domain).voxelize(64)
        assert analysis.specific_surface(image) == pytest.approx(
            analysis.specific_surface(other), rel=0.01)  # fmt: skip


def test_the_orientation_of_the_lattices():
    """The normal of the planes at its tilt and azimuth, whatever the twist and the axis."""
    domain = mg.Domain.cube(200.0, periodic=False)
    for axis in range(3):
        for kind, planes, tilt in (("diamond", (1, 1, 1), 16.0), ("primitive", (1, 0, 0), 23.0)):
            model = Stereom(layers=({"type": kind, "azimuth": 40.0},), axis=axis)
            normal = np.array(planes) @ model.generate(domain, axis).lattices[0].reciprocal
            normal /= np.linalg.norm(normal)
            assert math.degrees(math.acos(normal[axis])) == pytest.approx(tilt)
            side = math.atan2(normal[(axis + 2) % 3], normal[(axis + 1) % 3])
            assert math.degrees(side) == pytest.approx(40.0)
    # an oriented cell keeps its edges and its angles
    cell = np.linalg.inv(model.generate(domain, 7).lattices[0].reciprocal)
    assert np.linalg.norm(cell, axis=0) == pytest.approx([26.0] * 3)


@pytest.mark.parametrize("periodic", [False, True])
def test_the_implicit_function(periodic):
    """One function on grids and at points, of slope 1 at the surface, periodic with the box,
    negative in the solid of the voxels; written and read again."""
    domain = mg.Domain(size=(130.0, 140.0, 270.0), periodic=periodic, unit="um")
    micro = PLATE.generate(domain, 4)
    grid = domain.grid(voxel_size=10.0)
    points = grid.center_points()
    image = micro.voxelize(grid=grid)
    level = micro.level_set(grid=grid).data
    assert np.array_equal(level <= 0.0, image.data == 1)
    assert np.array_equal(micro.contains(points).reshape(grid.shape), image.data == 1)
    values = micro.level_set_at(points)
    assert values.reshape(grid.shape) == pytest.approx(level, abs=1e-3)
    again = Microstructure.from_dict(json.loads(json.dumps(micro.to_dict())))
    assert isinstance(again, StereomStructure)
    assert np.array_equal(again.voxelize(grid=grid).data, image.data)
    near = np.random.default_rng(2).uniform(domain.lower, domain.upper, (20000, 3))
    near = near[np.abs(micro.level_set_at(near)) < 0.02]
    step = 1e-3 * np.eye(3)
    slope = [(micro.level_set_at(near + e) - micro.level_set_at(near - e)) / 2e-3 for e in step]
    assert np.linalg.norm(slope, axis=0) == pytest.approx(np.ones(len(near)), abs=0.1)
    if periodic:
        shifted = points + domain.lengths * [1.0, -1.0, 2.0]
        assert micro.level_set_at(shifted) == pytest.approx(values, abs=1e-6)
        assert 0.0 < micro.summary()["lattice_error"] < 0.4


def test_the_plate_is_one_piece():
    """The calcite and the pores of the three layers, each connected across the plate."""
    domain = mg.Domain(size=(200.0, 200.0, 400.0), periodic=False, unit="um")
    micro = Stereom().generate(domain, 2)
    image = micro.voxelize(voxel_size=2.0)
    for phase in (0, 1):
        pieces, _ = ndimage.label(image.data == phase)
        sizes = np.bincount(pieces.ravel())[1:]
        assert sizes.max() > 0.995 * sizes.sum()
        largest = pieces == 1 + sizes.argmax()
        assert largest[:, :, 0].any() and largest[:, :, -1].any()
    layers = micro.layer_at([[100.0, 100.0, z] for z in (10.0, 200.0, 390.0)])
    assert layers.tolist() == [0, 1, 2]


@pytest.mark.parametrize("kind", ["primitive", "diamond", "disordered"])
def test_against_the_samples_of_the_sea_urchin(kind):
    """The cubes of 160 um of Table 1 of Jessop et al. (2024), eight of each stereom: the
    trabeculae within 13 % of their mean, the surface within 8 %, the pores 7 to 17 % too
    small (theory notes)."""
    table = dict(zip(sea_urchin.COLUMNS, sea_urchin.TABLE[kind].mean(axis=0), strict=True))
    images = [sea_urchin.sample(kind, seed) for seed in (0, 1)]
    runs = [sea_urchin.measures(image) for image in images]
    found = {key: np.mean([run[key] for run in runs]) for key in runs[0]}
    assert found["volume_fraction"] == pytest.approx(table["volume_fraction"], abs=0.015)
    assert found["solid_radius"] == pytest.approx(table["solid_radius"], rel=0.13)
    assert found["surface"] == pytest.approx(table["surface"], rel=0.08)
    assert 0.83 < found["pore_radius"] / table["pore_radius"] < 0.95
    assert found["curvature"] == pytest.approx(table["curvature"], abs=0.012)


def test_the_order_of_the_networks():
    """The share of the peaks in the spectrum of larger cubes: that of a crystal stays, that
    of the displaced lattices falls."""
    shares = {}
    for name, layer in (("crystal", {"disorder": 0.0}), ("diamond", {})):
        cubes = [sea_urchin.sample("diamond", 3, n, **layer) for n in (94, 188)]
        shares[name] = [sea_urchin.order(cube, 4) for cube in cubes]
    assert shares["crystal"][1] > 0.75
    assert shares["crystal"][1] > 0.95 * shares["crystal"][0]
    assert shares["diamond"][1] < 0.5 * shares["diamond"][0]


def test_the_connections_of_the_networks():
    """Six struts at the nodes of the Primitive, four at those of the Diamond network, one node
    per cell and eight; near four in the disordered layer of the model."""
    pytest.importorskip("skimage")
    for kind, struts, nodes, share in (("primitive", 6, 1, "more"), ("diamond", 4, 8, "four")):
        cube = sea_urchin.sample(kind, 1, disorder=0.0, angle=90.0, volume_fraction=0.4)
        found = sea_urchin.connections(cube)
        assert found["struts"] == pytest.approx(struts, abs=0.25)
        assert found[share] > 0.85
        assert found["nodes"] * st.STEREOMS[kind]["cell_size"] ** 3 == pytest.approx(
            nodes, rel=0.12
        )
    found = sea_urchin.connections(sea_urchin.sample("disordered", 1))
    assert 3.5 < found["struts"] < 4.2
    assert found["four"] > 0.5


def test_the_table_of_the_paper():
    """The means of the text of the paper: fractions and widths."""
    means = {k: dict(zip(sea_urchin.COLUMNS, v.mean(axis=0), strict=True))
             for k, v in sea_urchin.TABLE.items()}  # fmt: skip
    for kind, fraction, solid, pore in (
        ("diamond", 0.31, 5.2, 9.4),
        ("primitive", 0.38, 7.1, 10.3),
        ("disordered", 0.48, 11.0, 11.8),
    ):
        assert means[kind]["volume_fraction"] == pytest.approx(fraction, abs=0.006)
        assert means[kind]["solid_radius"] == pytest.approx(solid, abs=0.06)
        assert means[kind]["pore_radius"] == pytest.approx(pore, abs=0.06)
        assert st.STEREOMS[kind]["volume_fraction"] == fraction


def test_what_is_refused():
    domain = mg.Domain.cube(100.0, periodic=False)
    for layers, message in (
        ((), "at least one layer"),
        (("gyroid",), "a type of stereom"),
        (({"type": "diamond", "cell": 3.0},), "unknown keys"),
        (({"type": "diamond", "surface": "primitive"},), "unknown keys"),
        (({"type": "diamond", "cell_size": -1.0},), "cell_size"),
        (({"type": "diamond", "cell_size": True, "disorder": "x"},), "disorder"),
        (({"type": "diamond", "volume_fraction": 1.2},), "volume_fraction"),
        (({"type": "diamond", "volume_fraction": [0.1, 0.2, 0.3]},), "2 numbers"),
        (({"type": "diamond", "angle": 125.0},), "angle"),
        (({"type": "diamond", "planes": [0, 0, 0]},), "planes"),
        (({"type": "diamond", "planes": 1},), "planes"),
    ):
        with pytest.raises(ValueError, match=message):
            Stereom(layers=layers)
    with pytest.raises(ValueError, match="n_waves"):
        Stereom(n_waves=2)
    with pytest.raises(ValueError, match="axis"):
        Stereom(axis=3)
    thick = ({"type": "diamond", "thickness": 100.0}, "primitive")
    with pytest.raises(ValueError, match="nothing is left"):
        Stereom(layers=thick).generate(domain)
    with pytest.raises(ValueError, match="thinnest layer"):
        Stereom(transition=40.0).generate(domain)
    with pytest.raises(ValueError, match="starts at"):
        Stereom(layers=(thick[0], thick[0])).generate(domain)
    with pytest.raises(ValueError, match="add up to its 100"):
        Stereom(layers=({"type": "diamond", "thickness": 60.0},)).generate(mg.Domain.cube(100.0))
    with pytest.raises(ValueError, match="too small"):
        Stereom(layers=("disordered",)).generate(mg.Domain.cube(20.0))
    with pytest.raises(ValueError, match="cube of voxels"):
        sea_urchin.order(Stereom(layers=("diamond",)).generate(domain).voxelize((8, 8, 9)), 4)


@pytest.mark.skipif(not SCAN, reason="MORPHOGEN_STEREOM: the scan of the plate (2 GB)")
@pytest.mark.parametrize(("kind", "surface", "radius"), [
    ("primitive", 0.0889, 6.38), ("diamond", 0.0972, 4.75), ("disordered", 0.0674, 10.55),
])  # fmt: skip
def test_the_windows_of_the_scan(kind, surface, radius):
    """The table of the theory notes."""
    runs = [sea_urchin.measures(sea_urchin.window(SCAN, at)) for at in sea_urchin.WINDOWS[kind]]
    assert np.mean([run["surface"] for run in runs]) == pytest.approx(surface, rel=0.005)
    assert np.mean([run["solid_radius"] for run in runs]) == pytest.approx(radius, rel=0.005)
    with pytest.raises(ValueError, match="beyond the scan"):
        sea_urchin.window(SCAN, (950, 0, 0))
