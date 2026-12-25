"""Quantities compared with their own scale: small numbers (lengths of a micrometre or a
nanometre in metres, moduli in another unit) give the results of those of about 1."""

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.fracture import lefm
from morphogen.fracture.mixed import KinkedCrack
from morphogen.homogenization.acoustics import panel_transmission
from morphogen.homogenization.bounds import cubic_shear_bounds, levin_expansion
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.interop.arrays import spectral_grid
from morphogen.io.dem import particles
from morphogen.io.vtk import write_vti
from morphogen.kernels.collective import stealthy_wave_vectors
from morphogen.lattices import lattice_structure
from morphogen.lattices.hierarchy import LatticeBeam, nested_lattice
from morphogen.mesh.curved import _project
from morphogen.mesh.polycrystal import _split_segments
from morphogen.mesh.surface import surface_mesh
from morphogen.mesh.tetra import TetMesh
from morphogen.models.base import model_from_config
from morphogen.models.image import ImageModel
from morphogen.models.particles import ellipsoid_area
from morphogen.morphology.reconstruction import descriptors_of_image


def uniform(low, high):
    return {"type": "uniform", "low": low, "high": high}


#: Kinds with thresholds set by a fraction, cells made of spheres or a contact: their lengths
#: times ``s``
KINDS = {
    "boolean_function": lambda s: {
        "radius": s, "coverage": 1.5, "volume_fraction": 0.4, "height": uniform(0.6 * s, 1.4 * s)},
    "cox_function": lambda s: {
        "function": {"type": "boolean_function", "radius": 0.5 * s, "intensity": 2.0 / s**3,
                     "volume_fraction": 0.15},
        "aggregates": {"type": "boolean_spheres", "radius": 1.5 * s, "volume_fraction": 0.3}},
    "sequential_cox_function": lambda s: {
        "grains": {"type": "sequential_cox_boolean", "radius_1": 0.6 * s, "radius_2": s,
                   "coverage_1": 0.6, "coverage_2": 0.3},
        "heights": [s, uniform(0.5 * s, 1.5 * s)], "volume_fraction": 0.15},
    "coupled_alternate": lambda s: {
        "radius": s, "height": uniform(0.6 * s, 1.4 * s), "coverage": 6.0, "volume_fraction": 0.4},
    "mosaic_function": lambda s: {
        "surface_densities": [1.0 / s], "values": [{"type": "gamma", "mean": s, "std": 0.5 * s}],
        "phase_fractions": [0.3, 0.3, 0.4]},
    "seeded_laguerre": lambda s: {
        "diameter": uniform(1.5 * s, 2.5 * s), "aspect_ratio": 2.0, "phase_fractions": [0.4, 0.6]},
    "roughness_transfer": lambda s: {
        "peak_intensity": 0.5 / s**2, "peak_radius": s, "peak_height": uniform(0.2 * s, 0.6 * s),
        "depth": 0.3 * s, "increments": 8, "resolution": 64},
}  # fmt: skip


@pytest.mark.parametrize("kind", KINDS)
def test_a_structure_is_the_same_in_any_unit(kind):
    def realization(s):
        model = model_from_config({"type": kind, **KINDS[kind](s)})
        box = Domain(size=(8.0 * s,) * 3, periodic=model.supports_periodic)
        return model, model.generate(box, seed=3)

    (model, ours), (small, other) = realization(1.0), realization(2.0**-30)
    assert np.array_equal(other.voxelize(shape=24).data, ours.voxelize(shape=24).data)
    if hasattr(model, "field_thresholds"):
        thresholds = 2.0**30 * small.field_thresholds()
        np.testing.assert_allclose(thresholds, model.field_thresholds(), rtol=1e-9)
    if kind == "roughness_transfer":
        assert np.array_equal(2.0**30 * other.heights, ours.heights)
    if kind == "mosaic_function":
        fractions = [small.phase_fraction(k) for k in range(3)]
        np.testing.assert_allclose(fractions, [0.3, 0.3, 0.4], rtol=1e-9)


def cylinder(n, edge, axis=2, shape=None):
    """The distance to a cylinder of radius 0.3 through a cube, along one of its axes."""
    x = (np.arange(n) + 0.5) / n - 0.5
    distance = edge * (np.hypot(x[:, None], x[None, :]) - 0.3)
    layers = np.repeat(distance[:, :, None], shape or n, axis=2)
    return VoxelImage(np.moveaxis(layers, 2, axis).astype(np.float32), (edge / n,) * 3,
                      name="level_set")  # fmt: skip


@pytest.mark.parametrize("edge", [1.0, 0.99, 1.01, 1e-3, 1e-6, 1e-9])
@pytest.mark.parametrize("axis", [0, 2])
def test_the_ends_of_a_part_are_its_sections(axis, edge):
    """Those of its closed surface, on the faces of the box, whatever the size of the voxels."""
    pytest.importorskip("skimage")
    image = cylinder(24, edge, axis)
    (whole,) = particles(image)
    for surface in (surface_mesh(image), whole.surface):
        vertices = surface.vertices / edge
        across = np.delete(vertices, axis, axis=1) - 0.5
        for face in (0.0, 1.0):
            end = np.abs(vertices[:, axis] - face) < 1e-9
            assert np.hypot(*across[end].T).max() == pytest.approx(0.3, abs=1e-3)
        volume = surface.volume() / edge**3
        assert volume == pytest.approx(np.pi * 0.3**2, rel=5e-3)
        assert surface.area() / edge**2 == pytest.approx(2.0 * np.pi * 0.3 * 1.3, rel=1e-2)


def test_a_sheet_of_one_voxel_has_upright_walls():
    pytest.importorskip("skimage")
    surface = surface_mesh(cylinder(24, 1.0, shape=1))
    low, high = (surface.vertices[surface.vertices[:, 2] == z, :2] for z in (0.0, 1.0 / 24.0))
    assert len(low) + len(high) == len(surface.vertices)
    assert np.array_equal(np.unique(low, axis=0), np.unique(high, axis=0))
    assert surface.volume() == pytest.approx(np.pi * 0.3**2 / 24.0, rel=5e-3)


@pytest.mark.parametrize("unit", [1.7, 1e-3, 1e-6, 1e-9])
def test_the_closed_surfaces_of_a_part_of_any_size(unit):
    pytest.importorskip("skimage")
    model = model_from_config({"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.3})
    part = model.generate(Domain(size=(6.0,) * 3, periodic=False), seed=2)
    field = part.phase_level_set(1, shape=32)
    small = VoxelImage(unit * field.data, tuple(unit * h for h in field.spacing), name=field.name)
    ours, other = surface_mesh(field), surface_mesh(small)
    np.testing.assert_allclose(other.vertices, unit * ours.vertices, atol=1e-5 * unit)
    assert np.array_equal(other.faces, ours.faces)
    edges = np.sort(ours.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] % 2 == 0)  # (watertight)
    volumes = [p.volume for p in particles(field)]
    np.testing.assert_allclose([p.volume for p in particles(small)],
                               unit**3 * np.array(volumes), rtol=1e-5)  # fmt: skip
    assert sum(volumes) == pytest.approx(ours.volume(), rel=1e-3)


def test_a_huge_value_far_from_a_surface_does_not_change_it():
    """As that of a function divided by its gradient where the gradient vanishes: thin sheets,
    many of whose cubes of samples have faces that two surfaces cross."""
    pytest.importorskip("skimage")
    x, y, z = 2.0 * np.pi * 2.3 * np.indices((40,) * 3) / 40
    gyroid = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    sheets = (np.abs(gyroid) - 0.18).astype(np.float32)
    ours = surface_mesh(VoxelImage(sheets, name="level_set"))
    sheets[sheets > 1.1] = 1e12
    other = surface_mesh(VoxelImage(sheets, name="level_set"))
    np.testing.assert_allclose(other.vertices, ours.vertices, atol=1e-6)
    assert np.array_equal(other.faces, ours.faces)


@pytest.mark.parametrize(
    "level, step",
    [(300.0, 0.01), (293.15, 0.01), (101325.0, 1.0), (60000.0, 1.0), (0.4, 0.1), (0.3, 0.1),
     (0.4, 1 / 255)],
)  # fmt: skip
@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_the_surface_at_a_level_that_is_not_zero(level, step, kind):
    """A temperature to 0.01 K, a pressure to 1 Pa, grey levels: many samples are at the level, to
    the rounding of decimals (0.4 in single precision, 3 times 0.1), or the digits of single
    precision end near the steps. The surface of the difference."""
    pytest.importorskip("skimage")
    x = (np.indices((24,) * 3) + 0.5) / 24
    waves = np.sin(2.0 * np.pi * x[0]) + np.sin(2.0 * np.pi * x[1]) + np.sin(2.0 * np.pi * x[2])
    steps = np.round(6.0 * waves)
    values = (step * np.round(level / step + steps)).astype(kind)
    ours = surface_mesh(VoxelImage(values, spacing=1 / 24, name="grey"), level=level)
    zero = surface_mesh(VoxelImage(steps, spacing=1 / 24, name="grey"))
    np.testing.assert_allclose(ours.vertices, zero.vertices, atol=2e-4)
    assert np.array_equal(ours.faces, zero.faces)
    edges = np.sort(ours.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] % 2 == 0)


@pytest.mark.parametrize("base, step", [(2048.0, 2.0), (10000.0, 8.0), (512.0, 0.5)])
def test_a_level_between_two_values_of_an_image_in_half_precision(base, step):
    """2129 between 2128 and 2130, the nearest values of the type: the surface stays between."""
    pytest.importorskip("skimage")
    x = (np.indices((24,) * 3) + 0.5) / 24 - 0.5
    steps = np.round(20.0 * (np.sqrt((x**2).sum(axis=0)) - 0.3))
    values = (base + step * (40 + steps)).astype(np.float16)
    for part in (0.25, 0.5, 0.75):
        ours = surface_mesh(VoxelImage(values, spacing=1 / 24, name="grey"),
                            level=base + step * (40 + part))  # fmt: skip
        whole = surface_mesh(VoxelImage(steps - part, spacing=1 / 24, name="grey"))
        np.testing.assert_allclose(ours.vertices, whole.vertices, atol=1e-6)
        assert np.array_equal(ours.faces, whole.faces)


@pytest.mark.parametrize("origin", [0.0, -0.4, 100.0])
def test_the_faces_of_an_open_surface_are_seen_from_the_void(origin):
    """Counter-clockwise, wherever the box stands: the sign of a volume told their side."""
    x = np.indices((12, 11, 10)) + 0.5
    for data in (x[0] - 5.2, 5.2 - x[0], 3.1 - np.sqrt(((x.T - 5.5) ** 2).sum(axis=-1)).T):
        image = VoxelImage(data, spacing=1.0, origin=(origin,) * 3, name="level_set")
        surface = surface_mesh(image, closed=False)
        towards = np.array(np.gradient(data))  # (from the solid to the void)
        at = np.clip(surface.vertices[surface.faces].mean(axis=1) - origin, 0, 9.9).astype(int)
        assert (np.sum(surface.face_normals() * towards[:, *at.T].T, axis=1) > 0).all()


def test_values_missing_away_from_a_surface_do_not_hide_it():
    pytest.importorskip("skimage")
    x = (np.indices((24,) * 3) + 0.5) / 24 - 0.5
    distance = np.sqrt((x**2).sum(axis=0))
    ball = distance - 0.3
    corner = np.zeros(ball.shape, dtype=bool)
    corner[0, 0, 0] = True
    for missing in (distance < 0.1, corner, distance > 0.45):  # in the solid, out of it
        masked = VoxelImage(np.where(missing, np.nan, ball), spacing=1 / 24, name="grey")
        for closed in (True, False):
            whole = surface_mesh(VoxelImage(ball, spacing=1 / 24, name="grey"), closed=closed)
            ours = surface_mesh(masked, closed=closed)
            assert len(ours.faces) == len(whole.faces) and np.isfinite(ours.vertices).all()
            assert ours.volume() == pytest.approx(whole.volume(), rel=1e-9)
    solid = np.pad(ball < 0.0, 1)  # known at the samples whose edges cross the surface alone
    beside = [np.roll(solid, s, a)[1:-1, 1:-1, 1:-1] for a in range(3) for s in (-1, 1)]
    hidden = np.all(beside == (ball < 0.0), axis=0)
    assert hidden.mean() > 0.8
    whole = surface_mesh(VoxelImage(ball, spacing=1 / 24, name="grey"))
    ours = surface_mesh(VoxelImage(np.where(hidden, np.nan, ball), spacing=1 / 24, name="grey"))
    assert ours.volume() == pytest.approx(whole.volume(), rel=1e-6)
    half = VoxelImage(np.where(x[0] > 0.0, np.nan, ball), spacing=1 / 24, name="grey")
    assert 0 < len(surface_mesh(half, closed=False).faces) < len(whole.faces)
    shell = (distance > 0.2) & (distance < 0.4)  # (all of the surface is among them)
    for hidden, field in ((x[0] > 0.0, ball), (shell, ball), (distance > 0.45, -ball)):
        for caps in ("box", "centres"):
            masked = VoxelImage(np.where(hidden, np.nan, field), spacing=1 / 24, name="grey")
            with pytest.raises(ValueError, match="reaches values that are missing"):
                surface_mesh(masked, caps=caps)


def test_infinite_values_are_large_ones_for_a_surface():
    """A function known near its zero alone, infinite beyond on one side or on both, on the faces
    of the box too; and one that is infinite everywhere, whose surface is between the voxels."""
    x = (np.indices((24,) * 3) + 0.5) / 24 - 0.5
    for field in (np.sqrt((x**2).sum(axis=0)) - 0.3, np.hypot(x[0], x[1]) - 0.31):
        far = np.copysign(np.inf, field)
        for closed in (True, False):
            whole = surface_mesh(VoxelImage(field, spacing=1 / 24, name="grey"), closed=closed)
            for beyond in (field < -0.1, field > 0.1, abs(field) > 0.1):
                known = VoxelImage(np.where(beyond, far, field), spacing=1 / 24, name="grey")
                ours = surface_mesh(known, closed=closed)
                assert ours.area() == pytest.approx(whole.area(), rel=1e-9)
                assert not closed or ours.volume() == pytest.approx(whole.volume(), rel=1e-9)
        signs = surface_mesh(VoxelImage(far, spacing=1 / 24, name="grey"))
        assert signs.volume() == pytest.approx(np.mean(field < 0), rel=0.04)


@pytest.mark.parametrize("value", [1.0, 1e-6, 1e5])
def test_a_crack_one_voxel_wide_between_infinite_values(value):
    """And a plate of one voxel among them: closed surfaces, of the volume of the voxels."""
    for inside, n in ((value, 7**3 - 49), (-value, 49)):
        field = np.full((7, 7, 7), -np.copysign(np.inf, inside))
        field[3] = inside
        ours = surface_mesh(VoxelImage(field, spacing=1.0, name="grey"))
        assert ours.volume() == pytest.approx(n, rel=1e-5)
        edges = np.sort(ours.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)


def test_a_surface_does_not_depend_on_the_order_of_the_memory():
    x = (np.indices((20, 24, 28)) + 0.5) / 24 - 0.5
    field = (np.sin(9 * x[0]) + np.cos(7 * x[1]) * np.sin(8 * x[2])).astype(np.float32)
    ours = surface_mesh(VoxelImage(field, spacing=1 / 24, name="grey"))
    for same in (np.asfortranarray(field), field.transpose(2, 0, 1).copy().transpose(1, 2, 0)):
        other = surface_mesh(VoxelImage(same, spacing=1 / 24, name="grey"))
        np.testing.assert_array_equal(other.vertices, ours.vertices)
        np.testing.assert_array_equal(other.faces, ours.faces)


def test_a_steep_place_does_not_hold_the_other_nodes_of_a_surface():
    """The nodes brought onto a surface by the slope of its function there."""

    class Plane:
        spacing = np.full(3, 1e-2)

        def gap(self, a, b, points):
            slope = np.where(points[:, 0] > 0.7, 1e9, 1.0)
            return slope * points[:, 2], slope[:, None] * np.array([0.0, 0.0, 1.0])

    points = np.array([[x, 0.0, 0.05] for x in (0.0, 0.2, 0.4, 0.6, 0.8)])
    found, reached = _project(Plane(), points, 0, 1, np.ones((5, 3)), np.ones(5))
    assert reached.all()
    np.testing.assert_allclose(found, points * [1.0, 1.0, 0.0], atol=1e-12)


#: Laws of heights whose largest values are far above most of the others
LONG_TAILS = [{"type": "lognormal", "mean": 1.0, "std": 5.0},
              {"type": "lognormal", "mean": 1.0, "std": 30.0},
              {"type": "weibull", "shape": 0.25, "scale": 1.0}]  # fmt: skip


@pytest.mark.parametrize("height", LONG_TAILS, ids=["cv 5", "cv 30", "weibull"])
@pytest.mark.parametrize("kind", [
    "boolean_function", "dead_leaves_function", "alternate_function", "cox_function",
    "hierarchical_function", "sequential_cox_function", "coupled_alternate", "mosaic_function",
])  # fmt: skip
def test_the_fraction_above_a_threshold_whatever_the_tail_of_the_heights(kind, height):
    """The largest height does not set the precision of the threshold."""
    function = {"radius": 1.0, "height": height}
    settings = {
        "cox_function": {
            "function": {"type": "boolean_function", **function, "coverage": 2.0,
                         "volume_fraction": 0.2},
            "aggregates": {"type": "boolean_spheres", "radius": 5.0, "volume_fraction": 0.5}},
        "sequential_cox_function": {
            "grains": {"type": "sequential_cox_boolean", "radius_1": 0.6, "radius_2": 1.0,
                       "coverage_1": 0.6, "coverage_2": 0.3},
            "heights": [height, height], "volume_fraction": 0.2},
        "hierarchical_function": {**function, "cell_intensity": 0.01, "intensity": 0.5,
                                  "volume_fraction": 0.2},
        "coupled_alternate": {**function, "coverage": 6.0, "volume_fraction": 0.2},
        "mosaic_function": {"surface_densities": [1.0], "values": [height],
                            "volume_fraction": 0.2},
    }.get(kind, {**function, "volume_fraction": 0.2})  # fmt: skip
    if kind == "boolean_function":
        settings["coverage"] = 2.0
    model = model_from_config({"type": kind, **settings})
    (t,) = model.field_thresholds()
    above = model.exceedance(t) if hasattr(model, "exceedance") else 1.0 - model.distribution(t)
    assert float(above) == pytest.approx(0.2, abs=1e-9)


def test_the_segments_of_a_small_face_are_cut_where_they_cross():
    ends = 1e-8 * np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    points, segments = _split_segments(ends, [(0, 1), (2, 3)], 1e-14)
    np.testing.assert_allclose(points[4], [5e-9, 5e-9], rtol=1e-9)
    assert segments == [(0, 4), (1, 4), (2, 4), (3, 4)]


def test_the_area_of_a_small_ellipsoid():
    area = ellipsoid_area([5.0, 2.0], [2.0, 2.0], [1.0, 2.0])
    small = ellipsoid_area([5e-9, 2e-9], [2e-9, 2e-9], [1e-9, 2e-9])
    np.testing.assert_allclose(small, 1e-18 * area, rtol=1e-12)


@pytest.mark.parametrize(("n", "chi"), [(55, 0.37), (125, 0.45), (230, 0.37)])
def test_the_shells_of_wave_vectors_are_complete_in_any_box(n, chi):
    def indices(edge):
        k = stealthy_wave_vectors(n, [edge] * 3, chi) * edge / (2.0 * np.pi)
        return sorted(map(tuple, np.round(k).astype(int).tolist()))

    expected = indices(1.0)
    for edge in (1e-9, 1e-6, 1e-5, 1e6):
        assert indices(edge) == expected


def test_the_sections_of_a_small_image_give_the_same_descriptors():
    data = np.random.default_rng(3).random((12, 12, 1)) < 0.4

    def target(h):
        image = VoxelImage(data.astype(np.uint8), (h, h, h), periodic=True)
        return descriptors_of_image(image, (12, 12, 12), (h, h, h), max_lag=4 * h)

    ours, small = target(1.0), target(1e-9)
    assert np.array_equal(small.mask, ours.mask)
    np.testing.assert_allclose(small.two_point, ours.two_point, atol=1e-12)


def test_the_struts_of_a_small_lattice_keep_their_beams():
    def total(scale):
        s = lattice_structure((1, 1, 1), scale, ("octet",), 0.02 * scale)
        s.nodes = s.nodes * np.array([1.0, 1.02, 1.05])  # struts of three close lengths
        frame = nested_lattice(s, LatticeBeam("cubic", cells=4, radius=0.1))
        p, q = frame.nodes[frame.struts[:, 0]], frame.nodes[frame.struts[:, 1]]
        return np.linalg.norm(q - p, axis=1).sum() / scale

    assert total(1e-8) == pytest.approx(total(1.0), rel=1e-9)


def test_a_thin_film_of_two_stiffnesses_is_not_isotropic():
    """Turned by a quarter of a turn, it lets the same diffuse field through."""
    along = 1e-8 * np.array([[1.0, 0.1, 0.0], [0.1, 0.02, 0.0], [0.0, 0.0, 0.03]])
    across = along[np.ix_([1, 0, 2], [1, 0, 2])]
    f = [1e6, 3e6]
    a, b = (panel_transmission(f, mass=4e-3, bending=d, loss=0.02, incidence="diffuse")["loss"]
            for d in (along, across))  # fmt: skip
    np.testing.assert_allclose(a, b, rtol=1e-9)


def test_the_bounds_do_not_depend_on_the_unit_of_the_moduli():
    low, high = cubic_shear_bounds(168.0, 121.0, 75.0)  # copper (GPa)
    small = cubic_shear_bounds(168e-10, 121e-10, 75e-10)
    assert small == pytest.approx((1e-10 * low, 1e-10 * high), rel=1e-12, abs=0.0)
    assert low < 0.95 * high

    def expansion(unit):
        a = Material(young=70.0 * unit, poisson=0.3, expansion=2.3e-5)
        b = Material(young=400.0 * unit, poisson=0.2, expansion=4e-6)
        return levin_expansion([0.7, 0.3], [a, b], 90.0 * unit)

    assert expansion(1e-10) == pytest.approx(expansion(1.0), rel=1e-12)


def test_two_small_grids_are_not_one(tmp_path):
    data = np.zeros((4, 4, 4), np.uint8)
    ref = VoxelImage(data, (2e-9,) * 3, name="phase")
    same = VoxelImage(data, (2e-9 * (1 + 1e-9),) * 3, (1e-16, 0.0, 0.0), name="same")
    write_vti(tmp_path / "same.vti", [ref, same])
    for other in (VoxelImage(data, (5e-9,) * 3, name="other"),
                  VoxelImage(data, (2e-9,) * 3, (2e-9, 0.0, 0.0), name="other")):  # fmt: skip
        with pytest.raises(ValueError, match="same grid"):
            write_vti(tmp_path / "two.vti", [ref, other])


def test_the_mesh_of_the_phases_is_that_of_the_box_of_the_crack():
    corners = 1e-9 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    phases = TetMesh(corners, np.array([[0, 1, 2, 3]]), np.zeros(1, int), (0,) * 3, (1e-9,) * 3)
    crack = KinkedCrack(((0.0, 1e-9, 0.0), (5e-10, 1e-9, 0.0)))
    with pytest.raises(ValueError, match="not that of the box"):
        lefm.crack_mesh((0.0, 0.0, 0.0), (2e-9,) * 3, crack, 1e-9, morphology=phases)


def test_the_voxels_of_a_spectral_solver_are_cubic_at_any_scale():
    data = np.zeros((4, 4, 4), np.uint8)
    cube = VoxelImage(data, (2e-9,) * 3, periodic=True)
    assert spectral_grid(cube)["domain_extent"] == pytest.approx(8e-9, rel=1e-12)
    with pytest.raises(ValueError, match="cubic"):
        spectral_grid(VoxelImage(data, (2e-9, 2e-9, 3e-9), periodic=True))


def test_a_periodic_domain_takes_the_whole_of_a_small_image(tmp_path):
    data = np.random.default_rng(1).integers(0, 2, (10, 10, 10)).astype(np.uint8)
    np.save(tmp_path / "image.npy", data)
    model = ImageModel(file=str(tmp_path / "image.npy"), spacing=1e-7)
    whole = model.generate(Domain(size=(1e-6,) * 3), seed=0)
    assert np.array_equal(whole.voxelize(shape=(10, 10, 10)).data, data)
    with pytest.raises(ValueError, match="whole image"):
        model.generate(Domain(size=(1e-6, 1e-6, 0.995e-6)), seed=0)
