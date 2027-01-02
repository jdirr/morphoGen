"""Tubes of wrapped plane cells (§520): their volumes, their meshes, which close on themselves, and
their stiffness, against the cell of the plane that they wrap."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization.beam_buckling import beam_buckling
from morphogen.homogenization.beam_sections import BeamProblem
from morphogen.homogenization.materials import Material
from morphogen.mesh.distance import is_closed
from morphogen.models import AuxeticLattice, PerforatedAuxetic, WrappedTube, model_from_config

SOLID = {1: Material(young=2000.0, poisson=0.35)}


def hexagons(**options):
    """Convex cells whose columns go along the tube, cut through their ribs h."""
    cell = AuxeticLattice(angle=18.0, length_ratio=1.25, link_ratio=0.7, thickness=0.25)
    return WrappedTube(**{"cell": cell, "around": 10, "layers": 3, "radius": 25.0,
                          "inner_radius": 15.0, "along": 1, "shift": 0.25, **options})  # fmt: skip


def test_the_dimensions_of_a_tube():
    model = hexagons(rings=(3.0, 2.0))
    domain = model.tube_domain(margin=1.0)
    tube = model.generate(domain)
    pitch = 2.0 * math.pi * 20.0 / 10
    assert tube.scale == pytest.approx(pitch / model.cell.period[1])
    assert tube.layer_height == pytest.approx(tube.scale * model.cell.period[0])
    assert tube.height == pytest.approx(3 * tube.layer_height + 5.0)
    assert domain.lengths == pytest.approx([52.0, 52.0, tube.height + 2.0])
    assert tube.layer_bounds()[[0, -1]] == pytest.approx([4.0, domain.lengths[2] - 3.0])
    # as many layers as fit
    import dataclasses

    free = dataclasses.replace(model, layers=None)
    assert free.generate(domain).layers == 3
    assert free.generate(mg.Domain((60.0, 60.0, 4.9 * tube.layer_height + 5.0),
                                   periodic=False)).layers == 4  # fmt: skip
    assert model.expected_count(domain) == 30
    theory = model.theory(domain)
    assert theory["layers"] == 3 and theory["height"] == pytest.approx(tube.height)
    assert theory["layer_height_over_radius"] == pytest.approx(tube.layer_height / 25.0)


def test_wrapping_keeps_the_solid_fraction():
    model = hexagons(rings=(3.0, 3.0))
    domain = model.tube_domain()
    tube = model.generate(domain)
    plane = model.cell.cell_fraction(4_000_000)
    wall = math.pi * (25.0**2 - 15.0**2)
    exact = wall * (plane * 3 * tube.layer_height + 6.0)
    image = tube.voxelize(voxel_size=0.25)
    assert float(image.data.sum()) * 0.25**3 == pytest.approx(exact, rel=5e-3)
    fine = tube.voxelize(voxel_size=0.5, supersampling=2)
    assert float(fine.data.mean()) == pytest.approx(float(image.data.mean()), rel=1e-6)
    mesh = tube.tube_mesh(size=0.6)
    assert mesh.volumes().min() > 0 and mesh.components()[1] == 1
    assert mesh.volumes().sum() == pytest.approx(exact, rel=5e-3)
    # its elements are in the solid
    centres = mesh.nodes[mesh.elements].mean(axis=1)
    assert np.quantile(tube.level_set_at(centres), 0.97) < 0.0
    first = model.theory(domain)["volume_fraction_first_order"]
    assert first == pytest.approx(exact / float(np.prod(domain.lengths)), rel=0.1)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_layer_repeats_along_the_axis(axis):
    model = hexagons(axis=axis)
    tube = model.generate(model.tube_domain())
    cell = tube.cell_mesh(size=1.0, radial=1)
    sides = [cell.face_nodes(axis, side).size for side in (0, 1)]
    assert sides[0] == sides[1] == len(cell.periodic_pairs(axis)) > 0
    assert cell.upper[axis] - cell.lower[axis] == pytest.approx(tube.layer_height)
    whole = tube.tube_mesh(size=1.0, radial=1)  # (no rings: its layers alone)
    assert whole.volumes().sum() == pytest.approx(3 * cell.volumes().sum(), rel=5e-3)
    # the tube does not care how its axis is named
    reference = hexagons().generate(hexagons().tube_domain()).cell_mesh(size=1.0, radial=1)
    assert cell.volumes().sum() == pytest.approx(reference.volumes().sum(), rel=1e-9)


def test_the_surface_for_printers_and_cad(tmp_path):
    from morphogen.io.meshes import write_stl
    from morphogen.io.printing import write_step
    from morphogen.mesh.distance import read_surface

    model = hexagons(layers=1, rings=(2.0, 2.0))
    tube = model.generate(model.tube_domain())
    surface = tube.surface(size=1.5)
    assert is_closed(surface)
    assert surface.volume() == pytest.approx(
        tube.tube_mesh(size=1.5, radial=1).volumes().sum(), rel=1e-9)  # fmt: skip
    path = write_stl(tmp_path / "tube.stl", surface)
    assert read_surface(path).volume() == pytest.approx(surface.volume(), rel=1e-4)
    step = write_step(tmp_path / "tube.step", [("tube", surface)])
    assert step.read_text().count("MANIFOLD_SOLID_BREP(") == 1


def test_a_tube_bends_as_its_wall_stretches():
    """A wall of equal cells: EI / EA = (r_o² + r_i²) / 4 for both bendings, which do not couple."""
    tube = hexagons(around=12).generate(hexagons(around=12).tube_domain())
    problem = BeamProblem(tube.cell_mesh(size=1.4, radial=1, order=2), SOLID, axis=2,
                          solver="direct")  # fmt: skip
    k = problem.stiffness()  # N, M1, M2, M3
    assert k[2, 2] / k[0, 0] == pytest.approx((25.0**2 + 15.0**2) / 4.0, rel=0.03)
    assert k[3, 3] == pytest.approx(k[2, 2], rel=2e-3)
    off = k - np.diag(np.diag(k))
    assert np.abs(off).max() < 2e-3 * k[2, 2]


def test_a_mesh_too_coarse_for_the_ribs_is_told(caplog):
    tube = hexagons(around=16).generate(hexagons(around=16).tube_domain())
    with caplog.at_level("WARNING", logger="morphogen"):
        tube.cell_mesh(size=1.0, radial=1)
        assert not caplog.records
        assert tube.cell_mesh(size=5.0, radial=1).components()[1] > 1
    assert "smaller size" in caplog.text


def test_the_sectors_of_a_tube():
    """The waves around the tube, each solved on one sector: the modes of the whole layer."""
    model = hexagons(around=3)
    tube = model.generate(model.tube_domain())
    mesh = tube.cell_mesh(size=6.0, radial=1)
    options = {"half_waves": [40.0], "axis": 2, "modes": 4}
    whole = beam_buckling(mesh, SOLID, **options)
    parts = beam_buckling(mesh, SOLID, symmetry=3, **options)
    assert parts.factors == pytest.approx(whole.factors, rel=1e-5)
    assert list(parts.kinds[0]) == list(whole.kinds[0])
    sideways = parts.kinds[0] == "bending"
    assert sideways.any() and set(parts.around[0][sideways]) == {1}


def test_configuration_and_round_trip():
    spec = {"type": "wrapped_tube", "around": 6, "layers": 2, "radius": 10.0, "rings": [1.0, 1.0],
            "cell": {"type": "perforated_auxetic", "pattern": "slits",
                     "porosity": 0.1}}  # fmt: skip
    model = model_from_config(spec)
    assert isinstance(model.cell, PerforatedAuxetic) and model.to_config()["around"] == 6
    domain = model.tube_domain()
    tube = model.generate(domain, seed=3)
    back = mg.models.Microstructure.from_dict(tube.to_dict())
    points = np.random.default_rng(0).random((2000, 3)) * domain.lengths
    assert np.array_equal(back.contains(points), tube.contains(points))
    assert tube.summary()["layers"] == 2 and "scale" in tube.summary()


def test_what_a_tube_needs():
    for bad, match in (({"cell": None}, "cell"), ({"around": 2}, "around"), ({"along": 0}, "along"),
                       ({"cell": AuxeticLattice(cell="re_entrant_3d")}, "plane"),
                       ({"inner_radius": 30.0}, "inner_radius"), ({"layers": 0}, "layers"),
                       ({"reference_radius": 30.0}, "reference_radius"), ({"axis": 3}, "axis"),
                       ({"rings": (1.0,)}, "rings")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            hexagons(**bad)
    model = hexagons()
    with pytest.raises(ValueError, match="high"):
        model.generate(mg.Domain((50.0, 50.0, 10.0), periodic=False))
    with pytest.raises(ValueError, match="wide"):
        model.generate(mg.Domain((40.0, 50.0, 100.0), periodic=False))
    tube = model.generate(model.tube_domain())
    for options, match in (({"size": 0.0}, "size"), ({"size": 1.0, "radial": 0}, "radial"),
                           ({"size": 1.0, "order": 3}, "order")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            tube.cell_mesh(**options)
