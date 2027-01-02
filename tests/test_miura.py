"""The folded structures of the Miura pattern (morphogen.models.miura) and the meshes that
follow their walls (morphogen.mesh.folded), theory note §515: the cell, the density and the
specific surface against the exact pieces and against points drawn in the box, the Poisson's
ratios of the folding against the lengths of the cell at neighbouring fold angles and against
the closed form of Schenk & Guest (2013), and the finite elements of the thin walls, which
tend to those ratios."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import VOID, Material, homogenize
from morphogen.mesh import folded_mesh, folded_walls
from morphogen.mesh.conforming import has_mmg
from morphogen.mesh.folded import graded
from morphogen.mesh.tetra import TET_FACES, tet_volumes
from morphogen.models.miura import MiuraFold, MiuraOrigami
from morphogen.models.scale_rich_3d import polyhedron_volume

THICK = {"side": 1.25, "crease": 1.0, "facet_angle": 49.1, "fold_angle": 100.0, "thickness": 0.08}


# -- the folding -------------------------------------------------------------------------------


@pytest.mark.parametrize("fold, facet", [(60.0, 49.1), (98.1, 30.0), (152.1, 49.1), (98.1, 76.1)])
def test_geometry_of_the_fold(fold, facet):
    """The facets stay parallelograms a x b of angle phi at every fold angle, and theta is the
    dihedral angle of two facets that share a side a."""
    m = MiuraFold(1.25, 1.0, facet, fold)
    l, w, h, b = m.half_length, m.height, m.half_depth, m.shift
    a_edge, b_edge = np.array([l, w, 0.0]), np.array([b, 0.0, h])
    other = np.array([b, 0.0, -h])
    assert np.linalg.norm(a_edge) == pytest.approx(1.25)
    assert np.linalg.norm(b_edge) == pytest.approx(1.0)
    assert a_edge @ b_edge / 1.25 == pytest.approx(math.cos(math.radians(facet)))
    u = a_edge / 1.25  # the parts of the creases normal to the shared side
    p, q = (v - (v @ u) * u for v in (b_edge, other))
    cos = p @ q / (np.linalg.norm(p) * np.linalg.norm(q))
    assert math.degrees(math.acos(cos)) == pytest.approx(fold)
    assert m.facet_area == pytest.approx(np.linalg.norm(np.cross(a_edge, b_edge)))
    assert np.linalg.norm(m.slopes) == pytest.approx(m.facet_area / (l * h))


def test_kinematic_poisson_ratios():
    m = MiuraFold(1.25, 1.0, 49.1, 60.0)
    d = 1e-4
    lengths = np.log([m.folded(60.0 + s).period for s in (-d, d)])
    rates = lengths[1] - lengths[0]
    nu = m.poisson
    for i in range(3):
        for j in range(3):
            assert nu[i, j] == pytest.approx(-rates[j] / rates[i], rel=1e-6)
    assert nu[2, 0] < 0.0 < nu[2, 1]  # closes along z and x together, opens along y
    # Schenk & Guest (2013), Eq. 9, in their angle xi of the creases with x
    xi = 0.5 * m.eta_z
    assert nu[2, 0] == pytest.approx(-(math.tan(xi) ** 2))
    assert nu[0, 1] == pytest.approx(math.tan(0.5 * m.eta_a) ** 2)


def test_closing_by_folding():
    m = MiuraFold(1.25, 1.0, 49.1, 60.0)
    shut = m.closed(0.3)
    assert shut.half_depth == pytest.approx(0.7 * m.half_depth)
    assert shut.facet_area == pytest.approx(m.facet_area)
    assert m.closed(0.0).fold_angle == pytest.approx(60.0)
    for strain in (-2.0, 1.0):
        with pytest.raises(ValueError, match="strain"):
            m.closed(strain)


# -- the model ---------------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["honeycomb", "sheet"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_exact_pieces_and_points(form, axis):
    model = MiuraOrigami(form=form, axis=axis, **THICK)
    domain = model.cell_domain()
    micro = model.generate(domain)
    theory = model.theory(domain)
    pieces, phase, _ = micro.convex_pieces()
    volume = np.array([polyhedron_volume(a, b, n, q) for a, b, _, n, q in pieces])
    assert volume.sum() == pytest.approx(domain.volume, rel=1e-12)
    assert volume[phase == 1].sum() / domain.volume == pytest.approx(
        theory["volume_fraction"], rel=1e-12
    )
    centres = np.array([p[0].mean(axis=0) for p in pieces])
    assert np.array_equal(micro.contains(centres), phase == 1)
    points = domain.lower + np.random.default_rng(1).random((60_000, 3)) * domain.lengths
    assert micro.contains(points).mean() == pytest.approx(theory["volume_fraction"], abs=0.006)
    # a distance, or less: the field changes by no more than the points move
    step = 1e-3 * np.random.default_rng(2).normal(size=points.shape)
    change = np.abs(micro.field(points + step) - micro.field(points))
    assert np.all(change <= np.linalg.norm(step, axis=1) * (1.0 + 1e-9))
    # the faces of the walls: the volume of the shell between two thicknesses
    thin = MiuraOrigami(form=form, axis=axis, **{**THICK, "thickness": 0.08 - 1e-5})
    solid = theory["volume_fraction"] - thin.theory(domain)["volume_fraction"]
    assert solid / 0.5e-5 == pytest.approx(theory["specific_surface"], rel=1e-3)


def test_volume_fraction_is_exact():
    for form in ("honeycomb", "sheet"):
        model = MiuraOrigami(form=form, volume_fraction=0.1)
        assert model.theory()["volume_fraction"] == pytest.approx(0.1, abs=1e-14)
        assert model.theory()["volume_fraction_first_order"] > 0.1
    full = MiuraOrigami(thickness=0.1).wall_share
    with pytest.raises(ValueError, match="walls fill the cells"):
        MiuraOrigami(thickness=0.1 / full)


def test_ratios_follow_the_axis():
    table = MiuraOrigami(**THICK).fold.poisson
    for axis, (x, y, z) in ((1, (1, 2, 3)), (2, (2, 3, 1)), (0, (3, 1, 2))):
        theory = MiuraOrigami(axis=axis, **THICK).theory()
        assert theory[f"nu{z}{x}_kinematic"] == pytest.approx(table[2, 0])
        assert theory[f"nu{z}{y}_kinematic"] == pytest.approx(table[2, 1])
        assert theory[f"nu{x}{y}_kinematic"] == pytest.approx(table[0, 1])


def test_refusals_and_round_trip():
    with pytest.raises(ValueError, match="form"):
        MiuraOrigami(form="tube", thickness=0.1)
    with pytest.raises(ValueError, match="exactly one"):
        MiuraOrigami()
    with pytest.raises(ValueError, match="fold_angle"):
        MiuraOrigami(fold_angle=180.0, thickness=0.1)
    with pytest.raises(ValueError, match="facet_angle"):
        MiuraOrigami(facet_angle=90.0, thickness=0.1)
    model = MiuraOrigami(**THICK)
    with pytest.raises(ValueError, match="whole number of cells"):
        model.generate(mg.Domain.cube(1.0, periodic=True))
    sheet = MiuraOrigami(form="sheet", **THICK)
    with pytest.raises(ValueError, match="high along"):
        sheet.generate(mg.Domain.cube(0.2))
    micro = model.generate(model.cell_domain((2, 1, 1)))
    assert micro.summary()["cells"] == "2x1x1"
    assert model.expected_count(micro.domain) == pytest.approx(2.0)
    back = mg.models.Microstructure.from_dict(micro.to_dict())
    points = np.random.default_rng(0).random((500, 3))
    np.testing.assert_array_equal(back.field(points), micro.field(points))
    image = micro.voxelize(voxel_size=0.02, supersampling=2)
    assert image.data.mean() == pytest.approx(model.theory()["volume_fraction"], abs=0.005)


# -- the meshes --------------------------------------------------------------------------------


@pytest.mark.parametrize("form, axis", [("honeycomb", 1), ("honeycomb", 2), ("sheet", 1)])
def test_mesh_of_whole_cells(form, axis):
    model = MiuraOrigami(form=form, axis=axis, **THICK)
    micro = model.generate(model.cell_domain((1, 2, 1) if form == "honeycomb" else 1))
    mesh = folded_mesh(micro, divisions=(4, 3), through=2, order=1)
    volume = tet_volumes(mesh.nodes, mesh.elements)
    assert volume.min() > 0.0
    fraction = model.theory(micro.domain)["volume_fraction"]
    assert volume.sum() == pytest.approx(fraction * micro.domain.volume, rel=1e-12)
    inside = mesh.nodes[mesh.elements].mean(axis=1)
    assert np.all(micro.contains(inside))  # it is not wrapped into the box, the walls go on
    if form == "honeycomb":
        assert mesh.matching_faces()
    with pytest.raises(ValueError, match="whole cells"):
        cut = mg.Domain(tuple(1.3 * micro.domain.lengths), periodic=False)
        folded_mesh(model.generate(cut), size=0.3)
    with pytest.raises(ValueError, match="exactly one"):
        folded_mesh(micro)


def test_walls_of_a_finite_array():
    model = MiuraOrigami(**THICK)
    fold = model.fold
    walls = folded_walls(model, (2, 2, 1), divisions=(3, 2), array=True)
    low, high = walls.nodes.min(axis=0), walls.nodes.max(axis=0)
    assert high[2] - low[2] == pytest.approx(2.0 * fold.half_depth)
    volume = walls.volumes()
    assert volume.min() > 0.0
    # joints of four walls inside, two rows of joints 2 W n_y apart at the ends along y
    places = walls.columns()
    rows = places[:, 1] - places[:, 0]
    assert rows.min() == -1 and rows.max() == 3
    for place in places:
        nodes = walls.joint_nodes(place)
        assert nodes.shape == (2 * 2 * 1 + 1, 4)
        centre = walls.nodes[nodes[0]].mean(axis=0)
        x, y = (place[0] + place[1]) * fold.half_length, (place[1] - place[0]) * fold.height
        np.testing.assert_allclose(centre, [x, y, 0.0], atol=1e-12)
    # the faces of a shell element face each other across the wall
    corners = walls.nodes[walls.shells[~walls.joint]]
    across = np.linalg.norm(corners[:, 4:] - corners[:, :4], axis=2)
    assert across.max() < 2.0 * model.wall_thickness
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    gap = np.einsum("ni,ni->n", normal, corners[:, 4] - corners[:, 0])
    np.testing.assert_allclose(gap, model.wall_thickness, rtol=1e-9)
    # every free face counted once: no crack between walls and joints
    tets, _ = walls.tetrahedra()
    faces, counts = np.unique(np.sort(tets[:, TET_FACES].reshape(-1, 3), axis=1), axis=0,
                              return_counts=True)  # fmt: skip
    assert counts.max() == 2
    edges = np.sort(np.concatenate([faces[counts == 1][:, e] for e in ((0, 1), (1, 2), (0, 2))]),
                    axis=1)  # fmt: skip
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] % 2 == 0)  # a closed surface
    with pytest.raises(ValueError, match="honeycomb"):
        folded_walls(MiuraOrigami(form="sheet", **THICK), 1, divisions=(2, 2), array=True)


def test_graded_points():
    np.testing.assert_allclose(graded(1.0, 3.0, 4, 0.0), [1.0, 1.5, 2.0, 2.5, 3.0])
    steps = np.diff(graded(0.0, 1.0, 6, 2.0))
    assert steps[0] < steps[1] < steps[2] and steps.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(steps, steps[::-1])


# -- finite elements ---------------------------------------------------------------------------


def _stiffness(model, **mesh):
    micro = model.generate(model.cell_domain())
    out = homogenize(folded_mesh(micro, **mesh), {0: VOID, 1: Material(young=1.0, poisson=0.3)},
                     properties=["stiffness"], solver="direct")  # fmt: skip
    return out["stiffness.periodic"]


def test_moduli_of_the_honeycomb():
    """Coarse elements: the symmetries of an orthotropic cell, the signs of the mechanism,
    and the sides held along y that stop it (E3_held_2 above E3 and near E3_held_12)."""
    out = _stiffness(MiuraOrigami(**{**THICK, "fold_angle": 60.0}), divisions=(4, 3), through=1)
    c = out["tensor"]
    assert np.abs(c[:3, 3:]).max() < 5e-3 * np.diag(c).max()  # the split of the hexahedra
    assert out["nu31"] < 0.0 < out["nu32"]
    assert out["E3"] < out["E3_held_1"] < out["E3_held_2"] <= out["E3_held_12"] * (1 + 1e-9)
    assert out["E3_held_12"] == pytest.approx(c[2, 2], rel=1e-3)


@pytest.mark.slow
def test_thin_walls_tend_to_the_mechanism():
    """Walls of a/80: Poisson's ratios within 20 % of those of rigid facets for the geometry
    B of Schiavone & McShane (2027), whose walls are far from flat."""
    model = MiuraOrigami(facet_angle=30.0, fold_angle=98.1, thickness=1.25 / 80.0)
    out = _stiffness(model, divisions=(8, 6), through=1)
    theory = model.theory()
    for name in ("nu31", "nu32"):
        assert out[name] == pytest.approx(theory[f"{name}_kinematic"], rel=0.2)


@pytest.mark.slow
@pytest.mark.skipif(not has_mmg(), reason="the mesher MMG is not installed")
def test_two_meshes_agree():
    """The mesh along the facets and the exact mesh of the convex pieces, both of a few
    thousand elements: the same density, the moduli of closed cells within 10 %."""
    from morphogen.mesh import exact_mesh

    model = MiuraOrigami(**{**THICK, "fold_angle": 60.0})
    micro = model.generate(model.cell_domain())
    other = exact_mesh(micro, size=0.22, phases="solid", order=2)
    volume = tet_volumes(other.nodes, other.elements[:, :4]).sum()
    assert volume / micro.domain.volume == pytest.approx(model.theory()["volume_fraction"])
    ours = _stiffness(model, divisions=(7, 5), through=2)
    out = homogenize(other, {0: VOID, 1: Material(young=1.0, poisson=0.3)},
                     properties=["stiffness"], solver="direct")["stiffness.periodic"]  # fmt: skip
    assert out["E3_held_12"] == pytest.approx(ours["E3_held_12"], rel=0.1)
    assert out["E1"] == pytest.approx(ours["E1"], rel=0.1)
