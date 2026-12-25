"""Hierarchical structures and their homogenization scale by scale
(morphogen.models.hierarchy, morphogen.homogenization.hierarchy, theory.md §137).

Exact references: laminates of laminates, whose iterated homogenization is the iterated
formula of lamination (Backus' averages of the stiffness, those of the conductivity) to
the rounding, the scales separated by construction; a single grain whose cell is a
laminate turned by the orientation of the grain, its law the rotated law of the
laminate. Geometry: the volume fraction of independent levels is the product of
theirs; the hierarchy is periodic; its sub-structures run along the struts of a lattice
and across the layers of a turned laminate; a realization written and read back is the
same; the function of phase 1 has the sign of the phases.
"""

import gc
import json

import numpy as np
import pytest

import morphogen as mg
from morphogen.cli.catalog import read_templates
from morphogen.domain import Grid
from morphogen.homogenization import Material
from morphogen.homogenization.coupled import laminate
from morphogen.homogenization.hierarchy import homogenize_levels
from morphogen.homogenization.materials import (
    rotate_conductivity,
    rotate_stiffness,
    tensor4_to_voigt,
    voigt_to_tensor4,
)
from morphogen.models import Hierarchy, Microstructure
from morphogen.orientations import euler_to_matrix, matrix_to_euler

OCTET = {"type": "strut_lattice", "cell": "octet", "cell_size": 1.0, "strut_radius": 0.1}
CUBIC = {"type": "strut_lattice", "cell": "cubic", "cell_size": 1.0, "strut_radius": 0.15}
GYROID = {"type": "tpms", "surface": "gyroid", "cell_size": 0.1, "volume_fraction": 0.4}
MATERIALS = {
    0: Material(young=1.0, poisson=0.3, conductivity=1.0),
    1: Material(young=10.0, poisson=0.25, conductivity=10.0),
    2: Material(young=3.0, poisson=0.35, conductivity=3.0),
}


def layers(axis, thickness=0.3):
    return {"type": "random_laminate", "thickness": thickness, "spacing": 1 - thickness,
            "axis": axis}  # fmt: skip


def turned(axis):
    """The permutation that brings the axis ``axis`` to the third one."""
    return [(axis + 1) % 3, (axis + 2) % 3, axis]


def backus(stiffnesses, fractions, axis):
    perm = turned(axis)
    inv = np.argsort(perm)

    def permute(c, p):
        return tensor4_to_voigt(voigt_to_tensor4(c)[np.ix_(p, p, p, p)])

    out = laminate([permute(c, perm) for c in stiffnesses], fractions, ("displacement",))
    return permute(out, inv)


def maxwell(conductivities, fractions, axis):
    perm = turned(axis)
    inv = np.argsort(perm)
    out = laminate([k[np.ix_(perm, perm)] for k in conductivities], fractions, ("potential",))
    return out[np.ix_(inv, inv)]


def test_the_levels_and_their_volume_fraction():
    """Two levels: the solid of the octet truss filled with a gyroid; the fraction of the
    voxels, that of the product of the fractions of the levels; at depth 0 the octet
    truss alone; the generations repeat the last level at smaller and smaller scales."""
    domain = mg.Domain.cube(2.0, periodic=True)
    model = Hierarchy(models=[OCTET, GYROID])
    micro = model.generate(domain, seed=1)
    theory = model.theory(domain)
    octet = mg.models.get_model("strut_lattice").from_config(OCTET).theory(domain)
    cell = mg.Domain.cube(0.1, periodic=True)
    gyroid = mg.models.get_model("tpms").from_config(GYROID).theory(cell)
    product = octet["volume_fraction"] * gyroid["volume_fraction"]
    assert theory["volume_fraction"] == pytest.approx(product, rel=1e-12)
    image = micro.voxelize(shape=160, depth=1)
    assert image.data.mean() == pytest.approx(theory["volume_fraction"], rel=0.03)
    alone = micro.voxelize(shape=40, depth=0)
    lattice = micro.parts[0].voxelize(shape=40)
    assert np.array_equal(alone.data, lattice.data)
    assert micro.implicit_phases() == [0, 1] and micro.depth == 1
    deep = Hierarchy(models=[OCTET, CUBIC], scales=[0.05], frames=["members"],
                     generations=3, ratio=0.2)  # fmt: skip
    structure = deep.generate(mg.Domain.cube(1.0, periodic=True), seed=2)
    assert structure.depth == 3
    assert np.allclose(structure.sizes(), [1.0, 0.05, 0.01, 0.002])
    assert deep.theory()["levels"] == 4.0


def test_the_hierarchy_is_periodic_and_read_back():
    """The phases at a point and at its periodic images are the same, in the global frame
    (the cells tile the box) and along the members (each its frame); the realization
    written and read back gives the same phases; the cells must tile the box above."""
    domain = mg.Domain.cube(1.0, periodic=True)
    rng = np.random.default_rng(0)
    points = rng.uniform(0.0, 1.0, (4000, 3))
    shifts = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 2.0]])
    for model in (
        Hierarchy(models=[OCTET, GYROID]),
        Hierarchy(models=[OCTET, CUBIC], scales=[0.1], frames=["members"]),
    ):
        micro = model.generate(domain, seed=3)
        phases = micro.phases_at(points)
        assert 0 < phases.mean() < 1
        for shift in shifts:
            assert np.array_equal(micro.phases_at(points + shift), phases)
        back = Microstructure.from_dict(json.loads(json.dumps(micro.to_dict())))
        assert np.array_equal(back.phases_at(points), phases)
    with pytest.raises(ValueError, match="does not tile"):
        Hierarchy(models=[OCTET, CUBIC], scales=[0.3]).generate(domain, seed=1)


def test_the_frames_of_the_members_and_the_grains():
    """In a strut, the layers of a laminate normal to the third axis of the cell alternate
    along the strut and not across it; in a grain, along the third axis of the grain's
    frame (its orientation) and not in the plane normal to it."""
    domain = mg.Domain.cube(1.0, periodic=True)
    model = Hierarchy(models=[OCTET, layers(2)], scales=[0.05], frames=["members"])
    micro = model.generate(domain, seed=4)
    struts = micro.parts[0].segments
    k = int(np.argmax(struts.lengths))
    start, end = struts.start[k], struts.end[k]
    axis = (end - start) / np.linalg.norm(end - start)
    s = np.linspace(0.3, 0.7, 401)[:, None]
    along = micro.phases_at(start + s * (end - start))
    assert 0.1 < along.mean() < 0.5 and np.count_nonzero(np.diff(along)) > 10
    e1 = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    middle = start + 0.5 * (end - start)
    across = micro.phases_at(middle + np.linspace(-0.05, 0.05, 101)[:, None] * e1)
    assert np.count_nonzero(np.diff(across)) <= 2  # the edges of the strut at most
    grains = Hierarchy(
        models=[{"type": "voronoi", "n_cells": 3, "crystal_orientations": True}, layers(2)],
        scales=[0.05], frames=["grains"], pores=[2],
    )  # fmt: skip
    poly = grains.generate(domain, seed=5)
    assert poly.implicit_phases() == [1, 2]
    g = poly.levels[0].rotations[0]
    germ = poly.parts[0].germs[0]
    t = np.linspace(-0.02, 0.02, 41)[:, None]
    normal = poly.phases_at(germ + t * g[2])
    plane = poly.phases_at(germ + t * g[0])
    assert set(normal) == {1, 2} and len(set(plane)) == 1


def test_the_yarns_of_a_woven_textile():
    """The segments of the yarns of a woven textile are elements: a level along them (the
    frame 'grains': its third axis along the segment, its first across the width of the
    yarn, as the orientations of the textile; 'members': the third along it); fibres in
    the yarns along them make the fabric stiffer in its plane than fibres along z."""
    weave = {"type": "woven_textile", "weave": "plain", "warp_spacing": 2.0,
             "yarn_width": 1.6, "yarn_thickness": 0.4, "merge_yarns": True}  # fmt: skip
    fibres = {"type": "hardcore_fibers", "radius": 0.06, "length": 0.3,
              "volume_fraction": 0.4, "orientation": "aligned"}  # fmt: skip
    domain = mg.Domain(size=[4.0, 4.0, 1.0], periodic=True)
    points = np.random.default_rng(0).uniform([0.0, 0.0, 0.0], [4.0, 4.0, 1.0], (400, 3))
    moduli = {}
    for frame in ("grains", "members", "global"):
        model = Hierarchy(models=[weave, fibres], cells=[1.0], scales=[0.05], frames=[frame])
        fabric = model.generate(domain, seed=1)
        if frame != "global":
            elements = fabric.elements(0)
            owner, _ = elements.of(points)
            inside = np.flatnonzero(owner >= 0)
            assert elements.count == fabric.parts[0].n_segments and 0.3 < len(inside) / 400
            for i in inside[:20]:
                axes = fabric.frame_at(points[i], 1)
                np.testing.assert_allclose(axes[2], elements.axes[owner[i]], atol=1e-12)
                if frame == "grains":
                    turned = euler_to_matrix(fabric.parts[0].orientations[owner[i]])[0]
                    np.testing.assert_allclose(axes, turned, atol=1e-9)
        if frame != "members":
            materials = {
                0: Material(young=3.5, poisson=0.35),
                1: Material(young=230.0, poisson=0.2),
            }
            law = homogenize_levels(fabric, materials, shape=[32, 16])
            moduli[frame] = law.effective.entries()["E1"]
    assert moduli["grains"] > 1.15 * moduli["global"]


def test_the_leaves_of_dead_leaves():
    """The visible leaves of dead leaves are elements: in the frame 'grains' of a leaf (its
    crystal orientation), the layers of a laminate alternate along its third axis and not
    in the plane normal to it."""
    leaves = {"type": "dead_leaves", "radius": 0.3, "phase_fractions": [0.0, 1.0],
              "crystal_orientations": True}  # fmt: skip
    model = Hierarchy(models=[leaves, layers(2)], scales=[0.05], frames=["grains"], pores=[2])
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=5)
    elements = micro.elements(0)
    assert elements.kind == "grains" and elements.count == micro.parts[0].n_leaves
    top = micro.parts[0].centers[0]  # (the first leaf covers the others)
    g = euler_to_matrix(micro.parts[0].orientations[0])[0]
    np.testing.assert_allclose(micro.frame_at(top, 1), g, atol=1e-12)
    t = np.linspace(-0.02, 0.02, 41)[:, None]
    assert set(micro.phases_at(top + t * g[2])) == {1, 2}
    assert len(set(micro.phases_at(top + t * g[0]))) == 1


def test_errors_of_the_hierarchies():
    with pytest.raises(ValueError, match="two levels"):
        Hierarchy(models=[OCTET])
    with pytest.raises(ValueError, match="one value per level"):
        Hierarchy(models=[OCTET, GYROID], scales=[0.1, 0.1])
    with pytest.raises(ValueError, match="frames"):
        Hierarchy(models=[OCTET, GYROID], frames=["sideways"])
    with pytest.raises(ValueError, match="cell"):
        Hierarchy(models=[OCTET, {"type": "boolean_spheres", "radius": 0.1,
                                  "volume_fraction": 0.2}])  # fmt: skip
    gyroid_above = Hierarchy(models=[{**GYROID, "cell_size": 1.0}, CUBIC], frames=["members"])
    with pytest.raises(ValueError, match="no elements"):
        gyroid_above.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
    with pytest.raises(ValueError, match="not a polycrystal"):
        Hierarchy(models=[OCTET, CUBIC], frames=["grains"]).generate(
            mg.Domain.cube(1.0, periodic=True), seed=1
        )


def test_depth_windows_and_the_function_of_phase_1():
    """A window of the domain at a finer resolution holds the phases of the same points;
    the function of phase 1 is negative exactly in phase 1."""
    micro = Hierarchy(models=[OCTET, GYROID]).generate(mg.Domain.cube(1.0, periodic=True),
                                                       seed=6)  # fmt: skip
    window = micro.window((0.2, 0.2, 0.2), (0.4, 0.4, 0.4))
    zoom = micro.voxelize(grid=Grid.for_domain(window, shape=20))
    points = Grid.for_domain(window, shape=20).center_points()
    assert np.array_equal(zoom.data.ravel(), micro.phases_at(points))
    with pytest.raises(ValueError, match="upper"):
        micro.window((0.4, 0.2, 0.2), (0.3, 0.4, 0.4))
    rng = np.random.default_rng(1)
    points = rng.uniform(0.0, 1.0, (3000, 3))
    phi = micro.level_set_at(points)
    assert np.array_equal(phi < 0, micro.phases_at(points) == 1)
    fractions = micro.voxelize(shape=16, supersampling=2).data
    assert fractions.dtype == np.float32 and 0.0 < fractions.mean() < 0.5
    # voxels coarser than an eighth of the cell of the gyroid: the octet truss alone
    assert micro.resolved_depth(1.0 / 16) == 0 and micro.resolved_depth(0.01) == 1
    coarse = micro.voxelize(shape=16).data
    assert np.array_equal(coarse, micro.voxelize(shape=16, depth=0).data)
    level = micro.level_set(16).data
    assert np.array_equal(np.asarray(level) < 0, coarse == 1)


def test_a_level_known_on_grids_only(monkeypatch):
    """A structure without point queries is read on the voxels of its cell (its
    texture), repeated periodically."""
    model = Hierarchy(models=[OCTET, GYROID], texture=40)
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=7)
    exact = micro.voxelize(shape=60, depth=1).data
    gyroid = micro.parts[1]
    monkeypatch.setattr(gyroid, "contains", _refused)
    monkeypatch.setattr(gyroid, "level_set_at", _refused)
    again = Hierarchy(models=[OCTET, GYROID], texture=40)
    textured = type(micro)(micro.domain, micro.parts, micro.levels, again.texture)
    image = textured.voxelize(shape=60, depth=1).data
    assert list(vars(gyroid)["_lookup_images"]) == [gyroid.domain.lengths.max() / 40]
    assert np.mean(image != exact) < 0.05  # the voxels of the cell at its interfaces


def test_the_texture_of_a_level_made_of_others(monkeypatch):
    """The texture is that of the parts of a level, too: of the structures of a combination,
    the bands of a graded one, the layers of a sandwich, without point queries."""
    box = mg.Domain.cube(1.0, periodic=True)
    around = [
        {"type": "combination", "operation": "complement", "models": [GYROID]},
        {"type": "graded", "model": GYROID, "parameter": "volume_fraction",
         "values": [0.3, 0.5]},
        {"type": "sandwich", "layers": [{"thickness": 0.2, "model": GYROID}]},
    ]  # fmt: skip
    for config in around:
        micro = Hierarchy(models=[OCTET, config], cells=[0.2], texture=20).generate(box, seed=7)
        level = micro.parts[1]
        parts = getattr(level, "parts", None) or level.bands
        parts = list(parts.values()) if isinstance(parts, dict) else parts
        for part in parts:
            for name in ("contains", "level_set_at"):
                monkeypatch.setattr(part, name, _refused)
        micro.voxelize(shape=24, depth=1)
        spacing = level.domain.lengths.max() / 20
        read = [list(vars(part).get("_lookup_voxels", ())) for part in parts]
        assert [spacing] in read and all(r in ([], [spacing]) for r in read), config["type"]


def _refused(*args, **kwargs):
    raise NotImplementedError


def test_laminates_of_laminates_exactly():
    """The iterated homogenization of layers of layers, normal to x then to y (the scales
    separated by construction), is the iterated formula of lamination to the rounding:
    the stiffness and the conductivity of each level."""
    model = Hierarchy(models=[layers(0, 0.5), layers(1)], cells=[1.0], scales=[0.1], pores=[2])
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=4)
    law = homogenize_levels(micro, MATERIALS, properties=["stiffness", "conductivity_tensor"],
                            shape=20, tol=1e-12)  # fmt: skip
    deep, top = law.levels[1], law.effective
    c = {p: np.asarray(m.matrix("elastic")) for p, m in MATERIALS.items()}
    k = {p: np.asarray(m.matrix("thermal")) for p, m in MATERIALS.items()}
    f1 = deep.fractions[1]
    c1 = backus([c[1], c[2]], [f1, 1.0 - f1], 1)
    k1 = maxwell([k[1], k[2]], [f1, 1.0 - f1], 1)
    np.testing.assert_allclose(deep.stiffness, c1, atol=1e-12 * np.abs(c1).max())
    np.testing.assert_allclose(deep.tensors["conductivity_tensor"], k1, atol=1e-12 * 10)
    f0 = top.fractions[0]  # the layers of the first level, and those of the second in it
    assert top.fractions[1] == pytest.approx((1.0 - f0) * f1, rel=1e-12)
    assert sum(top.fractions.values()) == pytest.approx(1.0, rel=1e-12)
    c0 = backus([c[0], c1], [f0, 1.0 - f0], 0)
    k0 = maxwell([k[0], k1], [f0, 1.0 - f0], 0)
    np.testing.assert_allclose(top.stiffness, c0, atol=1e-12 * np.abs(c0).max())
    np.testing.assert_allclose(top.tensors["conductivity_tensor"], k0, atol=1e-12 * 10)
    entries = law.entries()
    assert {"E1", "conductivity_11", "level_1_E2", "level_1_fraction_2"} <= set(entries)
    assert json.loads(json.dumps(law.to_dict()))["level_1"]["shape"] == [20, 20, 20]


TREE = {
    1: Material(young=10.0, poisson=0.25, conductivity=10.0),
    2: Material(young=3.0, poisson=0.35, conductivity=3.0),
    3: Material(young=2.0, poisson=0.3, conductivity=2.0),
    4: Material(young=5.0, poisson=0.2, conductivity=5.0),
}


def test_the_branches_of_a_tree_exactly():
    """A tree: layers normal to x whose phase 1 is filled by layers normal to y (the
    chain) and whose phase 0 by layers normal to z (a branch); the phases at points those
    of each, the phases of the tree, the realization written and read back; the
    stiffness and the conductivity those of the iterated formula of lamination (each
    branch the laminate of its cell, then the laminate of both) to the rounding."""
    branch = {"model": layers(2, 0.4), "fill": 0, "level": 0, "scale": 0.1, "cell": 1.0,
              "pores": 3}  # fmt: skip
    model = Hierarchy(models=[layers(0, 0.5), layers(1)], cells=[1.0], scales=[0.1],
                      pores=[2], branches=[branch])  # fmt: skip
    tree = model.generate(mg.Domain.cube(1.0, periodic=True), seed=4)
    assert tree.implicit_phases() == [1, 2, 3] and tree.summary()["branches"] == 1
    assert set(model.active_phases()) == {1, 2, 3}
    points = np.random.default_rng(1).uniform(0.0, 1.0, (4000, 3))
    found, first = tree.phases_at(points), tree.phases_at(points, depth=0)
    assert set(first) == {0, 1}  # (the first level alone)
    assert set(found[first == 0]) == {1, 3} and set(found[first == 1]) == {1, 2}
    again = Microstructure.from_dict(json.loads(json.dumps(tree.to_dict())))
    np.testing.assert_array_equal(again.phases_at(points), found)
    law = homogenize_levels(tree, TREE, properties=["stiffness", "conductivity_tensor"],
                            shape=20, tol=1e-12)  # fmt: skip
    c = {p: np.asarray(m.matrix("elastic")) for p, m in TREE.items()}
    k = {p: np.asarray(m.matrix("thermal")) for p, m in TREE.items()}
    chain, twig = law.levels[1], law.branches[0]
    f1, fb = chain.fractions[1], twig.fractions[1]
    c1, k1 = backus([c[1], c[2]], [f1, 1 - f1], 1), maxwell([k[1], k[2]], [f1, 1 - f1], 1)
    cb, kb = backus([c[1], c[3]], [fb, 1 - fb], 2), maxwell([k[1], k[3]], [fb, 1 - fb], 2)
    np.testing.assert_allclose(twig.stiffness, cb, atol=1e-12 * np.abs(cb).max())
    f0 = 0.5  # (the layers of the first level)
    c0 = backus([cb, c1], [f0, 1 - f0], 0)
    k0 = maxwell([kb, k1], [f0, 1 - f0], 0)
    np.testing.assert_allclose(law.effective.stiffness, c0, atol=1e-12 * np.abs(c0).max())
    np.testing.assert_allclose(law.effective.tensors["conductivity_tensor"], k0, atol=1e-11)
    fractions = law.effective.fractions
    assert fractions[3] == pytest.approx(f0 * (1 - fb), rel=1e-12)
    assert fractions[2] == pytest.approx((1 - f0) * (1 - f1), rel=1e-12)
    assert sum(fractions.values()) == pytest.approx(1.0, rel=1e-12)
    assert {"branch_0_E3", "level_1_E2"} <= set(law.entries())


def test_the_branches_of_the_last_level():
    """They were announced, homogenized by levels, and shown nowhere: layers normal to x in the
    phase 0 of the layers of the last level, in images, at points and level by level."""
    branch = {"model": layers(0, 0.4), "fill": 0, "level": 1, "cell": 1.0, "scale": 0.5,
              "pores": 3}  # fmt: skip
    model = Hierarchy(models=[layers(0, 0.5), layers(2, 0.5)], cells=[1.0], scales=[0.5],
                      branches=[branch])  # fmt: skip
    tree = model.generate(mg.Domain.cube(1.0, periodic=True), seed=4)
    assert tree.implicit_phases() == [0, 1, 3] and set(model.active_phases()) == {0, 1, 3}
    points = np.random.default_rng(5).uniform(0.0, 1.0, (20000, 3))
    found, chain = tree.phases_at(points), tree.phases_at(points, depth=1)
    inside = (tree.phases_at(points, depth=0) == 1) & (chain == 0)  # the void of the last level
    assert set(chain) == {0, 1} and set(found[inside]) == {1, 3}
    np.testing.assert_array_equal(found[~inside], chain[~inside])
    # the cells of the branch have an edge of 1/4: 8 voxels at 32 along the box, 6 at 24
    assert [tree.resolved_depth(1 / n) for n in (12, 16, 24, 32)] == [0, 1, 1, 2]
    assert set(np.unique(tree.voxelize(24).data)) == {0, 1}
    image = tree.voxelize(40).data
    law = homogenize_levels(tree, TREE | {0: TREE[4]}, properties=("conductivity_tensor",),
                            shape=20)  # fmt: skip
    exact = {0: 0.5, 1: 0.25 + 0.25 * 0.4, 3: 0.25 * 0.6}
    for phase, fraction in exact.items():
        assert law.effective.fractions[phase] == pytest.approx(fraction, abs=1e-12)
        assert np.mean(image == phase) == pytest.approx(fraction, abs=1e-12)
    assert set(np.unique(tree.zoom(40)[-1]["phases"])) >= {1, 3}  # (its section is normal to y)


@pytest.mark.parametrize(
    ("numbers", "last"),
    [
        ({"maps": [{0: 2, 1: 3}, {0: 4, 1: 5}]}, {4, 5}),
        ({"pores": [2, 3], "fills": [1, 0]}, {1, 3}),
    ],
)
def test_the_sections_of_the_levels(numbers, last):
    """The section of each level goes through what it fills, whatever the numbers that its phases
    have in the hierarchy: that of the last level shows its two phases."""
    model = Hierarchy(models=[layers(0, 0.5), layers(1, 0.5), layers(2, 0.5)], cells=[1.0, 1.0],
                      scales=[0.2, 0.2], **numbers)  # fmt: skip
    for seed in range(1, 7):
        sections = model.generate(mg.Domain.cube(1.0, periodic=True), seed=seed).zoom(40)
        assert [s["level"] for s in sections] == [0, 1, 2]
        assert set(np.unique(sections[-1]["phases"])) >= last


def distance_to(phases, spacing):
    """The signed distances of the centres of cubic voxels to those of the other side of a set
    (inside: negative) of a periodic image."""
    from scipy import ndimage

    n = phases.shape[0]
    tiled = np.tile(phases, (3, 3, 3))[(slice(n // 2, 5 * n // 2),) * 3]
    out = ndimage.distance_transform_edt(~tiled) - ndimage.distance_transform_edt(tiled)
    return spacing * out[(slice(n // 2, 3 * n // 2),) * 3]


def test_the_function_of_every_phase():
    """A tree of layers whose phases are in several places that touch: the function of each phase
    is negative in it alone, at points and on grids, and about the distance to its boundary: zero
    nowhere else, not on the faces between two of its places."""
    maps = [{0: 1, 1: 2}]  # the phase 1 in both levels and in the branch, beside one another
    branch = {"model": layers(2, 0.5), "fill": 0, "level": 0, "cell": 1.0, "phases": {0: 4}}
    model = Hierarchy(models=[layers(0, 0.5), layers(1, 0.5)], cells=[1.0], maps=maps,
                      branches=[branch])  # fmt: skip
    tree = model.generate(mg.Domain.cube(1.0, periodic=True), seed=4)
    assert tree.implicit_phases() == [1, 2, 4]
    assert model.level_set_of_phase_1 and not model.has_level_set
    points = np.random.default_rng(6).uniform(0.0, 1.0, (5000, 3))
    found, functions = tree.phases_at(points), tree.phase_level_sets_at(points)
    assert list(functions) == [1, 2, 4]
    for phase, values in functions.items():
        np.testing.assert_array_equal(values < 0, found == phase)
        near = tree.phase_level_sets_at(points, 0.05, phases=[phase])[phase]
        np.testing.assert_allclose(near, np.clip(values, -0.05, 0.05), atol=1e-12)
        assert np.abs(values).max() > 0.05
    image = tree.voxelize(48).data
    for phase in (1, 2, 4):
        field = tree.phase_level_set(phase, 48).data
        np.testing.assert_array_equal(field < 0, image == phase)
        # to a voxel, the distance to the boundary of the union of its places, up to the band and
        # to the factor of the corners (the largest of the distances to their two faces)
        inside, exact = -field[image == phase], -distance_to(image == phase, 1 / 48)[image == phase]
        exact = np.minimum(exact, 4 / 48)
        assert np.all(inside < exact + 1 / 48) and np.all(inside > exact / 2**0.5 - 1 / 48)
    np.testing.assert_array_equal(tree.level_set(48).data, tree.phase_level_set(1, 48).data)
    with pytest.raises(ValueError, match="phase 3: the phases of this structure"):
        tree.phase_level_set(3, 24)


def test_the_functions_of_levels_finer_than_the_voxels():
    """As the image: the phase that the level fills; the others are nowhere. Refused where the
    hierarchy does not have that phase, which none of its functions would hold."""
    box = mg.Domain.cube(1.0, periodic=True)
    own = Hierarchy(models=[layers(0, 0.5), layers(1, 0.5)], cells=[1.0], scales=[0.1],
                    pores=[2]).generate(box, seed=4)  # fmt: skip
    assert own.implicit_phases() == [0, 1, 2] and set(np.unique(own.voxelize(20).data)) == {0, 1}
    assert np.all(own.phase_level_set(2, 20).data > 0)
    np.testing.assert_array_equal(own.phase_level_set(1, 20).data < 0, own.voxelize(20).data == 1)
    other = Hierarchy(models=[layers(0, 0.5), layers(1, 0.5)], cells=[1.0], scales=[0.1],
                      pores=[2], maps=[{1: 3}]).generate(box, seed=4)  # fmt: skip
    assert other.implicit_phases() == [0, 2, 3]
    with pytest.raises(NotImplementedError, match="voxels too large for the levels"):
        other.phase_level_set(2, 20)
    assert np.any(other.phase_level_set(1, 20, depth=0).data < 0)
    assert np.any(other.phase_level_set(2, 100).data < 0)


def test_a_level_whose_functions_are_those_of_grids():
    """Such a level has no functions at points, which the hierarchy says as the structure alone
    does; on a grid it is read in an image as fine as the grid, whatever the texture: the signs of
    its functions are the phases of the voxels."""
    cells = [{"type": "voronoi", "n_cells": 6}, {"type": "voronoi", "n_cells": 10}]
    classes = {"type": "superposed_tessellation", "components": cells}
    plates = {"type": "titanium", "microstructure": "lamellar", "grain_size": 0.5,
              "colony_size": 0.25, "alpha_thickness": 0.08, "beta_thickness": 0.02}  # fmt: skip
    leaves = {"type": "transparent_dead_leaves", "radius": 0.1, "volume_fraction": 0.4}
    for models in ([classes, layers(0, 0.5)], [layers(0, 0.5), classes], [layers(0, 0.5), plates],
                   [layers(0, 0.5), leaves]):  # fmt: skip
        model = Hierarchy(models=models, cells=[1.0], texture=8)
        micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
        with pytest.raises(NotImplementedError):
            micro.level_set_at([[0.5, 0.5, 0.5], [0.0, 0.5, 0.5]])
        phases = micro.voxelize(24).data
        for phase in micro.implicit_phases():
            inside = micro.phase_level_set(phase, 24).data < 0
            assert np.array_equal(inside, phases == phase)


#: Levels whose functions are those of grids, read in images
IN_IMAGES = {
    "titanium": {"type": "titanium", "microstructure": "lamellar", "grain_size": 0.3,
                 "colony_size": 0.2, "alpha_thickness": 0.06, "beta_thickness": 0.03},
    "leaves": {"type": "transparent_dead_leaves", "radius": 0.1, "volume_fraction": 0.4},
}  # fmt: skip


@pytest.mark.parametrize("name", IN_IMAGES)
def test_a_plane_that_holds_none_of_a_level(name, monkeypatch):
    """A section and a thin block of voxels beside the ball that a level read in an image fills:
    its functions are asked at no point there. Through the ball, the phases of the level are asked
    once at the points of the plane, for all of its functions."""
    from morphogen.viz.sections import section

    ball = {"type": "hardcore_spheres", "radius": 0.2, "volume_fraction": 0.0335}
    model = Hierarchy(models=[ball, IN_IMAGES[name]], cells=[1.0], texture=24)
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
    height = float(micro.parts[0].spheres.centers[0, 2])
    beside = (height + 0.5) % 1.0
    assert np.all(section(micro, axis=2, fraction=beside, resolution=32).phase == 0)
    low = 0.0 if beside > 0.5 else 0.75  # (a quarter of the box, on the other side)
    block = Grid(mg.Domain((1.0, 1.0, 0.25), origin=(0.0, 0.0, low), periodic=False), (16, 16, 4))
    lacks = not np.any(micro.voxelize(grid=block).data)
    assert np.all(micro.phase_level_set(0, grid=block).data < 0) == lacks

    inner, asked = micro.parts[1], []
    reader = type(inner).phases_at

    def counted(self, points, *args, **options):
        asked.append(np.asarray(points).tobytes())
        return reader(self, points, *args, **options)

    monkeypatch.setattr(type(inner), "phases_at", counted)
    drawn = section(micro, axis=2, fraction=height, resolution=64)
    assert len(np.unique(drawn.phase)) >= 2 and 0 < len(asked) == len(set(asked))


def test_a_phase_that_a_realization_lacks():
    """By chance: its function is positive everywhere, and the sections are drawn."""
    from morphogen.viz.sections import section

    grains = {"type": "voronoi", "n_cells": 3, "phase_fractions": [0.8, 0.2]}
    model = Hierarchy(models=[layers(0, 0.5), grains], cells=[1.0])
    assert model.has_level_set
    box = mg.Domain.cube(1.0, periodic=True)
    micro = next(m for m in (model.generate(box, seed=k) for k in range(20))
                 if m.implicit_phases() == [0])  # fmt: skip
    assert np.all(micro.level_set(16).data > 0) and np.all(micro.phase_level_set(0, 16).data < 0)
    drawn = section(micro, resolution=16)
    assert np.all(drawn.phase == 0) and np.all(drawn.coverage == 0.0)
    with pytest.raises(ValueError, match="phase 2: the phases of this structure"):
        micro.phase_level_set(2, 16)


def test_the_functions_keep_nothing_of_the_points():
    """No cycle of references, which would hold the arrays of each block of points until the
    collector runs: the functions of 256^3 voxels took 0.8 GB instead of 0.1."""
    micro = Hierarchy(models=[OCTET, CUBIC], scales=[0.1]).generate(
        mg.Domain.cube(1.0, periodic=True), seed=1
    )
    points = np.random.default_rng(0).random((100, 3))
    left = []
    gc.disable()
    try:
        for _ in range(3):  # (the first collections also find what compilations left)
            micro.phase_level_sets_at(points, 0.1)
            left.append(gc.collect())
    finally:
        gc.enable()
    assert left[-1] == 0, left


def test_a_hierarchy_in_a_union():
    """Of three phases, by its phase 1 (refused, or accepted and stopped at the end)."""
    three = {"type": "hierarchy", "models": [layers(0, 0.5), layers(1, 0.5)], "cells": [1.0],
             "pores": [2]}  # fmt: skip
    both = {"type": "combination", "operation": "union", "models": [three, layers(2, 0.25)]}
    model = mg.models.model_from_config(both)
    assert model.has_level_set
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=4)
    image = micro.voxelize(24).data
    np.testing.assert_array_equal(micro.level_set(24).data < 0, image == 1)
    assert image.mean() == pytest.approx(1 - 0.75 * 0.75, abs=0.05)


def test_a_branch_that_is_a_hierarchy():
    """A branch that is a hierarchy itself (layers normal to z whose phase 1 is filled by
    layers normal to x): its phases at points, and its law the iterated lamination of its
    own levels, the tree's that of both branches to the rounding."""
    nested = {"type": "hierarchy", "models": [layers(2, 0.4), layers(0, 0.5)],
              "cells": [1.0], "scales": [0.1], "pores": [4]}  # fmt: skip
    model = Hierarchy(models=[layers(0, 0.5), layers(1)], cells=[1.0], scales=[0.1],
                      pores=[2], branches=[{"model": nested, "fill": 0, "scale": 0.1,
                                            "cell": 1.0, "pores": 3}])  # fmt: skip
    tree = model.generate(mg.Domain.cube(1.0, periodic=True), seed=4)
    assert tree.implicit_phases() == [1, 2, 3, 4]
    points = np.random.default_rng(2).uniform(0.0, 1.0, (4000, 3))
    found = tree.phases_at(points)
    assert set(found[tree.phases_at(points, depth=0) == 0]) == {1, 3, 4}
    law = homogenize_levels(tree, TREE, shape=20, tol=1e-12)
    c = {p: np.asarray(m.matrix("elastic")) for p, m in TREE.items()}
    twig = law.branches[0]  # (the law of a hierarchy)
    inner = backus([c[1], c[4]], [0.5, 0.5], 0)
    cb = backus([c[3], inner], [0.6, 0.4], 2)
    np.testing.assert_allclose(twig.effective.stiffness, cb, atol=1e-12 * np.abs(cb).max())
    c1 = backus([c[1], c[2]], [0.3, 0.7], 1)
    c0 = backus([cb, c1], [0.5, 0.5], 0)
    np.testing.assert_allclose(law.effective.stiffness, c0, atol=1e-12 * np.abs(c0).max())
    assert law.effective.fractions[4] == pytest.approx(0.5 * 0.4 * 0.5, rel=1e-12)


def test_the_phases_of_the_levels_mapped():
    """The phases of the model of a level renamed as phases of the hierarchy: the layers of
    the chain's level made of the phases 4 and 2 (maps), those of the branch of the
    phases 3 and 1 swapped (phases); the phases at points, the phases of the tree and its
    law those of the laminates of the renamed phases to the rounding."""
    branch = {"model": layers(2, 0.4), "fill": 0, "scale": 0.1, "cell": 1.0,
              "phases": {0: 1, 1: 3}}  # fmt: skip
    model = Hierarchy(models=[layers(0, 0.5), layers(1)], cells=[1.0], scales=[0.1],
                      pores=[2], maps=[{1: 4}], branches=[branch])  # fmt: skip
    tree = model.generate(mg.Domain.cube(1.0, periodic=True), seed=4)
    assert tree.implicit_phases() == [1, 2, 3, 4]
    points = np.random.default_rng(3).uniform(0.0, 1.0, (4000, 3))
    found, first = tree.phases_at(points), tree.phases_at(points, depth=0)
    assert set(found[first == 0]) == {1, 3} and set(found[first == 1]) == {2, 4}
    law = homogenize_levels(tree, TREE, shape=20, tol=1e-12)
    c = {p: np.asarray(m.matrix("elastic")) for p, m in TREE.items()}
    cb = backus([c[3], c[1]], [0.4, 0.6], 2)  # (its layers of phase 1 are the phase 3)
    c1 = backus([c[4], c[2]], [0.3, 0.7], 1)
    c0 = backus([cb, c1], [0.5, 0.5], 0)
    np.testing.assert_allclose(law.effective.stiffness, c0, atol=1e-12 * np.abs(c0).max())
    assert law.effective.fractions[4] == pytest.approx(0.5 * 0.3, rel=1e-12)
    with pytest.raises(ValueError, match="maps"):
        Hierarchy(models=[layers(0, 0.5), layers(1)], cells=[1.0], maps=[{1: 300}])


def test_the_errors_of_the_branches():
    base = {"models": [layers(0, 0.5), layers(1)], "cells": [1.0], "scales": [0.1]}
    z = layers(2)
    for branch, match in (({"model": z, "fill": 1}, "next level of the chain fills"),
                          ({"model": z}, "fill"),
                          ({"model": z, "fill": 0, "level": 5}, "level"),
                          ({"model": z, "fill": 0, "frame": "sideways"}, "frame"),
                          ({"model": z, "fill": 0, "colour": 1}, "unknown keys")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            Hierarchy(**base, branches=[branch])
    twice = [{"model": layers(2), "fill": 0}, {"model": layers(1), "fill": 0}]
    with pytest.raises(ValueError, match="already"):
        Hierarchy(**base, branches=twice)


def test_the_law_of_a_turned_grain():
    """A single grain whose cell is a laminate: the law of the grain is the law of the
    laminate turned by the orientation of the grain."""
    model = Hierarchy(
        models=[{"type": "voronoi", "n_cells": 1, "crystal_orientations": True}, layers(2)],
        scales=[0.05], frames=["grains"], pores=[2],
    )  # fmt: skip
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=6)
    law = homogenize_levels(micro, MATERIALS, properties=["stiffness", "conductivity_tensor"],
                            shape=16, tol=1e-12)  # fmt: skip
    euler = matrix_to_euler(micro.levels[0].rotations)[0]
    cell = law.levels[1]
    expected = rotate_stiffness(cell.stiffness, euler)
    np.testing.assert_allclose(law.effective.stiffness, expected,
                               atol=1e-12 * np.abs(expected).max())  # fmt: skip
    k = rotate_conductivity(cell.tensors["conductivity_tensor"], euler)
    np.testing.assert_allclose(law.effective.tensors["conductivity_tensor"], k, atol=1e-11)


def test_a_lattice_of_lattices_homogenized():
    """An octet truss whose struts are cubic lattices along them: stiffer than its
    cubic-lattice walls make it at the smallest scale, softer than the octet of the same
    solid; the cubic symmetry of the octet kept; the depth stops at a level."""
    model = Hierarchy(models=[OCTET, CUBIC], scales=[0.1], frames=["members"])
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=8)
    solid = {0: Material(void=True), 1: Material(young=1.0, poisson=0.3)}
    law = homogenize_levels(micro, solid, shape=24, tol=1e-6)
    walls, top = law.levels[1], law.effective
    e = top.entries()
    assert e["E1"] == pytest.approx(e["E2"], rel=0.1) == pytest.approx(e["E3"], rel=0.1)
    octet = homogenize_levels(micro, solid, shape=24, depth=0, tol=1e-6).effective
    assert 0.0 < e["E1"] < octet.entries()["E1"]
    assert walls.entries()["E3"] < 1.0 and walls.entries()["E3"] > walls.entries()["E1"] * 0.5


def test_a_tree_in_a_run(tmp_path):
    """A configuration of a tree (the template hierarchy_fabric, coarser): its results
    hold the moduli of the whole, of the chain (levels.level_1_E3: the tows along their
    fibres) and of the branch (levels.branch_0_E1: the porous resin, softer than the
    resin), and the fractions of the phases of the tree."""
    import csv

    import yaml

    from morphogen.config import load_config
    from morphogen.pipeline import run

    spec = yaml.safe_load(read_templates()["hierarchy_fabric"])
    spec["homogenization"]["levels"]["shape"] = [24, 16]
    spec["voxels"]["shape"] = 24
    spec["outputs"]["directory"] = str(tmp_path / "out")
    out = run(load_config(spec, base_dir=tmp_path))
    with open(out / "results.csv", encoding="utf-8") as handle:
        row = {k: float(v) for k, v in next(csv.DictReader(handle)).items() if v}
    assert 0.0 < row["levels.branch_0_E1"] < 3.5e9 < row["stiffness.periodic.E3"]
    assert row["stiffness.periodic.E1"] < row["levels.level_1_E3"] < 230e9
    assert row["levels.branch_0_fraction_0"] == pytest.approx(0.15, abs=0.03)
    assert sum(row[f"fraction_{p}"] for p in (0, 1, 2)) == pytest.approx(1.0)


def test_the_method_levels_in_runs(tmp_path):
    """A configuration of a hierarchy homogenizes its levels one after the other (method
    auto: levels): the effective stiffness and that of each level in the results, the
    buckling of its levels of lattices and the yield of its struts; the errors of the
    method."""
    from morphogen import cli
    from morphogen.config import ConfigError, load_config

    spec = {
        "model": {
            "type": "hierarchy",
            "models": [OCTET, CUBIC],
            "scales": [0.1],
            "frames": ["members"],
        },
        "domain": {"size": 1.0, "periodic": True},
        "seed": 1,
        "homogenization": {
            "levels": {"shape": [20, 16], "buckling": True, "yield_stress": 0.01},
            "properties": ["stiffness", "conductivity_tensor"],
            "materials": {0: "void", 1: {"young": 1.0, "poisson": 0.3, "conductivity": 1.0}},
        },
        "outputs": {"directory": str(tmp_path / "out"), "name": "lattice"},
    }
    cfg = load_config(spec)
    assert cfg.homogenization.method == "levels"
    assert cfg.homogenization.levels == {"shape": [20, 16], "buckling": True,
                                         "yield_stress": 0.01}  # fmt: skip
    path = tmp_path / "lattice.yaml"
    import yaml

    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    assert cli.main(["run", str(path), "-q"]) == 0
    import csv

    with open(tmp_path / "out" / "results.csv", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    top, wall = float(row["stiffness.periodic.E1"]), float(row["levels.level_1_E3"])
    assert 0.0 < top < wall < 1.0
    assert float(row["conductivity_tensor.periodic.C11"]) > 0.0
    solid = float(row["fraction_1"])  # that of the whole hierarchy: below each level's
    assert 0.0 < solid < float(row["levels.level_1_fraction_1"])
    # the buckling of its levels, and the yield of its struts: the least of them
    from morphogen.homogenization.hierarchy_buckling import level_buckling

    found = level_buckling(cfg.model, 1.0, 0.3, yield_stress=0.01)
    assert float(row["levels.buckling.factor"]) == pytest.approx(found.factor, rel=1e-6)
    assert float(row["levels.buckling.factor_1"]) == pytest.approx(found.levels[1].factor,
                                                                  rel=1e-6)  # fmt: skip
    assert float(row["levels.buckling.yield_factor"]) == pytest.approx(found.yield_factor)
    # as the page of the configuration writes them: null for the default
    written = {"shape": 32, "depth": None, "buckling": False, "yield_stress": None}
    options = {**spec["homogenization"], "levels": written}
    levels = load_config({**spec, "homogenization": options}).homogenization.levels
    assert levels["shape"] == 32 and levels.get("depth") is None
    for levels, match in (({"buckling": "yes"}, "true or false"),
                          ({"yield_stress": 1.0}, "buckling: true")):  # fmt: skip
        with pytest.raises(ConfigError, match=match):
            load_config({**spec, "homogenization": {**spec["homogenization"], "levels": levels}})
    bad = {**spec, "homogenization": {**spec["homogenization"], "properties": ["bulk_modulus"]}}
    with pytest.raises(ConfigError, match="tensors"):
        load_config(bad)
    flat = {
        **spec,
        "model": {"type": "boolean_spheres", "radius": 0.2, "volume_fraction": 0.2},
        "homogenization": {**spec["homogenization"], "method": "levels"},
    }
    with pytest.raises(ConfigError, match="hierarchy"):
        load_config(flat)
    with pytest.raises(ConfigError, match="shape"):
        load_config({**spec, "homogenization": {**spec["homogenization"], "levels": {"shape": 2}}})


def test_the_tool_of_the_interface(tmp_path):
    """The tool Hierarchy, level by level: the moduli of each level fall with the solid,
    the first that of the whole; the stress at which each level of a hierarchy of
    lattices buckles; its figures; a morphology that is not a hierarchy is refused."""
    from morphogen.gui import api, tools
    from morphogen.gui.tools import ToolJob

    session = api.Session(tmp_path)
    config = {"type": "hierarchy", "models": [OCTET, CUBIC], "scales": [0.1],
              "frames": ["members"]}  # fmt: skip
    model = mg.models.model_from_config(config)
    key, _ = session.folder()
    session.add(key, "morphology", "lattices", micro=model.generate(
        mg.Domain.cube(1.0, periodic=True), 1), model=config,
        phases={"0": "pores", "1": "solid"})  # fmt: skip
    assert "hierarchy" in api.item_traits(session.items[key])
    other, _ = session.folder()
    session.add(other, "morphology", "spheres", micro=mg.models.BooleanSpheres(
        radius=0.2, volume_fraction=0.2).generate(mg.Domain.cube(1.0), 1))  # fmt: skip
    params = {"source": key, "materials": {"0": "void", "1": {"young": 1.0, "poisson": 0.3}},
              "tensors": ["stiffness", "conductivity_tensor"], "conductivities": [0.0, 1.0],
              "voxels": 16, "sections": True}  # fmt: skip
    job = ToolJob({"tool": "hierarchy_levels", "params": params}, session)
    job._run()
    status = job.status()
    assert status["state"] == "done", status.get("error")
    result = json.loads(json.dumps(status["result"]))
    table = result["tables"][0]
    rows = [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]
    assert [r["level"] for r in rows] == [0, 1]
    assert 0.0 < rows[0]["E1"] < rows[1]["E3"] < 1.0 and rows[0]["k11"] > 0.0
    assert {f["title"].split(" ")[1] for f in result["figures"]} >= {"moduli", "levels"}
    # a hierarchy of lattices: the stress at which each level buckles, the least of them
    values = result["values"]
    critical = values["critical stress (compression along z)"]
    assert critical == pytest.approx(min(r["buckles under"] for r in rows), rel=1e-5)
    assert values["weakest level"] in (0, 1)
    assert "local buckling of the tubes" not in values
    # tubes at the last level: the local buckling of their walls too
    hollow = {"type": "hierarchy", "models": [OCTET, {**CUBIC, "wall_thickness": 0.1}],
              "scales": [0.1], "frames": ["members"]}  # (walls of 2.4 voxels)  # fmt: skip
    tubes, _ = session.folder()
    session.add(tubes, "morphology", "tubes", micro=mg.models.model_from_config(hollow).generate(
        mg.Domain.cube(1.0, periodic=True), 1), model=hollow,
        phases={"0": "pores", "1": "solid"})  # fmt: skip
    job = ToolJob({"tool": "hierarchy_levels", "params": {**params, "source": tubes,
                   "tensors": ["stiffness"], "voxels": 24, "sections": False}},
                  session)  # fmt: skip
    job._run()
    status = job.status()
    assert status["state"] == "done", status.get("error")
    walls = json.loads(json.dumps(status["result"]))["values"]
    assert walls["local buckling of the tubes"] >= walls["critical stress (compression along z)"]
    assert walls["fails by"] in ("local buckling of the tubes", "buckling of level 0",
                                 "buckling of level 1")  # fmt: skip
    # a tree: the laws of its branches in a table of their own
    tree = {"type": "hierarchy", "models": [layers(0, 0.5), layers(1)], "cells": [1.0],
            "scales": [0.1], "pores": [2],
            "branches": [{"model": layers(2, 0.4), "fill": 0, "scale": 0.1, "cell": 1.0,
                          "pores": 3}]}  # fmt: skip
    twig, _ = session.folder()
    session.add(twig, "morphology", "tree", micro=mg.models.model_from_config(tree).generate(
        mg.Domain.cube(1.0, periodic=True), 4), model=tree)  # fmt: skip
    materials = {str(k): {"young": m.young, "poisson": m.poisson} for k, m in TREE.items()}
    job = ToolJob({"tool": "hierarchy_levels", "params": {"source": twig, "materials": materials,
                   "tensors": ["stiffness"], "voxels": 16, "sections": False}},
                  session)  # fmt: skip
    job._run()
    status = job.status()
    assert status["state"] == "done", status.get("error")
    tables = json.loads(json.dumps(status["result"]))["tables"]
    (branches,) = [t for t in tables if t["title"].startswith("the effective law of each branch")]
    row = dict(zip(branches["columns"], branches["rows"][0], strict=True))
    assert row["branch"] == 0 and row["fills phase"] == 0 and row["E1"] > 0.0
    names = [t["name"] for t in tools.catalog()["tools"] if t["tab"] == "mechanics"]
    assert "hierarchy_levels" in names
    with pytest.raises(ValueError, match="not a hierarchical structure"):
        ToolJob({"tool": "hierarchy_levels", "params": {**params, "source": other}}, session)
