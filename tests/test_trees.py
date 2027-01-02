"""Trees of smooth leaves (:mod:`morphogen.models.trees`, docs/theory.md §344): the
winning margins, the signs and the dominations of minima, maxima and negations against
their definitions; the trees of parts and of combinations against their functions; the
meshes that follow the sharp edges where two leaves meet and name the faces after their
leaves (the Steinmetz solid of two cylinders: its exact volume, the areas of its two faces,
its edges on both cylinders), and the surfaces of marching cubes whose edges and rims are
restored (closed and oriented, nearer the exact volume and area)."""

from __future__ import annotations

import gc
import logging
import weakref

import numpy as np
import pytest

import morphogen as mg
from morphogen.mesh.conforming import conforming_mesh, has_mmg
from morphogen.models.combination import Combined
from morphogen.models.part import Part
from morphogen.models.trees import Leaf, Tree, plane, tree_of
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments, Spheres

needs_mmg = pytest.mark.skipif(not has_mmg(), reason="MMG (pymmg) is not installed")

R = 1.0
#: the box of the Steinmetz solids: the cylinders of radius R along x and y, centred
BOX = mg.Domain(size=(3.0, 3.0, 3.0), origin=(-1.5, -1.5, -1.5), periodic=False)


def sphere(radius=1.0, centre=(0.0, 0.0, 0.0)):
    c = np.asarray(centre, dtype=float)
    return Tree.leaf("sphere", lambda p, b: np.linalg.norm(p - c, axis=1) - radius)


def cube(half=0.8):
    return Tree.leaf("box", lambda p, b: np.abs(p).max(axis=1) - half)


def cylinder(axis, domain=BOX, radius=R):
    """A cylinder of flat caps along ``axis``, longer than the box: an infinite one in it."""
    a = np.zeros(3)
    a[axis] = 5.0
    return PrimitiveUnion(domain, segments=Segments(-a[None], a[None], np.array([radius]), False))


def steinmetz():
    """The intersection of the cylinders along x and y: volume 16 R^3 / 3, area 16 R^2,
    its edges the two ellipses where they meet."""
    return Combined(BOX, "intersection", [cylinder(0), cylinder(1)], None)


def on_cylinders(points) -> np.ndarray:
    """The functions of the two cylinders at points (``(2, n)``)."""
    p = np.asarray(points)
    return np.array([np.hypot(p[:, 1], p[:, 2]) - R, np.hypot(p[:, 0], p[:, 2]) - R])


def closed_and_oriented(surface) -> bool:
    """Every edge of the triangles used once in each direction."""
    f = surface.faces
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    keys, counts = np.unique(directed, axis=0, return_counts=True)
    if counts.max() > 1:
        return False
    reverse = {tuple(e) for e in keys[:, ::-1].tolist()}
    return all(tuple(e) in reverse for e in keys.tolist())


# -- the trees --------------------------------------------------------------------------------


def test_margins_of_minima_maxima_and_negations():
    """The margin of a leaf of a union is the other's value less its own (the figure of a
    sphere and a box of Aebersold et al. 2026), of an intersection its own value less the
    other's, through a negation the value of the subtracted leaf enters negated; positive
    exactly where the leaf is the function of the tree."""
    rng = np.random.default_rng(1)
    p = rng.uniform(-1.5, 1.5, (2000, 3))
    union = Tree.combine("min", [sphere(), cube()])
    v = union.values(p, 10.0)
    m = union.margins(v)
    assert np.allclose(m[0], v[1] - v[0]) and np.allclose(m[1], v[0] - v[1])
    meet = Tree.combine("max", [sphere(), cube()])
    m = meet.margins(v)
    assert np.allclose(m[0], v[0] - v[1]) and np.allclose(m[1], v[1] - v[0])
    cut = Tree.combine("max", [sphere(), cube().negated()])  # the sphere less the box
    m = cut.margins(v)
    assert np.allclose(m[1], -(v[0] + v[1]))
    # three leaves: the margin is the smallest win on the way to the root
    tree = Tree.combine("max", [Tree.combine("min", [sphere(), cube()]), sphere(0.5, (1, 0, 0))])
    v = tree.values(p, 10.0)
    m = tree.margins(v)
    active = tree.active(v)
    f = tree.evaluate(v)
    assert np.allclose(v[active, np.arange(len(p))], f)
    assert np.all(m[active, np.arange(len(p))] >= 0.0)
    single = Tree.leaf("one", lambda p, b: p[:, 0])
    assert np.all(np.isinf(single.margins(single.values(p, 1.0))))


def test_signs_and_dominations():
    """The phase follows from the signs of the leaves alone; where a leaf is dominated
    (another argument of a minimum holds the point, or one of a maximum leaves it out),
    turning its sign over changes nothing."""
    rng = np.random.default_rng(2)
    p = rng.uniform(-1.5, 1.5, (5000, 3))
    a, b, c = sphere(1.0), cube(0.7), sphere(0.6, (0.8, 0.0, 0.0))
    tree = Tree.combine("max", [Tree.combine("min", [a, b]), c.negated()])
    v = tree.values(p, 10.0)
    inside = v <= 0.0
    assert np.array_equal(tree.inside(inside), tree.evaluate(v) <= 0.0)
    d = tree.domination(v)
    for k in range(tree.size):
        flipped = inside.copy()
        flipped[k] = ~flipped[k]
        dominated = d[k] > 0.0
        assert dominated.any() and (~dominated).any()
        assert np.array_equal(tree.inside(flipped)[dominated], tree.inside(inside)[dominated])
    # the domination of a leaf of a union is minus the other's value, of an intersection the
    # other's value
    u = Tree.combine("min", [a, b])
    w = u.values(p, 10.0)
    assert np.allclose(u.domination(w)[0], -w[1])
    assert np.allclose(Tree.combine("max", [a, b]).domination(w)[0], w[1])


def test_the_functions_of_a_tree_keep_nothing_of_their_points():
    """The values of many leaves at many points, which Python would free much later."""
    tree = Tree.combine("max", [Tree.combine("min", [sphere(), cube()]), sphere(0.5).negated()])
    gc.disable()
    try:
        for name in ("evaluate", "inside", "margins", "domination"):
            values = np.ones((3, 50))
            kept = weakref.ref(values), weakref.ref(getattr(tree, name)(values))
            del values
            assert [of() for of in kept] == [None, None], name
    finally:
        gc.enable()


def test_construction_and_errors():
    """Minima of minima merge, a double negation cancels, the names take prefixes; a leaf
    used twice, an unknown node or a leaf left out are refused."""
    t = Tree.combine("min", [Tree.combine("min", [sphere(), cube()]), sphere(0.3)])
    assert t.expression[0] == "min" and len(t.expression[1]) == 3
    assert t.negated().negated().expression == t.expression
    assert t.renamed("c0").names == ["c0/sphere", "c0/box", "c0/sphere"]
    assert t.path(2) == [("min", 2)] and repr(t) == "Tree(min(sphere, box, sphere))"
    leaf = Leaf("a", lambda p, b: p[:, 0])
    with pytest.raises(ValueError, match="twice"):
        Tree([leaf], ("min", (("leaf", 0), ("leaf", 0))))
    with pytest.raises(ValueError, match="unknown node"):
        Tree([leaf], ("xor", (("leaf", 0),)))
    with pytest.raises(ValueError, match="every leaf"):
        Tree([leaf, leaf], ("leaf", 0))
    with pytest.raises(ValueError, match="union"):
        Tree.combine("sum", [sphere()])
    assert np.allclose(plane(2, 0.5, -1)(np.array([[0.0, 0.0, 1.0]]), 1.0), [-0.5])
    assert Leaf("b", lambda p, band: 5.0 * p[:, 0]).at(np.array([[1.0, 0, 0]]), 2.0) == [2.0]


@pytest.mark.parametrize(
    ("shape", "extra"),
    [
        ("box", {}),
        ("cylinder", {"radius": 3.0}),
        ("tube", {"radius": 3.5, "inner_radius": 1.5}),
        ("sphere", {"radius": 3.5}),
    ],
)
def test_trees_of_parts(shape, extra):
    """The tree of a part — its shape, the infill, the walls of its shell, its skins and
    supports — holds the same points as its function, and the walls of the shell that a
    thicker skin holds are left out."""
    model = Part(
        infill={"type": "tpms", "surface": "gyroid", "cell_size": 2.0, "volume_fraction": 0.3},
        shape=shape,
        shell=0.4,
        skins=(0.5, 0.3),
        supports=(0.6, 0.0),
        **extra,
    )
    micro = model.generate(mg.Domain.cube(8.0, periodic=False), seed=1)
    tree = micro.implicit_tree()
    points = np.random.default_rng(3).uniform(micro.domain.lower, micro.domain.upper, (20000, 3))
    f = micro.level_set_at(points)
    assert np.array_equal(tree.at(points, 1e9) <= 0.0, f <= 0.0)
    assert np.array_equal(tree.inside(tree.values(points, 1e9) <= 0.0), f <= 0.0)
    assert "infill" in tree.names and "skin z0" in tree.names and "support x0" in tree.names
    # the skins (0.5 and 0.3 thick) hold the shell's walls at z0 but not those at z1
    assert ("shell z0" in tree.names) is False
    assert ("shell z1" in tree.names) is (shape != "sphere")
    if shape in ("cylinder", "tube", "sphere"):
        assert tree.names[0] == "shape" and "shell" in tree.names
    if shape == "tube":
        assert "bore" in tree.names and "shell bore" in tree.names


def test_trees_of_combinations():
    """The unions, intersections, differences and complements of models are trees of the
    trees of their components (the pieces of the unions of primitives, the functions of
    the others), named ``c<k>/...``; inclusions have none."""
    domain = mg.Domain.cube(4.0, periodic=False)
    gyroid = mg.models.TPMS(surface="gyroid", cell_size=2.0, volume_fraction=0.4)
    spheres = PrimitiveUnion(domain, Spheres(np.array([[1.0, 1.0, 1.0], [1.8, 1.2, 1.0]]),
                                             np.array([0.8, 0.7])))  # fmt: skip
    g = gyroid.generate(domain, seed=1)
    points = np.random.default_rng(4).uniform(0.0, 4.0, (20000, 3))
    for operation in ("union", "intersection", "difference"):
        micro = Combined(domain, operation, [g, spheres], None)
        tree = micro.implicit_tree()
        assert tree.names == ["c0", "c1/0", "c1/1"]  # the two spheres overlap: two pieces
        assert np.array_equal(tree.at(points, 1e9) <= 0.0, micro.level_set_at(points) <= 0.0)
    complement = Combined(domain, "complement", [g], None)
    assert complement.implicit_tree().expression == ("neg", ("leaf", 0))
    inclusions = Combined(domain, "inclusions", [g, spheres], [2])
    assert inclusions.implicit_tree() is None
    assert tree_of(spheres).names == ["0", "1"]
    assert tree_of(g).names == [""]


# -- the meshes -------------------------------------------------------------------------------


@needs_mmg
def test_steinmetz_solid_with_its_sharp_edges():
    """The adaptive mesh of the intersection of two cylinders follows the ellipses where
    they meet (their nodes on both cylinders), names its faces after the cylinders (8 R^2
    each), and is as near its volume with three times fewer elements than the mesh that
    rounds the edges (theory §344: -0.45 % against -0.43 % with 11,979 elements against
    39,723)."""
    micro = steinmetz()
    mesh = conforming_mesh(micro, size=0.25, phases="solid")
    exact = 16.0 * R**3 / 3.0
    volume = float(np.abs(mesh.volumes()).sum())
    assert volume == pytest.approx(exact, rel=6e-3)
    assert mesh.leaf_names == ("c0", "c1") and mesh.metadata["sharp_edges"]["leaves"] == [
        "c0",
        "c1",
    ]
    faces = mesh.named_faces()
    for name in ("c0", "c1"):
        p = mesh.nodes[faces[name]]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()
        assert area == pytest.approx(8.0 * R**2, rel=0.03)
        centres = p.mean(axis=1)
        own = on_cylinders(centres)[int(name[1])]
        assert np.abs(own).max() < 0.05  # each face on its own cylinder
    assert len(mesh.faces) == len(mesh.free_faces())
    nodes = np.unique(mesh.sharp)
    assert len(mesh.sharp) > 200
    assert np.abs(on_cylinders(mesh.nodes[nodes])).max() < 0.02  # on both cylinders
    assert mesh.n_elements < 20000
    # the faces follow the meshes derived from this one
    quad = mesh.quadratic()
    assert np.array_equal(quad.faces, mesh.faces) and quad.leaf_names == mesh.leaf_names
    kept = mesh.select(mesh.nodes[mesh.elements[:, :4]].mean(axis=1)[:, 2] > 0.0)
    assert 0 < len(kept.faces) < len(mesh.faces)
    assert kept.faces.max() < kept.n_nodes


@needs_mmg
@pytest.mark.slow
def test_steinmetz_solid_curved():
    """10-node elements curved onto the cylinders, their sharp edges onto both: the volume
    of the Steinmetz solid within 1e-5 (1.8·10⁻⁶ found, against 4.2·10⁻⁵ for the mesh that
    rounds the edges, with three times more elements; theory §344)."""
    micro = steinmetz()
    mesh = conforming_mesh(micro, size=0.25, phases="solid", order=2)
    exact = 16.0 * R**3 / 3.0
    assert float(np.abs(mesh.volumes()).sum()) == pytest.approx(exact, rel=1e-5)
    rounded = conforming_mesh(micro, size=0.25, phases="solid", order=2, sharp_edges=False)
    assert abs(float(np.abs(rounded.volumes()).sum()) / exact - 1.0) > 2e-5


@needs_mmg
@pytest.mark.slow
def test_tricylinder_on_the_grid():
    """The intersection of three cylinders on the background grid (``method="grid"``): its
    three faces named, its corners where three meet, its volume 8 (2 - √2) R^3 nearer than
    with the edges rounded."""
    micro = Combined(BOX, "intersection", [cylinder(0), cylinder(1), cylinder(2)], None)
    exact = 8.0 * (2.0 - np.sqrt(2.0)) * R**3
    sharp = conforming_mesh(micro, size=0.25, phases="solid", method="grid")
    rounded = conforming_mesh(micro, size=0.25, phases="solid", method="grid", sharp_edges=False)
    error = abs(float(np.abs(sharp.volumes()).sum()) / exact - 1.0)
    assert error < 0.01
    assert error < abs(float(np.abs(rounded.volumes()).sum()) / exact - 1.0)
    assert set(sharp.named_faces()) == {"c0", "c1", "c2"}
    counts = np.bincount(sharp.sharp.ravel())
    assert counts.max() >= 3  # the corners: three edges join


@needs_mmg
@pytest.mark.slow
def test_part_meshed_by_its_leaves():
    """A gyroid in a cylinder with its shell and two skins: every face of the solid named
    after the leaf it lies on (the shape, the infill, the shell and the skins; the walls of
    the shell that the skins hold have none), each face on its own leaf; the volume of the
    curved mesh within 0.3 % of that of fine voxels (-0.08 %, against +0.35 % for the
    curved mesh that rounds the edges, with three times more elements; theory §344)."""
    model = Part(
        infill={"type": "tpms", "surface": "gyroid", "cell_size": 2.0, "volume_fraction": 0.25},
        shape="cylinder",
        radius=1.6,
        shell=0.3,
        skins=(0.4, 0.4),
    )
    micro = model.generate(mg.Domain(size=(4.0, 4.0, 2.0), periodic=False), seed=1)
    tree = micro.implicit_tree()
    mesh = conforming_mesh(micro, size=0.4, phases="solid", order=2)
    faces = mesh.named_faces()
    assert set(faces) == {"shape", "infill", "shell", "skin z0", "skin z1"}
    for name, triangles in faces.items():
        corners = mesh.nodes[np.unique(triangles)]
        # the rims on the faces of the box aside (no leaves of the tree), all but the few
        # nodes that the curved elements hold back near the edges (theory §344)
        inner = (corners[:, 2] > 1e-9) & (corners[:, 2] < 2.0 - 1e-9)
        own = np.abs(tree.values(corners[inner], 10.0)[tree.names.index(name)])
        assert np.quantile(own, 0.97) < 1e-3 and own.max() < 0.05
    voxels = micro.voxelize(shape=(120, 120, 60), supersampling=3)
    reference = float(voxels.data.mean()) * 32.0
    assert float(np.abs(mesh.volumes()).sum()) == pytest.approx(reference, rel=3e-3)


@needs_mmg
def test_tree_cut_that_fails_falls_back(monkeypatch, caplog):
    """MMG failing on the cuts of the leaves: the edges rounded, with a warning; refused
    when the sharp edges were asked for."""
    from morphogen.mesh import conforming

    def broken(*args, **kwargs):
        raise RuntimeError("mmg3d failed")

    monkeypatch.setattr(conforming, "_mmg_tree", broken)
    micro = steinmetz()
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        mesh = conforming_mesh(micro, size=0.5, phases="solid", method="grid")
    assert mesh.sharp is None and mesh.faces is None
    assert "could not be followed" in caplog.text
    with pytest.raises(RuntimeError, match="mmg3d failed"):
        conforming_mesh(micro, size=0.5, phases="solid", method="grid", sharp_edges=True)
    gyroid = mg.models.TPMS(surface="gyroid", cell_size=1.0, volume_fraction=0.3)
    with pytest.raises(ValueError, match="tree of its leaves"):
        conforming_mesh(gyroid.generate(mg.Domain.cube(1.0)), size=0.5, sharp_edges=True)


@needs_mmg
def test_the_leaves_of_one_surface_are_cut_at_once(monkeypatch, caplog):
    """Two pins on a base, 5 leaves of 3 surfaces (the bottom of each pin is the top of the
    base, seen from its other side): 3 cuts, the pins joined to the base, its volume, faces
    and rims near their closed forms; with more surfaces than the mesher cuts, the edges
    rounded, with a warning."""
    from morphogen.mesh import conforming

    r, top = 0.3, 0.47

    def pin(k):
        wall = Tree.leaf(f"wall{k}", lambda p, b: np.hypot(p[:, 0] - k - 0.5, p[:, 1] - 0.5) - r)
        return Tree.combine("max", [wall, Tree.leaf(f"bottom{k}", plane(2, top, -1))])

    tree = Tree.combine("min", [Tree.leaf("base", plane(2, top, 1)), pin(0), pin(1)])
    domain = mg.Domain(size=(2.0, 1.0, 1.0), periodic=False)
    micro = conforming.ImplicitBody(domain, lambda p: tree.at(p, 1e9))
    micro.implicit_tree = lambda depth: tree
    cuts, run = [], conforming._run_mmg
    monkeypatch.setattr(
        conforming, "_run_mmg", lambda *a, **k: cuts.append("-nomove" in a[4]) or run(*a, **k)
    )
    mesh = conforming_mesh(micro, size=0.2, phases="solid", method="grid")
    assert tree.size == 5 and sum(cuts) == 3
    assert mesh.components()[1] == 1
    section = 2 * np.pi * r**2
    exact = 2.0 * top + section * (1.0 - top)
    assert mesh.volumes().sum() == pytest.approx(exact, rel=0.015)
    faces = {"base": 2.0 - section, "wall0": 2 * np.pi * r * (1.0 - top)}
    faces["wall1"] = faces["wall0"]
    assert set(mesh.named_faces()) == set(faces)  # none under the pins
    for name, triangles in mesh.named_faces().items():
        p = mesh.nodes[triangles]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()
        assert area == pytest.approx(faces[name], rel=0.02)
    a, b = mesh.nodes[mesh.sharp[:, 0]], mesh.nodes[mesh.sharp[:, 1]]
    assert np.linalg.norm(a - b, axis=1).sum() == pytest.approx(2 * 2 * np.pi * r, rel=0.01)
    assert "rounded" not in caplog.text
    monkeypatch.setattr(conforming, "MAX_LEAVES", 2)
    rounded = conforming_mesh(micro, size=0.2, phases="solid", method="grid")
    assert "(5 leaves, of more than 2 surfaces); they are rounded instead" in caplog.text
    assert rounded.sharp is None
    assert rounded.volumes().sum() == pytest.approx(exact, rel=0.015)


# -- the surfaces -----------------------------------------------------------------------------


def test_sharpened_steinmetz_surface():
    """The surface of marching cubes with its edges restored: closed and oriented, its
    volume and area nearer those of the Steinmetz solid (48 cells: -0.08 % against
    -0.20 %; theory §344), the new points on both cylinders."""
    pytest.importorskip("skimage")
    from morphogen.mesh.surface import sharpened, surface_mesh

    micro = steinmetz()
    grid = micro.grid(48)
    plain = surface_mesh(micro.level_set(grid=grid), closed=True)
    sharp = sharpened(plain, micro.implicit_tree(), spacing=float(grid.spacing.max()),
                      box=(BOX.lower, BOX.upper))  # fmt: skip
    exact = 16.0 * R**3 / 3.0
    assert closed_and_oriented(sharp)
    assert abs(sharp.volume() / exact - 1.0) < 1.2e-3 < abs(plain.volume() / exact - 1.0)
    assert sharp.area() == pytest.approx(16.0 * R**2, rel=1e-3)
    added = sharp.vertices[len(plain.vertices) :]
    assert len(added) > 100 and np.median(np.abs(on_cylinders(added)).max(axis=0)) < 1e-6


def test_sharpened_rims_and_parts(tmp_path):
    """A cylinder cut by the faces of the box: the rims sharp (the area within 0.05 %, from
    -0.96 %); the surface of a part written for printing restored by default, a closed and
    oriented 3MF body, and not that of a voxel image."""
    pytest.importorskip("skimage")
    from morphogen.io.printing import check_3mf, part_surface
    from morphogen.mesh.surface import sharpened, surface_mesh

    domain = mg.Domain(size=(3.0, 3.0, 2.0), origin=(-1.5, -1.5, -1.0), periodic=False)
    c = cylinder(2, domain)
    grid = c.grid(48)
    plain = surface_mesh(c.level_set(grid=grid), closed=True)
    sharp = sharpened(plain, tree_of(c), spacing=float(grid.spacing.max()),
                      box=(domain.lower, domain.upper))  # fmt: skip
    area = 2.0 * np.pi * R * 2.0 + 2.0 * np.pi * R**2
    assert closed_and_oriented(sharp)
    assert sharp.area() == pytest.approx(area, rel=5e-4)
    assert abs(plain.area() / area - 1.0) > 5e-3
    lattice = mg.models.StrutLattice(cell="bcc", cell_size=2.0, strut_radius=0.3)
    part = lattice.generate(mg.Domain(size=6.0, periodic=False, unit="mm"), seed=1)
    surface = part_surface(part, voxel_size=0.1)
    assert closed_and_oriented(surface)
    assert len(surface.faces) > len(part_surface(part, voxel_size=0.1, sharp=False).faces)
    out = mg.export(part, tmp_path / "part.3mf", voxel_size=0.1)
    assert check_3mf(out) == []
    with pytest.raises(ValueError, match="voxel image"):
        part_surface(part.voxelize(voxel_size=0.2), sharp=True)
