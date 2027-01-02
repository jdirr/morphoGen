"""CAD files as the envelope of a part (morphogen.io.cad): STEP, IGES and BREP files made
here by gmsh's OpenCascade kernel, read back at the exact volumes and areas of their solids,
in the units they declare or in others; triangle meshes and their faces; the tetrahedral
meshes of the solids with their faces labelled; the proprietary formats converted by their
programs (driven through fake automation objects)."""

import json
import math
import re
import shutil
import sys
import warnings

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from morphogen import cli  # noqa: E402
from morphogen.io import cad  # noqa: E402
from morphogen.io.meshes import write_stl  # noqa: E402
from morphogen.io.printing import write_3mf  # noqa: E402
from morphogen.mesh.surface import SurfaceMesh  # noqa: E402

PLATE = (100.0, 40.0, 5.0, 8.0)  # length, width, thickness, radius of the hole


def _occ_step(path, build, names=()):
    """A STEP file of the solids that ``build(occ)`` makes with gmsh's OpenCascade
    kernel, in millimetres, its products named ``names``."""
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("test")
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    if names:
        text = path.read_text(encoding="latin-1")
        found = iter(names)

        def name(match):
            n = next(found, None)
            return match.group(0) if n is None else f"PRODUCT('{n}','{n}'"

        # the products of the solids (named N.k), not that of their assembly (N)
        text = re.sub(r"PRODUCT\('Open CASCADE STEP translator [\d.]+ \d+\.\d+',\s*'[^']*'",
                      name, text)  # fmt: skip
        path.write_text(text, encoding="latin-1")
    return path


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    """A box, a cylinder and a plate with a hole, made by the OpenCascade kernel."""
    folder = tmp_path_factory.mktemp("cad")
    length, width, thickness, radius = PLATE

    def plate(occ):
        box = occ.addBox(0, 0, 0, length, width, thickness)
        hole = occ.addCylinder(length / 2, width / 2, -1, 0, 0, thickness + 2, radius)
        occ.cut([(3, box)], [(3, hole)])

    return {
        "box": _occ_step(folder / "box.step", lambda occ: occ.addBox(1, 2, 3, 10, 20, 30)),
        "cylinder": _occ_step(
            folder / "cylinder.step", lambda occ: occ.addCylinder(0, 0, 0, 0, 0, 12, 3)
        ),
        "plate": _occ_step(folder / "plate.step", plate),
        "folder": folder,
    }


def test_step_solids_at_their_exact_volumes_and_areas(parts):
    """The solids of STEP files read at the volumes and areas of the kernel, which are
    exact; the envelope closed, outward, of the box of the solid; the faces of the plate
    with a hole planes and one cylinder."""
    length, width, thickness, radius = PLATE
    exact = {
        "box": (10 * 20 * 30, 2 * (10 * 20 + 20 * 30 + 30 * 10), [[1, 2, 3], [11, 22, 33]]),
        "cylinder": (math.pi * 9 * 12, 2 * math.pi * 3 * (3 + 12), [[-3, -3, 0], [3, 3, 12]]),
        "plate": (length * width * thickness - math.pi * radius**2 * thickness,
                  2 * (length * width - math.pi * radius**2) + 2 * (length + width) * thickness
                  + 2 * math.pi * radius * thickness, [[0, 0, 0], [length, width, thickness]]),
    }  # fmt: skip
    for name, (volume, area, box) in exact.items():
        body = cad.read_cad(parts[name])
        assert body.unit == body.file_unit == "millimeter"
        assert body.volume == pytest.approx(volume, rel=1e-12)
        assert body.area == pytest.approx(area, rel=1e-12)
        assert np.allclose(body.bounds, box, atol=0.01 * np.ptp(box, axis=0).max())  # triangles
        from morphogen.mesh.distance import is_closed

        assert is_closed(body.surface)
        assert body.surface.volume() == pytest.approx(volume, rel=0.02)  # its triangles
        assert body.surface.area() == pytest.approx(area, rel=0.02)
    plate = cad.read_cad(parts["plate"])
    kinds = sorted(f.kind for f in plate.faces.values())
    assert kinds == ["Cylinder"] + ["Plane"] * 6
    hole = next(f for f in plate.faces.values() if f.kind == "Cylinder")
    assert hole.area == pytest.approx(2 * math.pi * radius * thickness, rel=1e-12)
    assert np.allclose(hole.normal, 0.0)  # a face all around: no mean direction
    top = next(f for f in plate.faces.values() if f.planar and f.centroid[2] > thickness - 1e-9)
    assert np.allclose(top.normal, [0, 0, 1])  # outward
    assert sorted(set(plate.face_ids.tolist())) == sorted(plate.faces)


def test_units_of_the_files(parts):
    """The unit that a file declares, kept or converted: a STEP file in metres, in inches
    (a unit based on the millimetre), an IGES file of trimmed surfaces sewn into its
    solid, a BREP file in the unit given; ``file_unit`` overrides a wrong declaration."""
    folder = parts["folder"]
    text = parts["box"].read_text(encoding="latin-1")
    meters = folder / "box_m.step"
    meters.write_text(text.replace("SI_UNIT(.MILLI.,.METRE.)", "SI_UNIT($,.METRE.)"),
                      encoding="latin-1")  # fmt: skip
    assert cad.step_length_unit(parts["box"]) == "millimeter"
    assert cad.step_length_unit(meters) == "meter"
    body = cad.read_cad(meters)
    assert body.unit == "meter" and body.volume == pytest.approx(6000.0, rel=1e-12)
    body = cad.read_cad(meters, unit="mm")
    assert body.file_unit == "meter" and body.volume == pytest.approx(6000.0 * 1e9, rel=1e-12)
    assert np.allclose(body.bounds, [[1000, 2000, 3000], [11000, 22000, 33000]])
    body = cad.read_cad(meters, unit="mm", file_unit="mm")  # the declaration overridden
    assert body.volume == pytest.approx(6000.0, rel=1e-12)
    inches = folder / "box_in.step"
    unit = "( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )"
    based = ("( CONVERSION_BASED_UNIT('INCH',#9001) LENGTH_UNIT() NAMED_UNIT(#9002) );\n"
             "#9001 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#9003);\n"
             "#9002 = DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n"
             f"#9003 = {unit}")  # fmt: skip
    inches.write_text(text.replace(unit, based, 1), encoding="latin-1")
    assert cad.step_length_unit(inches) == "inch"
    body = cad.read_cad(inches, unit="millimeter")
    assert body.volume == pytest.approx(6000.0 * 25.4**3, rel=1e-12)
    # IGES (trimmed surfaces, no solid: sewn) and BREP (no unit)
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("iges")
        gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 12, 3)
        gmsh.model.occ.addBox(10, 0, 0, 2, 3, 4)
        gmsh.model.occ.synchronize()
        gmsh.write(str(folder / "two.iges"))
        gmsh.write(str(folder / "two.brep"))
    finally:
        gmsh.finalize()
    assert cad.iges_length_unit(folder / "two.iges") == "millimeter"
    iges = cad.read_cad(folder / "two.iges")
    assert sorted(round(s.volume, 9) for s in iges.solids) == [24.0, round(math.pi * 108, 9)]
    brep = cad.read_cad(folder / "two.brep", file_unit="cm", unit="mm")
    assert brep.file_unit == "centimeter"
    assert brep.volume == pytest.approx((24.0 + math.pi * 108) * 1e3, rel=1e-12)
    with pytest.raises(ValueError, match="unit: one of"):
        cad.read_cad(folder / "two.brep", unit="furlong")


def test_the_cad_kernel_stays_in_millimetres(parts, tmp_path):
    """OpenCascade keeps the unit of its last file for the whole process: after a file read in
    metres, a box that gmsh alone writes has the size given, not a thousand times it."""
    assert cad.read_cad(parts["box"], unit="m").volume == pytest.approx(6000.0e-9, rel=1e-12)
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addBox(0, 0, 0, 1, 2, 3)
        gmsh.model.occ.synchronize()
        gmsh.write(str(tmp_path / "next.step"))
    finally:
        gmsh.finalize()
    assert cad.read_cad(tmp_path / "next.step", unit="mm").volume == pytest.approx(6.0, rel=1e-12)


def test_named_solids_share_their_contact_and_mesh_conformingly(parts):
    """Two boxes that touch, named in the STEP file: their names kept, their contact a face
    between them (not in the envelope), their tetrahedra conforming across it."""
    path = _occ_step(parts["folder"] / "stack.step",
                     lambda occ: (occ.addBox(0, 0, 0, 2, 1, 1), occ.addBox(2, 0, 0, 1, 1, 1)),
                     names=("left", "right"))  # fmt: skip
    body = cad.read_cad(path)
    assert [s.name for s in body.solids] == ["left", "right"]
    assert [s.volume for s in body.solids] == pytest.approx([2.0, 1.0], rel=1e-12)
    shared = set(body.solids[0].faces) & set(body.solids[1].faces)
    assert len(shared) == 1 and shared.isdisjoint(body.boundary_faces)
    assert body.area == pytest.approx(2 * (3 + 3 + 1), rel=1e-12)  # the union's boundary
    assert body.face_named("right") == sorted(set(body.solids[1].faces) - shared)
    mesh = cad.mesh_cad(body, size=0.4)
    assert sorted(np.unique(mesh.mesh.phase).tolist()) == [0, 1]
    volumes = np.abs(mesh.mesh.volumes())
    assert volumes[mesh.mesh.phase == 0].sum() == pytest.approx(2.0, rel=1e-12)
    assert volumes.sum() == pytest.approx(3.0, rel=1e-12)
    # conforming: no free face of an element on the contact (x = 2)
    on_contact = np.all(np.abs(mesh.mesh.nodes[mesh.faces[:, :3], 0] - 2.0) < 1e-12, axis=1)
    assert not on_contact.any()


def test_curved_elements_that_fold_are_made_straight(tmp_path, monkeypatch):
    """A thin tube in elements as long as its radius: the curved 10-node elements that fold
    are made straight, the others stay curved; an error of gmsh is raised."""
    tube = {"tube": {"radius": 1.0, "inner_radius": 0.97, "length": 2.0, "axis": "z"}}
    part = cad.shape_step(tmp_path / "tube.step", tube)
    mesh = cad.mesh_cad(part, size=1.0, order=2, curvature=0, optimize=False).mesh
    assert mesh.min_jacobian() > 0.0
    kept = np.abs(mesh.deviations()).max(axis=(1, 2)) > 1e-9
    assert 0.3 < kept.mean() < 1.0
    generate = gmsh.model.mesh.generate

    def failing(dim):
        generate(dim)
        if dim == 3:
            raise Exception("No elements in volume 1")

    monkeypatch.setattr(gmsh.model.mesh, "generate", failing)
    with pytest.raises(Exception, match="No elements"):
        cad.mesh_cad(part, size=1.0, order=2, curvature=0, optimize=False)


def test_a_mesh_that_loses_volume_where_its_elements_fold_is_told(tmp_path):
    """A ring of 2 pi^2 R r^2 in elements of three times its radius: their curved edges fold, gmsh
    cannot unfold them, and made straight they leave a fifth of it out; not with 12 elements along
    a turn."""
    ring = _occ_step(tmp_path / "ring.step", lambda occ: occ.addTorus(0, 0, 0, 8, 1))
    exact = 2 * np.pi**2 * 8
    with pytest.warns(UserWarning, match="% of the volume of the part") as told:
        mesh = cad.mesh_cad(ring, size=3.0, order=2, curvature=0, unit="millimeter").mesh
    share = mesh.volumes().sum() / exact
    assert share < 0.9 and f"the mesh has {100 * share:.3g} %" in str(told[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh = cad.mesh_cad(ring, size=3.0, order=2, unit="millimeter").mesh
    assert mesh.volumes().sum() == pytest.approx(exact, rel=1e-3)


def test_meshes_of_order_one_and_two_with_their_faces(parts):
    """The plate with a hole meshed by 4-node and 10-node tetrahedra: the curved 10-node
    elements fill its volume to 1e-5 (the hole as a polygon below it with 4 nodes); every
    boundary face of an element labelled by its CAD face, the faces of each CAD face
    covering its exact area."""
    body = cad.read_cad(parts["plate"])
    exact = body.volume
    linear = cad.mesh_cad(body, size=4.0)
    quadratic = cad.mesh_cad(body, size=4.0, order=2)
    assert linear.order == 1 and quadratic.order == 2
    assert np.abs(linear.mesh.volumes()).sum() > exact  # the polygonal hole: less void
    assert np.abs(quadratic.mesh.volumes()).sum() == pytest.approx(exact, rel=1e-5)
    assert quadratic.mesh.min_jacobian() > 0.0 and quadratic.mesh.quality().min() > 0.1
    from morphogen.structures.problem import face_integrals

    for mesh in (linear, quadratic):
        assert sorted(np.unique(mesh.face_ids).tolist()) == sorted(body.faces)
        _, areas = face_integrals(mesh.mesh.nodes, mesh.faces)
        area = np.linalg.norm(areas, axis=2).sum(axis=1)
        for k, face in body.faces.items():
            got = area[mesh.face_ids == k].sum()
            # the four sides, planes of straight edges, exactly; the faces of the hole and
            # those it cuts by the arcs of the elements (parabolas, or chords)
            sides = face.planar and abs(face.normal[2]) < 1e-9
            rel = 1e-12 if sides else (1e-4 if mesh.order == 2 else 0.03)
            assert got == pytest.approx(face.area, rel=rel), (mesh.order, face.kind)
        # outward: the vector areas of a closed boundary sum to zero, and their first
        # moment is the volume (the divergence theorem)
        assert np.abs(areas.sum(axis=(0, 1))).max() < 1e-9 * body.area
        centres = mesh.mesh.nodes[mesh.faces[:, :3]].mean(axis=1)
        flux = np.einsum("kd,kd->", centres, areas.sum(axis=1)) / 3.0
        assert flux == pytest.approx(np.abs(mesh.mesh.volumes()).sum(), rel=0.02)
    with pytest.raises(ValueError, match="order"):
        cad.mesh_cad(body, order=3)


def _box_surface(lower, upper, inward=False) -> SurfaceMesh:
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    corners = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    v = lo + corners * (hi - lo)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])  # fmt: skip
    return SurfaceMesh(v, f[:, ::-1] if inward else f)


def test_triangle_meshes_and_their_faces(tmp_path):
    """An STL box: its faces found by the dihedral angle (pieces of its six planes, split
    where their parametrization asks), its volume that of its triangles; a box with a
    cavity (two shells, the inner one written outwards as well): one solid, the cavity left
    out of its volume and of its tetrahedra; the same in a 3MF package, in centimetres."""
    write_stl(tmp_path / "box.stl", _box_surface([0, 0, 0], [4, 2, 1]))
    body = cad.read_cad(tmp_path / "box.stl")
    assert body.kind == "mesh" and body.volume == pytest.approx(8.0, rel=1e-12)
    normals = np.array([f.normal for f in body.faces.values()])
    assert np.allclose(np.abs(normals).max(axis=1), 1.0)  # each face in a plane of the box
    assert len({tuple(n) for n in np.round(normals).tolist()}) == 6
    assert body.area == pytest.approx(28.0, rel=1e-12)
    assert all(f.kind == "Discrete" for f in body.faces.values())
    outer, inner = _box_surface([0, 0, 0], [4, 4, 4]), _box_surface([1, 1, 1], [3, 3, 2])
    v = np.concatenate([outer.vertices, inner.vertices])
    f = np.concatenate([outer.faces, inner.faces + 8])
    write_stl(tmp_path / "hollow.stl", SurfaceMesh(v, f))
    hollow = cad.read_cad(tmp_path / "hollow.stl")
    assert len(hollow.solids) == 1 and hollow.volume == pytest.approx(64.0 - 4.0, rel=1e-12)
    assert hollow.surface.volume() == pytest.approx(60.0, rel=1e-12)  # the cavity inward
    mesh = cad.mesh_cad(hollow)  # its triangles kept
    assert np.abs(mesh.mesh.volumes()).sum() == pytest.approx(60.0, rel=1e-12)
    write_3mf(tmp_path / "hollow.3mf", [("outer", outer), ("inner", inner)], unit="centimeter")
    package = cad.read_cad(tmp_path / "hollow.3mf", file_unit="cm", unit="mm")
    assert package.volume == pytest.approx(60.0e3, rel=1e-12)
    open_box = SurfaceMesh(outer.vertices, outer.faces[:-1])
    write_stl(tmp_path / "open.stl", open_box)
    with pytest.raises(ValueError, match="not closed"):
        cad.read_cad(tmp_path / "open.stl")


@pytest.mark.parametrize("x, y", [(1.7, 2.1), (2.0, 2.0)])
def test_a_cavity_that_touches_the_outside_of_its_solid_at_one_point(x, y):
    """An octahedron whose first corner is in the top of a box, within one of its triangles or on
    the edge of both: a cavity all the same, its triangles inward."""
    outer = _box_surface([0, 0, 0], [4, 4, 4])
    corners = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3],
                      [5, 1, 4]])  # fmt: skip
    vertices = np.concatenate([outer.vertices, corners + np.array([x, y, 3.0])])
    triangles = np.concatenate([outer.faces, faces + 8])
    turned, _, depth, parent = cad._outwards(vertices, triangles, np.arange(len(triangles)))
    assert depth.tolist() == [0, 1] and parent == {1: 0}
    assert SurfaceMesh(vertices, turned).volume() == pytest.approx(64 - 4 / 3, rel=1e-12)


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("boxes, depths", [
    # a hollow box, its cavity, and two ribs from wall to wall of it
    ([([0, 0, 0], [60, 40, 20]), ([3, 3, 3], [57, 37, 17]), ([20, 3, 3], [22, 37, 17]),
      ([40, 3, 3], [42, 37, 17])], [0, 1, 2, 2]),
    # a plate and six blocks on it
    ([([0, 0, 0], [100, 60, 8])]
     + [([10 + 30 * i, 8 + 26 * j, 8], [25 + 30 * i, 24 + 26 * j, 30]) for i in range(3)
        for j in range(2)], [0] * 7),
], ids=["ribs", "blocks"])  # fmt: skip
def test_bodies_of_a_mesh_file_that_touch_are_solids(boxes, depths, order):
    """Turned, in the 4-byte numbers of an STL file: all the corners of the ribs, and four of each
    block, are on another body, a hair inside it or outside."""
    surfaces = [_box_surface(*box) for box in boxes]
    vertices = np.concatenate([s.vertices for s in surfaces])
    axis, angle = np.array([1, 2, 3]) / np.sqrt(14), np.radians(37)
    vertices = (vertices * np.cos(angle) + np.cross(axis, vertices) * np.sin(angle)
                + np.outer(vertices @ axis, axis) * (1 - np.cos(angle)))  # fmt: skip
    vertices = vertices.astype(np.float32).astype(float)
    triangles = np.concatenate([s.faces[::order] + 8 * k for k, s in enumerate(surfaces)])
    turned, _, depth, _ = cad._outwards(vertices, triangles, np.arange(len(triangles)))
    assert depth.tolist() == depths
    volumes = [np.prod(np.subtract(high, low)) * (-1) ** d
               for (low, high), d in zip(boxes, depths, strict=True)]  # fmt: skip
    assert SurfaceMesh(vertices, turned).volume() == pytest.approx(sum(volumes), rel=1e-5)


def _turned_surface(profile, sides, closed=False) -> SurfaceMesh:
    """The body that a profile (the radius and the height of its corners) draws around the third
    axis, in a number of sides: from the axis to the axis, or closed on itself around a bore."""
    profile, n = np.asarray(profile, float), len(profile)
    angle = 2 * np.pi * np.arange(sides) / sides
    x, y = (profile[:, :1] * f(angle) for f in (np.cos, np.sin))
    vertices = np.stack([x, y, np.broadcast_to(profile[:, 1:], x.shape)], axis=-1).reshape(-1, 3)
    i, k = np.meshgrid(np.arange(n if closed else n - 1), np.arange(sides), indexing="ij")
    a, b, c, d = ((i + di) % n * sides + (k + dk) % sides for di, dk in
                  ((0, 0), (0, 1), (1, 1), (1, 0)))  # fmt: skip
    if not closed:  # one corner at each end
        a, b = (np.where(i == 0, 0, v) for v in (a, b))
        c, d = (np.where(i == n - 2, (n - 1) * sides, v) for v in (c, d))
    faces = np.concatenate([np.stack([a, b, c], axis=-1), np.stack([a, c, d], axis=-1)])
    faces = faces.reshape(-1, 3)
    return SurfaceMesh(vertices, faces[(np.diff(np.sort(faces, axis=1)) > 0).all(axis=1)])


def _ball(radius, rings) -> list:
    angle = np.pi * np.arange(rings + 1) / rings
    return np.stack([radius * np.sin(angle), -radius * np.cos(angle)], axis=1).round(12).tolist()


#: A washer with a bore of 10 mm, a spool with two flanges of 4 mm, and a cylinder
WASHER = [(5, 0), (20, 0), (20, 8), (5, 8)]
SPOOL = [(5, 0), (20, 0), (20, 4), (8, 4), (8, 16), (20, 16), (20, 20), (5, 20)]
CYLINDER = [(0, -20), (20, -20), (20, 20), (0, 20)]


@pytest.mark.parametrize("origin", [0.0, 1e6], ids=["here", "far"])
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("bodies, depths", [
    # a pin of 9.99 mm in the bore
    ([(WASHER, 36, True), ([(0, 1), (4.995, 1), (4.995, 7), (0, 7)], 72, False)], [0, 0]),
    # a ring, three quarters of it sunk in a flange
    ([(SPOOL, 36, True), ([(10, 1), (16, 1), (16, 5), (10, 5)], 24, True)], [0, 0]),
    # a ball in its cavity, with more sides than it and with fewer
    ([(CYLINDER, 24, False), (_ball(5, 12), 24, False), (_ball(4.99, 25), 50, False)], [0, 1, 2]),
    ([(CYLINDER, 24, False), (_ball(5, 25), 50, False), (_ball(4.99, 12), 24, False)], [0, 1, 2]),
    # a hollow ball with a wall of 0.01 mm
    ([(_ball(10, 12), 24, False), (_ball(9.99, 25), 50, False)], [0, 1]),
], ids=["pin", "sunk", "ball", "rough ball", "hollow"])  # fmt: skip
def test_round_bodies_of_a_mesh_file_that_hold_one_another(bodies, depths, order, origin):
    """Their facets cross where their numbers of sides differ: some corners of a pin, a ball or a
    cavity are on the wrong side of the surface around it, and the ball may hold more than its
    cavity. Their cavities are written outwards like the rest, then inwards."""
    surfaces = [_turned_surface(*body) for body in bodies]
    first = np.cumsum([0, *(len(s.vertices) for s in surfaces)])
    vertices = np.concatenate([s.vertices for s in surfaces])
    triangles = [s.faces[::order, :: order if d % 2 else 1] + k
                 for s, k, d in zip(surfaces, first, depths, strict=False)]  # fmt: skip
    triangles = np.concatenate(triangles)
    turned, _, depth, _ = cad._outwards(vertices + origin, triangles, np.arange(len(triangles)))
    assert depth.tolist() == depths
    volumes = [abs(s.volume()) * (-1) ** d for s, d in zip(surfaces, depths, strict=True)]
    assert SurfaceMesh(vertices, turned).volume() == pytest.approx(sum(volumes), rel=1e-9)


def _moved(surface, by) -> SurfaceMesh:
    return SurfaceMesh(surface.vertices + np.asarray(by, float), surface.faces)


def _can(radius, low, high, sides) -> SurfaceMesh:
    return _turned_surface([(0, low), (radius, low), (radius, high), (0, high)], sides)


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("surfaces, depths, parents", [
    # four pillars in a closed box, sunk in its walls by 1 mm of 3
    ([_box_surface([0, 0, 0], [60, 40, 20]), _box_surface([3, 3, 3], [57, 37, 17]),
      *(_box_surface([x, y, 2], [x + 4, y + 4, 18]) for x in (14, 42) for y in (9, 27))],
     [0, 1, 2, 2, 2, 2], {1: 0}),
    # a closed housing and a closed tube through it: the bore of the tube is its own
    ([_can(20, 0, 30, 36), _can(17, 3, 27, 36), _can(4, -1, 31, 24), _can(3, 0, 30, 24)],
     [0, 1, 2, 3], {1: 0, 3: 2}),
    # a rotor whose shaft goes through the walls of its housing
    ([_can(20, 0, 30, 36), _can(17, 3, 27, 36), _turned_surface(
        [(0, -1), (4, -1), (4, 5), (15, 5), (15, 25), (4, 25), (4, 31), (0, 31)], 24)],
     [0, 1, 2], {1: 0}),
    # balls on the wall of a round vessel, two of them on the middle of its flat sides
    ([_can(20, 0, 30, 18), _can(18, 2, 28, 18),
      *(_moved(_turned_surface(_ball(1, 8), 16), [17 * np.cos(a), 17 * np.sin(a), 15])
        for a in np.radians([0, 50, 90, 130, 270]))], [0, 1, 2, 2, 2, 2, 2], {1: 0}),
    # a shim of 0.02 mm on a rod, drawn with half its sides: most of it is in the rod
    ([_can(10, 0, 20, 48), _turned_surface([(10, 4), (10.02, 4), (10.02, 16), (10, 16)], 24, True)],
     [0, 0], {}),
    # balls in one another, the first cavity the coarsest: it is smaller than the two after it
    ([_turned_surface(_ball(r, n // 2), n) for r, n in
      ((20, 48), (19.886, 12), (19.562, 20), (19.411, 48), (19.223, 36), (18.75, 12))],
     [0, 1, 2, 3, 4, 5], {1: 0, 3: 2, 5: 4}),
], ids=["pillars", "tube", "rotor", "balls", "shim", "nest"])  # fmt: skip
def test_bodies_of_a_mesh_file_that_go_through_walls(surfaces, depths, parents, order):
    """Without a hole drawn for them: a body in a hollow is no cavity of its walls, be its ends in
    them or through them, and each cavity belongs to the body around it. The cavities are written
    inwards, as in most files."""
    first = np.cumsum([0, *(len(s.vertices) for s in surfaces)])
    vertices = np.concatenate([s.vertices for s in surfaces])
    triangles = [s.faces[::order, :: -1 if d % 2 else 1] + k
                 for s, k, d in zip(surfaces, first, depths, strict=False)]  # fmt: skip
    triangles = np.concatenate(triangles)
    turned, _, depth, parent = cad._outwards(vertices, triangles, np.arange(len(triangles)))
    assert depth.tolist() == depths and parent == parents
    volumes = [abs(s.volume()) * (-1) ** d for s, d in zip(surfaces, depths, strict=True)]
    assert SurfaceMesh(vertices, turned).volume() == pytest.approx(sum(volumes), rel=1e-9)


def test_bodies_that_cross_are_refused():
    """A box inside three others that cross one another: is it a cavity, and of which?"""
    boxes = [([0, 0, 0], [12, 12, 12]), ([-1, 2, 2], [11, 11, 11]), ([3, -1, 3], [10, 13, 10]),
             ([4, 4, 4], [9, 9, 9])]  # fmt: skip
    surfaces = [_box_surface(*box) for box in boxes]
    vertices = np.concatenate([s.vertices for s in surfaces])
    triangles = np.concatenate([s.faces + 8 * k for k, s in enumerate(surfaces)])
    with pytest.raises(ValueError, match="cross each other"):
        cad._outwards(vertices, triangles, np.arange(len(triangles)))


class _CatiaDocument:
    def __init__(self, app, path):
        self.app, self.path = app, path

    def ExportData(self, target, kind):
        self.app.calls.append(("ExportData", target, kind))
        shutil.copy(self.app.step, target)

    def Close(self):
        self.app.calls.append(("Close",))


class _CatiaDocuments:
    def __init__(self, app):
        self.app = app

    def Open(self, path):
        self.app.calls.append(("Open", path))
        return _CatiaDocument(self.app, path)


class _Catia:
    """The automation object of CATIA V5, as far as morphoGen uses it."""

    def __init__(self, step):
        self.step, self.calls = step, []
        self.Documents = _CatiaDocuments(self)
        self.DisplayFileAlerts = True


class _SolidWorksModel:
    def __init__(self, app, path):
        self.app, self.path = app, path

    def SaveAs3(self, target, version, options):
        self.app.calls.append(("SaveAs3", target, version, options))
        shutil.copy(self.app.step, target)
        return 0

    def GetTitle(self):
        return "bracket"


class _SolidWorks:
    def __init__(self, step):
        self.step, self.calls, self.Visible = step, [], True

    def OpenDoc(self, path, kind):
        self.calls.append(("OpenDoc", path, kind))
        return _SolidWorksModel(self, path)

    def CloseDoc(self, title):
        self.calls.append(("CloseDoc", title))


def test_proprietary_formats_converted_by_their_programs(parts, tmp_path, monkeypatch):
    """A CATPart and an sldprt exported as STEP by their programs (fake automation objects
    standing for CATIA V5 and SolidWorks), then read; the other proprietary formats, an
    absent program, another system or a missing pywin32 refused with what to do."""
    catpart = tmp_path / "bracket.CATPart"
    catpart.write_bytes(b"not a CATIA file")
    asked = []

    def dispatch(progid):
        asked.append(progid)
        return {"CATIA.Application": catia, "SldWorks.Application": works}[progid]

    catia, works = _Catia(parts["plate"]), _SolidWorks(parts["plate"])
    target = cad.convert_to_step(catpart, tmp_path / "out" / "bracket.step", dispatch=dispatch)
    assert target.read_text(encoding="latin-1") == parts["plate"].read_text(encoding="latin-1")
    assert asked == ["CATIA.Application"] and catia.DisplayFileAlerts is False
    assert [c[0] for c in catia.calls] == ["Open", "ExportData", "Close"]
    assert catia.calls[1][2] == "stp" and catia.calls[1][1].endswith("bracket.stp")
    body = cad.read_cad(catpart, dispatch=dispatch)
    assert body.source == catpart and body.path.suffix == ".step"
    assert body.volume == pytest.approx(cad.read_cad(parts["plate"]).volume, rel=1e-12)
    sldprt = tmp_path / "bracket.SLDPRT"
    sldprt.write_bytes(b"not a SolidWorks file")
    out = cad.convert_to_step(sldprt, dispatch=dispatch)
    assert out == sldprt.with_suffix(".step") and out.is_file()
    assert [c[0] for c in works.calls] == ["OpenDoc", "SaveAs3", "CloseDoc"]
    assert works.calls[0][2] == 1 and works.calls[2][1] == "bracket"  # a part, closed
    for suffix, program in ((".prt", "NX or PTC Creo"), (".x_t", "Parasolid"),
                            (".ipt", "Inventor")):  # fmt: skip
        other = tmp_path / f"part{suffix}"
        other.write_bytes(b"x")
        with pytest.raises(ValueError, match=rf"{program}.*export the part"):
            cad.read_cad(other)

    def absent(progid):
        raise OSError("Invalid class string")

    with pytest.raises(RuntimeError, match=r"does not answer.*STEP"):
        cad.convert_to_step(catpart, dispatch=absent)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(RuntimeError, match=r"on Windows.*STEP"):
        cad.convert_to_step(catpart)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "win32com", None)
    monkeypatch.setitem(sys.modules, "win32com.client", None)
    with pytest.raises(ImportError, match="pywin32"):
        cad.convert_to_step(catpart)


def test_cad_commands(parts, tmp_path, capsys):
    """``morphogen cad info`` (text and JSON) and ``morphogen cad mesh``."""
    assert cli.main(["cad", "info", str(parts["plate"]), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["volume"] == pytest.approx(cad.read_cad(parts["plate"]).volume)
    assert len(out["faces"]) == 7 and out["unit"] == "millimeter"
    assert cli.main(["cad", "info", str(parts["cylinder"]), "--unit", "cm"]) == 0
    assert "Cylinder" in capsys.readouterr().out
    target = tmp_path / "plate.vtu"
    assert cli.main(["cad", "mesh", str(parts["plate"]), "--size", "8", "-o", str(target)]) == 0
    from morphogen.io.vtk import read_vtu

    assert read_vtu(target)["cells"].shape[1] == 4
    assert cli.main(["cad", "convert", str(parts["plate"])]) == 2  # not a proprietary file
