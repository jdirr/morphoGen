"""3MF packages (morphogen.io.printing): a closed box, the struts of a lattice as a beam
lattice (clipped by the box of their domain; balls at the nodes larger than the struts;
tapered beams), slices of two squares and a small toolpath, each written, read back within
the precision written and checked; packages broken on purpose (a missing relationship
target, triangles wound inward, a part UUID that is no build item, a polygon wound the
wrong way) found by the checks; lib3mf, when installed, reads the packages."""

import zipfile

import numpy as np
import pytest

import morphogen as mg
from morphogen.io.printing import LAYER_REL, MODEL_TYPE, check_3mf, read_3mf, write_3mf
from morphogen.mesh.surface import SurfaceMesh
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments, Spheres
from morphogen.printing.toolpaths import Toolpath, ToolpathLayer

#: The triangles of a box (corners x fastest, bottom face first), outward.
BOX = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6],
                [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])  # fmt: skip


def box_mesh(lower=(0.0, 0.0, 0.0), upper=(2.0, 1.5, 1.0)) -> SurfaceMesh:
    (a, b, c), (d, e, f) = lower, upper
    corners = [[a, b, c], [d, b, c], [d, e, c], [a, e, c], [a, b, f], [d, b, f], [d, e, f],
               [a, e, f]]  # fmt: skip
    return SurfaceMesh(np.array(corners, dtype=float), BOX.copy())


def square(x0: float, y0: float, side: float) -> np.ndarray:
    """A square, counter-clockwise."""
    return np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]])


def small_toolpath() -> Toolpath:
    """Two layers of 30 µm: a contour and three hatches, then a contour and an open
    polyline (lengths in mm)."""
    hatches = np.array(
        [[[0.1, 0.1], [1.9, 0.1]], [[1.9, 0.2], [0.1, 0.2]], [[0.1, 0.3], [1.9, 0.3]]]
    )
    first = ToolpathLayer(ztop=0.03, contours=[square(0.04, 0.04, 1.42)], hatches=hatches)
    second = ToolpathLayer(
        ztop=0.06,
        contours=[square(0.04, 0.04, 1.42)],
        polylines=[np.array([[0.2, 0.2], [1.2, 0.2], [1.2, 0.7]])],
        polyline_profile="contour",
    )
    profiles = {
        "contour": {"laserpower": 150, "laserspeed": 800, "spotradius": 0.04},
        "hatch": {"laserpower": 200, "laserspeed": 1000, "jumpspeed": 5000},
    }
    return Toolpath(unit="mm", layer=0.03, layers=[first, second], profiles=profiles)


def rewrite(src, dst, change):
    """A copy of a package in which ``change(name, data)`` replaces each part (None drops
    it)."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = change(info.filename, zin.read(info.filename))
            if data is not None:
                zout.writestr(info.filename, data)
    return dst


# -- core ------------------------------------------------------------------------------------


def test_closed_mesh_round_trip(tmp_path):
    mesh = box_mesh()
    path = write_3mf(
        tmp_path / "box.3mf",
        bodies=mesh,
        title="a box",
        seed=1,
        metadata={"Designer": "morphoGen tests"},
    )
    assert check_3mf(path) == []
    data = read_3mf(path)
    assert data["unit"] == "millimeter" and data["required"] == []
    assert (
        data["metadata"]["Title"] == "a box" and data["metadata"]["Designer"] == "morphoGen tests"
    )
    assert data["metadata"]["Application"].startswith("morphoGen")
    (m,) = data["meshes"]
    np.testing.assert_allclose(m["vertices"], mesh.vertices, rtol=1e-9)
    np.testing.assert_array_equal(m["triangles"], mesh.faces)
    (item,) = data["build"]["items"]
    assert item["objectid"] == m["object"] and len(item["uuid"]) == 36
    np.testing.assert_array_equal(item["transform"], np.vstack([np.eye(3), np.zeros(3)]))
    assert data["parts"]["/3D/3dmodel.model"] == MODEL_TYPE
    assert data["relationships"]["/"][0]["target"] == "/3D/3dmodel.model"
    # the same seed, the same UUIDs
    again = read_3mf(write_3mf(tmp_path / "again.3mf", bodies=mesh, seed=1))
    assert again["build"]["items"][0]["uuid"] == item["uuid"]


def test_mesh_vertices_merged_and_units(tmp_path):
    """The triangles of an STL (each with its own vertices) become an indexed mesh; the
    coordinates are those of the unit given."""
    box = box_mesh()
    soup = SurfaceMesh(box.vertices[box.faces].reshape(-1, 3), np.arange(36).reshape(12, 3))
    path = write_3mf(tmp_path / "soup.3mf", bodies=soup, unit="um")
    assert check_3mf(path) == []
    data = read_3mf(path)
    assert data["unit"] == "micron"
    assert data["meshes"][0]["vertices"].shape == (8, 3)
    with pytest.raises(ValueError, match="at least 4 triangles"):
        write_3mf(tmp_path / "flat.3mf", bodies=SurfaceMesh(box.vertices, box.faces[:3]))
    with pytest.raises(ValueError, match="3MF knows"):
        write_3mf(tmp_path / "nm.3mf", bodies=box, unit="nm")
    with pytest.raises(ValueError, match="nothing to write"):
        write_3mf(tmp_path / "empty.3mf")
    with pytest.raises(ValueError, match="metadata"):
        write_3mf(tmp_path / "meta.3mf", bodies=box, metadata={"Colour": "red"})
    with pytest.raises(ValueError, match="non-finite"):
        write_3mf(tmp_path / "nan.3mf", bodies=SurfaceMesh(box.vertices * np.nan, box.faces))


# -- beam lattices ----------------------------------------------------------------------------


def test_strut_lattice_as_beam_lattice(tmp_path):
    lattice = mg.models.StrutLattice(cell="cubic", cell_size=2.0, strut_radius=0.2).generate(
        mg.Domain(size=4.0, periodic=False, unit="mm")
    )
    path = write_3mf(tmp_path / "lattice.3mf", beams=lattice, seed=2)
    assert check_3mf(path) == []
    data = read_3mf(path)
    assert data["required"] == ["b"]
    (lat,) = data["lattices"]
    seg = lattice.segments
    # each strut once, between shared vertices: the nodes of the cells and the ends of the
    # struts that leave the box
    ends = np.unique(np.round(np.concatenate([seg.start, seg.end]), 9), axis=0)
    assert lat["vertices"].shape == ends.shape and lat["beams"].shape == (len(seg), 2)
    written = {tuple(sorted(map(tuple, np.round(lat["vertices"][b], 9)))) for b in lat["beams"]}
    struts = {
        tuple(sorted([tuple(np.round(a, 9)), tuple(np.round(b, 9))]))
        for a, b in zip(seg.start, seg.end, strict=True)
    }
    assert written == struts
    np.testing.assert_allclose(lat["radii"], 0.2)
    assert set(lat["caps"].ravel()) == {"sphere"} and lat["balls"] == {}
    lengths = np.linalg.norm(np.diff(lat["vertices"][lat["beams"]], axis=1)[:, 0], axis=1)
    assert 0 < lat["minlength"] <= lengths.min()
    # struts leave the box: clipped by it, an object that no build item prints
    clip = lat["clipping"]
    assert clip["mode"] == "inside"
    (box,) = [m for m in data["meshes"] if m["object"] == clip["mesh"]]
    np.testing.assert_allclose(box["vertices"].min(axis=0), 0.0)
    np.testing.assert_allclose(box["vertices"].max(axis=0), 4.0)
    assert [i["objectid"] for i in data["build"]["items"]] == [lat["object"]]


def test_balls_tapered_beams_and_periodic_cells(tmp_path):
    domain = mg.Domain(size=2.0, periodic=False, unit="mm")
    start = np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5], [1.5, 1.5, 0.5], [0.5, 0.5, 0.5]])
    end = np.array([[1.5, 0.5, 0.5], [1.5, 1.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 1.5]])
    nodes = Spheres(
        np.array([[0.5, 0.5, 0.5], [1.5, 1.5, 0.5], [1.5, 0.5, 0.5]]), np.array([0.25, 0.25, 0.05])
    )
    union = PrimitiveUnion(
        domain, spheres=nodes, segments=Segments(start, end, [0.1, 0.1, 0.12, 0.1])
    )
    data = read_3mf(write_3mf(tmp_path / "balls.3mf", beams=union))
    (lat,) = data["lattices"]
    assert data["required"] == ["b", "b2"] and lat["ballmode"] == "mixed"
    # the two large nodes are balls; the small one lies inside the round caps
    balls = {tuple(lat["vertices"][v]): r for v, r in lat["balls"].items()}
    assert balls == {(0.5, 0.5, 0.5): 0.25, (1.5, 1.5, 0.5): 0.25}
    assert lat["clipping"] is None  # every strut inside the box
    np.testing.assert_allclose(np.sort(lat["radii"][:, 0]), [0.1, 0.1, 0.1, 0.12])
    # a mapping: tapered beams with flat ends
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1.0]])
    beams = {
        "vertices": vertices,
        "beams": [[0, 1], [1, 2], [2, 3]],
        "radii": [[0.1, 0.05], [0.05, 0.05], [0.08, 0.08]],
        "cap": "butt",
        "balls": {1: 0.2},
    }
    path = write_3mf(tmp_path / "tapered.3mf", beams=beams)
    assert check_3mf(path) == []
    (lat,) = read_3mf(path)["lattices"]
    np.testing.assert_allclose(lat["radii"], beams["radii"])
    assert set(lat["caps"].ravel()) == {"butt"} and lat["balls"] == {1: 0.2}
    with pytest.raises(ValueError, match="ends no beam"):
        write_3mf(tmp_path / "x.3mf", beams={**beams, "balls": {0: 0.1, 5: 0.1}})
    # a periodic cell: its struts with their periodic images, clipped by the cell
    cell = mg.models.StrutLattice(cell="bcc", cell_size=2.0, strut_radius=0.15).generate(
        mg.Domain(size=2.0, periodic=True, unit="mm")
    )
    path = write_3mf(tmp_path / "cell.3mf", beams=cell)
    assert check_3mf(path) == []
    (lat,) = read_3mf(path)["lattices"]
    assert lat["clipping"]["mode"] == "inside" and len(lat["beams"]) > len(cell.segments)
    stray = PrimitiveUnion(
        domain,
        spheres=Spheres([[1.0, 1.9, 1.9]], [0.3]),
        segments=Segments(start, end, 0.1 * np.ones(4)),
    )
    with pytest.raises(ValueError, match="away from the ends"):
        write_3mf(tmp_path / "stray.3mf", beams=stray)


# -- slices ------------------------------------------------------------------------------------


def test_slices_of_two_squares(tmp_path):
    slices = [
        (0.1, [square(0, 0, 1), square(2, 0, 1)]),
        (0.2, [square(0, 0, 1), square(2, 0, 1.5)]),
    ]
    path = write_3mf(tmp_path / "slices.3mf", slices=slices)
    assert check_3mf(path) == []
    data = read_3mf(path)
    assert data["required"] == ["s"]  # the mesh is the box of the slices, lowres
    (stack,) = data["slicestacks"]
    np.testing.assert_allclose(stack["ztops"], [0.1, 0.2])
    assert stack["zbottom"] == 0.0
    for (_, polygons), read in zip(slices, stack["polygons"], strict=True):
        assert len(read) == 2
        for a, b in zip(polygons, read, strict=True):
            np.testing.assert_allclose(b, a)
    (box,) = data["meshes"]
    assert stack["object"] == box["object"]
    np.testing.assert_allclose(box["vertices"].min(axis=0), [0, 0, 0])
    np.testing.assert_allclose(box["vertices"].max(axis=0), [3.5, 1.5, 0.2])
    # on the object of a mesh: full resolution, the extension only recommended
    data = read_3mf(
        write_3mf(
            tmp_path / "both.3mf",
            bodies=box_mesh((0, 0, 0), (3.5, 1.5, 0.2)),
            slices={"zbottom": 0.0, "slices": slices},
        )
    )
    assert (
        data["required"] == [] and data["slicestacks"][0]["object"] == data["meshes"][0]["object"]
    )
    # a square with a square hole (clockwise) is fine; an outer contour wound clockwise is not
    ring = [(0.1, [square(0, 0, 3), square(1, 1, 1)[::-1]])]
    assert check_3mf(write_3mf(tmp_path / "ring.3mf", slices=ring)) == []
    wrong = check_3mf(write_3mf(tmp_path / "wrong.3mf", slices=[(0.1, [square(0, 0, 1)[::-1]])]))
    assert len(wrong) == 1 and "wound the wrong way" in wrong[0]
    with pytest.raises(ValueError, match="ztop"):
        write_3mf(tmp_path / "down.3mf", slices=[(0.2, [square(0, 0, 1)]), (0.1, [])])


# -- toolpaths ---------------------------------------------------------------------------------


def test_toolpath_package(tmp_path):
    tp = small_toolpath()
    mesh = box_mesh((0, 0, 0), (2.0, 1.5, 0.06))
    path = write_3mf(tmp_path / "part.3mf", bodies=mesh, toolpath=tp, seed=3)
    assert check_3mf(path) == []
    data = read_3mf(path)
    assert data["required"] == ["p", "tp"]
    read = data["toolpath"]
    unit = read["unitfactor"]
    assert unit == pytest.approx(1e-4)  # a hundredth of the 30 µm layer, rounded down
    assert read["profiles"]["contour"]["laserpower"] == 150.0
    assert read["profiles"]["hatch"]["jumpspeed"] == 5000.0
    assert [lay["ztop"] for lay in read["layers"]] == pytest.approx([0.03, 0.06])
    (item,) = data["build"]["items"]
    first, second = read["layers"]
    assert [(s["type"], s["profile"]) for s in first["segments"]] == [
        ("loop", "contour"),
        ("hatch", "hatch"),
    ]
    assert all(s["part"] == item["uuid"] for lay in read["layers"] for s in lay["segments"])
    np.testing.assert_allclose(
        first["segments"][0]["points"], tp.layers[0].contours[0], atol=unit / 2
    )
    np.testing.assert_allclose(first["segments"][1]["points"], tp.layers[0].hatches, atol=unit / 2)
    assert second["segments"][1]["type"] == "polyline"
    np.testing.assert_allclose(
        second["segments"][1]["points"], tp.layers[1].polylines[0], atol=unit / 2
    )
    parts = data["parts"]
    assert parts["/Toolpath/Layers/layer00001.xml"] == "application/xml"
    rels = data["relationships"]["/3D/3dmodel.model"]
    assert [r["type"] for r in rels] == [LAYER_REL, LAYER_REL]
    # without a mesh: the box of the toolpath, its contours as slices
    data = read_3mf(write_3mf(tmp_path / "alone.3mf", toolpath=tp))
    assert data["required"] == ["p", "s", "tp"]
    assert len(data["slicestacks"][0]["polygons"]) == 2
    with pytest.raises(ValueError, match="32-bit"):
        far = small_toolpath()
        far.layers[0].contours[0] = far.layers[0].contours[0] + 1e6
        write_3mf(tmp_path / "far.3mf", toolpath=far)
    with pytest.raises(ValueError, match="profile"):
        bad = small_toolpath()
        bad.layers[0].hatch_profile = "fill"
        write_3mf(tmp_path / "bad.3mf", toolpath=bad)
    with pytest.raises(ValueError, match="unknown parameter"):
        bad = small_toolpath()
        bad.profiles["hatch"]["power"] = 100
        write_3mf(tmp_path / "bad.3mf", toolpath=bad)


# -- broken packages ---------------------------------------------------------------------------


def test_broken_packages_found(tmp_path):
    good = write_3mf(
        tmp_path / "good.3mf",
        bodies=box_mesh((0, 0, 0), (2.0, 1.5, 0.06)),
        toolpath=small_toolpath(),
        seed=4,
    )
    assert check_3mf(good) == []
    # a layer part missing: the target of its relationship
    gone = rewrite(
        good,
        tmp_path / "gone.3mf",
        lambda name, data: None if name.endswith("layer00002.xml") else data,
    )
    problems = check_3mf(gone)
    assert any("target /Toolpath/Layers/layer00002.xml does not exist" in p for p in problems)
    # triangles wound inward
    box = box_mesh()
    inward = write_3mf(tmp_path / "inward.3mf", SurfaceMesh(box.vertices, box.faces[:, ::-1]))
    (problem,) = check_3mf(inward)
    assert "not positive" in problem
    # a hole in the surface: not a closed manifold
    holed = write_3mf(tmp_path / "holed.3mf", bodies=SurfaceMesh(box.vertices, box.faces[1:]))
    assert any("2-manifold" in p for p in check_3mf(holed))
    # a part of a layer that is no build item
    item = read_3mf(good)["build"]["items"][0]["uuid"]
    other = "0" * 8 + item[8:]

    def swap(name, data):
        return data.replace(item.encode(), other.encode()) if name.startswith("Toolpath/") else data

    problems = check_3mf(rewrite(good, tmp_path / "stranger.3mf", swap))
    assert len(problems) == 2 and all("is no build item" in p for p in problems)
    # a part that is not a ZIP archive, and a package that needs an extension not read
    junk = tmp_path / "junk.3mf"
    junk.write_bytes(b"not a zip")
    assert "not a 3MF package" in check_3mf(junk)[0]
    with pytest.raises(ValueError, match="not a 3MF package"):
        read_3mf(junk)

    def volumetric(name, data):
        if name == "3D/3dmodel.model":
            return data.replace(
                b"xmlns:p=",
                b'xmlns:v="http://schemas.3mf.io/3dmanufacturing/'
                b'volumetric/2022/01" requiredextensions="v" xmlns:p=',
            )
        return data

    with pytest.raises(ValueError, match="required extension v"):
        read_3mf(rewrite(write_3mf(tmp_path / "box.3mf", box), tmp_path / "v.3mf", volumetric))


# -- lib3mf --------------------------------------------------------------------------------------


def test_lib3mf_reads_the_packages(tmp_path):
    lib3mf = pytest.importorskip("lib3mf")
    lattice = mg.models.StrutLattice(cell="cubic", cell_size=2.0, strut_radius=0.2).generate(
        mg.Domain(size=4.0, periodic=False, unit="mm")
    )
    paths = [
        write_3mf(tmp_path / "core.3mf", bodies=box_mesh()),
        write_3mf(tmp_path / "lattice.3mf", beams=lattice),
        write_3mf(
            tmp_path / "slices.3mf", slices=[(0.1, [square(0, 0, 1)]), (0.2, [square(0, 0, 1)])]
        ),
    ]
    wrapper = lib3mf.get_wrapper()
    for path in paths:
        model = wrapper.CreateModel()
        reader = model.QueryReader("3mf")
        reader.SetStrictModeActive(False)
        reader.ReadFromFile(str(path))
        warnings = [reader.GetWarning(i) for i in range(reader.GetWarningCount())]
        assert warnings == [], (path.name, warnings)
        objects = model.GetMeshObjects()
        found = 0
        while objects.MoveNext():
            obj = objects.GetCurrentMeshObject()
            found += 1
            if obj.GetTriangleCount():
                assert obj.IsManifoldAndOriented(), path.name
            else:
                assert obj.BeamLattice().GetBeamCount() == len(lattice.segments)
        assert found >= 1


def test_the_meshes_of_a_package_for_cad(tmp_path):
    """The envelope of a part read from a 3MF package (morphogen.io.cad) takes the meshes of
    the objects that its build prints, which gmsh then meets as one surface: here a box and
    its cavity."""
    from morphogen.io.cad import _read_triangles

    outer, inner = box_mesh((0, 0, 0), (4, 4, 4)), box_mesh((1, 1, 1), (3, 3, 2))
    path = write_3mf(tmp_path / "hollow.3mf", [("outer", outer), ("inner", inner)])
    surface = _read_triangles(path)
    assert len(surface.faces) == len(outer.faces) + len(inner.faces)
    assert surface.volume() == pytest.approx(64.0 + 4.0)  # both shells written outward
