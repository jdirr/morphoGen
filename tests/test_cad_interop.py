"""morphoGen with Rhino, Grasshopper and Autodesk Fusion: Rhino files (bodies on layers, the
axes of members, read back), the requests of the bridge of the CAD programs (a body
filled, the part written back), the add-in of Fusion and the script of Rhino installed,
and the components of Grasshopper served through Hops."""

import importlib.util
import json
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

import morphogen as mg
from morphogen.interop import cad
from morphogen.io.meshes import write_stl
from morphogen.mesh.distance import read_surface
from morphogen.mesh.surface import SurfaceMesh

rhino3dm = pytest.importorskip("rhino3dm")


def _box(lower, upper) -> SurfaceMesh:
    (x0, y0, z0), (x1, y1, z1) = lower, upper
    v = np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                  (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], dtype=float)  # fmt: skip
    f = np.array([(0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                  (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])  # fmt: skip
    return SurfaceMesh(v, f)


def test_rhino_files_of_a_lattice_and_of_spheres(tmp_path):
    """A strut lattice as a 3DM file: its body (closed, its volume the lattice's) on the
    layer of phase 1, its struts clipped to the box as lines with their radii on a
    sub-layer, the model in the document's user text; spheres as exact spheres; the
    millimetres of the file kept when read in centimetres."""
    from morphogen.io.rhino import _document_text, micro_3dm, read_3dm, read_3dm_axes

    lattice = mg.models.StrutLattice(cell="octet", cell_size=5.0, volume_fraction=0.15)
    micro = lattice.generate(mg.Domain(size=10.0, periodic=False))
    path = micro_3dm(tmp_path / "lattice.3dm", micro, shape=48)
    model = rhino3dm.File3dm.Read(str(path))
    assert json.loads(_document_text(model, "morphogen.model"))["type"] == "strut_lattice"
    names = [model.Layers[k].Name for k in range(len(model.Layers))]
    assert names[0].startswith("phase 1") and "axes" in names
    axes = read_3dm_axes(path)
    radius = micro.segments.radii[0]
    assert len(axes) > 100 and all(a.kind == "line" for a in axes)
    assert np.allclose([a.radius for a in axes], radius)
    ends = np.concatenate([a.points for a in axes])
    assert ends.min() >= -1e-9 and ends.max() <= 10.0 + 1e-9
    body = read_3dm(path)
    assert abs(body.volume()) / 1000.0 == pytest.approx(0.15, abs=0.02)
    centimetres = read_3dm(path, unit="centimeter")
    assert np.allclose(centimetres.vertices, body.vertices / 10.0)
    spheres = mg.models.HardcoreSpheres(radius=1.0, volume_fraction=0.2)
    packing = spheres.generate(mg.Domain(size=8.0, periodic=False), seed=1)
    axes = read_3dm_axes(micro_3dm(tmp_path / "spheres.3dm", packing, shape=32))
    inside = {tuple(np.round(c, 9)) for c in packing.spheres.centers}
    assert len(axes) >= 10 and all(a.kind == "sphere" for a in axes)
    assert all(tuple(np.round(a.points[0], 9)) in inside for a in axes)
    assert all(a.radius == pytest.approx(1.0) for a in axes)


def test_rhino_files_of_a_strand_and_in_runs(tmp_path):
    """The wires of a strand as polylines of their layers' phases; a run writing the
    bodies of a strand as a 3DM file (outputs.surface: 3dm); a body drawn in Rhino filled
    by the model part."""
    from morphogen import pipeline
    from morphogen.config import load_config
    from morphogen.io.rhino import micro_3dm, read_3dm_axes, write_3dm

    strand = mg.models.Strand()
    micro = strand.generate(mg.Domain(size=(4.0, 4.0, strand.cell_length()), periodic=True))
    axes = read_3dm_axes(micro_3dm(tmp_path / "strand.3dm", micro, shape=48))
    assert [a.phase for a in axes] == [1] + [2] * 6 and all(a.kind == "polyline" for a in axes)
    assert len(axes[0].points) == 2 and all(
        len(a.points) > 5 for a in axes[1:]
    )  # the straight core
    cfg = load_config({
        "model": {"type": "strand"},
        "domain": {"size": [4.0, 4.0, strand.cell_length()], "periodic": True},
        "voxels": {"shape": 32},
        "outputs": {"directory": str(tmp_path / "run"), "name": "s",
                    "surface": {"formats": ["3dm"], "phases": [1, 2]}},
    })  # fmt: skip
    outdir = pipeline.run(cfg)
    model = rhino3dm.File3dm.Read(str(outdir / "s_0000.3dm"))
    kinds = sorted(type(o.Geometry).__name__ for o in model.Objects)
    assert kinds.count("Mesh") == 2 and kinds.count("PolylineCurve") == 6
    assert kinds.count("LineCurve") == 1  # the straight core
    write_3dm(tmp_path / "body.3dm", [("body", _box((0, 0, 0), (12, 8, 6)))])
    part = mg.models.Part(infill={"type": "tpms", "surface": "gyroid", "cell_size": 4.0,
                                  "volume_fraction": 0.3},
                          shape="mesh", mesh=str(tmp_path / "body.3dm"), resolution=48)  # fmt: skip
    solid = part.generate(mg.Domain(size=(12.0, 8.0, 6.0), periodic=False), 1)
    fraction = float(np.mean(solid.voxelize(shape=48).data == 1))
    assert fraction == pytest.approx(0.3, abs=0.04)


def test_requests_of_the_cad_programs(tmp_path):
    """A request of a program: a box written in centimetres put back in millimetres by its
    box, filled with a gyroid inside a shell, the part written as STL, 3MF and 3DM, its
    volume fraction that of the shell and of the gyroid, its printability; an error
    written in result.json."""
    write_stl(tmp_path / "body.stl", _box((0, 0, 0), (2.0, 1.0, 0.8)))  # centimetres
    request = {"body": "body.stl", "unit": "millimeter", "box": [[0, 0, 0], [20, 10, 8]],
               "architecture": "gyroid", "variant": "sheet", "cell_size": 5.0,
               "volume_fraction": 0.2, "shell": 1.0, "resolution": 48,
               "formats": ["stl", "3mf", "3dm"], "printability": {"build": "+z"}}  # fmt: skip
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    steps = []
    result = cad.run_request(path, progress=lambda f, text: steps.append(f))
    assert steps[-1] == 1.0 and sorted(result["files"]) == ["3dm", "3mf", "stl"]
    part = read_surface(result["files"]["stl"])
    assert np.allclose(part.vertices.min(axis=0), [0, 0, 0], atol=1e-6)
    assert np.allclose(part.vertices.max(axis=0), [20, 10, 8], atol=1e-6)
    shell = 1600.0 - 18.0 * 8.0 * 6.0
    expected = (shell + 0.2 * (1600.0 - shell)) / 1600.0
    assert result["body_volume"] == pytest.approx(1600.0, rel=1e-9)
    assert result["volume_fraction"] == pytest.approx(expected, abs=0.04)
    assert result["printability"]["trapped_voids"] > 0  # the shell closes the gyroid's pores
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert saved["model"]["type"] == "part" and saved["model"]["infill"]["type"] == "tpms"
    request["architecture"] = "honeycomb"
    path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(ValueError, match="architecture"):
        cad.run_request(path, progress=lambda f, text: None)
    assert "architecture" in json.loads((tmp_path / "result.json").read_text())["error"]
    # a body of Rhino in a document in centimetres, the request in centimetres
    from morphogen.io.rhino import read_3dm, write_3dm

    rhino = tmp_path / "rhino"
    rhino.mkdir()
    write_3dm(rhino / "body.3dm", [("body", _box((0, 0, 0), (2.0, 1.0, 0.8)))],
              unit="centimeter")  # fmt: skip
    request = {"body": "body.3dm", "unit": "centimeter", "architecture": "octet",
               "cell_size": 0.5, "volume_fraction": 0.15, "shell": 0.1, "resolution": 40,
               "formats": ["3dm"]}  # fmt: skip
    path = rhino / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    result = cad.run_request(path, progress=lambda f, text: None)
    assert result["body_volume"] == pytest.approx(1.6, rel=1e-6)  # the floats of STL
    part = read_3dm(result["files"]["3dm"], unit="centimeter")
    assert np.allclose(part.vertices.max(axis=0), [2.0, 1.0, 0.8], atol=1e-6)
    saved = rhino3dm.File3dm.Read(result["files"]["3dm"])
    assert saved.Settings.ModelUnitSystem.name == "Centimeters"
    request.update(unit="inch", formats=["step"])  # STEP files in inches: refused at once
    path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(ValueError, match="STEP"):
        cad.run_request(path, progress=lambda f, text: None)
    assert cad.infill_config("octet", 4.0, 0.1)["type"] == "strut_lattice"
    with pytest.raises(ValueError, match="volume_fraction"):
        cad.infill_config("gyroid", 4.0, 1.5)


def test_printability_of_a_body_on_its_build_plate():
    """A box built along z rests on the build plate: printable, no overhang, no island."""
    report = cad.body_printability(_box((0, 0, 0), (20, 10, 8)), 48, build="+z", min_wall=0.3)
    assert report.printable and report.islands == 0
    assert report.overhang_fraction < 0.01


def _bridge(folder: Path):
    spec = importlib.util.spec_from_file_location(
        "morphogen_bridge", folder / "morphogen_bridge.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_add_in_of_fusion_and_the_script_of_rhino(tmp_path):
    """Installed in their folders with the bridge and the Python of morphoGen; the add-in,
    its manifest and the script are valid; the bridge runs morphoGen on a request in a
    process of its own and reads the result back."""
    import py_compile

    fusion = cad.install("fusion", tmp_path / "MorphoGen")
    names = {p.name for p in fusion.iterdir()}
    assert {"MorphoGen.py", "MorphoGen.manifest", "morphogen_bridge.py", "settings.json",
            "resources"} <= names  # fmt: skip
    manifest = json.loads((fusion / "MorphoGen.manifest").read_text(encoding="utf-8"))
    assert manifest["type"] == "addin" and manifest["supportedOS"] == "windows|mac"
    assert {p.name for p in (fusion / "resources").iterdir()} >= {"16x16.png", "32x32.png"}
    py_compile.compile(str(fusion / "MorphoGen.py"), doraise=True)
    rhino = cad.install("rhino", tmp_path / "rhino")
    py_compile.compile(str(rhino / "morphogen_rhino.py"), doraise=True)
    bridge = _bridge(rhino)
    assert bridge.read_settings(str(rhino))["python"] == sys.executable
    assert [n for n, _ in bridge.ARCHITECTURES][:2] == ["gyroid", "schwarz_p"]
    assert bridge.parse_progress("progress 0.25 the body read") == (0.25, "the body read")
    folder = bridge.new_folder()
    write_stl(Path(folder) / "body.stl", _box((0, 0, 0), (10, 10, 10)))
    data = bridge.request("body.stl", "bcc", 5.0, 0.15, shell=0.0, resolution=32,
                          formats=["stl"])  # fmt: skip
    path = bridge.write_request(folder, data)
    seen = []
    result = bridge.run(path, settings=bridge.read_settings(str(rhino)),
                        progress=lambda f, text: seen.append(f))  # fmt: skip
    assert seen and seen[-1] == 1.0
    assert result["volume_fraction"] == pytest.approx(0.15, abs=0.05)
    assert "Volume fraction of the part" in bridge.summary(result)
    report = {"build": "+z", "printable": False, "needs_supports": False,
              "warnings": ["3 trapped voids"], "best_build": "+x",
              "orientations": {"+x": 0.05}}  # fmt: skip
    text = bridge.summary({**result, "printability": report})
    assert "+z: not printable as it is" in text and "3 trapped voids" in text
    assert "best direction: +x (overhangs 5.0 %)" in text
    bad = bridge.write_request(folder, {**data, "architecture": "nothing"})
    with pytest.raises(bridge.MorphogenError, match="architecture"):
        bridge.run(bad, settings=bridge.read_settings(str(rhino)))
    with pytest.raises(bridge.Cancelled):  # stopped at once, the program kept responsive
        bridge.run(path, settings=bridge.read_settings(str(rhino)), cancelled=lambda: True)


def _values(name, typ, data):
    return {"ParamName": name, "InnerTree": {"{0}": [{"type": typ, "data": data}]}}


def _number(name, value):
    return _values(name, "System.Double", json.dumps(float(value)))


def _integer(name, value):
    return _values(name, "System.Int32", json.dumps(int(value)))


def _text(name, value):
    return _values(name, "System.String", json.dumps(value))


def _point(name, xyz, kind="Rhino.Geometry.Point3d"):
    return _values(name, kind, json.dumps({"X": xyz[0], "Y": xyz[1], "Z": xyz[2]}))


def _outputs(result: str) -> dict:
    data = json.loads(result)
    return {v["ParamName"]: [json.loads(item["data"]) for item in v["InnerTree"]["0"]]
            for v in data["values"]}  # fmt: skip


def test_components_of_grasshopper():
    """The components served through Hops, called as Grasshopper calls them: a TPMS, a
    strut lattice (its struts and their radii), a box filled inside a shell, a strand, any
    model (spheres), the printability of a box."""
    pytest.importorskip("ghhops_server")
    from morphogen.interop.grasshopper import hops_app, mesh_of

    hops = hops_app()
    ok, listing = hops.query("/morphogen")
    uris = [c["Uri"] for c in json.loads(listing)]
    assert ok and set(uris) == {
        f"/morphogen/{n}" for n in ("model", "tpms", "lattice", "infill", "strand", "printability")
    }
    box = [_point("Origin", (0, 0, 0)), _point("Size", (10, 10, 10), "Rhino.Geometry.Vector3d")]
    ok, out = hops.solve("/morphogen/tpms", json.dumps({"values": [
        _text("Surface", "gyroid"), _text("Solid", "sheet"), _number("Cell size", 5.0),
        _number("Fraction", 0.2), *box, _integer("Resolution", 32)]}))  # fmt: skip
    assert ok, out
    body = rhino3dm.CommonObject.Decode(_outputs(out)["Body"][0])
    assert isinstance(body, rhino3dm.Mesh) and body.IsClosed
    ok, out = hops.solve("/morphogen/lattice", json.dumps({"values": [
        _text("Cell", "bcc"), _number("Cell size", 5.0), _number("Fraction", 0.1), *box,
        _integer("Resolution", 32)]}))  # fmt: skip
    values = _outputs(out)
    assert ok and len(values["Struts"]) == len(values["Radii"]) > 10
    cube = mesh_of(_box((0, 0, 0), (12, 8, 6)))
    ok, out = hops.solve("/morphogen/infill", json.dumps({"values": [
        _values("Body", "Rhino.Geometry.Mesh", json.dumps(cube.Encode())),
        _text("Architecture", "gyroid"), _text("Solid", "sheet"), _number("Cell size", 4.0),
        _number("Fraction", 0.2), _number("Shell", 0.5), _integer("Resolution", 40)]}))  # fmt: skip
    values = _outputs(out)
    assert ok and 0.2 < values["Fraction"][0] < 0.6
    assert json.loads(values["Printability"][0])["trapped_voids"] > 0
    layers = json.dumps([{"wires": 1, "radius": 0.5},
                         {"wires": 6, "radius": 0.48, "lay_length": 15.0}])  # fmt: skip
    ok, out = hops.solve(
        "/morphogen/strand",
        json.dumps(
            {
                "values": [
                    _text("Layers", layers),
                    _number("Length", 15.0),
                    _integer("Resolution", 32),
                ]
            }
        ),
    )
    values = _outputs(out)
    assert ok and len(values["Wires"]) == 7 and len(values["Bodies"]) == 2
    ok, out = hops.solve("/morphogen/model", json.dumps({"values": [
        _text("Config", "type: hardcore_spheres\nradius: 1.0\nvolume_fraction: 0.2"),
        _point("Origin", (0, 0, 0)), _point("Size", (8, 8, 8), "Rhino.Geometry.Vector3d"),
        _values("Periodic", "System.Boolean", "false"), _integer("Seed", 1),
        _integer("Resolution", 24)]}))  # fmt: skip
    values = _outputs(out)
    assert ok and len(values["Centres"]) == len(values["Sphere radii"]) >= 10
    ok, out = hops.solve("/morphogen/printability", json.dumps({"values": [
        _values("Body", "Rhino.Geometry.Mesh", json.dumps(cube.Encode())),
        _integer("Resolution", 32), _text("Build", "+z"), _number("Min wall", 0.3),
        _number("Min hole", 0.0)]}))  # fmt: skip
    assert ok and _outputs(out)["Printable"][0] is True


def test_the_hops_server_over_http():
    """The components over HTTP, as Grasshopper reaches them: their list, the metadata of
    one, and a solve."""
    pytest.importorskip("ghhops_server")
    from morphogen.interop.grasshopper import hops_app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    hops = hops_app()
    threading.Thread(target=hops.start, kwargs={"address": "127.0.0.1", "port": port},
                     daemon=True).start()  # fmt: skip
    url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"{url}/morphogen/tpms", timeout=2) as response:
                meta = json.loads(response.read())
            break
        except OSError:
            time.sleep(0.1)
    assert meta["Name"] == "morphoGen TPMS" and len(meta["Inputs"]) == 7
    payload = {"values": [_text("Surface", "schwarz_p"), _text("Solid", "network"),
                          _number("Cell size", 5.0), _number("Fraction", 0.3),
                          _point("Origin", (0, 0, 0)),
                          _point("Size", (5, 5, 5), "Rhino.Geometry.Vector3d"),
                          _integer("Resolution", 24)]}  # fmt: skip
    request = urllib.request.Request(f"{url}/morphogen/tpms", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(request, timeout=60) as response:
        body = rhino3dm.CommonObject.Decode(_outputs(response.read().decode())["Body"][0])
    assert isinstance(body, rhino3dm.Mesh) and len(body.Faces) > 100
