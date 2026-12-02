#! python3
"""morphoGen in Rhino 8: fill a closed polysurface or mesh with an architecture of morphoGen
(a TPMS, a strut lattice or a spinodoid) inside a shell, and add the part to the document
as a mesh on the layer ``morphoGen``.

Run it from the ScriptEditor of Rhino 8 (or ``_-RunPythonScript`` with its path). The body
is meshed and written as a 3DM file in the units of the document, with a request, into a
folder of its own; morphoGen runs in its own Python (``settings.json``, written by
``morphogen cad install rhino``) through ``morphogen_bridge``, and the 3DM file of the part
is read back (see :mod:`morphogen.interop.cad`); Escape stops it. Grasshopper: the
components of ``morphogen hops`` (Hops).
"""

import os
import sys

import Rhino
import rhinoscriptsyntax as rs
import scriptcontext as sc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import morphogen_bridge as bridge

UNITS = {
    Rhino.UnitSystem.Millimeters: "millimeter",
    Rhino.UnitSystem.Centimeters: "centimeter",
    Rhino.UnitSystem.Meters: "meter",
    Rhino.UnitSystem.Inches: "inch",
    Rhino.UnitSystem.Microns: "micron",
}


def _layer_color():
    """The colour of the layer of the parts (that of the first phase of morphoGen)."""
    import System.Drawing

    return System.Drawing.Color.FromArgb(31, 78, 121)


def _escape():
    """Whether the user pressed Escape (``scriptcontext.escape_test``, when there is one)."""
    test = getattr(sc, "escape_test", None)
    return bool(test(False)) if test is not None else False


def _body_mesh(object_id):
    """A closed mesh of a closed polysurface or mesh of the document, or None."""
    geometry = rs.coercegeometry(object_id)
    if isinstance(geometry, Rhino.Geometry.Mesh):
        mesh = geometry.DuplicateMesh()
    else:
        brep = rs.coercebrep(object_id)
        if brep is None or not brep.IsSolid:
            return None
        mesh = Rhino.Geometry.Mesh()
        for piece in Rhino.Geometry.Mesh.CreateFromBrep(
            brep, Rhino.Geometry.MeshingParameters.QualityRenderMesh
        ):
            mesh.Append(piece)
    mesh.Vertices.CombineIdentical(True, True)
    mesh.Faces.ConvertQuadsToTriangles()
    return mesh if mesh.IsClosed else None


def main():
    unit = UNITS.get(sc.doc.ModelUnitSystem)
    if unit is None:
        rs.MessageBox(
            "morphoGen: set the document in millimetres, centimetres, metres, inches or microns",
            0,
            "morphoGen",
        )
        return
    object_id = rs.GetObject(
        "Body to fill (a closed polysurface or mesh)",
        rs.filter.polysurface | rs.filter.mesh,
        preselect=True,
    )
    if not object_id:
        return
    mesh = _body_mesh(object_id)
    if mesh is None:
        rs.MessageBox("morphoGen: the body must be closed (a solid)", 0, "morphoGen")
        return
    labels = [label for _, label in bridge.ARCHITECTURES]
    label = rs.ListBox(labels, "Architecture", "morphoGen", labels[0])
    if label is None:
        return
    architecture = bridge.ARCHITECTURES[labels.index(label)][0]
    variant = "sheet"
    if architecture in [n for n, _ in bridge.ARCHITECTURES[:8]] + ["spinodoid"]:
        solids = [lab for _, lab in bridge.VARIANTS]
        chosen = rs.ListBox(solids, "Solid", "morphoGen", solids[0])
        if chosen is None:
            return
        variant = bridge.VARIANTS[solids.index(chosen)][0]
    cell = rs.GetReal("Cell size", 5.0, 0.0)
    fraction = rs.GetReal("Volume fraction", 0.2, 0.01, 0.95)
    shell = rs.GetReal("Shell thickness", 0.8, 0.0)
    resolution = rs.GetInteger("Resolution (nodes along the longest edge)", 128, 32, 512)
    if None in (cell, fraction, shell, resolution):
        return
    folder = bridge.new_folder("morphogen_rhino_")
    body = Rhino.FileIO.File3dm()
    body.Settings.ModelUnitSystem = sc.doc.ModelUnitSystem
    body.Objects.AddMesh(mesh)
    body.Write(os.path.join(folder, "body.3dm"), 7)
    data = bridge.request(
        "body.3dm",
        architecture,
        cell,
        fraction,
        variant,
        shell,
        resolution,
        formats=["3dm"],
        unit=unit,
        printability={"build": "+z"},
    )
    path = bridge.write_request(folder, data)
    Rhino.UI.StatusBar.ShowProgressMeter(0, 100, "morphoGen", True, True)

    def report(value, text):
        Rhino.UI.StatusBar.UpdateProgressMeter(int(100 * value), True)
        Rhino.RhinoApp.SetCommandPrompt("morphoGen: " + text)
        Rhino.RhinoApp.Wait()

    try:
        result = bridge.run(path, progress=report, cancelled=_escape)
    except bridge.Cancelled:
        Rhino.RhinoApp.SetCommandPrompt("morphoGen: cancelled")
        return
    except bridge.MorphogenError as error:
        rs.MessageBox("morphoGen: the infill failed\n" + str(error), 0, "morphoGen")
        return
    finally:
        Rhino.UI.StatusBar.HideProgressMeter()
    layer = sc.doc.Layers.FindName("morphoGen")
    index = layer.Index if layer is not None else sc.doc.Layers.Add("morphoGen", _layer_color())
    part = Rhino.FileIO.File3dm.Read(result["files"]["3dm"])
    for item in part.Objects:
        attributes = Rhino.DocObjects.ObjectAttributes()
        attributes.LayerIndex = index
        attributes.Name = "morphoGen part"
        sc.doc.Objects.Add(item.Geometry, attributes)
    rs.HideObject(object_id)
    sc.doc.Views.Redraw()
    rs.MessageBox(bridge.summary(result), 0, "morphoGen")


if __name__ == "__main__":
    main()
