"""morphoGen in Grasshopper through Hops, McNeel's component that calls a server over HTTP:
``morphogen hops`` serves components whose inputs and outputs are Grasshopper's (numbers,
text, points, vectors, meshes, curves), carried by ``rhino3dm`` (the optional packages
``rhino3dm`` and ``ghhops-server``: ``pip install 'morphogen[rhino]'``). In Grasshopper, a
Hops component given the address ``http://localhost:5000/morphogen/<name>`` becomes the
component of that name.

Components (category *morphoGen*, :func:`hops_app`):

* ``model``: any model of morphoGen (its configuration, JSON or YAML text) in a box (its
  origin and size), periodic or not, with a seed and a resolution: the bodies of its phases
  (closed meshes that tile the box), the names of the phases, the axes of its members
  (curves: struts, fibres, wires) and their radii, the centres and radii of its spheres;
* ``tpms``: a TPMS by its surface, solid, cell size and volume fraction in a box: its body;
* ``lattice``: a strut lattice by its cell, cell size and volume fraction in a box: its
  struts (lines), their radii and its body;
* ``infill``: a closed mesh filled with an architecture inside a shell (the model ``part``):
  the part, its volume fraction in the body and its printability;
* ``strand``: the layers of a strand (JSON) along z over a length: its wires (polylines),
  their radii and the bodies of its layers;
* ``printability``: the checks of a closed mesh before it is printed.

The bodies are the closed surfaces of the phases on a grid of ``resolution`` voxels along
the longest edge of the box (:func:`morphogen.mesh.surface.phase_surfaces`).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from morphogen._utils import read_yaml
from morphogen.mesh.surface import SurfaceMesh

#: The address of the components on the server
ROOT = "/morphogen"
CATEGORY = "morphoGen"


def _packages():
    import logging

    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    try:
        import ghhops_server
        import rhino3dm
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the components of Grasshopper need the optional packages rhino3dm and "
            "ghhops-server: pip install 'morphogen[rhino]'"
        ) from None
    finally:
        # Hops configures the root logger at DEBUG when it is imported: put it back
        root.setLevel(level)
        for handler in root.handlers[len(handlers) :] if not handlers else []:
            handler.setLevel(logging.INFO)
    return ghhops_server, rhino3dm


def surface_of(mesh) -> SurfaceMesh:
    """The triangle surface of a mesh of ``rhino3dm`` (its quads split), its coincident
    vertices merged."""
    from morphogen.io.rhino import _triangles
    from morphogen.mesh.distance import merged

    v = np.array([[p.X, p.Y, p.Z] for p in (mesh.Vertices[i] for i in range(len(mesh.Vertices)))],
                 dtype=float).reshape(-1, 3)  # fmt: skip
    f = _triangles([mesh.Faces[i] for i in range(len(mesh.Faces))])
    return merged(SurfaceMesh(v, f))


def mesh_of(surface: SurfaceMesh):
    """A mesh of ``rhino3dm`` of a triangle surface."""
    from morphogen.io.rhino import _mesh

    return _mesh(_packages()[1], surface)


def curves_of(axes) -> tuple[list, list[float]]:
    """The curves of the axes of members (:class:`morphogen.io.rhino.Axis`: lines and
    polylines; the spheres as their centres' degenerate lines are left out) and their
    radii."""
    r = _packages()[1]
    curves, radii = [], []
    for axis in axes:
        p = axis.points
        if axis.kind == "sphere":
            continue
        if len(p) == 2:
            curves.append(r.LineCurve(r.Point3d(*p[0]), r.Point3d(*p[1])))
        else:
            curves.append(r.PolylineCurve([r.Point3d(*q) for q in p.tolist()]))
        radii.append(float(axis.radius))
    return curves, radii


def _domain(origin, size, periodic: bool = False):
    from morphogen.domain import Domain

    lengths = (float(size.X), float(size.Y), float(size.Z))
    if min(lengths) <= 0.0:
        raise ValueError("size: a vector of three positive lengths")
    return Domain(size=lengths, origin=(float(origin.X), float(origin.Y), float(origin.Z)),
                  periodic=bool(periodic))  # fmt: skip


def _config(text: str) -> dict:
    """A configuration of a model from JSON or YAML text."""
    text = str(text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = read_yaml(text)
    if not isinstance(data, dict) or "type" not in data:
        raise ValueError("config: a mapping with a 'type' key (JSON or YAML)")
    return data


def _bodies(micro, resolution: int, phases=None) -> tuple[dict[int, SurfaceMesh], dict]:
    """The bodies of the phases of a realization (every phase but 0 by default) on a grid
    of ``resolution`` voxels along the longest edge of its box, and the names of the
    phases."""
    from morphogen.mesh.surface import phase_surfaces

    if not 8 <= int(resolution) <= 512:
        raise ValueError("resolution: from 8 to 512 voxels along the longest edge")
    names = dict(getattr(micro, "phase_names", None) or {})
    if not names and micro.model is not None:
        names = dict(micro.model.active_phases())
    chosen = [p for p in micro.implicit_phases() if p != 0] if phases is None else list(phases)
    grid = micro.domain.grid(int(resolution))
    return phase_surfaces(micro, chosen, grid), names


def model_component(config: str, origin, size, periodic: bool, seed: int, resolution: int):
    """The bodies, the names of the phases, the axes and their radii of a realization of
    a model (see the module)."""
    from morphogen.io.rhino import member_axes
    from morphogen.models.base import model_from_config

    model = model_from_config(_config(config))
    micro = model.generate(_domain(origin, size, periodic), int(seed))
    bodies, names = _bodies(micro, resolution)
    meshes = [mesh_of(b) for b in bodies.values()]
    labels = [f"phase {k}" + (f" ({names[k]})" if k in names else "") for k in bodies]
    axes = member_axes(micro)
    curves, radii = curves_of(axes)
    r = _packages()[1]
    spheres = [a for a in axes if a.kind == "sphere"]
    centres = [r.Point3d(*a.points[0]) for a in spheres]
    return meshes, labels, curves, radii, centres, [float(a.radius) for a in spheres]


def tpms_component(surface: str, variant: str, cell_size: float, fraction: float, origin, size,
                   resolution: int):  # fmt: skip
    """The body of a TPMS in a box (see the module)."""
    from morphogen.models.base import model_from_config

    model = model_from_config({"type": "tpms", "surface": str(surface), "variant": str(variant),
                               "cell_size": float(cell_size),
                               "volume_fraction": float(fraction)})  # fmt: skip
    micro = model.generate(_domain(origin, size), 1)
    bodies, _ = _bodies(micro, resolution, [1])
    return mesh_of(bodies[1])


def lattice_component(cell: str, cell_size: float, fraction: float, origin, size,
                      resolution: int):  # fmt: skip
    """The struts, their radii and the body of a strut lattice in a box (see the module)."""
    from morphogen.io.rhino import member_axes
    from morphogen.models.base import model_from_config

    model = model_from_config({"type": "strut_lattice", "cell": str(cell),
                               "cell_size": float(cell_size),
                               "volume_fraction": float(fraction)})  # fmt: skip
    micro = model.generate(_domain(origin, size), 1)
    curves, radii = curves_of(member_axes(micro))
    bodies, _ = _bodies(micro, resolution, [1])
    return curves, radii, mesh_of(bodies[1])


def infill_component(body, architecture: str, variant: str, cell_size: float, fraction: float,
                     shell: float, resolution: int):  # fmt: skip
    """A closed mesh filled with an architecture inside a shell: the part, its volume
    fraction in the body and its printability (see the module)."""
    from morphogen.interop.cad import body_printability, fill, infill_config

    infill = infill_config(str(architecture), float(cell_size), float(fraction), str(variant))
    with tempfile.TemporaryDirectory() as folder:
        filled = fill(surface_of(body), infill, shell=float(shell), resolution=int(resolution),
                      folder=Path(folder))  # fmt: skip
    report = body_printability(filled.part, int(resolution))
    return mesh_of(filled.part), filled.volume_fraction, json.dumps(report.to_dict())


def strand_component(layers: str, length: float, resolution: int):
    """The wires, their radii and the bodies of the layers of a strand along z (see the
    module): the cell of the given length, the lay lengths made periodic over it."""
    from morphogen.domain import Domain
    from morphogen.io.rhino import member_axes
    from morphogen.models.strand import Strand

    model = Strand(layers=json.loads(layers) if isinstance(layers, str) else layers)
    geometry = model.geometry()
    side = 2.0 * geometry.outer_radius * 1.02
    domain = Domain(size=(side, side, float(length)), origin=(-side / 2, -side / 2, 0.0),
                    periodic=True)  # fmt: skip
    micro = model.generate(domain)
    curves, radii = curves_of(member_axes(micro))
    bodies, _ = _bodies(micro, resolution)
    return curves, radii, [mesh_of(b) for b in bodies.values()]


def printability_component(body, resolution: int, build: str, min_wall: float,
                           min_hole: float):  # fmt: skip
    """The printability of a closed mesh: its verdict and its report (JSON; see the
    module)."""
    from morphogen.interop.cad import body_printability

    report = body_printability(surface_of(body), int(resolution), build=str(build),
                               min_wall=float(min_wall) or None,
                               min_hole=float(min_hole) or None)  # fmt: skip
    return bool(report.printable), json.dumps(report.to_dict())


def hops_app(app=None):
    """The Hops server of the components of morphoGen (see the module): ``ghhops_server.Hops``
    alone (its own HTTP server: ``.start(address, port)``) or wrapping ``app`` (Flask)."""
    hs, _ = _packages()
    import ghhops_server.params as params

    params.pprint = lambda *args, **kwargs: None  # the inputs printed by Hops: none
    hops = hs.Hops(app)
    item, many = hs.HopsParamAccess.ITEM, hs.HopsParamAccess.LIST

    def box_inputs():
        return [hs.HopsPoint("Origin", "O", "The lower corner of the box"),
                hs.HopsVector("Size", "S", "The lengths of the box along x, y and z")]  # fmt: skip

    hops.component(
        rule=f"{ROOT}/model", name="morphoGen model", nickname="Model",
        description="Any model of morphoGen in a box: the bodies of its phases, their names, "
        "the axes of its members and their radii", category=CATEGORY, subcategory="Models",
        inputs=[hs.HopsString("Config", "C", "The configuration of the model (JSON or YAML)"),
                *box_inputs(),
                hs.HopsBoolean("Periodic", "P", "A periodic box"),
                hs.HopsInteger("Seed", "Sd", "The seed of the realization"),
                hs.HopsInteger("Resolution", "R", "Voxels along the longest edge of the box")],
        outputs=[hs.HopsMesh("Bodies", "B", "The bodies of the phases", access=many),
                 hs.HopsString("Phases", "Ph", "The names of the phases", access=many),
                 hs.HopsCurve("Axes", "A", "The axes of the members", access=many),
                 hs.HopsNumber("Radii", "Ra", "The radii of the members", access=many),
                 hs.HopsPoint("Centres", "Ce", "The centres of the spheres", access=many),
                 hs.HopsNumber("Sphere radii", "SR", "The radii of the spheres",
                               access=many)],
    )(model_component)  # fmt: skip
    hops.component(
        rule=f"{ROOT}/tpms", name="morphoGen TPMS", nickname="TPMS",
        description="A triply periodic minimal surface in a box: its body",
        category=CATEGORY, subcategory="Architectures",
        inputs=[hs.HopsString("Surface", "Su", "gyroid, schwarz_p, schwarz_d, neovius, "
                              "schoen_iwp, schoen_frd, fischer_koch_s, lidinoid, split_p, i2_y"),
                hs.HopsString("Solid", "So", "sheet, network or upper_network"),
                hs.HopsNumber("Cell size", "L", "The edge of the cubic cell"),
                hs.HopsNumber("Fraction", "F", "The volume fraction of the solid"),
                *box_inputs(),
                hs.HopsInteger("Resolution", "R", "Voxels along the longest edge of the box")],
        outputs=[hs.HopsMesh("Body", "B", "The body of the TPMS", access=item)],
    )(tpms_component)  # fmt: skip
    hops.component(
        rule=f"{ROOT}/lattice", name="morphoGen strut lattice", nickname="Lattice",
        description="A strut lattice in a box: its struts, their radii and its body",
        category=CATEGORY, subcategory="Architectures",
        inputs=[hs.HopsString("Cell", "C", "octet, bcc, fcc, cubic, kelvin, diamond, "
                              "pyrochlore, octahedral or rhombic_dodecahedron"),
                hs.HopsNumber("Cell size", "L", "The edge of the cubic cell"),
                hs.HopsNumber("Fraction", "F", "The volume fraction of the struts"),
                *box_inputs(),
                hs.HopsInteger("Resolution", "R", "Voxels along the longest edge of the box")],
        outputs=[hs.HopsCurve("Struts", "St", "The axes of the struts", access=many),
                 hs.HopsNumber("Radii", "Ra", "The radii of the struts", access=many),
                 hs.HopsMesh("Body", "B", "The body of the lattice", access=item)],
    )(lattice_component)  # fmt: skip
    hops.component(
        rule=f"{ROOT}/infill", name="morphoGen infill", nickname="Infill",
        description="A closed mesh filled with an architecture inside a shell: the part, "
        "its volume fraction in the body and its printability",
        category=CATEGORY, subcategory="Parts",
        inputs=[hs.HopsMesh("Body", "B", "The closed mesh of the body"),
                hs.HopsString("Architecture", "A", "A TPMS surface, a strut cell or spinodoid"),
                hs.HopsString("Solid", "So", "sheet, network or upper_network (TPMS, "
                              "spinodoids)"),
                hs.HopsNumber("Cell size", "L", "The edge of the cell (the wavelength)"),
                hs.HopsNumber("Fraction", "F", "The volume fraction of the architecture"),
                hs.HopsNumber("Shell", "Sh", "The thickness of the wall along the boundary"),
                hs.HopsInteger("Resolution", "R", "Nodes along the longest edge of the box")],
        outputs=[hs.HopsMesh("Part", "P", "The closed mesh of the part", access=item),
                 hs.HopsNumber("Fraction", "F", "The volume of the part over the body's",
                               access=item),
                 hs.HopsString("Printability", "Pr", "The checks of printability (JSON)",
                               access=item)],
    )(infill_component)  # fmt: skip
    hops.component(
        rule=f"{ROOT}/strand", name="morphoGen strand", nickname="Strand",
        description="A strand of helical wires along z: its wires, their radii and the bodies "
        "of its layers", category=CATEGORY, subcategory="Cables",
        inputs=[hs.HopsString("Layers", "La", "The layers from the axis out (JSON: wires, "
                              "radius, lay_length, direction)"),
                hs.HopsNumber("Length", "L", "The length along z (the lay lengths made "
                              "periodic over it)"),
                hs.HopsInteger("Resolution", "R", "Voxels along the longest edge of the box")],
        outputs=[hs.HopsCurve("Wires", "W", "The centrelines of the wires", access=many),
                 hs.HopsNumber("Radii", "Ra", "The radii of the wires", access=many),
                 hs.HopsMesh("Bodies", "B", "The bodies of the layers", access=many)],
    )(strand_component)  # fmt: skip
    hops.component(
        rule=f"{ROOT}/printability", name="morphoGen printability", nickname="Print",
        description="The checks of a closed mesh before it is printed: walls, holes, "
        "overhangs, islands, trapped powder", category=CATEGORY, subcategory="Parts",
        inputs=[hs.HopsMesh("Body", "B", "The closed mesh of the part"),
                hs.HopsInteger("Resolution", "R", "Voxels along the longest edge of the box"),
                hs.HopsString("Build", "Bu", "The build direction: +z, -z, +x, -x, +y or -y"),
                hs.HopsNumber("Min wall", "W", "The thinnest wall of the process (0: none)"),
                hs.HopsNumber("Min hole", "H", "The narrowest channel that drains (0: none)")],
        outputs=[hs.HopsBoolean("Printable", "P", "Whether the part prints as it is",
                                access=item),
                 hs.HopsString("Report", "Rep", "The checks (JSON)", access=item)],
    )(printability_component)  # fmt: skip
    return hops


def serve(host: str = "127.0.0.1", port: int = 5000) -> None:
    """The components served at ``http://host:port/morphogen/<name>`` until stopped."""
    from morphogen._lazy import load_packages

    hops = hops_app()
    load_packages()  # (before the requests, which may come in several threads)
    print(f"morphoGen's components of Grasshopper (Hops) at http://{host}:{port}{ROOT}/: "
          + ", ".join(c.uri.rsplit("/", 1)[-1] for c in dict.fromkeys(
              hops._components.values())), flush=True)  # fmt: skip
    hops.start(address=host, port=int(port))
