"""``morphogen directional``: the properties in every direction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable


def _tensor_file(path: Path):
    """The tensor of a file: .json (a matrix, or a mapping of them), .npy, .txt or .csv."""
    from morphogen.config._files import _file_content

    ext = path.suffix.lower()
    if ext == ".json":
        data = _file_content(path)
        return {k: v for k, v in data.items()} if isinstance(data, dict) else np.asarray(data)
    if ext == ".npy":
        return np.load(path)
    if ext in (".txt", ".csv", ".dat"):
        text = path.read_text(encoding="utf-8").replace(",", " ")
        rows = [[float(v) for v in line.split()] for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")]  # fmt: skip
        return np.asarray(rows)
    raise ValueError(f"{path}: a tensor in a .json, .npy, .txt or .csv file")


def directional_options(p) -> None:
    p.add_argument(
        "source",
        help="a material of the library (copper_crystal...), or a file of a tensor: .json (a "
        "matrix, or a mapping with its 'tensor'), .npy, .txt or .csv (a matrix)",
    )
    p.add_argument(
        "--kind",
        help="what to take: elastic (a 3 x 3 matrix as a plane stiffness; by default 6 x 6 is "
        "elastic, 3 x 6 third order, 3 x 3 second order), conductivity, "
        "electrical_conductivity, permittivity, permeability, diffusivity, expansion (of a "
        "material), or the key of a mapping (d of a piezoelectric law)",
    )
    p.add_argument(
        "--quantity",
        nargs="+",
        help="young, linear_compressibility, shear, poisson, velocity, slowness, longitudinal, "
        "transverse... (default: the main ones)",
    )
    p.add_argument(
        "--units",
        help="the units of a material of the library (GPa: the moduli in GPa, the speeds in "
        "m/s), or of the stiffness of a file for the display",
    )
    p.add_argument("--density", type=float, help="the density (the waves), in the units of "
                   "the tensor (GPa and g/cm^3 give km/s)")  # fmt: skip
    p.add_argument("--notation", choices=("voigt", "mandel"), default="voigt",
                   help="of a 6 x 6 (3 x 3) matrix: Voigt (11 22 33 23 31 12, engineering "
                   "shears; default) or Mandel")  # fmt: skip
    p.add_argument("--compliance", action="store_true", help="the matrix is a compliance")
    p.add_argument("--form", choices=("strain", "stress"), default="strain",
                   help="of a 3 x 6 matrix: strain (d, d_k4 = 2 d_k23) or stress (e)")  # fmt: skip
    p.add_argument(
        "--plane",
        nargs="+",
        default=["xy", "yz", "zx"],
        help="the planes of the polar sections: xy, yz, zx, or normals as h,k,l",
    )
    p.add_argument("-o", "--output", help="the figure: surfaces and sections (.png, .svg, .pdf)")
    p.add_argument("--surface", help="the surface of the first quantity (.vtp, .vtu, .ply), "
                   "its values at its points, for ParaView")  # fmt: skip
    p.add_argument("--subdivisions", type=int, default=5,
                   help="of the sphere of the surface (5: 10242 directions)")  # fmt: skip
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_directional)


def cmd_directional(args) -> int:
    """A property in every direction (morphogen.homogenization.directional): the extremes of
    its quantities with their directions, the anisotropy of an elastic tensor, its figure
    and the file of its surface."""
    from morphogen import library as lib
    from morphogen.homogenization.directional import (
        DIMENSIONS,
        ElasticTensor,
        directional_tensor,
    )

    path = Path(args.source)
    units = lib.Units.parse(args.units)
    stress = units.name("stress")
    speed = ""
    if path.is_file():
        source = _tensor_file(path)
        kind = args.kind
        density = args.density
    else:
        material = lib.material(args.source, units)
        kind, source = args.kind, material
        density = args.density
        if density is None and material.density is not None and (kind or "elastic") == "elastic":
            # the speeds in m/s: rho in the units of the density over Pa per unit of stress
            density = (
                material.density / units.convert(1.0, "density") * units.convert(1.0, "stress")
            )
            speed = "m/s"
    tensor = directional_tensor(source, kind, density=density, notation=args.notation,
                                compliance=args.compliance, form=args.form)  # fmt: skip
    names = args.quantity or list(tensor.summary_quantities)
    for name in names:
        tensor.members(name)  # (unknown names stop here)
    planes = []
    for plane in args.plane:
        planes.append(plane if plane in ("xy", "yz", "zx", "yx", "zy", "xz")
                      else [float(v) for v in plane.split(",")])  # fmt: skip
    elastic = isinstance(tensor, ElasticTensor)

    def unit_of(name: str) -> str:
        quantity = tensor.members(name)[0]
        dim = DIMENSIONS.get(quantity, "")
        if dim == "stress" and elastic and (args.units or not path.is_file()):
            return stress
        if dim == "compliance" and elastic and (args.units or not path.is_file()):
            return f"1/{stress}"
        return {"speed": speed, "slowness": f"1/({speed})" if speed else "",
                "angle": "degrees"}.get(dim, "")  # fmt: skip

    extremes = {name: tensor.extremes(name).to_dict() for name in names}
    out = {"source": str(args.source), "kind": tensor.name or "tensor",
           "dimension": tensor.dimension,
           "units": {name: unit_of(name) for name in names}, "extremes": extremes}  # fmt: skip
    if elastic:
        out["anisotropy"] = tensor.anisotropy()
    written = []
    if args.output:
        from morphogen.viz.export import save_figure
        from morphogen.viz.figures import directional_figure

        label = {name: unit_of(name) for name in names}
        fig = directional_figure(tensor, names, planes=planes if tensor.dimension == 3 else (),
                                 label=label, title=str(args.source))  # fmt: skip
        written.append(str(save_figure(fig, args.output)))
    if args.surface:
        first = tensor.members(names[0])[0]
        surface = tensor.surface(first, subdivisions=args.subdivisions)
        written.append(str(surface.save(args.surface)))
    out["written"] = written
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    print(f"{args.source}: {tensor.name or 'tensor'} tensor "
          f"({'in space' if tensor.dimension == 3 else 'of a plane'})")  # fmt: skip
    for name, e in extremes.items():
        unit = f" {out['units'][name]}" if out["units"][name] else ""
        low = f"{e['minimum']:.6g}{unit} along {e['min_label']}"
        high = f"{e['maximum']:.6g}{unit} along {e['max_label']}"
        if "min_second_label" in e:
            low += f", m {e['min_second_label']}"
            high += f", m {e['max_second_label']}"
        print(f"  {name}: least {low}; largest {high}")
    if elastic:
        a = out["anisotropy"]
        if tensor.dimension == 3:
            print(f"  universal anisotropy index {a['universal_anisotropy']:.6g} (0: isotropic), "
                  f"Zener ratio {a['zener_ratio']:.6g}{' (cubic)' if a['cubic'] else ''}, "
                  f"log-Euclidean index {a['log_euclidean_anisotropy']:.6g}")  # fmt: skip
        print(f"  Young's modulus largest / least {a['young_ratio']:.6g}, shear modulus "
              f"{a['shear_ratio']:.6g}")  # fmt: skip
    for path_written in written:
        print(f"written: {path_written}")
    return 0
