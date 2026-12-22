"""``morphogen bands``: the waves of a periodic cell."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable
from morphogen.cli.samples import library_arguments, material_spec


def bands_options(p) -> None:
    p.add_argument(
        "sample",
        help="phase image of the cell (.vti, .vtk, .mhd, .npz, .npy, .tif: cut into "
        "tetrahedra; its voxels carry the plane waves of the electromagnetic waves) or "
        "tetrahedral mesh (.vtu, .mesh) with matching opposite faces",
    )
    p.add_argument("--array", help="array name in multi-array image files")
    p.add_argument(
        "--material",
        nargs="+",
        help="materials, as for morphogen homogenize (with density:rho for the elastic, "
        "acoustic and shear waves; permittivity:e and permeability:m for tm, te and "
        "electromagnetic)",
    )
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    library_arguments(p)
    p.add_argument(
        "--waves",
        choices=("elastic", "acoustic", "shear", "tm", "te", "electromagnetic"),
        default="elastic",
        help="elastic waves of the solid; scalar waves: acoustic (the pressure of fluids), "
        "shear (antiplane), tm and te (light in the plane of a cell invariant along z); "
        "electromagnetic: light in a three-dimensional cell (plane waves on the voxels "
        "of an image)",
    )
    p.add_argument(
        "--path",
        nargs="+",
        metavar="CORNER",
        help="corners of the Brillouin zone: G, X, Y, Z, M, R (default: G X M G R; G X M G "
        "in the plane of an image one voxel thick and for a plate)",
    )
    p.add_argument(
        "--plate",
        action="store_true",
        help="the cell of a plate normal to z, periodic along x and y, its faces free: its "
        "guided waves (Lamb waves) along its plane, the band gaps of phononic plates (holes, "
        "inclusions, pillars)",
    )
    p.add_argument(
        "--forces",
        type=float,
        nargs=3,
        metavar=("N11", "N22", "N12"),
        help="--plate: its waves prestressed by these membrane forces per unit length "
        "(negative in compression): its flexural waves soften, to vanish where it buckles",
    )
    p.add_argument(
        "--temperature",
        type=float,
        metavar="DT",
        help="--plate: its waves prestressed by a change of temperature (the expansions of "
        "its phases), held with --held",
    )
    p.add_argument(
        "--held",
        choices=("plane", "flat"),
        help="--plate: the plate held in its plane (its membrane strains zero, between edges "
        "that do not move) or flat under --temperature",
    )
    p.add_argument(
        "--coarsen",
        type=int,
        default=1,
        metavar="N",
        help="electromagnetic waves: plane waves on a grid N times coarser than the voxels, "
        "whose cells cut by the interfaces take an averaged permittivity tensor (voxelize "
        "2 to 4 times finer than the plane waves)",
    )
    p.add_argument("--bands", type=int, default=8, help="number of bands (the lowest)")
    p.add_argument("--points", type=int, default=8, help="wave vectors per segment of the path")
    p.add_argument("--order", type=int, choices=(1, 2), default=2, help="1: 4-node, 2: 10-node")
    p.add_argument("--phases", type=int, nargs="+", help="phases of an image kept in the cell")
    p.add_argument("-o", "--output", help="CSV file of the bands (a row per wave vector)")
    p.add_argument("--figure", help="figure of the bands with their gaps (.png, .svg, .pdf)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_bands)


def cmd_bands(args) -> int:
    """The band structure of the Bloch waves of a periodic cell (an image or a mesh)."""
    from morphogen import io, pipeline
    from morphogen.homogenization import band_structure, materials_from_config
    from morphogen.homogenization.bloch import POINTS

    materials = materials_from_config(material_spec(args))
    path = Path(args.sample)
    if path.suffix.lower() in (".vtu", ".mesh"):
        sample = io.read_tet_mesh(path, periodic=True)
    else:
        sample = io.load_image(path, name=args.array)
        sample.periodic = True
    unknown = [c for c in args.path or () if c not in POINTS]
    if unknown or (args.path and len(args.path) < 2):
        raise ValueError(
            f"--path: at least two corners of the Brillouin zone among {', '.join(POINTS)}"
        )
    prestress = {"resultants": getattr(args, "forces", None),
                 "temperature": getattr(args, "temperature", None),
                 "held": getattr(args, "held", None)}  # fmt: skip
    if any(v is not None for v in prestress.values()) and not args.plate:
        raise ValueError("--forces, --temperature, --held: the prestress of a plate (--plate)")
    if args.plate:
        from morphogen.homogenization.bloch import plate_band_structure

        if args.waves != "elastic":
            raise ValueError("--plate: the elastic waves of a plate (--waves elastic)")
        out_of_plane = [c for c in args.path or () if POINTS[c][2] != 0.0]
        if out_of_plane:
            raise ValueError("--plate: the waves of a plate run along its plane, corners among "
                             "G, X, Y and M")  # fmt: skip
        bands = plate_band_structure(sample, materials, tuple(args.path) if args.path else None,
                                     bands=args.bands, points=args.points, order=args.order,
                                     phases=args.phases, **prestress)  # fmt: skip
    else:
        bands = band_structure(
            sample,
            materials,
            tuple(args.path) if args.path else None,
            bands=args.bands,
            points=args.points,
            order=args.order,
            phases=args.phases,
            waves=args.waves,
            coarsen=args.coarsen,
        )
    names = [f"omega{k + 1}" for k in range(bands.frequencies.shape[1])]
    rows = [
        {"distance": float(d), "kx": float(k[0]), "ky": float(k[1]), "kz": float(k[2]),
         **{n: float(f) for n, f in zip(names, row, strict=True)}}
        for d, k, row in zip(bands.distance, bands.wavevectors, bands.frequencies, strict=True)
    ]  # fmt: skip
    gaps = [{"below": n, "low": low, "high": high} for n, low, high in bands.gaps()]
    if args.output:
        pipeline.write_rows(Path(args.output), rows)
    if args.figure:
        ax = bands.plot(ylabel="angular frequency")
        ax.figure.savefig(args.figure, dpi=150)
    out = {
        "file": str(args.sample),
        "waves": "plate" if args.plate else args.waves,
        "path": [name for _, name in bands.labels],
        "wavevectors": len(rows),
        "bands": bands.frequencies.shape[1],
        "gaps": gaps,
        "highest": float(bands.frequencies.max()),
    }
    if args.json:
        print(json.dumps(to_jsonable({**out, "frequencies": bands.frequencies}), indent=2))
        return 0
    corners = " - ".join(out["path"])
    kind = "elastic waves of the plate" if args.plate else f"{args.waves} waves"
    print(f"{args.sample}: {out['bands']} bands of the {kind} at {len(rows)} wave vectors along "
          f"{corners}")  # fmt: skip
    for (_, name), i in zip(bands.labels, _label_rows(bands), strict=True):
        values = " ".join(f"{f:.6g}" for f in bands.frequencies[i])
        print(f"  {name:>2s}: {values}")
    if gaps:
        for gap in gaps:
            low, high, n = gap["low"], gap["high"], gap["below"]
            width = 200 * (high - low) / (high + low)
            print(f"band gap between the bands {n} and {n + 1}: {low:.6g} to {high:.6g} "
                  f"({width:.1f} % of its middle)")  # fmt: skip
    else:
        print("no band gap along this path")
    for target in (args.output, args.figure):
        if target:
            print(f"written: {target}")
    return 0


def _label_rows(bands) -> list[int]:
    """The rows of the wave vectors of the corners of the path of a band structure."""
    return [int(np.argmin(np.abs(bands.distance - position))) for position, _ in bands.labels]
