"""Figures and files: ``view`` and ``export``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _view_source(path: Path, shape):
    """Microstructure or image of a file: geometry (.json), configuration (first
    realization of its model) or voxel image."""
    from morphogen import io
    from morphogen.config import load_config
    from morphogen.models.base import Microstructure

    ext = path.suffix.lower()
    if ext in (".json", ".yaml", ".yml", ".toml"):
        data = json.loads(path.read_text(encoding="utf-8")) if ext == ".json" else None
        if data is not None and "kind" in data:
            return Microstructure.from_dict(data), None
        cfg = load_config(path)
        return cfg.model.generate(cfg.domain, cfg.seed), cfg
    return io.load_image(path), None


def view_options(p) -> None:
    p.add_argument(
        "file",
        help="geometry (.json), configuration (its first realization) or voxel image",
    )
    p.add_argument("--shape", type=int, help="voxels per edge to voxelize a geometry")
    p.add_argument("--labels", action="store_true", help="show the cell (grain) labels")
    p.add_argument(
        "--tile",
        type=int,
        help="tile the middle sections of a periodic cell (those normal to x, y and z; the "
        "section of a planar one)",
    )
    p.add_argument("--surface", action="store_true", help="3D view of the phase-1 boundary")
    p.add_argument("--history", action="store_true", help="history of an automaton")
    p.add_argument("--kinetics", action="store_true", help="transformation kinetics (JMAK)")
    p.add_argument("--animate", help="write an animated GIF of the formation (configuration)")
    p.add_argument("--frames", type=int, default=24, help="frames of the animation")
    p.add_argument("--fps", type=int, default=8, help="frames per second of the animation")
    p.add_argument("-o", "--output", help="figure file (default: <file>_view.png)")
    p.set_defaults(func=cmd_view)


def cmd_view(args) -> int:
    """Figures of a microstructure, an image or the formation of a structure."""
    from morphogen.viz import figures

    path = Path(args.file)
    micro, cfg = _view_source(path, args.shape)
    stem = path.with_suffix("")
    if args.animate:
        if cfg is None or not hasattr(cfg.model, "evolution"):
            raise ValueError("--animate needs a configuration of an automaton or growth model")
        frames = cfg.model.evolution(cfg.domain, cfg.seed, args.frames)
        axis_frames = [np.flipud(np.take(f, f.shape[2] // 2, axis=2).T) for f in frames]
        kind = "labels" if frames[-1].dtype == np.int32 else "auto"
        figures.save_gif(axis_frames, args.animate, fps=args.fps, kind=kind)
        print(f"animation written to {args.animate} ({len(frames)} frames)")
        return 0
    if args.surface:
        fig = figures.surface_figure(micro, shape=args.shape)
    elif args.tile:
        fig = figures.tiled_figure(micro, tiles=args.tile, shape=args.shape)
    elif args.history:
        history = getattr(micro, "attributes", {}).get("history")
        if history is None:
            raise ValueError("this structure has no history (automata record one)")
        fig = figures.history_figure(history)
    elif args.kinetics:
        fig = figures.kinetics_figure(micro)
    else:
        title = micro.model.name if getattr(micro, "model", None) is not None else path.name
        fig = figures.slices_figure(micro, shape=args.shape, labels=args.labels, title=title)
    out = Path(args.output) if args.output else Path(f"{stem}_view.png")
    fig.savefig(out)
    print(f"figure written to {out}")
    return 0


def _export_source(path: Path, array: str | None):
    """The object of a file to export and the arrays of a mesh: a microstructure (.json
    geometry), a table, a tetrahedral mesh (.vtu with its point and cell arrays, .mesh)
    or a voxel image (the array ``array``, or the first one)."""
    from morphogen import io

    ext = path.suffix.lower()
    if ext == ".json":
        return io.load_microstructure(path), {}
    if ext in (".csv", ".txt", ".tsv", ".dat", ".xlsx"):
        return io.read_table(path), {}
    if ext in (".vtu", ".mesh"):
        arrays = {}
        if ext == ".vtu":
            from morphogen.io.vtk import read_vtu

            data = read_vtu(path)
            arrays = {**data["point_data"], **data["cell_data"]}
        return io.read_tet_mesh(path), arrays
    return io.load_image(path, array), {}


def _export_options(obj, arrays: dict, args, video: bool) -> dict:
    """The options of :func:`morphogen.export` given on the command line, for the kind of
    object and of output."""
    from morphogen.image import VoxelImage
    from morphogen.mesh.tetra import TetMesh
    from morphogen.models.base import Microstructure

    def given(**kw) -> dict:
        return {k: v for k, v in kw.items() if v is not None}

    size = args.size or []
    pixels = tuple(size) if len(size) == 2 else ((size[0], size[0] * 3 // 4) if size else None)
    side = max(size) if size else None
    lo, hi = args.clim or (None, None)
    clim = tuple(args.clim) if args.clim else None

    def array(name: str):
        if name not in arrays:
            raise ValueError(f"no array {name!r} in the mesh (arrays: {', '.join(arrays)})")
        return arrays[name]

    if args.particles is not None:  # one phase without its matrix, for the DEM
        if not isinstance(obj, (VoxelImage, Microstructure)):
            raise ValueError("--particles: the particles of a geometry (.json) or an image")
        options = {"particles": args.particles}
        if args.format == "yade":
            options["format"] = "yade"
        if args.tetrahedra:
            options["elements"] = "tetrahedra"
        if args.element_size is not None:
            options["size"] = args.element_size
        if isinstance(obj, Microstructure):
            options.update(given(shape=args.shape, voxel_size=args.voxel_size))
        return options
    if args.format == "yade":
        raise ValueError("--format yade: the spheres of the particles of a phase (--particles)")
    if args.tetrahedra or args.element_size is not None:
        raise ValueError("--tetrahedra, --element-size: the particles of a phase (--particles)")
    options = given(fps=args.fps, mode=args.mode, repeat=args.repeat) if video else {}
    if isinstance(obj, Microstructure):
        options.update(given(shape=args.shape, voxel_size=args.voxel_size))
    if isinstance(obj, (VoxelImage, Microstructure)) and video:
        kind = args.kind or "sections"
        options["kind"] = kind
        if kind == "sections":
            options.update(given(axis=args.axis, size=side, cmap=args.cmap, vmin=lo, vmax=hi))
        elif kind == "orthoslices":
            options.update(given(frames=args.frames, size=side, cmap=args.cmap, vmin=lo, vmax=hi))
        else:
            options.update(given(phase=args.phase, frames=args.frames, size=pixels))
    elif isinstance(obj, TetMesh) and (
        video or Path(args.output).suffix.lower() in (".png", ".tif", ".jpg")
    ):
        field = None
        if args.field:
            field = "phase" if args.field == "phase" else array(args.field)
        options.update(given(field=field, size=pixels, cmap=args.cmap, clim=clim))
        if args.field:
            options.setdefault("title", args.field)
        if video:
            kind = args.kind or ("field" if args.displacement else "turntable")
            options.update(kind=kind, **given(frames=args.frames))
            if kind == "sweep":
                options.update(given(axis=args.axis))
            elif kind == "field":
                if not args.displacement:
                    raise ValueError("--kind field: give the displacement (--displacement NAME)")
                options.update(
                    displacement=array(args.displacement),
                    **given(
                        magnification=args.magnification,
                        wave=args.wave,
                        section=tuple(args.section) if args.section else None,
                    ),
                )
    return options


def export_options(p) -> None:
    p.description = (
        "The output format follows the suffix: data (.vti, .vtu, .msh, .inp, .xdmf, "
        ".stl...), tables (.csv, .txt, .xlsx), figures (.png, .tif, .svg, .pdf, .tex: TikZ), "
        "videos (.mp4, .gif; or --format frames and a folder). With --particles PHASE, the "
        "particles of that phase without its matrix, for the discrete element method: a "
        "closed surface per particle (.stl, .obj, .vtu; .msh, Gmsh 2.2 as LMGC90 reads it, "
        "its tetrahedra with --tetrahedra), whole across periodic faces; a table (.csv, "
        ".txt, .xlsx); the spheres of a union of spheres and segments as a LAMMPS / "
        "LIGGGHTS data file (.data) or YADE's columns (--format yade)."
    )
    p.add_argument(
        "input",
        help="image, mesh (.vtu with its arrays, .mesh), geometry (.json) "
        "or table (.csv, .txt, .xlsx)",
    )
    p.add_argument("output", help="output file (its suffix chooses the format) or folder")
    p.add_argument(
        "--format",
        choices=("frames", "yade"),
        help="PNG frames in the output folder; yade: the spheres of --particles as YADE reads them",
    )
    p.add_argument(
        "--particles",
        type=int,
        metavar="PHASE",
        help="the particles of this phase without its matrix (DEM): surfaces, tables, spheres",
    )
    p.add_argument(
        "--tetrahedra",
        action="store_true",
        help="--particles in a .msh file: their tetrahedra (gmsh), not their triangles",
    )
    p.add_argument(
        "--element-size",
        type=float,
        metavar="H",
        help="--particles: their surfaces remeshed by MMG (mmgs) at triangles of this size",
    )
    p.add_argument("--array", help="array of a multi-array image")
    p.add_argument(
        "--kind",
        choices=("sections", "orthoslices", "turntable", "sweep", "field"),
        help="video: sections, orthoslices or turntable (images); turntable, sweep or field "
        "(meshes)",
    )
    p.add_argument("--axis", type=int, choices=(0, 1, 2), help="axis of sections and sweeps")
    p.add_argument("--phase", type=int, help="phase of the surface of an image (turntable)")
    p.add_argument("--field", help="array colouring a mesh ('phase': the phases)")
    p.add_argument("--displacement", help="point array displacing a mesh (kind field)")
    p.add_argument("--magnification", type=float, help="of the displacement (default: auto)")
    p.add_argument("--wave", choices=("ramp", "sine"), help="load growing or oscillating")
    p.add_argument(
        "--section",
        nargs=2,
        type=float,
        metavar=("AXIS", "FRACTION"),
        help="cut the mesh by a plane normal to AXIS at FRACTION of the box",
    )
    p.add_argument("--frames", type=int, help="number of frames")
    p.add_argument("--fps", type=float, help="frames per second")
    p.add_argument("--mode", choices=("once", "loop", "bounce"), help="once, loop, back and forth")
    p.add_argument("--repeat", type=int, help="loops of the video")
    p.add_argument("--cmap", help="matplotlib colormap (viridis, inferno, coolwarm...)")
    p.add_argument("--clim", nargs=2, type=float, metavar=("LOW", "HIGH"), help="colour range")
    p.add_argument(
        "--size", nargs="+", type=int, help="pixels: W [H] of 3D views, side of sections"
    )
    p.add_argument("--shape", type=int, help="voxels per edge to voxelize a geometry")
    p.add_argument("--voxel-size", type=float, help="voxel size to voxelize a geometry")
    p.set_defaults(func=cmd_export)


def cmd_export(args) -> int:
    """Convert a file (image, mesh, geometry, table) to another format, a figure or a
    video."""
    from morphogen.io.export import VIDEOS, export

    source = Path(args.input)
    obj, arrays = _export_source(source, args.array)
    out = Path(args.output)
    video = out.suffix.lower() in VIDEOS or args.format == "frames"
    written = export(obj, out, **_export_options(obj, arrays, args, video))
    files = written if isinstance(written, list) else [written]
    print("written to " + ", ".join(str(f) for f in files))
    return 0
