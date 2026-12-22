"""The materials, the loadings and the samples given on the command line: the options that
several commands share, declared once, and what reads them."""

from __future__ import annotations

import json
from pathlib import Path

import yaml


def material_spec(args) -> dict:
    """The materials of the phases of ``--materials`` (a file; the sources of MFront
    behaviours and the files of materials relative to it) and ``--material`` (on the
    command line), with the ``--units`` of the values of the library of materials and the
    files of materials of ``--material-library``."""
    from morphogen.config import _mfront_paths

    spec = {}
    if args.materials:
        loaded = yaml.safe_load(Path(args.materials).read_text(encoding="utf-8"))
        loaded = loaded.get("materials", loaded) if isinstance(loaded, dict) else {}
        spec.update(_mfront_paths(loaded, Path(args.materials).parent))
    for text in args.material or []:
        phase, value = parse_material(text)
        spec[phase] = value
    if not [k for k in spec if k not in ("units", "libraries")]:
        raise ValueError("give the materials of the phases (--material or --materials)")
    if args.units:
        if "units" in spec:
            raise ValueError("--units: the file of --materials gives its units already")
        spec["units"] = args.units
    if args.material_library:
        given = spec.get("libraries") or []
        spec["libraries"] = [*([given] if isinstance(given, str) else given),
                             *args.material_library]  # fmt: skip
    return spec


def material_arguments(
    p,
    material: str = "materials, as for morphogen homogenize",
    materials: str = "YAML/JSON file of the materials of the phases",
) -> None:
    """The options of the materials of the phases, read by :func:`material_spec`
    (``material``, ``materials``: the help of the first two in the words of the command)."""
    p.add_argument("--material", nargs="+", help=material)
    p.add_argument("--materials", help=materials)
    p.add_argument(
        "--units",
        help="the units in which the library of materials gives the values of the materials "
        "named (SI by default; GPa: the moduli in GPa, the rest in SI; 'MPa mm': the stresses "
        "in MPa and the lengths in mm), those of the values given by hand",
    )
    p.add_argument(
        "--material-library",
        action="append",
        help="a file (or folder) of materials of one's own added to the library of materials "
        "(repeatable)",
    )


def parse_material(text: str):
    """``PHASE=void``, ``PHASE=NAME`` (a material of the library of materials),
    ``PHASE=NAME,key:value,...`` (one with values of its own) or ``PHASE=key:value,...``
    (young, poisson, bulk, shear, conductivity, expansion, density,
    electrical_conductivity, permittivity, permeability, diffusivity; crystals:
    ``cubic:c11/c12/c44``, ``hexagonal:c11/c12/c13/c33/c44``, conductivities
    ``k1/k2/k3``)."""
    phase, sep, spec = text.partition("=")
    if not sep:
        raise ValueError(
            f"--material {text!r}: expected PHASE=void, PHASE=NAME (of the library) or "
            "PHASE=young:...,poisson:..."
        )
    spec = spec.strip()
    if spec.lower() == "void":
        return phase.strip(), "void"
    items = [item for item in spec.split(",") if item.strip()]
    name = None
    if items and ":" not in items[0]:  # a material of the library
        name = items.pop(0).strip()
        if not items:
            return phase.strip(), name
    values = {} if name is None else {"library": name}
    for item in items:
        key, sep, value = item.partition(":")
        if not sep:
            raise ValueError(f"--material {text!r}: items are key:value (after the name)")
        try:
            numbers = [float(v) for v in value.split("/")]
        except ValueError:
            raise ValueError(f"--material {text!r}: {key.strip()}: numbers") from None
        values[key.strip()] = numbers[0] if len(numbers) == 1 else numbers
    return phase.strip(), values


def loading_arguments(p, loading: str, path: str, paths: str = "", *, single=False) -> None:
    """The options of the loadings and of the loading paths of a command, with their help;
    each value may have a name (:func:`named`). ``paths``: also a file of paths, read with
    ``--path`` by :func:`loading_paths`. ``single``: one value for each use of an option, for
    a command whose sample may follow it on the line."""
    values = {"action": "append"} if single else {"nargs": "+"}
    p.add_argument("--loading", metavar="[NAME:] COMPONENTS", help=loading, **values)
    p.add_argument("--path", metavar="[NAME:] ITEMS", help=path, **values)
    if paths:
        p.add_argument("--paths", help=paths)


def named(option: str, texts) -> dict[str, str]:
    """The values ``NAME: text`` of ``--loading`` or ``--path`` by name (``loading1``,
    ``path2``... for those without one)."""
    out = {}
    for k, text in enumerate(texts or (), start=1):
        name, sep, rest = text.partition(":")
        name, rest = (name.strip(), rest) if sep else (f"{option}{k}", text)
        if name in out:
            raise ValueError(f"--{option}: two are named {name!r}, give each its name")
        out[name] = rest
    return out


def loading_paths(args) -> dict:
    """The loading paths of ``--paths`` (a file) and ``--path`` by name."""
    from morphogen.homogenization import LoadingPath

    paths = {}
    if args.paths:
        loaded = yaml.safe_load(Path(args.paths).read_text(encoding="utf-8"))
        loaded = loaded.get("paths", loaded) if isinstance(loaded, dict) else None
        if not isinstance(loaded, dict):
            raise ValueError("--paths: a YAML/JSON file mapping names to loading paths")
        paths.update({str(k): LoadingPath.from_spec(v) for k, v in loaded.items()})
    paths.update({k: LoadingPath.parse(v) for k, v in named("path", args.path).items()})
    return paths


#: The options that :func:`homogenization_sample` reads
SAMPLE_OPTIONS = {
    "array": {"help": "array name in multi-array image files"},
    "size": {"type": float, "help": "element size of the conforming mesh (.json)"},
    "voxels": {
        "type": int,
        "help": "FFT solver on an image of N voxels per edge of the geometry (.json) instead of "
        "a conforming mesh",
    },
    "hausdorff": {"type": float, "help": "Hausdorff distance of the interface mesh"},
    "mesh_method": {
        "choices": ("auto", "exact", "grid"),
        "default": "auto",
        "help": "conforming mesh of the exact geometry, without a grid (cells, convex pieces or "
        "adaptive level set), or of the level set sampled on a background grid; auto "
        "(default): exact when the model has an exact geometry, the grid otherwise",
    },
    "min_feature": {
        "type": float,
        "help": "tessellations: features of the cells smaller than this length are removed "
        "before meshing (default size / 4; 0 keeps the exact cells)",
    },
    "cells": {
        "choices": ("whole", "box"),
        "default": "whole",
        "help": "periodic tessellations: mesh the whole grains, periodized at the design "
        "(default), or the grains cut by the faces of the box",
    },
    "order": {
        "type": int,
        "choices": (1, 2),
        "default": 2,
        "help": "elements of the conforming mesh: 10-node tetrahedra (2, default) or 4-node "
        "ones (1)",
    },
    "mesh_phases": {
        "choices": ("auto", "all", "solid", "matrix"),
        "default": "auto",
        "help": "the phases meshed: all but the voids (auto, default), all of them, phase 1 "
        "alone (solid) or phase 0 alone (matrix)",
    },
    "periodic": {
        "action": "store_true",
        "default": False,
        "help": "a periodic mesh (.vtu, .mesh)",
    },
    "plane": {
        "choices": ("generalized", "strain"),
        "help": "the finite elements of the plane on triangles: generalized plane strain (the "
        "anti-plane fluctuation free) or plane strain; a geometry (.json) is then meshed in "
        "its plane z (by default for the columnar grains of coplanar germs, generalized)",
    },
    "z": {
        "type": float,
        "help": "with --plane: the height of the section of a geometry (default: the middle "
        "of its box)",
    },
}


def sample_arguments(p, *shown: str, texts: dict | None = None, **fixed) -> None:
    """The options of the sample of a command: those of :data:`SAMPLE_OPTIONS` that it shows,
    in this order (``texts``: their help in the words of the command); each of the others
    has the value of ``fixed``, or its default."""
    for name in shown:
        options = SAMPLE_OPTIONS[name]
        text = (texts or {}).get(name, options.get("help"))
        p.add_argument("--" + name.replace("_", "-"), **{**options, "help": text})
    hidden = {n: o.get("default") for n, o in SAMPLE_OPTIONS.items() if n not in shown}
    p.set_defaults(**{**hidden, **fixed})


def homogenization_sample(args, materials, plane: bool = False):
    """Mesh or image to homogenize: a geometry (.json) is meshed conformingly, a
    tetrahedral mesh (.vtu, .mesh) is used as is (finite elements), an image is solved
    by FFT. The voids of a geometry are left out of its mesh (``--mesh-phases auto``), but
    for the flow through its pores (``hydraulic_permeability``). With ``plane`` (the
    homogenizations), a geometry is meshed in its plane when ``--plane`` asks it or it is a
    tessellation of coplanar germs (columnar grains), and a mesh of the plane (.vtu, .mesh
    of triangles) is read as such."""
    from morphogen import io
    from morphogen.config import MeshSpec, default_mesh
    from morphogen.homogenization.materials import any_oriented
    from morphogen.mesh.conforming import conforming_mesh
    from morphogen.mesh.triangles import planar_tessellation, plane_mesh

    path = Path(args.sample)
    ext = path.suffix.lower()
    if ext == ".json":
        micro = io.load_microstructure(path)
        if args.voxels is not None:
            # FFT on the image of the geometry; crystals turned by its grains
            image = micro.voxelize(args.voxels)
            orientations = getattr(micro, "orientations", None)
            if orientations is not None and any_oriented(materials):
                labels = micro.labels(grid=image.grid())
                return image, {"grains": labels, "orientations": orientations}
            return image, {}
        size, hausdorff, light = args.size, args.hausdorff, {}
        if size is None:  # finite elements by default: the voxels are the last resort
            spec = default_mesh(micro.domain)
            size, light = spec.size, {"min_size": spec.min_size}
            hausdorff = spec.hausdorff if hausdorff is None else hausdorff
        flows = "hydraulic_permeability" in (getattr(args, "property", None) or [])
        voids = set() if flows else {k for k, m in materials.items() if m.void}
        phases = MeshSpec(size, phases=args.mesh_phases).kwargs(voids, micro)["phases"]
        periodic = True if args.periodic else None
        if plane and (getattr(args, "plane", None) is not None or planar_tessellation(micro)):
            extra = dict(light)
            if getattr(args, "z", None) is not None:
                extra["z"] = args.z
            if args.min_feature is not None:
                extra["min_feature"] = args.min_feature
            mesh = plane_mesh(micro, size=size, hausdorff=hausdorff, order=args.order,
                              phases=phases, periodic=periodic, **extra)  # fmt: skip
            return mesh, {}
        extra = dict(light)
        if args.min_feature is not None:
            extra["min_feature"] = args.min_feature
        mesh = conforming_mesh(
            micro,
            size=size,
            hausdorff=hausdorff,
            order=args.order,
            phases=phases,
            periodic=periodic,
            cells=args.cells,
            method=args.mesh_method,
            **extra,
        )
        return mesh, {}
    if ext in (".vtu", ".mesh"):
        periodic = True if args.periodic else None
        if plane:
            try:
                return io.read_tet_mesh(path, periodic=periodic), {}
            except ValueError:  # triangles of the plane
                return io.read_tri_mesh(path, periodic=periodic), {}
        return io.read_tet_mesh(path, periodic=periodic), {}
    image = io.load_image(path, name=args.array)
    if args.periodic:
        image.periodic = True
    return image, {}


def realization(path: Path, seed: int | None, realization: int):
    """A realization of a file and its configuration: a geometry (.json, as ``morphogen
    run`` writes them; None) or a configuration, that of the number ``realization`` in its
    run (``seed``: the configuration's when None)."""
    from morphogen import parallel
    from morphogen.config import load_config
    from morphogen.models.base import Microstructure

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "kind" in data:
            if seed is not None or realization:
                raise ValueError("--seed, --realization: the realizations of a configuration")
            return Microstructure.from_dict(data), None
    cfg = load_config(path)
    if realization < 0:
        raise ValueError("--realization: an index from 0")
    if seed is not None:
        cfg.seed = seed
    return cfg.model.generate(*parallel.realization(cfg, realization)), cfg
