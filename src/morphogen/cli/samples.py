"""The samples and materials given on the command line, for the commands that compute them."""

from __future__ import annotations

import json
from pathlib import Path

import yaml


def material_spec(args) -> dict:
    """The materials of the phases of ``--materials`` (a file; the sources of MFront
    behaviours and the files of materials relative to it) and ``--material`` (on the
    command line), with the ``--units`` of the values of the library of materials and the
    files of materials of ``--library``."""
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
    if getattr(args, "units", None):
        if "units" in spec:
            raise ValueError("--units: the file of --materials gives its units already")
        spec["units"] = args.units
    if getattr(args, "material_library", None):
        given = spec.get("libraries") or []
        spec["libraries"] = [*([given] if isinstance(given, str) else given),
                             *args.material_library]  # fmt: skip
    return spec


def library_arguments(p) -> None:
    """The options of the library of materials of a command that takes ``--material``."""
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


def homogenization_sample(args, materials, plane: bool = False):
    """Mesh or image to homogenize: a geometry (.json) is meshed conformingly, a
    tetrahedral mesh (.vtu, .mesh) is used as is (finite elements), an image is solved
    by FFT. With ``plane`` (the homogenizations), a geometry is meshed in its plane when
    ``--plane`` asks it or it is a tessellation of coplanar germs (columnar grains), its
    pores with its solid for their flow (``hydraulic_permeability``), and a mesh of the
    plane (.vtu, .mesh of triangles) is read as such."""
    from morphogen import io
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
            from morphogen.config import default_mesh

            spec = default_mesh(micro.domain)
            size, light = spec.size, {"min_size": spec.min_size}
            hausdorff = spec.hausdorff if hausdorff is None else hausdorff
        phases = args.mesh_phases
        if phases == "auto":
            phases = "solid" if any(m.void for m in materials.values()) else "all"
        periodic = True if args.periodic else None
        if plane and (getattr(args, "plane", None) is not None or planar_tessellation(micro)):
            extra = dict(light)
            flows = "hydraulic_permeability" in (getattr(args, "property", None) or [])
            if args.mesh_phases == "auto" and flows:
                phases = "all"  # the flow through the pores: meshed with the solid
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
    run`` writes them; None) or a configuration, whose model is realized in its domain as
    the realization ``realization`` of its batch run (``seed``: the configuration's when
    None)."""
    from morphogen.config import load_config
    from morphogen.models.base import Microstructure
    from morphogen.seeding import derive_seed

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "kind" in data:
            if seed is not None or realization:
                raise ValueError("--seed, --realization: the realizations of a configuration")
            return Microstructure.from_dict(data), None
    cfg = load_config(path)
    if realization < 0:
        raise ValueError("--realization: an index from 0")
    seed = cfg.seed if seed is None else seed
    return cfg.model.generate(cfg.domain, derive_seed(seed, realization)), cfg
