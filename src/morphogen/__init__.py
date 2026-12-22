"""morphoGen: morphological modelling and generation of virtual microstructures.

Typical use::

    import morphogen as mg

    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    micro = model.generate(mg.Domain.cube(20.0), seed=1)   # explicit ("vector") geometry
    image = micro.voxelize(shape=128)                        # phase image (uint8)
    print(mg.analysis.volume_fraction(image), model.theory()["volume_fraction"])
    mg.io.save_image(image, "spheres.vti")

    mesh = mg.mesh.conforming_mesh(micro, size=0.5)         # conforming tetrahedra (MMG)
    materials = {0: mg.homogenization.Material(young=1.0, poisson=0.3),
                 1: mg.homogenization.Material(young=10.0, poisson=0.3)}
    results = mg.homogenization.homogenize(mesh, materials, bcs=["kubc", "periodic"])

    # or the materials of the library of materials, by their names (moduli in GPa)
    materials = {0: mg.library.material("epoxy", "GPa"),
                 1: mg.library.material("e_glass", "GPa")}

    # behaviours assembled from bricks, identified on tests (morphogen.behaviours)
    law = mg.behaviours.Behaviour.from_formula("spring(200e3) - (slider(250) | spring(2e3))")

Every package of the library is reached from ``mg`` (``mg.models``, ``mg.fracture``, ...)
and loaded on first use: ``import morphogen`` alone loads none of them.
:mod:`morphogen.architecture` maps them: their layers, what each does, the stages of a
study (``morphogen map`` prints it).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from morphogen._version import __version__

if TYPE_CHECKING:  # what editors and type checkers read; Python loads them on first use
    from morphogen import (
        analysis,
        automata,
        design,
        distributions,
        homogenization,
        io,
        library,
        mesh,
        models,
        morphology,
        orientations,
        printing,
        rve,
        texture,
    )
    from morphogen.domain import Domain, Grid
    from morphogen.image import VoxelImage
    from morphogen.io.export import export
    from morphogen.models import get_model, list_models, model_from_config
    from morphogen.settings import set_num_threads

#: The names of ``__all__`` that are not packages, and the modules they come from
_NAMES = {
    "Domain": "morphogen.domain",
    "Grid": "morphogen.domain",
    "VoxelImage": "morphogen.image",
    "export": "morphogen.io.export",
    "get_model": "morphogen.models",
    "list_models": "morphogen.models",
    "model_from_config": "morphogen.models",
    "set_num_threads": "morphogen.settings",
}


def __getattr__(name: str):
    """``mg.models``, ``mg.fracture``... (every package and module of the library) and the
    names of :data:`_NAMES` (``mg.Domain``), loaded on first use."""
    from importlib import import_module
    from importlib.util import find_spec

    if name in _NAMES:
        found = getattr(import_module(_NAMES[name]), name)
    elif not name.startswith("_") and find_spec(f"morphogen.{name}") is not None:
        found = import_module(f"morphogen.{name}")
    else:
        raise AttributeError(f"module 'morphogen' has no attribute {name!r}")
    globals()[name] = found
    return found


def __dir__() -> list[str]:
    from pkgutil import iter_modules

    modules = {m.name for m in iter_modules(__path__) if not m.name.startswith("_")}
    return sorted(set(globals()) | set(_NAMES) | modules)


__all__ = [
    "Domain",
    "Grid",
    "VoxelImage",
    "__version__",
    "analysis",
    "automata",
    "design",
    "distributions",
    "export",
    "get_model",
    "homogenization",
    "io",
    "library",
    "list_models",
    "mesh",
    "model_from_config",
    "models",
    "morphology",
    "orientations",
    "printing",
    "rve",
    "set_num_threads",
    "texture",
]
