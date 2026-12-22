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

Every package of the library and its modules are reached from ``mg`` (``mg.models``,
``mg.fracture``, ``mg.analysis.printability``...).
:mod:`morphogen.architecture` maps them: their layers, what each does, the stages of a
study (``morphogen map`` prints it).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from morphogen import _lazy
from morphogen._version import __version__

if TYPE_CHECKING or not _lazy.in_a_command():  # (a command loads the packages that it uses)
    from morphogen import (  # noqa: F401
        analysis,
        architecture,
        automata,
        beams,
        behaviours,
        benchmarks,
        config,
        contact,
        continua,
        coupling,
        design,
        distributions,
        doctor,
        domain,
        dynamics,
        fracture,
        gpu,
        homogenization,
        iga,
        image,
        imaging,
        interop,
        io,
        kirigami,
        laminates,
        laser,
        lattices,
        learning,
        library,
        mesh,
        micromorphic,
        models,
        morphology,
        optimization,
        orientations,
        parallel,
        pipeline,
        primitives,
        printing,
        results,
        rve,
        seeding,
        settings,
        shells,
        stopping,
        structures,
        symmetry,
        texture,
        theory,
        units,
        validation,
        variants,
        viz,
    )
    from morphogen.domain import Domain, Grid
    from morphogen.image import VoxelImage
    from morphogen.io.export import export
    from morphogen.models import get_model, list_models, model_from_config
    from morphogen.settings import set_num_threads

#: The names of ``__all__`` that are not modules, and the modules that a command loads for them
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

__getattr__, __dir__ = _lazy.attributes(__name__, _NAMES)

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
