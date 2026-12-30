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

Every package of the library is reached from ``mg``: those above at once, the others
(``mg.behaviours``, ``mg.fracture``, ``mg.contact``, ...) on first use.
:mod:`morphogen.architecture` maps them: their layers, what each does, the stages of a
study (``morphogen map`` prints it).
"""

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
from morphogen._version import __version__
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.io.export import export
from morphogen.models import get_model, list_models, model_from_config
from morphogen.settings import set_num_threads

#: The packages and modules loaded on first use (``mg.behaviours``): the public ones of
#: :mod:`morphogen.architecture` that ``import morphogen`` does not load at once
_LAZY = (
    "architecture",
    "beams",
    "behaviours",
    "benchmarks",
    "config",
    "contact",
    "continua",
    "coupling",
    "doctor",
    "dynamics",
    "fracture",
    "gpu",
    "iga",
    "image",
    "imaging",
    "interop",
    "kirigami",
    "laminates",
    "laser",
    "lattices",
    "learning",
    "micromorphic",
    "optimization",
    "parallel",
    "pipeline",
    "primitives",
    "results",
    "seeding",
    "shells",
    "settings",
    "snapping",
    "stopping",
    "structures",
    "symmetry",
    "theory",
    "validation",
    "variants",
    "viz",
)


def __getattr__(name: str):
    """``mg.behaviours`` and the other packages of :data:`_LAZY`, imported on first use."""
    if name in _LAZY:
        import importlib

        module = importlib.import_module(f"morphogen.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'morphogen' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))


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
