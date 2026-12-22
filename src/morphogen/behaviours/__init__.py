"""Constitutive behaviours assembled from elementary bricks, and their identification.

The bricks (:mod:`morphogen.behaviours.bricks`) are those of the books of Lemaitre &
Chaboche (1990) and of Besson, Cailletaud, Chaboche, Forest & Blétry (2010): an
elasticity, inelastic mechanisms (a criterion, an initial yield stress, isotropic and
kinematic hardening terms, a flow rule), Kelvin units and dashpots. They are put together
by the user, in Python, in a configuration file or as a rheological formula of springs,
dashpots and sliders (:mod:`morphogen.behaviours.rheology`), and every assembly is
integrated by the same compiled kernels (:mod:`morphogen.behaviours.engine`): at the
points of the solvers of :mod:`morphogen.homogenization` (a :class:`~morphogen.
homogenization.Material` with ``bricks``) and at the material points of the tests
(:mod:`morphogen.behaviours.experiments`: tension, cycles, creep, relaxation, any path).

The parameters, and the bricks themselves, are identified from one or several series of
data (:mod:`morphogen.behaviours.calibration`): least squares on the curves
(:func:`calibrate`), and a search of the assembly that explains them with the fewest
parameters (:func:`discover`, by an information criterion).

The modules, from the bricks to their identification:

========================  ===============================================================
:mod:`~.bricks`           the bricks, their assembly (:class:`Behaviour`) and its tables
:mod:`~.rheology`         formulas of springs, dashpots and sliders, and their drawings
:mod:`~.engine`           the compiled integration (implicit, Newton, consistent tangent)
:mod:`~.points`           the seam with the solvers of :mod:`morphogen.homogenization`
:mod:`~.experiments`      the tests of a material point, from functions or data files
:mod:`~.calibration`      the identification of the parameters and of the bricks
========================  ===============================================================

Typical use::

    from morphogen.behaviours import (ArmstrongFrederick, Behaviour, Isotropic, Mechanism,
                                      Norton, Voce, Experiment, calibrate, tension)

    law = Behaviour.chain(Isotropic(200e3, 0.3), [
        Mechanism(250, flow=Norton(100, 8), isotropic=[Voce(100, 10)],
                  kinematic=[ArmstrongFrederick(50e3, 400)])])
    curve = tension(strain=0.05, rate=1e-3).run(law)        # the response to a test
    fit = calibrate(law, [Experiment.from_csv("test.csv")], free=["R0", "Q1", "b1"])
    print(fit.table())

    law = Behaviour.from_formula("spring(200e3) - (slider(250) | spring(2e3))")
"""

from morphogen import _lazy
from morphogen.behaviours.bricks import (
    CRITERIA,
    FLOWS,
    ISOTROPIC,
    KINEMATIC,
    Anisotropic,
    ArmstrongFrederick,
    Behaviour,
    BurletCailletaud,
    Chain,
    Compiled,
    Cubic,
    Dashpot,
    DoubleNorton,
    DragHardening,
    DruckerPrager,
    EvolvingRecovery,
    Garofalo,
    Hill,
    Isotropic,
    Kelvin,
    Linear,
    Mechanism,
    Mises,
    Norton,
    NortonExp,
    OhnoWang,
    Plastic,
    Power,
    Prager,
    ShearBulk,
    StrainHardening,
    Table,
    Voce,
    elasticity_from_config,
    mechanism_from_config,
)
from morphogen.behaviours.calibration import Calibration, Discovery, calibrate, discover
from morphogen.behaviours.experiments import (
    Experiment,
    Response,
    creep,
    cyclic,
    history,
    relaxation,
    shear,
    tension,
)

__all__ = [
    "CRITERIA",
    "FLOWS",
    "ISOTROPIC",
    "KINEMATIC",
    "Anisotropic",
    "ArmstrongFrederick",
    "Behaviour",
    "BurletCailletaud",
    "Calibration",
    "Chain",
    "Compiled",
    "Cubic",
    "Dashpot",
    "Discovery",
    "DoubleNorton",
    "DragHardening",
    "DruckerPrager",
    "EvolvingRecovery",
    "Experiment",
    "Garofalo",
    "Hill",
    "Isotropic",
    "Kelvin",
    "Linear",
    "Mechanism",
    "Mises",
    "Norton",
    "NortonExp",
    "OhnoWang",
    "Plastic",
    "Power",
    "Prager",
    "Response",
    "ShearBulk",
    "StrainHardening",
    "Table",
    "Voce",
    "calibrate",
    "creep",
    "cyclic",
    "discover",
    "elasticity_from_config",
    "history",
    "mechanism_from_config",
    "relaxation",
    "shear",
    "tension",
]

__getattr__, __dir__ = _lazy.attributes(__name__)
