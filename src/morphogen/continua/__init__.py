"""Generalized continua: Cosserat, microstretch, microstrain, micromorphic and second
gradient media, their finite elements, their crystal plasticity and their homogenization.

* :mod:`morphogen.continua.theories`: the kinematics of each theory (degrees of freedom,
  strain measures as linear maps of the primary gradients ``∇u``, ``φ``, ``∇φ``), in space
  and in plane strain;
* :mod:`morphogen.continua.elasticity`: their linear elastic laws, isotropic (Forest 2006,
  tables 2.1 to 2.3; Mindlin 1964; Eringen 1990) or of any symmetry;
* :mod:`morphogen.continua.space` and :mod:`morphogen.continua.problem`: mixed finite
  elements (quadratic displacements, linear generalized degrees of freedom) on triangles
  and tetrahedra, prescribed, periodic and macroscopic conditions, the second gradient by
  penalty or Lagrange multipliers;
* :mod:`morphogen.continua.analytical`: closed-form solutions, the references of the
  elements (sheared layers, the hole of Kaloni & Ariman, the torsion of Gauthier &
  Jahsman, the spectral layers of every theory);
* :mod:`morphogen.continua.plasticity` and :mod:`morphogen.continua.laminate`: Cosserat and
  micromorphic crystal plasticity of the plane, the laminate of Forest (2006, table 2.4)
  and its size effects;
* :mod:`morphogen.continua.homogenization` and :mod:`morphogen.continua.estimates`: the
  schemes of Forest (2006, figure 5.1) on periodic cells (asymptotic and polynomial,
  towards and from generalized continua), bounds and self-consistent estimates;
* :mod:`morphogen.continua.meshes`: the meshes of the benchmarks.
"""

from morphogen.continua.analytical import (
    cosserat_hole_concentration,
    cosserat_shear_layer,
    cosserat_torsion_rigidity,
    layer_solution,
    second_gradient_shear_layer,
)
from morphogen.continua.elasticity import (
    CauchyElasticity,
    CosseratElasticity,
    Elasticity,
    GeneralElasticity,
    MicromorphicElasticity,
    MicrostrainElasticity,
    MicrostretchElasticity,
    SecondGradientElasticity,
    second_gradient_matrix_2d,
)
from morphogen.continua.estimates import (
    dykhne,
    hashin_shtrikman,
    mori_tanaka,
    self_consistent,
    voigt_reuss,
)
from morphogen.continua.homogenization import (
    SCHEMES,
    EffectiveLaw,
    StrainGradientTensors,
    effective_stiffness,
    generalized_cell,
    strain_gradient,
)
from morphogen.continua.laminate import cosserat_laminate, micromorphic_laminate, size_effect
from morphogen.continua.plasticity import PlasticPath, PlasticProblem, SlipCrystal
from morphogen.continua.problem import GeneralizedProblem, Solution
from morphogen.continua.space import GeneralizedSpace
from morphogen.continua.theories import THEORIES, Theory, theory

__all__ = [
    "SCHEMES",
    "THEORIES",
    "CauchyElasticity",
    "CosseratElasticity",
    "EffectiveLaw",
    "Elasticity",
    "GeneralElasticity",
    "GeneralizedProblem",
    "GeneralizedSpace",
    "MicromorphicElasticity",
    "MicrostrainElasticity",
    "MicrostretchElasticity",
    "PlasticPath",
    "PlasticProblem",
    "SecondGradientElasticity",
    "SlipCrystal",
    "Solution",
    "StrainGradientTensors",
    "Theory",
    "cosserat_hole_concentration",
    "cosserat_laminate",
    "cosserat_shear_layer",
    "cosserat_torsion_rigidity",
    "dykhne",
    "effective_stiffness",
    "generalized_cell",
    "hashin_shtrikman",
    "layer_solution",
    "micromorphic_laminate",
    "mori_tanaka",
    "second_gradient_matrix_2d",
    "second_gradient_shear_layer",
    "self_consistent",
    "size_effect",
    "strain_gradient",
    "theory",
    "voigt_reuss",
]
