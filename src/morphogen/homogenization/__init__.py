"""Computational homogenization: apparent properties of volume elements.

Two solvers, chosen by the representation of the sample:

* finite elements on conforming tetrahedral meshes of the implicit morphologies
  (:func:`morphogen.mesh.conforming.conforming_mesh`), with kinematic (``kubc``),
  mixed, periodic or static (``subc``) boundary conditions;
* an FFT-preconditioned solver on voxel images, with periodic conditions, or kinematic ones
  for images that are not periodic (:mod:`morphogen.homogenization.voxel_kubc`);
* extended finite elements on a regular grid cut by the level set of the morphology
  (:mod:`morphogen.homogenization.xfem`), with periodic conditions: no mesher, no stairs;
* finite elements of the plane on triangular meshes of the structures invariant across it
  (:mod:`morphogen.homogenization.plane`), with kinematic, periodic or static conditions, or
  between two grips in plane stress, in small or large displacements, with the Poisson's
  ratio between marks (:mod:`morphogen.homogenization.plane_specimens`);
* the periodic element (:class:`PeriodicElement`): the mesh of one cell of any shape (a
  box, a parallelogram of an oblique lattice, whole grains), its nodes linked by the
  periods of its lattice (:mod:`morphogen.mesh.periodic`), the macroscopic gradients or
  their duals as degrees of freedom of the element: the effective law, any mixed
  loading in strain and stress, the couplings, and loading paths;
* finite elements of the cell of a plate periodic in its plane, through its thickness
  (:mod:`morphogen.homogenization.plates`): its stiffness of Kirchhoff and Love, and the
  Bloch waves of the cell (:func:`~morphogen.homogenization.bloch.plate_band_structure`).

The Bloch waves of a cell are those of its natural state
(:func:`~morphogen.homogenization.bloch.band_structure`) or of a state that a load has
brought it to in finite strains (:mod:`morphogen.homogenization.loaded_waves`).
Under a harmonic excitation the viscoelastic phases have complex moduli
(:mod:`morphogen.homogenization.harmonic`), and the homogenized medium attenuates its
waves (:mod:`morphogen.homogenization.attenuation`: the plane waves of its complex
stiffness, and the damped Bloch waves of the cell that also scatter).

All solve linear elasticity (with thermal expansion) and the transport phenomena of a
scalar potential: heat and electrical conduction, dielectrics, magnetostatics and
diffusion (:data:`~morphogen.homogenization.materials.TRANSPORT`). The strong couplings
between these physics (piezoelectricity, piezomagnetism, magneto-electro-elasticity,
thermoelectricity) are solved field by field together on voxel images
(:mod:`morphogen.homogenization.coupled`). The effective conductivity of a voxel medium,
or of a finer one through its inner and outer media, has guaranteed bounds
(:mod:`morphogen.homogenization.guaranteed`): the energies of trilinear temperatures and of
fluxes free of divergence, each integrated exactly.

Materials may yield (von Mises elasto-(visco)plasticity, :class:`Plasticity`), slip
on the systems of their lattice (crystal plasticity of Méric and Cailletaud, or by the
densities of the dislocations and the temperature, :class:`Dislocations`:
:class:`CrystalPlasticity`), relax (:class:`Viscoelasticity`), stretch as rubbers
(:class:`Hyperelasticity`) or soften (:class:`Damage`): loading paths
(:class:`LoadingPath`) are then followed in
time, in small or finite strains, with the macroscopic strain components as degrees of
freedom (the periodic element): by finite elements (:class:`NonlinearFEProblem`) or by
the FFT solver of voxel images (:class:`NonlinearFFTProblem`); :func:`simulate_point`
integrates a material point. The stresses of the points along a cycle of a path are
judged by criteria of multiaxial fatigue (:mod:`morphogen.homogenization.fatigue`:
Crossland, Sines, Dang Van, Findley, Matake), at their limits or in finite life from S–N
curves (:mod:`morphogen.homogenization.sn_curves`, fitted to tests whose run-outs are kept;
with a fatigue limit of each specimen,
:mod:`morphogen.homogenization.random_fatigue_limit`), or from their strains where they
yield (:mod:`morphogen.homogenization.strain_life`: Smith–Watson–Topper, Fatemi–Socie,
Brown–Miller), read over a critical distance where the stress peaks over a small volume
(:mod:`morphogen.homogenization.critical_distance`), and those of a path by the criterion
of cleavage of Beremin (:mod:`morphogen.homogenization.beremin`: the Weibull stress).
The pores of a scan, taken for cracks, give the one that breaks a specimen and the S–N curve
of the porous alloy (:mod:`morphogen.homogenization.pore_fatigue`: Murakami, El Haddad).
The largest stress of each point of a cell over all the macroscopic loadings is an
eigenvalue (:func:`worst_stress`). The moduli of whole lists of pixelated cells come at once
from their quadrants (:func:`pixel_moduli`).
The slip of a cycle ranks the grains of a polycrystal by fatigue indicator parameters, whose
highest values follow the laws of extremes
(:mod:`morphogen.homogenization.fatigue_indicators`). The elastic stress of each grain of a
polycrystal follows from its orientation and its neighbours without a full-field computation
(:class:`Polycrystal`).
Cells, plates and frames of rigid and perfectly plastic phases have their domains of
strength bracketed by a static and a kinematic bound, by cone programs
(:mod:`morphogen.homogenization.limit_analysis`).
The yield stress of a textured polycrystal lies between those of Sachs and Taylor
(:mod:`morphogen.homogenization.polycrystal_yield`).

Typical use::

    from morphogen.homogenization import Material, VOID, homogenize
    from morphogen.mesh import conforming_mesh

    mesh = conforming_mesh(micro, size=0.4, phases="solid")
    materials = {0: VOID, 1: Material(young=210e3, poisson=0.3, conductivity=100)}
    results = homogenize(mesh, materials, bcs=["kubc", "mixed"],
                         properties=["bulk_modulus", "shear_modulus", "conductivity"])
    results["bulk_modulus.kubc"].value
"""

from morphogen.homogenization.absorption import EnergyAbsorption, energy_absorption
from morphogen.homogenization.acoustics import (
    absorption,
    acoustic_parameters,
    equivalent_fluid,
    surface_absorption,
)
from morphogen.homogenization.apparent import (
    PROPERTIES,
    TENSORS,
    Apparent,
    Response,
    apparent_bulk_modulus,
    apparent_conductivity,
    apparent_shear_modulus,
    conductivity_tensor,
    homogenize,
    isotropic_projection,
    isotropy_errors,
    make_problem,
    stiffness_tensor,
    thermal_expansion,
)
from morphogen.homogenization.attenuation import (
    BlochAttenuation,
    WaveAttenuation,
    bloch_attenuation,
    laminate_bloch,
    plane_waves,
    wave_attenuation,
)
from morphogen.homogenization.beam_buckling import BeamBuckling, beam_buckling
from morphogen.homogenization.beam_sections import (
    BeamProblem,
    beam_stiffness,
    section_stiffness,
)
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.beremin import Beremin, path_beremin
from morphogen.homogenization.bifurcation import (
    Bifurcation,
    PathBifurcation,
    path_bifurcation,
    post_bifurcation,
)
from morphogen.homogenization.bloch import (
    BandStructure,
    band_structure,
    brillouin_path,
    laminate_waves,
    long_wavelength_speeds,
    plate_band_structure,
    scalar_band_structure,
)
from morphogen.homogenization.bounds import bounds
from morphogen.homogenization.column_collapse import (
    AxialBending,
    ColumnCollapse,
    FoldingPath,
    column_collapse,
    column_strength,
    folding_height,
    folding_path,
    held_offset,
)
from morphogen.homogenization.core import (
    BOUNDARY_CONDITIONS,
    Loading,
    PhaseStatistics,
    Solution,
    boundary_condition,
)
from morphogen.homogenization.coupled import (
    CoupledProblem,
    Coupling,
    coupled_problem,
    coupled_tensors,
    piezoelectric_ceramic,
)
from morphogen.homogenization.crushing import (
    Absorber,
    CrushMeasures,
    HybridComparison,
    compare_hybrid,
    crush_measures,
    mass_exponent,
    stated_measures,
)
from morphogen.homogenization.crystal import CrystalPlasticity
from morphogen.homogenization.dislocations import Dislocations
from morphogen.homogenization.dynamic_density import DynamicDensity, dynamic_density
from morphogen.homogenization.fatigue import (
    Crossland,
    DangVan,
    Findley,
    FiniteLife,
    Matake,
    Sines,
    fatigue,
    path_fatigue,
    stress_amplitude,
)
from morphogen.homogenization.fe import FEElasticProblem, FEThermalProblem
from morphogen.homogenization.fft import FFTElasticProblem, FFTThermalProblem
from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
from morphogen.homogenization.filling import DeformedCell, FilledCell
from morphogen.homogenization.flow import permeability_tensor, stokes_flow
from morphogen.homogenization.frames import Frame, SpaceFrame
from morphogen.homogenization.graded_crushing import (
    CrushLayer,
    GradedDesign,
    StackCurve,
    graded_design,
    stack_curve,
)
from morphogen.homogenization.guaranteed import (
    ConductivityBounds,
    conductivity_bounds,
    guaranteed_conductivity,
    inner_outer,
)
from morphogen.homogenization.laws import (
    Damage,
    Hyperelasticity,
    Viscoelasticity,
    fit_hyperelasticity,
)
from morphogen.homogenization.layer_strains import LayerStrains, layer_strains
from morphogen.homogenization.limit_analysis import (
    FrameLimitAnalysis,
    LimitAnalysis,
    LimitCell,
)
from morphogen.homogenization.loaded_waves import (
    LoadedBands,
    LoadedCell,
    loaded_band_structure,
    loaded_cell,
)
from morphogen.homogenization.localization import GrainFields, Polycrystal
from morphogen.homogenization.materials import VOID, Material, materials_from_config
from morphogen.homogenization.mesh_flow import mesh_permeability
from morphogen.homogenization.nonlinear import KINEMATICS, NonlinearFEProblem, simulate_point
from morphogen.homogenization.ntfa import NTFAModel, train_ntfa
from morphogen.homogenization.panels import (
    PanelCollapse,
    panel_buckling,
    panel_collapse,
    panel_deflection,
    panel_frequencies,
    panel_orders,
)
from morphogen.homogenization.paths import LoadingPath, PathResult
from morphogen.homogenization.periodic_element import (
    EffectiveLaw,
    PeriodicElement,
    PeriodicSolution,
    periodic_element,
)
from morphogen.homogenization.photonic import electromagnetic_band_structure
from morphogen.homogenization.pixels import pixel_moduli
from morphogen.homogenization.plane import PlaneElasticProblem, PlaneThermalProblem
from morphogen.homogenization.plane_flow import plane_permeability
from morphogen.homogenization.plane_specimens import PlaneCell, PlaneSpecimen
from morphogen.homogenization.plate_buckling import (
    PlateBuckling,
    homogenized_buckling,
    laminate_buckling,
    plate_buckling,
)
from morphogen.homogenization.plate_collapse import PlateCollapse, YieldLineMoments, plate_collapse
from morphogen.homogenization.plate_strength import PlateStrength, plate_strength
from morphogen.homogenization.plates import plate_cell, plate_stiffness, plate_waves
from morphogen.homogenization.poroelastic import poroelastic_tensors, swelling_tensor
from morphogen.homogenization.rows import (
    RowScattering,
    RowTransmissibility,
    row_scattering,
    row_transmissibility,
)
from morphogen.homogenization.shunts import (
    Electrodes,
    PiezoCell,
    Shunt,
    patch_capacitance,
    patched_beam,
    tuned_inductance,
)
from morphogen.homogenization.tortuosity import Tortuosity, bruggeman_fit, tortuosity_factor
from morphogen.homogenization.worst_stress import WorstStress, worst_stress
from morphogen.homogenization.xfem import (
    LevelSetSample,
    NonlinearXFEMProblem,
    XFEMElasticProblem,
    XFEMThermalProblem,
)

__all__ = [
    "BOUNDARY_CONDITIONS",
    "KINEMATICS",
    "PROPERTIES",
    "TENSORS",
    "VOID",
    "Absorber",
    "Apparent",
    "AxialBending",
    "BandStructure",
    "BeamBuckling",
    "BeamProblem",
    "Beremin",
    "Bifurcation",
    "BlochAttenuation",
    "ColumnCollapse",
    "ConductivityBounds",
    "CoupledProblem",
    "Coupling",
    "Crossland",
    "CrushLayer",
    "CrushMeasures",
    "CrystalPlasticity",
    "Damage",
    "DangVan",
    "DeformedCell",
    "Dislocations",
    "DynamicDensity",
    "EffectiveLaw",
    "Electrodes",
    "EnergyAbsorption",
    "FEElasticProblem",
    "FEThermalProblem",
    "FFTElasticProblem",
    "FFTThermalProblem",
    "FilledCell",
    "Findley",
    "FiniteLife",
    "FoldingPath",
    "Frame",
    "FrameLimitAnalysis",
    "GradedDesign",
    "GrainFields",
    "HybridComparison",
    "Hyperelasticity",
    "LayerStrains",
    "LevelSetSample",
    "LimitAnalysis",
    "LimitCell",
    "LoadedBands",
    "LoadedCell",
    "Loading",
    "LoadingPath",
    "Matake",
    "Material",
    "NTFAModel",
    "NonlinearFEProblem",
    "NonlinearFFTProblem",
    "NonlinearXFEMProblem",
    "PanelCollapse",
    "PathBifurcation",
    "PathResult",
    "PeriodicElement",
    "PeriodicSolution",
    "PhaseStatistics",
    "PiezoCell",
    "PlaneCell",
    "PlaneElasticProblem",
    "PlaneSpecimen",
    "PlaneThermalProblem",
    "Plasticity",
    "PlateBuckling",
    "PlateCollapse",
    "PlateStrength",
    "Polycrystal",
    "Response",
    "RowScattering",
    "RowTransmissibility",
    "Shunt",
    "Sines",
    "Solution",
    "SpaceFrame",
    "StackCurve",
    "Tortuosity",
    "Viscoelasticity",
    "WaveAttenuation",
    "WorstStress",
    "XFEMElasticProblem",
    "XFEMThermalProblem",
    "YieldLineMoments",
    "absorption",
    "acoustic_parameters",
    "apparent_bulk_modulus",
    "apparent_conductivity",
    "apparent_shear_modulus",
    "band_structure",
    "beam_buckling",
    "beam_stiffness",
    "bloch_attenuation",
    "boundary_condition",
    "bounds",
    "brillouin_path",
    "bruggeman_fit",
    "column_collapse",
    "column_strength",
    "compare_hybrid",
    "conductivity_bounds",
    "conductivity_tensor",
    "coupled_problem",
    "coupled_tensors",
    "crush_measures",
    "dynamic_density",
    "electromagnetic_band_structure",
    "energy_absorption",
    "equivalent_fluid",
    "fatigue",
    "fit_hyperelasticity",
    "folding_height",
    "folding_path",
    "graded_design",
    "guaranteed_conductivity",
    "held_offset",
    "homogenize",
    "homogenized_buckling",
    "inner_outer",
    "isotropic_projection",
    "isotropy_errors",
    "laminate_bloch",
    "laminate_buckling",
    "laminate_waves",
    "layer_strains",
    "loaded_band_structure",
    "loaded_cell",
    "long_wavelength_speeds",
    "make_problem",
    "mass_exponent",
    "materials_from_config",
    "mesh_permeability",
    "panel_buckling",
    "panel_collapse",
    "panel_deflection",
    "panel_frequencies",
    "panel_orders",
    "patch_capacitance",
    "patched_beam",
    "path_beremin",
    "path_bifurcation",
    "path_fatigue",
    "periodic_element",
    "permeability_tensor",
    "piezoelectric_ceramic",
    "pixel_moduli",
    "plane_permeability",
    "plane_waves",
    "plate_band_structure",
    "plate_buckling",
    "plate_cell",
    "plate_collapse",
    "plate_stiffness",
    "plate_strength",
    "plate_waves",
    "poroelastic_tensors",
    "post_bifurcation",
    "row_scattering",
    "row_transmissibility",
    "scalar_band_structure",
    "section_stiffness",
    "simulate_point",
    "stack_curve",
    "stated_measures",
    "stiffness_tensor",
    "stokes_flow",
    "stress_amplitude",
    "surface_absorption",
    "swelling_tensor",
    "thermal_expansion",
    "tortuosity_factor",
    "train_ntfa",
    "tuned_inductance",
    "wave_attenuation",
    "worst_stress",
]
