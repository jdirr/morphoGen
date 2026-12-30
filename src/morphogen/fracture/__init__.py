"""Fracture: cohesive zone elements along interfaces and crack paths, in small and finite
strains (:mod:`morphogen.fracture.cohesive`), whose paths may follow their snap-backs under the
control of the energy they dissipate (:mod:`morphogen.fracture.control`), the interfaces of
the phases of periodic
cells that debond along the loading paths of the homogenization
(:mod:`morphogen.fracture.periodic`), the linear elastic fracture mechanics of 3D
cracks, their energy release rate and propagation on conforming (remeshed) meshes or by
XFEM (:mod:`morphogen.fracture.lefm`), and mixed-mode cracks (I, II, III) in small and
finite strains: the G-θ method, the interaction integrals, kinked cracks and their growth
(:mod:`morphogen.fracture.mixed`), with the behaviours of morphoGen's points as their bulk
(elasto-viscoplasticity, porous and crystal plasticity, MFront; :mod:`morphogen.fracture.bulk`),
and their ductile growth on remeshed meshes, the state of the points transferred from mesh to
mesh, grain by grain in polycrystals (:mod:`morphogen.fracture.ductile`); cracks through a
morphology, its phases and pores on the crack meshes (:func:`crack_mesh` with ``morphology``),
the sides of the crack apart, which feel the toughness of each phase and of the interfaces
between them: deflected along weak interfaces, held back by tough phases
(:mod:`morphogen.fracture.toughness`); cracks of any surface and front, each point of
which advances and kinks on its own (:mod:`morphogen.fracture.surface`); and the
brittle fracture of voxel images by the
phase-field method, whose cracks start, branch and merge without being tracked
(:mod:`morphogen.fracture.phasefield`; in finite strains, the rubbers and soft solids of
:mod:`morphogen.fracture.phasefield_finite`); the periodic cells of the plane that break by the
phase-field cohesive zone model, their solid disordered in strength and toughness, with the
exact derivatives of their loading paths (:mod:`morphogen.fracture.pfczm`,
:mod:`morphogen.fracture.disorder`), and their fracture in every direction
(:mod:`morphogen.fracture.directions`); sections of pixels broken in three- or four-point
bending by the phase-field cohesive zone model, with the closed forms of notched beams
(:mod:`morphogen.fracture.bending`); and sections of pixels broken by the same model under
the displacements prescribed on sets of their nodes, step after step, which give the forces
and moments that each set carries (:mod:`morphogen.fracture.section`); and the effective crack
energy of voxel images, the least energy of a crack through their periodic cell in every
direction, by maximum flow, with bounds (:mod:`morphogen.fracture.crack_energy`); the fronts
of the cracks held in a plane, which tough places hold back: the toughness of the plane in each
direction, its resistance curve and the jumps of the growth (:mod:`morphogen.fracture.front`),
the bridges that these fronts leave behind when they go round very tough places
(:mod:`morphogen.fracture.front_bridges`), and the width of the specimens that measure the
toughness (:mod:`morphogen.fracture.front_size`); the onset
of a crack at a notch, a hole or a corner by the coupled criterion of strength and energy
(:mod:`morphogen.fracture.onset`), on any body meshed in its plane
(:mod:`morphogen.fracture.onset_body`), and the first crack of porous cells
(:mod:`morphogen.fracture.onset_search`)."""

from morphogen.fracture.bending import (
    BendingFracture,
    BendingSpecimen,
    SectionSolid,
    beam_stiffness,
    bending_fracture,
    edge_crack_factor,
    lefm_force,
    net_section_force,
    notch_exponent,
    rilem_fracture_energy,
)
from morphogen.fracture.bulk import PointBulk
from morphogen.fracture.cohesive import (
    Bilinear,
    CamachoOrtiz,
    CohesiveProblem,
    CohesiveResult,
    Contact,
    Exponential,
    Interfaces,
    Trapezoidal,
    XuNeedleman,
    YangThouless,
    cohesive_zone_length,
    dcb_beam_theory,
    dcb_specimen,
    insert_interfaces,
    traction,
    turon_strength,
)
from morphogen.fracture.control import ArcLengthControl, DissipationControl, dissipated
from morphogen.fracture.crack_energy import (
    CrackEnergy,
    CrackEnergyProblem,
    effective_crack_energy,
    graph_cut_energy,
)
from morphogen.fracture.directions import (
    ROSE,
    FractureRose,
    direction_dependence,
    fracture_rose,
)
from morphogen.fracture.disorder import Disorder
from morphogen.fracture.ductile import (
    DuctileGrowth,
    dissipation,
    propagate_ductile,
    transfer_displacement,
    transfer_state,
)
from morphogen.fracture.front import (
    CrackFront,
    CrackFrontProblem,
    FrontMotion,
    PlaneToughness,
    SpecimenGrowth,
    body_kernel,
    front_toughness,
    plate_kernel,
    wide_front_toughness,
)
from morphogen.fracture.front_bridges import BridgedFront, BridgedFrontProblem
from morphogen.fracture.front_size import ToughnessSize, specimen_stiffness, toughness_size
from morphogen.fracture.lefm import (
    XFEM,
    Crack,
    Propagation,
    conforming_work_of,
    crack_faces,
    crack_mesh,
    cut_mesh,
    face_forces,
    interface_nodes,
    open_crack,
    phase_mesh,
    phases_at,
    propagate,
    quarter_points,
    refine_front,
    release_rate,
    sent_factor,
    snap_front,
    with_grains,
    with_phases,
    without_voids,
    xfem_work,
)
from morphogen.fracture.mixed import (
    CrackSolution,
    KinkedCrack,
    KinkedGrowth,
    energy_release_rate,
    inside_elements,
    kink_angle,
    material_groups,
    material_nodes,
    propagate_kinked,
    solve_crack,
    through_voids,
)
from morphogen.fracture.onset import (
    CrackPath,
    Onset,
    hole_path,
    notch_factor,
    notch_onset,
    notch_path,
)
from morphogen.fracture.onset_body import body_path
from morphogen.fracture.onset_search import (
    CrackOnsetProblem,
    FirstCrack,
    first_crack,
    hot_spots,
)
from morphogen.fracture.periodic import CohesiveCell, interface_law, open_cell
from morphogen.fracture.pfczm import (
    SOFTENING,
    CellFracture,
    CohesiveSolid,
    FractureCell,
    direction_strain,
    path_gradient,
)
from morphogen.fracture.phasefield import (
    PhaseField,
    PhaseFieldProblem,
    PhaseFieldResult,
    phase_field_fracture,
)
from morphogen.fracture.phasefield_finite import FinitePhaseFieldProblem
from morphogen.fracture.section import SectionFracture, SectionSpecimen, affine_motion
from morphogen.fracture.surface import FrontGrowth, SurfaceCrack, propagate_front
from morphogen.fracture.toughness import (
    Advance,
    Toughness,
    advance_candidates,
    choose_advance,
    interface_paths,
    kinked_factors,
    kinked_release_rate,
)

__all__ = [
    "ROSE",
    "SOFTENING",
    "XFEM",
    "Advance",
    "ArcLengthControl",
    "BendingFracture",
    "BendingSpecimen",
    "Bilinear",
    "BridgedFront",
    "BridgedFrontProblem",
    "CamachoOrtiz",
    "CellFracture",
    "CohesiveCell",
    "CohesiveProblem",
    "CohesiveResult",
    "CohesiveSolid",
    "Contact",
    "Crack",
    "CrackEnergy",
    "CrackEnergyProblem",
    "CrackFront",
    "CrackFrontProblem",
    "CrackOnsetProblem",
    "CrackPath",
    "CrackSolution",
    "Disorder",
    "DissipationControl",
    "DuctileGrowth",
    "Exponential",
    "FinitePhaseFieldProblem",
    "FirstCrack",
    "FractureCell",
    "FractureRose",
    "FrontGrowth",
    "FrontMotion",
    "Interfaces",
    "KinkedCrack",
    "KinkedGrowth",
    "Onset",
    "PhaseField",
    "PhaseFieldProblem",
    "PhaseFieldResult",
    "PlaneToughness",
    "PointBulk",
    "Propagation",
    "SectionFracture",
    "SectionSolid",
    "SectionSpecimen",
    "SpecimenGrowth",
    "SurfaceCrack",
    "Toughness",
    "ToughnessSize",
    "Trapezoidal",
    "XuNeedleman",
    "YangThouless",
    "advance_candidates",
    "affine_motion",
    "beam_stiffness",
    "bending_fracture",
    "body_kernel",
    "body_path",
    "choose_advance",
    "cohesive_zone_length",
    "conforming_work_of",
    "crack_faces",
    "crack_mesh",
    "cut_mesh",
    "dcb_beam_theory",
    "dcb_specimen",
    "direction_dependence",
    "direction_strain",
    "dissipated",
    "dissipation",
    "edge_crack_factor",
    "effective_crack_energy",
    "energy_release_rate",
    "face_forces",
    "first_crack",
    "fracture_rose",
    "front_toughness",
    "graph_cut_energy",
    "hole_path",
    "hot_spots",
    "insert_interfaces",
    "inside_elements",
    "interface_law",
    "interface_nodes",
    "interface_paths",
    "kink_angle",
    "kinked_factors",
    "kinked_release_rate",
    "lefm_force",
    "material_groups",
    "material_nodes",
    "net_section_force",
    "notch_exponent",
    "notch_factor",
    "notch_onset",
    "notch_path",
    "open_cell",
    "open_crack",
    "path_gradient",
    "phase_field_fracture",
    "phase_mesh",
    "phases_at",
    "plate_kernel",
    "propagate",
    "propagate_ductile",
    "propagate_front",
    "propagate_kinked",
    "quarter_points",
    "refine_front",
    "release_rate",
    "rilem_fracture_energy",
    "sent_factor",
    "snap_front",
    "solve_crack",
    "specimen_stiffness",
    "through_voids",
    "toughness_size",
    "traction",
    "transfer_displacement",
    "transfer_state",
    "turon_strength",
    "wide_front_toughness",
    "with_grains",
    "with_phases",
    "without_voids",
    "xfem_work",
]
