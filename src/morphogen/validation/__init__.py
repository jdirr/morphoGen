"""Validation: experiments to set the models against, and the comparison of a simulation
with them.

* :mod:`morphogen.validation.mortar`: the three-point bending of six notched beams of
  mortar (:func:`mortar_beams`), shipped with their source, their licence and how they
  were processed, and the functions that fetch the raw files and process them again;
* :mod:`morphogen.validation.mixed_mode`: the five mixed-mode crack propagation tests of the
  same benchmark (:func:`mixed_mode_tests`): the motion of the edges of a section measured
  by digital image correlation, the forces and the torque, image after image, shipped and
  fetched in the same way;
* :mod:`morphogen.validation.polyurethane`: the uniaxial tension of eighteen dumb-bells of
  a polyurethane adhesive at three strain rates (:func:`polyurethane_curves`), shipped in
  the same way, and the displacements of a T-shaped specimen measured by digital image
  correlation (:func:`polyurethane_field_test`), fetched at run time;
* :mod:`morphogen.validation.notched_sheets`: the public virtual tests of Marek (2026) for the
  virtual fields method, notched steel sheets whose laws are known, simulated and measured
  as in an experiment (:func:`~morphogen.validation.notched_sheets.notched_test`);
* :mod:`morphogen.validation.welded_sheets`: steel strips crossed by a laser weld, their
  measured fields and force (Harte 2020), from which come the laws of the plate and of the zone
  softened by the heat (:func:`~morphogen.validation.welded_sheets.identified`);
* :mod:`morphogen.validation.corrugated_sheets`: steel sheets with a corrugated track hardened by
  laser (Wang 2022), their force curves and strain maps, read off the figures of the thesis and
  shipped, against finite elements
  (:func:`~morphogen.validation.corrugated_sheets.pulled`);
* :mod:`morphogen.validation.composite_paths`: the 9,957 random loading paths of an
  elasto-plastic fibre composite of Wu et al. (2020), fetched at run time
  (:func:`~morphogen.validation.composite_paths.fetch_composite_paths`), the measure of the
  paper and its trained network
  (:func:`~morphogen.validation.composite_paths.published_network`), against which the
  learned laws of :mod:`morphogen.learning` are set;
* :mod:`morphogen.validation.polyamide_lattices`: lattices of laser-sintered polyamide 12 of
  one shape at five sizes, their single cells and 230 of their struts (Cobian et al. 2024),
  measured on the curves of their record
  (:func:`~morphogen.validation.polyamide_lattices.pa12_tests`), shipped, and fetched and
  measured again;
* :mod:`morphogen.validation.drop_tower`: a weight dropped on a printed lattice at three speeds
  (Zhai et al. 2026): the relaxation of its polymer, the peaks of the force read on the
  published curves, and the impacts on a frame of the lattice
  (:func:`~morphogen.validation.drop_tower.impact`);
* :mod:`morphogen.validation.digital_rocks`: the digital rock physics benchmark of Andrä
  et al. (2013), fetched at run time (:func:`fetch_digital_rocks`): the Fontainebleau
  sandstone, the sphere pack and the properties that its codes computed (``REFERENCES``);
  and a Castlegate sandstone whose permeability was measured on the plug that was scanned
  (Esteves Ferreira et al. 2023, :func:`~morphogen.validation.digital_rocks.fetch_plug`);
* :mod:`morphogen.validation.heather`: Diggle's heather (Diggle 1981), the mosaic of a plant
  in a plot of 10 x 20 m, fetched at run time from CRAN (:func:`fetch_heather`) and read
  without R: the classic test of the Boolean models of discs;
* :mod:`morphogen.validation.redenbach`: the Laguerre models of the cells of foams of
  Redenbach (2009): his tables, the polynomials of the statistics of the cells, his fits of
  an aluminium and a polymer foam (:func:`~morphogen.validation.redenbach.fit_foam`), and the
  comparison of the cells of a tessellation with them;
* :mod:`morphogen.validation.mechanical_mnist`: Mechanical MNIST (Lejeune 2020), fetched at
  run time (:func:`fetch_mechanical_mnist`): heterogeneous blocks of handwritten digits
  pulled by finite elements, their reaction forces against the sections of pixels of
  morphoGen (:func:`uniaxial_reaction`);
* :mod:`morphogen.validation.dvc_challenge`: the volumes of the DVC Challenge 2.0 (Tong et al.
  2026) on the NIST Public Data Repository, fetched at run time (:func:`fetch`) and read
  from their archives, the values of the paper's tables (``TABLE``) and the noise floors its
  authors computed, against which :mod:`morphogen.imaging` is checked;
* :mod:`morphogen.validation.ded_coupons`: thirteen thin walls of 316L built by laser directed
  energy deposition (Gonzalez-Val et al. 2021): their toolpaths, tomographies and process logs
  read out of their archive on Zenodo by range requests, and what morphoGen measured in them,
  shipped: the cracks of six walls and their depths, the first layers and the plate
  temperatures of four builds;
* :mod:`morphogen.validation.battery_electrodes`: the fourteen electrodes of lithium-ion
  cells of the NLR battery microstructure library, imaged by tomography and completed with
  carbon-binder domains, fetched at run time
  (:func:`~morphogen.validation.battery_electrodes.fetch`) and read with their
  through-plane axis along z, and the tortuosity factors that Usseglio-Viretta et al. (2018)
  computed, fitted and measured on them (``ELECTRODES``), against which
  :mod:`morphogen.homogenization.tortuosity` is checked;
* :mod:`morphogen.validation.patchy_assembly`: the 10,430 runs of the patchy square tiles of
  Lin et al. (2026), fetched at run time (:func:`~morphogen.validation.patchy_assembly.fetch`)
  with the descriptors and split of their authors' code: the record against which
  :mod:`morphogen.analysis.order`, :mod:`morphogen.design.adjoint` and the model
  ``patchy_tiles`` are checked, its best runs bounding any inverse design over it;
* :mod:`morphogen.validation.opensg_cases`: the structure genomes of OpenSG's test suite
  and the reference values stored with them, fetched at run time
  (:func:`~morphogen.validation.opensg_cases.fetch`), solved by morphoGen's laminates,
  plates and periodic finite elements and compared
  (:func:`~morphogen.validation.opensg_cases.compare_cases`); the beam cases for a beam
  solver (:func:`~morphogen.validation.opensg_cases.beam_case`); and the cross-check of
  morphoGen against OpenSG on the cells that morphoGen writes for it
  (:func:`~morphogen.validation.opensg_cases.cross_check`);
* :mod:`morphogen.validation.wing_box`: a tailored composite wing box of NASA Langley
  (Wijayratne 2004, NASA/CR-2004-212650): its geometry, layups and material, the bending,
  twist and strains measured under a force at the corners of its tip and the predictions
  of the report's models, transcribed with their tables
  (:data:`~morphogen.validation.wing_box.WING_BOX`; the report
  fetched and checked by :func:`fetch_wing_box_report`), its cross-section meshed ply by
  ply for morphoGen's beams (:func:`~morphogen.validation.wing_box.box_section`), the
  report's closed-form code run again and the prismatic cantilever;
* :mod:`morphogen.validation.multiaxial_fatigue`: the multiaxial fatigue tests of the
  benchmark of COST CA23109 (Zenodo), of Chen et al. (2024, Materials Cloud) and of
  Karolczuk & Kurek (2025, Mendeley Data: tubes of 18Ni300 built by laser powder bed
  fusion), fetched at run time (:func:`~morphogen.validation.multiaxial_fatigue.fetch_cost`,
  :func:`~morphogen.validation.multiaxial_fatigue.fetch_chen`,
  :func:`~morphogen.validation.multiaxial_fatigue.fetch_karolczuk`), against which the
  criteria of :mod:`morphogen.homogenization.fatigue` are set at their fatigue limits and in
  finite life, and those of :mod:`morphogen.homogenization.strain_life` on the tests under
  strain control;
* :mod:`morphogen.validation.notched_fatigue`: the notched bars and plates of that
  benchmark (42CrMo4+QT, EN-GJS-600-3, Ti-6Al-4V, En3B, AISI 316L), their elastic fields
  under tension, torsion and bending solved on their meridian or in their plane, the
  critical distances of
  :mod:`morphogen.homogenization.critical_distance` found from some of their series and
  the lives of the others predicted, and the lengths of Santus et al. (2018) found again;
* :mod:`morphogen.validation.am_coupons`: the S–N tests of additively manufactured coupons
  of FatigueData-AM2022 (Zhang & Xu 2023), fetched at run time from figshare
  (:func:`~morphogen.validation.am_coupons.fetch`), those of one alloy, process, surface and
  cycle (:func:`~morphogen.validation.am_coupons.select`: Ti-6Al-4V melted by laser, as
  built, at R = 0.1 by default) and their S–N curves fitted with the run-outs kept, per study
  and pooled (:func:`~morphogen.validation.am_coupons.strengths`), against which the struts
  of the case study of the fatigue of titanium lattices are set;
* :mod:`morphogen.validation.ambench_fatigue`: the fatigue benchmark of AM Bench 2025
  (AMB2025-03, Benzing et al. 2025), fetched at run time from the NIST Public Data Repository
  (:func:`~morphogen.validation.ambench_fatigue.fetch`): the rotating bending of Ti-6Al-4V
  printed by laser with its pores and with its pores closed, the pores of four scanned bars
  measured on their segmented images, and the predictions of
  :mod:`morphogen.homogenization.pore_fatigue` against its answers
  (:func:`~morphogen.validation.ambench_fatigue.compare`);
* :mod:`morphogen.validation.ambench_anisotropy`: the tension of IN625 printed by laser at 0 to
  90° from its build direction (AMB2022-04-MaTTO of AM Bench 2022), its orientation maps
  fetched at run time (:func:`~morphogen.validation.ambench_anisotropy.fetch`), and what
  texture and the size of the grains along the slip directions explain of its anisotropy
  (:mod:`morphogen.homogenization.polycrystal_yield` and the FFT solver);
* :mod:`morphogen.validation.ambench_microtensile`: a specimen of the same alloy a few grains
  across (AMB2022-04-MeTT), its scan and its map fetched at run time
  (:func:`~morphogen.validation.ambench_microtensile.fetch`), pulled past its neck with the law
  of the large bars and the strengths of its grains
  (:func:`~morphogen.validation.ambench_microtensile.predict`);
* :mod:`morphogen.validation.ambench_volumes`: the grains of printed IN625 and IN718 measured in
  three dimensions (AMB2018-01 and AMB2022-01), fetched at run time
  (:func:`~morphogen.validation.ambench_volumes.fetch`), their moduli and their yield by the FFT
  solver, and the tension of AMB2025-02;
* :mod:`morphogen.validation.ambench_grains`: the grains of IN625 printed with two scans, grown
  by :mod:`morphogen.models.laser_grains` from a melt pool measured on single tracks, against
  those of NIST's maps (AMB2022-04-MaTTO);
* :mod:`morphogen.validation.two_phase_steel`: the 316L steel of Rolchigo et al. (2027), whose
  pools solidify as austenite at their border and as ferrite in their middle, by the same model
  with two phases: the share of ferrite, the size of its grains and the texture; from a pool of
  given shape, or from the melting history of the authors' simulation
  (:func:`~morphogen.validation.two_phase_steel.history_section`);
* :mod:`morphogen.validation.sea_urchin`: the stereom of a sea urchin (Jessop et al. 2024): the 24
  samples of their Table 1 (``TABLE``), windows of their scan, and the sizes, the order and the
  connections of its networks, against which :mod:`morphogen.models.stereom` is set;
* :mod:`morphogen.validation.ambench_polyamide`: Young's modulus of the sintered polyamide 12 of
  AMB2018-04 from its flat pores measured by tomography;
* :mod:`morphogen.validation.diameter_fatigue`: the fatigue of 316L printed by laser at three
  diameters (Trombley et al. 2025), its tests fetched at run time from Materials Commons
  (:func:`~morphogen.validation.diameter_fatigue.fetch`), its published strengths found again
  by the random fatigue limit, and its size effect predicted by the weakest link, by the
  residual stress and by both (:func:`~morphogen.validation.diameter_fatigue.explain`);
* :mod:`morphogen.validation.melt_pools`: the melt pools of single laser tracks on bare plates
  of IN718 and IN625 measured by NIST (AMB2022-03 and AMB2018-02): their widths, depths and
  lengths (``IN718``, ``IN625``), the table of the cross-sections fetched at run time
  (:func:`~morphogen.validation.melt_pools.fetch`), the fit of the model of
  :mod:`morphogen.laser.meltpool` on the first and its errors on the others
  (:func:`~morphogen.validation.melt_pools.compare`);
* :mod:`morphogen.validation.overhangs`: the channel and the face at 45° of four parts of
  nickel alloy 625 built and scanned by NIST (Overhang Part X4), their surfaces fetched at run
  time (:func:`~morphogen.validation.overhangs.fetch`), placed on the drawing and measured by
  slope, the law of :mod:`morphogen.printing.asbuilt` fitted on the channel and its error on
  the face (:func:`~morphogen.validation.overhangs.compare`);
* :mod:`morphogen.validation.printed_polycarbonate`: the sheets of polycarbonate that NIST
  printed with all their beads parallel (AMB2018-03, Cole et al. 2020): their pores by
  tomography and their tension at 0, 45 and 90 degrees from the beads
  (:data:`~morphogen.validation.printed_polycarbonate.TENSION`), the elastic constants that
  these tests give, the cell of the beads that leave this porosity
  (:func:`~morphogen.validation.printed_polycarbonate.bead_stiffness`) and its moduli against
  the tests (:func:`~morphogen.validation.printed_polycarbonate.compare_moduli`);
* :mod:`morphogen.validation.precompressed_beam`: the metamaterial beam of Cai et al. (2022),
  whose resonators soften when they are compressed: the elastica of their curved beams
  (:func:`~morphogen.validation.precompressed_beam.resonator_stiffness`), the transfer matrix of
  a cell (:func:`~morphogen.validation.precompressed_beam.lumped_gap`), the Bloch waves of the
  loaded resonator (:func:`~morphogen.validation.precompressed_beam.resonances`) and the mesh of
  a whole cell (:func:`~morphogen.validation.precompressed_beam.beam_cell`);
* :mod:`morphogen.validation.printed_concrete`: the specimens of the interlaboratory study of
  RILEM TC 304-ADC on printed concrete, cast and printed, in bending, splitting, tension and
  compression, without their laboratories
  (:func:`~morphogen.validation.printed_concrete.printed_concrete_tests`), the strengths of the
  bulk and of the layer interface identified on one bending test
  (:class:`~morphogen.validation.printed_concrete.StrengthCurves`) and the other tests predicted
  from them (:func:`~morphogen.validation.printed_concrete.predict`);
* :mod:`morphogen.validation.printed_auxetics`: the printed bow-tie cells of Giorleo et al.
  (2026), nine shapes with short or continuous glass fibres: their tables, the marks read on
  their photographs (:class:`~morphogen.validation.printed_auxetics.Marks`), their specimens
  (:func:`~morphogen.validation.printed_auxetics.specimen`) and the filament along their walls
  (:func:`~morphogen.validation.printed_auxetics.glass_filament`);
* :mod:`morphogen.validation.printed_interpenetrating`: the 48 composites of printed PLA sheets
  filled with polyurethane of Khalil et al. (2026): their moduli, yield stresses, mean stresses and
  energies read on the figures of the article
  (:func:`~morphogen.validation.printed_interpenetrating.tests`), their cells, and the moduli and
  the crushing that morphoGen computes from cubes of each solid
  (:func:`~morphogen.validation.printed_interpenetrating.campaign`);
* :mod:`morphogen.validation.alsi_foam`: three specimens of a closed-cell AlSi10Mg foam of
  Schlüter et al. (2026) on Zenodo, fetched at run time by range requests out of the
  archives of the record (:func:`~morphogen.validation.alsi_foam.fetch`): their segmented
  volumes, the nanoindentation of their walls, their compression tests with the strains of
  image correlation, and the authors' homogenization and simulated tests;
* :mod:`morphogen.validation.printed_bars`: the bars of ULTEM 9085 that Forés-Garriga et al.
  (2020) printed by material extrusion, solid and with air gaps, and tested in tension,
  bending and shear: the moduli of the paper, the archives of the records read in place once
  downloaded by hand (:func:`~morphogen.validation.printed_bars.coupons`), and the weights and
  moduli computed from the beads of their toolpaths
  (:func:`~morphogen.validation.printed_bars.pull`);
* :mod:`morphogen.validation.waam_walls`: twelve steel walls welded bead by bead, of the
  Wire-arc Additive Manufacturing Open Repository on Zenodo: the layers, the temperatures of
  their plates and the hardness of six of them, shipped
  (:func:`~morphogen.validation.waam_walls.waam_walls`), against which
  :mod:`morphogen.laser.deposition` and :mod:`morphogen.laser.multicycle` are checked;
* :mod:`morphogen.validation.fibre_scans`: the scans of carbon fibre composites of Jeppesen
  et al. (2021) on Zenodo and of Emerson et al. (2017) at DTU, fetched at run time
  (:func:`~morphogen.validation.fibre_scans.fetch_jeppesen`,
  :func:`~morphogen.validation.fibre_scans.fetch_emerson`) and read (Zeiss TXM files, an
  archive cut before its directory), the settings of their notebooks and the values of their
  papers, against which :mod:`morphogen.analysis.fibre_orientation` and
  :mod:`morphogen.morphology.fibre_tracking` are checked; and the synthetic scans of plies of
  Creveling et al. (2019) at NIST, whose fibres are known one by one
  (:func:`~morphogen.validation.fibre_scans.fetch_creveling`,
  :func:`~morphogen.validation.fibre_scans.compare_tracks`);
* :mod:`morphogen.validation.grain_strains`: the elastic strains of the grains of a Ti-7Al
  specimen under load, measured by high-energy X-ray diffraction (Turner et al. 2016), against
  those computed on the same grains, elastic and with slip;
* :mod:`morphogen.validation.carbon_ply`: a carbon-fibre ply from the published constants of its
  resin and its bean-shaped fibres, their sections measured on a public micrograph, against the
  tests of the ply;
* :mod:`morphogen.validation.steel_texture`: the pole figures of a 1008 steel sheet stretched
  along five paths, measured by neutron diffraction (Creuziger et al. 2014), against crystal
  plasticity in the full field and against the self-consistent model of the authors;
* :mod:`morphogen.validation.foam_crush`: an open-cell aluminium foam and two printed copies of
  it, scanned and crushed by Matheson et al. (2017): their scale, their likeness and the loads
  of their first collapse;
* :mod:`morphogen.validation.foam_scans`: a polyurethane foam scanned at six compressions by
  Ruf & Steeb (2023): its struts measured on the gray levels of the scan at rest
  (:mod:`morphogen.analysis.strut_network`), compressed as a frame, against its load and against
  where it is crushed;
* :mod:`morphogen.validation.reaction_cells`: the 120,000 plane cells grown by reaction and
  diffusion of Deng et al. (2026): what their moduli are over, their stiffness computed again,
  and cells grown again from their parameters;
* :mod:`morphogen.validation.porous_ice`: a porous polycrystal of ice in creep (Védrine et al.
  2025), from the image of its crystals to its flow stress at three strain rates, and a bound
  that no dense polycrystal of the same law can pass;
* :mod:`morphogen.validation.ply_cracking`: the cross-ply laminates of TU Delft whose 90° plies
  crack in fatigue (Li et al. 2022), fetched at run time
  (:func:`~morphogen.validation.ply_cracking.fetch`), and a coupon of NASA (Chiachío et al.
  2014): their stiffness at the density of cracks measured, and the growth of the cracks,
  against :mod:`morphogen.laminates.cracking`;
* :mod:`morphogen.validation.materials_commons`: the published datasets of Materials Commons
  (PRISMS Center, University of Michigan), their folders listed and their files fetched one
  by one and checked (:func:`~morphogen.validation.materials_commons.fetch`), without the
  archives of tens of gigabytes that the site offers;
* :mod:`morphogen.validation.printed_lattices`: seventeen steel lattices built by laser
  powder-bed fusion and scanned by tomography (Materials Commons, dataset 2723), fetched
  slice by slice, laid on the surfaces they were printed from: how far their surfaces stand
  from the design by the direction they face
  (:func:`~morphogen.validation.printed_lattices.measured_lattices`), the surface of each
  steel for :mod:`morphogen.lattices.asbuilt`, and the cells of a scan for the solvers;
* :mod:`morphogen.validation.coarsening`: the interfaces of a mixture that coarsens (their
  length, mean curvature, genus and autocorrelations:
  :func:`~morphogen.validation.coarsening.interface_statistics`) against those that Andrews,
  Voorhees and Thornton (2020) published, for the patterns of
  :mod:`morphogen.models.spinodal`;
* :mod:`morphogen.validation.prisms_fatigue`: the polycrystals of aluminium 7075-T6 cycled by
  PRISMS-Fatigue (Yaghoobi et al. 2021), fetched at run time from Materials Commons
  (:func:`~morphogen.validation.prisms_fatigue.read`): their slips, against whose published
  extremes the fatigue indicators of :mod:`morphogen.homogenization.fatigue_indicators` are
  set, and the same grains cycled by morphoGen
  (:func:`~morphogen.validation.prisms_fatigue.simulate`);
* :mod:`morphogen.validation.holdout`: models judged on the data that they were not fitted
  to, a group of tests held out at a time (:func:`cross_validate`), and the range of
  stretch over which a fitted law stays a stable material (:func:`stable_range`);
* :mod:`morphogen.validation.factorial`: the analysis of variance of a series of tests over
  their factors, the comparisons of their levels and the power laws of their means
  (:func:`~morphogen.validation.factorial.factorial_anova`);
* :mod:`morphogen.validation.comparison`: the comparison of a simulated value with the
  measured one in the terms of the ASME V&V 20 standard: the comparison error ``E = S - D``,
  the standard uncertainty of the validation ``u_val`` (from the numerical, input and
  experimental uncertainties) and the interval ``E +- k u_val`` that holds the error of the
  model; and the differences of two histories of a loading (:func:`trajectory_errors`);
* :mod:`morphogen.validation.confined_biholar`: the confined sheets with holes of two sizes of
  Florijn et al. (2014, 2016), measured, and of Dal & Göktepe (2027), computed: the squeezes
  where their response changes and the trends of these with the holes, the slab computed in
  three dimensions, and the comparison of the plane models of :mod:`morphogen.snapping` with
  them (:func:`~morphogen.validation.confined_biholar.compare`);
* :mod:`morphogen.validation.notched_bar`: the inelastic cross-check of morphoGen against
  Code_Aster and MFront, a notched round bar under cyclic tension (von Mises
  elasto-viscoplasticity) and under tension and torsion out of phase (porous plasticity of
  Gurson, Tvergaard and Needleman): the same mesh, laws and instants in both codes, their
  differences over the whole histories.

The verification of the code against reference solutions is elsewhere
(:mod:`morphogen.structures.verification`, :mod:`morphogen.benchmarks`); the docs page
*Verification and validation* sets them in one vocabulary.
"""

from morphogen.validation.comparison import (
    ValidationComparison,
    compare,
    input_uncertainty,
    numerical_uncertainty,
    trajectory_errors,
)
from morphogen.validation.digital_rocks import fetch_digital_rocks
from morphogen.validation.heather import fetch_heather
from morphogen.validation.holdout import cross_validate, stable_range
from morphogen.validation.mechanical_mnist import fetch_mechanical_mnist, uniaxial_reaction
from morphogen.validation.mixed_mode import (
    MIXED_MODE_TESTS,
    MixedModeTest,
    fetch_mixed_mode_tests,
    mixed_mode_tests,
    prepare_mixed_mode_tests,
)
from morphogen.validation.mortar import (
    MORTAR_BEAMS,
    Beam,
    fetch_mortar_beams,
    loading_stiffness,
    mortar_beams,
    prepare_mortar_beams,
    read_raw_beam,
)
from morphogen.validation.polyurethane import (
    POLYURETHANE,
    T_SPECIMEN,
    TensileCurve,
    fetch_polyurethane_curves,
    fetch_polyurethane_fields,
    polyurethane_curves,
    polyurethane_field_test,
    prepare_polyurethane_curves,
)
from morphogen.validation.wing_box import WING_BOX, fetch_wing_box_report

__all__ = [
    "MIXED_MODE_TESTS",
    "MORTAR_BEAMS",
    "POLYURETHANE",
    "T_SPECIMEN",
    "WING_BOX",
    "Beam",
    "MixedModeTest",
    "TensileCurve",
    "ValidationComparison",
    "compare",
    "cross_validate",
    "fetch_digital_rocks",
    "fetch_heather",
    "fetch_mechanical_mnist",
    "fetch_mixed_mode_tests",
    "fetch_mortar_beams",
    "fetch_polyurethane_curves",
    "fetch_polyurethane_fields",
    "fetch_wing_box_report",
    "input_uncertainty",
    "loading_stiffness",
    "mixed_mode_tests",
    "mortar_beams",
    "numerical_uncertainty",
    "polyurethane_curves",
    "polyurethane_field_test",
    "prepare_mixed_mode_tests",
    "prepare_mortar_beams",
    "prepare_polyurethane_curves",
    "read_raw_beam",
    "stable_range",
    "trajectory_errors",
    "uniaxial_reaction",
]
