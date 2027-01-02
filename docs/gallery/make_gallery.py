"""The gallery of examples of the documentation (docs/gallery.md): a card per template of
morphoGen, by family, with the image of the template, a line of description, the commands
that reproduce it and its configuration.

    python docs/gallery/make_gallery.py                 # the page and every image
    python docs/gallery/make_gallery.py tpms voronoi    # the page, and these images again
    python docs/gallery/make_gallery.py --page          # the page only
    python docs/gallery/make_gallery.py --results       # the page, and the results (below)

An image (docs/_static/gallery/<template>.png) shows the first realization of its template,
the one that ``morphogen run`` makes first: the realization 0 of its seed (seed 1 for a
random model whose template has none, the seed that the command of its card then gives),
in its domain (the largest size of an ensemble RVE study, the size of a window study), or
the design of an optimization template. Three faces of its box are seen in axonometry
(the top, front and right faces, shaded), each the section of the microstructure computed
in its plane as the interface draws them (:mod:`morphogen.viz.sections`: anti-aliased
interfaces of the level set, the colours of the phases, a colour per grain of a
polycrystal, a colour per cell of a mosaic of one phase); a planar structure shows its x-y
section, a template that studies a section of its volume (``voxels.section``) that
section, and the templates of :data:`SURFACE` the surface of their phase 1 in 3D (VTK, the
extra ``video``). The images are deterministic, a few tens of kilobytes each (palettes of
at most 128 colours, by Pillow: the extra ``plot``); all of them take about five minutes
on a laptop, most of it the few slow templates (the optimizations, the window study of
the automaton, the reconstruction, fibres packed by forces). The page is written from
:data:`FAMILIES` and the templates; tests/test_gallery.py checks that it is up to date,
that every template has its card and its image, and that every card has its template.

The cards of the templates of :data:`RESULTS` also show what their run computes
(docs/_static/gallery/<template>_result.png): the template is run as ``morphogen run``
does, and the figure drawn from its files (the curve of a loading path, the damage of a
cell that breaks). ``--results`` writes them (all, or those named): a few minutes each.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "gallery.md"
IMAGES = ROOT / "docs" / "_static" / "gallery"
TEMPLATES = ROOT / "src" / "morphogen" / "templates"

#: The seed of the random templates that have none (given to their command)
SEED = 1
#: The templates without a seed whose model is random (their command gives ``--seed``);
#: the others without one are deterministic, which :func:`realization` checks
RANDOM_WITHOUT_SEED = {"bouligand", "homogenization_mixed_loading", "nacre", "osteons", "tesserae",
                       "wood"}  # fmt: skip
#: Pixels of the images (width, height), and the factor of their supersampling
CANVAS = (560, 476)
SUPERSAMPLE = 2
#: Largest number of colours of an image
COLOURS = 128
#: The templates seen as the surface of their phase 1 in 3D rather than by the faces of
#: their box: thin structures inside the box (a tree, aggregates, networks of struts or
#: fibres, open foams), which its faces barely cut, and the rough surfaces of sheets; the
#: voxels of their surfaces along the longest edge
SURFACE = {
    "aggregation", "vascular_tree", "random_tree", "delaunay_network", "trabecular_bone",
    "level_set_foam",
    "strut_lattice", "graded_lattice", "random_lattice", "hierarchical_lattice", "hierarchy",
    "strand", "wire_rope", "printed_beads", "accumulative_stacking", "rock_cracks", "joint_sets",
    "interlocked_tetrahedra", "platonic_solids", "interlocked_icosahedra", "jacks",
    "aperiodic_tiling", "sheet_indentation", "roughness_transfer",
}  # fmt: skip
#: The templates whose faces are coloured by their labels in every phase (each lath of
#: the crossed lamellae, whatever its family), rather than as :func:`_colour_kind` says
BY_LABELS = {"crossed_lamellar"}
SURFACE_VOXELS = 256
#: The templates of :data:`SURFACE` seen as the surface of another phase than 1 (the cracks
#: of a rock, phase 0 in its matrix)
SURFACE_PHASE = {"rock_cracks": 0, "joint_sets": 0}
#: The templates of :data:`SURFACE` seen as the surface of all their phases but the matrix
#: (the wires of all the layers of a strand), and on more voxels along the longest edge
#: than :data:`SURFACE_VOXELS` (a long rope of thin wires)
SOLID = {"strand": SURFACE_VOXELS, "wire_rope": 512}
#: The templates whose card also shows a result of their run, and how it is drawn:
#: ``path`` (the stress of a loading path against its strain; ``stretch``: against the
#: stretch, the nominal stress; ``time``: against the time, on a logarithmic axis;
#: ``labels``: the names of its segments, those of the same name drawn alike),
#: ``paths`` (the stress of each path against its strain; ``labels``: their names),
#: ``fracture`` (the damage at the end of the path on the phases, beside the curve),
#: ``plane`` (the grains of a mesh of the plane and a field of a result on its triangles),
#: ``flow`` (the speeds of the flows across and along the fibres of a mesh of the plane),
#: ``hysteresis`` (the domains of a section near the coercive field, beside the loop),
#: ``fronts`` (the front of a crack across the ``layer`` of the voxels normal to z, beside what
#: it needs on its way), ``bridges`` (the bridges that such a front leaves behind, beside the
#: resistance that rises), ``onset`` (the first cracks of a cell for the ``sizes`` of its pores,
#: beside the load of each size)
RESULTS = {
    "strand": {"kind": "strand"},
    "homogenization_viscoplastic": {
        "kind": "path",
        "labels": ["tension", "relaxation", "unloading"],
    },
    "homogenization_viscoelastic": {
        "kind": "path",
        "time": True,
        "labels": ["stretching", "strain held", "strain held"],
    },
    "homogenization_crystal_plasticity_fft": {"kind": "path"},
    "homogenization_dislocations": {"kind": "paths", "labels": {"cold": "298 K", "hot": "698 K"}},
    "homogenization_rubber": {
        "kind": "path",
        "stretch": True,
        "labels": ["first loading", "unloading", "second loading"],
    },
    "homogenization_contact": {"kind": "path", "labels": ["compression", "unloading"]},
    "homogenization_ductile_damage": {"kind": "path", "labels": ["tension", "unloading"]},
    "homogenization_debonding": {
        "kind": "path",
        "labels": ["tension", "unloading", "compression"],
    },
    "homogenization_intergranular": {"kind": "path"},
    "homogenization_fatigue": {"kind": "fatigue"},
    "homogenization_twinning": {"kind": "twinning"},
    "homogenization_detwinning": {
        "kind": "cycle",
        "quantity": "twin_fraction",
        "label": "volume fraction",
        "also": "twin_reoriented",
        "legend": ("twinned", "turned lattices"),
    },
    "homogenization_crack_closure": {
        "kind": "cycle",
        "quantity": "cleavage_opening",
        "label": "opening of the planes",
    },
    "homogenization_cleavage": {
        "kind": "field",
        "field": "cleavage_damage",
        "title": "cleavage damage",
    },
    "homogenization_slip_cleavage": {"kind": "path"},
    "homogenization_cleavage_band": {
        "kind": "field",
        "field": "cleavage_damage",
        "title": "cleavage damage",
        "normal": 2,
    },
    "homogenization_grain_fracture": {"kind": "path"},
    "homogenization_beremin": {"kind": "beremin"},
    "seeded_plane_stiffness": {
        "kind": "plane",
        "result": "shear_modulus_periodic",
        "field": "von_mises",
        "title": "von Mises stress of the shear",
    },
    "ebsd_plane": {
        "kind": "plane",
        "result": "shear_modulus_kubc",
        "field": "von_mises",
        "title": "von Mises stress of the shear",
    },
    "fibre_bed_plane": {"kind": "flow"},
    "honeycomb_plane": {
        "kind": "plane",
        "result": "shear_modulus_periodic",
        "field": "von_mises",
        "title": "von Mises stress of the shear",
    },
    "misaligned_ply_plane": {
        "kind": "plane",
        "result": "shear_modulus_periodic",
        "field": "von_mises",
        "title": "von Mises stress of the shear",
    },
    "fracture_composite": {"kind": "fracture"},
    "fracture_rubber": {"kind": "fracture", "stretch": True},
    "homogenization_magnet": {"kind": "hysteresis"},
    "homogenization_crack_energy": {
        "kind": "cracks",
        "crack": "xy0",
        "title": "a crack normal to x",
    },
    "homogenization_crack_front": {"kind": "fronts", "layer": 36},
    "homogenization_bridged_front": {"kind": "bridges", "layer": 22},
    "homogenization_crack_onset": {"kind": "onset", "sizes": (1.0, 10.0, 100.0)},
}
#: Pixels of the figures of the results, their ink (legible on light and dark pages) and
#: the colours of their curves
RESULT_CANVAS = (560, 330)
INK = "#8a9099"
CURVES = ("#2a78d6", "#9aa1ab", "#eb6834", "#1baf7a")

#: The families of the gallery: their title, a sentence, and their templates with a line
#: of description each
FAMILIES = [
    (
        "Point processes and Boolean models",
        "Grains placed at random points: overlapping, penetrable or hard, clustered in "
        "aggregates, coated.",
        [
            ("boolean_spheres", "Boolean model of spheres: overlapping grains of a porous or "
             "granular medium, with its exact covariance and integral range."),
            ("boolean_polyhedra", "The Poisson Boolean model: Poisson polyhedra on Poisson "
             "points, the grains of a WC–Co cermet (Jeulin 2021)."),
            ("penetrable_spheres", "Penetrable spheres with impenetrable cores (Torquato's "
             "cherry-pit model), between the Boolean model and hard spheres."),
            ("hardcore_spheres", "Non-overlapping spheres by random sequential addition "
             "(jamming near 0.38)."),
            ("dense_packing", "A dense random packing of hard spheres grown to 0.6 by the "
             "Lubachevsky–Stillinger algorithm."),
            ("cox_nanocomposite", "Particles clustered in the aggregates of a Boolean model "
             "(a Cox model), with a bound-rubber phase: carbon black in an elastomer."),
            ("sequential_cox_boolean", "Spheres falling five times as often in the union of "
             "those already there as outside it: chains and clusters (Jeulin 2021)."),
            ("iterated_dead_leaves", "Dead leaves of the classes of dead leaves: the "
             "second generation of grains, non-convex and broken, as the leaves of a new "
             "tessellation (Jeulin 2021, §11.2.9)."),
            ("composite_dead_leaves", "The boundaries of a dead leaves tessellation of "
             "spheres dilated by a ball, connected at every fraction: composite leaves, "
             "each core laid on top of its ball (Jeulin 2021, ex. 11.13.4)."),
            ("colour_dead_leaves", "Crystals of two phases germinating in a melt, the "
             "second at a rate growing as t³: each point takes the first crystal over it, "
             "the rest stays liquid (Jeulin 2021, §11.4.1)."),
            ("dead_leaves_packing", "The intact grains of dead leaves shrinking with time: "
             "spheres that never overlap, a random packing of exact theory."),
            ("coated_spheres", "Hard spheres with a coating of constant thickness: three "
             "phases, homogenized by FFT."),
            ("germ_grain", "Spheres on the germs of a hard-core Gibbs process, by "
             "birth and death of points (Jeulin 2021, §5.7)."),
            ("thinned", "A Boolean model of spheres thinned by a retention field: a slab "
             "of its full intensity, none in the other half, an inhomogeneous Boolean model "
             "(the model that a design of intensity writes)."),
            ("multi_boolean", "A Boolean model of two components: each germ carries a "
             "ball of both, the second seen out of the first, with single balls of the "
             "second (Jeulin 2021)."),
            ("three_phase_boolean", "Three phases of a Boolean random function of flat "
             "primary functions: cores, coated cores and grains of a current collector "
             "(Jeulin 2021, §9.11.2)."),
            ("thick_slice", "Flat boxes deposited at random in a thick slice, whose image in "
             "transmission is a dilution random function of their chords (Jeulin 2021, "
             "§15.6)."),
            ("slice_mixture", "Two kinds of particles in a thick slice, large flat boxes "
             "and small rods aligned about the beam: the union of two thick slices, its "
             "covariance averaged over the kinds (Jeulin 2021, §15.6.3)."),
            ("hierarchical_boolean", "Boolean models of spheres in the cells of a "
             "Voronoi tessellation, at intensities drawn per cell: clusters at the scale of "
             "the cells (Jeulin 2021)."),
            ("boolean_aggregates", "Aggregates of spheres whose germs fall in balls, "
             "implanted on Poisson points: non-convex grains (Jeulin 2021)."),
        ],
    ),
    (
        "Dead leaves, Gaussian fields and reconstructions",
        "Random sets defined through random functions, and a random set rebuilt from its "
        "correlation functions.",
        [
            ("box_aggregates", "Aggregates of rectangles, each the union of rectangles "
             "on the Poisson germs of another rectangle, extruded through the thickness "
             "(Jeulin 2021, exercise 14.3.1)."),
            ("dead_leaves", "Dead leaves of spheres: a two-phase mosaic of non-convex grains "
             "with random crystal orientations (Jeulin 1997)."),
            ("sequential_dead_leaves", "Two families of spheroidal leaves, prolate and flat, "
             "falling on a background until it is covered 1.5 times."),
            ("dead_leaves_rank", "Dead leaves of rank 3: each point takes the third leaf "
             "that covers it, a more fragmented mosaic."),
            ("conditional_dead_leaves", "Conditional dead leaves: one colour nucleates in the "
             "melt, the other only on the first; the uncovered points a third phase."),
            ("transparent_dead_leaves", "The random function of transparent leaves of random "
             "grey levels, thresholded to a volume fraction of 0.35."),
            ("boolean_function", "A Boolean random function (Jeulin 2021, ch. 9): the "
             "supremum of cones on Poisson points, cut into three phases by two of its levels, "
             "each a Boolean model of the sections of the cones."),
            ("dead_leaves_function", "The dead leaves random function: the last of the "
             "paraboloids to fall on each point, perfectly simulated, its levels three "
             "phases."),
            ("alternate_function", "A sequential alternate random function (Jeulin 2021, ch. "
             "13): cones deposited and dug alternately, the last leaving its trace, cut at its "
             "median."),
            ("coupled_alternate", "Coupled alternate random functions (Jeulin 2021, "
             "§13.2.2): the same cones and pits, roles exchanged; the second at its median."),
            ("dilution_function", "Random tokens (Jeulin 2021, ch. 15): the number of "
             "cylinders over each point, its levels 1, 2 and 3 the phases."),
            ("multivariate_function", "Multivariate Boolean random function (Jeulin 2021, "
             "§9.14): two components on shared germs, each cut at its level, four phases."),
            ("multivariate_alternate", "Multivariate sequential alternate random function "
             "(Jeulin 2021, §13.5): deposits and pits of two components of own supports."),
            ("hybrid_tokens", "Hybrid tokens (Jeulin 2021, ex. 15.12.3): the points under one "
             "sphere or one vertical cylinder alone."),
            ("cox_function", "Two-scale Cox Boolean random function (Jeulin 2021, §9.12): cones "
             "gathered in large Boolean spheres."),
            ("hierarchical_function", "Hierarchical Boolean random function (Jeulin 2021, ex. "
             "9.15.2): cones of a random intensity in each Voronoi class."),
            ("markov_jump_function", "Markov jump function (Jeulin 2021, §11.10): each point "
             "keeps the first Gaussian field above its level, its upper level the phase 1."),
            ("restricted_function", "Random-phase fields restricted to Poisson balls (Jeulin "
             "2021, §14.2.7): their supremum over a floor, its upper level the phase 1."),
            ("mosaic_function", "Sum of two Poisson mosaic functions (Jeulin 2021, §8.5): "
             "cells of gamma and of uniform values, three levels of the sum the phases."),
            ("sequential_cox_function", "Sequential Cox Boolean random function (Jeulin "
             "2021, §12.3): cones on aggregated and repelled spheres, its upper level."),
            ("cox_mosaic_function", "Sequential Cox mosaic random function (Jeulin 2021, "
             "§12.3.4): spheres of two values, each falling where the values let it."),
            ("sheet_indentation", "A sheet indented by Poisson impacts, each a crater and its rim "
             "of zero volume: a dilution random function with a hole effect (Jeulin 2021, "
             "ex. 15.12.4)."),
            ("roughness_transfer", "A sheet rolled by a rough cylinder: its peaks imprint "
             "the sheet increment by increment, the metal pushed aside into rims (Jeulin "
             "2021, §9.10.2)."),
            ("gaussian_excursion", "Excursion set of a Gaussian random field: a bicontinuous "
             "porous medium."),
            ("gaussian_three_phases", "Three phases cut by two levels of one Gaussian "
             "field: a core, a shell and a matrix (Jeulin 2021)."),
            ("reconstruction", "A Boolean model of spheres rebuilt from its two-point and "
             "lineal-path functions by simulated annealing (Yeong & Torquato 1998)."),
            ("image", "The microstructure of an image: a tomography segmented by Otsu's "
             "threshold, its phases the iso-surfaces of its interpolated grey levels, in "
             "windows drawn at random."),
        ],
    ),
    (
        "Fibres and layers",
        "Straight, curved and bending fibres, with or without overlap, networks of fibres, "
        "laminates, woven textiles, and the sandwiches of armour that stack plates, tiles, "
        "cores and fabrics.",
        [
            ("boolean_cylinders", "Boolean model of finite fibres (cylinders or "
             "spherocylinders) of any law of orientations."),
            ("poisson_fibers", "Infinite fibres on isotropic Poisson lines (Dirrenberger et "
             "al. 2014), in a non-periodic domain."),
            ("boolean_varieties", "Balls on Poisson points of Poisson lines drawn in "
             "Poisson planes: aligned grains in coplanar rows (Jeulin 2021)."),
            ("hardcore_fibers", "Non-overlapping straight fibres by random sequential "
             "addition, at a minimal gap: a fibre-reinforced composite."),
            ("curved_fibers", "Boolean model of curved fibres: worm-like chains whose "
             "tangents decorrelate along the contour."),
            ("curved_arcs", "Circular arcs of uniform radii of curvature without overlap, "
             "lying close to a plane, as in fibrous preforms."),
            ("random_walk_fibers", "Bending fibres packed without overlap by forces to 0.35 "
             "(Altendorf & Jeulin 2011)."),
            ("contact_fibers", "The same bending fibres drawn into contact by contact forces "
             "(Keilmann, Redenbach & Willot 2026)."),
            ("layered_fibers", "A gas-diffusion layer of carbon fibres (Gaiselmann et al. "
             "2012): layers one fibre thick of curved fibres of 50 mm, plus sampled."),
            ("long_fibers", "A unidirectional composite: long fibres of slightly scattered "
             "radii at 0.6, their sections a random packing, misaligned by 3 degrees."),
            ("kidney_fibers", "The bean-shaped carbon fibres of a unidirectional ply at 0.5: "
             "arcs thickened on both sides, as measured in its micrograph."),
            ("fibre_bed_plane", "The permeability of a bed of parallel fibres by the finite "
             "elements of the plane: the Stokes flows across and along the fibres through "
             "the pores of their sections, meshed by triangles curved along the fibres."),
            ("misaligned_ply_plane", "The transverse stiffness and conductivity of a ply of "
             "fibres misaligned by 3 degrees in its plane: the exact contours of their "
             "sections, each fibre traced on its own distance function, meshed by curved "
             "triangles; the bounds of its axial stiffness and conductivity and the "
             "estimates of its thermal expansion, from the section turned along the "
             "segments of the fibres."),
            ("cross_linked_fibers", "Entangled carbon fibres moulded about a plane, half "
             "their contacts bonded by epoxy cross-links (Chatti et al.)."),
            ("delaunay_network", "A fibre network on the edges of the Delaunay "
             "triangulation of random points, cross-linked at every node (Ban et al. "
             "2016)."),
            ("random_laminate", "A nanolayered film: layers of lognormal thicknesses, the "
             "thinner ones broken up by holes (Bironeau et al. 2016)."),
            ("woven_textile", "A 3D orthogonal woven composite: straight warp and weft tows "
             "tied through the thickness by binders, each tow turned along its path, its "
             "stiffness by finite elements on the conforming mesh of its exact geometry."),
            ("hierarchy_fabric", "A tree of models: a plain-weave fabric whose tows are "
             "bundles of long carbon fibres along them and whose resin between the tows holds "
             "voids, the spheres of a Boolean model (the model hierarchy, a branch filling "
             "the resin): its stiffness level by level, the bundles and the porous resin "
             "first."),
            ("armour_sandwich", "A hybrid armour of six layers: square tiles of alumina "
             "bonded to an aluminium plate on an octet-truss core, backed by plies of woven "
             "aramid and a nonwoven felt (the sandwich model)."),
            ("composite_laminate", "A sandwich panel of composite laminates: quasi-isotropic "
             "faces of T700S/epoxy on an epoxy foam core, its theory the classical "
             "lamination theory (2.5 kg/m^2)."),
        ],
    ),
    (
        "Strands, ropes and wires",
        "Helical wires in layers about a core, periodic along the axis, and ropes of strands "
        "laid about a core strand; the mechanics of the cell of a strand, its wires in "
        "contact and friction; the conductors of accumulative drawing and bundling, their "
        "filaments in a hierarchy of channels homogenized scale by scale, and their "
        "three-dimensional counterpart, particles stacked in a hierarchy of walls.",
        [
            ("strand", "A spiral strand of 19 wires (Saadat & Durville 2023), its outer layer "
             "laid the other way: its wires beams whose sections deform, in contact and "
             "friction (Durville); its stiffness in tension and torsion against the thin "
             "rods, and a cycle of bending under tension, the wires sticking then sliding."),
            ("wire_rope", "A wire rope 6x7 with an independent wire rope core: six strands "
             "of seven wires laid about a core strand, each wire along a nested helix "
             "(regular lay)."),
            ("coextruded_wire", "A Cu-Nb conductor of accumulative drawing and bundling (Gu "
             "et al. 2019): 85^2 niobium filaments in copper channels, the bundles of 85 in "
             "theirs, in a jacket; its textured polycrystals, its stages and the wire "
             "homogenized one after the other, the conductivities with the size effect of "
             "the narrow channels, the proof stress in tension."),
            ("accumulative_stacking", "Accumulative stacking, the three-dimensional "
             "counterpart of the bundling: 512 niobium balls in a hierarchy of copper walls, "
             "2 x 2 x 2 elements stacked three times (clusters of clusters); periodic "
             "without a can, its stiffness and conductivity by FFT."),
        ],
    ),
    (
        "Tessellations",
        "Mosaics of cells: polycrystals, computed or measured, multiphase mosaics and "
        "closed cells.",
        [
            ("voronoi", "A Poisson–Voronoi polycrystal of 343 grains with random crystal "
             "orientations."),
            ("laguerre", "A Laguerre (power) tessellation as a two-phase mosaic (Kanit et al. "
             "2003)."),
            ("function_tessellation", "The zones of influence of cones in local metrics of "
             "their own, random spheroids, with rough boundaries (Jeulin 2021, ch. 10): their "
             "growth stopped at a level leaves thick boundaries."),
            ("poisson_mosaic", "A Poisson mosaic (Matheron 1975): the cells of isotropic "
             "Poisson planes, each of a phase drawn independently; its covariance is "
             "exactly exponential."),
            ("stit_tessellation", "A STIT tessellation (Nagel & Weiss 2005): a box divided at "
             "random times by random planes, Poisson polyhedra that are not face to face, "
             "with walls of a third phase along their faces, like cracks."),
            ("stit_tree", "The random tree of the divisions of a STIT (Jeulin 2021, Remark "
             "7.2): a branch from each cell to its two halves, tapering by generations."),
            ("hierarchical_mosaic", "A hierarchical mosaic (Jeulin 2021, §8.9.3): each cell "
             "of a STIT filled with its own Boolean model of spheres, of a fraction drawn "
             "for the cell."),
            ("concrete", "Concrete of Poisson polyhedra (Jeulin 2021, §7.7): three classes "
             "of aggregates, typical Poisson cells sieved by their inscribed balls, packed "
             "without overlap, the largest first."),
            ("cauwe_tessellation", "A Cauwe tessellation (Matheron 1971): Poisson planes "
             "doubled by parallel planes at random distances, the thin slabs of the "
             "fragments of milled ores."),
            ("geodesic_voronoi", "Zones of influence for a geodesic distance: grains grown "
             "five times slower in Boolean spheres than in their matrix, their boundaries "
             "bent around the spheres."),
            ("microcracks", "The marks of the microcracks of a fast crack in PMMA: each opens "
             "when a front comes near its germ, and grows until it meets the others; the "
             "crack as a whole goes faster than each of them (Guerra et al. 2012)."),
            ("superposed_tessellation", "Two independent STIT tessellations superposed: their "
             "cells intersected, each class of a phase drawn independently; no STIT any more, "
             "its cells still Poisson polyhedra."),
            ("seeded_laguerre", "Grains grown from ellipsoidal seeds (Hart & Rimoli 2020): "
             "the Laguerre cells of the spheres that fill each seed gathered "
             "into its grain, elongated along x as the seeds."),
            ("seeded_matrix", "Crystals grown from seeds in an amorphous matrix: laths and "
             "equiaxed crystals of their own sizes, the seeds of the glass merged into one "
             "region; the grains checked against their seeds on their exact cells."),
            ("seeded_plane", "Grains of the plane grown from elliptical seeds: the section "
             "of a rolled sheet, grains elongated along x among the smaller equiaxed grains "
             "of a second phase, columnar through a thin slice."),
            ("seeded_plane_stiffness", "The stiffness of the section of a rolled sheet by the "
             "finite elements of the plane: the columnar grains of its seeds meshed by triangles "
             "in their plane, crystals of copper, periodic, kinematic and static conditions."),
            ("seeded_precipitates", "Cuboidal precipitates in a matrix (the cubes of gamma "
             "prime of a nickel superalloy): seeds of cubes aligned with the box, of lognormal "
             "sizes, in a matrix whose seeds merge into one region."),
            ("nested_grains", "Grains with subgrains: each grain of a polycrystal divided by "
             "the germs of a finer tessellation, its subgrains turned by 1 to 3° from its "
             "crystal (low-angle boundaries)."),
            ("hyperuniform_cells", "The walls of the Voronoi cells of stealthy hyperuniform "
             "germs: disordered but regular closed cells."),
            ("ebsd_plane", "A measured polycrystal by the finite elements of the plane: windows "
             "of an orientation map meshed by their pixels, each with the grain and the "
             "orientation of its pixel, under kinematic and static conditions."),
            ("ebsd", "A measured polycrystal: windows of an orientation map (EBSD, an .ang "
             "or a .ctf file), its grains found from the disorientations of its points, "
             "each with its mean orientation; their stiffness by FFT."),
            ("laser_grains", "The grains of IN625 printed by laser powder bed fusion, layers "
             "scanned along x and y in turn: grown track by track from the crystals at the "
             "border of the melt pool, columns along the build direction; their stiffness by "
             "FFT."),
        ],
    ),
    (
        "Metallic alloys",
        "Microstructures of alloys: precipitates of every shape on the variants of their "
        "matrix, and the structures that their transformations leave.",
        [
            ("precipitates", "Plates of theta prime on the {100} planes of a turned aluminium "
             "crystal, their sizes coarsened by Ostwald ripening (the law of Lifshitz, Slyozov "
             "and Wagner), placed at random 5 nm apart at least."),
            ("superalloy", "The gamma/gamma-prime structure of a nickel-based superalloy: "
             "rounded cuboids of gamma prime at 60 % on the cubic array of the crystal, "
             "scattered in size and position, the gamma channels 50 nm wide, tertiary "
             "precipitates in them."),
            ("harmonic", "A harmonic structure: powder particles of 100 um whose shells of "
             "fine grains join into a network around cores of coarse grains, the shells 40 % "
             "of the volume."),
            ("ferrite_pearlite", "A ferrite-pearlite steel: polygonal ferrite and colonies of "
             "lamellae of ferrite and cementite in the prior austenite grains, lined with "
             "allotriomorphs of ferrite."),
            ("lath_martensite", "Lath martensite: packets on the close-packed planes of the "
             "prior austenite, blocks of pairs of Kurdjumov-Sachs variants, sub-blocks and "
             "laths, each with its crystal, and films of retained austenite."),
            ("titanium_lamellar", "A fully lamellar titanium alloy: colonies of alpha lamellae "
             "of the Burgers variants of the prior beta grains, ribs of beta between them, "
             "grain-boundary alpha."),
            ("titanium_bimodal", "A bimodal titanium alloy: primary alpha grains among grains "
             "of transformed beta, their fine lamellae of Burgers variants."),
            ("widmanstatten", "Widmanstätten ferrite: allotriomorphs along the austenite "
             "boundaries and sideplates growing from them on the habit planes of "
             "Kurdjumov-Sachs variants."),
            ("octahedrite", "The Widmanstätten pattern of an iron meteorite: kamacite plates on "
             "the four {111} planes of a crystal of taenite."),
            ("defective_polycrystal", "A polycrystal damaged by creep: cavities on the "
             "boundaries, carbides along the triple lines, plates of precipitates outside "
             "their free zones, microcracks on the boundaries across the load."),
            ("columnar_dendrites", "Columnar dendrites of a cast alloy: trunks 100 um apart, "
             "secondary arms along the <100> of their crystal every 25 um, in columnar grains, "
             "the eutectic between them."),
            ("equiaxed_dendrites", "Equiaxed dendrites: six primary arms along the <100> of "
             "each crystal and their secondary arms, stopped at the boundaries of their "
             "grains."),
            ("solidification_cells", "The cellular structure of laser powder-bed fusion: "
             "columnar cells of 1 um with segregated walls, in grains whose cells share their "
             "crystal."),
        ],
    ),
    (
        "Auxetic structures",
        "Lattices, rotating units and perforations whose Poisson's ratio is negative, each with "
        "the parameter of its mechanism and the closed forms of its ratios.",
        [
            ("auxetic_reentrant", "A re-entrant honeycomb at -30 degrees, h / l = 2: kinematic "
             "Poisson's ratios of -1, and the flexure and stretching of Masters and Evans, "
             "which its frame of beams reproduces."),
            ("auxetic_arrowhead", "A double arrowhead: nested chevrons sharing their tips, "
             "nu12 = -cot(theta1) cot(theta2) along the opening of the chevrons."),
            ("auxetic_stars", "Four-pointed stars joined at their re-entrant vertices: a "
             "Poisson's ratio of -0.69 at sharp points, positive for blunt ones."),
            ("auxetic_chiral", "A hexachiral honeycomb: rings joined by tangent ligaments that "
             "wind on them as they turn, a Poisson's ratio of -1 for thin ligaments."),
            ("auxetic_rotating_squares", "Rotating squares joined by hinges: -1 at every "
             "opening, and the modulus of the stiffness of their hinges."),
            ("auxetic_slits", "A sheet cut by orthogonal slits: the rotating squares of its "
             "limit of thin ligaments."),
            ("auxetic_reentrant_3d", "The re-entrant lattice of space: bow-ties in two planes "
             "sharing their period along z, negative ratios in every direction."),
            ("auxetic_slotted_cube", "Cubes cut by orthogonal slots: a Poisson's ratio of -0.50 "
             "in every direction of the cubic cell (FFT)."),
            ("pixelated_cell", "A cell of pixels: a quadrant of 4 x 4 pixels and its mirror "
             "images, one of the 1,663 in one piece, which passes on little of the force of "
             "a drop."),
            ("kirigami", "Rotating squares cut in a rubber sheet, written as one line of the "
             "notation of kirigami: P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4."),
            ("archimedean_kirigami", "The kirigami of the kagome tiling (Avanzini & Mizzi "
             "2026): slits along the edges turned about each vertex, a ligament between "
             "the two slits of each edge; triangles and hexagons turn as it is pulled, a "
             "Poisson's ratio of -0.36."),
        ],
    ),
    (
        "Cracked, interlocked and granular media",
        "Media of separate pieces: rocks broken by networks of cracks, layers of blocks that "
        "hold one another, packings of grains.",
        [
            ("rock_cracks", "Microcracks in a rock: penny-shaped cracks of isotropic normals "
             "and sizes of a truncated power law at the crack density 0.3 of Budiansky and "
             "O'Connell, free to intersect: their clusters, their percolation and the moduli "
             "of the cracked rock."),
            ("joint_sets", "A fractured rock mass: three sets of hexagonal joints of Fisher's "
             "law about their poles, their sizes of a truncated power law, at 1.5 m2 of "
             "fractures per m3."),
            ("interlocked_tetrahedra", "A layer of interlocked tetrahedra, each a quarter turn "
             "of its four neighbours, two of which hold it against moves up and two against "
             "moves down."),
            ("interlocked_panel", "A panel of interlocked truncated cubes standing on a body "
             "diagonal, their middle sections the hexagons of a tiling: a colour per block."),
            ("platonic_solids", "An interlocked assembly of identical Platonic solids: regular "
             "dodecahedra on a threefold axis, translates of one another, each held by six of "
             "its faces against those of its six neighbours."),
            ("interlocked_icosahedra", "A layer of interlocked icosahedra on a threefold axis: "
             "every other face of the twelve through their middle sections rests on a "
             "neighbour, three holding each block against moves up and three against moves "
             "down."),
            ("osteomorphic", "Two layers of osteomorphic blocks in the bond of bricks: their "
             "curved ends, convex and concave in turn, hold each block between its two "
             "neighbours along its row."),
            ("granular_spheres", "A dense granular packing: polydisperse spheres grown by "
             "hard-particle Monte Carlo to 55 % of the box, their contacts, coordination and "
             "fabric. A colour per grain."),
            ("platonic_packing", "A random packing of the five Platonic solids in equal "
             "numbers, turned at random and packed to 45 % of the box. A colour per grain."),
            ("jacks", "Jacks, the knucklebones of the game: three orthogonal arms through the "
             "centre of each grain, their arms interlaced at 20 % of the box."),
        ],
    ),
    (
        "Foams and lattices",
        "Architected materials: strut and plate lattices, regular or not, hierarchical "
        "lattices, fractal sponges and foams.",
        [
            ("strut_lattice", "An octet-truss strut lattice at 15 % relative density."),
            ("plate_lattice", "The cubic and octet plates of Berger, Wadley & McMeeking (2017) "
             "at 10 % relative density, in the ratio of thickness of an isotropic stiffness, "
             "which reaches the Hashin–Shtrikman bounds: its stiffness by finite elements on "
             "the exact mesh of its plates."),
            ("graded_lattice", "An octet lattice graded along x and turned by 45° about z, "
             "with its STL surface for additive manufacturing."),
            ("random_lattice", "An octet lattice with missing struts and displaced nodes, "
             "and the rigidity of its framework (Maxwell–Calladine)."),
            ("hierarchical_lattice", "A hierarchical lattice of hollow tubes: frames of "
             "octahedra of generation 1 (Rayneau-Kirkhope, Mao & Farr 2012)."),
            ("hierarchy", "An octet truss whose struts are cubic lattices running along "
             "them, whose struts are cubic lattices in turn (the model hierarchy: any models, "
             "four or five levels deep): its stiffness level by level from the smallest."),
            ("honeycomb_plane", "A hexagonal honeycomb of aluminium meshed exactly in its "
             "plane, its lumens the cells offset inward by half their walls: its stiffness "
             "and conductivity in space by the finite elements of the plane, the axial ones "
             "the fraction of the walls of aluminium's, the transverse ones near the beams "
             "of Gibson and Ashby."),
            ("sandwich_plate", "A sandwich panel: skins of aluminium over the exact cells "
             "of a hexagonal honeycomb core, the cell of the panel through its thickness "
             "solved as a periodic plate — its stiffness of Kirchhoff and Love (A, B, D), "
             "isotropic in its plane, stiffer than its skins alone as the walls of the core "
             "stretch with them, and its transverse shear by the bending gradient of Lebée "
             "and Sab."),
            ("scale_rich_network", "A scale-rich network: 500 ligaments of power-law "
             "thicknesses grown until they meet, at 40 % relative density (Both et al. "
             "2026)."),
            ("scale_rich_plates", "A scale-rich network in space: 400 plates of power-law "
             "thicknesses, each splitting a closed cell in two, at 30 % relative density."),
            ("menger_sponge", "The Menger sponge of level 3, of fractal dimension "
             "ln 20 / ln 3."),
            ("level_set_foam", "An open-cell copper foam as a level set of distance fields "
             "of packed ellipsoids (Degdeg & Dirrenberger 2026)."),
        ],
    ),
    (
        "Aperiodic tilings",
        "Struts along the edges of tilings that cover the plane or space without any "
        "period: quasi-periodic rhombi and rhombohedra and their periodic approximants, "
        "pinwheel triangles, and the aperiodic monotiles.",
        [
            ("aperiodic_tiling", "The cubic approximant 1/1 of the icosahedral tiling of "
             "golden rhombohedra (Ammann, Kramer and Neri), two periods along each axis, at "
             "10 % relative density, with the stiffness of its frame of beams."),
            ("penrose_lattice", "A window of a Penrose lattice in the plane: struts along "
             "the edges of the thick and thin rhombi of de Bruijn's pentagrid."),
            ("hat_lattice", "A lattice of hats, the aperiodic monotile of Smith, Myers, "
             "Kaplan and Goodman-Strauss (2024): a window of a large supertile of its "
             "metatiles, one hat in 1 + τ⁴ reflected."),
        ],
    ),
    (
        "TPMS and spinodoids",
        "Triply periodic minimal surfaces, as sheets or networks (the stiffness of the "
        "gyroid is under Linear homogenization), and the stochastic spinodoids.",
        [
            ("tpms", "A sheet gyroid at 20 % relative density, with its watertight STL "
             "surface."),
            ("spinodoid", "A cubic spinodoid: the level of a sum of 1000 waves of one "
             "wavelength within cones of 30° about the axes (Kumar et al. 2020), at 40 %, "
             "its specific surface against Rice's formula."),
            ("microgen", "A sheet of Schoen's I-WP surface built by "
             "[Microgen](https://github.com/3MAH/microgen) (3MAH), which morphoGen calls: "
             "any shape of Microgen with a field (TPMS, spinodoids, primitives) is taken as "
             "a model (needs the package microgen; cite Microgen when you use it)."),
        ],
    ),
    (
        "Additive manufacturing",
        "Architectures made into parts: graded and blended, filling shapes with walls and "
        "skins, in layers of several materials, written as STL, 3MF and STEP.",
        [
            ("graded_tpms", "A sheet of Schoen's I-WP graded from 10 % to 40 % relative "
             "density along z, each height at the level of its fraction, written as STL and "
             "as a STEP solid."),
            ("hybrid", "A gyroid sheet that turns into a Schwarz P sheet along a beam, the "
             "two blended across its middle by a sigmoid (Yang et al. 2014) at the level "
             "that keeps their density."),
            ("cell_arrangement", "A block of cells of two kinds, a column of octet lattices "
             "through Schwarz P sheets, which merge where they meet; layers, cores and maps "
             "of the cells are made the same way."),
            ("part", "A sandwich beam ready to print: a gyroid core between skins, with "
             "solid supports at its ends, written as STL and as a STEP solid (cylinders, "
             "tubes, spheres and closed surfaces of one's own are filled alike)."),
            ("printed_beads", "The beads of a part printed by material extrusion along a cubic "
             "infill at 20 %: three families of lines in each layer, which shift with the "
             "height; one period of the pattern and its stiffness by FFT."),
            ("tpms_layers", "A composite of three materials in the layers of a gyroid: the "
             "closed bodies of the three phases share their surfaces and tile the box, in one "
             "3MF file for multi-material printing and as STEP solids."),
        ],
    ),
    (
        "Automata and tilings",
        "Structures grown on lattices by local rules, and assemblies of building blocks.",
        [
            ("cellular_automaton", "A bicontinuous structure coarsened from noise by "
             "Vichniac's annealing rule."),
            ("activator_inhibitor", "Turing patterns of Young's activator–inhibitor "
             "automaton."),
            ("lattice_gas", "Three species of a reactive lattice gas separating on a "
             "hexagonal lattice (Jeulin 2021, §16.5)."),
            ("reaction_diffusion", "Turing patterns of the Gray–Scott reaction–diffusion "
             "system (Pearson 1993)."),
            ("tile_assembly", "A compatible assembly of pipe tiles drawn by wave function "
             "collapse: a network without dead ends."),
            ("patchy_tiles", "Patchy DNA-origami tiles (Lin et al. 2026) bonded by Langevin "
             "dynamics as the temperature falls: one patch per edge standing out by 0.6, a "
             "branched network of local sixfold motifs after a short anneal."),
        ],
    ),
    (
        "Growth",
        "Structures grown by a process in time: grains, aggregates and trees.",
        [
            ("nucleation_growth", "A Johnson–Mehl polycrystal: grains nucleated at a "
             "constant rate grow until they impinge (JMAK kinetics)."),
            ("aggregation", "Diffusion-limited aggregation: fractal clusters grown by "
             "random walkers (Witten & Sander 1981)."),
            ("vascular_tree", "A vascular tree grown by space colonization, its radii by "
             "Murray's law."),
            ("random_tree", "Random trees of a branching process (Galton–Watson) directed "
             "upward from the bottom face, their radii tapering by Murray's law (Jeulin "
             "2021)."),
            ("spinodal", "Spinodal decomposition: two interwoven phases of a symmetric "
             "mixture by the Cahn–Hilliard equation, at an age of their coarsening."),
        ],
    ),
    (
        "Bio-inspired",
        "Microstructures drawn from biology.",
        [
            ("nacre", "Nacre: staggered aragonite tablets bonded by a soft organic mortar "
             "(brick and mortar)."),
            ("bouligand", "A Bouligand twisted plywood: layers of fibres turned by 15° from "
             "one to the next (the dactyl club of the mantis shrimp)."),
            ("wood", "Softwood: radial files of tracheids through a growth ring, with "
             "rays."),
            ("osteons", "Cortical bone: osteons with their Haversian canals and cement "
             "lines, remodelled one after another."),
            ("trabecular_bone", "Trabecular bone or an open-cell foam: struts on the edges "
             "of relaxed, elongated Voronoi cells."),
            ("tissue_growth", "Bone tissue grown for 21 days into the square channels of a "
             "scaffold, at a speed proportional to the curvature of its surface where it is "
             "concave: the corners fill first, the surface rounds off (Bidan et al. 2013)."),
            ("bone_remodelling", "Trabecular bone of a vertebra shaped by its remodelling: "
             "packets of bone resorbed at random at its surface and deposited where the "
             "strain under the load is high open a dense block into trabeculae along the "
             "load, which coarsen (Dunlop et al. 2009; Hartmann et al. 2011)."),
            ("prismatic_layer", "The prismatic layer of the shell of Pinna nobilis: calcite "
             "prisms in organic walls whose sections coarsen along the growth axis as a "
             "polycrystal under grain growth (Bayerlein et al. 2014)."),
            ("wood_cells", "Spruce latewood: tracheids whose double walls are a middle "
             "lamella and S1, S2 and S3 layers wound at their microfibril angles, each layer "
             "turned by its fibrils for homogenization."),
            ("tesserae", "The tessellated cartilage of sharks and rays: mineralized tiles "
             "joined by fibrous joints over a core of cartilage (Jayasankar et al. 2017)."),
            ("suture", "A suture of the turtle shell: bony plates interlocked along a zigzag "
             "by a seam of collagen, the teeth locking in bending (Krauss et al. 2009)."),
            ("staggered_composite", "The mineral platelets of a collagen fibril as a "
             "tension-shear chain: platelets thirty times longer than thick in a running "
             "bond, their positions disordered as in Abid et al. (2018), homogenized by FFT "
             "against the model of Jäger and Fratzl."),
            ("crossed_lamellar", "The crossed-lamellar shell of the conch: three macrolayers "
             "0/90/0 of lamellae whose laths of aragonite dip by 45 degrees in turn, homogenized "
             "by FFT against the laminate of laminates (Li et al. 2017)."),
            ("tubules", "The wall of a horse hoof: elliptical tubules around their medullae, their "
             "lamellae wound in helices, half of the wall in an intertubular matrix, each sector "
             "of each lamella turned by its keratin filaments (Wang et al. 2016)."),
            ("foam_core_tube", "The quill of the American porcupine: a cortex of keratin around "
             "a foam of closed cells that grow from 45 to 81 um towards its centre, homogenized "
             "by FFT along the quill (Wang et al. 2016)."),
            ("swelling_honeycomb", "The wet keel of an ice plant seed capsule: elongated "
             "hexagonal cells whose lignified walls hold a swollen cellulosic layer, which opens "
             "them across their long axis (Harrington et al. 2011)."),
            ("stereom", "The stereom of a sea urchin plate: from the inside of the animal "
             "(below), a disordered, a Diamond and a Primitive network of calcite in one "
             "connected solid (Jessop et al. 2024)."),
            ("graded", "The stem of a palm graded in density from its centre to its "
             "periphery: the excursion of one Gaussian field in 16 rings whose solid fraction "
             "grows as the square of the radius, 2.44 times as stiff in bending as a uniform "
             "stem of the same mass (Liu et al. 2017)."),
        ],
    ),
    (
        "Food microstructures",
        "Ground coffee in an espresso puck, the wheat endosperm, chocolate, the flesh of "
        "fruits and the coconut shell: packed grains, dense suspensions, cellular tissues "
        "and their pores.",
        [
            ("food_coffee_bed", "An espresso puck: irregular coarse grains and fines of ground "
             "coffee tamped to the fraction of Kawakita's law, the fines twice as dense at the "
             "outlet (below), the grains swollen by water. A colour per grain."),
            ("food_wheat_endosperm", "A mealy wheat endosperm: lenticular A-type and spherical "
             "B-type starch granules in a protein matrix, inside cells walled by thin walls, "
             "air spaces between the granules. A colour per granule."),
            ("food_chocolate", "A micro-aerated milk chocolate: sugar crystals, cocoa and milk "
             "solids in cocoa butter at the volume fractions of its recipe, and bubbles of 45 um "
             "at 10 % of air (Bikos et al. 2021)."),
            ("food_dark_chocolate", "A dark chocolate of 70 % cocoa: sugar crystals and cocoa "
             "solids in cocoa butter, the fat continuous."),
            ("food_chocolate_bar", "A chocolate bar: a tablet of squares separated by V-grooves, "
             "whose section snaps along a groove in bending by the phase-field cohesive zone "
             "model."),
            ("food_apple", "The cortex of an apple: cells elongated radially, thin walls and 23 % "
             "of air in cavities and in channels along the edges of the cells (Verboven et al. "
             "2008)."),
            ("food_pear", "The cortex of a pear: round cells surrounded by a network of channels "
             "at 5.1 % of air, and groups of stone cells with thick lignified walls (Verboven et "
             "al. 2008)."),
            ("food_coconut", "The shell of a young coconut: stone cells with thick walls and small "
             "lumens joined by pit canals, crossed by hollow vascular bundles along the meridians "
             "(Gludovatz et al. 2017)."),
        ],
    ),
    (
        "Linear homogenization",
        "Apparent elastic and thermal properties, by finite elements on conforming meshes "
        "or by the FFT solver on voxels.",
        [
            ("homogenization_spheres", "The apparent moduli of stiff spheres in a soft "
             "matrix under the four boundary conditions (finite elements: 10-node "
             "tetrahedra whose edges follow the spheres)."),
            ("homogenization_gyroid", "The cubic stiffness tensor and the conductivity of a "
             "sheet gyroid cell (finite elements, quadratic tetrahedra)."),
            ("homogenization_voronoi", "The apparent moduli and stiffness tensor of a "
             "two-phase Voronoi mosaic (FFT)."),
            ("homogenization_polycrystal", "The apparent moduli of a copper polycrystal "
             "meshed grain by grain (finite elements)."),
            ("homogenization_polycrystal_inclusions", "A copper polycrystal with an "
             "amorphous grain-boundary phase and alumina inclusions (FFT)."),
            ("homogenization_mixed_loading", "Thermo-elastic loadings mixing strains and "
             "stresses on a unidirectional glass-epoxy composite."),
            ("homogenization_crystallization", "A partially crystallized material: grains "
             "of the Avrami law meshed conformingly (finite elements)."),
            ("homogenization_interphase", "Spheres, their interphase and the matrix meshed "
             "conformingly from the implicit function of each phase: three phases by finite "
             "elements whose nodes lie on the interfaces, with the level sets and the "
             "surfaces of the phases."),
        ],
    ),
    (
        "Nonlinear behaviours",
        "Loading paths of elasto-viscoplastic composites and polycrystals, a rubber in "
        "finite strains, a reduced model, a matrix that plasticity damages, and a porous "
        "cell whose walls come into contact.",
        [
            ("homogenization_viscoplastic", "SiC particles in a viscoplastic aluminium "
             "alloy: tension, relaxation and unloading (finite elements: 10-node "
             "tetrahedra, which do not lock when the matrix flows)."),
            ("homogenization_crystal_plasticity", "A nickel polycrystal pulled to 10 % in "
             "finite strains, Méric–Cailletaud crystal plasticity (finite elements)."),
            ("homogenization_crystal_plasticity_fft", "The same on 24³ voxels of 20 grains, "
             "to 5 % (the nonlinear FFT solver)."),
            ("homogenization_dislocations", "A nickel polycrystal whose slip is that of "
             "dislocations, pulled at 298 K and at 698 K: their density hardens the grains, "
             "and thermal activation softens them (the nonlinear FFT solver, 16³ voxels)."),
            ("homogenization_rubber", "A filled rubber stretched by half its length, "
             "unloaded and stretched again: the eight chains of Arruda and Boyce and the "
             "softening of Mullins, in finite strains (the nonlinear FFT solver)."),
            ("homogenization_ntfa", "A reduced model (NTFA) of an elasto-plastic composite "
             "trained on full-field paths."),
            ("homogenization_ductile_damage", "SiC particles in an aluminium matrix "
             "whose plasticity is coupled to Lemaitre's damage: the composite reaches its "
             "strength, softens as the matrix is damaged and unloads along its damaged "
             "modulus (the nonlinear FFT solver, a delayed damage)."),
            ("homogenization_contact", "Plates parted by gaps and held by pillars, "
             "compressed until the gaps close: the walls of the pores press on each other "
             "(self-contact with Coulomb's friction, in finite strains) and the cell "
             "stiffens fivefold."),
            ("homogenization_intergranular", "A polycrystal that breaks along its grain "
             "boundaries: cohesive interfaces between the grains of a Voronoi "
             "tessellation of cubic crystals. The stress passes a peak and falls to zero "
             "as a crack crosses the cell from boundary to boundary; the work that broke "
             "it is the fracture energy times the area of the crack."),
            ("homogenization_grain_fracture", "Cracks between the grains and through "
             "them: a polycrystal in crystal plasticity whose grain boundaries are "
             "cohesive and whose {100} planes cleave. With boundaries weaker than the "
             "planes the crack follows them (intergranular fracture); with strong ones it "
             "cuts through the grains along their cleavage planes (transgranular)."),
            ("homogenization_twinning", "The twins of a textured magnesium: a polycrystal "
             "whose axes c are near the load. A twin shears in one sense only: pulled, "
             "the grains twin and flow at a low stress; compressed, they do not twin and "
             "are twice as hard (crystal plasticity with twins, the nonlinear FFT "
             "solver)."),
            ("homogenization_detwinning", "The twins of a textured magnesium, there and "
             "back: pulled along the axes c of its grains, the polycrystal twins, and the "
             "lattices of its points become those of their predominant twins, grain by "
             "grain (86 degrees off: the polycrystal hardens), the turned volume of each "
             "grain following its twinned volume; brought back, the twins shear back at "
             "about the stress of the tension (detwinning), and the lattices turn back to "
             "those of their grains."),
            ("homogenization_cleavage", "The cleavage of a polycrystal of iron at a low "
             "temperature: the {100} planes of its grains open at their strength and "
             "soften (a crack band of one voxel), and a crack crosses the grains from "
             "plane to plane. With a softer slip the grains flow first: slip shields "
             "cleavage."),
            ("homogenization_slip_cleavage", "Cleavage that the slip nucleates: a "
             "polycrystal of iron whose grains slip far below the strength of their {100} "
             "planes. The slip of a crystal lowers that strength, and the damage of the "
             "planes eases the slip in return: the polycrystal yields, hardens, and breaks "
             "across a section once its grains have slipped enough, under a lower stress "
             "and at a smaller strain than with planes of a constant strength."),
            ("homogenization_cleavage_band", "Cleavage across a band of a given width: "
             "the {100} planes of a columnar polycrystal of iron regularized by their "
             "microdamage, a field that follows their damage over a length. A plane "
             "breaks across a band five voxels wide, whatever the grid, where the "
             "fracture energy of the planes is dissipated; the crack crosses the grains in "
             "a band that winds a little from one to the next, and the planes of its "
             "middle are broken through."),
            ("homogenization_crack_closure", "A cleavage crack that closes: a polycrystal "
             "of iron pulled until a crack has crossed its grains, then pushed. The "
             "opening of the cleavage planes goes back under a low pressure, and once "
             "the crack is closed the polycrystal carries the pressure as the sound one, "
             "its lips rubbing on each other (the unilateral condition of the planes, "
             "Coulomb's friction)."),
            ("homogenization_beremin", "The probability of cleavage of a ferritic steel "
             "(the local approach of Beremin): the Weibull stress of the voxels of a "
             "polycrystal that have yielded, each driven by the normal stress of the "
             "{100} planes of its grain, gives the probability that the weakest link of "
             "a tensile bar has failed, from nothing at the yield stress to a certainty "
             "as the steel hardens."),
            ("homogenization_fatigue", "Pores in a cast alloy under a tension that "
             "alternates: Dang Van's criterion of multiaxial fatigue on the stresses of "
             "a cycle maps the utilization of each point, the largest at the equators of "
             "the pores, and gives the factor of safety of the cell."),
            ("homogenization_debonding", "Glass beads that debond from their matrix: "
             "cohesive interfaces between the phases (a strength, a fracture energy, "
             "Coulomb's friction once broken). The composite softens to a matrix with "
             "holes in tension and finds most of its stiffness again in compression."),
        ],
    ),
    (
        "Fracture",
        "Cells that break along a loading path, by the phase-field method: cracks start, "
        "run and merge in the phases without being meshed or tracked; a planar section of "
        "the volume (`voxels.section`) makes them quick.",
        [
            ("fracture_composite", "Glass beads in a brittle epoxy pulled until a crack "
             "crosses the cell: the strength and the work of fracture of the composite."),
            ("fracture_rubber", "A perforated rubber sheet that tears at a stretch of 1.45, "
             "in finite strains: the ligaments between the holes break one after another."),
        ],
    ),
    (
        "Multiphysics: transport, couplings, harmonic regimes, flow and sound",
        "The other physics of the homogenization module on the same microstructures: "
        "transport of a scalar potential, weak and strong couplings (magnetoelasticity at "
        "finite strains among them), harmonic regimes, the "
        "flow of a fluid through the pores and the acoustics of porous media, and the "
        "extended finite elements that cut a regular grid by the interfaces "
        "([guide to the physics](physics.md)).",
        [
            ("homogenization_transport", "Thermal and electrical conductivities, "
             "permittivity and diffusivity of conducting, impermeable spheres in a polymer "
             "(FFT), with their bounds."),
            ("homogenization_piezoelectric", "A piezoelectric composite of barium titanate "
             "particles in a polymer: the displacement and the electric potential solved "
             "together, the constants of the effective law."),
            ("homogenization_viscoelastic", "Glass beads in a viscoelastic resin: storage "
             "and loss moduli over five decades of frequency, and the relaxation in time."),
            ("magnetorheological_elastomer", "A magnetorheological elastomer cured in a "
             "field: chains of carbonyl iron spheres in a soft silicone, its magnetization "
             "curve, the magnetostriction of a free rod and the stiffening of a film in a "
             "rheometer at finite strains, the displacement and the magnetic potential solved "
             "together."),
            ("homogenization_magnet", "The magnetic domains of a nanocrystalline Nd-Fe-B "
             "magnet along its hysteresis loop (micromagnetics): thirty grains of random easy "
             "axes coupled by their exchange, the coercive field and the remanence."),
            ("homogenization_crack_energy", "The effective crack energy of a ply across its "
             "fibres: the least energy of a crack through a periodic section for each normal, "
             "with bounds, round tough fibres along their weak interfaces."),
            ("homogenization_crack_front", "The toughness of a solid with balls twice as tough "
             "as their matrix, by the front of its crack: held by the balls, bowing out between "
             "them, and the width of the specimens that measure it."),
            ("homogenization_bridged_front", "Balls thirty times as tough as their matrix: the "
             "front of the crack goes round them and leaves them behind, bridges that hold it "
             "until they break in their turn; the load that drives it rises until then."),
            ("homogenization_crack_onset", "The stress under which the first crack appears in a "
             "porous glass, by the strength and the energy together: the finer the pores, the "
             "stronger the glass."),
            ("homogenization_poroelastic", "The poroelastic law of a porous solid: drained "
             "stiffness, tensor and modulus of Biot, undrained response with water in the "
             "pores."),
            ("hygromorph_bilayer", "A printed hygromorph: a passive layer of PLA under a layer "
             "of stripes of a soft polymer that swells, solved as a periodic plate — its "
             "curvatures per unit content of moisture, across the stripes 3.7 times those "
             "along them."),
            ("homogenization_xfem", "Extended finite elements: a regular grid cut by the "
             "level set of the spheres, elastic and thermal properties without a mesher."),
            ("homogenization_acoustic_foam", "The flow and the sound in an open-cell foam: "
             "Darcy's permeability by a Stokes flow through the pores, and the parameters of "
             "its equivalent fluid (tortuosity, characteristic lengths)."),
            ("perforated_panel", "A micro-perforated panel: holes of 0.4 mm through a steel "
             "sheet 0.4 mm thick, 1 % open, solved as a periodic plate — its stiffness, the "
             "permeance of its holes (their creeping flow) and their inertance (their "
             "potential flow), the parameters of the panel as a layer of an equivalent fluid "
             "over a cavity of air."),
        ],
    ),
    (
        "RVE studies",
        "The size of the representative volume element by the ensemble and window "
        "methods.",
        [
            ("rve_poisson_fibers", "The variance of the volume fraction and specific "
             "surface of Poisson fibres at five sizes (ensemble method)."),
            ("rve_poisson_fibers_fe", "The RVE sizes of the elastic and thermal properties "
             "of Poisson fibres, KUBC and MBC (finite elements)."),
            ("rve_voronoi_windows", "The window method on one large two-phase Voronoi "
             "mosaic."),
            ("rve_cellular_automaton", "The window method on a structure grown by a "
             "cellular automaton."),
            ("rve_crystal_plasticity_fft", "The RVE sizes of the elastic and viscoplastic "
             "responses of a polycrystal (Yang et al. 2019; FFT)."),
            ("rve_multiphysics", "The RVE sizes of several physics at once: bulk modulus, "
             "conductivity, swelling, loss modulus and the stress of a loading path of the "
             "same realizations (FFT)."),
        ],
    ),
    (
        "Topology optimization",
        "Periodic cells optimized for their homogenized properties; the images show their "
        "designs.",
        [
            ("optimize_bulk", "A 3D cell of maximal bulk modulus at 30 % of solid "
             "(method of moving asymptotes)."),
            ("optimize_auxetic", "A planar cell of negative Poisson's ratio, near -0.87 "
             "(method of moving asymptotes)."),
            ("optimize_auxetic_3d", "A 3D cell of negative Poisson's ratio along its three "
             "axes, near -0.14 on 24^3 voxels (method of moving asymptotes)."),
            ("optimize_conductivity", "A 3D cell of maximal conductivity at 30 % of solid "
             "(hybrid cellular automaton)."),
            ("optimize_intensity", "The intensity of a Boolean model of spheres designed "
             "for its conductivity along x: a random model trained on four realizations at "
             "once and checked on four others; the image shows its first realization."),
            ("optimize_fracture", "A planar cell designed for its fracture in random "
             "directions, its solid of random strength and toughness (stochastic fracture "
             "topology optimization, Berkovich & Buehler 2026), then certified in twelve "
             "directions; 2 x 2 cells."),
            ("optimize_heat_sink", "A plate heated all over and cooled by the middle of one "
             "side (on the left), filled with walls whose thicknesses follow the flux of heat, "
             "27.5 % of material; the run certifies the least compliance of any structure of "
             "this volume and solves the plate with its cells drawn, as in the image."),
            ("optimize_bracket", "A bracket held by two bolts, as light as the frequency of its "
             "first mode allows with the 200 g that it carries; the run proves how light any "
             "design on its grid can be, then meshes its smooth body, as in the image, and solves "
             "it again."),
        ],
    ),
    (
        "Laser-architectured sheets",
        "Steel sheets architectured by localized laser treatment, their tensile test and the "
        "optimization of the laser path (`morphogen laser`); the images show the hardness "
        "of the parallel part of the specimen through its thickness (the mean, the upper "
        "and the lower layers) and the axes of the tracks.",
        [
            ("laser_corrugated", "Corrugated tracks of martensite in an annealed 0.23 C "
             "steel by a double-sided laser (Wang 2022), and their amplitude and period "
             "optimized for the strength-ductility balance (Bayesian optimization)."),
            ("laser_bending", "A strip hardened on one face by longitudinal tracks in "
             "three-point bending: the number of tracks and the power optimized for the "
             "load at a deflection of 1 mm within a budget of laser energy."),
            ("laser_cells", "The corrugated track of Wang et al. (2023) drawn by a 1 mm spot "
             "on cells of 0.5 mm and changed by a cellular automaton (neighbour exchanges "
             "tested by finite elements) for the failure strain at a tensile strength of "
             "700 MPa, the martensite brittle; its tracks treated by the laser."),
        ],
    ),
    (
        "Parts from CAD files",
        "Parts read from their CAD files (STEP, IGES, BREP, meshes, CATIA and SolidWorks "
        "files) and computed with the homogenized behaviour of an architecture (`morphogen "
        "structure`); the image shows the macroscopic von Mises stress on the part, or that "
        "of each of its grains.",
        [
            ("structure_gyroid_beam", "A cantilever beam of 316L steel made of a gyroid "
             "sheet at 30 %: its STEP file meshed with 10-node tetrahedra, the effective "
             "stiffness of the gyroid computed on its cell, the local stresses of the sheet "
             "at the most loaded points against the yield strength of the steel, and the "
             "beam filled with the gyroid for printing."),
            ("structure_polycrystal", "The grains of a plate that turns at 26,000 rpm: "
             "2,700 grains of a nickel alloy drawn in the part, finer near its surface, the "
             "stress of each from the strain around it, its orientation and its neighbours, "
             "without meshing them; the most loaded ones and the law of the largest."),
        ],
    ),
    (
        "Lattice structures of struts",
        "Finite lattice structures built cell by cell, computed as frames of beams whose "
        "joints are stiffened, and their radii optimized (`morphogen lattice`); the image "
        "shows the struts as the optimization leaves them, their width and colour their "
        "radius.",
        [
            ("lattice_beam", "A beam of 12 x 2 x 4 hybrid cells of titanium (body-centred "
             "struts and the edges of the cubes) in three-point bending: Timoshenko beams "
             "whose joints are penalized, the radii optimized cell by cell for the stiffness "
             "at the same relative density (method of moving asymptotes), and the effective "
             "stiffness of its periodic cell."),
        ],
    ),
    (
        "Couplings and the whole chain",
        "Transient diffusion in a microstructure, and every step from the model to the "
        "figures and videos.",
        [
            ("diffusion", "Moisture uptake of a composite of hollow flax-like fibres "
             "exposed on two faces."),
            ("workflow", "The whole chain: model, voxels, conforming mesh, homogenization, "
             "a loading path, tables, figures and videos."),
        ],
    ),
]  # fmt: skip


def templates() -> list[str]:
    """The names of the templates of morphoGen."""
    return sorted(p.stem for p in TEMPLATES.glob("*.yaml"))


def config(name: str) -> dict:
    """The mapping of a template."""
    return yaml.safe_load((TEMPLATES / f"{name}.yaml").read_text(encoding="utf-8"))


def is_laser(spec: dict) -> bool:
    return "laser_sheet" in spec


def is_structure(spec: dict) -> bool:
    return "structure" in spec


def is_lattice(spec: dict) -> bool:
    return "lattice" in spec


def is_optimization(spec: dict) -> bool:
    return (
        any(
            section in spec
            for section in ("optimization", "fracture_design", "heat_design", "solid_part_design")
        )
        and "model" not in spec
        and (not is_laser(spec))
        and (not is_structure(spec))
        and (not is_lattice(spec))
    )


def is_fracture_design(spec: dict) -> bool:
    return "fracture_design" in spec


def is_heat_design(spec: dict) -> bool:
    return "heat_design" in spec


def is_solid_part_design(spec: dict) -> bool:
    return "solid_part_design" in spec


def commands(name: str, spec: dict) -> list[str]:
    """The commands that reproduce a template: its file, then its run."""
    out = [f"morphogen template {name} -o {name}.yaml"]
    if is_laser(spec):
        out.append(f"morphogen laser {name}.yaml")
    elif is_structure(spec):
        out.append(f"morphogen structure {name}.yaml")
    elif is_lattice(spec):
        out.append(f"morphogen lattice {name}.yaml")
    elif is_optimization(spec):
        out.append(f"morphogen optimize {name}.yaml")
    elif spec.get("seed") is None and name in RANDOM_WITHOUT_SEED:
        out.append(f"morphogen run {name}.yaml --seed {SEED}")
    else:
        out.append(f"morphogen run {name}.yaml")
    return out


def needs(spec: dict) -> list[str]:
    """The optional parts that a template needs besides the core."""
    outputs = spec.get("outputs") or {}
    out = []
    if is_structure(spec):
        out.append("gmsh (extra `cad`)")
    if is_solid_part_design(spec):
        out.append("the mesher MMG (extra `mesh`)")
    homogenization = spec.get("homogenization") or {}
    if "mesh" in spec or "conforming_mesh" in outputs:
        if homogenization.get("solver") == "fenicsx":
            out.append("FEniCSx")
        out.append("the mesher MMG (extra `mesh`)")
    if "surface" in outputs:
        out.append("scikit-image (extra `surface`)")
    if "visualization" in spec:
        out.append("VTK and ffmpeg (extra `video`)")
    return out


# -- the page ---------------------------------------------------------------------------------

HEADER = """\
# Gallery of examples

Each card below is one of the example configurations of morphoGen, its *templates*: the
image of its first realization, a line of description, the commands that reproduce it and
the configuration itself, to change at will. `morphogen template` lists them, `morphogen
template NAME -o NAME.yaml` writes one, `morphogen run NAME.yaml` runs it (`morphogen
optimize` for the topology optimizations, `morphogen laser` for the laser-architectured
sheets, `morphogen structure` for the parts from CAD files, `morphogen lattice` for the
lattice structures of struts), and the graphical interface (`morphogen gui`)
opens the form of each model filled with its template. The [tutorial](tutorial.md) walks
through a whole study; the [configuration reference](configuration.md) describes the configurations.

The images show the realization that `morphogen run` makes first (the realization 0 of the
seed of the template), in its domain: three faces of its box, each the section of the
microstructure computed in its plane, as the interface draws them (anti-aliased
interfaces, the colours of the phases, a colour per grain of a polycrystal). A planar
structure shows its x-y section, a template that studies a planar section of its volume
(`voxels.section`) that section, an optimization its design, and the thin structures that
the faces barely cut (the vascular tree, the aggregates, the networks of struts or fibres
and the open foams) the surface of their phase 1 in 3D. Some cards show a second
figure, what the run of the template computes: the curve of its loading path, or the
damage of a cell that broke, drawn from the files of the run. They are written by
`python docs/gallery/make_gallery.py`, which writes this page too.
"""


def card(name: str, text: str) -> str:
    """The card of a template (MyST Markdown)."""
    spec = config(name)
    lines = "\n".join(commands(name, spec))
    extra = needs(spec)
    note = f"\n\n*Needs {', '.join(extra)}.*" if extra else ""
    result = ""
    if name in RESULTS:
        result = f"""
```{{image}} _static/gallery/{name}_result.png
:alt: the result of {name}
:loading: lazy
```
"""
    return f"""\
:::{{container}} gallery-card
:name: gallery-{name.replace("_", "-")}

```{{image}} _static/gallery/{name}.png
:alt: {name}
:loading: lazy
```
{result}
**`{name}`** — {text}{note}

```bash
{lines}
```

<details><summary>Configuration</summary>

```{{literalinclude}} ../src/morphogen/templates/{name}.yaml
:language: yaml
```

</details>
:::
"""


def page() -> str:
    """The text of docs/gallery.md."""
    parts = [HEADER]
    for title, text, cards in FAMILIES:
        parts.append(f"## {title}\n\n{text}\n\n::::{{container}} gallery\n")
        parts.extend(card(name, line) for name, line in cards)
        parts.append("::::\n")
    return "\n".join(parts)


def gallery_names() -> list[str]:
    """The templates of the cards, in their order."""
    return [name for _, _, cards in FAMILIES for name, _ in cards]


# -- the images -------------------------------------------------------------------------------


def _domain_of(cfg):
    """The domain and the key of the seed of the first realization that ``morphogen run``
    makes (the largest size of an ensemble study)."""
    from morphogen.domain import Domain

    rve = cfg.rve
    if rve is None or rve.method != "ensemble":
        return cfg.domain, (0,)
    size = float(rve.sizes[-1])
    domain = Domain(
        size=(size,) * 3, origin=cfg.domain.origin, periodic=cfg.domain.periodic,
        unit=cfg.domain.unit,
    )  # fmt: skip
    return domain, (len(rve.sizes) - 1, 0)


def realization(name: str):
    """The microstructure of the image of a template: its first realization, or the
    design of an optimization."""
    from morphogen.config import load_config
    from morphogen.seeding import derive_seed

    path = TEMPLATES / f"{name}.yaml"
    spec = config(name)
    if is_optimization(spec):
        from morphogen.optimization.run import load_optimization_config

        cfg = load_optimization_config(path)
        design = cfg.optimization.run(np.random.default_rng(cfg.seed))
        return design.to_microstructure()
    cfg = load_config(path)
    domain, key = _domain_of(cfg)
    seed = cfg.seed if cfg.seed is not None else SEED
    micro = cfg.model.generate(domain, derive_seed(seed, *key))
    if cfg.seed is None and name not in RANDOM_WITHOUT_SEED:  # deterministic, as stated
        other = cfg.model.generate(domain, derive_seed(seed + 1, *key))
        # on 64^3 voxels: 24^3 missed the random height of the layers of nacre
        if not np.array_equal(micro.voxelize(shape=64).data, other.voxelize(shape=64).data):
            raise RuntimeError(f"{name}: a random model without a seed: add it to "
                               "RANDOM_WITHOUT_SEED")  # fmt: skip
    return micro


def _colour_kind(micro, cuts) -> str:
    """How the sections are coloured: ``grains`` (a colour per grain in phase 1, the
    polycrystals), ``labels`` (a colour per cell: mosaics of one phase) or ``phase``."""
    if all(s.labels is None for s in cuts):
        return "phase"
    if getattr(micro, "orientations", None) is not None:
        return "grains"
    if all(np.all(s.phase == s.phase.flat[0]) for s in cuts):
        return "labels"
    return "phase"


def _rgb(sec, kind: str, grain_phases=(1,)) -> np.ndarray:
    """The colours of a section (float, 0 to 255): of ``grains``, a colour per grain in the
    phases of the grains (``grain_phases`` of the structure, phase 1 by default)."""
    from morphogen.viz import sections as vs

    phase = vs.render(sec, "phase").astype(np.float32)
    if kind == "phase" or sec.labels is None:
        return phase
    cells = vs.render(sec, "labels", contour=True).astype(np.float32)
    if kind == "labels":
        return cells
    grains = np.isin(sec.phase, np.asarray(grain_phases))
    return np.where(grains[..., None], cells, phase)


#: The faces seen: the normal axis, the position of the plane (0: lower face, 1: upper
#: face), the corner of the face and its two edges along the axes of the plane, as
#: multiples of the lengths of the box, and the shading of the face
FACES = (
    (2, 1.0, (0, 0, 1), (1, 0, 0), (0, 1, 0), 1.0),  # top: x, y
    (1, 0.0, (0, 0, 0), (1, 0, 0), (0, 0, 1), 0.86),  # front: x, z
    (0, 1.0, (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.72),  # right: y, z
)
#: Colour of the edges of the box
EDGE = np.array([40.0, 40.0, 40.0])


def _projection(azimuth: float = 38.0, elevation: float = 28.0) -> np.ndarray:
    """The rows of the orthographic projection to the screen (right, up) of a view from
    the side x+, y-, z+."""
    a, e = np.radians(azimuth), np.radians(elevation)
    eye = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    right = np.cross([0.0, 0.0, 1.0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    return np.array([right, up])


def _axonometry(micro, canvas, resolution: int, kind: str | None = None) -> np.ndarray:
    """RGBA (uint8) of three faces of the box of a microstructure in axonometry, coloured
    as ``kind`` says (as :func:`_colour_kind` chooses by default)."""
    from morphogen.viz import sections as vs

    lengths = np.asarray(micro.domain.lengths, dtype=float)
    cuts = [vs.section(micro, axis, fraction, resolution) for axis, fraction, *_ in FACES]
    kind = kind or _colour_kind(micro, cuts)
    proj = _projection()
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * lengths
    screen = corners @ proj.T
    lo, hi = screen.min(axis=0), screen.max(axis=0)
    w, h = canvas[0] * SUPERSAMPLE, canvas[1] * SUPERSAMPLE
    margin = 0.03
    scale = min(w * (1 - 2 * margin) / (hi[0] - lo[0]), h * (1 - 2 * margin) / (hi[1] - lo[1]))
    centre = 0.5 * (lo + hi)
    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pu = centre[0] + (cols - 0.5 * w) / scale  # screen coordinates of the pixel centres
    pv = centre[1] - (rows - 0.5 * h) / scale
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)
    line = 1.1 * SUPERSAMPLE  # pixels of the edges
    for sec, (_, _, corner, ea, eb, shade) in zip(cuts, FACES, strict=True):
        o = proj @ (np.asarray(corner) * lengths)
        a = proj @ (np.asarray(ea) * lengths)
        b = proj @ (np.asarray(eb) * lengths)
        inverse = np.linalg.inv(np.column_stack([a, b]))
        s = inverse[0, 0] * (pu - o[0]) + inverse[0, 1] * (pv - o[1])
        t = inverse[1, 0] * (pu - o[0]) + inverse[1, 1] * (pv - o[1])
        inside = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
        if not inside.any():
            continue
        colours = _rgb(sec, kind, getattr(micro, "grain_phases", (1,)))
        n_rows, n_cols = colours.shape[:2]
        col = np.clip((s[inside] * n_cols).astype(int), 0, n_cols - 1)
        row = np.clip(((1.0 - t[inside]) * n_rows).astype(int), 0, n_rows - 1)
        face = colours[row, col] * shade
        area = abs(a[0] * b[1] - a[1] * b[0]) * scale**2
        across = np.minimum(  # distance to the edges of the face, in pixels
            np.minimum(s[inside], 1 - s[inside]) * area / (np.linalg.norm(b) * scale),
            np.minimum(t[inside], 1 - t[inside]) * area / (np.linalg.norm(a) * scale),
        )
        edge = np.clip(line - across, 0.0, 1.0)[:, None]
        rgb[inside] = face + edge * (EDGE - face)
        alpha[inside] = 1.0
    return _downsampled(rgb, alpha)


def _downsampled(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """RGBA (uint8) of a supersampled image, averaged by blocks (colours weighted by their
    opacity)."""
    f = SUPERSAMPLE
    h, w = alpha.shape[0] // f, alpha.shape[1] // f
    a = alpha[: h * f, : w * f].reshape(h, f, w, f).mean(axis=(1, 3))
    weighted = (rgb * alpha[..., None])[: h * f, : w * f].reshape(h, f, w, f, 3).sum(axis=(1, 3))
    count = alpha[: h * f, : w * f].reshape(h, f, w, f).sum(axis=(1, 3))
    colour = weighted / np.maximum(count, 1e-9)[..., None]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(colour), 0, 255)
    out[..., 3] = np.clip(np.rint(255 * a), 0, 255)
    return out


def _flat(micro, canvas, axis: int = 2, fraction: float = 0.5) -> np.ndarray:
    """RGBA (uint8) of a section of a structure fitted in the canvas: the x-y section of a
    planar structure, or the section normal to ``axis`` at ``fraction`` of the box."""
    from morphogen.models.planar import plane_axes
    from morphogen.viz import sections as vs

    u, v = plane_axes(axis)
    lengths = np.asarray(micro.domain.lengths, dtype=float)[[u, v]]
    width, height = canvas
    fit = min(width / lengths[0], height / lengths[1])
    n = round(max(lengths[0], lengths[1]) * fit)
    sec = vs.section(micro, axis, fraction, n)
    colours = _rgb(sec, _colour_kind(micro, [sec]), getattr(micro, "grain_phases", (1,)))
    rows, cols = colours.shape[:2]
    out = np.zeros((height, width, 4), dtype=np.uint8)
    top, left = (height - rows) // 2, (width - cols) // 2
    out[top : top + rows, left : left + cols, :3] = np.clip(np.rint(colours), 0, 255)
    out[top : top + rows, left : left + cols, 3] = 255
    return out


def _surface(micro, canvas, solid: int | None = None, phase: int = 1) -> np.ndarray:
    """RGBA (uint8) of the surface of the phase 1 (or ``phase``) of a microstructure seen in
    3D, on a transparent background (:func:`morphogen.viz.video.turntable_frames`: VTK off
    screen, on :data:`SURFACE_VOXELS` voxels along the longest edge); with ``solid``, that
    of all its phases but the matrix, on ``solid`` voxels along the longest edge."""
    from morphogen.image import VoxelImage
    from morphogen.viz.video import turntable_frames

    voxels = micro.voxelize(shape=solid or SURFACE_VOXELS)
    # the axes (x, z, -y), so that the camera of the turntable, which looks along -z with
    # y up before turning, sees the box from the side x+, y-, z+ with z up, as the faces
    if solid is not None:
        data = (voxels.data > 0).astype(np.uint8)
    elif phase != 1:
        data = (voxels.data == phase).astype(np.uint8)
    else:
        data = voxels.data
    data = np.flip(np.transpose(data, (0, 2, 1)), axis=2)
    sx, sy, sz = voxels.spacing
    turned = VoxelImage(np.ascontiguousarray(data), spacing=(sx, sz, sy))
    size = (canvas[0] * SUPERSAMPLE, canvas[1] * SUPERSAMPLE)
    frames = turntable_frames(turned, phase=1, frames=1, size=size, elevation=28.0, azimuth=38.0)
    rgb = frames[0].astype(np.float32)
    alpha = (rgb.min(axis=2) < 255).astype(np.float32)  # the white background
    return _downsampled(rgb, alpha)


def image(micro, canvas=CANVAS, *, surface: bool = False, section=None,
          solid: int | None = None, kind: str | None = None,
          phase: int = 1) -> np.ndarray:  # fmt: skip
    """RGBA (uint8) of the image of a microstructure: three faces of its box, the x-y
    section of a planar structure (thinner than a twentieth of its width, as the
    interface takes them), with ``surface`` the surface of its phase 1 (or ``phase``) in 3D
    (``solid``: of all its phases but the matrix, on that many voxels), or with ``section``
    (the axis and the position of a plane, as a fraction of the box) that section: the one
    that a template with ``voxels.section`` studies; ``kind``: the colours of the faces of a
    box (:func:`_colour_kind`)."""
    lengths = np.asarray(micro.domain.lengths, dtype=float)
    if surface:
        return _surface(micro, canvas, solid, phase)
    if section is not None:
        return _flat(micro, canvas, *section)
    if lengths[2] < 0.05 * lengths[:2].max():
        return _flat(micro, canvas)
    resolution = int(1.6 * max(canvas))
    return _axonometry(micro, canvas, resolution, kind)


def save_png(rgba: np.ndarray, path: Path, colours: int = COLOURS) -> int:
    """Write an RGBA image as a PNG of at most ``colours`` colours (Pillow); its size in
    bytes."""
    from PIL import Image

    picture = Image.fromarray(rgba, "RGBA").quantize(
        colours, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    picture.save(path, optimize=True)
    return path.stat().st_size


def fracture_design_image(name: str, canvas=CANVAS) -> np.ndarray:
    """RGBA of a fracture design: its black-and-white cell, 2 x 2 (the design run, without
    its certification)."""
    from morphogen.optimization.fracture import load_fracture_config, optimize_fracture

    cfg = load_fracture_config(TEMPLATES / f"{name}.yaml")
    design = optimize_fracture(seed=cfg.seed, jobs=cfg.jobs, **cfg.settings)
    return _plane_tile(np.tile(design.binary(), (2, 2)), canvas)


def heat_design_image(name: str, canvas=CANVAS) -> np.ndarray:
    """RGBA of a part designed for the conduction of heat: its cells drawn at their size (the
    design run, without its bound)."""
    from morphogen.optimization.heat_run import build_heat_design, load_heat_config

    cfg = load_heat_config(TEMPLATES / f"{name}.yaml")
    design = build_heat_design(cfg).run()
    return _plane_tile(design.draw(**cfg.resolve[0])[:, :, 0], canvas)


def solid_part_design_image(name: str, canvas=CANVAS) -> np.ndarray:
    """RGBA of a part designed for its stiffness: its smooth body in axonometry, lit from above
    (the design run, without its bound nor its check)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from morphogen.optimization.solid_parts.run import (
        build_solid_part_design,
        load_solid_part_config,
    )

    design = build_solid_part_design(load_solid_part_config(TEMPLATES / f"{name}.yaml")).run()
    surface = design.body.mesh(order=1).body.surface
    triangles = surface.vertices[surface.faces]
    light = np.array([-0.35, -0.55, 0.76])
    shade = 0.55 + 0.45 * np.clip(surface.face_normals() @ light, 0.0, 1.0)
    colours = np.column_stack([shade[:, None] * np.array([110, 145, 195]) / 255.0,
                               np.ones(len(shade))])  # fmt: skip
    width, height = canvas
    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes((0, 0, 1, 1), projection="3d")
    ax.set_axis_off()
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colours, edgecolors=colours,
                                         linewidths=0.2))  # fmt: skip
    lower, upper = triangles.reshape(-1, 3).min(axis=0), triangles.reshape(-1, 3).max(axis=0)
    centre, half = 0.5 * (lower + upper), 0.5 * float(np.max(upper - lower))
    for set_limits, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centre, strict=True):
        set_limits(c - 0.68 * half, c + 0.68 * half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=38, azim=-62)
    drawn = FigureCanvasAgg(fig)
    drawn.draw()
    return np.asarray(drawn.buffer_rgba()).copy()


def _plane_tile(cells: np.ndarray, canvas=CANVAS) -> np.ndarray:
    """RGBA of the solid fractions of the pixels of a plane, x to the right and y up."""
    width, height = canvas
    nx, ny = cells.shape
    side = min(width, height) - 16
    xi = np.minimum((np.arange(side) + 0.5) * nx / side, nx - 1).astype(int)
    yi = np.minimum((np.arange(side) + 0.5) * ny / side, ny - 1).astype(int)
    view = cells[np.ix_(xi, yi[::-1])].T[..., None]
    if cells.dtype.kind == "f" and nx > side:  # thin walls: the mean over each pixel
        from PIL import Image

        picture = Image.fromarray(cells[:, ::-1].T.astype(np.float32))
        view = np.asarray(picture.resize((side, side), Image.Resampling.BOX))[..., None]
    out = np.zeros((height, width, 4), dtype=np.uint8)
    top, left = (height - side) // 2, (width - side) // 2
    solid, void = np.array([52, 78, 120, 255]), np.array([236, 240, 245, 255])
    out[top : top + side, left : left + side] = np.rint(view * solid + (1 - view) * void)
    return out


def structure_image(name: str, canvas=CANVAS) -> np.ndarray:
    """RGBA of a structure template: the part in axonometry, its faces coloured by the
    macroscopic von Mises stress of their elements, or by that of their grains (the template
    run in a temporary folder, its outputs and its filling left out)."""
    import tempfile

    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from morphogen.structures.run import load_structure_config, run_structure

    spec = config(name)
    spec["structure"].pop("fill", None)
    spec["structure"]["local"] = False
    spec["outputs"] = {"fields": [], "solvers": []}
    with tempfile.TemporaryDirectory() as folder:
        spec["outputs"]["directory"] = folder
        cfg = load_structure_config(spec)
        captured = {}
        from morphogen.structures import problem as module

        solve = module.StructuralProblem.solve

        def keep(self, **options):
            captured["result"] = solve(self, **options)
            return captured["result"]

        module.StructuralProblem.solve = keep
        try:
            _, outdir = run_structure(cfg)
        finally:
            module.StructuralProblem.solve = solve
        grains = _rows(outdir / f"{cfg.name}_grains.csv") if cfg.grains else None
    result = captured["result"]
    cad = result.problem.cad
    triangles = result.problem.mesh.nodes[cad.faces[:, :3]]
    values = result.von_mises[cad.elements]
    if grains is not None:  # small triangles, each in the grain of its nearest centre
        from morphogen.mesh.grains import grains_at

        for _ in range(3):
            a, b, c = np.moveaxis(triangles, 1, 0)
            ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
            triangles = np.concatenate(
                [np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
            )
        centres = np.column_stack([grains["x"], grains["y"], grains["z"]])
        values = grains["von_mises"][grains_at(triangles.mean(axis=1), centres)]
    width, height = canvas
    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes((0, 0, 1, 1), projection="3d")
    ax.set_axis_off()
    colours = colormaps["viridis"](values / max(float(values.max()), 1e-300))
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colours, edgecolors="none"))
    lower, upper = triangles.reshape(-1, 3).min(axis=0), triangles.reshape(-1, 3).max(axis=0)
    centre, half = 0.5 * (lower + upper), 0.5 * float(np.max(upper - lower))
    for set_limits, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centre, strict=True):
        set_limits(c - 0.55 * half, c + 0.55 * half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=28, azim=-58)
    drawn = FigureCanvasAgg(fig)
    drawn.draw()
    return np.asarray(drawn.buffer_rgba()).copy()


def lattice_image(name: str, canvas=CANVAS) -> np.ndarray:
    """RGBA of a lattice template: its struts in axonometry, their width and colour the
    radii that its run leaves them (optimized, or those of the template), drawn from the
    back to the front (the template run in a temporary folder, without its homogenization,
    fields and figures)."""
    import tempfile

    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    from morphogen.lattices.run import load_lattice_config, run_lattice
    from morphogen.lattices.structure import LatticeStructure

    spec = config(name)
    spec["homogenization"] = False
    with tempfile.TemporaryDirectory() as folder:
        spec["outputs"] = {"directory": folder, "vtu": False, "figures": False}
        run_lattice(load_lattice_config(spec))
        kept = "optimized.json" if spec.get("optimization") else "structure.json"
        structure = LatticeStructure.load(Path(folder) / kept)
    lines = structure.nodes[structure.struts]
    radii = np.asarray(structure.radii, dtype=float)
    elevation, azimuth = 24.0, -62.0
    eye = np.array([np.cos(np.radians(elevation)) * np.cos(np.radians(azimuth)),
                    np.cos(np.radians(elevation)) * np.sin(np.radians(azimuth)),
                    np.sin(np.radians(elevation))])  # fmt: skip
    order = np.argsort(lines.mean(axis=1) @ eye, kind="stable")  # the farthest first
    width, height = canvas
    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes((0, 0, 1, 1), projection="3d")
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    ax.set_proj_type("ortho")
    span = float(np.ptp(radii))
    t = (radii - radii.min()) / span if span > 0 else np.full(len(radii), 0.5)
    widths = 7.0 * radii / float(radii.max())  # points: the thickest strut 7 pt wide
    ax.add_collection3d(Line3DCollection(lines[order], colors=colormaps["viridis"](t[order]),
                                         linewidths=widths[order], capstyle="round"))  # fmt: skip
    lower, upper = structure.nodes.min(axis=0), structure.nodes.max(axis=0)
    for set_limits, lo, hi in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lower, upper,
                                  strict=True):  # fmt: skip
        set_limits(lo, hi)
    ax.set_box_aspect(tuple(np.maximum(upper - lower, 1e-9)))
    ax.view_init(elev=elevation, azim=azimuth)
    drawn = FigureCanvasAgg(fig)
    drawn.draw()
    return np.asarray(drawn.buffer_rgba()).copy()


def laser_image(name: str, canvas=CANVAS) -> np.ndarray:
    """RGBA of a laser template: the hardness of the parallel part of its specimen under
    the pattern of the template (the mean through the thickness, the upper and the lower
    layers, stacked), the axes of the tracks in cyan."""
    from matplotlib import colormaps

    from morphogen.laser.run import hardness_map, load_laser_config

    cfg = load_laser_config(TEMPLATES / f"{name}.yaml")
    case = cfg.case
    path = case.path()
    maps = hardness_map(case, path, resolution=0.05)
    h = maps["hardness"]
    views = [h.mean(axis=2), h[:, :, 0], h[:, :, -1]]
    lo, hi = float(h.min()), float(h.max())
    width, height = canvas
    nx, ny = views[0].shape
    strip = round(width * ny / nx)
    gap = max(4, (height - 3 * strip) // 4)
    out = np.zeros((height, width, 4), dtype=np.uint8)
    cmap = colormaps["inferno"]
    xi = np.minimum((np.arange(width) + 0.5) * nx / width, nx - 1).astype(int)
    yi = np.minimum((np.arange(strip) + 0.5) * ny / strip, ny - 1).astype(int)
    x0, x1, y0, y1 = case.specimen.band()
    top = gap
    for view in views:
        img = (view[np.ix_(xi, yi[::-1])].T - lo) / max(hi - lo, 1e-9)
        rgba = (255 * cmap(img)).astype(np.uint8)
        for t in path:  # the axes of the tracks
            pts = t.points
            u = np.linspace(0.0, 1.0, 4 * width)
            seg = (
                np.interp(u * (len(pts) - 1), np.arange(len(pts)), pts[:, 0]),
                np.interp(u * (len(pts) - 1), np.arange(len(pts)), pts[:, 1]),
            )
            col = ((seg[0] - x0) / (x1 - x0) * width).astype(int)
            row = ((y1 - seg[1]) / (y1 - y0) * strip).astype(int)
            ok = (col >= 0) & (col < width) & (row >= 0) & (row < strip)
            rgba[row[ok], col[ok]] = (64, 224, 255, 255)
        out[top : top + strip] = rgba
        top += strip + gap
    return out


# -- the results of the runs -------------------------------------------------------------------


def run_template(name: str, folder: Path) -> Path:
    """A template run as ``morphogen run`` does, in ``folder``: its output directory."""
    from morphogen import pipeline
    from morphogen.config import load_config

    spec = config(name)
    spec["outputs"]["directory"] = str(folder / name)
    if spec.get("seed") is None and name in RANDOM_WITHOUT_SEED:
        spec["seed"] = SEED
    return pipeline.run(load_config(spec))


def _rows(path: Path) -> dict[str, np.ndarray]:
    """The columns of a table of curves (.csv) as arrays."""
    import csv

    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if rows[0][k] != ""}


def _driven(spec: dict) -> tuple[str, dict, str]:
    """The name of the first loading path of a template, its mapping and the component
    of the strain that it drives the furthest."""
    name, path = next(iter(spec["homogenization"]["paths"].items()))
    component = max(path["strain"], key=lambda c: np.abs(np.atleast_1d(path["strain"][c])).max())
    return name, path, component


def _axes(ax, xlabel: str, ylabel: str) -> None:
    """Axes drawn in an ink legible on light and dark pages, on a transparent ground."""
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK, labelsize=12)
    ax.set_xlabel(xlabel, color=INK, fontsize=13)
    ax.set_ylabel(ylabel, color=INK, fontsize=13)
    ax.grid(True, color=INK, alpha=0.25, lw=0.6)


def _curve(ax, name: str, outdir: Path, options: dict) -> None:
    """The stress of the first path of a template against its strain (its stretch, or
    the time), a colour per segment of the path."""
    from matplotlib.ticker import MaxNLocator

    spec = config(name)
    path_name, path, component = _driven(spec)
    stem = spec["outputs"]["name"]
    table = _rows(next(outdir.glob(f"{stem}_*_{path_name}_periodic.csv")))
    strain, stress, times = table[f"E{component}"], table[f"S{component}"], table["time"]
    against_time = bool(options.get("time"))
    x = times if against_time else 1.0 + strain if options.get("stretch") else strain
    ends = [float(t) for t in path["times"]]
    labels = options.get("labels") or [None] * (len(ends) - 1)
    colours: dict = {}  # of the segments drawn so far, by their label
    for k, (t0, t1) in enumerate(itertools.pairwise(ends)):
        sel = (times >= t0 - 1e-12) & (times <= t1 + 1e-12)
        if against_time:
            sel &= times > 0.0  # a logarithmic axis
        label = labels[k]
        new = label is None or label not in colours
        colour = colours.setdefault(label, CURVES[len(colours) % len(CURVES)])
        ax.plot(x[sel], stress[sel], "-o", ms=3.5, lw=2.2, color=colour,
                label=label if new else None)  # fmt: skip
    if any(labels):
        legend = ax.legend(frameon=False, fontsize=12, loc="best" if against_time else "upper left")
        for text in legend.get_texts():
            text.set_color(INK)
    if against_time:
        ax.set_xscale("log")
        _axes(ax, "time", f"stress {component}")
        return
    what = "stretch" if options.get("stretch") else "strain"
    kind = "nominal stress" if options.get("stretch") else "stress"
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))  # small strains: long tick labels
    _axes(ax, f"{what} {component}", f"{kind} {component}")


def _paths(ax, name: str, outdir: Path, options: dict) -> None:
    """The stress of each path of a template against its strain."""
    from matplotlib.ticker import MaxNLocator

    spec = config(name)
    stem = spec["outputs"]["name"]
    component = _driven(spec)[2]
    for k, (path, label) in enumerate(options["labels"].items()):
        table = _rows(next(outdir.glob(f"{stem}_*_{path}_periodic.csv")))
        ax.plot(table[f"E{component}"], table[f"S{component}"], "-o", ms=3.5, lw=2.2,
                color=CURVES[k % len(CURVES)], label=label)  # fmt: skip
    for text in ax.legend(frameon=False, fontsize=12, loc="lower right").get_texts():
        text.set_color(INK)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    _axes(ax, f"strain {component}", f"stress {component}")


def _damage(ax, name: str, outdir: Path) -> None:
    """The damage at the end of the path of a template that breaks, on its phases: the
    colours of the phases, and the broken voxels from red to yellow."""
    from matplotlib import colormaps

    from morphogen import io
    from morphogen.config import load_config
    from morphogen.viz.png import PALETTE

    spec = config(name)
    stem = spec["outputs"]["name"]
    last = sorted(outdir.glob(f"{stem}_*_periodic_*.vti"))[-1]
    fields = {im.name: im for im in io.read_vti(last, names=["damage"])}
    damage = np.asarray(fields["damage"].data, dtype=float)
    phases = np.asarray(load_config(spec).voxels.image(realization(name)).data)
    axis = int(np.argmin(damage.shape))  # the normal of the section
    d = np.take(damage, damage.shape[axis] // 2, axis=axis)
    ph = np.take(phases, phases.shape[axis] // 2, axis=axis)
    rgb = PALETTE[np.minimum(ph, len(PALETTE) - 1)].astype(float) / 255.0
    hot = colormaps["autumn"](np.clip(d, 0.0, 1.0))[..., :3]
    alpha = np.clip(1.6 * d, 0.0, 1.0)[..., None]
    picture = rgb + alpha * (hot - rgb)
    ax.imshow(np.transpose(picture, (1, 0, 2)), origin="lower", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(INK)
    ax.set_title("damage at the end", color=INK, fontsize=13)


def _fatigue(left, right, name: str, outdir: Path) -> None:
    """The fatigue of a cycle of a template: the utilization of the elements of a slice
    through the worst point (on the left), and the share of the volume above each
    utilization (on the right)."""
    from matplotlib import colormaps
    from matplotlib.collections import PolyCollection

    from morphogen import io

    spec = config(name)
    stem = spec["outputs"]["name"]
    data = io.read_vtu(next(outdir.glob(f"{stem}_*_fatigue.vtu")))
    points, cells = data["points"], data["cells"][:, :4]
    value = np.asarray(data["cell_data"]["fatigue_utilization"], dtype=float)
    corners = points[cells]
    centres = corners.mean(axis=1)
    edges = corners[:, 1:] - corners[:, :1]
    volume = np.abs(np.einsum("ei,ei->e", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))) / 6
    judged = np.isfinite(value)
    worst = int(np.nanargmax(value))
    # a slice across the second axis through the worst element: the load is horizontal
    size = float(np.cbrt(np.median(volume)))
    near = judged & (np.abs(centres[:, 1] - centres[worst, 1]) < 0.75 * size)
    faces = corners[near][:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]][..., [0, 2]]
    colours = colormaps["magma"](np.repeat(value[near] / np.nanmax(value), 4))
    left.add_collection(PolyCollection(faces.reshape(-1, 3, 2), facecolors=colours,
                                       edgecolors="none"))  # fmt: skip
    left.set_xlim(points[:, 0].min(), points[:, 0].max())
    left.set_ylim(points[:, 2].min(), points[:, 2].max())
    left.set_aspect("equal")
    left.set_xticks([])
    left.set_yticks([])
    left.set_facecolor("none")
    for side in left.spines.values():
        side.set_color(INK)
    left.set_title(f"utilization (up to {np.nanmax(value):.2f})", color=INK, fontsize=13)
    order = np.argsort(value[judged])
    sorted_values = value[judged][order]
    above = 1.0 - np.cumsum(volume[judged][order]) / volume[judged].sum()
    keep = above > 0
    right.plot(sorted_values[keep], above[keep], lw=2.2, color=CURVES[0])
    right.set_yscale("log")
    right.set_ylim(1e-6, 2.0)
    _axes(right, "utilization", "share of the volume above")


def _twinning(left, right, name: str, outdir: Path) -> None:
    """The paths of a template whose crystals twin: the magnitude of the stress of each
    against that of its strain (on the left), and the twinned fraction (on the right)."""
    from matplotlib.ticker import MaxNLocator

    spec = config(name)
    stem = spec["outputs"]["name"]
    for k, (path_name, path) in enumerate(spec["homogenization"]["paths"].items()):
        component = max(
            path["strain"], key=lambda c: np.abs(np.atleast_1d(path["strain"][c])).max()
        )
        table = _rows(next(outdir.glob(f"{stem}_*_{path_name}_periodic.csv")))
        strain = np.abs(table[f"E{component}"])
        left.plot(strain, np.abs(table[f"S{component}"]), "-o", ms=3.5, lw=2.2, color=CURVES[k],
                  label=path_name)  # fmt: skip
        right.plot(strain, table["twin_fraction"], "-o", ms=3.5, lw=2.2, color=CURVES[k])
    legend = left.legend(frameon=False, fontsize=12, loc="lower right")
    for text in legend.get_texts():
        text.set_color(INK)
    for ax, label in ((left, "|stress|"), (right, "twinned fraction")):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        _axes(ax, "|strain|", label)


def _cycle(left, right, name: str, outdir: Path, options: dict) -> None:
    """The path of a template whose load is reversed: its stress against its strain (on
    the left), and a quantity of its curve against the strain (``options["quantity"]``,
    on the right; dashed, another one: ``options["also"]``, the two named by
    ``options["legend"]``), the way there and the way back in two colours."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    spec = config(name)
    stem = spec["outputs"]["name"]
    path_name, path = next(iter(spec["homogenization"]["paths"].items()))
    component = max(path["strain"], key=lambda c: np.abs(np.atleast_1d(path["strain"][c])).max())
    table = _rows(next(outdir.glob(f"{stem}_*_{path_name}_periodic.csv")))
    strain = table[f"E{component}"]
    turn = int(np.argmax(strain))  # the end of the way there
    parts = ((slice(0, turn + 1), "there"), (slice(turn, None), "back"))
    for k, (part, label) in enumerate(parts):
        left.plot(strain[part], table[f"S{component}"][part], "-o", ms=3.0, lw=2.2,
                  color=CURVES[k], label=label)  # fmt: skip
        right.plot(strain[part], table[options["quantity"]][part], "-o", ms=3.0, lw=2.2,
                   color=CURVES[k])  # fmt: skip
        if options.get("also"):
            right.plot(strain[part], table[options["also"]][part], "--", lw=1.8, color=CURVES[k])
    left.axhline(0.0, color=INK, lw=0.6, alpha=0.5)
    legends = [left.legend(frameon=False, fontsize=12, loc="best")]
    if options.get("also"):
        handles = [Line2D([], [], color=INK, lw=2.2, marker="o", ms=3.0),
                   Line2D([], [], color=INK, lw=1.8, ls="--")]  # fmt: skip
        legends.append(right.legend(handles, options["legend"], frameon=False, fontsize=11,
                                    loc="lower right", handlelength=1.4))  # fmt: skip
    for legend in legends:
        for text in legend.get_texts():
            text.set_color(INK)
    for ax, label in ((left, "stress"), (right, options["label"])):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        _axes(ax, "strain", label)


def _beremin(left, right, name: str, outdir: Path) -> None:
    """The path of a template judged by the criterion of Beremin: its stress and its
    Weibull stress against its strain (on the left), the probability of failure (on the
    right)."""
    from matplotlib.ticker import MaxNLocator

    spec = config(name)
    path_name, _, component = _driven(spec)
    stem = spec["outputs"]["name"]
    table = _rows(next(outdir.glob(f"{stem}_*_{path_name}_periodic.csv")))
    strain = table[f"E{component}"]
    left.plot(strain, table[f"S{component}"], "-o", ms=3.5, lw=2.2, color=CURVES[0],
              label=f"stress {component}")  # fmt: skip
    left.plot(strain, table["beremin_weibull"], "-o", ms=3.5, lw=2.2, color=CURVES[2],
              label="Weibull stress")  # fmt: skip
    legend = left.legend(frameon=False, fontsize=12, loc="lower right")
    for text in legend.get_texts():
        text.set_color(INK)
    right.plot(strain, table["beremin_probability"], "-o", ms=3.5, lw=2.2, color=CURVES[2])
    right.set_ylim(-0.03, 1.03)
    for ax, label in ((left, "stress"), (right, "probability of failure")):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        _axes(ax, f"strain {component}", label)


def _field(ax, name: str, outdir: Path, options: dict) -> None:
    """A field of the voxels at the end of the path of a template (``options["field"]``,
    between 0 and 1), on a section through the middle of the cell across the load (normal
    to the second axis, or to ``options["normal"]``)."""
    from matplotlib import colormaps

    from morphogen import io

    spec = config(name)
    stem = spec["outputs"]["name"]
    last = sorted(outdir.glob(f"{stem}_*_periodic_*.vti"))[-1]
    fields = {im.name: im for im in io.read_vti(last, names=[options["field"]])}
    values = np.asarray(fields[options["field"]].data, dtype=float)
    normal = options.get("normal", 1)  # by default, the plane of the axes 1 and 3
    section = np.take(values, values.shape[normal] // 2, axis=normal)
    ax.imshow(colormaps["magma"](np.clip(section.T, 0.0, 1.0)), origin="lower",
              interpolation="nearest")  # fmt: skip
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(INK)
    ax.set_title(options.get("title", options["field"]), color=INK, fontsize=13)


def _plane(left, right, name: str, outdir: Path, options: dict) -> None:
    """The mesh of the plane of the run of a template, its grains, or its phases without
    grains (left), and the field ``options["field"]`` of the result ``options["result"]`` on
    its triangles (right)."""
    from matplotlib import colormaps
    from matplotlib.collections import PolyCollection

    from morphogen import io
    from morphogen.viz.png import PALETTE, label_colors

    stem = config(name)["outputs"]["name"]
    mesh = io.read_tri_mesh(sorted(outdir.glob(f"{stem}_*_tri.vtu"))[0])
    corners = mesh.nodes[mesh.elements[:, :3]]
    grid = io.read_vtu(sorted(outdir.glob(f"{stem}_*_{options['result']}.vtu"))[0])
    values = np.asarray(grid["cell_data"][options["field"]], dtype=float)
    lo, hi = np.percentile(values, [1.0, 99.0])
    shade = colormaps["magma"](np.clip((values - lo) / max(hi - lo, 1e-300), 0.0, 1.0))
    if mesh.cell is not None:
        grains, what = label_colors(mesh.cell) / 255.0, "grains"
    else:
        grains, what = PALETTE[mesh.phase % len(PALETTE)] / 255.0, "phases"
    for ax, colours, title in ((left, grains, what), (right, shade, options["title"])):
        ax.add_collection(
            PolyCollection(corners, facecolors=colours, edgecolors="face", linewidths=0.3)
        )  # (no seams between the triangles)
        ax.set_xlim(mesh.lower[0], mesh.upper[0])
        ax.set_ylim(mesh.lower[1], mesh.upper[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(INK)
        ax.set_title(title, color=INK, fontsize=13)


def _flow(left, right, name: str, outdir: Path) -> None:
    """The speeds of the flows of the plane through the pores of the first mesh of the run
    of a template: under a force along x, across the fibres (left), and along them (right),
    on the triangles of the pores; the fibres in grey."""
    from matplotlib import colormaps
    from matplotlib.collections import PolyCollection

    from morphogen import io
    from morphogen.config import load_config
    from morphogen.homogenization.plane_flow import plane_permeability

    spec = config(name)
    materials = load_config(spec).homogenization.materials
    mesh = io.read_tri_mesh(sorted(outdir.glob(f"{spec['outputs']['name']}_*_tri.vtu"))[0])
    flow = plane_permeability(mesh, materials, fields=True)
    pores = flow["pores"]
    solid = mesh.select(~np.isin(mesh.phase, np.unique(pores.phase)))
    flows = ((left, np.linalg.norm(flow["velocity"][0], axis=1), "flow across the fibres"),
             (right, np.abs(flow["velocity"][2][:, 2]), "flow along the fibres"))  # fmt: skip
    for ax, speed, title in flows:
        values = speed[pores.elements].mean(axis=1)
        top = max(float(np.percentile(values, 99.0)), 1e-300)  # (the hot spots of the gaps)
        shade = colormaps["viridis"](np.clip(values / top, 0.0, 1.0))
        ax.add_collection(PolyCollection(pores.nodes[pores.elements[:, :3]], facecolors=shade,
                                         edgecolors="face", linewidths=0.3))  # fmt: skip
        ax.add_collection(PolyCollection(solid.nodes[solid.elements[:, :3]], facecolors="0.75",
                                         edgecolors="face", linewidths=0.3))  # fmt: skip
        ax.set_xlim(mesh.lower[0], mesh.upper[0])
        ax.set_ylim(mesh.lower[1], mesh.upper[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(INK)
        ax.set_title(title, color=INK, fontsize=13)


def _hysteresis(left, right, name: str, outdir: Path) -> None:
    """The hysteresis loop of the first realization of a template (right: the
    magnetization along the field against the field, in tesla) and its domains on the
    descending branch where the magnetization is nearest zero (left: the middle section
    across z, the direction of the magnetization in the plane as the hue and its
    component along z as the lightness, white along the field)."""
    from morphogen import io
    from morphogen.homogenization.magnetics import MU0
    from morphogen.homogenization.micromagnetics import domain_colours

    stem = config(name)["outputs"]["name"]
    table = _rows(next(outdir.glob(f"{stem}_*_hysteresis_periodic.csv")))
    field, magnetization = table["field"], table["magnetization"]
    top = int(np.argmax(field))
    low = top + int(np.argmin(field[top:]))
    step = top + int(np.argmin(np.abs(magnetization[top : low + 1])))
    state = next(outdir.glob(f"{stem}_*_hysteresis_periodic_{step + 1}.vti"))
    arrays = {im.name: np.asarray(im.data, dtype=float) for im in io.read_vti(state)}
    m = np.stack([arrays[f"m_{a}"] for a in "xyz"], axis=-1)
    k = m.shape[2] // 2
    rgb = domain_colours(m[:, :, k], arrays["phase"][:, :, k] > 0)
    left.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", interpolation="nearest")
    left.set_xticks([])
    left.set_yticks([])
    for side in left.spines.values():
        side.set_color(INK)
    left.set_title(f"domains at {MU0 * field[step]:.1f} T", color=INK, fontsize=13)
    right.plot(MU0 * field, magnetization, "-o", ms=3.5, lw=2.2, color=CURVES[0])
    right.plot(MU0 * field[step], magnetization[step], "o", ms=8, color=CURVES[2])
    _axes(right, "applied field μ0H (T)", "M / Ms along it")


def _cracks(left, right, name: str, outdir: Path, options: dict) -> None:
    """The crack of one normal of a template (left: ``options["crack"]``, on the phases of
    the section) and the effective crack energies of all its normals (right: a polar plot,
    the same for opposite normals)."""
    import csv

    from morphogen import io

    stem = config(name)["outputs"]["name"]
    image = next(outdir.glob(f"{stem}_*_crack_energy_periodic.vti"))
    arrays = {im.name: np.asarray(im.data, dtype=float)[:, :, 0] for im in io.read_vti(image)}
    crack = arrays[f"crack_{options['crack']}"]
    rgb = np.where(arrays["phase"][..., None] > 0, 0.72, 0.93) * np.ones(3)
    share = np.clip(4.0 * crack / crack.max(), 0.0, 1.0)[..., None]
    colour = np.array([int(CURVES[2][k : k + 2], 16) / 255 for k in (1, 3, 5)])
    left.imshow(np.transpose(rgb * (1.0 - share) + colour * share, (1, 0, 2)), origin="lower",
                interpolation="nearest")  # fmt: skip
    left.set_xticks([])
    left.set_yticks([])
    for side in left.spines.values():
        side.set_color(INK)
    left.set_title(options["title"], color=INK, fontsize=13)
    with image.with_suffix(".csv").open(encoding="utf-8", newline="") as f:
        rows = [[float(r[k]) for k in ("nx", "ny", "energy")] for r in csv.DictReader(f)]
    nx, ny, energies = np.array(rows).T
    angles = np.arctan2(ny, nx)
    angles = np.concatenate([angles, angles + np.pi, angles[:1]])
    right.plot(angles, np.concatenate([energies, energies, energies[:1]]), "-o", ms=4, lw=2.2,
               color=CURVES[0])  # fmt: skip
    right.set_ylim(0.0, 1.0)
    right.set_yticks([0.5, 1.0])
    right.patch.set_alpha(0.0)
    right.tick_params(colors=INK, labelsize=10)
    right.grid(color=INK, alpha=0.35)
    right.spines["polar"].set_color(INK)
    right.set_title("energy, by the normal", color=INK, fontsize=13)


def _fronts(left, right, name: str, outdir: Path, options: dict) -> None:
    """The front of a crack held in the layer ``options["layer"]`` of the voxels of a template,
    normal to z, that grows along x (left: fronts at equal distances on the phases, that which
    holds the longest in bold), and the energy release rate that it needs on its way (right),
    with the toughness of the plane, its mean, and the least energy of a crack free to leave
    it."""
    import csv

    from morphogen.config import load_config
    from morphogen.fracture import CrackFrontProblem

    cfg = load_config(config(name))
    image = realization(name).voxelize(**cfg.voxels.kwargs())
    toughness = cfg.homogenization.crack_front["toughness"]
    problem = CrackFrontProblem.from_image(image, toughness, normal="z", growth="x",
                                           index=options["layer"])  # fmt: skip
    path = problem.solve()
    long, wide = (n * h for n, h in zip(problem.shape, problem.spacing, strict=True))
    phases = image.data[:, :, options["layer"]]
    left.imshow(np.where(phases.T > 0, 0.72, 0.93), origin="lower", extent=(0, long, 0, wide),
                cmap="gray", vmin=0, vmax=1, interpolation="nearest")  # fmt: skip
    z = (np.arange(problem.shape[1]) + 0.5) * problem.spacing[1]
    steps = np.linspace(path.steady, len(path.order), 25).astype(int)[:-1]
    for step, width, colour in [*((s, 1.0, CURVES[0]) for s in steps),
                                (path.critical, 2.6, CURVES[2])]:  # fmt: skip
        front = path.front(step)
        for turn in range(path.periods + 1):  # (the growth repeats at each period)
            left.plot(front - turn * long, z, lw=width, color=colour)
    left.set_xlim(0, long)
    left.set_ylim(0, wide)
    left.set_xticks([])
    left.set_yticks([])
    for side in left.spines.values():
        side.set_color(INK)
    left.set_title("the front held by the balls", color=INK, fontsize=13)
    # the largest needs in intervals of the last period, extrapolated as the toughness
    needs = [np.array([part.max() for part in np.array_split(g[-(len(g) // path.periods) :], 60)])
             for g in (path.needed, path.coarse[0])]  # fmt: skip
    at = (np.arange(60) + 0.5) * long / 60
    right.plot(at, 2.0 * needs[0] - needs[1], lw=2.0, color=CURVES[0])
    stem = config(name)["outputs"]["name"]
    with next(outdir.glob(f"{stem}_*_crack_energy_periodic.csv")).open(encoding="utf-8") as f:
        least = next(float(r["energy"]) for r in csv.DictReader(f) if r["name"] == "z")
    levels = (("toughness", path.toughness, CURVES[2]), ("mean", path.mean, INK),
              ("round\nthe balls", least, INK))  # fmt: skip
    for label, level, colour in levels:
        right.plot([0, long], [level, level], "--", lw=1.4, color=colour)
        right.text(1.03 * long, level, label, color=colour, fontsize=11, va="center")
    right.set_xlim(0, 1.5 * long)
    right.set_xticks(np.arange(0, long + 1, 2))
    _axes(right, "position (diameters)", "energy release rate")


def _bridges(left, right, name: str, outdir: Path, options: dict) -> None:
    """The plane of a template at the largest load of the front that crosses the layer
    ``options["layer"]`` of its voxels, normal to z, along x (left: the crack, the bridges that it
    has left behind and the balls ahead), and the load that takes the front further (right), with
    that of a front that breaks all the balls and the mean toughness of the plane."""
    from morphogen.config import load_config
    from morphogen.fracture import BridgedFrontProblem, CrackFrontProblem

    cfg = load_config(config(name))
    image = realization(name).voxelize(**cfg.voxels.kwargs())
    options = {"normal": "z", "growth": "x", "index": options["layer"]}
    toughness = cfg.homogenization.crack_front["toughness"]
    problem = BridgedFrontProblem.from_image(image, toughness, **options)
    front = problem.solve()
    size, wide = problem.spacing[0], front.width
    plane = front.state()
    balls = np.resize(problem.toughness > 1.0, plane.shape)  # (the map, period after period)
    shades = np.array([[(0.86, 0.92, 0.98), (0.93,) * 3, (0.92, 0.41, 0.20)],
                       [(0.74, 0.84, 0.95), (0.72,) * 3, (0.92, 0.41, 0.20)]])  # fmt: skip
    long = len(plane) * size
    left.imshow(shades[balls.astype(int), plane].transpose(1, 0, 2), origin="lower",
                extent=(0, long, 0, wide), interpolation="nearest")  # fmt: skip
    x, z = (np.arange(n) * size + 0.5 * size for n in plane.shape)
    left.contour(x, z, (plane == 1).T.astype(float), [0.5], colors=CURVES[0], linewidths=1.6)
    at = (plane != 1).mean() * long
    left.set_xlim(at - 1.25 * wide, at + 0.2 * wide)
    left.set_xticks([])
    left.set_yticks([])
    for side in left.spines.values():
        side.set_color(INK)
    left.set_title("the bridges behind the front", color=INK, fontsize=13)
    x, load = front.resistance()
    right.plot(np.r_[0.0, x], np.r_[1.0, load], lw=2.0, color=CURVES[0])
    end = 1.02 * x[-1]
    levels = (("round\nthe balls", front.toughness, CURVES[0]),
              ("through\nall of them", CrackFrontProblem(problem.toughness).peak(), CURVES[2]),
              ("mean", front.mean, INK))  # fmt: skip
    for label, level, colour in levels:
        if colour != CURVES[0]:
            right.plot([0, x[-1]], [level, level], "--", lw=1.4, color=colour)
        right.text(end, level, label, color=INK, fontsize=11, va="center")
    right.set_xlim(0, 1.6 * x[-1])
    right.set_ylim(0, None)
    right.set_xticks(np.arange(0, x[-1] + 1, 6))
    _axes(right, "growth (diameters)", "energy release rate")


def _onset(left, right, name: str, outdir: Path, options: dict) -> None:
    """The first cracks of the porous cell of a template under a tension along y (left: for the
    ``options["sizes"]`` of the cell, on its pores), and the stresses under which they appear
    against the radius of the pores (right), with that at which the peak of the stress alone
    reaches the strength."""
    import csv

    spec = config(name)
    micro, radius = realization(name), float(spec["model"]["radius"])
    with next(outdir.glob(f"{spec['outputs']['name']}_*_onset_periodic.csv")).open(
            encoding="utf-8") as f:  # fmt: skip
        rows = [{k: float(r[k]) for k in ("size", "load", "length", "strength_load", "x", "y",
                                          "angle")} for r in csv.DictReader(f)]  # fmt: skip
    rows.sort(key=lambda r: r["size"])
    side = np.asarray(micro.domain.lengths[:2], dtype=float)
    pores = micro.voxelize((600, 600, 1)).data[:, :, 0] > 0
    rgb = np.where(pores.T[..., None], 0.93, 0.72) * np.ones(4)
    rgb[..., 3] = pores.T  # (over the cracks, which go on beyond the pores)
    left.set_facecolor("0.72")
    left.imshow(rgb, origin="lower", extent=(0, side[0], 0, side[1]), zorder=3)
    shown = [r for r in rows if r["size"] in options["sizes"]]
    for k, row in enumerate(shown):
        c, turn = row["size"], np.radians(row["angle"])
        ends = np.array([[0.0, 0.0], [np.cos(turn), np.sin(turn)]]) * row["length"] / c
        ends = ends + np.array([row["x"], row["y"]]) / c
        for i, j in itertools.product((-1, 0, 1), repeat=2):
            x, y = (ends + side * (i, j)).T
            left.plot(x, y, lw=6.5 - 2.0 * k, color=CURVES[(0, 2, 3)[k]], solid_capstyle="butt",
                      label=f"{c * radius:g} µm" if i == j == 0 else None)  # fmt: skip
    left.set_xlim(0, side[0])
    left.set_ylim(0, side[1])
    left.set_xticks([])
    left.set_yticks([])
    for edge in left.spines.values():
        edge.set_color(INK)
    left.set_title("the first cracks", color=INK, fontsize=13)
    sizes = radius * np.array([r["size"] for r in rows])
    right.semilogx(sizes, [r["load"] for r in rows], "-", lw=2.2, color=INK)
    for row in rows:
        k = [r["size"] for r in shown].index(row["size"]) if row in shown else None
        colour = INK if k is None else CURVES[(0, 2, 3)[k]]
        right.plot(radius * row["size"], row["load"], "o", ms=8, color=colour)
    peak = min(r["strength_load"] for r in rows)
    right.axhline(peak, ls="--", lw=1.4, color=INK)
    right.text(sizes[0], peak, "the peak of the stress", color=INK, fontsize=11, va="top")
    right.set_ylim(0.0, 1.1 * max(r["load"] for r in rows))
    _axes(right, "radius of the pores (µm)", "first crack (MPa)")


def _strand(left, right, name: str, outdir: Path) -> None:
    """The mechanics of the cell of a strand (``strand_mechanics``): the bending moment
    against the curvature under tension (left: the way there and the cycle, with the slopes
    of Papailiou's bounds, the wires sliding and stuck), and the stiffnesses of the cell in
    tension, coupling and torsion over those of the thin rods (right)."""
    import csv
    import json

    stem = config(name)["outputs"]["name"]
    with next(outdir.glob(f"{stem}_*_strand_bending.csv")).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kappa = 1e3 * np.array([float(r["curvature"]) for r in rows])  # 1/m
    moment = 1e-6 * np.array([float(r["moment_1"]) for r in rows])  # kN m
    report = json.loads(next(outdir.glob(f"{stem}_*_strand.json")).read_text(encoding="utf-8"))
    least, most = (1e-9 * v for v in report["bending_bounds"])  # kN m2
    turn = int(np.argmax(kappa))
    parts = ((slice(0, turn + 1), "loading"), (slice(turn, None), "cycle"))
    for k, (part, label) in enumerate(parts):
        left.plot(kappa[part], moment[part], "-o", ms=3.0, lw=2.2, color=CURVES[k], label=label)
    span = np.array([kappa.min(), kappa.max()])
    left.plot(span, least * span, "--", lw=1.4, color=CURVES[2], label="sliding")
    reach = float(np.max(np.abs(moment))) / most
    left.plot([-reach, reach], [-most * reach, most * reach], ":", lw=1.8, color=CURVES[3],
              label="stuck")  # fmt: skip
    legend = left.legend(
        frameon=False,
        fontsize=9.5,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.3,
        columnspacing=0.9,
    )
    for text in legend.get_texts():
        text.set_color(INK)
    _axes(left, "curvature (1/m)", "moment (kN m)")
    k, rods = np.array(report["tangent"]["values"]), np.array(report["thin_rods"]["values"])
    ratios = [k[0, 0] / rods[0, 0], 0.5 * (k[0, 3] + k[3, 0]) / (0.5 * (rods[0, 1] + rods[1, 0])),
              k[3, 3] / rods[1, 1]]  # fmt: skip
    x = np.arange(3)
    right.bar(x, ratios, 0.55, color=CURVES[0])
    right.axhline(1.0, color=INK, lw=1.0)
    right.set_xticks(x, ["N / ε", "N / τ", "M / τ"])
    right.set_ylim(0.8, 1.1)
    _axes(right, "", "cell / thin rods")
    right.tick_params(axis="x", labelsize=11)


def result_image(name: str, outdir: Path, canvas=RESULT_CANVAS) -> np.ndarray:
    """RGBA of the figure of the result of a template of :data:`RESULTS`, from the files
    of its run in ``outdir``."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    options = RESULTS[name]
    fig = Figure(figsize=(canvas[0] / 100.0, canvas[1] / 100.0), dpi=100, layout="constrained")
    fig.patch.set_alpha(0.0)
    if options["kind"] == "fracture":
        left, right = fig.subplots(1, 2, width_ratios=(1.0, 1.25))
        _damage(left, name, outdir)
        _curve(right, name, outdir, options)
    elif options["kind"] == "fatigue":
        left, right = fig.subplots(1, 2, width_ratios=(1.0, 1.25))
        _fatigue(left, right, name, outdir)
    elif options["kind"] == "twinning":
        left, right = fig.subplots(1, 2)
        _twinning(left, right, name, outdir)
    elif options["kind"] == "cycle":
        left, right = fig.subplots(1, 2)
        _cycle(left, right, name, outdir, options)
    elif options["kind"] == "beremin":
        left, right = fig.subplots(1, 2)
        _beremin(left, right, name, outdir)
    elif options["kind"] == "field":
        left, right = fig.subplots(1, 2, width_ratios=(1.0, 1.25))
        _field(left, name, outdir, options)
        _curve(right, name, outdir, options)
    elif options["kind"] == "plane":
        left, right = fig.subplots(1, 2)
        _plane(left, right, name, outdir, options)
    elif options["kind"] == "flow":
        left, right = fig.subplots(1, 2)
        _flow(left, right, name, outdir)
    elif options["kind"] == "hysteresis":
        left, right = fig.subplots(1, 2, width_ratios=(1.0, 1.25))
        _hysteresis(left, right, name, outdir)
    elif options["kind"] == "cracks":
        left = fig.add_subplot(1, 2, 1)
        _cracks(left, fig.add_subplot(1, 2, 2, projection="polar"), name, outdir, options)
    elif options["kind"] in ("fronts", "bridges", "onset"):
        wide = 1.3 if options["kind"] == "bridges" else 1.0
        left, right = fig.subplots(1, 2, width_ratios=(wide, 1.15))
        draw = {"fronts": _fronts, "bridges": _bridges, "onset": _onset}[options["kind"]]
        draw(left, right, name, outdir, options)
    elif options["kind"] == "strand":
        left, right = fig.subplots(1, 2, width_ratios=(1.4, 1.0))
        _strand(left, right, name, outdir)
    elif options["kind"] == "paths":
        _paths(fig.subplots(), name, outdir, options)
    else:
        _curve(fig.subplots(), name, outdir, options)
    drawn = FigureCanvasAgg(fig)
    drawn.draw()
    return np.asarray(drawn.buffer_rgba()).copy()


def render_result(name: str) -> tuple[int, float]:
    """The figure of the result of a template written (the template run in a temporary
    folder); its size in bytes and the time taken."""
    import tempfile

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        outdir = run_template(name, Path(folder))
        size = save_png(result_image(name, outdir), IMAGES / f"{name}_result.png")
    return size, time.perf_counter() - t0


def render(name: str) -> tuple[int, float]:
    """The image of a template written; its size in bytes and the time taken."""
    t0 = time.perf_counter()
    if is_laser(config(name)):
        size = save_png(laser_image(name), IMAGES / f"{name}.png")
        return size, time.perf_counter() - t0
    if is_fracture_design(config(name)):
        size = save_png(fracture_design_image(name), IMAGES / f"{name}.png")
        return size, time.perf_counter() - t0
    if is_heat_design(config(name)):
        size = save_png(heat_design_image(name), IMAGES / f"{name}.png")
        return size, time.perf_counter() - t0
    if is_solid_part_design(config(name)):
        size = save_png(solid_part_design_image(name), IMAGES / f"{name}.png")
        return size, time.perf_counter() - t0
    if is_structure(config(name)):
        size = save_png(structure_image(name), IMAGES / f"{name}.png")
        return size, time.perf_counter() - t0
    if is_lattice(config(name)):
        size = save_png(lattice_image(name), IMAGES / f"{name}.png")
        return size, time.perf_counter() - t0
    micro = realization(name)
    rgba = image(micro, surface=name in SURFACE, section=_studied_section(name, micro),
                 solid=SOLID.get(name), kind="labels" if name in BY_LABELS else None,
                 phase=SURFACE_PHASE.get(name, 1))  # fmt: skip
    size = save_png(rgba, IMAGES / f"{name}.png")
    return size, time.perf_counter() - t0


def _studied_section(name: str, micro):
    """The plane that a template with ``voxels.section`` studies (its axis, and the
    position of the centres of its layer of voxels as a fraction of the box), or None."""
    from morphogen.config import load_config

    spec = config(name)
    if is_laser(spec) or is_optimization(spec) or is_structure(spec) or is_lattice(spec):
        return None
    voxels = load_config(spec).voxels
    if voxels is None or voxels.section is None:
        return None
    n = micro.voxelize(**voxels.kwargs()).shape[voxels.section]
    return voxels.section, (n // 2 + 0.5) / n


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="templates whose images to write (all)")
    parser.add_argument("--page", action="store_true", help="write the page only")
    parser.add_argument("--results", action="store_true",
                        help="write the figures of the results (of the templates named, or "
                             "of all those of RESULTS) instead of the images")  # fmt: skip
    args = parser.parse_args(argv)
    known = set(templates())
    listed = gallery_names()
    missing, unknown = known - set(listed), set(listed) - known
    if missing or unknown or len(listed) != len(set(listed)):
        print(f"FAMILIES: templates without a card {sorted(missing)}, cards without a "
              f"template {sorted(unknown)}, or a card twice", file=sys.stderr)  # fmt: skip
        return 1
    PAGE.write_text(page(), encoding="utf-8", newline="\n")
    print(f"written {PAGE.relative_to(ROOT)}")
    if args.page:
        return 0
    names = args.names or (list(RESULTS) if args.results else listed)
    bad = sorted(set(names) - (set(RESULTS) if args.results else known))
    if bad:
        print(f"unknown templates{' with a result' if args.results else ''}: {bad}",
              file=sys.stderr)  # fmt: skip
        return 1
    total = 0
    for name in names:
        size, elapsed = render_result(name) if args.results else render(name)
        total += size
        print(f"{name:42s} {size / 1024:6.1f} kB {elapsed:7.1f} s", flush=True)
    print(f"{len(names)} images, {total / 1024**2:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
