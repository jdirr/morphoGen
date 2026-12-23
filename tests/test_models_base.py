"""Model registry, configuration round trips and serialization of realizations."""

import dataclasses
import json
import math
import re

import numpy as np
import pytest

import morphogen as mg
from morphogen.models import Microstructure, get_model, list_models, model_from_config

CONFIGS = {
    "boolean_spheres": (
        {"radius": {"type": "lognormal", "mean": 1.0, "std": 0.2}, "volume_fraction": 0.2},
        True,
    ),
    "boolean_cylinders": (
        {"radius": 0.3, "length": 3.0, "orientation": "isotropic", "volume_fraction": 0.1},
        True,
    ),
    "poisson_fibers": ({"radius": 0.5, "volume_fraction": 0.1}, False),
    "boolean_varieties": (
        {
            "variety": "points_on_lines_in_planes",
            "radius": 0.4,
            "density": 0.3,
            "line_density": 0.5,
            "point_density": 0.8,
        },
        False,
    ),
    "boolean_polyhedra": ({"grain": "poisson", "mean_volume": 0.3, "volume_fraction": 0.25}, True),
    "three_phase_boolean": ({}, True),
    "thick_slice": ({"intensity": 0.04, "length": 2.0, "width": 1.0, "thickness": 0.5}, True),
    "slice_mixture": (
        {
            "kinds": [
                {
                    "type": "thick_slice",
                    "intensity": 0.04,
                    "length": 2.0,
                    "width": 1.0,
                    "thickness": 0.5,
                },
                {
                    "type": "thick_slice",
                    "intensity": 0.08,
                    "length": 1.0,
                    "width": 0.6,
                    "thickness": 0.3,
                    "orientation": "fisher",
                    "concentration": 3.0,
                },
            ]
        },
        True,
    ),
    "sheet_indentation": ({"intensity": 0.3, "radius": 0.8, "amplitude": 0.4}, False),
    "roughness_transfer": ({"resolution": 64, "increments": 4}, False),
    "lattice_gas": ({"mode": "decomposition", "steps": 20}, True),
    "germ_grain": (
        {
            "radius": 0.4,
            "intensity": 0.5,
            "germs": "strauss",
            "interaction": 0.0,
            "interaction_radius": 1.0,
        },
        True,
    ),
    "thinned": (
        {
            "model": {"type": "boolean_spheres", "radius": 0.8, "volume_fraction": 0.4},
            "retention": [[[0.2, 0.9], [0.5, 0.1]], [[1.0, 0.0], [0.6, 0.3]]],
            "field_size": 8.0,
        },
        True,
    ),
    "hierarchical_boolean": (
        {
            "tessellation": {"type": "voronoi", "intensity": 0.05, "phase_fractions": [0.5, 0.5]},
            "radius": 0.4,
            "intensity": {"type": "uniform", "low": 0.2, "high": 1.0},
            "occupancy": 0.7,
        },
        True,
    ),
    "boolean_aggregates": (
        {
            "construction": "germs",
            "radius": 1.2,
            "grain_radius": 0.3,
            "grain_intensity": 2.0,
            "volume_fraction": 0.25,
        },
        True,
    ),
    "multi_boolean": (
        {
            "radii": [0.8, {"type": "uniform", "low": 0.3, "high": 0.6}],
            "volume_fraction": 0.3,
            "single_intensities": [0.0, 0.05],
        },
        True,
    ),
    "random_tree": (
        {
            "branching_probability": 0.48,
            "walk": "directed",
            "step": 1.0,
            "radius": 0.2,
            "generations": 8,
            "trees": 3,
            "roots": "bottom",
        },
        False,
    ),
    "hardcore_spheres": ({"radius": 0.8, "volume_fraction": 0.2}, True),
    "sphere_chains": ({"radius": 0.6, "volume_fraction": 0.15, "wander": 0.1}, True),
    "hardcore_fibers": ({"radius": 0.3, "length": 2.0, "volume_fraction": 0.1}, True),
    "curved_fibers": (
        {"radius": 0.3, "length": 4.0, "persistence": 3.0, "segments": 6, "volume_fraction": 0.1},
        True,
    ),
    "random_walk_fibers": (
        {
            "radius": 0.3,
            "length": 2.0,
            "orientation": {"type": "beta", "beta": 0.5},
            "volume_fraction": 0.2,
        },
        True,
    ),
    "cross_linked_fibers": (
        {"radius": 0.3, "length": 3.0, "volume_fraction": 0.1, "link_radius": 0.45},
        True,
    ),
    "long_fibers": (
        {
            "radius": {"type": "uniform", "low": 0.3, "high": 0.4},
            "volume_fraction": 0.5,
            "misalignment": 3.0,
        },
        False,
    ),
    "layered_fibers": (
        {"radius": 0.5, "length": 20.0, "intensity": 0.05, "course_scale": 0.2},
        True,
    ),
    "voronoi": ({"n_cells": 30, "phase_fractions": [0.5, 0.5], "crystal_orientations": True}, True),
    "poisson_mosaic": ({"surface_density": 1.2, "phase_fractions": [0.5, 0.5]}, False),
    "stit_tessellation": ({"surface_density": 1.2, "phase_fractions": [0.5, 0.5]}, False),
    "stit_tree": ({"surface_density": 0.8, "radius": 0.12}, False),
    "hierarchical_mosaic": (
        {
            "tessellation": {"type": "stit_tessellation", "surface_density": 0.4},
            "inner": {"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.3},
            "parameter": "volume_fraction",
            "law": {"type": "uniform", "low": 0.1, "high": 0.5},
        },
        False,
    ),
    "concrete": (
        {"volume_fraction": 0.12, "chord_intensities": [1.6, 1.0, 0.7], "sieves": [0.35, 0.6]},
        True,
    ),
    "cauwe_tessellation": (
        {"surface_density": 1.2, "spacing": {"type": "uniform", "low": 0.0, "high": 0.6}},
        False,
    ),
    "superposed_tessellation": (
        {
            "components": [
                {"type": "stit_tessellation", "surface_density": 0.6},
                {"type": "voronoi", "n_cells": 10},
            ]
        },
        False,
    ),
    "geodesic_voronoi": (
        {
            "n_cells": 20,
            "medium": {"type": "boolean_spheres", "radius": 0.8, "volume_fraction": 0.3},
            "speeds": [1.0, 0.3],
            "cell_size": 0.25,
        },
        False,
    ),
    "laguerre": (
        {"intensity": 0.05, "radius": {"type": "uniform", "low": 0.5, "high": 1.0}},
        False,
    ),
    "seeded_laguerre": (
        {
            "diameter": {"type": "uniform", "low": 1.5, "high": 2.5},
            "aspect_ratio": 2.0,
            "phase_fractions": [0.4, 0.6],
            "crystal_orientations": True,
        },
        True,
    ),
    "gaussian_excursion": ({"correlation_length": 1.0, "volume_fraction": 0.4}, True),
    "tpms": (
        {"surface": "gyroid", "cell_size": 4.0, "variant": "sheet", "volume_fraction": 0.2},
        True,
    ),
    "spinodoid": ({"wavelength": 2.0, "volume_fraction": 0.4, "n_waves": 200}, True),
    "tpms_layers": ({"cell_size": 4.0, "fractions": [0.2, 0.3]}, True),
    "part": (
        {
            "infill": {"type": "tpms", "cell_size": 4.0, "volume_fraction": 0.3},
            "shape": "cylinder",
            "shell": 0.5,
            "skins": [0.5, 0.5],
        },
        False,
    ),
    "hybrid": (
        {
            "models": [
                {"type": "tpms", "cell_size": 4.0, "volume_fraction": 0.3},
                {"type": "tpms", "surface": "schwarz_p", "cell_size": 4.0, "volume_fraction": 0.3},
            ],
            "width": 0.5,
        },
        False,
    ),
    "strut_lattice": ({"cell": "bcc", "cell_size": 4.0, "strut_radius": 0.4}, True),
    "plate_lattice": (
        {"cell": "cubic+fcc", "cell_size": 4.0, "volume_fraction": 0.2, "isotropic": True},
        True,
    ),
    "aperiodic_tiling": ({"tiling": "icosahedral", "edge": 2.0, "radius": 0.3}, False),
    "cellular_automaton": ({"rule": "conserved", "volume_fraction": 0.4, "steps": 5}, True),
    "activator_inhibitor": (
        {"activation_radius": 1.5, "inhibition_radius": 3.0, "steps": 4},
        False,
    ),
    "reaction_diffusion": ({"pattern": "labyrinth", "steps": 1500, "cell_size": 0.5}, False),
    "nucleation_growth": (
        {"nucleation": "continuous", "nucleation_rate": 0.01, "time": 2.0, "cell_size": 0.5},
        True,
    ),
    "aggregation": ({"n_seeds": 4, "volume_fraction": 0.1}, True),
    "tile_assembly": ({"tiles": "pipes", "tile_length": 2.0, "degrees": [0, 2, 3]}, True),
    "random_lattice": (
        {
            "cell": "bcc",
            "cell_size": 4.0,
            "strut_radius": 0.4,
            "removal_fraction": 0.2,
            "perturbation": 0.1,
        },
        True,
    ),
    "random_laminate": (
        {
            "thickness": {"type": "lognormal", "mean": 0.6, "std": 0.2},
            "spacing": 1.0,
            "hole_fraction": 0.2,
            "hole_radius": 0.5,
        },
        True,
    ),
    "penetrable_spheres": (
        {"radius": 0.8, "impenetrability": 0.5, "reduced_density": 0.3},
        True,
    ),
    "reconstruction": (
        {"correlation_length": 0.6, "volume_fraction": 0.3, "cell_size": 0.5, "sweeps": 5},
        True,
    ),
    "transparent_dead_leaves": (
        {"radius": 1.2, "transparency": 0.6, "volume_fraction": 0.4},
        True,
    ),
    "boolean_function": ({"radius": 1.0, "coverage": 1.5, "volume_fraction": 0.4}, True),
    "dead_leaves_function": (
        {
            "radius": {"type": "uniform", "low": 0.8, "high": 1.5},
            "primary": "sphere",
            "volume_fraction": 0.4,
        },
        True,
    ),
    "alternate_function": (
        {"radius": 1.0, "primary": "power", "exponent": 2.0, "volume_fraction": 0.5},
        True,
    ),
    "dilution_function": (
        {"radius": 1.0, "coverage": 2.0, "primary": "gaussian", "volume_fraction": 0.3},
        True,
    ),
    "function_tessellation": ({"n_cells": 30, "aspect_ratio": 2.0, "roughness": 0.3}, True),
    "multivariate_function": (
        {
            "radius": {"type": "uniform", "low": 0.6, "high": 1.2},
            "heights": [1.0, {"type": "uniform", "low": 0.5, "high": 1.5}],
            "coverage": 1.0,
            "single_intensities": [0.0, 0.05],
            "volume_fractions": [0.4, 0.3],
        },
        True,
    ),
    "mosaic_function": (
        {
            "surface_densities": [1.0, 3.0],
            "values": [
                {"type": "gamma", "mean": 1.0, "std": 0.5},
                {"type": "uniform", "low": 0.0, "high": 0.5},
            ],
            "volume_fraction": 0.3,
        },
        False,
    ),
    "sequential_cox_function": (
        {
            "grains": {
                "type": "sequential_cox_boolean",
                "radius_1": 0.6,
                "radius_2": 1.0,
                "coverage_1": 0.6,
                "coverage_2": 0.3,
            },
            "heights": [1.0, {"type": "uniform", "low": 0.5, "high": 1.5}],
            "volume_fraction": 0.15,
        },
        True,
    ),
    "cox_mosaic_function": (
        {"values": [1.0, 2.0], "radii": [0.8], "coverages": [0.6, 0.3, 0.0, 0.8, 0.0, 0.8]},
        True,
    ),
    "coupled_alternate": (
        {
            "radius": {"type": "uniform", "low": 0.5, "high": 0.8},
            "coverage": 3.0,
            "volume_fraction": 0.4,
        },
        True,
    ),
    "cox_function": (
        {
            "function": {
                "type": "boolean_function",
                "radius": 0.5,
                "intensity": 2.0,
                "volume_fraction": 0.15,
            },
            "aggregates": {"type": "boolean_spheres", "radius": 1.5, "volume_fraction": 0.3},
            "outside_ratio": 0.1,
        },
        True,
    ),
    "hierarchical_function": (
        {
            "radius": 0.8,
            "cell_intensity": 0.05,
            "intensity": {"type": "uniform", "low": 0.0, "high": 0.5},
            "volume_fraction": 0.3,
        },
        True,
    ),
    "markov_jump_function": (
        {"correlation_length": 1.0, "support_fraction": 0.3, "volume_fraction": 0.4},
        True,
    ),
    "restricted_function": (
        {
            "radius": 1.0,
            "combination": "sup",
            "correlation_length": 0.5,
            "coverage": 1.5,
            "volume_fraction": 0.3,
        },
        True,
    ),
    "hybrid_tokens": (
        {
            "sphere_radius": 0.9,
            "cylinder_radius": 0.6,
            "sphere_coverage": 0.4,
            "cylinder_coverage": 0.4,
        },
        True,
    ),
    "dead_leaves": (
        {"radius": {"type": "uniform", "low": 0.8, "high": 1.5}, "phase_fractions": [0.3, 0.7]},
        True,
    ),
    "iterated_dead_leaves": (
        {"generations": 2, "size": 0.8, "cell_size": 0.25, "library_size": 40},
        True,
    ),
    "composite_dead_leaves": ({"radius": 0.8, "boundary": 0.15}, True),
    "colour_dead_leaves": (
        {"phase_radius": [0.9, 0.5], "coverages": [1.5, 2.0], "time_exponents": [0.0, 3.0]},
        True,
    ),
    "box_aggregates": (
        {
            "edges": [1.2, 0.6],
            "germ_edges": [1.0, 0.5],
            "grain_intensity": 8.0,
            "volume_fraction": 0.3,
        },
        True,
    ),
    "dead_leaves_packing": (
        {"radius": 0.8, "intensity": 0.5, "time": 2.0, "schedule": "power"},
        True,
    ),
    "sequential_cox_boolean": ({"radius_2": 0.8, "coverage_2": 1.0, "coverage_1": 0.5}, True),
    "conditional_dead_leaves": (
        {"coverage": [[2.0, 1.0], [0.0, 2.0], [1.0, 0.0]], "radius": 0.8, "keep": "last"},
        True,
    ),
    "combination": (
        {
            "operation": "inclusions",
            "models": [
                {"type": "voronoi", "n_cells": 20, "boundary_thickness": 0.3},
                {"type": "boolean_spheres", "radius": 0.8, "volume_fraction": 0.1},
            ],
        },
        True,
    ),
    "nested_grains": (
        {
            "grains": {"type": "voronoi", "n_cells": 12, "crystal_orientations": True},
            "inner": {"type": "voronoi", "n_cells": 120},
            "misorientation": {"type": "uniform", "low": 1.0, "high": 3.0},
        },
        True,
    ),
    "cox_spheres": (
        {
            "aggregates": {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.3},
            "radius": 0.2,
            "local_fraction": 0.3,
            "aggregate_phase": 2,
        },
        True,
    ),
    "coating": (
        {
            "model": {"type": "hardcore_spheres", "radius": 0.8, "volume_fraction": 0.15},
            "thickness": 0.2,
            "side": "inside",
        },
        True,
    ),
    "hierarchical_lattice": (
        {"cell_size": 4.0, "generations": 1, "cells": 2, "tube_radius": 0.06},
        True,
    ),
    "fractal_sponge": ({"cell_size": 4.0, "level": 2}, True),
    "hierarchy": (
        {
            "models": [
                {"type": "boolean_spheres", "radius": 2.0, "volume_fraction": 0.3},
                {"type": "tpms", "surface": "gyroid", "cell_size": 2.0, "volume_fraction": 0.5},
            ],
            "scales": [0.5],
        },
        True,
    ),
    "nacre": ({"tablet_size": 2.0, "tablet_thickness": 0.6, "mortar_thickness": 0.15}, True),
    "bouligand": (
        {"fiber_radius": 0.3, "layer_thickness": 2 / 3, "pitch_angle": 30.0},
        True,
    ),
    "honeycomb": ({"cell_size": 2.0, "wall_thickness": 0.3, "arrangement": "voronoi"}, True),
    "patchy_tiles": ({"design": "2222", "protrusion": 0.5, "steps": [200, 200, 1000]}, True),
    "osteons": (
        {"radius": {"type": "uniform", "low": 0.8, "high": 1.2}, "cement_thickness": 0.1},
        False,
    ),
    "tissue_growth": (
        {
            "pore": "cross",
            "pore_size": 3.0,
            "spacing": 4.0,
            "rate": 0.05,
            "time": 6.0,
            "lag": 2.0,
            "cell_size": 0.25,
        },
        True,
    ),
    "prismatic_layer": (
        {
            "radius": 1.0,
            "coarsening": 0.5,
            "wall_thickness": 0.1,
            "cell_size": 0.125,
            "precoarsening": 2.0,
            "misorientation": 5.0,
        },
        True,
    ),
    "wood_cells": (
        {
            "cell_size": [2.0, 1.6],
            "middle_lamella": 0.1,
            "s1_thickness": 0.05,
            "s2_thickness": 0.2,
            "s3_thickness": 0.05,
            "ray_fraction": 0.2,
        },
        True,
    ),
    "tesserae": (
        {"tiling": "voronoi", "tile_size": 1.5, "joint_width": 0.1, "tile_thickness": 2.0},
        True,
    ),
    "suture": ({"wavelength": 1.0, "amplitude": 0.4, "seam_thickness": 0.1}, True),
    "bone_remodelling": ({"cell_size": 1.0, "steps": 6, "resorption": 0.1, "slope": 1e-4}, True),
    "staggered_composite": (
        {
            "tablet_length": 2.0,
            "tablet_thickness": 0.6,
            "interface_thickness": 0.15,
            "disorder": 0.05,
        },
        True,
    ),
    "crossed_lamellar": (
        {
            "lamella_thickness": {"type": "lognormal", "mean": 1.0, "std": 0.4},
            "lath_thickness": 0.6,
            "interface_thickness": 0.1,
            "lath_interface": 0.05,
            "irregularity": 0.3,
        },
        True,
    ),
    "tubules": (
        {
            "tubule_size": 1.0,
            "tubule_fraction": 0.35,
            "aspect_ratio": 1.3,
            "lumen_ratio": 0.3,
            "lamellae": 2,
            "lamella_angles": [30.0, -30.0],
            "sectors": 4,
        },
        True,
    ),
    "foam_core_tube": (
        {
            "radius": 3.5,
            "cortex_thickness": 0.35,
            "cell_size": 1.0,
            "wall_thickness": 0.12,
            "size_gradient": 0.5,
            "layer_fractions": [0.3, 0.7],
            "sectors": 4,
            "stiffeners": 4,
            "stiffener_depth": 0.4,
        },
        True,
    ),
    "swelling_honeycomb": (
        {
            "wall_length": 1.0,
            "length_ratio": 1.5,
            "angle": 50.0,
            "wall_thickness": 0.15,
            "lining": 0.15,
            "gradient": 0.1,
        },
        True,
    ),
    "graded": (
        {
            "model": {
                "type": "tpms",
                "surface": "gyroid",
                "cell_size": 4.0,
                "volume_fraction": 0.3,
            },
            "parameter": "volume_fraction",
            "values": [0.15, 0.45],
            "bands": 4,
        },
        True,
    ),
    "open_foam": ({"n_cells": 20, "strut_radius": 0.25, "relaxation": 2}, True),
    "delaunay_network": ({"n_points": 40, "radius": 0.15, "regularity": 0.5}, True),
    "level_set_foam": (
        {"seed_radius": 1.0, "thickness": 0.3, "curvature": -0.5, "c1": 20.0, "c2": 1.0},
        True,
    ),
    "branching": ({"n_attractors": 300, "step": 0.4, "tip_radius": 0.1}, False),
    # (the demonstration map that comes with morphoGen)
    "ebsd": ({"file": "ebsd_map.ctf", "window": "random"}, False),
    # (the volume that comes with morphoGen)
    "image": ({"file": "example_image.npz", "window": "random"}, False),
    "spinodal": ({"volume_fraction": 0.4, "wavelength": 2.0, "coarsening": 5.0}, True),
    "scale_rich_network": ({"n_ligaments": 80, "decay": 0.5, "volume_fraction": 0.3}, False),
    "woven_textile": (
        {
            "weave": "twill",
            "pattern": [2, 2],
            "layers": 2,
            "yarn_thickness": {"type": "uniform", "low": 0.3, "high": 0.4},
            "random_shift": True,
        },
        True,
    ),
    "strand": (
        {
            "layers": [
                {"wires": 1, "radius": 0.5},
                {"wires": 6, "radius": 0.45, "lay_length": 12.0},
                {"wires": 12, "radius": 0.45, "lay_length": 20.0, "direction": "S"},
            ]
        },
        False,
    ),
    "wire_rope": (
        {
            "strand": [
                {"wires": 1, "radius": 0.3},
                {"wires": 6, "radius": 0.29, "lay_length": 9.0, "direction": "S"},
            ],
            "lay_length": 30.0,
        },
        False,
    ),
    "coextrusion": ({"stages": 2, "elements": 7, "fractions": [0.4, 0.2, 0.15, 0.25]}, False),
    "accumulative_stacking": (
        {"stages": 2, "stack": 2, "fractions": [0.2, 0.4, 0.25, 0.15], "particle": "cube"},
        False,
    ),
    "precipitates": (
        {
            "shape": "plate",
            "aspect_ratio": 0.2,
            "diameter": {"type": "lsw", "mean": 0.8},
            "volume_fraction": 0.05,
            "orientation": "{100}",
            "crystal": [10.0, 20.0, 30.0],
            "gap": 0.05,
        },
        True,
    ),
    "superalloy": (
        {
            "edge": {"type": "lognormal", "mean": 1.0, "std": 0.1},
            "volume_fraction": 0.6,
            "exponent": 8.0,
            "disorder": 0.3,
            "min_channel": 0.02,
            "tertiary_fraction": 0.005,
            "tertiary_diameter": 0.05,
        },
        True,
    ),
    "harmonic": (
        {
            "particle_diameter": {"type": "lognormal", "mean": 2.5, "std": 0.3},
            "shell_fraction": 0.35,
            "fine_grain_size": 0.5,
            "coarse_grain_size": 1.2,
        },
        True,
    ),
    "steel": (
        {
            "grain_size": 3.0,
            "fractions": {"ferrite": 0.4, "pearlite": 0.3, "martensite": 0.3},
            "colony_size": 1.5,
            "interlamellar_spacing": 0.3,
            "packet_size": 1.5,
            "block_width": 0.6,
            "sub_block_width": 0.3,
            "lath_width": 0.15,
            "film_thickness": 0.02,
            "allotriomorph_thickness": 0.2,
        },
        True,
    ),
    "titanium": (
        {
            "microstructure": "lamellar",
            "grain_size": 4.0,
            "colony_size": 2.0,
            "alpha_thickness": 0.4,
            "beta_thickness": 0.1,
            "boundary_alpha": 0.2,
        },
        True,
    ),
    "widmanstatten": (
        {
            "grain_size": 4.0,
            "plate_thickness": 0.3,
            "spacing": 1.0,
            "colony_size": 2.0,
            "growth_length": 1.5,
            "allotriomorph_thickness": 0.3,
        },
        True,
    ),
    "defective_polycrystal": (
        {
            "grain_size": 3.0,
            "defects": [
                {
                    "kind": "pores",
                    "site": "faces",
                    "diameter": 0.4,
                    "fraction": 0.004,
                    "dihedral_angle": 120,
                },
                {
                    "kind": "precipitates",
                    "site": "bulk",
                    "diameter": 0.3,
                    "fraction": 0.01,
                    "pfz": 0.2,
                },
                {"kind": "films", "fraction": 0.3, "thickness": 0.1},
                {"kind": "cracks", "fraction": 0.1, "thickness": 0.08},
            ],
        },
        True,
    ),
    "dendrites": (
        {
            "morphology": "columnar",
            "primary_spacing": 2.5,
            "secondary_spacing": 0.8,
            "grain_size": 5.0,
        },
        True,
    ),
    "cracks": (
        {
            "shape": "polygon",
            "sides": 5,
            "diameter": {"type": "power_law", "exponent": 3.0, "low": 1.0, "high": 3.0},
            "aspect_ratio": 0.05,
            "crack_density": 0.2,
            "normals": {"type": "von_mises_fisher", "kappa": 10.0, "axis": [0.0, 0.0, 1.0]},
        },
        True,
    ),
    "interlocking": (
        {
            "block": "tilted",
            "tile_size": 2.0,
            "tilt": 20.0,
            "thickness": 1.0,
            "joint": 0.05,
            "layers": 2,
        },
        True,
    ),
    "sandwich": (
        {
            "layers": [
                {"thickness": 1.0},
                {"thickness": 2.0, "tiles": "square", "tile_size": 4.0, "joint": 0.5},
                {
                    "thickness": 2.0,
                    "model": {
                        "type": "honeycomb",
                        "arrangement": "square",
                        "cell_size": 2.0,
                        "wall_thickness": 0.3,
                    },
                },
                {"thickness": 1.0, "fabric": "woven", "yarn_thickness": 0.25},
            ],
            "offset": 1.0,
        },
        True,
    ),
    "granular": (
        {
            "shape": "jack",
            "arm_ratio": 0.25,
            "diameter": {"type": "uniform", "low": 0.8, "high": 1.2},
            "packing": "random",
            "volume_fraction": 0.15,
        },
        True,
    ),
    "auxetic_lattice": (
        {"cell": "re_entrant", "rib_length": 2.0, "angle": -20.0, "thickness": 0.3},
        False,
    ),
    "rotating_units": (
        {"unit": "squares", "size": 2.0, "opening": 40.0, "hinge_width": 0.2},
        False,
    ),
    "perforated_auxetic": (
        {"pattern": "ellipses", "cell_size": 2.0, "porosity": 0.25, "aspect": 3.0},
        False,
    ),
    "kirigami": (
        {
            "string": "V5@1,0;C(2,-3;3,0;2,3)k0.3;X(-3,-3;-1,-3;-1,-1;-3,-1);+E(0.6,0.4,30)@-2,-2",
            "cut_width": 0.4,
        },
        False,
    ),
    "archimedean_kirigami": (
        {"tiling": "3.6.3.6", "edge": 2.0, "cut_width": 0.15, "ligament": 0.15, "neck": 0.3},
        False,
    ),
    "composite_laminate": (
        {
            "plies": [
                {"ply": "t700s_epoxy", "angle": 0, "count": 4},
                {"ply": "t700s_epoxy", "angle": 45},
                {"ply": {"catalog": "epoxy_foam", "thickness": 0.002}},
            ],
            "symmetric": True,
        },
        False,
    ),
    "chocolate": (
        {
            "recipe": "milk",
            "air_fraction": 0.1,
            "sugar_size": 1.6,
            "cocoa_size": 0.8,
            "milk_size": 1.2,
            "bubble_size": 2.4,
        },
        True,
    ),
    "chocolate_bar": (
        {
            "pieces": [3, 2],
            "piece_size": [2.4],
            "thickness": 2.0,
            "groove_depth": 0.8,
            "groove_angle": 90.0,
            "groove_radius": 0.1,
        },
        False,
    ),
    "fruit_tissue": (
        {
            "cell_size": 2.0,
            "wall_thickness": 0.1,
            "porosity": 0.1,
            "cavity_share": 0.3,
            "elongation": 1.5,
            "sclereid_fraction": 0.1,
            "cluster_size": 3.0,
            "sclereid_size": 0.8,
            "sclereid_wall": 0.2,
        },
        True,
    ),
    "coconut_endocarp": (
        {
            "cell_size": 1.0,
            "elongation": 2.0,
            "wall_thickness": 0.3,
            "pit_diameter": 0.1,
            "bundle_size": 3.0,
            "bundle_aspect": 2.0,
            "bundle_fraction": 0.1,
            "sheath_thickness": 0.3,
        },
        True,
    ),
    "coffee_bed": (
        {
            "coarse_diameter": {
                "type": "normal",
                "mean": 1.6,
                "std": 0.15,
                "low": 1.3,
                "high": 1.9,
            },
            "fines_diameter": {"type": "normal", "mean": 0.4, "std": 0.05, "low": 0.3, "high": 0.5},
            "solid_fraction": 0.45,
            "fines_fraction": 0.2,
            "migration": 2.0,
            "swelling": 0.05,
        },
        True,
    ),
    "wheat_endosperm": (
        {
            "cell_size": 5.0,
            "wall_thickness": 0.15,
            "starch_fraction": 0.2,
            "b_fraction": 0.1,
            "a_diameter": {"type": "uniform", "low": 1.2, "high": 1.4},
            "b_diameter": {"type": "uniform", "low": 0.45, "high": 0.55},
            "porosity": 0.03,
            "sweeps": 200,
        },
        True,
    ),
    # a shape of Microgen (3MAH), when the package is installed (OPTIONAL)
    "microgen": (
        {
            "shape": "Tpms",
            "arguments": {"surface_function": "gyroid", "offset": 0.6, "cell_size": 4.0},
            "part": "sheet",
        },
        True,
    ),
}
#: The models that need a package that morphoGen does not require, by the package
OPTIONAL = {"microgen": "microgen"}


def needs(name: str) -> None:
    """Skip the test of a model whose optional package is missing."""
    if name in OPTIONAL:
        pytest.importorskip(OPTIONAL[name])


def test_registry_lists_all_models():
    assert set(CONFIGS) == set(list_models())
    with pytest.raises(ValueError, match="available models"):
        get_model("unknown")


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_and_json_round_trips(name):
    needs(name)
    params, periodic = CONFIGS[name]
    model = model_from_config({"type": name, **params})
    assert model_from_config(model.to_config()) == model
    assert json.loads(json.dumps(model.to_config())) == model.to_config()
    for p in type(model).parameters():
        assert {"name", "kind", "default", "required", "unit", "doc"} <= set(p) and p["doc"]
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3)
    data = json.loads(json.dumps(micro.to_dict()))
    back = Microstructure.from_dict(data)
    assert back.model == model and back.seed == micro.seed
    a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
    assert np.array_equal(a.data, b.data)
    assert a.metadata["model"]["type"] == name and a.metadata["phases"]
    # the models tell which of them give the orientations of their labels (what DAMASK takes)
    given = getattr(micro, "orientations", None) is not None and micro.label_phases is not None
    assert given == model.oriented
    # same seed, same realization; another seed, another one
    again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)


#: What a parameter that is None needs beside it, given in its place
BESIDE_NONE = {
    ("box_aggregates", "volume_fraction"): {"intensity": 0.002},
    ("reaction_diffusion", "pattern"): {"feed": 0.04, "kill": 0.06},
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_a_parameter_that_is_none_is_read_again_as_none(name):
    """No core, no laths: None is written where it is not the default, that the model read
    again would have in its place; and nowhere else."""
    needs(name)
    model = model_from_config({"type": name, **CONFIGS[name][0]})
    assert None not in model.to_config().values()
    for f in dataclasses.fields(model):
        if "None" not in f.type:
            continue
        try:
            beside = BESIDE_NONE.get((name, f.name), {})
            other = dataclasses.replace(model, **{f.name: None}, **beside)
        except ValueError:  # one of two parameters, the other not given
            assert f.default is None, f.name
            continue
        config = other.to_config()
        assert model_from_config(json.loads(json.dumps(config))) == other, f.name
        assert (f.name in config) == (f.default is not None), f.name


#: Wrong values of a parameter (each is right for some of them)
WRONG = ("text", -1, 0.5, True, [], [1, 2], ["a", "b"], {}, {"a": 1}, [[1], {"b": 2}], math.nan,
         math.inf)  # fmt: skip
#: What the messages of Python say, which name no parameter
OF_PYTHON = re.compile(
    "object is not|has no attribute|unexpected keyword|not supported between|unhashable|ufunc|"
    "could not convert|cannot convert|indices must|invalid literal|only size-1|inhomogeneous|"
    "required positional|truth value|values to unpack|must be real|float64"
)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_a_parameter_that_is_wrong_or_empty(name):
    """A wrong value of a parameter is refused in the words of the model, or taken; one left
    empty (``angle:`` in a file) has its default, or is asked for by its name."""
    needs(name)

    def read(config):
        try:
            return model_from_config(config)
        except ValueError as exc:
            assert not OF_PYTHON.search(str(exc)), str(exc)
            return str(exc)

    given, refused = {"type": name, **CONFIGS[name][0]}, 0
    for f in dataclasses.fields(get_model(name)):
        refused += sum(isinstance(read({**given, f.name: value}), str) for value in WRONG)
        absent = {key: value for key, value in given.items() if key != f.name}
        if "None" not in f.type:  # (else None is a value: the test above)
            left_out, empty = read(absent), read({**absent, f.name: None})
            asked = isinstance(left_out, str) and isinstance(empty, str) and f.name in empty
            assert asked or left_out == empty, f.name
    assert refused > 5


def test_a_wrong_parameter_of_a_model_in_a_model():
    """Its message gives its place: ``model.radius`` was that of the model outside."""
    spheres = {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.1}
    for models, message in (
        ([spheres, {**spheres, "radius": "x"}],
         r"^model\.models\[1\]: model\.radius: expected a number or a mapping .*, got 'x'$"),
        ([spheres, {**spheres, "size": 1.0}], r"^model\.models\[1\]: .*unknown parameters"),
        ([None, spheres], r"^model\.models\[0\]: expected a model .*, got None$"),
        ([{"type": "nested_grains", "grains": spheres, "inner": {"radius": 1.0}}, spheres],
         r"^model\.models\[0\]: model\.inner: expected a model .*, got {'radius': 1\.0}$"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            model_from_config({"type": "hierarchy", "models": models})


def test_a_list_of_numbers_takes_one_number():
    """A parameter that is a list of numbers takes one number as the list of it (a
    configuration that writes ``lamella_angles: 30``), and keeps it a list."""
    model = model_from_config({"type": "tubules", "tubule_size": 1.0, "lamella_angles": 30})
    assert model.lamella_angles == (30.0,)
    assert model.to_config()["lamella_angles"] == [30.0]
    layer = model_from_config({"type": "crossed_lamellar", "lamella_thickness": 1.0,
                               "layers": 90})  # fmt: skip
    assert layer.layers == (90.0,)
    assert model_from_config({"type": "tile_assembly", "degrees": 2}).degrees == (2,)
    with pytest.raises(ValueError, match=r"model\.lamella_angles"):
        model_from_config({"type": "tubules", "tubule_size": 1.0, "lamella_angles": "x"})
    with pytest.raises(ValueError, match=r"model\.lamella_angles"):
        model_from_config({"type": "tubules", "tubule_size": 1.0, "lamella_angles": True})


def test_an_empty_law_in_a_list_is_refused():
    """``phase_radius: [null, 0.1]``: an item of a list has no default to take."""
    seen = 0
    for name in sorted(CONFIGS):
        for f in dataclasses.fields(get_model(name)):
            if f.metadata["kind"] == "distributions":
                seen += 1
                config = {"type": name, **CONFIGS[name][0], f.name: [None, 1.0]}
                with pytest.raises(ValueError, match=rf"model\.{f.name}\[0\]: expected a number"):
                    model_from_config(config)
    assert seen > 10


def test_configuration_errors():
    with pytest.raises(ValueError, match="unknown parameters"):
        model_from_config(
            {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.2, "colour": "red"}
        )
    with pytest.raises(ValueError, match=r"model\.radius"):
        model_from_config({"type": "boolean_spheres", "radius": "big", "volume_fraction": 0.2})
    with pytest.raises(ValueError, match=r"model\.n_cells"):
        model_from_config({"type": "voronoi", "n_cells": 2.5})
    with pytest.raises(ValueError, match="'type'"):
        model_from_config({"radius": 1.0})


def test_point_queries_agree_with_voxels():
    for model in (
        mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3),
        mg.models.Voronoi(n_cells=20, phase_fractions=(0.5, 0.5)),
    ):
        micro = model.generate(mg.Domain.cube(6.0), seed=1)
        img = micro.voxelize(shape=20)
        inside = micro.contains(img.grid().center_points()).reshape(img.shape)
        assert np.array_equal(inside, img.data == 1)
    union = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(6.0), seed=1
    )
    ls = union.level_set(shape=30, band=0.5)
    pts = ls.grid().center_points()
    np.testing.assert_allclose(
        union.signed_distance(pts, 0.5).reshape(ls.shape), ls.data, atol=1e-6
    )
    with pytest.raises(NotImplementedError):
        mg.models.Voronoi(n_cells=5).generate(mg.Domain.cube(1.0)).level_set(shape=4)
