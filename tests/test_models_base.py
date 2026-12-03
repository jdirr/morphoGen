"""Model registry, configuration round trips and serialization of realizations."""

import json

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
    "voronoi": ({"n_cells": 30, "phase_fractions": [0.5, 0.5], "crystal_orientations": True}, True),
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
    "dead_leaves": (
        {"radius": {"type": "uniform", "low": 0.8, "high": 1.5}, "phase_fractions": [0.3, 0.7]},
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
    "osteons": (
        {"radius": {"type": "uniform", "low": 0.8, "high": 1.2}, "cement_thickness": 0.1},
        False,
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
    # same seed, same realization; another seed, another one
    again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)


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
