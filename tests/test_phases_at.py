"""The phases of a structure and the phase of a point: the same lists and the same lookup for
every model, for its variants of three phases and for the structures that its options return
(an anisotropy, the first cells of a STIT), against the voxels."""

import copy

import numpy as np
import pytest

import morphogen as mg
from morphogen.models import get_model, list_models, model_from_config
from test_models_base import CONFIGS, needs

#: Voxels along the edges of the images (a power of two: no centre on the faces of the cells
#: of a lattice, where the rounding of the coordinates decides)
N = 16
#: The structures without point queries, read in an image of their voxels, and why
IMAGES = {
    "function_tessellation": "its kernels take the points of grids",
}
#: The models that take 15 s or more to generate here
SLOW = {"concrete", "superalloy"}
#: The models whose periodic box, once stretched, does not hold their cells or grains
WINDOWS = {"boolean_spheres", "plate_lattice", "random_lattice", "strut_lattice", "tpms"}


def _three_phases(name: str) -> dict:
    """The configuration of a model with ``phase_fractions``, cut into three phases."""
    params = copy.deepcopy(CONFIGS[name][0])
    for key in ("volume_fraction", "threshold", "thresholds"):
        params.pop(key, None)
    # (the Gaussian excursions: those of the phases 1 and 2)
    fractions = [0.35, 0.25] if name == "gaussian_excursion" else [0.4, 0.35, 0.25]
    return {**params, "phase_fractions": fractions}


def _cases() -> dict[str, tuple[str, dict, bool]]:
    """Name, parameters and periodicity of the structures of the test."""
    out = {}
    for name in list_models():
        params, periodic = CONFIGS[name]
        kinds = {p["name"]: p["kind"] for p in get_model(name).parameters()}
        out[name] = (name, params, periodic)
        if "phase_fractions" in kinds:
            out[f"{name}-3"] = (name, _three_phases(name), periodic)
        if kinds.get("anisotropy") == "anisotropy":
            for case in [c for c in (name, f"{name}-3") if c in out]:
                stretched = {**out[case][1], "anisotropy": 2.0}
                out[f"{case}-stretched"] = (name, stretched, periodic and name not in WINDOWS)
    # the lattices that are tilings: hexagons, and quasi-periodic cells in space
    automaton = {"rule": "conserved", "volume_fraction": 0.4, "steps": 3}
    for lattice, dimension in (("hexagonal", 2), ("icosahedral", 3)):
        params = {**automaton, "lattice": lattice, "dimension": dimension}
        out[f"cellular_automaton-{lattice}"] = ("cellular_automaton", params, dimension == 2)
    for initial, size in (("voronoi", {"initial_intensity": 0.05}),
                          ("dead_leaves", {"initial_radius": 2.0})):  # fmt: skip
        params = {"n_cells": 40, "initial": initial, "phase_fractions": [0.4, 0.35, 0.25], **size}
        out[f"stit_tessellation-{initial}"] = ("stit_tessellation", params, False)
    return out


CASES = _cases()


@pytest.mark.parametrize(
    "case", [pytest.param(c, marks=pytest.mark.slow) if c in SLOW else c for c in sorted(CASES)]
)
def test_phases_of_every_structure(case):
    name, params, periodic = CASES[case]
    needs(name)
    model = model_from_config({"type": name, **params})
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=1)
    image = micro.voxelize(shape=N)
    present = {int(k) for k in np.unique(image.data)}
    for phases in (model.active_phases(), micro.phase_names, micro.implicit_phases()):
        assert present <= set(phases)
    options = {}
    if name in IMAGES:  # (the image of the test itself)
        options = {"spacing": 8.0 / N}
    elif name == "hierarchy":  # its image stops at the levels that its voxels resolve
        options = {"depth": micro.resolved_depth(8.0 / N)}
    found = micro.phases_at(image.grid().center_points(), **options)
    assert found.dtype == np.uint8
    np.testing.assert_array_equal(found, image.data.ravel())
    if periodic:
        points = np.random.default_rng(0).random((2000, 3)) * micro.domain.lengths
        away = micro.phases_at(points + micro.domain.lengths * [1, -2, 1], **options)
        np.testing.assert_array_equal(away, micro.phases_at(points, **options))
    assert ("_lookup_images" in vars(micro)) == (name in IMAGES)


def test_a_structure_without_point_queries_is_read_in_an_image_once(caplog):
    model = mg.models.Coating(  # the distances of the voxels of a gyroid
        model={"type": "tpms", "surface": "gyroid", "cell_size": 4.0, "volume_fraction": 0.3},
        thickness=0.3,
    )
    micro = model.generate(mg.Domain.cube(8.0), seed=1)
    points = np.random.default_rng(2).random((4000, 3)) * 8.0
    with caplog.at_level("INFO", logger="morphogen"):
        found = micro.phases_at(points, spacing=0.25)
        again = micro.phases_at(points - 8.0, spacing=0.25)
    assert [r.message for r in caplog.records if "read in an image of" in r.message] == [
        "coated: no lookup of its phases at points, read in an image of 32 x 32 x 32 voxels"
    ]
    np.testing.assert_array_equal(found, again)
    image = micro.voxelize(shape=32).data
    index = np.floor(points / 0.25).astype(int)
    np.testing.assert_array_equal(found, image[index[:, 0], index[:, 1], index[:, 2]])
