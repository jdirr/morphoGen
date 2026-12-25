"""The contract of every kind of structure against its voxels: the lists of its phases, the
phase of a point, phase 1, the functions of its phases (on grids, at points, across the faces of
a periodic box), its images of a part of the box (a plane, a block) and the phases of its labels.
For every model, its variants of three phases, the structures that its options return (an
anisotropy, the first cells of a STIT) and those made of another structure, of three phases."""

import copy

import numpy as np
import pytest

import morphogen as mg
from morphogen.io.dem import particle_spheres, sphere_surfaces
from morphogen.models import get_model, list_models, model_from_config
from morphogen.models.base import _KINDS
from morphogen.models.mesh_particles import MeshParticles
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres
from test_models_base import CONFIGS, needs
from test_nested import CELLS, CLUSTERS, IN_SUPERPOSED, LEAVES

#: Voxels along the edges of the images (a power of two: no centre on the faces of the cells
#: of a lattice, where the rounding of the coordinates decides)
N = 16
#: A plane normal to each axis, and a block: the voxels of a part of the box
PARTS = [((5, 0, 0), (6, N, N)), ((0, N - 1, 0), (N, N, N)), ((0, 0, 8), (N, N, 9)),
         ((3, 5, 2), (9, N, 7))]  # fmt: skip
#: Voxels that are no cubes, whose sizes are no powers of two, and slabs and a block of them
LONG, SLABS = (15, 10, 6), [((0, 0, 0), (15, 10, 2)), ((0, 0, 2), (15, 10, 6)),
                            ((11, 3, 1), (15, 4, 5))]  # fmt: skip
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


def _around(model: dict) -> dict[str, tuple[str, dict, bool]]:
    """The structures made of a model of three phases: name, parameters and periodicity."""
    name, params = model["type"], {k: v for k, v in model.items() if k != "type"}
    vary, values = {
        "dead_leaves": ("radius", [0.9, 1.1]),
        "voronoi": ("intensity", [0.1, 0.2]),
        "cox_spheres": ("local_fraction", [0.2, 0.3]),
    }[name]
    layer = {"model": model, "thickness": 0.3}
    cells = {"type": "stit_tessellation", "surface_density": 0.3}
    started = {**cells, "initial": "voronoi", "initial_intensity": 0.03}
    mosaic = {"inner": model, "parameter": vary,
              "law": {"type": "uniform", "low": values[0], "high": values[1]}}  # fmt: skip
    out = {
        "coating": ("coating", {**layer, "phase": 3}, True),
        "core": ("coating", {**layer, "side": "inside", "core_phase": 3}, True),
        "hollow": ("coating", {**layer, "side": "inside"}, True),
        "graded": ("graded", {"model": model, "parameter": vary, "values": values}, False),
        "turned": (name, {**params, "anisotropy": [1, 1, 2, 30, 20, 0]}, False),
        "mosaic": ("hierarchical_mosaic", {**mosaic, "tessellation": cells}, False),
        "mosaic-cells": ("hierarchical_mosaic", {**mosaic, "tessellation": started}, False),
    }
    balls = {"type": "boolean_spheres", "radius": 0.6, "volume_fraction": 0.2}
    for operation in ("union", "intersection", "difference", "inclusions"):
        out[operation] = ("combination", {"operation": operation, "models": [model, balls]}, True)
    return {f"{key}-{name}-{'superposed' if model is IN_SUPERPOSED else 3}": case
            for key, case in out.items()}  # fmt: skip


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
    # the other kinds that an option returns
    coverage = [[2.0, 1.0], [0.0, 2.0], [1.0, 0.0]]
    out["conditional_dead_leaves-components"] = (
        "conditional_dead_leaves", {"coverage": coverage, "radius": 0.8, "output": "components"},
        True)  # fmt: skip
    planes = {"variety": "planes", "radius": 0.2, "density": 0.3}
    out["boolean_varieties-planes"] = ("boolean_varieties", planes, False)
    blocks = {"tile_size": 2.0, "width": 1.0, "thickness": 1.0, "joint": 0.3}
    out["interlocking-osteomorphic"] = ("interlocking", {"block": "osteomorphic", **blocks}, True)
    for element in ("plates", "beams"):
        network = {"n_ligaments": 40, "decay": 0.5, "volume_fraction": 0.2, "dimension": 3}
        out[f"scale_rich_network-{element}"] = ("scale_rich_network",
                                                {**network, "element": element}, False)  # fmt: skip
    # grains longer than the periodic box
    bars = {"grain": "box", "edges": [10.0, 0.8, 0.8], "intensity": 0.01}
    out["boolean_polyhedra-bars"] = ("boolean_polyhedra", bars, True)
    # the grains kept, among the others: two phases, where the tessellation has one or three
    for grains, fractions in (("voronoi", {}), ("voronoi-3", {"phase_fractions": [0.4, 0.3, 0.3]})):
        kept = {"model": {"type": "voronoi", "n_cells": 60, **fractions}, "retention": 0.5}
        out[f"thinned-{grains}"] = ("thinned", kept, True)
    # structures of three phases, and what is made of them
    walls = {**CELLS, "phase_fractions": [0.0, 0.5, 0.5], "boundary_thickness": 0.4}
    out["voronoi-walls-3"] = ("voronoi", {k: v for k, v in walls.items() if k != "type"}, True)
    out["cox_spheres-3"] = ("cox_spheres", {k: v for k, v in CLUSTERS.items() if k != "type"}, True)
    for model in (LEAVES, CELLS, CLUSTERS, IN_SUPERPOSED):
        out |= _around(model)
    return out


CASES = _cases()
#: The case that gives each registered kind: that of its name, or another (the particles of the
#: files of discrete elements come from no model: see :func:`realization`)
KINDS = {name: name for name in CASES if name in _KINDS} | {
    "affine": "tpms-stretched",
    "aggregate_union": "boolean_aggregates",
    "cell_boolean": "hierarchical_boolean",
    "clustered_spheres": "cox_spheres",
    "coated": "coating",
    "component_sets": "conditional_dead_leaves-components",
    "crack_network": "cracks",
    "distance_field_foam": "level_set_foam",
    "gaussian_field": "gaussian_excursion",
    "gaussian_phases": "gaussian_excursion-3",
    "granular_assembly": "granular",
    "influence_tessellation": "function_tessellation",
    "kirigami_sheet": "kirigami",
    "laminate": "random_laminate",
    "lattice_field": "aggregation",
    "mesh_particles": "mesh_particles",
    "osteomorphic_layer": "interlocking-osteomorphic",
    "particles": "precipitates",
    "polyhedron_union": "boolean_polyhedra",
    "primitive_union": "boolean_spheres",
    "prismatic_cells": "honeycomb",
    "random_function": "boolean_function",
    "scale_rich_beams": "scale_rich_network-beams",
    "scale_rich_plates": "scale_rich_network-plates",
    "scale_rich_structure": "scale_rich_network",
    "seeded_tessellation": "seeded_laguerre",
    "shape_structure": "rotating_units",
    "sheet_surface": "sheet_indentation",
    "slab_union": "boolean_varieties-planes",
    "stit_of_cells": "stit_tessellation-voronoi",
    "tessellation": "voronoi",
    "tiling_field": "cellular_automaton-hexagonal",
    "transformed": "steel",
}
LAYERS = [f"{key}-{model}-3" for key in ("coating", "core", "hollow")
          for model in ("dead_leaves", "voronoi")]  # fmt: skip
#: The structures without point queries, read in an image of their voxels, and why
IMAGES = {
    "function_tessellation": "its kernels take the points of grids",
    "mesh_particles": "the parities of the crossings of the rows of a grid",
    **dict.fromkeys(LAYERS, "the distance to its phase 1 is that of its voxels"),
}
#: The structures whose functions are those of the voxels of a grid: none at points
GRIDS = {*IMAGES, "defective_polycrystal", "hybrid_tokens",
         "interlocking-osteomorphic", "steel", "superposed_tessellation", "titanium",
         "transparent_dead_leaves", "wheat_endosperm", "widmanstatten",
         *(case for case in CASES if case.endswith("-superposed"))}  # fmt: skip
#: (a union, an intersection or a difference takes the phase 1 of its parts alone: spheres)
GRIDS -= {f"{key}-cox_spheres-superposed" for key in ("union", "intersection", "difference")}
#: Those without functions: the walls of the cells of a STIT started from others have none
WITHOUT = {"stit_tessellation-voronoi", "stit_tessellation-dead_leaves"} | {
    f"mosaic-cells-{model}" for model in ("dead_leaves-3", "voronoi-3", "cox_spheres-3",
                                          "cox_spheres-superposed")
}  # fmt: skip
#: Those whose voxels take the phase of the nearest cell of a lattice, and whose functions are
#: interpolated between its cells (three phases), as the voxels of two phases, not the labels; and
#: those made of aggregates that have functions on grids only, turned or in the cells of a mosaic
INTERPOLATED = {"geodesic_voronoi-3", "iterated_dead_leaves-3", "nucleation_growth-3-stretched",
                "turned-cox_spheres-superposed", "mosaic-cox_spheres-superposed"}  # fmt: skip
CELLS_OF_LATTICES = {"aggregation", "geodesic_voronoi", "iterated_dead_leaves", "nucleation_growth"}
#: The labels that hold voxels of another phase than theirs: walls, organic matter, fat
WALLS = {"chocolate", "crossed_lamellar", "prismatic_layer", "voronoi-walls-3"}


def realization(case: str):
    """The model (None without one) and the realization of a case, in a cube of edge 8."""
    if case == "mesh_particles":
        spheres = Spheres(np.array([[3.0, 3.0, 3.0], [6.0, 4.0, 7.5]]), np.array([1.5, 1.2]))
        union = PrimitiveUnion(mg.Domain.cube(8.0), spheres)
        surfaces = sphere_surfaces(particle_spheres(union), level=2)
        return None, MeshParticles(union.domain, surfaces)
    name, params, periodic = CASES[case]
    needs(name)
    model = model_from_config({"type": name, **params})
    return model, model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=1)


@pytest.mark.parametrize("name", [
    "accumulative_stacking", "activator_inhibitor", "branching", "chocolate_bar", "coextrusion",
    "composite_laminate", "geodesic_voronoi", "laguerre", "long_fibers", "osteons",
    "perforated_auxetic", "random_tree", "reaction_diffusion", "strand",
])  # fmt: skip
def test_the_phases_a_period_away(name):
    """Of the kinds whose case below is a window, in a periodic box."""
    model = model_from_config({"type": name, **CONFIGS[name][0]})
    micro = model.generate(mg.Domain.cube(8.0, periodic=True), seed=1)
    points = np.random.default_rng(0).random((2000, 3)) * 8.0
    away = micro.phases_at(points + 8.0 * np.array([1, -2, 1]))
    np.testing.assert_array_equal(away, micro.phases_at(points))


def test_every_kind_has_a_case():
    assert set(KINDS) == set(_KINDS), "a new kind of structure: give its case in KINDS"


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, marks=pytest.mark.slow) if c in SLOW else c
     for c in sorted([*CASES, "mesh_particles"])],
)  # fmt: skip
def test_the_contract_of_every_structure(case):
    name = CASES[case][0] if case in CASES else case
    model, micro = realization(case)
    assert all(micro.kind == kind for kind, its in KINDS.items() if its == case)
    image = micro.voxelize(shape=N)
    grid, phase = image.grid(), image.data.ravel()
    points, phases = grid.center_points(), micro.implicit_phases()
    present = {int(k) for k in np.unique(phase)}
    for named in (micro.phase_names, phases, model.active_phases() if model else phases):
        assert present <= set(named)
    # one level set for the phase 1 and one other at most; that of the phase 1, where the model
    # says that it is there
    assert not (model and model.has_level_set) or len(set(phases) - {1}) <= 1
    if model and (model.has_level_set or model.level_set_of_phase_1):
        np.testing.assert_array_equal(micro.level_set(grid=grid).data.ravel() < 0, phase == 1)
    # the phases of the part printed or exported
    assert micro.solid_phases == (1,) or set(micro.solid_phases) <= set(phases) - {0}
    # the phase of a point, and phase 1
    options = {"spacing": 8.0 / N}  # the image of the test itself, for those read in an image
    if name == "hierarchy":  # its image stops at the levels that its voxels resolve
        options["depth"] = micro.resolved_depth(8.0 / N)
    found = micro.phases_at(points, **options)
    assert found.dtype == np.uint8
    np.testing.assert_array_equal(found, phase)
    if micro.domain.periodic:
        some = np.random.default_rng(0).random((2000, 3)) * micro.domain.lengths
        away = micro.phases_at(some + micro.domain.lengths * [1, -2, 1], **options)
        np.testing.assert_array_equal(away, micro.phases_at(some, **options))
    looked_up = "_lookup_images" in vars(micro)  # (without a function of the points)
    assert looked_up == bool({case, name} & set(IMAGES)), "a kind without `contains`: in IMAGES"
    if name != "hierarchy":
        try:
            np.testing.assert_array_equal(micro.contains(points), phase == 1)
        except NotImplementedError:
            assert {case, name} & set(IMAGES)
    # a part of the voxels, alone: that of the image of the whole
    has_labels = micro.has_labels and micro.label_phases is not None
    whole = micro.labels(grid=grid).data if has_labels else None
    for first, end in PARTS:
        part, cut = grid.part(first, end), tuple(map(slice, first, end))
        np.testing.assert_array_equal(micro.voxelize(grid=part).data, image.data[cut])
        if has_labels:
            np.testing.assert_array_equal(micro.labels(grid=part).data, whole[cut])
    assert micro._neighbourhood(grid) is not None
    # an image one voxel through the box: the middle plane of a volume of the same pixels, but
    # for the distances between voxels, which are those between its pixels
    if not {case, name} & GRIDS:
        plane, volume = micro.grid(shape=(N, N, 1)), micro.grid(shape=(N, N, N + 1))
        middle = (slice(None), slice(None), slice(N // 2, N // 2 + 1))
        np.testing.assert_array_equal(micro.voxelize(grid=plane).data,
                                      micro.voxelize(grid=volume).data[middle])  # fmt: skip
        for k in phases if case not in WITHOUT else ():
            alone = micro.phase_level_set(k, grid=plane).data
            within = micro.phase_level_set(k, grid=volume).data[middle]
            what = f"phase {k}, one voxel through the box (functions made of voxels: in GRIDS)"
            np.testing.assert_allclose(alone, within, rtol=0, atol=1e-4 * 8.0 / N, err_msg=what)
    long = micro.grid(shape=LONG)
    data = micro.voxelize(grid=long).data
    for first, end in SLABS:
        cut = tuple(map(slice, first, end))
        np.testing.assert_array_equal(micro.voxelize(grid=long.part(first, end)).data, data[cut])
    # the phases of the labels
    if has_labels:
        labels = whole.ravel()
        assert labels.max() < len(micro.label_phases)
        if hasattr(micro, "label_of"):  # (that of the last body where several overlap)
            np.testing.assert_array_equal(micro.label_of(points), labels)
        if case not in WALLS and name not in CELLS_OF_LATTICES:
            own = labels >= 0
            np.testing.assert_array_equal(np.asarray(micro.label_phases)[labels[own]], phase[own])
    # the functions of the phases
    if case in WITHOUT:
        with pytest.raises(NotImplementedError):
            micro.phase_level_set(phases[0], grid=grid)
        return
    band, at = 4.0 * 8.0 / N, None  # (that of the grid)
    reach = band / 8 if name == "hierarchical_lattice" else band  # (half a minute with it)
    if len(phases) > 1 and name != "hierarchy":  # (whose points see all the levels)
        try:
            at = micro.phase_level_sets_at(points, reach)
        except NotImplementedError:
            assert {case, name} & GRIDS, "functions that are those of its voxels: in GRIDS"
        else:
            assert set(at) == set(phases) and not {case, name} & GRIDS
            if 1 in at and name != "hierarchical_lattice":  # that of phase 1, alone
                alone = np.clip(micro.level_set_at(points, reach), -reach, reach)
                np.testing.assert_allclose(alone, np.clip(at[1], -reach, reach), atol=1e-9)
    for k in phases:
        given = micro.phase_level_set(k, grid=grid).data
        level = np.array(given, dtype=float)
        if given.flags.writeable:  # what its user makes of it does not change the structure
            given[...] = 7.0
        np.testing.assert_array_equal(micro.phase_level_set(k, grid=grid).data, level)
        sure = np.abs(level) > 1e-6  # (a centre on an interface is of either side)
        if case not in INTERPOLATED:
            np.testing.assert_array_equal((level < 0)[sure], (image.data == k)[sure])
        # on the parts, and on the voxel the farthest from the interfaces within the band
        deep = np.unravel_index(np.argmax(np.abs(level) * (np.abs(level) < band)), level.shape)
        for first, end in [*PARTS, (deep, np.add(deep, 1))]:
            part, cut = grid.part(first, end), tuple(map(slice, first, end))
            alone = micro.phase_level_set(k, grid=part).data
            np.testing.assert_allclose(alone, level[cut], rtol=0, atol=1e-5 * band)
        if at is not None:  # (the bounds of the distances to some corners depend on it)
            values = np.asarray(at[k], dtype=float).reshape(level.shape)
            near = np.minimum(np.abs(level), np.abs(values)) < 0.5 * reach
            np.testing.assert_allclose(level[near], values[near], rtol=0, atol=1e-4)
        if micro.domain.periodic:
            level = np.clip(level, -band, band)
            for axis in range(3):
                across = np.abs(np.take(level, 0, axis) - np.take(level, -1, axis)).max()
                assert across <= 1.4 * np.abs(np.diff(level, axis=axis)).max() + 1e-6


# -- the functions that read the phases of a structure --------------------------------------------


@pytest.fixture(scope="module")
def shells():
    """A periodic matrix with coated spheres: three phases, the phases 0, 1 and 2."""
    spheres = {"type": "hardcore_spheres", "radius": 0.9, "volume_fraction": 0.2}
    model = model_from_config({"type": "coating", "model": spheres, "thickness": 0.3})
    return model.generate(mg.Domain.cube(8.0), seed=1)


def test_the_readers_of_phases_agree(shells):
    from morphogen.fracture import Toughness, lefm
    from morphogen.gui.tools.fracture import _phase_lookup
    from morphogen.models.hierarchy import _Reader
    from morphogen.morphology import measures
    from morphogen.rve import spherical

    points = np.random.default_rng(1).random((5000, 3)) * 24.0 - 8.0  # three periods
    expected = shells.phases_at(points)
    assert set(np.unique(expected)) == {0, 1, 2}
    toughness = Toughness({0: 1.0, 1: 2.0, 2: 3.0}, morphology=shells)
    for reader in (
        lambda x: measures.phases_at(shells, x),
        lambda x: spherical.phases_at(shells, x),
        lambda x: lefm.phases_at(shells, x),
        lambda x: lefm.phases_at(shells.phases_at, x),  # a function of the points
        toughness.phases_at,
        _phase_lookup(shells, 0.5)[0],
        _Reader(shells, 32),
    ):
        found = reader(points)
        assert found.dtype.kind in "iu"
        np.testing.assert_array_equal(found, expected)


def test_a_turned_structure_is_read_as_finely_as_its_voxels(monkeypatch):
    """A structure without point queries, turned: the image in which it is read is as fine as
    the voxels that are asked for (it was that of 128 voxels whatever they were)."""
    from morphogen.models import TPMS

    model = TPMS(surface="gyroid", cell_size=4.0, volume_fraction=0.3,
                 anisotropy=[1.5, 1.0, 1.0, 30.0, 20.0, 10.0])  # fmt: skip
    micro = model.generate(mg.Domain.cube(8.0, periodic=False), seed=1)
    exact = micro.voxelize(shape=32).data

    def missing(*args, **kwargs):
        raise NotImplementedError

    for query in ("contains", "phase_level_sets_at"):
        monkeypatch.setattr(type(micro.inner), query, missing)
    points, stretch = mg.Grid.for_domain(micro.domain, shape=32).center_points(), 1.5 ** (2 / 3)
    wrong = [np.mean(micro.phases_at(points, spacing=8.0 / n) != exact.ravel()) for n in (32, 128)]
    images = micro.inner.__dict__["_lookup_images"]
    assert list(images) == pytest.approx([8.0 / 32 / stretch, 8.0 / 128 / stretch])
    assert 0 < wrong[1] < 0.5 * wrong[0] < 0.1
    images.clear()
    assert np.mean(micro.voxelize(shape=32).data != exact) == wrong[0]
    assert list(images) == pytest.approx([8.0 / 32 / stretch])


def test_the_phase_1_of_a_coating_stays_exact_in_a_combination():
    """A union asks its components for their phase 1 alone: that of the coating of a gyroid,
    whose layer is known in an image only, is the gyroid, at any point."""
    gyroid = {"type": "tpms", "surface": "gyroid", "cell_size": 4.0, "volume_fraction": 0.3}
    coated = {"type": "coating", "model": gyroid, "thickness": 0.3}
    balls = {"type": "boolean_spheres", "radius": 0.6, "volume_fraction": 0.2}
    points = np.random.default_rng(3).random((5000, 3)) * 24.0 - 8.0
    for how in ({"operation": "union"}, {"operation": "inclusions", "inclusion_phases": [2]}):
        exact, micro = (
            model_from_config({"type": "combination", "models": [balls, m], **how}).generate(
                mg.Domain.cube(8.0), seed=1
            )
            for m in (gyroid, coated)
        )
        np.testing.assert_array_equal(micro.phases_at(points), exact.phases_at(points))
        assert not any("_lookup_images" in vars(part) for part in micro.parts)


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
    # the gyroid as it is, and the layer by the distances of the voxels of the image, interpolated
    # between their centres: nearer to the voxels eight times finer than those of the image are
    shell = mg.models.CoatedStructure(micro.domain, micro.inner, 0.3, "inside", 2, 3)
    inside = micro.inner.contains(points)
    for layered in (micro, shell):
        found, fine, coarse = (
            layered.phases_at(points, spacing=0.25),
            layered.voxelize(shape=256).data[tuple(np.floor(points * 32.0).astype(int).T)],
            layered.voxelize(shape=32).data[tuple(np.floor(points * 4.0).astype(int).T)],
        )
        np.testing.assert_array_equal(found != 0 if layered is shell else found == 1, inside)
        assert np.mean(found != fine) < 0.6 * np.mean(coarse != fine)
