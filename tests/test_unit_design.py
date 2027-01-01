"""Designs of units: topology optimization whose variables are the units of a microstructure
(particles, fibres, struts, grains), each kept or removed whole."""

import json

import numpy as np
import pytest
import yaml

import morphogen as mg
from morphogen import cli, io
from morphogen.config import ConfigError
from morphogen.models.tessellation import Tessellation
from morphogen.models.union import PrimitiveUnion
from morphogen.optimization import (
    PeriodicCell,
    UnitDesign,
    UnitOptimization,
    UnitSet,
    fibre_chains,
    load_optimization_config,
    unit_coverage,
)
from morphogen.optimization.filters import heaviside
from morphogen.primitives import Segments, Spheres

BOX = mg.Domain(size=1.0, periodic=True)


def _cox(seed=2):
    """A Cox model of a few large particles (about three voxels of radius on 20³)."""
    model = mg.model_from_config(
        {
            "type": "cox_spheres",
            "aggregates": {"type": "boolean_spheres", "radius": 0.3, "volume_fraction": 0.5},
            "radius": 0.13,
            "local_fraction": 0.6,
        }
    )
    return model.generate(BOX, seed)


def _fibres(seed=2):
    """Thick curved fibres, chains of three segments (two voxels of radius on 20³)."""
    model = mg.model_from_config(
        {"type": "curved_fibers", "radius": 0.1, "length": 0.7, "persistence": 1.0,
         "segments": 3, "volume_fraction": 0.35}
    )  # fmt: skip
    return model.generate(BOX, seed)


def _grains(seed=5, cells=30):
    return mg.model_from_config({"type": "voronoi", "n_cells": cells}).generate(BOX, seed)


def test_coverage_of_particles():
    """The fractions of the voxels inside each particle: their volumes, those cut by the
    sides of the box included (periodic images), and the union of the voxelization."""
    spheres = Spheres(
        np.array([[0.02, 0.5, 0.97], [0.5, 0.5, 0.5], [0.55, 0.52, 0.5], [0.3, 0.8, 0.2]]),
        np.array([0.12, 0.1, 0.08, 0.6]),  # the last one wider than the cell
    )
    cov = unit_coverage(spheres, (40, 40, 40), domain=BOX)
    volumes = cov.per_unit() / 40**3
    np.testing.assert_allclose(volumes[:3], spheres.volumes()[:3], rtol=0.01)
    assert volumes[3] <= 1.0 and cov.values.max() <= 1.0  # its images counted once
    density, _ = cov.union(np.array([1.0, 1.0, 1.0, 0.0]))
    union = PrimitiveUnion(BOX, spheres=spheres.subset([0, 1, 2]))
    exact = union.voxelize(shape=40, supersampling=4).data.astype(float).ravel()
    assert density.mean() == pytest.approx(exact.mean(), rel=0.01)
    assert np.abs(density - exact).mean() < 2e-3  # products where two particles share voxels
    with pytest.raises(ValueError, match="domain"):
        unit_coverage(spheres, (8, 8, 8))


def test_coverage_of_fibres_and_grains():
    """Segments (round and flat caps, across the sides of the box): their volumes and the
    voxelization of their union; the grains of a tessellation tile every voxel."""
    for caps in (True, False):
        rods = Segments([[0.9, 0.5, 0.5], [0.2, 0.3, 0.3]], [[1.3, 0.6, 0.55], [0.25, 0.35, 0.75]],
                        [0.05, 0.04], round_caps=caps)  # fmt: skip
        micro = PrimitiveUnion(BOX, segments=rods)
        cov = unit_coverage(micro, (40, 40, 40))
        np.testing.assert_allclose(cov.per_unit() / 40**3, rods.volumes(), rtol=0.01)
        exact = micro.voxelize(shape=40, supersampling=4).data.astype(float).ravel()
        np.testing.assert_allclose(cov.union(np.ones(2))[0], exact, atol=1e-12)
    grains = _grains()
    cov = unit_coverage(grains, (16, 16, 16))
    assert cov.partition and cov.n_units == grains.n_cells
    np.testing.assert_allclose(cov.union(np.ones(cov.n_units))[0], 1.0)
    half = np.arange(cov.n_units) % 2 == 0
    density, other = cov.union(half)
    assert np.all(other == 1.0)
    phases = UnitSet(grains).realize(half).voxelize(shape=16, supersampling=4).data
    np.testing.assert_allclose(density, np.asarray(phases).ravel(), atol=1e-6)


def test_fibre_chains():
    """A curved fibre is one unit (its chain of segments), also across the sides of the
    box; segments meeting by three (a node of a lattice) are units of their own."""
    fibres = _fibres()
    chains = fibre_chains(fibres.segments, fibres.domain)
    assert np.all(np.bincount(chains) == 3)
    units = UnitSet(fibres)
    assert units.noun == "fibres" and units.n == len(fibres.segments) // 3
    # a chain of two segments whose joint is seen across a side of the box
    folded = Segments([[0.8, 0.5, 0.5], [0.0, 0.5, 0.5]], [[1.0, 0.5, 0.5], [0.2, 0.5, 0.5]],
                      [0.05, 0.05])  # fmt: skip
    np.testing.assert_array_equal(fibre_chains(folded, BOX), [0, 0])
    star = Segments([[0.5, 0.5, 0.5]] * 3, [[0.7, 0.5, 0.5], [0.5, 0.7, 0.5], [0.5, 0.5, 0.7]],
                    [0.05] * 3)  # fmt: skip
    path = Segments([[0.2, 0.5, 0.5], [0.4, 0.5, 0.5], [0.4, 0.5, 0.5]],
                    [[0.4, 0.5, 0.5], [0.4, 0.7, 0.5], [0.4, 0.3, 0.5]], [0.05] * 3)  # fmt: skip
    np.testing.assert_array_equal(fibre_chains(star, BOX), [0, 1, 2])  # no joint end to start
    np.testing.assert_array_equal(fibre_chains(path, BOX), [0, 1, 2])  # a node of three
    together = UnitSet(PrimitiveUnion(BOX, segments=star), groups=[4, 4, 9])
    assert together.n == 2


@pytest.mark.parametrize("kind", ["particles", "fibres", "grains"])
def test_unit_derivatives(kind):
    """The derivatives of the objective with respect to the presences of the units (the
    union, or the sum of grains, and the chain rule) are those of finite differences,
    presences of 1 included (voxels covered whole)."""
    rng = np.random.default_rng(3)
    if kind == "particles":
        units = PrimitiveUnion(BOX, spheres=Spheres(rng.random((14, 3)), np.full(14, 0.18)))
    elif kind == "fibres":
        a = rng.random((10, 3))
        rods = Segments(a, a + 0.4 * rng.random((10, 3)), [0.18] * 10)
        units = PrimitiveUnion(BOX, segments=rods)
    else:
        units = _grains(cells=12)
    opt = UnitOptimization(units, (12, 12, 12), 0.9, objective="conductivity", projection=0.0,
                           initial="uniform")  # fmt: skip
    cell = PeriodicCell(opt.shape, (opt.voxel_size,) * 3, physics="thermal",
                        material=opt.material, cases=opt.cases, tol=1e-10)  # fmt: skip

    def objective(x):
        density, other = opt.coverage.union(x)
        density = density.reshape(opt.shape)
        tensor, energies = cell.solve(opt.eps + (1 - opt.eps) * density**3)
        value, grad, _ = opt.objective_value(tensor, cell, energies, 1)
        factor = (1 - opt.eps) * 3 * np.maximum(density, 1e-12) ** 2
        return value, opt.coverage.transpose(grad.reshape(opt.shape) * factor, other)

    n = opt.units.n
    x = rng.uniform(0.3, 0.9, n)
    x[[0, 3]] = 1.0
    _, grad = objective(x)
    h = 1e-6
    for i in (2, 5, n - 1):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        fd = (objective(up)[0] - objective(down)[0]) / (2 * h)
        assert grad[i] == pytest.approx(fd, rel=1e-5, abs=1e-12)
    down = x.copy()
    down[0] -= h
    assert grad[0] == pytest.approx((objective(x)[0] - objective(down)[0]) / h, rel=1e-4)


def test_particles_kept_whole():
    """From a Cox model: the particles kept make a conductor along x insulated across
    (the target), and the design is a morphology of whole spheres of the start."""
    micro = _cox()
    target = [0.0488, 0.0037, 0.0037]
    opt = UnitOptimization(micro, (20, 20, 20), objective="target_conductivity", target=target)
    assert opt.volume_fraction == pytest.approx(opt.full_fraction)  # no bound
    design = opt.run(np.random.default_rng(0))
    assert isinstance(design, UnitDesign) and design.converged
    assert 0 < design.kept.sum() < len(micro.spheres)
    assert design.history["kept"][-1] == design.kept.sum()
    p = design.properties()
    assert p["conductivity_x"] == pytest.approx(target[0], rel=0.05)
    assert max(p["conductivity_y"], p["conductivity_z"]) < 0.15 * p["conductivity_x"]
    fine = design.refined_properties(2)
    assert fine["anisotropy"] > 8 and fine["conductivity_x"] > 0.7 * p["conductivity_x"]
    kept = design.to_microstructure()
    assert isinstance(kept, PrimitiveUnion) and kept.domain is micro.domain
    np.testing.assert_array_equal(kept.spheres.centers, micro.spheres.centers[design.kept])
    np.testing.assert_array_equal(kept.spheres.radii, micro.spheres.radii[design.kept])
    settings = kept.metadata["optimization"]
    assert settings["design"] == "units" and settings["units"] == "particles"
    # the densities are the coverage of the particles kept
    exact = kept.voxelize(shape=20, supersampling=4).data
    assert design.volume_fraction == pytest.approx(float(np.mean(exact)), rel=0.02)


def test_fibres_kept_whole():
    """From curved fibres: every fibre kept with all its segments, or none of them, and
    a conductor along x."""
    micro = _fibres()
    opt = UnitOptimization(micro, (20, 20, 20), objective="target_conductivity",
                           target=[0.04, 0.006, 0.006], iterations=60)  # fmt: skip
    design = opt.run(np.random.default_rng(0))
    kept = design.to_microstructure()
    assert isinstance(kept, PrimitiveUnion) and not len(kept.spheres)
    chains = fibre_chains(micro.segments, micro.domain)
    whole = np.repeat(design.kept, 3)  # the segments of the fibres kept
    folded = kept.segments.start - micro.segments.start[whole]  # whole periods of the box
    np.testing.assert_allclose(np.mod(folded + 0.5, 1.0) - 0.5, 0.0, atol=1e-12)
    axes = micro.segments.end - micro.segments.start
    np.testing.assert_allclose(kept.segments.end - kept.segments.start, axes[whole], atol=1e-12)
    assert np.all(np.bincount(chains[whole]) % 3 == 0)
    p = design.properties()
    assert p["conductivity_x"] > 1.5 * max(p["conductivity_y"], p["conductivity_z"])


def test_grains_kept_whole():
    """From a Voronoi polycrystal, 40 % of it at most: the grains kept (phase 1) make a
    conductor along x, the design is the tessellation with their phases."""
    micro = _grains(cells=40)
    with pytest.warns(UserWarning, match="all of one phase"):  # a uniform start: at random
        opt = UnitOptimization(micro, (20, 20, 20), 0.4, objective="target_conductivity",
                               target=[0.2, 0.01, 0.01])  # fmt: skip
    assert opt.units.noun == "grains" and opt.coverage.partition
    assert opt.initial == "random" and opt.settings()["initial"] == "random"
    start = opt.initial_presence(np.random.default_rng(0))
    assert np.ptp(start) > 0.05 and start.mean() == pytest.approx(0.4, abs=0.05)
    design = opt.run(np.random.default_rng(0))
    tess = design.to_microstructure()
    assert isinstance(tess, Tessellation) and tess.model is None
    np.testing.assert_array_equal(tess.cell_phases, design.kept.astype(np.uint8))
    np.testing.assert_array_equal(tess.germs, micro.germs)
    assert design.volume_fraction < 0.41
    p = design.properties()
    assert p["conductivity_x"] > 10 * max(p["conductivity_y"], p["conductivity_z"])
    # a start of phases: its grains of phase 1
    mixed = Tessellation(BOX, micro.germs, cell_phases=np.arange(40) % 3 == 0)
    start = UnitOptimization(mixed, (16, 16, 16)).initial_presence(None)
    np.testing.assert_array_equal(start, np.arange(40) % 3 == 0)


def test_unit_design_settings():
    micro = _cox()
    with pytest.raises(ValueError, match="cell in space"):
        UnitOptimization(micro, (20, 20, 1))
    with pytest.raises(ValueError, match="cubic voxels"):
        UnitOptimization(micro, (20, 20, 10))
    with pytest.raises(ValueError, match="periodic"):
        UnitOptimization(micro.spheres, (20, 20, 20), domain=mg.Domain(size=1.0, periodic=False))
    for key, value in (("method", "oc"), ("symmetry", "cubic")):
        with pytest.raises(ValueError, match=key):
            UnitOptimization(micro, (20, 20, 20), **{key: value})
    with pytest.raises(ValueError, match="presences"):
        UnitOptimization(micro, (20, 20, 20), initial=np.ones(3))
    with pytest.raises(ValueError, match="at least two"):
        UnitOptimization(micro.spheres.subset([0]), (20, 20, 20), domain=micro.domain)
    with pytest.raises(ValueError, match="groups"):
        UnitSet(micro, groups=[0, 1])
    with pytest.raises(ValueError, match="boundary phase"):
        UnitSet(Tessellation(BOX, np.random.default_rng(0).random((5, 3)), boundary_thickness=0.01))
    with pytest.raises(ValueError, match="no unit present"):
        UnitOptimization(Tessellation(BOX, _grains().germs, cell_phases=np.zeros(30)), (8, 8, 8))
    with pytest.raises(ValueError, match="units: a morphology"):
        UnitSet(mg.model_from_config({"type": "tpms", "volume_fraction": 0.3}).generate(BOX, 0))
    with pytest.warns(UserWarning, match="median radius"):
        UnitOptimization(micro, (10, 10, 10))
    # removing units only lowers the conductivities: a target above the start is told
    with pytest.warns(UserWarning, match="only lowers them") as told:
        far = UnitOptimization(micro, (20, 20, 20), objective="target_conductivity",
                               target=[0.2, 0.01, None])  # fmt: skip
    assert "x: 0.2 >" in str(told[0].message) and "y:" not in str(told[0].message)
    assert far.start_tensor[0, 0] < 0.2
    opt = UnitOptimization(micro, (20, 20, 20), 0.2, initial="uniform")
    np.testing.assert_allclose(opt.initial_presence(None), 0.2 / opt.full_fraction)
    settings = opt.settings()
    assert settings["design"] == "units" and settings["count"] == len(micro.spheres)
    assert settings["symmetry"] == "none" and "filter_radius" not in settings


def test_unit_design_from_a_configuration(tmp_path, capsys):
    """``morphogen optimize`` with a design of units: the start is the .json of a
    morphology; the design is written as the units kept."""
    micro = _cox()
    io.save_microstructure(micro, tmp_path / "cox.json")
    io.save_microstructure(_grains(), tmp_path / "grains.json")
    config = {
        "optimization": {
            "design": "units",
            "start": "cox.json",
            "grid": [20, 20, 20],
            "objective": "target_conductivity",
            "target": [0.0488, 0.0037, 0.0037],
            "iterations": 4,
        },
        "outputs": {"directory": "out", "geometry": ["json"], "image": ["npy"],
                    "check_refinement": 0},
    }  # fmt: skip
    path = tmp_path / "units.yaml"
    path.write_text(yaml.safe_dump(config))
    cfg = load_optimization_config(path)
    assert isinstance(cfg.optimization, UnitOptimization)
    assert cli.main(["optimize", str(path)]) == 0
    printed = capsys.readouterr().out
    assert "the particles kept:" in printed and "hinges" not in printed
    out = tmp_path / "out"
    data = json.loads((out / "optimization.json").read_text())
    assert data["settings"]["design"] == "units" and data["iterations"] == 4
    design = io.load_microstructure(out / "cell.json")
    assert isinstance(design, PrimitiveUnion) and 0 < len(design.spheres) <= len(micro.spheres)
    assert np.load(out / "cell.npy").shape == (20, 20, 20)
    with pytest.warns(UserWarning, match="all of one phase"):  # at random, then
        grains = load_optimization_config(
            {"optimization": {"design": "units", "start": "grains.json", "grid": [16, 16, 16],
                              "volume_fraction": 0.5, "motion": True, "size_limit": 1.5}},
            base_dir=tmp_path,
        )  # fmt: skip
    assert grains.optimization.units.noun == "grains"
    assert grains.optimization.motion and grains.optimization.size_limit == 1.5
    with pytest.warns(UserWarning, match="all of one phase"):
        weighing = load_optimization_config(
            {"optimization": {"design": "units", "start": "grains.json", "grid": [16, 16, 16],
                              "volume_fraction": 0.5, "weights": True, "weight_limit": 0.5}},
            base_dir=tmp_path,
        )  # fmt: skip
    assert weighing.optimization.reweight and weighing.optimization.weight_limit == 0.5
    with pytest.raises(ConfigError, match="weights: for a design of units"):
        load_optimization_config(
            {"optimization": {"grid": [8, 8, 8], "volume_fraction": 0.3, "weights": True}}
        )
    with pytest.raises(ConfigError, match="size_limit: for a design of units"):
        load_optimization_config(
            {"optimization": {"grid": [8, 8, 8], "volume_fraction": 0.3, "size_limit": 1.5}}
        )
    bad = [
        ({"start": None}, "starts from a morphology"),
        ({"cell_size": 2.0}, "box of its start"),
        ({"design": "shapes"}, "design"),
    ]
    for change, message in bad:
        opt = {**config["optimization"], **change}
        opt = {k: v for k, v in opt.items() if v is not None}
        with pytest.raises(ConfigError, match=message):
            load_optimization_config({"optimization": opt}, base_dir=tmp_path)
    with pytest.raises(ConfigError, match="supersampling"):
        load_optimization_config(
            {"optimization": {"grid": [8, 8, 8], "volume_fraction": 0.3, "supersampling": 2}}
        )
    with pytest.raises(ConfigError, match="motion: for a design of units"):
        load_optimization_config(
            {"optimization": {"grid": [8, 8, 8], "volume_fraction": 0.3, "motion": True}}
        )
    moving = load_optimization_config(
        {"optimization": {**config["optimization"], "motion": True, "hard_core": 0.9,
                          "travel": 0.1}}, base_dir=tmp_path,
    )  # fmt: skip
    assert moving.optimization.motion and moving.optimization.travel == 0.1
    io.save_microstructure(_fibres(), tmp_path / "fibres.json")
    turning = load_optimization_config(
        {"optimization": {"design": "units", "start": "fibres.json", "grid": [20, 20, 20],
                          "turn": True, "turn_limit": 45.0}}, base_dir=tmp_path,
    )  # fmt: skip
    assert turning.optimization.turn and turning.optimization.turn_limit == 45.0
    with pytest.raises(ConfigError, match="volume_fraction"):
        load_optimization_config({"optimization": {"grid": [8, 8, 8]}})
    # a start for the densities of the voxels: its fraction, unless given
    voxels = load_optimization_config(
        {"optimization": {"start": "cox.json", "grid": [16, 16, 1]}}, base_dir=tmp_path
    )
    assert voxels.optimization.volume_fraction == pytest.approx(
        float(np.mean(voxels.optimization.initial))
    )


def test_moving_unit_derivatives():
    """With motion, the derivatives of the objective with respect to the translations of
    the units (the smoothed coverage and its chain rule) are those of finite differences,
    for particles and for fibres with round or flat caps."""
    rng = np.random.default_rng(4)
    a = rng.random((4, 3))
    for units in (
        PrimitiveUnion(BOX, spheres=Spheres(rng.random((8, 3)), np.full(8, 0.18))),
        PrimitiveUnion(BOX, segments=Segments(a, a + 0.3, [0.17] * 4)),
        PrimitiveUnion(BOX, segments=Segments(a, a + 0.3, [0.17] * 4, round_caps=False)),
    ):
        opt = UnitOptimization(units, (12, 12, 12), objective="conductivity", motion=True)
        unit_set = opt.units
        cell = PeriodicCell(opt.shape, (opt.voxel_size,) * 3, physics="thermal",
                            material=opt.material, cases=opt.cases, tol=1e-10)  # fmt: skip
        y = rng.uniform(0.4, 1.0, unit_set.n)

        def objective(shifts, y=y, unit_set=unit_set, opt=opt, cell=cell):
            cov = unit_set.smooth_coverage(opt.shape, shifts)
            density, other = cov.union(y)
            density = density.reshape(opt.shape)
            tensor, energies = cell.solve(opt.eps + (1 - opt.eps) * density**3)
            value, grad, _ = opt.objective_value(tensor, cell, energies, 1)
            factor = (1 - opt.eps) * 3 * np.maximum(density, 1e-12) ** 2
            return value, cov.transpose_shifts(grad.reshape(opt.shape) * factor, other, y)

        shifts = rng.normal(0.0, 0.02, (unit_set.n, 3))
        _, grad = objective(shifts)
        h = 1e-6
        for i, d in ((0, 0), (1, 2), (unit_set.n - 1, 1)):
            up, down = shifts.copy(), shifts.copy()
            up[i, d] += h
            down[i, d] -= h
            fd = (objective(up)[0] - objective(down)[0]) / (2 * h)
            assert grad[i, d] == pytest.approx(fd, rel=1e-5, abs=1e-10)


def test_particles_move():
    """Particles that move gather into paths along x, conducting far more than any choice
    of them in place; with a hard core they stay apart, all within the travel."""
    micro = mg.model_from_config(
        {"type": "boolean_spheres", "radius": 0.1, "volume_fraction": 0.3}
    ).generate(BOX, 4)
    common = {"objective": "target_conductivity", "target": [1.0, None, None], "iterations": 50}
    with pytest.warns(UserWarning, match="only lowers them"):
        still = UnitOptimization(micro, (20, 20, 20), **common).run(np.random.default_rng(0))
    moving = UnitOptimization(micro, (20, 20, 20), motion=True, **common)  # no reach told
    design = moving.run(np.random.default_rng(0))
    k_still, k_moving = still.properties(), design.properties()
    assert k_moving["conductivity_x"] > 3 * k_still["conductivity_x"]
    assert design.shifts.shape == (len(micro.spheres), 3)
    assert np.abs(design.shifts).max() <= moving.travel + 1e-12
    assert design.history["moved"][-1] > 1.0  # voxels
    moved = design.to_microstructure()
    centres = micro.spheres.centers[design.kept] + design.shifts[design.kept]
    np.testing.assert_allclose(np.mod(moved.spheres.centers - centres + 0.5, 1.0), 0.5, atol=1e-9)
    assert np.all((moved.spheres.centers >= 0.0) & (moved.spheres.centers < 1.0))
    assert design.settings["motion"] and design.settings["travel"] == moving.travel


def _close_particles(iterations):
    """Two pairs of overlapping particles that move apart to their hard cores."""
    centres = np.array([[0.3, 0.5, 0.5], [0.42, 0.5, 0.5], [0.7, 0.3, 0.5], [0.7, 0.42, 0.55]])
    pairs = PrimitiveUnion(BOX, spheres=Spheres(centres, np.full(4, 0.1)))
    return UnitOptimization(pairs, (20, 20, 20), objective="target_conductivity",
                            target=[0.05, None, None], motion=True, hard_core=1.0,
                            iterations=iterations)  # fmt: skip


def _nearest(design):
    """The distance between the nearest particles of a design."""
    from scipy.spatial import cKDTree

    centres = design.to_microstructure().spheres.centers
    return cKDTree(centres, boxsize=1.0).query(centres, k=2)[0][:, 1].min()


def test_hard_cores():
    """Overlapping particles that move apart to their hard cores (within the slack of 2 %
    for a pair), all of them kept."""
    design = _close_particles(40).run(np.random.default_rng(0))
    assert design.kept.all() and design.settings["hard_core"] == 1.0
    assert _nearest(design) >= 0.98 * 0.2


def test_the_design_returned_keeps_its_hard_cores():
    """The pairs still come and go about their hard cores after 10 iterations, and the step
    after the last one would leave them at 0.95 of their distance. The design is the last one
    evaluated that keeps them apart, with its own coverage, objective and history. Particles
    that were apart at the start, or in the first three designs of thirteen, and are brought
    together are not put back there: a warning."""
    opt, seen = _close_particles(10), []
    design = opt.run(
        np.random.default_rng(0), lambda it, density, value: seen.append((density, value))
    )
    assert _nearest(design) >= 0.98 * 0.2
    density, value = seen[design.iterations - 1]
    history = design.history
    assert history["iteration"] == list(range(1, design.iterations + 1))
    assert design.objective == history["objective"][-1] == value
    assert history["volume"][-1] == density.mean() and history["kept"][-1] == design.kept.sum()
    soft = opt.units.smooth_coverage(opt.shape, design.shifts, supersampling=opt.supersampling)
    presences = heaviside(design.design[:4], history["beta"][-1])
    np.testing.assert_allclose(soft.union(presences)[0], density.ravel(), atol=1e-12)
    apart = mg.model_from_config(
        {"type": "hardcore_spheres", "radius": 0.11, "volume_fraction": 0.2}
    ).generate(BOX, 3)
    for core, iterations in ((1.0, 3), (0.7, 13)):
        opt = UnitOptimization(apart, (16, 16, 16), objective="target_conductivity",
                               target=[1.0, None, None], motion=True, hard_core=core,
                               iterations=iterations)  # fmt: skip
        with pytest.warns(UserWarning, match="closer than their hard cores"):
            design = opt.run(np.random.default_rng(0))
        assert design.iterations == iterations and design.history["moved"][-1] > 0.5  # voxels


@pytest.mark.parametrize("iterations", [6, 12])
def test_hard_cores_of_a_run_that_ends_early(iterations):
    """Twice more particles than the volume holds: the first steps empty the cell, and the one
    that they leave is apart. That is not the design, which fills the volume, with a warning as
    its particles are not apart yet."""
    particles = mg.model_from_config(
        {"type": "boolean_spheres", "radius": 0.13, "volume_fraction": 0.3}
    ).generate(BOX, 3)
    opt = UnitOptimization(particles, (16, 16, 16), 0.12, objective="conductivity", motion=True,
                           hard_core=0.9, iterations=iterations)  # fmt: skip
    with pytest.warns(UserWarning, match="closer than their hard cores"):
        design = opt.run(np.random.default_rng(0))
    kept = design.history["kept"]
    assert min(kept) <= 2 and kept[-1] == design.kept.sum() and design.iterations == iterations
    assert 0.5 < design.volume_fraction / 0.12 < 1.5


def test_fibres_move_whole():
    """A curved fibre moves as one: its segments translated alike."""
    micro = _fibres()
    opt = UnitOptimization(micro, (20, 20, 20), motion=True, objective="conductivity",
                           iterations=6)  # fmt: skip
    design = opt.run(np.random.default_rng(0))
    assert np.abs(design.shifts).max() > 0
    moved = design.to_microstructure()
    kept = np.repeat(design.kept, 3)  # the three segments of each fibre kept
    delta = (moved.segments.start - micro.segments.start[kept]).reshape(-1, 3, 3)
    same = np.mod(delta - delta[:, :1] + 0.5, 1.0) - 0.5  # up to the periods of the box
    np.testing.assert_allclose(same, 0.0, atol=1e-9)
    np.testing.assert_allclose(
        np.mod(delta[:, 0] - design.shifts[design.kept] + 0.5, 1.0) - 0.5, 0.0, atol=1e-9
    )


def test_turning_unit_derivatives():
    """The derivatives with respect to the rotations of the units about their pivots (the
    ends of the primitives, the derivative of a rotation in exponential coordinates) are
    those of finite differences: straight fibres of round and flat caps, a curved fibre (a
    chain that turns rigidly), a group of spheres."""
    from morphogen.optimization.units import rotation, rotation_derivative

    rng = np.random.default_rng(5)
    theta, v = rng.normal(0.0, 0.7, 3), rng.normal(size=3)
    fd = np.stack(
        [(rotation(theta + e) @ v - rotation(theta - e) @ v) / 2e-6 for e in 1e-6 * np.eye(3)],
        axis=1,
    )
    np.testing.assert_allclose(rotation_derivative(theta, v), fd, atol=1e-8)
    np.testing.assert_allclose(rotation_derivative(np.zeros(3), v), fd * 0 - [
        [0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], atol=1e-12)  # fmt: skip
    chain = np.array([[0.2, 0.3, 0.4], [0.35, 0.4, 0.45], [0.5, 0.42, 0.6], [0.62, 0.55, 0.62]])
    rods = ([[0.2, 0.3, 0.4], [0.6, 0.6, 0.2]], [[0.55, 0.5, 0.6], [0.9, 0.7, 0.5]], [0.06, 0.05])
    cases = [
        (PrimitiveUnion(BOX, segments=Segments(*rods)), None),
        (PrimitiveUnion(BOX, segments=Segments(*rods, round_caps=False)), None),
        (PrimitiveUnion(BOX, segments=Segments(np.concatenate([chain[:-1], [[0.8, 0.1, 0.1]]]),
                                               np.concatenate([chain[1:], [[0.9, 0.3, 0.2]]]),
                                               [0.05] * 4)), None),
        (PrimitiveUnion(BOX, spheres=Spheres([[0.3, 0.3, 0.3], [0.42, 0.35, 0.3], [0.7, 0.7, 0.7]],
                                             [0.08, 0.07, 0.09])), [0, 0, 1]),
    ]  # fmt: skip
    for micro, groups in cases:
        units = UnitSet(micro, groups=groups)
        weights = rng.random(16**3)
        y = np.ones(units.n)

        def f(turns, units=units, weights=weights, y=y):
            cov = units.smooth_coverage((16, 16, 16), turns=turns)
            rho, other = cov.union(y)
            return float(weights @ rho), cov, other

        turns = rng.normal(0.0, 0.2, (units.n, 3))
        _, cov, other = f(turns)
        ends_a, ends_b = cov.transpose_ends(weights, other, y, len(units.unit_of_primitive))
        arm_a, arm_b = units.arms(turns)
        twist = np.einsum("kij,ki->kj", arm_a, ends_a) + np.einsum("kij,ki->kj", arm_b, ends_b)
        grad = np.stack([np.bincount(units.unit_of_primitive, twist[:, d], minlength=units.n)
                         for d in range(3)], axis=1)  # fmt: skip
        for i, d in ((0, 0), (0, 2), (units.n - 1, 1)):
            e = np.zeros((units.n, 3))
            e[i, d] = 1e-6
            fd = (f(turns + e)[0] - f(turns - e)[0]) / 2e-6
            assert grad[i, d] == pytest.approx(fd, rel=1e-6, abs=1e-9)
    # a curved fibre turns rigidly: its joints stay joined, its segments keep their lengths
    units = UnitSet(cases[2][0])
    _, turned = units.moved(turns=rng.normal(0.0, 0.5, (units.n, 3)))
    np.testing.assert_allclose(turned.end[:2], turned.start[1:3], atol=1e-12)
    before = units.segments
    np.testing.assert_allclose(np.linalg.norm(turned.end - turned.start, axis=1),
                               np.linalg.norm(before.end - before.start, axis=1))  # fmt: skip


def test_fibres_turn():
    """Fibres that move and turn align with x and conduct along it more than those that only
    move, every one kept whole: a rigid turn of its chain."""
    fibres = mg.model_from_config(
        {"type": "curved_fibers", "radius": 0.1, "length": 0.6, "persistence": 1.0,
         "segments": 3, "volume_fraction": 0.3}
    ).generate(BOX, 3)  # fmt: skip
    common = {"objective": "target_conductivity", "target": [1.0, None, None], "iterations": 60}
    moving = UnitOptimization(fibres, (20, 20, 20), motion=True, **common)
    turning = UnitOptimization(fibres, (20, 20, 20), motion=True, turn=True, **common)
    assert len(turning.turning) == turning.units.n  # every fibre can turn
    moved = moving.run(np.random.default_rng(0))
    turned = turning.run(np.random.default_rng(0))
    assert turned.properties()["conductivity_x"] > moved.properties()["conductivity_x"]
    assert turned.history["turned"][-1] > 10.0  # degrees
    assert np.abs(np.degrees(turned.turns)).max() <= 90.0 + 1e-9  # the limit on each axis

    def along_x(micro):
        e = micro.segments.end - micro.segments.start
        return float(np.mean(e[:, 0] ** 2 / np.sum(e**2, axis=1)))

    design = turned.to_microstructure()
    assert along_x(design) > along_x(fibres) + 0.15
    lengths = np.linalg.norm(design.segments.end - design.segments.start, axis=1)
    kept = np.repeat(turned.kept, 3)
    start = fibres.segments
    np.testing.assert_allclose(
        lengths, np.linalg.norm(start.end - start.start, axis=1)[kept], rtol=1e-12
    )
    assert turned.settings["turn"] and turned.settings["turn_limit"] == 90.0


@pytest.mark.filterwarnings("ignore:units. grains of a median radius")
def test_moving_grain_derivatives():
    """Grains that move by their germs: the derivatives of the objective with respect to
    the translations of the grains (the soft cells and their chain rule) are those of finite
    differences, for the cells of Voronoi and of Laguerre (weights) and for grains of seeds
    (several germs a grain); the soft cells tile the cell and keep the volumes of the grains."""
    rng = np.random.default_rng(6)
    seeded = mg.model_from_config(
        {"type": "seeded_laguerre", "diameter": 0.4, "aspect_ratio": 2.5}
    ).generate(BOX, 1)
    laguerre = mg.model_from_config({"type": "laguerre", "n_cells": 25}).generate(BOX, 2)
    for micro in (_grains(cells=25), laguerre, seeded):
        opt = UnitOptimization(micro, (12, 12, 12), 0.5, objective="conductivity",
                               motion=True, weights=True, initial="uniform")  # fmt: skip
        unit_set = opt.units
        cell = PeriodicCell(opt.shape, (opt.voxel_size,) * 3, physics="thermal",
                            material=opt.material, cases=opt.cases, tol=1e-10)  # fmt: skip
        y = rng.uniform(0.2, 1.0, unit_set.n)

        def objective(shifts, y=y, unit_set=unit_set, opt=opt, cell=cell):
            cov = unit_set.smooth_coverage(opt.shape, shifts)
            density, other = cov.union(y)
            density = density.reshape(opt.shape)
            tensor, energies = cell.solve(opt.eps + (1 - opt.eps) * density**3)
            value, grad, _ = opt.objective_value(tensor, cell, energies, 1)
            factor = (1 - opt.eps) * 3 * np.maximum(density, 1e-12) ** 2
            return value, cov.transpose_shifts(grad.reshape(opt.shape) * factor, other, y)

        shifts = rng.normal(0.0, 0.03, (unit_set.n, 3))
        _, grad = objective(shifts)
        h = 1e-6
        for i, d in ((0, 0), (1, 2), (unit_set.n - 1, 1)):
            up, down = shifts.copy(), shifts.copy()
            up[i, d] += h
            down[i, d] -= h
            fd = (objective(up)[0] - objective(down)[0]) / (2 * h)
            assert grad[i, d] == pytest.approx(fd, rel=1e-5, abs=1e-10)
        soft = unit_set.smooth_coverage(opt.shape, shifts)
        np.testing.assert_allclose(soft.union(np.ones(unit_set.n))[0], 1.0, atol=1e-12)
        exact = unit_set.coverage(opt.shape, shifts=shifts)
        n = np.prod(opt.shape)
        assert np.abs(soft.per_unit() - exact.per_unit()).max() / n < 0.01  # of the box
        jac = soft.volume_shifts()  # the volumes of the grains as the germs move
        np.testing.assert_allclose(jac.sum(axis=0), 0.0, atol=1e-9)  # the box stays full
        for i, d in ((0, 1), (unit_set.n - 1, 2)):
            up, down = shifts.copy(), shifts.copy()
            up[i, d] += h
            down[i, d] -= h
            fd = (unit_set.smooth_coverage(opt.shape, up).per_unit()
                  - unit_set.smooth_coverage(opt.shape, down).per_unit()) / (2 * h)  # fmt: skip
            np.testing.assert_allclose(jac[:, i, d], fd, rtol=1e-5, atol=1e-6 * np.abs(fd).max())
        powers = rng.normal(0.0, 0.3, unit_set.n) * opt.spacing**2  # the weights vary too
        y_w = rng.uniform(0.2, 1.0, unit_set.n)

        def weighed(pw, y=y_w, unit_set=unit_set, opt=opt, cell=cell, shifts=shifts):
            cov = unit_set.smooth_coverage(opt.shape, shifts, powers=pw)
            density, other = cov.union(y)
            density = density.reshape(opt.shape)
            tensor, energies = cell.solve(opt.eps + (1 - opt.eps) * density**3)
            value, grad, _ = opt.objective_value(tensor, cell, energies, 1)
            factor = (1 - opt.eps) * 3 * np.maximum(density, 1e-12) ** 2
            return value, cov.transpose_germs(grad.reshape(opt.shape) * factor, other, y)[:, 3]

        _, d_w = weighed(powers)
        jac_w = unit_set.smooth_coverage(opt.shape, shifts, powers=powers).volume_germs()[:, :, 3]
        np.testing.assert_allclose(jac_w.sum(axis=1), 0.0, atol=1e-9)  # all weights alike
        step = 1e-7 * opt.spacing**2
        for i in (0, unit_set.n - 1):
            up, down = powers.copy(), powers.copy()
            up[i] += step
            down[i] -= step
            fd = (weighed(up)[0] - weighed(down)[0]) / (2 * step)
            assert d_w[i] == pytest.approx(fd, rel=1e-5, abs=1e-10)
            v_up = unit_set.smooth_coverage(opt.shape, shifts, powers=up).per_unit()
            v_down = unit_set.smooth_coverage(opt.shape, shifts, powers=down).per_unit()
            fd = (v_up - v_down) / (2 * step)
            np.testing.assert_allclose(jac_w[:, i], fd, rtol=1e-5, atol=1e-6 * np.abs(fd).max())
        bounded = UnitOptimization(micro, (12, 12, 12), 0.5, motion=True, size_limit=1.3,
                                   initial="uniform")  # fmt: skip
        assert bounded._germ_spacing(None)[0] == 0.0  # the start as it is
        first = [np.flatnonzero(unit_set.unit_of_cell == u)[0] for u in (0, 1)]
        gap = unit_set.germs[first[0]] - unit_set.germs[first[1]]
        far = rng.normal(0.0, 0.01, (unit_set.n, 3))
        far[1] = gap - np.round(gap) + [0.01, 0.0, 0.0]  # a germ of grain 1 onto grain 0's
        value, grad = bounded._germ_spacing(far)
        assert value > 0
        for i, d in ((0, 0), (unit_set.n - 1, 2)):
            up, down = far.copy(), far.copy()
            up[i, d] += h
            down[i, d] -= h
            fd = (bounded._germ_spacing(up)[0] - bounded._germ_spacing(down)[0]) / (2 * h)
            assert grad[i, d] == pytest.approx(fd, rel=1e-5, abs=1e-8)


def test_grains_move():
    """Grains that move by their germs gather into a conductor along x far better than
    any choice of them in place; the design is the tessellation of the germs moved, its
    grains of phase 1 those kept. Their volumes change as the germs move, or stay within a
    factor of their start (``size_limit``) at little cost."""
    micro = _grains(cells=40)
    rng = np.random.default_rng(1)
    mosaic = Tessellation(BOX, micro.germs, cell_phases=rng.random(40) < 0.35)
    common = {"objective": "target_conductivity", "target": [1.0, None, None],
              "iterations": 60}  # fmt: skip
    still = UnitOptimization(mosaic, (20, 20, 20), 0.35, **common).run(np.random.default_rng(0))
    moving = UnitOptimization(mosaic, (20, 20, 20), 0.35, motion=True, **common)
    design = moving.run(np.random.default_rng(0))
    k_still, k_moving = still.properties(), design.properties()
    assert k_moving["conductivity_x"] > 1.3 * k_still["conductivity_x"]
    assert k_moving["conductivity_x"] > 10 * k_moving["conductivity_y"]
    assert design.shifts.shape == (40, 3)
    assert np.abs(design.shifts).max() <= moving.travel + 1e-12
    assert design.history["moved"][-1] > 1.0  # voxels
    tess = design.to_microstructure()
    assert isinstance(tess, Tessellation)
    np.testing.assert_array_equal(tess.cell_phases, design.kept.astype(np.uint8))
    gap = tess.germs - (micro.germs + design.shifts)
    np.testing.assert_allclose(np.mod(gap + 0.5, 1.0), 0.5, atol=1e-9)
    assert np.all((tess.germs >= 0.0) & (tess.germs < 1.0))
    fraction = np.mean(tess.voxelize(shape=(20, 20, 20), supersampling=2).data)
    assert fraction == pytest.approx(design.volume_fraction, abs=0.02)
    assert design.settings["motion"] and design.settings["units"] == "grains"
    assert design.history["resized"][-1] > 1.5  # some grain grew or shrank by half
    bounded = UnitOptimization(mosaic, (20, 20, 20), 0.35, motion=True, size_limit=1.25,
                               **common).run(np.random.default_rng(0))  # fmt: skip
    assert bounded.history["resized"][-1] <= 1.25 * 1.01
    assert bounded.properties()["conductivity_x"] > 1.3 * k_still["conductivity_x"]
    start = np.bincount(mosaic.labels(shape=(40, 40, 40)).data.ravel(), minlength=40)
    end = np.bincount(bounded.to_microstructure().labels(shape=(40, 40, 40)).data.ravel(),
                      minlength=40)  # fmt: skip
    assert np.abs(np.log(end / start)).max() < np.log(1.4)  # the exact cells, near the bound
    assert bounded.settings["size_limit"] == 1.25


def test_grains_weigh():
    """Grains whose Laguerre weights vary, their germs where they are: a conductor along x
    far better than any choice of them in place, within bounds of their sizes; the design is
    a Laguerre tessellation of weights none negative, whose cells are those optimized."""
    micro = _grains(cells=40)
    rng = np.random.default_rng(1)
    mosaic = Tessellation(BOX, micro.germs, cell_phases=rng.random(40) < 0.35)
    common = {"objective": "target_conductivity", "target": [1.0, None, None],
              "iterations": 60}  # fmt: skip
    still = UnitOptimization(mosaic, (20, 20, 20), 0.35, **common).run(np.random.default_rng(0))
    opt = UnitOptimization(mosaic, (20, 20, 20), 0.35, weights=True, size_limit=4.0, **common)
    design = opt.run(np.random.default_rng(0))
    assert design.properties()["conductivity_x"] > 1.3 * still.properties()["conductivity_x"]
    assert design.shifts is None and design.powers.shape == (40,)
    assert np.abs(design.powers).max() <= opt.weight_range + 1e-12
    assert design.history["reweighted"][-1] > 0.5  # voxels
    assert design.history["resized"][-1] <= 4.0 * 1.01
    tess = design.to_microstructure()
    assert isinstance(tess, Tessellation) and tess.weights.min() == 0.0
    np.testing.assert_allclose(tess.germs, micro.germs)  # the germs where they were
    exact = opt.units.coverage((20, 20, 20), powers=design.powers).per_unit()
    labels = np.bincount(tess.labels(shape=(20, 20, 20)).data.ravel(), minlength=40)
    assert np.abs(exact - labels).max() <= 0.05 * exact.max()  # the same cells
    assert design.settings["weights"] and design.settings["weight_limit"] == 1.0


def test_grains_of_seeds():
    """Grains of seeds (several cells a grain): their coverage counts the cells of each
    grain, and their design keeps the phases of its grains and moves their seeds too."""
    micro = mg.model_from_config(
        {"type": "seeded_laguerre", "diameter": 0.4, "aspect_ratio": 2.5}
    ).generate(BOX, 1)
    units = UnitSet(micro)
    assert units.n == micro.n_grains < micro.n_cells
    cov = units.coverage((16, 16, 16), supersampling=2)
    grains = micro.labels(shape=(32, 32, 32)).data  # those of the grains
    volume = np.bincount(grains.ravel(), minlength=micro.n_grains) / grains.size
    np.testing.assert_allclose(cov.per_unit() / 16**3, volume, atol=1e-12)
    kept = np.arange(units.n) % 2 == 0
    shifts = np.zeros((units.n, 3))
    shifts[:, 0] = 0.05
    design = units.realize(kept, shifts=shifts)
    np.testing.assert_array_equal(design.grain_phases, kept.astype(np.uint8))
    seeds, moved = micro.seeds["centres"], design.seeds["centres"]
    np.testing.assert_allclose(np.mod(moved - seeds - [0.05, 0, 0] + 0.5, 1.0), 0.5, atol=1e-9)


def test_motion_settings():
    UnitOptimization(_grains(), (16, 16, 16), motion=True, initial="uniform")  # by their germs
    UnitOptimization(_grains(), (16, 16, 16), weights=True, size_limit=2.0, initial="uniform")
    with pytest.raises(ValueError, match="weights: those of grains"):
        UnitOptimization(_cox(), (20, 20, 20), weights=True)
    with pytest.raises(ValueError, match="weight_limit"):
        UnitOptimization(_grains(), (16, 16, 16), weights=True, weight_limit=0.0,
                         initial="uniform")  # fmt: skip
    for kwargs, match in (
        ({"size_limit": 1.5}, "size_limit: for grains that move"),  # in place
        ({"motion": True, "size_limit": 1.0}, "size_limit: above 1"),
    ):
        with pytest.raises(ValueError, match=match):
            UnitOptimization(_grains(), (16, 16, 16), initial="uniform", **kwargs)
    with pytest.raises(ValueError, match="size_limit: for grains"):
        UnitOptimization(_cox(), (20, 20, 20), motion=True, size_limit=1.5)
    with pytest.raises(ValueError, match="grains move by their germs"):
        UnitOptimization(_grains(), (16, 16, 16), motion=True, turn=True)
    with pytest.raises(ValueError, match="hard_core: for particles"):
        UnitOptimization(_grains(), (16, 16, 16), motion=True, hard_core=0.9)
    with pytest.raises(ValueError, match="lone spheres"):
        UnitOptimization(_cox(), (20, 20, 20), turn=True)
    with pytest.raises(ValueError, match="turn_limit"):
        UnitOptimization(_fibres(), (20, 20, 20), turn=True, turn_limit=200.0)
    micro = _cox()
    with pytest.raises(ValueError, match="hard_core: for particles"):
        UnitOptimization(micro, (20, 20, 20), hard_core=0.9)  # without motion
    with pytest.raises(ValueError, match="hard_core: for particles"):
        UnitOptimization(_fibres(), (20, 20, 20), motion=True, hard_core=0.9)
    with pytest.raises(ValueError, match="hard_core: in"):
        UnitOptimization(micro, (20, 20, 20), motion=True, hard_core=1.5)
    with pytest.raises(ValueError, match="travel"):
        UnitOptimization(micro, (20, 20, 20), motion=True, travel=0.8)


# -- binary presences (TOBS) ---------------------------------------------------------------


def test_coverage_with_and_without_a_unit():
    """The coverage of every voxel with and without each unit, the others as they are: what
    the union of the presences flipped gives (exactly, one unit at a time), their difference
    the derivative of the coverage, which a unit absent keeps (particles, grains)."""
    rng = np.random.default_rng(5)
    particles = PrimitiveUnion(BOX, spheres=Spheres(rng.random((10, 3)), np.full(10, 0.2)))
    for units in (particles, _grains(cells=12)):
        cov = UnitSet(units).coverage((10, 10, 10), supersampling=2)
        y = (rng.random(cov.n_units) < 0.5).astype(float)
        without, with_unit = cov.flip(y)
        for i in range(cov.n_units):
            mine, rows = cov.cols == i, cov.rows[cov.cols == i]
            up, down = y.copy(), y.copy()
            up[i], down[i] = 1.0, 0.0
            np.testing.assert_allclose(with_unit[mine], cov.union(up)[0][rows], atol=1e-12)
            np.testing.assert_allclose(without[mine], cov.union(down)[0][rows], atol=1e-12)
        _, other = cov.union(y)
        np.testing.assert_allclose(with_unit - without, cov.values * other, atol=1e-12)
        assert np.all(with_unit[y[cov.cols] == 0] >= without[y[cov.cols] == 0])


def test_binary_units_against_relaxed_ones(monkeypatch):
    """TOBS on the presences of 26 Boolean spheres for the largest conductivity along x, at
    the volume of the design of MMA in place: the presences 0 or 1 at every iteration, two
    of them flipping at most, the volume of the units kept within that bound, and a
    conductivity within 5 % of MMA's (above it here: a choice among whole units has local
    optima, which each method meets in its own way)."""
    import morphogen.optimization.tobs as tobs

    micro = mg.model_from_config(
        {"type": "boolean_spheres", "radius": 0.15, "volume_fraction": 0.4}
    ).generate(BOX, 3)
    common = {"objective": "target_conductivity", "target": [1.0, None, None]}
    with pytest.warns(UserWarning, match="only lowers them"):
        relaxed = UnitOptimization(micro, (20, 20, 20), 0.25, **common)
    mma = relaxed.run(np.random.default_rng(0))
    steps, step = [], tobs.binary_step

    def recorded(x, *args, **kwargs):
        steps.append(np.array(x))
        return step(x, *args, **kwargs)

    monkeypatch.setattr(tobs, "binary_step", recorded)
    with pytest.warns(UserWarning, match="only lowers them"):
        binary = UnitOptimization(micro, (20, 20, 20), mma.volume_fraction, method="tobs", **common)
    design = binary.run(np.random.default_rng(0))
    assert len(steps) >= 5 and all(set(np.unique(y)) <= {0.0, 1.0} for y in steps)
    assert np.array_equal(design.design, design.kept.astype(float))
    assert design.volume_fraction <= mma.volume_fraction + 1e-12
    flips = np.add(design.history["added"], design.history["removed"])
    assert flips.max() <= 2 and design.history["kept"][0] == len(micro.spheres)
    k_tobs, k_mma = design.binary_tensor[0, 0], mma.binary_tensor[0, 0]
    assert k_tobs > 0.95 * k_mma
    assert design.settings["method"] == "tobs" and "projection" not in design.settings
    assert design.settings["filter_radius"] == pytest.approx(3.0)  # the radius of the spheres
    assert design.settings["flip_limit"] == 0.05
    kept = design.to_microstructure()
    np.testing.assert_array_equal(kept.spheres.centers, micro.spheres.centers[design.kept])


def test_binary_unit_settings(tmp_path):
    """TOBS takes the presences alone: units that move, turn or weigh are refused under it;
    ``method: tobs`` in a configuration of units."""
    micro = _cox()
    for key in ("motion", "turn"):
        with pytest.raises(ValueError, match="method tobs"):
            UnitOptimization(_fibres(), (20, 20, 20), method="tobs", **{key: True})
    with pytest.raises(ValueError, match="method tobs"):
        UnitOptimization(_grains(), (16, 16, 16), 0.4, method="tobs", weights=True)
    with pytest.raises(ValueError, match="method"):
        UnitOptimization(micro, (20, 20, 20), method="beso")
    io.save_microstructure(micro, tmp_path / "cox.json")
    cfg = load_optimization_config(
        {"optimization": {"design": "units", "start": "cox.json", "grid": [20, 20, 20],
                          "objective": "conductivity", "volume_fraction": 0.3,
                          "method": "tobs", "flip_limit": 0.1, "filter_radius": 2.0}},
        base_dir=tmp_path,
    )  # fmt: skip
    opt = cfg.optimization
    assert isinstance(opt, UnitOptimization) and opt.method == "tobs"
    assert opt.flip_limit == 0.1 and opt.filter_radius == 2.0
    start = opt._binary_presence(np.random.default_rng(0))
    np.testing.assert_array_equal(start, np.ones(len(micro.spheres)))  # all its particles
    with pytest.raises(ConfigError, match="method tobs"):
        load_optimization_config(
            {"optimization": {"design": "units", "start": "cox.json", "grid": [20, 20, 20],
                              "method": "tobs", "motion": True}}, base_dir=tmp_path,
        )  # fmt: skip
