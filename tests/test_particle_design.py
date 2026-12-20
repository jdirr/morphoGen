"""Designs of particles: topology optimization whose variables are the particles of a sphere
assembly, each kept or removed whole."""

import json

import numpy as np
import pytest
import yaml

import morphogen as mg
from morphogen import cli, io
from morphogen.config import ConfigError
from morphogen.models.union import PrimitiveUnion
from morphogen.optimization import (
    ParticleDesign,
    ParticleOptimization,
    PeriodicCell,
    load_optimization_config,
    particle_coverage,
)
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


def test_particle_coverage():
    """The fractions of the voxels inside each particle: their volumes, those cut by the
    sides of the box included (periodic images), and the union of the voxelization."""
    spheres = Spheres(
        np.array([[0.02, 0.5, 0.97], [0.5, 0.5, 0.5], [0.55, 0.52, 0.5], [0.3, 0.8, 0.2]]),
        np.array([0.12, 0.1, 0.08, 0.6]),  # the last one wider than the cell
    )
    cov = particle_coverage(spheres, BOX, (40, 40, 40), supersampling=4)
    volumes = cov.per_particle() / 40**3
    np.testing.assert_allclose(volumes[:3], spheres.volumes()[:3], rtol=0.01)
    assert volumes[3] <= 1.0 and cov.values.max() <= 1.0
    density, _ = cov.union(np.array([1.0, 1.0, 1.0, 0.0]))
    union = PrimitiveUnion(BOX, spheres=spheres.subset([0, 1, 2]))
    exact = union.voxelize(shape=40, supersampling=4).data.astype(float).ravel()
    assert density.mean() == pytest.approx(exact.mean(), rel=0.01)
    assert np.abs(density - exact).mean() < 2e-3  # products where two particles share voxels
    rod = Segments([[0, 0, 0]], [[1, 0, 0]], [0.1])
    with pytest.raises(ValueError, match="spheres alone"):
        particle_coverage(PrimitiveUnion(BOX, spheres=spheres, segments=rod), BOX, (8, 8, 8))


def test_particle_derivatives():
    """The derivatives of the objective with respect to the presences of the particles
    (the union and its chain rule) are those of finite differences, presences of 1
    included (voxels covered whole)."""
    rng = np.random.default_rng(3)
    spheres = Spheres(rng.random((14, 3)), np.full(14, 0.18))
    opt = ParticleOptimization(
        spheres,
        BOX,
        (12, 12, 12),
        objective="target_conductivity",
        target=[0.05, 0.02, 0.02],
        projection=0.0,
    )
    cell = PeriodicCell(opt.shape, (opt.voxel_size,) * 3, physics="thermal",
                        material=opt.material, cases=opt.cases, tol=1e-10)  # fmt: skip

    def objective(x):
        density, other = opt.coverage.union(x)
        density = density.reshape(opt.shape)
        tensor, energies = cell.solve(opt.eps + (1 - opt.eps) * density**3)
        value, grad, _ = opt.objective_value(tensor, cell, energies, 1)
        factor = (1 - opt.eps) * 3 * np.maximum(density, 1e-12) ** 2
        return value, opt.coverage.transpose(grad.reshape(opt.shape) * factor, other)

    x = rng.uniform(0.3, 0.9, 14)
    x[[0, 3]] = 1.0
    _, grad = objective(x)
    h = 1e-6
    for i in (2, 5, 9):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        fd = (objective(up)[0] - objective(down)[0]) / (2 * h)
        assert grad[i] == pytest.approx(fd, rel=1e-5)
    down = x.copy()
    down[0] -= h
    assert grad[0] == pytest.approx((objective(x)[0] - objective(down)[0]) / h, rel=1e-4)


def test_particle_design_keeps_whole_particles():
    """From a Cox model: the particles kept make a conductor along x insulated across
    (the target), and the design is a morphology of whole spheres of the start."""
    micro = _cox()
    target = [0.0488, 0.0037, 0.0037]
    opt = ParticleOptimization(
        micro, micro.domain, (20, 20, 20), objective="target_conductivity", target=target
    )
    assert opt.volume_fraction == pytest.approx(opt.full_fraction)  # no bound
    design = opt.run(np.random.default_rng(0))
    assert isinstance(design, ParticleDesign) and design.converged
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
    assert kept.metadata["optimization"]["design"] == "particles"
    # the densities are the coverage of the particles kept
    exact = kept.voxelize(shape=20, supersampling=4).data
    assert design.volume_fraction == pytest.approx(float(np.mean(exact)), rel=0.02)


def test_particle_design_settings():
    micro = _cox()
    with pytest.raises(ValueError, match="cell in space"):
        ParticleOptimization(micro, micro.domain, (20, 20, 1))
    with pytest.raises(ValueError, match="cubic voxels"):
        ParticleOptimization(micro, micro.domain, (20, 20, 10))
    with pytest.raises(ValueError, match="periodic"):
        ParticleOptimization(micro.spheres, mg.Domain(size=1.0, periodic=False), (20, 20, 20))
    for key, value in (("method", "oc"), ("symmetry", "cubic")):
        with pytest.raises(ValueError, match=key):
            ParticleOptimization(micro, micro.domain, (20, 20, 20), **{key: value})
    with pytest.raises(ValueError, match="presences"):
        ParticleOptimization(micro, micro.domain, (20, 20, 20), initial=np.ones(3))
    with pytest.raises(ValueError, match="at least two"):
        ParticleOptimization(micro.spheres.subset([0]), micro.domain, (20, 20, 20))
    with pytest.warns(UserWarning, match="median radius"):
        ParticleOptimization(micro, micro.domain, (10, 10, 10))
    # removing particles only lowers the conductivities: a target above the start is told
    with pytest.warns(UserWarning, match="only lowers them") as told:
        far = ParticleOptimization(
            micro, micro.domain, (20, 20, 20), objective="target_conductivity",
            target=[0.2, 0.01, None],
        )  # fmt: skip
    assert "x: 0.2 >" in str(told[0].message) and "y:" not in str(told[0].message)
    assert far.start_tensor[0, 0] < 0.2
    opt = ParticleOptimization(micro, micro.domain, (20, 20, 20), 0.2, initial="uniform")
    start = opt.initial_presence(np.random.default_rng(0))
    np.testing.assert_allclose(start, 0.2 / opt.full_fraction)
    settings = opt.settings()
    assert settings["design"] == "particles" and settings["particles"] == len(micro.spheres)
    assert settings["symmetry"] == "none" and "filter_radius" not in settings


def test_particle_design_from_a_configuration(tmp_path):
    """``morphogen optimize`` with a design of particles: the start is the .json of a
    morphology of spheres; the design is written as the spheres kept."""
    micro = _cox()
    io.save_microstructure(micro, tmp_path / "cox.json")
    config = {
        "optimization": {
            "design": "particles",
            "start": "cox.json",
            "grid": [20, 20, 20],
            "objective": "target_conductivity",
            "target": [0.0488, 0.0037, 0.0037],
            "iterations": 4,
        },
        "outputs": {"directory": "out", "geometry": ["json"], "image": ["npy"],
                    "check_refinement": 0},
    }  # fmt: skip
    path = tmp_path / "particles.yaml"
    path.write_text(yaml.safe_dump(config))
    cfg = load_optimization_config(path)
    assert isinstance(cfg.optimization, ParticleOptimization)
    assert cli.main(["optimize", str(path)]) == 0
    out = tmp_path / "out"
    data = json.loads((out / "optimization.json").read_text())
    assert data["settings"]["design"] == "particles" and data["iterations"] == 4
    design = io.load_microstructure(out / "cell.json")
    assert isinstance(design, PrimitiveUnion) and 0 < len(design.spheres) <= len(micro.spheres)
    assert np.load(out / "cell.npy").shape == (20, 20, 20)
    bad = [
        ({"start": None}, "starts from a morphology of spheres"),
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
    with pytest.raises(ConfigError, match="volume_fraction"):
        load_optimization_config({"optimization": {"grid": [8, 8, 8]}})
    # a start for the densities of the voxels: its fraction, unless given
    voxels = load_optimization_config(
        {"optimization": {"start": "cox.json", "grid": [16, 16, 1]}}, base_dir=tmp_path
    )
    assert voxels.optimization.volume_fraction == pytest.approx(
        float(np.mean(voxels.optimization.initial))
    )
