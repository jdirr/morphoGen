"""The fixed point of a homogeneous reference medium along loading paths (the scheme
``"fixed_point"`` of the solvers of the paths, accelerated by Anderson): the exact
responses of a homogeneous element and of a laminate, the paths of Newton's method on
voxels and on meshes in small and finite strains, and the counts of the work of a path."""

import dataclasses

import numpy as np
import pytest

import morphogen as mg
from helpers import box_mesh, laminate_path
from morphogen.cli.catalog import read_templates
from morphogen.homogenization import (
    CrystalPlasticity,
    Material,
    NonlinearFEProblem,
    NonlinearFFTProblem,
    Plasticity,
    simulate_point,
)
from morphogen.homogenization import nonlinear as nl

E, NU = 200e3, 0.3


def _composite(n=8, seed=1):
    rng = np.random.default_rng(seed)
    data = (rng.random((n, n, n)) < 0.3).astype(np.uint8)
    return mg.VoxelImage(data, 1.0 / n, periodic=True)


SOFT = Material(young=70e3, poisson=0.3, plasticity=Plasticity(100.0, hardening=2000.0))
HARD = Material(young=350e3, poisson=0.25)
PULL = {"times": [0, 1.0], "increments": 6, "strain": {"11": [0, 0.01]},
        "stress": {"22": [0, 0], "33": [0, 0]}}  # fmt: skip


def test_a_homogeneous_element_follows_its_material_point():
    """A homogeneous element along a cyclic path that mixes strains, a shear stress and a
    change of temperature: the material point, whatever the scheme."""
    m = Material(young=E, poisson=NU, expansion=1e-5, plasticity=Plasticity(
        300.0, isotropic=[(200.0, 30.0)], kinematic=[(5e4, 300.0)], viscosity=150.0,
        exponent=6.0))  # fmt: skip
    path = {"times": [0, 10, 20, 30], "increments": [8, 8, 8],
            "strain": {"11": [0.01, -0.01, 0.0]}, "stress": {"12": [40, -40, 0]},
            "temperature": [50, 50, 0]}  # fmt: skip
    ref = simulate_point(m, path)
    mesh = box_mesh((2, 2, 2), perturb=0.2)
    for bc in ("periodic", "kubc"):
        res = NonlinearFEProblem(mesh, {0: m}, bc, scheme="fixed_point").run(path)
        assert np.allclose(res.stress, ref.stress, rtol=0, atol=2e-6 * np.abs(ref.stress).max())
        assert res.plastic[-1] == pytest.approx(ref.plastic[-1], rel=1e-6)
        assert res.info["scheme"] == "fixed_point" and res.info["acceleration"] == 5
        assert res.info["linearizations"] == 1  # the reference, once for the path


def test_a_plastic_laminate():
    """A laminate of an elasto-viscoplastic and an elastic layer along a cyclic path: the
    exact laminate response, with the reference medium for every step."""
    soft = Material(young=70e3, poisson=0.33, plasticity=Plasticity(
        100.0, isotropic=[(80.0, 20.0)], kinematic=[(2e4, 200.0)], viscosity=50.0,
        exponent=5.0))  # fmt: skip
    hard = Material(young=E, poisson=NU, expansion=12e-6)
    path = {"times": [0, 1, 2, 3], "increments": [6, 6, 6],
            "strain": {"11": [0.006, -0.004, 0.003]}, "stress": {"12": [20, -20, 0]},
            "temperature": [30, 30, 0]}  # fmt: skip
    strain, stress = laminate_path([soft, hard], [0.5, 0.5], path)
    mesh = box_mesh((2, 2, 4), upper=(1.0, 1.0, 1.0), phase=lambda c: (c[:, 2] > 0.5).astype(int))
    res = NonlinearFEProblem(mesh, {0: soft, 1: hard}, scheme="fixed_point").run(path)
    assert np.allclose(res.stress, stress, rtol=0, atol=2e-6 * np.abs(stress).max())
    assert np.allclose(res.strain, strain, rtol=0, atol=1e-8)


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_the_paths_of_newton_on_voxels(kinematics):
    """A composite of plastic voxels and stiffer elastic inclusions pulled with free
    lateral stresses: the fixed point reaches the stresses of Newton's method within its
    tolerance, through the Fourier inverse of the reference (no linearization, no Krylov
    iteration), in fewer iterations with the acceleration than without."""
    image = _composite()
    mats = {0: SOFT, 1: HARD}
    newton = NonlinearFFTProblem(image, mats, kinematics=kinematics).run(PULL)
    runs = {}
    for depth in (0, 5):
        problem = NonlinearFFTProblem(image, mats, kinematics=kinematics, scheme="fixed_point",
                                      acceleration=depth)  # fmt: skip
        runs[depth] = problem.run(PULL)
        scale = np.abs(newton.stress).max()
        assert np.abs(runs[depth].stress - newton.stress).max() < 1e-5 * scale
        assert np.allclose(runs[depth].plastic, newton.plastic, rtol=1e-4, atol=1e-9)
        info = runs[depth].info
        assert info["linearizations"] == 0 and info["linear_iterations"] == 0
    assert runs[5].iterations.sum() < 0.6 * runs[0].iterations.sum()
    assert runs[5].info["anderson_extrapolations"] > 0
    assert runs[0].info["anderson_extrapolations"] == 0


def test_the_paths_of_newton_on_a_mesh():
    """The same composite on a mesh, the reference factorized once: the stresses of
    Newton's method, with crystals too (the reference from their elastic constants)."""
    rng = np.random.default_rng(4)
    mesh = box_mesh((4, 4, 4), phase=lambda c: (rng.random(len(c)) < 0.3).astype(int),
                    perturb=0.1)  # fmt: skip
    mats = {0: SOFT, 1: HARD}
    newton = NonlinearFEProblem(mesh, mats, solver="direct").run(PULL)
    fixed = NonlinearFEProblem(mesh, mats, solver="direct", scheme="fixed_point").run(PULL)
    assert np.abs(fixed.stress - newton.stress).max() < 1e-5 * np.abs(newton.stress).max()
    assert fixed.info["linearizations"] == 1
    assert newton.info["linearizations"] == int(newton.iterations.sum())
    crystal = dataclasses.replace(
        Material.cubic(168e3, 121e3, 75e3),
        crystal_plasticity=CrystalPlasticity.from_config({"tau0": 100.0, "K": 5.0, "n": 20.0}),
    )
    path = {"times": [0, 1.0], "increments": 4, "strain": {"11": [0, 0.004]}}
    ref = NonlinearFEProblem(mesh, {0: crystal, 1: HARD}).run(path)
    out = NonlinearFEProblem(mesh, {0: crystal, 1: HARD}, scheme="fixed_point").run(path)
    assert np.abs(out.stress - ref.stress).max() < 1e-5 * np.abs(ref.stress).max()


def test_the_work_of_a_path_is_counted():
    """Newton's paths count their integrations of the points, linearizations and linear
    solves, and the time of the first and of the others."""
    res = NonlinearFFTProblem(_composite(6), {0: SOFT, 1: HARD}).run(PULL)
    info = res.info
    assert info["scheme"] == "newton" and "acceleration" not in info
    assert info["linearizations"] == int(res.iterations.sum())
    assert info["evaluations"] >= info["linearizations"] + len(res.iterations)
    assert info["linear_solves"] >= info["linearizations"]
    assert info["local_s"] > 0 and info["linear_s"] > 0
    row = res.row()  # the summary record: flat values
    assert all(not isinstance(v, dict | list) for v in row.values())


def test_the_options_of_the_schemes():
    image = _composite(4)
    with pytest.raises(ValueError, match="scheme"):
        NonlinearFFTProblem(image, {0: SOFT, 1: HARD}, scheme="latin")
    with pytest.raises(ValueError, match="acceleration"):
        NonlinearFFTProblem(image, {0: SOFT, 1: HARD}, scheme="fixed_point", acceleration=-1)
    assert nl.SCHEMES == ("newton", "fixed_point")
    # a problem whose own state follows the solution (the phase field in finite strains)
    # stays with Newton's method
    problem = NonlinearFFTProblem(image, {0: SOFT, 1: HARD}, scheme="fixed_point")
    problem._settle = lambda state: False
    with pytest.raises(ValueError, match="phase field"):
        problem.run(PULL)


def test_the_scheme_in_homogenize_and_configurations():
    """``homogenize`` hands the scheme to the solvers of the paths; the configurations take
    it in ``nonlinear``, with the depth of the acceleration; the solvers that have no such
    scheme refuse it."""
    import yaml

    from morphogen.config import ConfigError, load_config
    from morphogen.homogenization import homogenize

    image = _composite(6)
    options = {"scheme": "fixed_point", "acceleration": 3}
    out = homogenize(image, {0: SOFT, 1: HARD}, properties=[], paths={"pull": PULL},
                     nonlinear=options)  # fmt: skip
    res = out["pull.periodic"]
    assert res.info["scheme"] == "fixed_point" and res.info["acceleration"] == 3
    with pytest.raises(ValueError, match="scheme"):
        homogenize(image, {0: SOFT, 1: HARD}, properties=[], paths={"pull": PULL},
                   fracture={"toughness": 1.0, "length": 0.3},
                   nonlinear={"scheme": "fixed_point"})  # fmt: skip
    cfg = yaml.safe_load(read_templates()["homogenization_crystal_plasticity_fft"])
    cfg["homogenization"]["nonlinear"].update(scheme="fixed_point", acceleration=2)
    options = load_config(cfg).homogenization.options()["nonlinear"]
    assert options["scheme"] == "fixed_point" and options["acceleration"] == 2
    for key, value in (("scheme", "latin"), ("acceleration", -1), ("acceleration", 1.5)):
        bad = yaml.safe_load(read_templates()["homogenization_crystal_plasticity_fft"])
        bad["homogenization"]["nonlinear"][key] = value
        with pytest.raises(ConfigError, match=key):
            load_config(bad)
