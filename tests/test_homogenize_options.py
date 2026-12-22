"""Every option given to ``homogenize`` reaches the problem that it is for, whatever the other
properties asked for with it, or a message says that it does not apply."""

from __future__ import annotations

import dataclasses
import logging
from unittest import mock

import numpy as np
import pytest

import morphogen.fracture.phasefield as phasefield
import morphogen.fracture.phasefield_finite as phasefield_finite
from helpers import box_mesh
from morphogen.homogenization import apparent
from morphogen.homogenization.apparent import homogenize
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.materials import Material
from morphogen.homogenization.paths import LoadingPath
from morphogen.image import VoxelImage

STEEL = {0: Material(young=210.0, poisson=0.3, swelling=0.1)}
OPTIONS = {"solver": "direct", "tol": 1e-10, "maxiter": 777}
#: The properties of a plate with options of their own
PLATES = {
    "plate_panel": {"panel": {"size": [3.0, 2.0]}},
    "plate_strength": {"strength": {"strengths": {0: 0.2}}},
    "plate_collapse": {"collapse": {"strengths": {0: 0.2}, "resultants": ["N11"]}},
    "plate_buckling": {"buckling": {"forces": [-1.0, 0.0, 0.0], "points": 2}},
}
STRETCH = LoadingPath(
    (0.0, 1.0), ((0,) * 6, (0.006, 0, 0, 0, 0, 0)), (True,) * 6, increments=(2,)
)  # fmt: skip


def _image(n: int = 8, low: int = 1, high: int = 6) -> VoxelImage:
    """A cube of phase 1 in a periodic cell of phase 0."""
    data = np.zeros((n, n, n), np.uint8)
    data[low:high, low:high, low:high] = 1
    return VoxelImage(data, (1.0 / n,) * 3, periodic=True)


@pytest.fixture(scope="module")
def plate():
    return box_mesh((1, 1, 1), upper=(0.3, 0.3, 0.1), order=2)


@pytest.mark.parametrize("prop", PLATES)
def test_the_options_of_a_plate_property_stay_its_own(plate, prop):
    """The problems solved after a plate property (the next boundary condition, the
    swelling) get the options of the solver, not those of the plate."""
    seen = []
    make = apparent.make_problem

    def recorded(sample, materials, physics, bc="periodic", **options):
        seen.append((bc, {k: options[k] for k in OPTIONS}))
        return make(sample, materials, physics, bc, **options)

    with mock.patch.object(apparent, "make_problem", recorded):
        found = homogenize(plate, STEEL, bcs=("periodic", "kubc"),
                           properties=("bulk_modulus", prop, "swelling"),
                           **PLATES[prop], **OPTIONS)  # fmt: skip
    assert [bc for bc, _ in seen] == ["periodic"] * 2 + ["kubc"] * 2
    assert all(options == OPTIONS for _, options in seen)
    alone = homogenize(plate, STEEL, bcs=("kubc",), properties=("bulk_modulus",), **OPTIONS)
    assert found["bulk_modulus.kubc"].value == alone["bulk_modulus.kubc"].value
    assert set(found) == {"bulk_modulus.periodic", f"{prop}.periodic", "swelling.periodic",
                          "bulk_modulus.kubc", "swelling.kubc"}  # fmt: skip


def test_the_weak_couplings_take_the_integration_of_the_elastic_problems():
    """With ``bbar``, the drained stiffness of the law of Biot is the stiffness, and the
    swelling the expansion of the same coefficients: a nearly incompressible solid does not
    lock in one of them only."""
    mesh = box_mesh((3, 3, 3), order=2)
    centres = mesh.nodes[mesh.elements[:, :4]].mean(axis=1)
    pore = np.abs(centres - 0.5).max(axis=1) < 1.0 / 6.0
    mesh = dataclasses.replace(mesh, phase=pore.astype(mesh.phase.dtype))
    gel = Material(young=1.0, poisson=0.4999, swelling=0.2, expansion=0.2)
    options = {"bcs": ("periodic", "kubc"), "solver": "direct"}
    found = homogenize(mesh, {0: gel, 1: Material(void=True)}, integration="bbar",
                       properties=("stiffness", "poroelastic", "swelling", "thermal_expansion"),
                       **options)  # fmt: skip
    locked = homogenize(mesh, {0: gel, 1: Material(void=True)}, properties=("stiffness",),
                        **options)  # fmt: skip
    for bc in options["bcs"]:
        stiffness = found[f"stiffness.{bc}"]["tensor"]
        assert np.allclose(found[f"poroelastic.{bc}"]["tensor"], stiffness, rtol=1e-8)
        assert np.allclose(found[f"swelling.{bc}"]["tensor"],
                           found[f"thermal_expansion.{bc}"]["tensor"], rtol=1e-8)  # fmt: skip
        assert locked[f"stiffness.{bc}"]["tensor"][0, 0] > 1.3 * stiffness[0, 0]


def test_the_buckling_of_a_plate_says_that_it_integrates_in_full(plate, caplog):
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        homogenize(plate, STEEL, properties=("plate_buckling",), integration="bbar",
                   buckling={"points": 2})  # fmt: skip
    assert "plate_buckling: no integration 'bbar'" in caplog.text


def _cubic(c11: float, c12: float, c44: float) -> np.ndarray:
    c = np.zeros((6, 6))
    c[:3, :3] = c12
    c[range(3), range(3)] = c11
    c[range(3, 6), range(3, 6)] = c44
    return c


def test_the_reduced_model_turns_the_crystals_of_the_grains():
    """The path of a metal around a crystal turned by 45 degrees: the reduced model follows
    the full field as closely as without orientation."""
    image = _image()
    materials = {0: Material(young=70.0, poisson=0.3, plasticity=Plasticity(yield_stress=0.2)),
                 1: Material(stiffness=_cubic(168.0, 121.0, 75.0))}  # fmt: skip
    crystals = {"grains": image.data.astype(np.int64),
                "orientations": np.array([[0.0, 0.0, 0.0], [45.0, 0.0, 0.0]])}  # fmt: skip
    ends = {}
    for name, given in (("straight", {}), ("turned", crystals)):
        out = homogenize(image, materials, properties=(), paths={"t": STRETCH}, tol=1e-7,
                         ntfa={"training": {"a": STRETCH}, "modes": 2, "full_field": True},
                         nonlinear={"integration": "full"}, **given)  # fmt: skip
        ends[name] = [np.asarray(out[f"t.{of}"].stress)[-1, 0] for of in ("periodic", "ntfa")]
    full, reduced = np.array([ends["straight"], ends["turned"]]).T
    assert full[1] > 1.03 * full[0]
    assert np.allclose(reduced, full, rtol=0.03)
    with pytest.raises(ValueError, match="the grain of each element"):
        homogenize(image, materials, orientations=crystals["orientations"])
    alone = {0: STEEL[0], 1: STEEL[0]}  # (no crystal: nothing to turn)
    assert homogenize(image, alone, orientations=crystals["orientations"])


class _Reached(Exception):
    """The constructor of the phase field was called."""


@pytest.fixture
def broken(monkeypatch):
    """The options that ``homogenize`` hands to the phase field of a path."""

    def call(fracture=None, **options) -> dict:
        def record(*args, **given):
            raise _Reached(given)

        monkeypatch.setattr(phasefield, "PhaseFieldProblem", record)
        monkeypatch.setattr(phasefield_finite, "FinitePhaseFieldProblem", record)
        with pytest.raises(_Reached) as reached:
            homogenize(_image(4, 1, 2), {0: STEEL[0], 1: STEEL[0]}, properties=(),
                       paths={"t": STRETCH}, fracture={"toughness": 1e-3, "length": 0.5,
                                                       **(fracture or {})}, **options)  # fmt: skip
        return {k: v for k, v in reached.value.args[0].items() if v is not None}

    return call


def test_the_phase_field_takes_the_tolerance_or_says_what_it_does_not_take(broken, caplog):
    assert broken() == {}  # its own tolerance, 1e-7
    assert broken(tol=1e-10) == {"tol": 1e-10}
    assert broken({"tol": 1e-6}, tol=1e-10) == {"tol": 1e-6}
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        assert broken(nonlinear={"max_cuts": 9, "newton_tol": 1e-3}, maxiter=50) == {}
    assert "the phase field has no option max_cuts, maxiter, newton_tol" in caplog.text
    with pytest.raises(ValueError, match=r"unknown options.*'no_such_option'"):
        homogenize(_image(4, 1, 2), {0: STEEL[0], 1: STEEL[0]}, properties=(),
                   paths={"t": STRETCH}, nonlinear={"no_such_option": 1},
                   fracture={"toughness": 1e-3, "length": 0.5})  # fmt: skip


def test_the_options_of_the_phase_field_in_either_place(broken):
    """In ``fracture`` or in ``nonlinear``, such as the voxels broken from the start of a
    notched rubber; ``fracture`` has the last word, then ``nonlinear``."""
    notch = np.zeros((4, 1, 2), dtype=bool)
    own = {"initial": notch, "staggered_tol": 1e-6, "max_staggered": 2, "acceleration": 3}
    for kinematics in ("small", "finite"):
        given = {"kinematics": kinematics, **own}
        assert broken(nonlinear=given, tol=1e-6) == {**own, "tol": 1e-6}
        given = {"kinematics": kinematics, "tol": 1e-4, "acceleration": 1}
        assert broken({"tol": 1e-5}, nonlinear=given, tol=1e-6) == {"tol": 1e-5, "acceleration": 1}
    given = {"kinematics": "finite", "maxiter": 40}
    assert broken(nonlinear=given, maxiter=50) == {"maxiter": 40}


def test_what_the_gpu_does_not_solve_is_said(caplog):
    """The properties and the paths solved on the CPU although the GPU was asked for."""
    paths, alone = {"t": STRETCH}, ("hydraulic_permeability", "dynamic_stiffness", "hysteresis")
    asked = ("stiffness", "conductivity", "swelling")
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        apparent._warn_of_the_cpu(asked, paths, None, None)
        assert not caplog.records
        apparent._warn_of_the_cpu(asked + alone, paths, {}, {"training": {}})
    message = caplog.records[0].getMessage()
    assert f"for {', '.join(alone)}, the paths of the phase field, the paths of the" in message
