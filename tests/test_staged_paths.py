"""Loading paths whose components pass from strain to stress control, and back (theory
notes, §431), against exact solutions."""

import json

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.homogenization import LoadingPath, Material, simulate_point
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
from morphogen.homogenization.nonlinear import NonlinearFEProblem
from morphogen.image import VoxelImage

E, NU, SY, H = 200e3, 0.3, 250.0, 10e3
STEEL = Material(young=E, poisson=NU, plasticity=Plasticity(yield_stress=SY, hardening=H))
#: pressed to 2 %, held, released: the stress at the end of the loading is that of linear
#: hardening, and the strain left the plastic one
RELEASE = {"times": [0, 10, 20, 21], "increments": [4, 2, 2],
           "strain": {"11": [0, 0.02, 0.02, None]}}  # fmt: skip
LOADED = (SY + H * 0.02) / (1.0 + H / E)


def test_the_text_and_the_mapping_of_a_path_in_stages():
    path = LoadingPath.from_spec(RELEASE)
    assert path.staged and path == LoadingPath.parse("t=0,10,20,21 n=4,2,2 E11=0,0.02,0.02,-")
    assert [bool(path.controlled(k)[0]) for k in range(3)] == [True, True, False]
    assert path.values[-1][0] == 0.0  # free: no stress
    again = LoadingPath.from_spec(json.loads(json.dumps(path.to_dict())))
    assert again == path and hash(again) == hash(path)
    # a value held where the control changes is known from the solution only; elsewhere it
    # is that of the time before
    creep = LoadingPath.parse("t=0,1,5,9 E11=0,0.01 S11=-,-,hold,hold".replace(
        "E11=0,0.01", "E11=0,0.01,-,-"))  # fmt: skip
    assert creep.values[2][0] is None and creep.values[3][0] is None
    assert LoadingPath.from_spec(creep.to_dict()) == creep
    kept = LoadingPath.parse("t=0,1,2 E11=0,0.01,hold")
    assert not kept.staged and kept == LoadingPath.parse("t=0,1,2 E11=0,0.01,0.01")
    assert LoadingPath.parse("t=0,1,2 E11=0,0.01,hold").controls == (True,) + (False,) * 5
    assert not LoadingPath.parse("t=0,1,2 E11=0,-,-").staged
    with pytest.raises(ValueError, match="given twice"):
        LoadingPath.parse("t=0,1,2 E11=0,0.01,0.01 S11=0,-,5")
    with pytest.raises(ValueError, match="natural state"):
        LoadingPath.parse("t=0,1,2 E11=0.1,0.01,-")
    for ask in (lambda: path.strain_controlled, lambda: path.at(3.0)):
        with pytest.raises(ValueError, match=r"\['11'\] of the path pass from strain to stress"):
            ask()


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_a_point_released_and_loaded_again(kinematics):
    """An elastoplastic bar pulled, held, released to zero stress, and pulled again by its
    strain from the strain that the release has left."""
    path = LoadingPath.parse("t=0,10,20,21,30 n=8,2,2,8 E11=0,0.02,0.02,-,0.03")
    res = simulate_point(STEEL, path, kinematics=kinematics)
    at = [int(np.argmin(np.abs(res.times - t))) for t in (10, 20, 21, 30)]
    assert np.allclose(res.strain[at[:2], 0], 0.02, rtol=1e-12)
    assert abs(res.stress[at[2], 0]) < 1e-7 * LOADED
    assert res.strain[at[3], 0] == pytest.approx(0.03, rel=1e-12)
    if kinematics == "small":
        left = 0.02 - LOADED / E
        assert res.stress[at[1], 0] == pytest.approx(LOADED, rel=1e-9)
        assert res.strain[at[2], 0] == pytest.approx(left, rel=1e-9)
        assert res.plastic[at[2]] == pytest.approx(left, rel=1e-9)
        assert res.stress[at[3], 0] == pytest.approx((SY + H * 0.03) / (1 + H / E), rel=1e-9)
    else:  # the logarithmic strain and the Kirchhoff stress in their place
        kirchhoff = (SY + H * np.log(1.02)) / (1.0 + H / E)
        assert res.stress[at[1], 0] == pytest.approx(kirchhoff / 1.02, rel=1e-6)
        left = np.log(1.02) - kirchhoff / E
        assert res.log_strain[at[2], 0] == pytest.approx(left, rel=1e-6)
    assert res.driven() == 0 and res.strength() == pytest.approx(np.abs(res.stress[:, 0]).max())


def test_a_stress_reached_held():
    """The stress reached under strain control held: the creep of a linear viscoplastic
    point at the rate of its overstress."""
    fluid = Material(young=E, poisson=NU, plasticity=Plasticity(
        SY, hardening=0.0, viscosity=1e5, exponent=1.0))  # fmt: skip
    path = LoadingPath.from_spec({"times": [0, 1, 11], "increments": [200, 10],
                                  "strain": {"11": [0, 0.01, None]},
                                  "stress": {"11": [None, None, "hold"]}})  # fmt: skip
    res = simulate_point(fluid, path)
    held = res.stress[200:, 0]
    assert held[0] > SY and np.allclose(held, held[0], rtol=1e-9)
    crept = res.strain[-1, 0] - res.strain[200, 0]
    assert crept == pytest.approx(10.0 * (held[0] - SY) / 1e5, rel=1e-6)


def _laminate(path, solver, **options):
    phase = (np.arange(4) >= 2).astype(np.uint8)
    materials = {0: STEEL, 1: Material(young=70e3, poisson=NU)}
    if solver == "fft":
        image = VoxelImage(np.broadcast_to(phase, (4, 4, 4)).copy(), (0.25,) * 3)
        return NonlinearFFTProblem(image, materials).run(path)
    mesh = box_mesh((1, 1, 4), upper=(1.0, 1.0, 1.0), phase=lambda c: (c[:, 2] > 0.5).astype(int))
    return NonlinearFEProblem(mesh, materials, "periodic", **options).run(path)


@pytest.mark.parametrize("solver", ["newton", "fixed_point", "fft"])
def test_a_laminate_released(solver):
    """A periodic laminate of a hardening and of an elastic layer, pulled in its plane by
    its strain and released: the layers keep opposite stresses. The path under strains
    alone that follows the strains reached gives the same stresses, at zero at its end."""
    path = {"times": [0, 1, 2], "increments": [4, 3], "strain": {"11": [0, 0.01, None]}}
    options = {} if solver == "fft" else {"scheme": solver}
    if solver == "fixed_point":
        options["newton_tol"] = 1e-8
    res = _laminate(path, solver, **options)
    peak = np.abs(res.stress[:, 0]).max()
    assert res.strain[4, 0] == pytest.approx(0.01, rel=1e-12)
    assert np.all(np.abs(res.stress[-1]) < 1e-5 * peak)
    assert 0.0 < res.strain[-1, 0] < 0.01
    share = [res.phases[k]["stress"][-1, 0] for k in (0, 1)]
    assert share[0] < -1.0 and share[0] + share[1] == pytest.approx(0.0, abs=1e-4 * peak)
    steps = {n: [float(v) for v in res.strain[:, i]]
             for i, n in enumerate(("11", "22", "33", "23", "31", "12"))}  # fmt: skip
    driven = _laminate({"times": res.times.tolist(), "increments": 1, "strain": steps},
                       "fft" if solver == "fft" else "newton")  # fmt: skip
    assert np.allclose(driven.stress, res.stress, atol=3e-5 * peak)


def test_a_box_between_plane_faces_let_go():
    """Mixed conditions (plane faces that slide) with stresses along the normals: the free
    lateral faces of an elastic block, whose Young's modulus is that of the point, and its
    release."""
    mesh = box_mesh((2, 2, 2))
    path = {"times": [0, 1, 2], "increments": 2,
            "strain": {"11": [0, -0.01, None], "23": 0, "31": 0, "12": 0}}  # fmt: skip
    res = NonlinearFEProblem(mesh, {0: Material(young=E, poisson=NU)}, "mixed").run(path)
    assert res.stress[2, 0] == pytest.approx(-0.01 * E, rel=1e-9)
    assert np.allclose(res.strain[2, 1:3], 0.003, rtol=1e-9)
    assert np.allclose(res.strain[-1], 0.0, atol=1e-10)
    with pytest.raises(ValueError, match="the shears zero strains"):
        NonlinearFEProblem(mesh, {0: STEEL}, "mixed").run({"times": [0, 1], "strain": {"11": 1e-3}})


def test_an_empty_cell_keeps_the_strain_where_it_is_let_go():
    mesh = box_mesh((1, 1, 1))
    res = NonlinearFEProblem(mesh, {0: Material(void=True)}, "periodic").run(RELEASE)
    assert np.allclose(res.strain[[4, 6, 8], 0], 0.02) and not np.any(res.stress)
