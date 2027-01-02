"""Networks tuned by taking beams out: the exact effect of every cut against the frames
solved again, and the Poisson's ratios reached."""

import dataclasses

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization.frames import Frame, SpaceFrame
from morphogen.homogenization.network_tuning import _Network, isotropic_moduli, tune_network
from morphogen.homogenization.networks import frame_stiffness, network_frame


def _network(radius=0.05, seed=1, n=60, dimension=2):
    edge = n ** (1.0 / dimension)
    domain = mg.Domain((edge, edge, 1.0 if dimension == 2 else edge))
    model = mg.get_model("delaunay_network")(
        n_points=n, radius=radius, regularity=0.8, dimension=dimension
    )
    return network_frame(model.generate(domain, seed=seed))


def _without(frame, b):
    keep = np.arange(len(frame.beams)) != b
    change = {
        f.name: getattr(frame, f.name)[keep]
        for f in dataclasses.fields(frame)
        if f.name not in ("nodes", "lattice", "centre", "generators")
        and getattr(frame, f.name) is not None
    }
    return dataclasses.replace(frame, **change)


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_stiffness_without_each_beam_is_that_of_the_frame_solved_again(dimension):
    frame = _network(n=30, dimension=dimension)
    assert isinstance(frame, Frame if dimension == 2 else SpaceFrame)
    c, without, least = _Network(frame).state()
    np.testing.assert_allclose(c, frame_stiffness(frame).stiffness, rtol=0, atol=1e-10 * c.max())
    assert least.min() > 0.0
    for b in (0, 7, 33):
        again = frame_stiffness(_without(frame, b)).stiffness
        np.testing.assert_allclose(without[b], again, rtol=0, atol=1e-9 * c.max())


def test_a_pinned_network():
    frame = _network(n=40)
    frame.bending[:] = 0.0
    c, without, least = _Network(frame).state()
    b = int(np.argmax(least))
    again = frame_stiffness(_without(frame, b)).stiffness
    np.testing.assert_allclose(without[b], again, rtol=0, atol=1e-9 * c.max())


def test_a_few_cuts_make_a_network_auxetic():
    """Welded beams of a radius of a twentieth of their length: the ratio of 1/3 of the
    triangulation is negative below 8 % of cuts, and the frame returned has the stiffness of
    the last state."""
    frame = _network(radius=0.05, n=120)
    found = tune_network(frame, until=-0.3)
    assert found.reached and found.values[-1] <= -0.3
    assert found.values[0] == pytest.approx(0.33, abs=0.03)
    assert found.share < 0.1
    assert np.all(np.diff(found.values) < 0.0)
    again = frame_stiffness(found.frame).stiffness
    np.testing.assert_allclose(found.stiffness[-1], again, rtol=0, atol=1e-9 * again.max())
    moduli = found.moduli()
    assert moduli["poisson"][-1] == pytest.approx(found.values[-1])
    assert moduli["young"][-1] > 0.05 * moduli["young"][0]
    # the bulk modulus falls, the shear modulus far less
    assert moduli["bulk"][-1] / moduli["bulk"][0] < 0.6 * moduli["shear"][-1] / moduli["shear"][0]


def test_the_floor_and_the_beams_kept():
    frame = _network(n=60)
    first = tune_network(frame, max_share=0.05)
    kept = tune_network(frame, max_share=0.05, keep=first.cuts)
    assert not set(first.cuts) & set(kept.cuts)
    assert list(tune_network(frame, max_share=0.05, keep=[]).cuts) == list(first.cuts)
    held = tune_network(frame, floor=0.8, max_share=0.3)
    young = held.moduli()["young"]
    assert young[-1] >= 0.8 * young[0]
    assert len(held.cuts) < 0.1 * len(frame.beams)


@pytest.mark.parametrize("dimension", [2, 3])
def test_a_network_in_another_unit(dimension):
    """The lengths of a network a million times smaller: the same stiffness without each beam, the
    same cuts."""
    frame = _network(n=30, dimension=dimension)
    powers = {"nodes": 1, "lattice": 1, "axial": dimension - 1, "bending": dimension + 1,
              "torsion": 4, "polar": 2, "area": dimension - 1}  # fmt: skip
    small = dataclasses.replace(frame, **{
        k: getattr(frame, k) * 1e-6**power for k, power in powers.items()
        if getattr(frame, k, None) is not None})  # fmt: skip
    c, without, _ = _Network(small).state()
    np.testing.assert_allclose(c, _Network(frame).state()[0], rtol=0, atol=1e-9 * c.max())
    for b in (0, 7, 33):
        again = frame_stiffness(_without(small, b)).stiffness
        np.testing.assert_allclose(without[b], again, rtol=0, atol=1e-9 * c.max())
    first, found = (tune_network(f, max_share=0.1) for f in (frame, small))
    assert list(found.cuts) == list(first.cuts) and len(found.cuts) > 2
    np.testing.assert_allclose(found.values, first.values, rtol=1e-8)


def test_another_property():
    """The stiffness along the first axis lowered for the least loss along the second."""
    frame = _network(n=60)
    found = tune_network(frame, lambda c: c[:, 0, 0] / c[:, 1, 1], max_share=0.05)
    assert found.values[-1] < 0.8 * found.values[0]


def test_isotropic_moduli():
    """Plane and space, from a Young's modulus of 2 and a Poisson's ratio of 0.3."""
    e, nu = 2.0, 0.3
    plane = e / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    k, g, young, poisson = isotropic_moduli(plane)
    assert (young, poisson) == (pytest.approx(e), pytest.approx(nu))
    assert (k, g) == (pytest.approx(e / 2 / (1 - nu)), pytest.approx(e / 2 / (1 + nu)))
    lam, mu = e * nu / (1 + nu) / (1 - 2 * nu), e / 2 / (1 + nu)
    space = np.diag([2 * mu] * 3 + [mu] * 3).astype(float)
    space[:3, :3] += lam
    k, g, young, poisson = isotropic_moduli(space[None])
    assert (young[0], poisson[0]) == (pytest.approx(e), pytest.approx(nu))
    assert (k[0], g[0]) == (pytest.approx(lam + 2 * mu / 3), pytest.approx(mu))


def test_refusals():
    frame = _network(n=30)
    with pytest.raises(ValueError, match="objective"):
        tune_network(frame, "bulk")
    with pytest.raises(ValueError, match="floor"):
        tune_network(frame, floor=1.0)
