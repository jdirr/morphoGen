"""Solid shells (morphogen.shells.solid_shells, theory note §517): uniform strains reproduced
on distorted meshes, rigid motions without stress, forces and stiffness that are the
derivatives of the energy, the cantilever in large rotations of Sze, Liu & Lo (2004), the
bending of a thin nearly incompressible plate, and the viscous part."""

import math

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.shells.solid_shells import INTERNAL, SolidShells, admissible, newton


def rubber(young=1.0, poisson=0.3) -> Material:
    return Material(young=young, poisson=poisson, hyperelasticity={"model": "neo_hookean"})


def plate(nx, ny, length, width, thickness, distort=0.0, seed=0):
    """A flat wall normal to z, its inner nodes moved in its plane."""
    x, y = np.linspace(0, length, nx + 1), np.linspace(0, width, ny + 1)
    grid = np.array([(a, b) for b in y for a in x])
    inner = (grid[:, 0] > 0) & (grid[:, 0] < length) & (grid[:, 1] > 0) & (grid[:, 1] < width)
    move = np.random.default_rng(seed).uniform(-1, 1, grid.shape) * [length / nx, width / ny]
    grid = grid + distort * move * inner[:, None]
    nodes = np.vstack([np.c_[grid, np.full(len(grid), s * thickness / 2)] for s in (-1, 1)])
    at = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    face = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 4)
    return nodes, np.hstack([face, face + len(grid)])


def rotation(seed=3):
    q = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
    return q * np.sign(np.linalg.det(q))


def test_uniform_strains_on_a_distorted_wall():
    nodes, elements = plate(4, 3, 1.0, 1.0, 0.05, distort=0.25)
    shells = SolidShells(nodes @ rotation(1).T, elements, rubber())
    x, q = shells.rest()
    assert q.shape == (12, INTERNAL)
    assert shells.volumes.sum() == pytest.approx(0.05)
    f = np.eye(3) + np.array([[0.2, 0.3, 0.0], [-0.1, 0.1, 0.05], [0.1, 0.0, -0.1]])
    moved = x @ f.T
    green = 0.5 * (f.T @ f - np.eye(3))
    voigt = [green[0, 0], green[1, 1], green[2, 2],
             2 * green[1, 2], 2 * green[2, 0], 2 * green[0, 1]]  # fmt: skip
    strains = shells.strains(moved, q)
    np.testing.assert_allclose(strains, np.broadcast_to(voigt, strains.shape), atol=1e-13)
    # in equilibrium inside, with nothing to change in the enhanced parameters
    state = shells.evaluate(moved, q)
    inside = np.ones(len(nodes), dtype=bool)
    inside[np.unique(elements)] = [not (min(a, b) < 1e-9 or max(a, b) > 1 - 1e-9)
                                   for a, b in nodes[:, :2]]  # fmt: skip
    scale = np.abs(state.forces).max()
    total = state.residual.reshape(-1, 3)
    half = len(nodes) // 2  # the two faces of the wall carry the traction across it
    assert np.abs((total[:half] + total[half:])[inside[:half]]).max() < 1e-12 * scale
    assert shells.advance(np.zeros(x.size))[0] == pytest.approx(0.0, abs=1e-12)


def test_rigid_motion_and_derivatives():
    nodes, elements = plate(3, 2, 1.0, 0.7, 0.06, distort=0.2)
    shells = SolidShells(nodes, elements, rubber(2.0, 0.45))
    x, q = shells.rest()
    turned = x @ rotation().T + [3.0, -1.0, 2.0]
    state = shells.evaluate(turned, q)
    assert state.energy < 1e-15 and np.abs(state.forces).max() < 1e-12
    rng = np.random.default_rng(0)
    x = turned + 0.001 * rng.normal(size=x.shape)
    q = 2e-5 * rng.normal(size=q.shape)
    since = shells.strains(turned, 0.5 * q)
    v, h = rng.normal(size=x.shape), 1e-6

    def value(s, **more):
        state = shells.evaluate(x + s * v, q, **more)
        return state.energy + state.viscous

    for more in ({}, {"damping": 0.3, "since": since}):
        state = shells.evaluate(x, q, **more)
        slope = (value(h, **more) - value(-h, **more)) / (2 * h)
        assert slope == pytest.approx(state.forces @ v.ravel(), rel=1e-6)
        assert abs(state.stiffness - state.stiffness.T).max() < 1e-12
    assert shells.energy(x, q) == pytest.approx(state.energy)
    # the condensed stiffness: the change of the residual once the parameters have followed
    for _ in range(30):
        dq, _ = shells.advance(np.zeros(x.size))
        q = q + dq
        state = shells.evaluate(x, q)
    assert np.abs(state.residual - state.forces).max() < 1e-12
    expected = state.stiffness @ v.ravel()
    found = []
    for s in (-h, h):
        y, p = x + s * v, q.copy()
        for _ in range(12):
            moved = shells.evaluate(y, p)
            p = p + shells.advance(np.zeros(x.size))[0]
        found.append(moved.residual)
    np.testing.assert_allclose((found[1] - found[0]) / (2 * h), expected,
                               atol=1e-5 * np.abs(expected).max())  # fmt: skip


def test_viscous_energy_of_a_step():
    nodes, elements = plate(2, 2, 1.0, 1.0, 0.1)
    shells = SolidShells(nodes, elements, rubber(1.0, 0.0))
    x, q = shells.rest()
    state = shells.evaluate(x * [1.01, 1.0, 1.0], q, damping=5.0)
    strain = 0.5 * (1.01**2 - 1.0)
    assert state.viscous == pytest.approx(0.5 * 5.0 * strain**2 * 0.1)
    same = shells.evaluate(x * [1.01, 1.0, 1.0], q, damping=5.0, since=state.strains)
    assert same.viscous == pytest.approx(0.0, abs=1e-20)
    shells.evaluate(x, q)
    stretch = np.zeros_like(x)
    stretch[:, 0] = x[:, 0]
    assert shells.elastic_norm(stretch) == pytest.approx(0.1)  # E e^2 V


def test_cantilever_in_large_rotations():
    """The cantilever of Sze, Liu & Lo (2004): length 10, width 1, thickness 0.1, E = 1.2e6,
    no Poisson effect, an end force of 4: the tip moves by -3.286 along the beam and by 6.698
    across it."""
    nodes, elements = plate(16, 1, 10.0, 1.0, 0.1)
    shells = SolidShells(nodes, elements, rubber(1.2e6, 0.0))
    x, q = shells.rest()
    free = np.repeat(nodes[:, :1] > 0.0, 3, axis=1)
    tip = np.flatnonzero(nodes[:, 0] > 10.0 - 1e-9)
    loads = np.zeros_like(nodes)
    for share in (0.25, 0.5, 0.75, 1.0):
        loads[tip, 2] = share * 4.0 / len(tip)
        x, q, _ = newton(shells, x, q, free, loads)
    move = (x - nodes)[tip].mean(axis=0)
    assert move[0] == pytest.approx(-3.286, rel=5e-3)
    assert move[2] == pytest.approx(6.698, rel=3e-3)


def test_bending_of_a_thin_nearly_incompressible_plate():
    """A clamped strip, its sides held: the cylindrical bending of a plate of stiffness
    E t^3 / 12 (1 - nu^2) at nu = 0.475 and 1/200 of its length thick."""
    young, nu, length, thick = 1.0, 0.475, 1.0, 0.005
    nodes, elements = plate(12, 2, length, 0.2, thick, distort=0.1)
    shells = SolidShells(nodes, elements, rubber(young, nu))
    x, q = shells.rest()
    free = np.repeat(nodes[:, :1] > 0.0, 3, axis=1)
    free[:, 1] = False
    tip = nodes[:, 0] > length - 1e-9
    loads = np.zeros_like(nodes)
    d = young * thick**3 / (12 * (1 - nu**2))
    loads[tip, 2] = 3.0 * d * 0.2 * 0.02 / tip.sum()  # a deflection of 0.02
    x, _, _ = newton(shells, x, q, free, loads)
    assert (x - nodes)[tip, 2].mean() == pytest.approx(0.02, rel=0.02)


def test_what_it_refuses():
    nodes, elements = plate(2, 1, 1.0, 1.0, 0.1)
    with pytest.raises(ValueError, match="hyperelastic"):
        SolidShells(nodes, elements, Material(young=1.0, poisson=0.3))
    with pytest.raises(ValueError, match="inside out"):
        SolidShells(nodes, elements[:, [4, 5, 6, 7, 0, 1, 2, 3]], rubber())
    shells = SolidShells(nodes, elements, rubber())
    x, q = shells.rest()
    crushed = x * [1.0, 1.0, 0.0]
    assert shells.evaluate(crushed, q) is None
    assert shells.energy(crushed, q) == math.inf
    assert admissible(np.zeros((3, 6))) and not admissible(np.full((1, 6), -0.6))
    with pytest.raises(RuntimeError, match="smaller steps"):
        newton(shells, x, q, np.ones_like(x, dtype=bool), 1e3 * np.ones_like(x), iterations=3)
