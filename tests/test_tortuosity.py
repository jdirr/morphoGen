"""The tortuosity factor of the pores of a voxel image (morphogen.homogenization.tortuosity):
the exact effective diffusivities of uniform, layered and channelled media under the
scheme and the conditions of TauFactor, closed pores, boxes for voxels, Bruggeman's
relation fitted, and the bound of the spectral radius that its multigrid takes."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from morphogen.homogenization import amg, bruggeman_fit, tortuosity_factor
from morphogen.image import VoxelImage


def test_a_uniform_medium_diffuses_freely_whatever_its_voxels():
    image = VoxelImage(np.zeros((12, 9, 7), np.uint8), spacing=(1.0, 2.0, 0.5))
    out = tortuosity_factor(image, {0: 1.0})
    for axis in (0, 1, 2):
        assert out.diffusivity[axis] == pytest.approx(1.0, rel=1e-6)
        assert out.tortuosity[axis] == pytest.approx(1.0, rel=1e-6)
        assert out.balance[axis] < 1e-3
    assert out.porosity == 1.0 and out.connected == {0: 1.0, 1: 1.0, 2: 1.0}
    assert out.anisotropy(2) == pytest.approx(1.0, rel=1e-6)


def test_layers_in_series_and_in_parallel():
    """Layers one voxel thick normal to z: the harmonic mean of their diffusivities along z
    (in series, exact for the harmonic means of the faces), the arithmetic mean along x and
    y (in parallel)."""
    d = np.array([1.0, 0.2, 0.5, 0.05, 1.0, 0.3])
    data = np.broadcast_to(np.arange(6, dtype=np.uint8), (8, 7, 6)).copy()
    out = tortuosity_factor(VoxelImage(data), dict(enumerate(d)), tol=1e-8)
    assert out.diffusivity[2] == pytest.approx(len(d) / np.sum(1.0 / d), rel=1e-6)
    assert out.diffusivity[0] == pytest.approx(d.mean(), rel=1e-6)
    assert out.diffusivity[1] == pytest.approx(d.mean(), rel=1e-6)
    assert out.macmullin[2] == pytest.approx(np.sum(1.0 / d) / len(d), rel=1e-6)


def test_straight_channels_and_closed_pores():
    """Square channels along z through an impermeable matrix: a tortuosity factor of 1
    along them, no path across; a closed pore adds to the porosity, not to the flux, and the
    tortuosity factor grows by as much."""
    data = np.ones((12, 12, 10), np.uint8)
    data[2:4, 2:4, :] = 0
    data[7:10, 6:9, :] = 0
    out = tortuosity_factor(VoxelImage(data), {0: 1.0})
    eps = float(np.mean(data == 0))
    assert out.porosity == pytest.approx(eps)
    assert out.diffusivity[2] == pytest.approx(eps, rel=1e-6)
    assert out.tortuosity[2] == pytest.approx(1.0, rel=1e-6)
    assert out.diffusivity[0] == 0.0 and out.tortuosity[0] == np.inf
    assert out.connected == {0: 0.0, 1: 0.0, 2: pytest.approx(eps)}
    closed = data.copy()
    closed[5:6, 10:12, 4:6] = 0  # a pore joined to no face of z
    closed[5, 0:2, 0:3] = 0  # a dead end that meets the first face of z only
    only_z = tortuosity_factor(VoxelImage(closed), {0: 1.0}, axes=(2,))
    assert only_z.diffusivity[2] == pytest.approx(eps, rel=1e-6)
    assert only_z.porosity == pytest.approx(float(np.mean(closed == 0)))
    assert only_z.connected[2] == pytest.approx(eps)
    given = tortuosity_factor(VoxelImage(closed), {0: 1.0}, axes=(2,), porosity=0.5)
    assert given.tortuosity[2] == pytest.approx(0.5 / eps, rel=1e-6)


def test_a_maze_against_the_same_maze_turned():
    """A random maze of three phases, two of them conducting: the factor along an axis is
    that of the same maze turned to put that axis along another, and the fluxes in and out
    balance; the phase of lower diffusivity lowers the effective one."""
    rng = np.random.default_rng(4)
    data = rng.choice([0, 1, 2], size=(14, 11, 9), p=[0.55, 0.3, 0.15]).astype(np.uint8)
    phases = {0: 1.0, 2: 0.1}
    out = tortuosity_factor(VoxelImage(data), phases, tol=1e-8)
    turned = tortuosity_factor(VoxelImage(data.transpose(2, 0, 1).copy()), phases, tol=1e-8)
    assert turned.diffusivity[0] == pytest.approx(out.diffusivity[2], rel=1e-6)
    assert turned.diffusivity[1] == pytest.approx(out.diffusivity[0], rel=1e-6)
    assert all(b < 1e-5 for b in out.balance.values())
    blocked = tortuosity_factor(VoxelImage(data), {0: 1.0}, tol=1e-8)
    assert all(blocked.diffusivity[a] < out.diffusivity[a] for a in (0, 1, 2))
    assert out.bruggeman(2) == pytest.approx(np.log(out.diffusivity[2]) / np.log(out.porosity))


def test_wrong_arguments():
    image = VoxelImage(np.zeros((4, 4, 4), np.uint8))
    with pytest.raises(ValueError, match="axes"):
        tortuosity_factor(image, {0: 1.0}, axes=(0, 0))
    with pytest.raises(ValueError, match="negative"):
        tortuosity_factor(image, {0: -1.0})
    with pytest.raises(ValueError, match="porosity"):
        tortuosity_factor(image, {0: 1.0}, porosity=1.5)
    none = tortuosity_factor(image, {1: 1.0})  # nothing conducts
    assert none.connected == none.diffusivity == {0: 0.0, 1: 0.0, 2: 0.0}


def test_bruggeman_fit():
    eps = np.array([0.3, 0.4, 0.5, 0.6])
    fit = bruggeman_fit(eps, 1.3 * eps ** (1.0 - 2.2))
    assert fit["gamma"] == pytest.approx(1.3) and fit["alpha"] == pytest.approx(2.2)
    assert fit["rms"] < 1e-12
    alone = bruggeman_fit(eps, eps**-0.5, prefactor=False)
    assert alone["gamma"] == 1.0 and alone["alpha"] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        bruggeman_fit([0.4], [2.0])
    with pytest.raises(ValueError):
        bruggeman_fit([0.4, 1.2], [2.0, 1.0])


def test_the_bound_of_the_spectral_radius():
    """Gershgorin's bound is 2 for a conduction on voxels, above the radius; the hierarchy
    built with it preconditions as well, and a radius of no kind is refused."""
    n = 20
    one = sp.diags([-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    eye = sp.identity(n)
    laplacian = (sp.kron(sp.kron(one, eye), eye) + sp.kron(sp.kron(eye, one), eye)
                 + sp.kron(sp.kron(eye, eye), one)).tocsr()  # fmt: skip
    inv = 1.0 / laplacian.diagonal()
    bound = amg._gershgorin(laplacian, inv)
    assert bound == pytest.approx(2.0)
    assert amg._spectral_radius(laplacian, inv) < bound
    b = np.random.default_rng(0).normal(size=laplacian.shape[0])
    for radius in amg.RADII:
        cycle = amg.SmoothedAggregation(laplacian, radius=radius)
        x = np.zeros_like(b)
        for _ in range(30):
            x += cycle(b - laplacian @ x)
        assert np.linalg.norm(b - laplacian @ x) < 1e-6 * np.linalg.norm(b), radius
    with pytest.raises(ValueError, match="radius"):
        amg.SmoothedAggregation(laplacian, radius="guess")
