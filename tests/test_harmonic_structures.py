"""Harmonic structures: the shell fraction solved on the realization and bounded by the first
order of the boundaries, the fine grains in the shells and the coarse grains in the cores of
their own particles, the counts of the grains, the network of the shells connected around
isolated cores, the implicit functions of the two phases, and the round trip of the
geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage

import morphogen as mg

BOX = mg.Domain.cube(4.0, periodic=True)


@pytest.fixture(scope="module")
def structure():
    model = mg.models.Harmonic(particle_diameter={"type": "lognormal", "mean": 1.0, "std": 0.15},
                               shell_fraction=0.35, fine_grain_size=0.09,
                               coarse_grain_size=0.3)  # fmt: skip
    return model.generate(BOX, seed=1)


def test_the_shell_fraction(structure):
    """The shells at the fraction asked, at random points other than those that solved it;
    below the first order 2 t S_V of the measured boundaries (the inner parallel bodies of
    convex cells hold at least their volume less t times their area)."""
    assert structure.shell_fraction(100_000, seed=7) == pytest.approx(0.35, abs=0.006)
    summary = structure.summary()
    assert summary["shell_fraction"] <= summary["shell_fraction_first_order"]
    thin = mg.models.Harmonic(particle_diameter=1.0, shell_thickness=0.02,
                              fine_grain_size=0.05).generate(BOX, seed=2)  # fmt: skip
    first = thin.summary()["shell_fraction_first_order"]
    assert thin.shell_fraction() == pytest.approx(first, rel=0.05)  # thin: the first order


def test_grains_of_the_shells_and_of_the_cores(structure):
    """At random points: the label of a shell point is a fine grain, that of a core point a
    coarse grain of its own particle, nearest among its germs; the fine germs lie in the
    shells; the number of fine grains that of their intensity over the shells."""
    rng = np.random.default_rng(3)
    pts = rng.random((20_000, 3)) * 4.0
    labels = structure.label_of(pts)
    phase = structure.phase_at(pts)
    assert np.array_equal(structure.cell_phases[labels], phase)
    core = phase == 1
    particle = structure.particles.cell_of(pts[core])
    coarse = labels[core]
    assert np.mean(structure.coarse_particle[coarse] == particle) > 0.999
    # the nearest germ of the same particle (periodic distances)
    d = structure.coarse[coarse] - pts[core]
    d -= 4.0 * np.round(d / 4.0)
    own = np.linalg.norm(d, axis=1)
    for i in rng.choice(np.flatnonzero(core), 200, replace=False):
        k = int(np.flatnonzero(core).tolist().index(i))
        mine = structure.coarse_particle == structure.coarse_particle[coarse[k]]
        e = structure.coarse[mine] - pts[i]
        e -= 4.0 * np.round(e / 4.0)
        assert own[k] <= np.linalg.norm(e, axis=1).min() + 1e-12
    depth = structure.particles.boundary_distance(structure.fine, 1.0)
    assert np.all(depth < structure.shell)
    expected = 0.35 * BOX.volume / (math.pi * 0.09**3 / 6)
    assert structure.n_fine == pytest.approx(expected, rel=4 / math.sqrt(expected) + 0.03)


def test_a_network_of_shells_around_isolated_cores(structure):
    """On a voxel image, the shells are one connected network across the faces of the box
    and the cores as many islands as the particles (each core in one piece)."""
    image = structure.voxelize(shape=96).data
    shells, _ = ndimage.label(image == 2)
    sizes = np.bincount(shells.ravel())[1:]
    assert sizes.max() / sizes.sum() > 0.99
    _, n_cores = ndimage.label(image == 1)
    assert n_cores >= 0.9 * structure.particles.n_cells


def test_functions_of_the_phases_and_geometry(structure):
    """The function of the shells is the distance to the boundary of the particle less the
    thickness: of the sign of the phases, 1-Lipschitz; the realization comes back from its
    dictionary."""
    rng = np.random.default_rng(4)
    pts = rng.random((5000, 3)) * 4.0
    f = structure.phase_level_sets_at(pts, 0.2)
    phase = structure.phase_at(pts)
    assert np.array_equal(f[2] < 0, phase == 2)
    np.testing.assert_allclose(f[1], -f[2])
    near = pts + rng.normal(scale=0.01, size=pts.shape)
    g = structure.phase_level_sets_at(near, 0.2)
    assert np.max(np.abs(g[2] - f[2]) / np.linalg.norm(near - pts, axis=1)) <= 1.0 + 1e-9
    back = mg.models.Microstructure.from_dict(structure.to_dict())
    assert np.array_equal(back.labels(shape=24).data, structure.labels(shape=24).data)
    with pytest.raises(ValueError, match="exactly one"):
        mg.models.Harmonic(shell_thickness=0.1, shell_fraction=0.3)
