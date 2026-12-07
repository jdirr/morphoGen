"""Rough struts (morphogen.lattices.roughness): the self-affine fields of their surfaces,
their images against those of the smooth struts, the density kept, and the stiffness of a
rough cell."""

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.lattices import Roughness, lattice_structure, rough_image, rough_stiffness

STEEL = {"young": 200.0, "poisson": 0.3}


def test_the_surface_of_a_rough_strut():
    with pytest.raises(ValueError, match="hurst"):
        Roughness(0.01, hurst=1.2)
    with pytest.raises(ValueError, match="modes"):
        Roughness(0.01, modes=(0, 0))
    with pytest.raises(ValueError, match="below the radii"):
        Roughness(0.2).core(0.1)
    r = Roughness(0.02, hurst=0.6, modes=(10, 6))
    assert r.core(0.1) == pytest.approx(np.sqrt(0.1**2 - 0.02**2))
    assert Roughness(0.02, keep="radius").core(0.1) == pytest.approx(0.1)
    rng = np.random.default_rng(0)
    c = r.coefficients(0.8, 0.1, rng)
    assert c.shape == (11, 13)
    assert c[0, :7].tolist() == [0] * 7  # (0, n <= 0): no mode
    # the root mean square is sq, the mean zero
    s = rng.uniform(0, 0.8, 100_000)
    theta = rng.uniform(-np.pi, np.pi, 100_000)
    h = r.height(c, s, theta, 0.8)
    assert np.sqrt(np.mean(h**2)) == pytest.approx(0.02, rel=0.02)
    assert abs(h.mean()) < 1e-3
    # periodic along the strut
    assert np.allclose(
        r.height(c, np.zeros(5), theta[:5], 0.8), r.height(c, np.full(5, 0.8), theta[:5], 0.8)
    )


@pytest.mark.parametrize("periodic", [True, False])
def test_smooth_struts_are_those_of_the_structure(periodic):
    s = lattice_structure((1, 1, 1), 1.0, ("bcc", "cubic"), (0.1, 0.07))
    image = rough_image(s, Roughness(0.0), shape=48, periodic=periodic)
    if periodic:
        domain = Domain(size=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), periodic=True)
        reference = s.realization(domain).voxelize((48, 48, 48))
        assert np.array_equal(image.data, reference.data.astype(np.uint8))
    else:
        lo, hi = s.bounds()
        assert np.allclose(image.origin, lo) and np.allclose(image.size, hi - lo)
        assert image.data.mean() * np.prod(image.size) == pytest.approx(
            s.solid_volume(48), rel=0.05
        )


def test_rough_struts_keep_the_density():
    s = lattice_structure((1, 1, 1), 1.0, "bcc", 0.1)
    smooth = rough_image(s, Roughness(0.0), shape=64, periodic=True).data.mean()
    rough = rough_image(s, Roughness(0.02), shape=64, periodic=True, seed=3)
    added = rough_image(s, Roughness(0.02, keep="radius"), shape=64, periodic=True, seed=3)
    assert rough.data.mean() == pytest.approx(smooth, rel=0.02)
    assert added.data.mean() > rough.data.mean()
    assert rough.metadata["sq"] == 0.02 and rough.metadata["seed"] == 3
    again = rough_image(s, Roughness(0.02), shape=64, periodic=True, seed=3)
    other = rough_image(s, Roughness(0.02), shape=64, periodic=True, seed=4)
    assert np.array_equal(again.data, rough.data) and not np.array_equal(other.data, rough.data)
    # the level set: negative inside, its surface closed
    level = rough_image(s, Roughness(0.02), shape=64, periodic=True, seed=3, field="level_set")
    assert np.array_equal(level.data < 0, rough.data.astype(bool))
    from morphogen.mesh.surface import surface_mesh

    surface = surface_mesh(level)
    assert len(surface.faces) > 1000


@pytest.mark.slow
def test_the_roughness_softens_the_cell():
    s = lattice_structure((1, 1, 1), 1.0, "bcc", 0.1)
    smooth = rough_stiffness(s, STEEL, Roughness(0.0), shape=48)[0]
    rough = rough_stiffness(s, STEEL, Roughness(0.025), shape=48, seeds=(0, 1))
    for row in rough:
        # the voxels (1/48) about as large as the roughness: its volume roughly kept
        assert row["density"] == pytest.approx(smooth["density"], rel=0.06)
        assert row["E1"] < 0.97 * smooth["E1"]
    assert np.allclose(np.asarray(smooth["stiffness"]).shape, (6, 6))
