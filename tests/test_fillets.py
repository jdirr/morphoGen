"""Fillets at the nodes of strut lattices (:mod:`morphogen.models.fillets`,
docs/theory.md §349): the polynomial smooth minimum, the filleted union against a direct
evaluation over all its struts, its voxels and files, and the lattices of a given density."""

import math

import numpy as np
import pytest
from scipy.stats import qmc

import morphogen as mg
from morphogen.domain import Domain
from morphogen.models.base import Microstructure
from morphogen.models.fillets import RIGHT_ANGLE_RADIUS, FilletedUnion, smooth_minimum
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments


def test_smooth_minimum():
    """The plain minimum where the distances differ by the width or more; k/6 below it
    where two are equal, at most k/6 more for each other distance within k of the least;
    symmetric; of slope at most 1; the bisector of a right angle crossed where the circular
    fillet of its radius crosses it."""
    rng = np.random.default_rng(0)
    k = 0.3
    d = rng.uniform(-1.0, 1.0, (5000, 4))
    s = smooth_minimum(d, k)
    plain = d.min(axis=1)
    close = np.count_nonzero(d - plain[:, None] < k, axis=1) - 1
    assert np.all(s <= plain + 1e-15) and np.all(s >= plain - close * k / 6.0 - 1e-15)
    assert np.any(s < plain - k / 6.0)  # three or four within k: more than k/6
    gaps = np.sort(d, axis=1)[:, 1] - plain
    assert np.allclose(s[gaps >= k], plain[gaps >= k])
    assert np.allclose(smooth_minimum(d[:, ::-1], k), s)
    assert np.allclose(smooth_minimum(np.array([[0.2, 0.2]]), k), 0.2 - k / 6.0)
    assert np.allclose(smooth_minimum(d, 0.0), plain)
    a = np.linspace(-0.5, 0.5, 2001)
    pair = np.stack([a, np.full_like(a, 0.1)], axis=1)
    slope = np.abs(np.diff(smooth_minimum(pair, k)) / np.diff(a))
    assert slope.max() <= 1.0 + 1e-9
    # two faces at right angles: the smooth union crosses the bisector at k/6
    t = np.linspace(0.0, 0.2, 200001)
    crossing = t[np.argmin(np.abs(smooth_minimum(np.stack([t, t], axis=1), k)))]
    assert crossing == pytest.approx(k / 6.0, abs=1e-6)
    assert crossing == pytest.approx(RIGHT_ANGLE_RADIUS * k * (1.0 - 1.0 / math.sqrt(2.0)))


def _octet(**kwargs):
    model = mg.models.StrutLattice(cell="octet", cell_size=1.0, **kwargs)
    return model.generate(Domain.cube(1.0), seed=0)


def test_the_filleted_union():
    """The function against a direct evaluation over all the struts (and their periodic
    images), the plain union away from the nodes, more material at the nodes; voxels,
    file, no sharp pieces."""
    micro = _octet(strut_radius=0.05, fillet=1.0)
    assert isinstance(micro, FilletedUnion) and micro.width == pytest.approx(0.05)
    x = np.random.default_rng(1).random((4000, 3))
    a, b, r = micro._primitives(0.5)
    ab = b - a
    t = np.einsum("ijk,jk->ij", x[:, None] - a[None], ab) / np.einsum("jk,jk->j", ab, ab)
    foot = a[None] + np.clip(t, 0.0, 1.0)[..., None] * ab[None]
    d = np.linalg.norm(x[:, None] - foot, axis=2) - r[None]
    for band in (0.02, 0.2):
        assert np.allclose(micro.level_set_at(x, band), np.clip(smooth_minimum(d, 0.05), -band,
                                                                band))  # fmt: skip
    plain = _octet(strut_radius=0.05)
    assert type(plain) is PrimitiveUnion
    near = np.sort(d, axis=1)
    away = near[:, 1] - near[:, 0] >= 0.05  # no second strut within the width
    assert np.allclose(micro.level_set_at(x[away], 0.2), plain.level_set_at(x[away], 0.2))
    image = micro.voxelize(48)
    centres = micro.grid(48).center_points()
    assert np.array_equal(image.data.astype(bool),
                          micro.level_set_at(centres, 0.1).reshape(48, 48, 48) <= 0)  # fmt: skip
    assert image.data.mean() > plain.voxelize(48).data.mean()
    back = Microstructure.from_dict(micro.to_dict())
    assert isinstance(back, FilletedUnion) and back.width == micro.width
    assert np.allclose(back.level_set_at(x, 0.1), micro.level_set_at(x, 0.1))
    assert micro.implicit_pieces() is None
    with pytest.raises(ValueError, match="width"):
        FilletedUnion(micro.domain, segments=micro.segments, width=-0.1)
    flat = Segments(np.zeros((1, 3)), np.ones((1, 3)), np.array([0.1]), False)
    with pytest.raises(ValueError, match="round ends"):
        FilletedUnion(micro.domain, segments=flat, width=0.1)


def test_lattices_of_a_density():
    """The radius that gives the filleted lattice its density (thinner than the sharp one),
    the density checked at other points; the errors of the parameter."""
    points = qmc.Sobol(3, scramble=True, seed=7).random_base2(18)
    sharp = _octet(volume_fraction=0.1)
    rounded = _octet(volume_fraction=0.1, fillet=1.0)
    assert rounded.segments.radii.mean() < sharp.segments.radii.mean()
    assert float(np.mean(rounded.level_set_at(points, 0.05) <= 0)) == pytest.approx(0.1, rel=0.01)
    assert "fillet_scale" in rounded.metadata["summary"]
    with pytest.raises(ValueError, match="fillet"):
        mg.models.StrutLattice(cell="octet", strut_radius=0.05, fillet=-1.0)
    with pytest.raises(ValueError, match="solid struts"):
        mg.models.StrutLattice(cell="octet", strut_radius=0.05, fillet=1.0, wall_thickness=0.01)


def _latture_truss():
    """The octet truss {2FCC}^2 of Latture et al. (2018): 2 x 2 x 1 cells of struts 20 mm
    long and 1 mm in radius (38 nodes, 128 struts), in the box of its nodes grown by 2 mm."""
    import itertools

    a = 20.0 * math.sqrt(2.0)
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    nodes = []
    for i, j, k in itertools.product(range(3), range(3), range(2)):
        for b in basis:
            p = (np.array([i, j, k]) + b) * a
            if np.all(p <= np.array([2 * a, 2 * a, a]) + 1e-9):
                nodes.append(p)
    nodes = np.unique(np.round(np.array(nodes), 9), axis=0)
    d = np.linalg.norm(nodes[:, None] - nodes[None], axis=2)
    i, j = np.nonzero(np.triu(np.abs(d - 20.0) < 1e-6))
    segments = Segments(nodes[i], nodes[j], np.ones(len(i)), True)
    domain = Domain(size=(2 * a + 4, 2 * a + 4, a + 4), origin=(-2.0, -2.0, -2.0),
                    periodic=False)  # fmt: skip
    return domain, segments, len(nodes), (2 * a) ** 2 * a


def test_the_trusses_of_latture_et_al():
    """The union of the struts of their truss fills the envelope of its nodes at their
    relative density (about 0.082), and the smooth union of width 2r adds what their
    circular fillets of radius 2r add (0.082 to 0.090)."""
    domain, segments, n_nodes, envelope = _latture_truss()
    assert (n_nodes, len(segments)) == (38, 128)
    unit = qmc.Sobol(3, scramble=True, seed=0).random_base2(19)
    points = domain.lower + unit * domain.lengths

    def density(union):
        inside = union.level_set_at(points, 1.0) <= 0.0
        return float(inside.mean()) * float(domain.volume) / envelope

    sharp = density(PrimitiveUnion(domain, segments=segments))
    rounded = density(FilletedUnion(domain, segments=segments, width=2.0))
    assert sharp == pytest.approx(0.082, rel=0.02)  # "approximately 0.082"
    assert rounded / sharp == pytest.approx(0.090 / 0.082, rel=0.01)
