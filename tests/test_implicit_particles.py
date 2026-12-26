"""Particles of implicit shapes, convex or not (:mod:`morphogen.models.implicit_particles`,
docs/theory.md §347): the certified overlap test against the exact clearance of tori, the
interpenetration and its derivatives against finite differences, the packings by random
sequential addition and by relaxation, and the realization (functions, voxels, files)."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from morphogen.domain import Domain
from morphogen.models.base import Microstructure
from morphogen.models.implicit_particles import (
    ImplicitParticleStructure,
    ImplicitShape,
    interpenetration,
    overlapping,
    pack_particles,
    random_rotations,
)

TORUS = ImplicitShape.torus(1.0, 0.25)


def _circle_distance(points, centre, normal, radius):
    """The distance of points to a circle (centre, unit normal, radius)."""
    q = points - centre
    h = q @ normal
    rho = np.linalg.norm(q - h[:, None] * normal, axis=1)
    return np.hypot(h, rho - radius)


def _clearance(ca, ra, cb, rb, n=4000):
    """The clearance of two tori of TORUS: the least distance of their core circles less
    twice the minor radius, the circle of B sampled densely, then about its nearest point."""

    def nearest(t):
        circle = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
        return _circle_distance(cb + circle @ rb.T, ca, ra[:, 2], 1.0)

    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    k = int(np.argmin(nearest(t)))
    fine = np.linspace(t[k] - 4.0 * np.pi / n, t[k] + 4.0 * np.pi / n, n)
    return float(nearest(fine).min()) - 0.5


def test_overlap_test_against_the_exact_clearance():
    """Pairs of tori at random poses: an overlap is never missed, and pairs further apart
    than the octree can tell (twice the half-diagonal of its finest cells) never count
    as overlapping; linked rings apart are told apart."""
    rng = np.random.default_rng(0)
    resolution = 0.02
    n = 150
    ca = np.zeros((n, 3))
    ra = random_rotations(n, rng)
    cb = rng.normal(size=(n, 3))
    cb *= (rng.uniform(0.3, 2.4, n) / np.linalg.norm(cb, axis=1))[:, None]
    rb = random_rotations(n, rng)
    hit = overlapping(TORUS, ca, ra, cb, rb, resolution=resolution)
    clearance = np.array([_clearance(ca[i], ra[i], cb[i], rb[i]) for i in range(n)])
    assert np.all(hit[clearance < 0.0])
    assert not np.any(hit[clearance > math.sqrt(3.0) * resolution])
    assert 20 < hit.sum() < n - 20
    # a ring threaded through another, its circle in the plane xz at (d, 0, 0)
    turned = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    eye = np.eye(3)
    for d, expected in ((0.45, True), (0.6, False), (1.0, False), (1.4, False), (1.6, True)):
        got = overlapping(TORUS, [[0, 0, 0]], [eye], [[d, 0, 0]], [turned], resolution=0.0125)
        assert bool(got[0]) is expected
    assert not overlapping(TORUS, [[0, 0, 0]], [eye], [[2.6, 0, 0]], [turned], resolution=0.01)[0]
    # a gap counts the pairs nearer than it as overlapping
    assert overlapping(TORUS, [[0, 0, 0]], [eye], [[1.0, 0, 0]], [turned], resolution=0.0125,
                       gap=1.05)[0]  # fmt: skip


def test_interpenetration_and_its_derivatives():
    """The interpenetration of linked rings pushed into each other: zero apart, growing with
    the depth, its derivatives with respect to the translation and the rotation of either
    against centred differences."""
    turned = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    ca, ra = np.zeros((1, 3)), np.eye(3)[None]
    values = []
    for d in (1.45, 1.55, 1.6, 1.65):
        inter = interpenetration(TORUS, ca, ra, [[d, 0.05, 0.02]], turned[None], resolution=0.02)
        values.append(float(inter.value[0]))
    assert values[0] == 0.0
    assert 0.0 < values[1] < values[2] < values[3]
    cb, rb = np.array([[1.6, 0.05, 0.02]]), turned[None]
    inter = interpenetration(TORUS, ca, ra, cb, rb, resolution=0.02)
    assert inter.depth[0] == pytest.approx(0.05, abs=0.02)  # the clearance is -0.1 at y = z = 0
    scale = float(np.abs(np.concatenate([inter.d_ca, inter.d_wa, inter.d_cb, inter.d_wb])).max())
    h = 1e-6

    def value(**moved):
        args = {"ca": ca, "ra": ra, "cb": cb, "rb": rb, **moved}
        return float(interpenetration(TORUS, resolution=0.02, **args).value[0])

    for k in range(3):
        e = np.zeros((1, 3))
        e[0, k] = h
        assert inter.d_cb[0, k] == pytest.approx(
            (value(cb=cb + e) - value(cb=cb - e)) / (2 * h), rel=1e-3, abs=1e-4 * scale
        )
        assert inter.d_ca[0, k] == pytest.approx(
            (value(ca=ca + e) - value(ca=ca - e)) / (2 * h), rel=1e-3, abs=1e-4 * scale
        )
        turn = Rotation.from_rotvec(e[0]).as_matrix()
        assert inter.d_wb[0, k] == pytest.approx(
            (value(rb=(turn @ rb[0])[None]) - value(rb=(turn.T @ rb[0])[None])) / (2 * h),
            rel=1e-3, abs=1e-4 * scale,
        )  # fmt: skip
        assert inter.d_wa[0, k] == pytest.approx(
            (value(ra=(turn @ ra[0])[None]) - value(ra=(turn.T @ ra[0])[None])) / (2 * h),
            rel=1e-3, abs=1e-4 * scale,
        )  # fmt: skip
    # equal and opposite within the error of the sum over the cells, fixed in space: the
    # integral depends on the relative pose only
    assert np.allclose(inter.d_ca, -inter.d_cb, rtol=0.0, atol=0.05 * np.abs(inter.d_cb).max())


def test_packings_of_tori():
    """Random sequential addition and relaxation: no pair overlaps at a finer resolution;
    relaxation beyond the fraction where random addition stops."""
    box = Domain.cube(6.0)
    rsa = pack_particles(TORUS, box, count=20, seed=1)
    assert len(rsa.structure) == 20 and rsa.method == "rsa"
    assert rsa.fraction == pytest.approx(20 * TORUS.volume / 216.0)
    assert len(rsa.structure.overlaps(resolution=0.01)) == 0
    relaxed = pack_particles(TORUS, box, fraction=0.2, method="relax", seed=2, step=0.1)
    assert relaxed.overlaps == 0 and relaxed.energy == 0.0
    assert relaxed.fraction == pytest.approx(0.2, abs=0.01)
    assert len(relaxed.structure.overlaps(resolution=0.01)) == 0
    scales = [h[2] for h in relaxed.history]
    assert scales[0] == 0.5 and scales[-1] == 1.0 and np.all(np.diff(scales) >= 0)
    assert relaxed.structure.shape is TORUS
    with pytest.raises(ValueError, match="count or fraction"):
        pack_particles(TORUS, box)
    with pytest.raises(ValueError, match="method"):
        pack_particles(TORUS, box, count=3, method="dem")
    with pytest.raises(ValueError, match="smaller"):
        pack_particles(TORUS, Domain.cube(2.0, periodic=False), count=1)


def test_shapes():
    """The volumes of the shapes against their closed forms, counted on a grid, and the
    distance to a closed surface."""
    dumbbell = ImplicitShape.dumbbell(0.5, 2.0, 0.2)
    counted = ImplicitShape(dumbbell.function, dumbbell.radius)
    assert counted.volume == pytest.approx(dumbbell.volume, rel=0.01)
    torus = ImplicitShape(TORUS.function, TORUS.radius)
    assert torus.volume == pytest.approx(2 * math.pi**2 * 0.0625, rel=0.01)
    from morphogen.mesh.surface import SurfaceMesh

    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    faces = np.array([
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ])  # fmt: skip
    box = ImplicitShape.from_surface(SurfaceMesh(corners.astype(float), faces), resolution=48)
    assert box.volume == pytest.approx(2.0)
    rng = np.random.default_rng(3)
    y = rng.uniform(-1.2, 1.2, (400, 3))
    q = np.abs(y) - [1.0, 0.5, 0.5]
    exact = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
    assert np.abs(box.at(y) - exact).max() < 2.0 * 2.0 * box.radius / 48
    for bad in (lambda: ImplicitShape.torus(1.0, 1.5), lambda: ImplicitShape.named("cube")):
        with pytest.raises(ValueError):
            bad()


def test_structure():
    """The realization: the function of the union (periodic images included), its voxels,
    its file."""
    domain = Domain.cube(4.0)
    centres = [[0.2, 2.0, 2.0], [2.5, 2.0, 2.0]]
    rotations = random_rotations(2, np.random.default_rng(4))
    s = ImplicitParticleStructure(domain, TORUS, centres, rotations)
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 4.0, (2000, 3))
    phi = s.level_set_at(x)
    own = []
    for shift in np.ndindex(3, 3, 3):  # the particles and their periodic images
        c = np.array(centres) + 4.0 * (np.array(shift) - 1)
        own += [TORUS.at((x - c[i]) @ rotations[i]) for i in range(2)]
    assert np.allclose(phi, np.minimum.reduce(own))
    assert np.allclose(s.level_set_at(x, reach=0.1), np.clip(phi, -0.1, 0.1))
    image = s.voxelize(64, supersampling=2)
    assert float(image.data.mean()) == pytest.approx(s.volume_fraction(), rel=0.03)
    back = Microstructure.from_dict(s.to_dict())
    assert isinstance(back, ImplicitParticleStructure)
    assert np.allclose(back.level_set_at(x), phi)
    own = ImplicitShape(TORUS.function, TORUS.radius)
    with pytest.raises(NotImplementedError):
        ImplicitParticleStructure(domain, own, centres, rotations).to_dict()
    with pytest.raises(ValueError, match="one per centre"):
        ImplicitParticleStructure(domain, TORUS, centres, rotations[:1])
