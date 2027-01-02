"""Convex particles and their clumps: the distances of GJK against closed forms, linear
programming and quadratic programming, the volumes and mean widths of the shapes against
their closed forms, the random sequential addition with a gap, the packing by growth and the
compression without overlap, the voxels of a structure against the exact volumes of its
bodies, and its implicit functions (their signs, their slope, the round trip of its
geometry)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import linprog, minimize

import morphogen as mg
from morphogen.kernels import convex as K
from morphogen.models import particles as P

TABLE = P.PolyhedronTable.build([P.POLYHEDRA[n] for n in P.PLATONIC], list(P.PLATONIC))
VERTS, VSTART, VCOUNT = TABLE.kernel_args()[:3]
EYE = np.eye(3)


def _distance(code_a, par_a, c_a, r_a, code_b, par_b, c_b, r_b, poly_a=0, poly_b=0, exact=True):
    return K.gjk(
        code_a,
        np.asarray(par_a, float),
        poly_a,
        1.0,
        np.asarray(c_a, float),
        r_a,
        code_b,
        np.asarray(par_b, float),
        poly_b,
        1.0,
        np.asarray(c_b, float),
        r_b,
        0.0,
        exact,
        VERTS,
        VSTART,
        VCOUNT,
    )


def test_gjk_distances_of_simple_shapes():
    """The distances between spheres, boxes, ellipsoids, cylinders, capsules and lenses whose
    nearest points are known in closed form."""
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    turned = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    cases = [
        ((K.SPHERE, [1, 0, 0, 0], [0, 0, 0], EYE), (K.SPHERE, [0.5, 0, 0, 0], [3, 0, 0], EYE), 1.5),
        (
            (K.BOX, [1, 1, 1, 0], [0, 0, 0], EYE),
            (K.SPHERE, [0.5, 0, 0, 0], [3, 3, 0], EYE),
            math.hypot(2, 2) - 0.5,
        ),
        ((K.BOX, [1, 1, 1, 0], [0, 0, 0], EYE), (K.BOX, [1, 1, 1, 0], [2.5, 0.3, 0.2], EYE), 0.5),
        ((K.BOX, [1, 1, 1, 0], [0, 0, 0], EYE), (K.BOX, [1, 1, 1, 0], [1.5, 0.3, 0.2], EYE), 0.0),
        (
            (K.ELLIPSOID, [3, 1, 1, 0], [0, 0, 0], EYE),
            (K.SPHERE, [1, 0, 0, 0], [5, 0, 0], EYE),
            1.0,
        ),
        (
            (K.CYLINDER, [2, 0, 0.5, 0], [0, 0, 0], EYE),
            (K.SPHERE, [1, 0, 0, 0], [0.5, 0, 3], EYE),
            1.5,
        ),
        (
            (K.CAPSULE, [0.5, 0, 2, 0], [0, 0, 0], EYE),
            (K.CAPSULE, [0.5, 0, 2, 0], [2, 0, 1], EYE),
            1.0,
        ),
        ((K.LENS, [2, 0, 0.5, 0], [0, 0, 0], EYE), (K.SPHERE, [1, 0, 0, 0], [0, 0, 3], EYE), 1.5),
        ((K.LENS, [2, 0, 0.5, 0], [0, 0, 0], EYE), (K.SPHERE, [1, 0, 0, 0], [4, 0, 0], EYE), 1.0),
        (
            (K.BOX, [1, 1, 1, 0], [0, 0, 0], turned),
            (K.SPHERE, [0.5, 0, 0, 0], [3, 0, 0], EYE),
            3 - math.sqrt(2) - 0.5,
        ),
    ]
    for a, b, expected in cases:
        assert _distance(*a, *b) == pytest.approx(expected, abs=1e-9)


def _world_planes(poly, scale, centre, axes):
    _, planes = TABLE.polyhedron(poly)
    normals = planes[:, :3] @ axes.T
    return normals, planes[:, 3] * scale + normals @ centre


def test_gjk_against_linear_and_quadratic_programming():
    """Random pairs of Platonic solids: GJK finds them overlapping exactly when the linear
    programme of their half-spaces has an interior point, and their distance is that of the
    quadratic programme over the convex combinations of their vertices."""
    rng = np.random.default_rng(0)
    for _ in range(150):
        pa, pb = (int(k) for k in rng.integers(0, 5, 2))
        sa, sb = rng.uniform(0.5, 1.5, 2)
        ra, rb = P.random_rotations(rng, 2)
        cb = rng.normal(size=3)
        cb *= rng.uniform(0.5, 4.0) / np.linalg.norm(cb)
        d = _distance(
            K.POLYHEDRON,
            [sa, sa, sa, 0],
            np.zeros(3),
            ra,
            K.POLYHEDRON,
            [sb, sb, sb, 0],
            cb,
            rb,
            pa,
            pb,
        )
        na, da = _world_planes(pa, sa, np.zeros(3), ra)
        nb, db = _world_planes(pb, sb, cb, rb)
        lp = linprog(
            [0, 0, 0, -1],
            A_ub=np.vstack([np.c_[na, np.ones(len(na))], np.c_[nb, np.ones(len(nb))]]),
            b_ub=np.concatenate([da, db]),
            bounds=[(None, None)] * 3 + [(None, 10)],
        )
        depth = -lp.fun
        if depth > 1e-9:
            assert d == 0.0
            continue
        va = (TABLE.polyhedron(pa)[0] * sa) @ ra.T
        vb = (TABLE.polyhedron(pb)[0] * sb) @ rb.T + cb
        k = len(va)

        def gap(x, va=va, vb=vb, k=k):
            v = x[:k] @ va - x[k:] @ vb
            return v @ v

        x0 = np.r_[np.full(k, 1 / k), np.full(len(vb), 1 / len(vb))]
        res = minimize(
            gap,
            x0,
            method="SLSQP",
            bounds=[(0, 1)] * len(x0),
            constraints=[
                {"type": "eq", "fun": lambda x, k=k: x[:k].sum() - 1},
                {"type": "eq", "fun": lambda x, k=k: x[k:].sum() - 1},
            ],
            options={"ftol": 1e-14, "maxiter": 500},
        )
        assert d == pytest.approx(math.sqrt(max(res.fun, 0.0)), abs=1e-6)


# A lens on a grain face and a needle on a triple line of that face, lying in the mid-plane of
# the lens across the boundary of a periodic box of 50: their parameters, centres and axes (in
# hex) as a Windows runner drew them in the defects test, where they overlapped by 0.036.
_FLAT_PAIR = (
    (
        K.LENS,
        [0.9571394598493894, 0.9571394598493894, 0.5526047247960579, 0.0],
        "0x1.8a186eccce988p+5 0x1.4747087591329p+5 0x1.64350eb2ee902p+0",
        "0x1.ac7ae4515b4cap-1 0x1.c00f949e10249p-2 0x1.50cdcc15ff99fp-2 -0x1.da2a8924ba2efp-2 "
        "0x1.c5cd1159d1ee2p-1 -0x1.e5b3177f63f55p-11 -0x1.2aef3dc0ab317p-2 "
        "-0x1.365408bf6d789p-3 0x1.e38342341ac86p-1",
    ),
    (
        K.CAPSULE,
        [0.28325816747135235, 0.28325816747135235, 0.849774502414057, 0.0],
        "0x1.307b57ae35ef3p-5 0x1.4ef84503345b0p+5 0x1.1f53b9878c273p+0",
        "0x1.f70297c98f4bep-6 -0x1.bbd88c1f7b5cep-1 0x1.fd802d4ac47c8p-2 -0x1.7786a3dca1758p-3 "
        "-0x1.fa179d88603f7p-2 -0x1.b31574e765eb5p-1 0x1.f712dff84316dp-1 "
        "-0x1.0ad4eaad40583p-4 -0x1.649d1e90b366dp-3",
    ),
)


def test_gjk_with_a_needle_in_the_mid_plane_of_a_lens():
    """A needle lying in the mid-plane of a lens (one on a triple line, the other on a face
    that shares it): all their support points lie in that plane, and the flat simplex holds
    the origin only up to round-off. The pair of the defects test overlaps whichever comes
    first, its centres as the random sequential addition takes them; random pairs, through
    the lens or apart from it, are at the distance of their sections by the mid-plane (a disc
    and a stadium), and overlap exactly when those sections do."""
    box = 50.0
    pair = [
        (
            code,
            par,
            np.mod([float.fromhex(x) for x in centre.split()], box),
            np.reshape([float.fromhex(x) for x in axes.split()], (3, 3)),
        )
        for code, par, centre, axes in _FLAT_PAIR
    ]
    for (code_a, par_a, c_a, r_a), (code_b, par_b, c_b, r_b) in (pair, pair[::-1]):
        d = c_b - c_a
        c_b = c_a + (d - box * np.floor(d / box + 0.5))  # the image of B nearest to A
        for exact in (False, True):
            assert _distance(code_a, par_a, c_a, r_a, code_b, par_b, c_b, r_b, exact=exact) == 0
    rng = np.random.default_rng(1)
    for _ in range(300):
        a, r, half = rng.uniform(0.5, 1.0), rng.uniform(0.1, 0.3), rng.uniform(0.2, 1.0)
        theta, phi = rng.uniform(0.0, 2.0 * math.pi, 2)
        u = np.array([math.cos(theta), math.sin(theta)])  # the needle, in the mid-plane
        q = rng.uniform(0.0, a + r + half + 0.5) * np.array([math.cos(phi), math.sin(phi)])
        expected = np.linalg.norm(q + np.clip(-q @ u, -half, half) * u) - a - r
        if abs(expected) < 1e-6:
            continue
        axes = P.random_rotations(rng, 1)[0]
        centre = rng.uniform(0.0, box, 3)
        lens = (K.LENS, [a, a, a * rng.uniform(0.2, 0.8), 0.0], centre, axes)
        needle = (
            K.CAPSULE,
            [r, r, half, 0.0],
            centre + axes[:, :2] @ q,
            P.axes_from_directions(axes[:, :2] @ u, rng)[0],
        )
        for first, second in ((lens, needle), (needle, lens)):
            assert _distance(*first, *second) == pytest.approx(max(expected, 0.0), abs=1e-6)
            assert (_distance(*first, *second, exact=False) <= 0.0) == (expected < 0.0)


def test_shapes_volumes_areas_and_widths():
    """The volumes, areas and mean widths of the shapes against their closed forms: the
    Platonic solids by their edge length, the cylinder, the capsule and the lens; the
    ellipsoid's area by Legendre's formula against a sphere and a quadrature."""
    edge = {
        "tetrahedron": 2 * math.sqrt(2),
        "cube": 2.0,
        "octahedron": math.sqrt(2),
        "dodecahedron": 2 / P._GOLDEN,
        "icosahedron": 2.0,
    }
    volume = {
        "tetrahedron": 1 / (6 * math.sqrt(2)),
        "cube": 1.0,
        "octahedron": math.sqrt(2) / 3,
        "dodecahedron": (15 + 7 * math.sqrt(5)) / 4,
        "icosahedron": 5 * (3 + math.sqrt(5)) / 12,
    }
    area = {
        "tetrahedron": math.sqrt(3),
        "cube": 6.0,
        "octahedron": 2 * math.sqrt(3),
        "dodecahedron": 3 * math.sqrt(25 + 10 * math.sqrt(5)),
        "icosahedron": 5 * math.sqrt(3),
    }
    for name in P.PLATONIC:
        v, a = P.polyhedron_moments(P.POLYHEDRA[name])
        assert v == pytest.approx(volume[name] * edge[name] ** 3, rel=1e-12)
        assert a == pytest.approx(area[name] * edge[name] ** 2, rel=1e-12)
    # the mean width of the regular tetrahedron of edge l: 3 l arccos(-1/3) / 2π
    tetra = P.shape_spec("tetrahedron")
    assert tetra.unit_width() == pytest.approx(
        3 * edge["tetrahedron"] * math.acos(-1 / 3) / (2 * math.pi), rel=1e-4
    )
    assert P.shape_spec("cube").unit_width() == pytest.approx(3.0, rel=1e-4)
    plate = P.shape_spec("plate", aspect_ratio=0.2)  # radius 1, height 0.4
    assert plate.unit_volume() == pytest.approx(math.pi * 0.4)
    assert plate.unit_width() == pytest.approx((math.pi + 0.4) / 2, rel=1e-4)
    needle = P.shape_spec("needle", aspect_ratio=8)  # radius 1, segment 14
    assert needle.unit_volume() == pytest.approx(math.pi * 14 + 4 * math.pi / 3)
    assert needle.unit_width() == pytest.approx(2 + 7, rel=1e-4)
    lens = P.shape_spec("lens", aspect_ratio=0.25)  # rim 1, half thickness 0.25
    radius = (1 + 0.25**2) / 0.5
    assert lens.unit_volume() == pytest.approx(2 * math.pi * 0.25**2 * (3 * radius - 0.25) / 3)
    assert P.ellipsoid_area(2.0, 2.0, 2.0) == pytest.approx(16 * math.pi)
    # a spheroid against its closed form (prolate, eccentricity e)
    a, c = 1.0, 3.0
    e = math.sqrt(1 - a**2 / c**2)
    assert P.ellipsoid_area(a, a, c) == pytest.approx(
        2 * math.pi * a**2 * (1 + c / (a * e) * math.asin(e)), rel=1e-10
    )
    # a rounded cuboid tends to its box and its ellipsoid
    box = P.shape_spec("cuboid", axes=(1, 2, 3)).unit_volume()
    assert box == pytest.approx(48.0)
    assert P.shape_spec("cuboid", axes=(1, 2, 3), exponent=2).unit_volume() == pytest.approx(
        4 * math.pi * 6 / 3
    )
    assert P.shape_spec("cuboid", axes=(1, 2, 3), exponent=60).unit_volume() == pytest.approx(
        box, rel=0.05
    )


def test_voxels_against_the_exact_volumes_and_functions():
    """A structure of random bodies of every shape: its voxels fill the exact volumes of the
    bodies; its implicit functions change sign on them and are 1-Lipschitz; its geometry comes
    back from its dictionary."""
    rng = np.random.default_rng(1)
    domain = mg.Domain.cube(10.0, periodic=True)
    parts = []
    for name in ("sphere", "spheroid", "cuboid", "plate", "needle", "lens", "icosahedron"):
        spec = P.shape_spec(
            name,
            aspect_ratio=0.3 if name in ("spheroid", "plate", "lens") else None,
            exponent=6 if name == "cuboid" else math.inf,
        )
        n = 6
        params = spec.params(np.full(n, 1.2))
        if spec.polyhedron:
            table = P.PolyhedronTable.build([P.POLYHEDRA[spec.polyhedron]], [spec.polyhedron])
            parts.append(
                P.Bodies.single(
                    np.zeros((n, 3)),
                    P.random_rotations(rng, n),
                    np.ones(n),
                    spec.code,
                    params,
                    0,
                    table,
                )
            )
        else:
            parts.append(
                P.Bodies.single(
                    np.zeros((n, 3)), P.random_rotations(rng, n), np.ones(n), spec.code, params
                )
            )
    # one table for the polyhedra: the icosahedra last, at index 0 of their own table
    bodies = P.Bodies.concatenate(parts[::-1])
    bodies.centers = P.random_addition(
        bodies, domain.lengths, periodic=True, gap=0.1, rng=rng, max_attempts=10**6
    )
    assert not P.overlapping(bodies, domain.lengths, True, 0.099)
    s = P.ParticleStructure(domain, bodies)
    exact = s.volume_fraction()
    assert s.voxelize(shape=160).data.mean() == pytest.approx(exact, rel=0.01)
    assert s.voxelize(shape=40, supersampling=4).data.mean() == pytest.approx(exact, rel=0.01)
    pts = rng.random((3000, 3)) * 10.0
    f = s.phase_level_sets_at(pts, 0.5)
    assert np.array_equal(f[1] <= 0, s.contains(pts))
    np.testing.assert_allclose(f[0], -f[1])
    near = pts + rng.normal(scale=0.01, size=pts.shape)
    g = s.phase_level_sets_at(near, 0.5)
    assert np.max(np.abs(g[1] - f[1]) / np.linalg.norm(near - pts, axis=1)) <= 1.0 + 1e-9
    labels = s.labels(shape=48).data
    assert set(np.unique(labels)) <= set(range(len(bodies) + 1))
    grid = s.phase_level_set(1, shape=48).data
    assert np.array_equal(grid <= 0, s.voxelize(shape=48).data == 1)
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert np.array_equal(back.labels(shape=32).data, s.labels(shape=32).data)


def test_contacts_give_exact_distances():
    """The distances of the contacts of flat grains, whose centres are far beyond their
    surfaces: those of a minimization over the two surfaces, whatever the tolerance."""
    grains = mg.models.Granular(
        shape="spheroid", aspect_ratio=0.1, packing="random", volume_fraction=0.08
    ).generate(mg.Domain(size=8.0, periodic=True), seed=2)
    near, wide = grains.contacts(0.05), grains.contacts(0.2)
    gaps = {(int(r[0]), int(r[1])): r[2] for r in wide}
    assert len(near) > 10 and len(wide) > 2 * len(near)
    for row in near:  # the same pairs at the same distance, the tolerance aside
        assert gaps[int(row[0]), int(row[1])] == pytest.approx(row[2], abs=1e-9)
    b, box = grains.bodies, np.asarray(grains.domain.lengths)

    def surface(k, centre, angles):
        u = np.array([np.sin(angles[0]) * np.cos(angles[1]), np.sin(angles[0]) * np.sin(angles[1]),
                      np.cos(angles[0])])  # fmt: skip
        return centre + b.rotations[k] @ (b.params[k, :3] * u)

    rng = np.random.default_rng(0)
    for row in wide[:: max(len(wide) // 12, 1)]:
        i, j = int(row[0]), int(row[1])
        d = b.centers[j] - b.centers[i]
        d -= box * np.round(d / box)

        def apart(x, i=i, j=j, d=d):
            return np.linalg.norm(surface(i, np.zeros(3), x[:2]) - surface(j, d, x[2:]))

        best = min(minimize(apart, rng.uniform(0, np.pi, 4), method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000}).fun
                   for _ in range(12))  # fmt: skip
        assert row[2] == pytest.approx(best, abs=2e-5)


def test_packing_by_growth_and_compression():
    """Equal spheres grown to 0.5 in a periodic box, and cubes compressed along one axis: no
    two overlap; the contacts of the spheres are pairs at the sum of their radii."""
    rng = np.random.default_rng(3)
    n = 60
    spheres = P.Bodies.single(
        np.zeros((n, 3)),
        P.random_rotations(rng, n),
        np.ones(n),
        K.SPHERE,
        np.tile([1.0, 1.0, 1.0, 0.0], (n, 1)),
    )
    box = np.full(3, (n * 4 * math.pi / 3 / 0.5) ** (1 / 3))
    pos, axes, scale, _ = P.pack(spheres, box, rng=rng, sweeps=4000)
    assert np.all(scale == 1.0)
    spheres.centers, spheres.rotations = pos, axes
    assert not P.overlapping(spheres, box, True)
    structure = P.ParticleStructure(mg.Domain(size=tuple(box)), spheres)
    contacts = structure.contacts(0.05)
    assert len(contacts)
    v = pos[contacts[:, 1].astype(int)] - pos[contacts[:, 0].astype(int)]
    v -= box * np.round(v / box)  # the nearest images
    d = np.linalg.norm(v, axis=1)
    np.testing.assert_allclose(contacts[:, 2], d - 2.0, atol=1e-9)
    np.testing.assert_allclose(contacts[:, 3:], v / d[:, None], atol=1e-12)
    assert np.all(contacts[:, 2] < 0.05)
    cubes = P.Bodies.single(
        np.zeros((n, 3)),
        P.random_rotations(rng, n),
        np.ones(n),
        K.POLYHEDRON,
        np.tile([1.0, 1.0, 1.0, 0.0], (n, 1)),
        1,
        TABLE,
    )
    box = np.full(3, (n * 8 / 0.15) ** (1 / 3))
    cubes.centers = P.random_addition(
        cubes, box, periodic=True, gap=0.0, rng=rng, max_attempts=10**6
    )
    target = box * [1.0, 1.0, 0.6]
    pos, axes, reached, _ = P.compress(
        cubes, box, target, axes=(False, False, True), rng=rng, sweeps=3000
    )
    cubes.centers, cubes.rotations = pos, axes
    assert reached[2] < box[2] and reached[0] == box[0]
    assert not P.overlapping(cubes, reached, True)


def test_variants_of_a_cubic_crystal():
    """The variants of the families of a cubic crystal: 3, 6, 4 and 12 directions, unit and
    of the indices of their family; their frames orthonormal."""
    for family, count in (("{100}", 3), ("{110}", 6), ("{111}", 4), ("{112}", 12)):
        dirs = P.family_directions(family)
        assert len(dirs) == count
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
        frames = P.variant_frames(family)
        np.testing.assert_allclose(
            np.einsum("nij,nik->njk", frames, frames),
            np.broadcast_to(EYE, frames.shape),
            atol=1e-12,
        )
        np.testing.assert_allclose(frames[:, :, 2], dirs)
    with pytest.raises(ValueError, match="family"):
        P.family_directions("111")
