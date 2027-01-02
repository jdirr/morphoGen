"""Networks of conducting particles joined by contacts and tunnelling gaps
(`homogenization.particle_networks`, `kernels.star_mesh`): against exact rational arithmetic,
lattices and electrodes in closed form, brute force, the threshold of penetrable spheres and
the published critical distances of hard spheres and spheroids."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest

import morphogen as mg
from morphogen.domain import Domain
from morphogen.homogenization import particle_networks as pn
from morphogen.kernels.star_mesh import reduce_network, wrapping_edges
from morphogen.models.cracks import crack_clusters
from morphogen.models.fibers import CurvedFibers
from morphogen.models.hardcore import HardcoreSpheres
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments, Spheres


def _graph(rng, n, m):
    """Random junctions between random points of a periodic box, a few of them to far images."""
    x = rng.random((n, 3))
    tail, head = rng.integers(0, n, m), rng.integers(0, n, m)
    w = -np.round(x[head] - x[tail]).astype(np.int64)
    far = rng.random(m) < 0.05
    w[far] += rng.integers(-1, 2, (int(far.sum()), 3))
    return tail, head, w


def _exact(n, tail, head, g, w):
    """The reduced form by Gaussian elimination in rational numbers."""
    a = [[Fraction(0)] * (n + 2) for _ in range(n - 1)]  # the nodes but the first; three rhs
    c = np.array([[Fraction(0)] * 3 for _ in range(3)])
    for i, j, value, v in zip(tail, head, g, w, strict=True):
        value, v = Fraction(float(value)), [int(k) for k in v]
        for p in range(3):
            for q in range(3):
                c[p, q] += value * v[p] * v[q]
        for s, t, sign in ((i, j, 1), (j, i, -1)):
            if s == 0:
                continue
            a[s - 1][s - 1] += value
            if t > 0:
                a[s - 1][t - 1] -= value
            for p in range(3):
                a[s - 1][n - 1 + p] += sign * value * v[p]
    rhs = [row[n - 1 :] for row in a]
    m = n - 1
    for k in range(m):
        for i in range(k + 1, m):
            f = a[i][k] / a[k][k]
            if f:
                a[i] = [u - f * v for u, v in zip(a[i], a[k], strict=True)]
    u = [[Fraction(0)] * 3 for _ in range(m)]
    for k in range(m - 1, -1, -1):
        for p in range(3):
            rest = sum((a[k][i] * u[i][p] for i in range(k + 1, m)), Fraction(0))
            u[k][p] = (a[k][m + p] - rest) / a[k][k]
    for p in range(3):
        for q in range(3):
            c[p, q] -= sum((rhs[k][p] * u[k][q] for k in range(m)), Fraction(0))
    return c


def _tensor(c):
    return np.array([[c[0], c[5], c[4]], [c[5], c[1], c[3]], [c[4], c[3], c[2]]])


@pytest.mark.parametrize("full", [0.05, 2.0])
def test_reduction_keeps_its_precision_over_many_decades(full):
    """Conductances over 78 decades: each component of the form as in rational arithmetic, by
    the sparse elimination (``full`` 2) and by the full matrix."""
    rng = np.random.default_rng(1)
    for _ in range(3):
        n = 11
        tail, head, w = _graph(rng, n, 34)
        ring = np.arange(n)  # (all the nodes joined)
        tail, head = np.concatenate([tail, ring]), np.concatenate([head, (ring + 1) % n])
        w = np.concatenate([w, np.zeros((n, 3), dtype=np.int64)])
        g = np.exp(-rng.uniform(0.0, 180.0, len(tail)))
        exact = _exact(n, tail, head, g, w)
        form = _tensor(reduce_network(n, tail, head, g, w, full)[0])
        for p in range(3):
            assert form[p, p] == pytest.approx(float(exact[p, p]), rel=1e-13)
            for q in range(p):
                size = math.sqrt(float(exact[p, p]) * float(exact[q, q]))
                assert form[p, q] == pytest.approx(float(exact[p, q]), abs=1e-12 * size)


def test_wrapping_edges_are_those_of_the_clusters():
    """The first edge after which a cluster wraps around the box along each axis, against the
    clusters of the edges taken up to each."""
    rng = np.random.default_rng(4)
    for _ in range(5):
        n = 30
        x = rng.random((n, 3))
        i, j = np.triu_indices(n, 1)
        d = x[j] - x[i]
        w = -np.round(d).astype(np.int64)
        order = np.argsort(np.linalg.norm(d + w, axis=1))
        i, j, w, d = i[order], j[order], w[order], (d + w)[order]
        first = wrapping_edges(n, i, j, w)
        for axis, e in enumerate(first):
            for count, wraps in ((e, False), (e + 1, True)):
                _, turns = crack_clusters(n, np.column_stack([i, j])[:count], d[:count],
                                          np.ones(3), True)  # fmt: skip
                assert bool(turns[:, axis].any()) is wraps


def _lattice(size=4.0, fraction=0.2):
    grains = mg.models.Granular(
        shape="sphere", packing="lattice", lattice="cubic", volume_fraction=fraction
    ).generate(Domain(size=size, periodic=True), seed=0)
    spacing = size / round(grains.n_bodies ** (1.0 / 3.0))
    return grains, spacing, float(grains.equivalent_diameters()[0])


@pytest.mark.parametrize("length", [0.004, 0.02, 0.1, 0.5])
def test_cubic_lattice(length):
    """A cubic lattice of spheres: no potential but the mean gradient, so that the conductivity
    is a sum over the neighbours, at any length; its critical gap that of two neighbours."""
    grains, a, d = _lattice()
    network = pn.ParticleNetwork(grains)
    np.testing.assert_allclose(network.critical_gaps(), a - d, rtol=1e-12)
    assert network.volume_fraction == pytest.approx(0.2)
    k = np.arange(-7, 8)
    q = np.stack(np.meshgrid(k, k, k, indexing="ij"), axis=-1).reshape(-1, 3)
    q = q[np.any(q != 0, axis=1)]
    r = a * np.linalg.norm(q, axis=1)
    logs = -2.0 * (r - d) / length + 2.0 * np.log(a * np.maximum(np.abs(q[:, 0]), 1e-30))
    top = logs.max()
    exact = (top + math.log(0.5 * 3.0 * np.exp(logs - top).sum() / a**3)) / math.log(10)
    found = network.conductivity(length, conductance=3.0, drop=1e-9)
    np.testing.assert_allclose(found.log10, exact, atol=1e-6)
    off = found.tensor - np.diag(np.diag(found.tensor))
    assert np.abs(off).max() <= 1e-12 * found.mean
    if length <= 0.02:  # the nearest neighbours alone
        np.testing.assert_allclose(found.prefactors, 3.0 / a, rtol=1e-3)


def test_matrix_and_elimination_agree(monkeypatch):
    """The two ways to solve the network where both are precise, and the tensor turned with
    the axes of the sample."""
    spheres = HardcoreSpheres(radius=0.5, volume_fraction=0.15).generate(
        Domain(size=14.0, periodic=True), seed=5
    )
    network = pn.ParticleNetwork(spheres)
    for length in (0.06, 0.12):
        by_matrix = network.conductivity(length)
        with monkeypatch.context() as change:
            change.setattr(pn, "_STRONGEST", -1.0)
            by_star = network.conductivity(length)
        np.testing.assert_allclose(by_matrix.tensor, by_star.tensor, rtol=1e-7,
                                   atol=1e-7 * by_star.mean)  # fmt: skip
        assert np.linalg.eigvalsh(by_star.tensor).min() > 0
    c = spheres.spheres.centers[:, [2, 0, 1]]
    turned = PrimitiveUnion(spheres.domain, spheres=Spheres(c, spheres.spheres.radii))
    other = pn.ParticleNetwork(turned).conductivity(0.12).tensor
    np.testing.assert_allclose(other, by_matrix.tensor[np.ix_([2, 0, 1], [2, 0, 1])], rtol=1e-6,
                               atol=1e-7 * by_matrix.mean)  # fmt: skip


def test_gaps_of_all_the_images_against_brute_force():
    """Spheres of several sizes and rods longer than half the box: each pair once with each of
    its images, at the distance of the two axes less the radii."""
    rng = np.random.default_rng(7)
    size, reach = 2.0, 0.35
    n = 25
    centres = rng.random((n, 3)) * size
    radii = np.where(rng.random(n) < 0.2, 0.45, 0.05)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    half = np.where(radii < 0.1, 0.92, 0.0)[:, None]
    rods = PrimitiveUnion(
        Domain(size=size, periodic=True, origin=(1.0, -3.0, 0.5)),
        segments=Segments(centres - half * u + [1.0, -3.0, 0.5],
                          centres + half * u + [1.0, -3.0, 0.5], radii),
    )  # fmt: skip
    found = pn.particle_gaps(rods, reach)
    got = {}
    for (i, j), w, gap in zip(found.pairs, found.images, found.gaps, strict=True):
        key = (i, j, *w) if i < j or (i == j and tuple(w) > (0, 0, 0)) else (j, i, *(-w))
        assert key not in got
        got[tuple(int(k) for k in key)] = gap
    t = np.linspace(-1.0, 1.0, 1501)
    expected = {}
    shifts = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for i in range(n):
        for j in range(i, n):
            for w in shifts:
                if i == j and not tuple(w) > (0, 0, 0):
                    continue
                d = centres[j] + size * w - centres[i]
                if np.linalg.norm(d) > half[i, 0] + half[j, 0] + radii[i] + radii[j] + reach:
                    continue
                points = d + half[j] * t[:, None] * u[j]  # on j, to the segment of i
                s = np.clip(points @ u[i], -half[i], half[i])
                gap = np.linalg.norm(points - s[:, None] * u[i], axis=1).min() - radii[i] - radii[j]
                if gap <= reach:
                    expected[i, j, int(w[0]), int(w[1]), int(w[2])] = max(gap, 0.0)
    near = {k for k, v in expected.items() if abs(v - reach) < 1e-5}
    assert set(got) ^ set(expected) <= near
    assert len(expected) > 150 and sum(k[0] == k[1] for k in expected) >= 2
    for key in set(got) & set(expected):  # (the brute force samples one of the two axes)
        assert got[key] == pytest.approx(expected[key], abs=2e-6)
    some = found.below(0.1)
    assert len(some) == np.count_nonzero(found.gaps <= 0.1) and some.reach == 0.1


def test_electrodes():
    """A box that is not periodic: two spheres between two faces, three gaps in series; faces
    apart from the particles along the other axes; and the shares of the junctions."""
    radius, xi = 0.3, 0.05
    c = np.array([[0.4, 1.0, 1.0], [1.15, 1.0, 1.0]])
    domain = Domain(size=(2.0, 2.0, 2.0), periodic=False)
    micro = PrimitiveUnion(domain, spheres=Spheres(c, np.full(2, radius)))
    network = pn.ParticleNetwork(micro)
    gaps = np.array([0.1, 0.15, 0.55])
    np.testing.assert_allclose(network.critical_gaps(), [0.55, 0.7, 0.7], atol=1e-12)
    found = network.conductivity(xi)
    series = 1.0 / np.sum(np.exp(2.0 * gaps / xi))
    both = (2.0 / xi) * 0.7  # along y: two spheres side by side, each between two gaps of 0.7
    direct = np.exp(-2.0 * np.array([0.1, 0.55]) / xi)
    assert np.isnan(found.tensor[0, 1]) and len(direct) == 2
    # (the other ways through a single sphere: each from its two faces)
    far = np.exp(-2.0 * np.array([1.3, 0.85]) / xi)
    assert found.tensor[0, 0] == pytest.approx(series * 2.0 / 4.0, rel=10 * far.max() / series)
    assert found.tensor[1, 1] == pytest.approx(2 * 0.5 * math.exp(-both) * 2.0 / 4.0, rel=1e-9)
    shares = network.shares(xi)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-6)
    assert shares["spheres", "electrodes"] > 0.9


def test_penetrable_spheres():
    """Points, whose critical gap is the diameter of overlapping spheres at their threshold of
    percolation: the fraction η = 0.341889 (Lorenz & Ziff 2001)."""
    n, size = 6000, 10.0
    eta = []
    for seed in range(6):
        x = np.random.default_rng(seed).random((n, 3)) * size
        points = PrimitiveUnion(
            Domain(size=size, periodic=True), spheres=Spheres(x, np.full(n, 1e-9))
        )
        gaps = pn.ParticleNetwork(points).critical_gaps()
        eta.append(np.mean(gaps**3) * math.pi / 6.0 * n / size**3)
    assert np.mean(eta) == pytest.approx(0.341889, rel=0.05)


@pytest.mark.parametrize(
    "shape, ratio, fraction, tolerance",
    [
        ("sphere", 1.0, 0.1, 0.1),
        ("sphere", 1.0, 0.2, 0.2),
        ("spheroid", 0.1, 0.075, 0.1),
        ("spheroid", 10.0, 0.05, 0.15),
    ],
)
def test_critical_gaps_of_hard_particles(shape, ratio, fraction, tolerance):
    """The critical gaps of random packings against the fits of Ambrosetti et al. (2010) to
    theirs (relaxed; these are not)."""
    d = ratio ** (1.0 / 3.0) if ratio <= 1 else ratio ** (-2.0 / 3.0)  # of a largest dimension 1
    size = (1200 * math.pi / 6.0 * d**3 / fraction) ** (1.0 / 3.0)
    options = {} if shape == "sphere" else {"aspect_ratio": ratio}
    model = mg.models.Granular(
        shape=shape, diameter=d, packing="random", volume_fraction=fraction, **options
    )
    study = pn.network_study(model, Domain(size=size, periodic=True), [0.05], realizations=4)
    gap, error = study.critical_gap()
    formula = pn.critical_gap_formula(shape, fraction, ratio)
    assert gap == pytest.approx(formula, rel=tolerance) and error < 0.05 * gap


def test_critical_path():
    """The shorter the tunnelling length, the more the conductivity is that of the critical
    junction: ``-(ξ / 2) ln σ`` tends to the critical gap of each axis."""
    spheres = HardcoreSpheres(radius=0.5, volume_fraction=0.2).generate(
        Domain(size=12.0, periodic=True), seed=2
    )
    network = pn.ParticleNetwork(spheres)
    gaps = network.critical_gaps()
    for length in (1e-2, 1e-3, 1e-4):
        found = network.conductivity(length)
        assert np.all(np.isfinite(found.log10)) and np.all(found.prefactors < 1.0)
        effective = -0.5 * length * math.log(10) * found.log10
        np.testing.assert_allclose(effective, gaps, atol=4.0 * length)
    assert found.tensor[0, 0] == 0.0  # 10^-1700: below the smallest number, not its logarithm


def test_shares_are_the_sensitivities_to_each_kind_of_junction():
    """Spheres and rods of two models in one network: the shares add up to 1 and give the change
    of the conductivity with the conductance of each kind of junction."""
    domain = Domain(size=6.0, periodic=True)
    a = HardcoreSpheres(radius=0.3, volume_fraction=0.06).generate(domain, seed=1)
    b = mg.models.Granular(
        shape="rod", aspect_ratio=6.0, diameter=0.6, packing="random", volume_fraction=0.06
    ).generate(domain, seed=2)
    network = pn.ParticleNetwork([a, b])
    assert len(network) == len(a.spheres) + b.n_bodies and len(network.kind_names) == 2
    one, two = network.kind_names
    shares = network.shares(0.1)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-6)
    assert min(shares.values()) > 0
    table = np.ones((2, 2))
    table[0, 1] = table[1, 0] = 1.01
    changed = network.conductivity(0.1, conductance=table).mean
    rise = math.log(changed / network.conductivity(0.1).mean) / math.log(1.01)
    assert rise == pytest.approx(shares[one, two], abs=0.01)
    with pytest.raises(ValueError, match="symmetric table"):
        network.conductivity(0.1, conductance=[1.0, 2.0])


def test_curved_fibres_are_one_conductor_each():
    """The segments of a fibre are joined without a resistance: as many conductors as fibres, and
    a straight fibre cut in pieces conducts as one; fibres joined across the box are refused."""
    domain = Domain(size=2.0, periodic=True)
    fibres = CurvedFibers(radius=0.02, length=1.0, segments=10, volume_fraction=0.01).generate(
        domain, seed=0
    )
    network = pn.ParticleNetwork(fibres)
    assert len(network) == len(fibres.segments) == 10 * network.conductors

    rng = np.random.default_rng(3)
    u = rng.normal(size=(40, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    start = rng.random((40, 3)) * 2.0
    whole = PrimitiveUnion(domain, segments=Segments(start, start + 0.9 * u, np.full(40, 0.03)))
    cuts = np.linspace(0.0, 0.9, 5)
    first = np.mod(np.concatenate([start + t * u for t in cuts[:-1]]), 2.0)
    parts = np.concatenate([np.tile(t1 - t0, (40, 1)) * u for t0, t1 in
                            pairwise(cuts)])  # fmt: skip
    pieces = PrimitiveUnion(domain, segments=Segments(first, first + parts, np.full(160, 0.03)))
    one, many = pn.ParticleNetwork(whole), pn.ParticleNetwork(pieces)
    assert many.conductors == one.conductors == 40
    assert many.volume_fraction == pytest.approx(one.volume_fraction, rel=1e-9)
    np.testing.assert_allclose(many.critical_gaps(), one.critical_gaps(), atol=1e-9)
    # the pieces have a junction for each of their gaps, the whole fibre only for the least
    logs = many.conductivity(0.01).log10 - one.conductivity(0.01).log10
    assert np.all(logs > -1e-9) and np.all(logs < math.log10(4.0))

    line = Segments([[0.5, 1, 1], [1.5, 1, 1]], [[1.5, 1, 1], [2.5, 1, 1]], np.full(2, 0.1))
    with pytest.raises(ValueError, match="end to end"):
        pn.ParticleNetwork(PrimitiveUnion(domain, segments=line)).conductivity(0.1)


def test_study_of_realizations():
    """The same realizations for a seed, their errors, the rows of the table."""
    model = HardcoreSpheres(radius=0.5, volume_fraction=0.15)
    domain = Domain(size=8.0, periodic=True)
    done = []
    study = pn.network_study(model, domain, [0.05, 0.1], realizations=3, seed=4,
                             progress=done.append)  # fmt: skip
    again = pn.network_study(model, domain, 0.05, realizations=3, seed=4)
    np.testing.assert_array_equal(study.log10[:, :1], again.log10)
    assert done == pytest.approx([1 / 3, 2 / 3, 1.0]) and study.realizations == 3
    rows = study.rows()
    assert [r["tunnelling_length"] for r in rows] == [0.05, 0.1]
    each = study.critical_gaps.mean(axis=1)
    assert rows[0]["critical_gap"] == pytest.approx(each.mean())
    assert rows[0]["critical_gap_error"] == pytest.approx(each.std(ddof=1) / math.sqrt(3))
    assert rows[0]["log10_conductivity"] < rows[1]["log10_conductivity"]
    assert study.fractions.mean() == pytest.approx(0.15, abs=0.01)
    assert math.isnan(pn.network_study(model, domain, 0.05, realizations=1).critical_gap()[1])


def test_formulas_and_refusals():
    """The closed forms at the values read in the paper, the tunnelling length of the barriers,
    and what the network does not take."""
    assert pn.critical_gap_formula("sphere", 0.2) == pytest.approx(1.65 * 0.512 / (2.4 * 1.8))
    thin = pn.critical_gap_formula("spheroid", 0.05, 1e-3)
    assert thin == pytest.approx((0.15 * 1e-3 / 0.05) ** (4 / 3), rel=0.03)  # its dilute limit
    long = pn.critical_gap_formula("spherocylinder", 0.01, 100.0)
    assert long == pytest.approx(0.6 * 1e-4 / 0.01 / 1.08)
    for args in (("sphere", 0.05), ("spheroid", 0.1, 2.0), ("spherocylinder", 0.1, 0.05),
                 ("spheroid", 0.001, 10.0), ("cube", 0.1), ("sphere", 1.5)):  # fmt: skip
        with pytest.raises(ValueError):
            pn.critical_gap_formula(*args)
    assert pn.tunnelling_length(1.0) == pytest.approx(1.952e-10, rel=1e-3)
    assert pn.tunnelling_length(0.1, 0.25) == pytest.approx(2e-10 * math.sqrt(40) * 0.976, rel=1e-3)
    domain = Domain(size=4.0, periodic=True)
    gyroid = mg.models.TPMS(volume_fraction=0.3).generate(domain, seed=0)
    with pytest.raises(TypeError, match="exact shapes"):
        pn.ParticleNetwork(gyroid)
    nothing = pn.ParticleNetwork(PrimitiveUnion(domain))
    assert np.all(np.isinf(nothing.critical_gaps())) and nothing.conductivity(0.1).mean == 0.0
    network = pn.ParticleNetwork(_lattice()[0])
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            network.conductivity(bad)
    other = PrimitiveUnion(Domain(size=5.0, periodic=True))
    with pytest.raises(ValueError, match="same box"):
        pn.ParticleNetwork([_lattice()[0], other])


def test_command_line(tmp_path, capsys):
    """``morphogen particle-network``: a realization of a configuration or its geometry with
    the losses of each kind of junction, several realizations, the table and the JSON."""
    import csv
    import json

    from morphogen.cli import main

    path = tmp_path / "fillers.yaml"
    path.write_text(
        """model:
  type: granular
  packing: random
  volume_fraction: 0.12
  mixture:
    - {shape: plate, aspect_ratio: 0.1, diameter: 0.5, volume_share: 0.5}
    - {shape: sphere, diameter: 0.2, volume_share: 0.5}
domain: {size: 3.5, periodic: true}
seed: 3
"""
    )
    table = tmp_path / "rows.csv"
    command = ["particle-network", str(path), "--length", "0.01", "0.05"]
    assert main([*command, "--shares", "--json", "--table", str(table)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model"] == "granular" and out["particles"] == ["plate", "sphere"]
    assert out["volume_fraction"] == pytest.approx(0.12, abs=0.002)
    with open(table, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    shares = [float(v) for k, v in rows[1].items() if k.startswith("share")]
    assert len(shares) == 3 and sum(shares) == pytest.approx(1.0, abs=1e-5)
    from morphogen.config import load_config
    from morphogen.seeding import derive_seed

    cfg = load_config(path)
    micro = cfg.model.generate(cfg.domain, derive_seed(3, 0))
    again = pn.ParticleNetwork(micro).conductivity(0.05)
    assert out["rows"][1]["log10_conductivity_y"] == pytest.approx(again.log10[1], abs=1e-9)
    geometry = tmp_path / "one.json"
    geometry.write_text(json.dumps(micro.to_dict()))
    assert main(["particle-network", str(geometry), "--length", "0.05"]) == 0
    assert f"{again.log10[0]:.3f}" in capsys.readouterr().out
    assert main([*command, "--realizations", "3"]) == 0
    assert "3 realizations of seed 3" in capsys.readouterr().out
    assert main(["particle-network", str(geometry), "--length", "0.05", "--realizations", "2"])
