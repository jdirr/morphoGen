"""Strut structures with lost joints or struts (morphogen.lattices.damage) and the exact test
of their stability (morphogen.lattices.stability): the struts against Euler's and Engesser's
loads and a fine mesh, the damaged frames against frames rebuilt without the lost struts and
solved by the other beam models of the package, the moved loads against their resultants,
the mechanisms against the rank of the equilibrium matrix, the paths against cuts."""

import csv
import itertools
import json
import math

import numpy as np
import pytest

from morphogen.lattices import LoadedFrame, lattice_structure
from morphogen.lattices.analysis import BeamModel
from morphogen.lattices.buckling import (
    StrutFrame,
    beam_matrices,
    linear_buckling,
    section_stiffness,
)
from morphogen.lattices.conditions import fixed, force, gravity, moment, pinned
from morphogen.lattices.damage import (
    Hit,
    Limits,
    damage_check,
    joint_hits,
    strut_hits,
    support_paths,
)
from morphogen.lattices.stability import (
    SMALL,
    StrutAssembly,
    clamped_load,
    governing_cases,
    pinned_load,
    strut_terms,
)

EA, EI, GJ, GA, POLAR = 2.0, 0.03, 0.02, 1.1, 0.05


def _tower(seed=0, shape=(2, 2, 3), radius=0.06, sigma=0.12):
    """A tower of random nodes and radii, clamped at its foot: nodes, struts, radii."""
    rng = np.random.default_rng(seed)
    grid = np.array(list(itertools.product(*(range(k) for k in shape))), dtype=float)
    nodes = grid + sigma * rng.uniform(-1, 1, grid.shape)
    nodes[grid[:, 2] == 0, 2] = 0.0
    d = np.linalg.norm(grid[:, None] - grid[None], axis=2)
    i, j = np.nonzero(np.triu((d > 0) & (d < 1.5)))
    keep = grid[i, 2] + grid[j, 2] > 0
    struts = np.c_[i, j][keep]
    radii = radius * rng.uniform(0.7, 1.3, len(struts))
    return StrutFrame(nodes, struts, radii, 1000.0, 0.3, 1.0), grid[:, 2] == 0


def _loads(frame, root, cases=3, seed=1, size=1e-3):
    rng = np.random.default_rng(seed)
    f = size * rng.normal(size=(cases, frame.n_nodes, 6))
    f[:, :, 2] -= 2.0 * size
    f[:, root] = 0.0
    return f


def _without(frame, lost, kept):
    """The frame rebuilt without what is lost, and the index of its joints."""
    used = np.zeros(frame.n_nodes, dtype=bool)
    used[frame.struts[kept].ravel()] = True
    index = np.cumsum(used) - 1
    out = StrutFrame(
        frame.nodes[used], index[frame.struts[kept]], frame.radii[kept], frame.young[kept],
        frame.poisson[kept], frame.density[kept],
    )  # fmt: skip
    return out, used


# -- one strut -----------------------------------------------------------------------------------


@pytest.mark.parametrize("shear", [None, GA])
@pytest.mark.parametrize("load", [None, -1e-4, 1e-4, -0.2, 0.3, 40.0])
def test_a_strut_is_its_fine_mesh(shear, load):
    vector = np.array([0.4, -0.7, 0.9])
    length = np.linalg.norm(vector)
    terms = strut_terms([length], EA, EI, GJ, shear, None if load is None else [load], POLAR)
    strut = StrutAssembly([np.zeros(3), vector], [[0, 1]], np.ones((2, 6), dtype=bool))
    exact = np.zeros((12, 12))
    exact[np.ix_(strut.dofs, strut.dofs)] = strut.matrix(terms).toarray()
    np.testing.assert_allclose(strut.blocks(terms)[0], exact, atol=1e-13)
    fine = []
    for m in (16, 32):  # the consistent elements converge as h⁴ (h² with the shear)
        ke, kg = beam_matrices(
            np.repeat(vector[None] / m, m, 0), EA, EI, GJ, shear, np.full(m, load or 0.0), POLAR
        )
        k = np.zeros((6 * (m + 1),) * 2)
        for e in range(m):
            at = slice(6 * e, 6 * e + 12)
            k[at, at] += ke[e] + kg[e]
        ends = np.r_[0:6, 6 * m : 6 * m + 6]
        inside = np.setdiff1d(np.arange(6 * (m + 1)), ends)
        condensed = k[np.ix_(ends, ends)] - k[np.ix_(ends, inside)] @ np.linalg.solve(
            k[np.ix_(inside, inside)], k[np.ix_(inside, ends)]
        )
        fine.append(abs(condensed - exact).max() / abs(exact).max())
    assert fine[1] < 1e-3 * (1 + abs(load or 0.0))
    assert fine[1] < 0.3 * fine[0] or fine[1] < 1e-9


def test_the_expansion_meets_the_closed_form():
    for sign, shear in itertools.product((-1, 1), (None, GA)):
        below, above = (
            strut_terms([1.0], EA, EI, GJ, shear, [sign * EI * (f * SMALL) ** 2], POLAR)
            for f in (1 - 1e-7, 1 + 1e-7)
        )
        np.testing.assert_allclose(below, above, rtol=3e-8)


@pytest.mark.parametrize("shear", [None, GA])
def test_euler_engesser_and_the_clamped_strut(shear):
    """A strut with pinned ends loses its stiffness in rotation at Euler's load (with the
    shear: Engesser's), a clamped one its own at four times that, a cantilever at a quarter."""
    length = 1.7

    def ends(load):
        t = strut_terms([length], EA, EI, GJ, shear, [-load])[0]
        # [[c, f], [f, c]] of the pinned strut; [[a, -b], [-b, c]] of the cantilever
        return t[4] ** 2 - t[5] ** 2, t[2] * t[4] - t[3] ** 2

    euler = float(pinned_load(length, EI, shear))
    p = np.pi**2 * EI / length**2
    assert euler == pytest.approx(p if shear is None else p / (1 + p / shear))
    assert ends(euler * (1 - 1e-6))[0] > 0 > ends(euler * (1 + 1e-6))[0]
    quarter = float(pinned_load(2 * length, EI, shear))
    assert ends(quarter * (1 - 1e-6))[1] > 0 > ends(quarter * (1 + 1e-6))[1]
    clamped = float(clamped_load(length, EI, shear))
    assert clamped == pytest.approx(float(pinned_load(length / 2, EI, shear)))
    low, high = (
        strut_terms([length], EA, EI, GJ, shear, [-clamped * f])[0, 4] for f in (1 - 1e-6, 1 + 1e-6)
    )
    assert low < -1e3 and high > 1e3  # the pole


def test_energies_and_forces_are_those_of_the_matrix():
    frame, root = _tower()
    a = StrutAssembly(frame.nodes, frame.struts, np.repeat(~root[:, None], 6, axis=1))
    n = np.random.default_rng(0).normal(size=frame.n_struts) * 1e-3
    section = section_stiffness(frame.radii, 0 * frame.radii, frame.young, frame.poisson)
    terms = strut_terms(a.lengths, *section[:4], n, section[4])
    k = a.matrix(terms)
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(2, a.size))
    u, v = a.motion(x), a.motion(y)
    assert np.sum(a.products(u, v) * terms) == pytest.approx(x @ k @ y)
    forms = a.energy_forms(np.array([u, v]))
    for i, j in itertools.product(range(2), repeat=2):
        np.testing.assert_allclose(forms[i, j], a.products((u, v)[i], (u, v)[j]), rtol=1e-12)
    np.testing.assert_allclose(a.loads(a.resisting(terms, u)), k @ x, rtol=1e-10)
    factors = a.factorize(terms)
    np.testing.assert_allclose(factors.solve(k @ np.c_[x, y]), np.c_[x, y], rtol=1e-7)


# -- the stability of frames ---------------------------------------------------------------------


@pytest.mark.parametrize(("ends", "part"), [("free", 0.25), ("clamped", 4.0), ("pinned", 1.0)])
def test_columns(ends, part):
    length, r = 2.0, 0.02
    frame = StrutFrame([[0, 0, 0], [0, 0, length]], [[0, 1]], r, 1.0, 0.3, 1.0)
    held = np.zeros((2, 6), dtype=bool)
    held[0] = True
    if ends == "clamped":
        held[1] = [1, 1, 0, 1, 1, 1]
    if ends == "pinned":
        held[0, 3:5] = False
        held[1, :2] = True
    load = np.zeros((2, 3))
    load[1, 2] = -1e-6
    model = LoadedFrame(frame, held, load)
    _, ei, _, ga, _ = section_stiffness(r, 0.0, 1.0, 0.3)
    p = part * np.pi**2 * ei / length**2
    value, case = model.critical_factor()
    assert value == pytest.approx(p / (1 + p / ga) * 1e6, rel=2e-4) and case == 0
    mode = model.buckling_mode(model.whole.force[0], value)
    assert np.abs(mode).max() == pytest.approx(1.0)
    pulled = LoadedFrame(frame, held, -load)
    assert pulled.critical_factor() == (math.inf, -1)


def test_critical_factors_are_those_of_the_eigenvalue_problem():
    frame, root = _tower()
    f = _loads(frame, root)
    model = LoadedFrame(frame, root, f)
    res = model.whole
    for c, case in enumerate(model.governing):
        alone = LoadedFrame(frame, root, f[case])
        value, _ = alone.critical_factor()
        conditions = [fixed({"nodes": np.flatnonzero(root)})] + [
            make({"nodes": [j]}, f[case, j, part])
            for j in np.flatnonzero(~root)
            for make, part in ((force, slice(0, 3)), (moment, slice(3, 6)))
        ]
        mesh = linear_buckling(frame, conditions, modes=1, elements=8, joints="none")
        assert value == pytest.approx(mesh.factors[0], rel=3e-3)
        assert not len(model.unstable_cases(res.force, value * (1 - 1e-6), among=[c]))
        assert len(model.unstable_cases(res.force, value * 1.001, among=[c])) == 1
    factors = [LoadedFrame(frame, root, g).critical_factor()[0] for g in f]
    value, case = model.critical_factor()
    assert value == pytest.approx(min(factors), rel=3e-4)
    assert model.governing[case] == int(np.argmin(factors))


def test_groups_of_cases_give_the_verdict_of_each():
    frame, root = _tower(3)
    model = LoadedFrame(frame, root, _loads(frame, root, cases=12, seed=5))
    n = model.whole.force
    value, _ = model.critical_factor()
    found = set()
    for factor in (0.9 * value, 1.2 * value, 2.0 * value, 4.0 * value):
        groups = model.unstable_cases(n, factor)
        each = [c for c in range(len(n)) if len(model.unstable_cases(n, factor, among=[c]))]
        assert list(groups) == each
        found.add(len(each))
        first = model.unstable_cases(n, factor, first=True)
        assert len(first) == bool(each) and set(first) <= set(each)
    assert len(found) >= 3


# -- the load cases ------------------------------------------------------------------------------


@pytest.mark.parametrize("sigma", [0.0, 0.12])
def test_critical_modes(sigma):
    """The critical factor of a case with its mode, from any guess or from the mode of another
    case, is that of the bisection, whole and damaged; so for a regular tower, whose modes come
    in pairs. The frame resists the mode no longer, and any other motion longer than it."""
    frame, root = _tower(3, shape=(2, 2, 4), sigma=sigma)
    if sigma == 0.0:
        frame = StrutFrame(frame.nodes, frame.struts, 0.06, 1000.0, 0.3, 1.0)
    f = _loads(frame, root, cases=3, size=2e-5)
    f[:, :, 2] -= 1e-3
    model = LoadedFrame(frame, root, f)
    start = None
    for state in (None, model.damaged(joint_hits(model)[2])):
        response = model.respond(state)
        for c, n in enumerate(response.force):
            one = type(response)(*(v[[c] * len(v)] for v in (  # (every case this one)
                response.motion, response.force, response.torque, response.moment,
                response.stress)))  # fmt: skip
            value, _ = model.critical_factor(one, state, tolerance=1e-8)
            found = [model.buckling_pair(n, k * value, state) for k in (0.5, 0.999999, 1.2, 9)]
            if start is not None:
                found.append(model.buckling_pair(n, value, state, start=start))
            for factor, mode in found:
                assert factor == pytest.approx(value, rel=1.5e-6)
                assert model.mode_factor(n, mode, state) == pytest.approx(factor, rel=2e-6)
                terms = [model.strut_terms(k * n) for k in (factor, 0.0)]
                keep = None if state is None else state.kept
                left = [model.assembly.resisting(t, mode, keep)[~root] for t in terms]
                left = [np.abs(v).max() for v in left]  # (the foot holds what it must)
                assert left[0] < 1e-4 * left[1]
            start = found[0][1]
            other = np.where(root[:, None], 0.0, np.random.default_rng(c).normal(size=start.shape))
            assert model.mode_factor(n, other, state) > value


def test_cases_inside_the_hull_change_nothing():
    rng = np.random.default_rng(2)
    corners = rng.normal(size=(5, 12))
    weights = rng.dirichlet(np.ones(6), size=20)[:, :5]  # the sixth: no load
    inside = weights @ corners
    loads = np.vstack([inside[:10], corners, inside[10:]])
    np.testing.assert_array_equal(governing_cases(loads), np.arange(10, 15))
    twice = np.vstack([corners, corners[2]])
    assert len(governing_cases(twice)) == 5
    np.testing.assert_array_equal(governing_cases(np.zeros((2, 3))), [0, 1])


def test_the_governing_cases_hold_the_worst_of_every_damaged_state():
    frame, root = _tower()
    f = _loads(frame, root, cases=4)
    mixed = np.random.default_rng(0).dirichlet(np.ones(5), size=9)[:, :4]
    every = np.concatenate([np.einsum("ck,knd->cnd", mixed, f), f])
    few, many = LoadedFrame(frame, root, f), LoadedFrame(frame, root, every)
    assert list(many.governing) == [9, 10, 11, 12]
    many.governing = np.arange(len(every))  # all of them all the same
    for hit in joint_hits(few)[:4]:
        a, b = few.damaged(hit), many.damaged(hit)
        ra, rb = few.respond(a), many.respond(b)
        assert ra.stress.max() == pytest.approx(rb.stress.max())
        assert np.abs(ra.motion).max() == pytest.approx(np.abs(rb.motion).max())
        assert few.critical_factor(ra, a)[0] == pytest.approx(
            many.critical_factor(rb, b)[0], rel=3e-4
        )


# -- the damaged frames --------------------------------------------------------------------------


def _solved(frame, root, loads):
    """The motion and the axial forces of a frame, its stiffness that of the other beam model
    (from the flexibility of the struts), dense."""
    model = BeamModel(
        frame.nodes, frame.struts, frame.radii, young=frame.young, poisson=frame.poisson,
        joints="none",
    )  # fmt: skip
    free = np.flatnonzero(np.repeat(~root, 6))
    u = np.zeros(6 * frame.n_nodes)
    stiffness = model.stiffness().toarray()[np.ix_(free, free)]
    u[free] = np.linalg.solve(stiffness, loads.ravel()[free])
    u = u.reshape(-1, 6)
    d = u[frame.struts[:, 1], :3] - u[frame.struts[:, 0], :3]
    stretch = np.einsum("ij,ij->i", d, model.vectors) / model.lengths
    return u, frame.young * np.pi * frame.radii**2 / model.lengths * stretch


@pytest.mark.parametrize("seed", [0, 1])
def test_damaged_frames_are_the_rebuilt_ones(seed):
    frame, root = _tower(seed)
    f = _loads(frame, root)
    model = LoadedFrame(frame, root, f)
    hits = [*joint_hits(model), *strut_hits(model)[::5], Hit((5,), (20, 21)), Hit((5, 9))]
    worst = 0.0
    for hit in hits:
        state = model.damaged(hit, transfer="lost" if hit.struts else "neighbours")
        res = model.respond(state)
        small, used = _without(frame, state.lost, state.kept)
        for c in (0, len(model.governing) - 1):
            u, n = _solved(small, root[used], state.loads[c][used])
            worst = max(
                worst,
                abs(res.motion[c][used] - u).max() / abs(u).max(),
                abs(res.force[c][state.kept] - n).max() / abs(n).max(),
            )
        assert not res.motion[:, state.lost].any() and not res.force[:, ~state.kept].any()
    assert worst < 1e-7


def test_the_columns_of_a_large_frame_are_solved_for(monkeypatch):
    frame, root = _tower()
    f = _loads(frame, root)
    dense = LoadedFrame(frame, root, f)
    monkeypatch.setattr("morphogen.lattices.damage.DENSE", 0)
    large = LoadedFrame(frame, root, f)
    monkeypatch.setattr("morphogen.lattices.stability.WIDE", 0)
    sparse = LoadedFrame(frame, root, f)
    hit = joint_hits(dense)[3]
    want = dense.respond(dense.damaged(hit)).motion
    for other in (large, sparse):
        assert other._flexible is None
        got = other.respond(other.damaged(hit)).motion
        np.testing.assert_allclose(got, want, atol=1e-8 * abs(want).max())
    assert sparse.critical_factor()[0] == pytest.approx(dense.critical_factor()[0], rel=1e-9)


def test_moved_loads_keep_their_force_and_moment():
    frame, root = _tower()
    model = LoadedFrame(frame, root, _loads(frame, root))
    nodes = frame.nodes

    def resultant(f):
        couple = np.cross(nodes[None], f[:, :, :3]).sum(axis=1) + f[:, :, 3:].sum(axis=1)
        return np.hstack([f[:, :, :3].sum(axis=1), couple])

    before = resultant(model.loads[model.governing])
    for hit in joint_hits(model):
        state = model.damaged(hit)
        np.testing.assert_allclose(resultant(state.loads), before, atol=1e-15)
        assert not state.loads[:, state.lost].any()
        lost = model.damaged(hit, transfer="lost").loads
        assert abs(resultant(lost) - before).max() > 1e-5


def test_what_hangs_from_nothing_is_lost_too():
    """A chain beyond the lost joint goes with it; joints with too few struts go if asked."""
    nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, 1], [0.3, 0.3, 2], [0.3, 0.3, 3]]
    struts = [[0, 3], [1, 3], [2, 3], [3, 4], [4, 5]]
    frame = StrutFrame(nodes, struts, 0.05, 1000.0, 0.3, 1.0)
    root = np.arange(6) < 3
    f = np.zeros((6, 3))
    f[5, 0] = 1e-3
    model = LoadedFrame(frame, root, f)
    state = model.damaged(Hit((4,)), transfer="lost")
    assert list(np.flatnonzero(state.lost)) == [4, 5] and list(state.kept) == [1, 1, 1, 0, 0]
    state = model.damaged(Hit((), (4,)), least=3)
    assert list(np.flatnonzero(state.lost)) == [4, 5]  # one strut left at the joint 4
    # the loads of the joint 3, were it lost alone, would go to the supports
    assert model.damaged(Hit((3,))).loads[:, root].any()
    line = StrutFrame(np.array(nodes)[3:], [[0, 1], [1, 2]], 0.05, 1000.0, 0.3, 1.0)
    with pytest.raises(ValueError, match="three joints"):
        LoadedFrame(line, root[2:5], f[3:]).damaged(Hit((2,)))


def test_a_support_left_without_struts():
    """A pinned support whose only strut is lost has nothing left to turn: the two others
    still carry the load of their joint, in equilibrium, and a load on it is its own."""
    nodes = [[-1, 1, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]]
    frame = StrutFrame(nodes, [[0, 3], [1, 3], [2, 3]], 0.02, 1000.0, 0.3, 1.0)
    held = np.zeros((4, 6), dtype=bool)
    held[:3, :3], held[3, 2] = True, True
    f = np.zeros((2, 4, 3))
    f[:, 3, 1] = -1e-4
    f[1, 0, 0] = 1.0  # a load on the support itself
    model = LoadedFrame(frame, held, f)
    state = model.damaged(Hit((), (0,)))
    assert list(state.lost) == [True, False, False, False]
    motion = model.respond(state).motion
    assert np.allclose(motion[:, 3, 1], -1e-4 / (1000 * np.pi * 0.02**2), rtol=1e-2)
    assert not motion[:, 0].any()
    report = damage_check(frame, held, f, hits="struts", limits=Limits(stress=1.0))
    assert not any("free" in r or "mechanism" in r for h in range(3) for r in report.reasons(h))


def test_a_frame_that_its_loss_frees():
    """Two struts hinged at the ground and tied at the top: without the tie, they swing."""
    nodes = [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]]
    frame = StrutFrame(nodes, [[0, 1], [1, 2], [2, 3]], 0.05, 1000.0, 0.3, 1.0)
    held = np.zeros((4, 6), dtype=bool)
    held[[0, 3], :3] = True
    held[0, [3, 5]] = True
    f = np.zeros((4, 3))
    f[1, 0] = 1e-3
    report = damage_check(
        frame, held, f, limits=Limits(displacement=1e3), hits="struts", transfer="lost"
    )
    assert report.reasons(1) == ["mechanism"] and report.fails[1]
    assert report.critical()[0]["severity"] == math.inf
    with pytest.raises(ValueError, match="free to move"):
        LoadedFrame(StrutFrame(nodes[:2], [[0, 1]], 0.05, 1.0, 0.3, 1.0), held[:2], f[:2]).whole


# -- the graph -----------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 4])
def test_mechanisms_are_the_rank_of_the_truss(seed):
    frame, root = _tower(seed)
    thin = np.random.default_rng(seed).random(frame.n_struts) < 0.5
    thin[:8] = True
    frame = StrutFrame(frame.nodes, frame.struts[thin], 0.05, 1000.0, 0.3, 1.0)
    f = np.zeros((frame.n_nodes, 3))
    f[frame.struts[-1, 1]] = 1e-3
    model = LoadedFrame(frame, root, f)
    b = np.zeros((3 * frame.n_nodes, frame.n_struts))
    e = (frame.nodes[frame.struts[:, 1]] - frame.nodes[frame.struts[:, 0]]) / model.lengths[:, None]
    for k, (i, j) in enumerate(frame.struts):
        b[3 * i : 3 * i + 3, k], b[3 * j : 3 * j + 3, k] = -e[k], e[k]
    free = np.repeat(~root & model.used, 3)
    counts = [model.mechanisms()]
    assert counts[0] == free.sum() - np.linalg.matrix_rank(b[free])
    for hit in joint_hits(model) + strut_hits(model)[::4]:
        state = model.damaged(hit, transfer="lost")
        left = free & np.repeat(~state.lost, 3)
        rank = np.linalg.matrix_rank(b[np.ix_(left, state.kept)])
        counts.append(model.mechanisms(state))
        assert counts[-1] == left.sum() - rank
    assert max(counts) > min(counts)


def test_paths_without_a_common_strut():
    """A joint on two legs and a chain behind it: two routes, then one (Menger)."""
    nodes = [[0, 0, 0], [1, 0, 0], [0.5, 0, 1], [0.5, 0, 2], [1.5, 0, 1]]
    struts = [[0, 2], [1, 2], [2, 3], [1, 4], [2, 4], [3, 4]]
    frame = StrutFrame(nodes, struts, 0.05, 1000.0, 0.3, 1.0)
    f = np.zeros((5, 3))
    f[3, 0] = 1e-3
    model = LoadedFrame(frame, np.arange(5) < 2, f)
    np.testing.assert_array_equal(support_paths(model), [-1, -1, 3, 2, 3])
    state = model.damaged(Hit((4,)), transfer="lost")
    np.testing.assert_array_equal(support_paths(model, state), [-1, -1, 2, 1, -1])

    def cut(joint):  # the fewest struts whose loss parts the joint from the supports
        for k in range(len(struts)):
            for some in itertools.combinations(range(len(struts)), k):
                if model.damaged(Hit((), some), transfer="lost").lost[joint] if some else False:
                    return k

    assert [cut(j) for j in (2, 3, 4)] == [3, 2, 3]


# -- the report ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def beam():
    lattice = lattice_structure((3, 1, 1), 10.0, ("cubic", "bcc"), 0.6)
    tip = {"plane": {"x": "max"}}
    cases = [[force(tip, [0, 0, -90.0])], [force(tip, [0, 40.0, 0])], [force(tip, [-300.0, 0, 0])]]
    return lattice, [fixed({"plane": {"x": "min"}})], cases, {"young": 70e3, "poisson": 0.33}


def test_report_of_a_lattice(beam, tmp_path):
    lattice, supports, cases, material = beam
    limits = {"stress": 250.0, "factor": 1.5, "displacement": 2.0, "where": {"plane": {"x": "max"}}}
    heard = []
    report = damage_check(
        lattice, supports, cases, material, limits=limits, factors=True,
        progress=lambda x, m: heard.append(x),
    )  # fmt: skip
    frame = report.frame
    assert report.n_hits == lattice.n_nodes - 4 == len(heard) and heard[-1] == 1.0
    assert report.whole["stable"] and 0 < report.fails.sum() < report.n_hits
    # each number against the state taken apart
    worst = report.critical()[0]
    h = next(i for i, x in enumerate(report.hits) if x.name == worst["name"])
    state = frame.damaged(report.hits[h])
    res = frame.respond(state)
    assert worst["stress"] == pytest.approx(res.stress.max())
    c = list(frame.governing).index(worst["stress_case"])
    assert res.stress[c, worst["stress_strut"]] == pytest.approx(worst["stress"])
    assert worst["factor"] == pytest.approx(frame.critical_factor(res, state)[0])
    # the verdict without the factors is the same
    quick = damage_check(frame, limits=limits)
    np.testing.assert_array_equal(quick.fails, report.fails)
    np.testing.assert_array_equal(quick.stable, report.factor >= 1.5)
    assert np.isnan(quick.factor).all() and np.isfinite(quick.severity()).all()
    s = report.summary()
    assert s["fail"] == report.fails.sum() and s["factor"] == pytest.approx(report.factor.min())
    path = report.write_csv(tmp_path / "hits.csv")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == report.n_hits and float(rows[h]["stress"]) == worst["stress"]


def test_struts_and_neighbourhoods(beam):
    lattice, supports, cases, material = beam
    frame = LoadedFrame(lattice, supports, cases, material)
    limits = Limits(displacement=1.0, component="z", where={"plane": {"x": "max"}})
    report = damage_check(frame, limits=limits, hits="struts", mechanisms=False)
    assert report.n_hits == lattice.n_struts and (report.mechanisms == -1).all()
    u = frame.whole.motion[:, lattice.nodes[:, 0] > 29.99, 2]
    assert report.whole["displacement"] == pytest.approx(np.abs(u).max())
    wide = joint_hits(frame, radius=10.5, joints=[9])
    assert len(wide) == 1 and len(wide[0].joints) > 3 and wide[0].joints[0] == 9
    assert not frame.supported[list(wide[0].joints)].any()


def test_plots(beam):
    pytest.importorskip("matplotlib")
    lattice, supports, cases, material = beam
    frame = LoadedFrame(lattice, supports, cases, material)
    for hits in ("joints", "struts"):
        ax = damage_check(frame, limits={"stress": 250.0}, hits=hits, mechanisms=False).plot()
        ax.figure.canvas.draw()


def test_resized_frames(beam):
    lattice, supports, cases, material = beam
    frame = LoadedFrame(lattice, supports, cases, material)
    assert frame.whole.stress.any()  # computed for the first sections
    thick = frame.resized(1.2 * frame.frame.radii)
    fresh = LoadedFrame(thick.frame, frame.held, frame.loads)
    np.testing.assert_allclose(thick.whole.stress, fresh.whole.stress, rtol=1e-9)
    assert thick.volume() == pytest.approx(1.44 * frame.volume())
    tubes = StrutFrame(
        frame.frame.nodes, frame.frame.struts, 0.6, 70e3, 0.33, 2.0, bores=0.3
    )  # fmt: skip
    tubes = LoadedFrame(tubes, frame.held, frame.loads)
    assert tubes.mass() == pytest.approx(0.75 * 2.0 * np.pi * 0.36 * tubes.lengths.sum())
    np.testing.assert_allclose(tubes.resized(1.2).frame.bores, 0.6)


def test_wrong_arguments(beam):
    lattice, supports, cases, material = beam
    frame = LoadedFrame(lattice, supports, cases, material)
    for build, message in (
        (lambda: damage_check(lattice, limits={"stress": 1.0}), "supports and the load"),
        (lambda: damage_check(frame, limits={}), "at least one"),
        (lambda: damage_check(frame, limits={"stress": 1.0}, hits="cells"), "joints, struts"),
        (lambda: Limits(stress=-1.0), "stress"),
        (lambda: Limits(stress=1.0, component="w"), "component"),
        (lambda: Hit(), "at least one"),
        (lambda: frame.damaged(Hit((10**6,))), "indices"),
        (lambda: frame.damaged(Hit((8,)), transfer="away"), "transfer"),
        (lambda: LoadedFrame(lattice, supports, [gravity([0, 0, -1])], material), "gravity"),
        (lambda: LoadedFrame(lattice, cases[0], cases, material), "supports"),
        (lambda: LoadedFrame(lattice, [], cases, material), "nothing holds"),
        (lambda: LoadedFrame(lattice, supports, np.zeros((16, 3)), material), "cases"),
        (lambda: LoadedFrame(lattice, np.zeros(3, bool), cases, material), "mask"),
        (lambda: LoadedFrame(lattice, [pinned({"box": [[90] * 3, [99] * 3]})], cases, material),
         "selects no"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            build()


def test_a_configuration(tmp_path, capsys):
    """The damage, the sizing and the resistance of ``morphogen lattice``: the files, and the
    sized structure checked again."""
    from morphogen.cli import main
    from morphogen.config import ConfigError
    from morphogen.lattices import StrutNetwork
    from morphogen.lattices.run import load_lattice_config
    from morphogen.lattices.structure import LatticeStructure

    ends = [{"plane": {"x": "min"}}, {"plane": {"x": "max"}}]
    load = {"type": "force", "where": ends[1], "value": [0, 0, -20]}
    config = {
        "lattice": {"cells": [2, 1, 1], "cell_size": 5.0, "families": ["bcc", "cubic"],
                    "radius": [0.4, 0.3]},
        "material": {"young": 2500.0, "poisson": 0.35, "density": 1e-9},
        "units": "MPa mm",
        "analysis": {"conditions": [{"type": "pinned", "where": ends[0]}, load]},
        "damage": {"limits": {"stress": 20.0, "factor": 1.5}, "hits": "struts"},
        "sizing": {"bounds": [0.1, 2.0], "ratio": 4, "hits": "struts"},
        "resistance": {"electrodes": {"ends": ends}, "resistivity": 1.7e-3},
        "outputs": {"directory": str(tmp_path / "out")},
    }  # fmt: skip
    path = tmp_path / "lattice.json"
    path.write_text(json.dumps(config))
    assert main(["lattice", str(path)]) == 0
    text = capsys.readouterr().out
    assert "losses miss a limit" in text and "sizing (programming)" in text
    out = tmp_path / "out"
    found = json.loads((out / "lattice.json").read_text())
    n = found["structure"]["struts"]
    assert found["damage"]["hits"] == n
    sized = LatticeStructure.load(out / "sized.json")
    cfg = load_lattice_config(config)
    again = damage_check(sized, cfg.sizing["supports"], cfg.sizing["cases"], cfg.material,
                         limits=cfg.sizing["limits"], hits="struts", units="MPa mm")  # fmt: skip
    assert found["sizing"]["fail"] == 0 and not again.fails.any()
    assert again.severity().max() == pytest.approx(1.0, abs=1e-3)
    rows = list(csv.DictReader((out / "resistance.csv").open()))
    net = StrutNetwork(cfg.structure, [ends], resistivity=1.7e-3)
    assert [float(r["change ends"]) for r in rows] == pytest.approx(net.changes[0], rel=1e-6)
    for name in ("damage.csv", "damage.png", "sized.png", "resistance.png"):
        assert (out / name).stat().st_size > 0
    for section, wrong, words in (
        ("damage", {"limits": {}}, "at least one"),
        ("damage", {"limits": {"stress": 1.0}, "hits": "cells"}, "joints or struts"),
        ("sizing", {"bounds": [0.1, 1.0], "limits": {"stress": 1.0}, "cases": [[]]}, "forces"),
        ("resistance", {}, "electrodes"),
    ):
        with pytest.raises(ConfigError, match=words):
            load_lattice_config({**config, section: wrong})
    free = {**config, "analysis": {"conditions": [load]}}
    with pytest.raises(ConfigError, match="fixed or pinned"):
        load_lattice_config(free)
