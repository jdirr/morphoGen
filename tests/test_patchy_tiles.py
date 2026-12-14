"""Patchy tiles (Lin et al. 2026): the forces of the beads, the Langevin dynamics of rigid
tiles (energy, equipartition, diffusion, a dimer that melts), the model and its implicit
functions, and the designs counted up to rotations (Burnside's lemma)."""

import itertools
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.design import canonical_design, count_designs, edge_codes, parse_design
from morphogen.design.patches import patch_designs, site_permutations
from morphogen.kernels import patchy as K
from morphogen.models.patchy import PatchyTiles, union_area


def _tile(code: str, p: float):
    return K.tile_beads(parse_design(code), p)


def _world(pos, ang, off):
    """The beads of the tiles (n x nb x 2)."""
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    x = c * off[None, :, 0] - s * off[None, :, 1]
    y = s * off[None, :, 0] + c * off[None, :, 1]
    return pos[:, None, :] + np.stack([x, y], axis=-1)


def _lj(r, eps=1.0, rc=K.CUTOFF):
    """The truncated and shifted Lennard-Jones potential (sigma = 1)."""
    return 4 * eps * (r**-12 - r**-6 - rc**-12 + rc**-6) if r < rc else 0.0


def _psi(pos, box, k):
    """The mean over the tiles of |psi_k| of their k nearest neighbours."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.mod(pos, box), boxsize=box)
    _, idx = tree.query(np.mod(pos, box), k=k + 1)
    v = pos[idx[:, 1:]] - pos[:, None, :]
    v -= box * np.round(v / box)
    theta = np.arctan2(v[..., 1], v[..., 0])
    return float(np.abs(np.exp(1j * k * theta).mean(axis=1)).mean())


# -- the geometry of a tile ------------------------------------------------------------------


def test_sites_go_clockwise_from_the_top_edge():
    """Code 4 of an edge is its first site met clockwise, the patches stand (1 + p) from the
    centre: the top edge from left to right, then the right edge from top to bottom."""
    off, patch = _tile("4000", 0.3)
    assert np.allclose(off[patch], [[-1.0, 1.3]])
    off, patch = _tile("0100", 0.7)  # the last site of the right edge: its bottom
    assert np.allclose(off[patch], [[1.7, -1.0]])
    off, patch = _tile("0040", 0.1)  # the first site of the bottom edge: its right end
    assert np.allclose(off[patch], [[1.0, -1.1]])
    off, patch = _tile("0004", 0.5)  # the first site of the left edge: its bottom end
    assert np.allclose(off[patch], [[-1.5, -1.0]])
    assert len(off) == 10 and np.sum(~patch) == 9
    # at p = 1/2 the patch centre lies on the edge: half of it stands out (Lin et al., Fig. 1a)
    assert np.allclose(np.abs(K.site_positions(0.5)).max(axis=1), 1.5)
    assert np.array_equal(parse_design("6461"), parse_design("110100110001"))
    assert edge_codes(parse_design("110100110001")) == "6461"
    for bad in ("8000", "123", "1" * 11, "x000"):
        with pytest.raises(ValueError, match="design"):
            parse_design(bad)


def test_union_area_against_closed_forms():
    r = 0.5
    assert union_area([[0.0, 0.0]], r) == pytest.approx(math.pi * r * r, rel=1e-12)
    d = 0.6
    lens = 2 * r * r * math.acos(d / (2 * r)) - 0.5 * d * math.sqrt(4 * r * r - d * d)
    assert union_area([[0.0, 0.0], [d, 0.0]], r) == pytest.approx(2 * math.pi * r * r - lens)
    # touching discs, and a ring of discs around a hole (Monte Carlo, 2e6 points)
    assert union_area(K.core_positions(), r) == pytest.approx(9 * math.pi * r * r, rel=1e-12)
    angles = np.linspace(0.0, 2 * math.pi, 10, endpoint=False)
    ring = 1.2 * np.column_stack([np.cos(angles), np.sin(angles)])
    pts = np.random.default_rng(0).uniform(-2.0, 2.0, (2_000_000, 2))
    inside = np.min(np.linalg.norm(pts[:, None, :] - ring[None], axis=2), axis=1) < r
    assert union_area(ring, r) == pytest.approx(16.0 * inside.mean(), abs=0.02)


# -- forces and dynamics ---------------------------------------------------------------------


def test_forces_and_torques_are_minus_the_gradient_of_the_energy():
    off, patch = _tile("7777", 0.4)
    pos = np.array([[5.0, 5.0], [5.0, 9.05], [9.1, 5.4]])
    ang = np.array([0.05, -0.1, 0.12])
    box = (16.0, 15.0)
    force, torque, energy = K.forces(pos, ang, off, patch, box)
    assert energy < 0.0  # patches bonded
    h = 1e-6
    for i in range(3):
        for a in range(2):
            up, down = pos.copy(), pos.copy()
            up[i, a] += h
            down[i, a] -= h
            fd = -(K.forces(up, ang, off, patch, box)[2] - K.forces(down, ang, off, patch, box)[2])
            assert force[i, a] == pytest.approx(fd / (2 * h), abs=1e-5)
        up, down = ang.copy(), ang.copy()
        up[i] += h
        down[i] -= h
        fd = -(K.forces(pos, up, off, patch, box)[2] - K.forces(pos, down, off, patch, box)[2])
        assert torque[i] == pytest.approx(fd / (2 * h), abs=1e-5)
    assert np.allclose(force.sum(axis=0), 0.0, atol=1e-10)  # actions and reactions
    # the same energy through the periodic boundary, in a small box (every pair)
    shifted = np.mod(pos + np.array([10.0, 12.0]), box)
    assert K.forces(shifted, ang, off, patch, box)[2] == pytest.approx(energy, rel=1e-10)
    small = K.forces(pos[:2] - np.array([0.0, 2.0]), ang[:2], off, patch, (6.5, 6.5))
    assert np.isfinite(small[2])


def test_the_energy_is_kept_without_thermostat():
    off, patch = _tile("2222", 0.5)
    res = K.simulate(off, patch, 30, (32.0, 32.0), steps=(4000, 0, 0), temperatures=(0.6, 0.6,
                     0.6), damping=0.0, timestep=0.005, seed=3, record=100)  # fmt: skip
    total = res["potential"] + res["translational"] + res["rotational"]
    assert np.ptp(total) < 2e-3 * max(1.0, np.mean(res["translational"]))
    # placed apart: no two beads of different tiles closer than sigma at the start
    start = K.simulate(off, patch, 30, (32.0, 32.0), steps=(0, 0, 0), seed=3)
    beads = _world(start["positions"], start["angles"], off)
    for i, j in itertools.combinations(range(30), 2):
        d = beads[i][:, None, :] - beads[j][None, :, :]
        d -= 32.0 * np.round(d / 32.0)
        assert np.linalg.norm(d, axis=2).min() >= 1.0 - 1e-12


def test_equipartition_of_translation_and_rotation():
    off, patch = _tile("7070", 0.5)
    t = 0.7
    res = K.simulate(off, patch, 60, (90.0, 90.0), steps=(30000, 0, 0), temperatures=(t, t, t),
                     damping=1.0, seed=5, record=50)  # fmt: skip
    kept = slice(100, None)
    assert np.mean(res["translational"][kept]) == pytest.approx(t, rel=0.05)  # 2 x T/2
    assert np.mean(res["rotational"][kept]) == pytest.approx(t / 2, rel=0.05)


def test_free_tiles_diffuse_as_ornstein_uhlenbeck_particles():
    """Mean square displacement 4 D (t - (1 - e^{-γt}) / γ), D = kT / (M γ), and the same
    for the angles with the moment of inertia (one trajectory, followed in short segments
    so that the angles are unwrapped)."""
    off, patch = _tile("0000", 0.5)
    n, box, t, gamma = 400, np.array([600.0, 600.0]), 1.0, 0.5
    mass, inertia = K.rigid_body(off)
    res = K.simulate(off, patch, n, box, steps=(0, 0, 0), temperatures=(t, t, t), seed=7)
    state = (res["positions"], res["angles"], res["velocities"], res["angular_velocities"])
    disp, turn = np.zeros((n, 2)), np.zeros(n)
    for k in range(50):  # 50 segments of one tau
        step = K.simulate(off, patch, n, box, steps=(100, 0, 0), temperatures=(t, t, t),
                          damping=1.0 / gamma, seed=11 + k, start=state)  # fmt: skip
        d = step["positions"] - state[0]
        disp += d - box * np.round(d / box)
        da = step["angles"] - state[1]
        turn += da - 2 * math.pi * np.round(da / (2 * math.pi))
        state = (step["positions"], step["angles"], step["velocities"],
                 step["angular_velocities"])  # fmt: skip
    time = 50.0
    ou = time - (1.0 - math.exp(-gamma * time)) / gamma
    assert np.mean(np.sum(disp**2, axis=1)) == pytest.approx(4 * t / (mass * gamma) * ou,
                                                             rel=0.15)  # fmt: skip
    assert np.mean(turn**2) == pytest.approx(2 * t / (inertia * gamma) * ou, rel=0.15)


def test_a_dimer_holds_when_cold_and_melts_when_hot():
    off, patch = _tile("7000", 0.5)  # three patches on the top edge
    gap = 2 * 1.5 + K.WCA_RANGE  # facing patches at the minimum of the attraction
    start = (np.array([[20.0, 20.0], [20.0, 20.0 + gap]]), np.array([0.0, math.pi]))
    _, _, e = K.forces(*start, off, patch, (40.0, 40.0))
    pairs = [math.hypot(K.WCA_RANGE, a - b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    assert e == pytest.approx(sum(_lj(r) for r in pairs), rel=1e-12)  # about -4.18
    bonded = {}
    for t in (0.1, 3.0):
        res = K.simulate(off, patch, 2, (40.0, 40.0), steps=(20000, 0, 0),
                         temperatures=(t, t, t), damping=10.0, seed=1, start=start,
                         record=100)  # fmt: skip
        bonded[t] = np.mean(res["potential"] < -1.0)  # per tile: a bond of the pair
    assert bonded[0.1] == 1.0 and bonded[3.0] < 0.2


def test_the_schedule_of_temperatures():
    sched = [K._temperature(k, 3, 4, 5, 1.0, 0.3, 0.0) for k in range(14)]
    assert sched[:3] == [1.0] * 3
    assert sched[6] == pytest.approx(0.3) and sched[11] == pytest.approx(0.0)
    assert np.all(np.diff(sched[2:12]) < 0) and sched[13] == 0.0
    with pytest.raises(ValueError, match="box"):
        K.simulate(*_tile("2222", 0.5), 2, (4.0, 40.0))


# -- the model -------------------------------------------------------------------------------


def test_model_realization_fractions_and_functions():
    model = PatchyTiles(design="7777", protrusion=0.3, steps=(1000, 1000, 4000))
    domain = mg.Domain((24.0, 20.0, 0.04), periodic=True)
    micro = model.generate(domain, seed=2)
    assert micro.n_tiles == round(model.density * 24.0 * 20.0) == micro.summary()["n_tiles"]
    th = model.theory(domain)
    image = micro.voxelize(voxel_size=0.04)
    data = np.asarray(image.data)
    for k in (0, 1, 2):
        assert np.mean(data == k) == pytest.approx(th[f"volume_fraction_{k}"], abs=4e-3)
    assert th["core_area"] == pytest.approx(9 * math.pi / 4) and th["mass"] == 21.0
    pts = np.random.default_rng(1).uniform([0, 0, 0], [24, 20, 2], (2000, 3))
    f = micro.phase_level_sets_at(pts, 0.3)
    assert set(f) == {0, 1, 2}
    owner = np.argmin(np.column_stack([f[0], f[1], f[2]]), axis=1)
    assert np.array_equal(owner == 1, micro.contains(pts))
    assert np.allclose(micro.level_set_at(pts, 0.3), f[1])
    bonds = micro.bonds()
    assert bonds.shape[1] == 2 and np.all(bonds[:, 0] < bonds[:, 1])
    # the state of the tiles is kept, and rebuilt from the dictionary
    back = mg.models.Microstructure.from_dict(micro.to_dict())
    assert np.allclose(back.centres, micro.centres) and back.design == "7777"


def test_model_parameters_and_errors():
    assert PatchyTiles(design="110100110001").design == "110100110001"
    assert np.array_equal(PatchyTiles(design="110100110001").bits, parse_design("6461"))
    for bad in ({"design": "9000"}, {"protrusion": 1.5}, {"steps": [1, 2]},
                {"temperatures": [1.0, -0.1, 0.0]}, {"axis": 3}, {"density": 0.0}):  # fmt: skip
        with pytest.raises(ValueError):
            PatchyTiles(**bad)
    bare = PatchyTiles(design="0000", steps=(10, 10, 10)).generate(mg.Domain.cube(8.0), seed=1)
    assert bare.implicit_phases() == [0, 1] and len(bare.bonds()) == 0
    assert PatchyTiles(n_tiles=3).tiles(mg.Domain.cube(8.0)) == 3


@pytest.mark.slow
def test_the_protrusion_turns_a_square_net_into_a_sixfold_one():
    """The design 2222 (one patch at the middle of each edge) is fourfold at p = 0.1 and
    sixfold at p = 0.6 in the paper's own assemblies (mean |psi_4| 0.81 and |psi_6| 0.85,
    its processed descriptors); a short anneal here already shows the switch."""
    out = {}
    for p in (0.1, 0.6):
        model = PatchyTiles(design="2222", protrusion=p, steps=(10000, 10000, 100000))
        micro = model.generate(mg.Domain((80.0, 80.0, 1.0)), seed=4)
        box = micro.domain.lengths[:2]
        out[p] = (_psi(micro.centres, box, 4), _psi(micro.centres, box, 6))
    assert out[0.1][0] > out[0.1][1] + 0.08
    assert out[0.6][1] > out[0.6][0] + 0.08


# -- designs ---------------------------------------------------------------------------------


def test_burnside_counts_against_enumeration():
    assert count_designs(4, 1) == 6
    assert count_designs(4, 3) == 1044 and count_designs(4, 3, empty=False) == 1043
    for n, k, l, refl in itertools.product((3, 4, 5, 6), (1, 2), (1, 2), (False, True)):
        if (l + 1) ** (n * k) > 1 << 16:
            continue
        reps = patch_designs(n, k, l, reflections=refl)
        assert len(reps) == count_designs(n, k, l, reflections=refl)
        # brute force: the orbits of all the words
        words = list(itertools.product(range(l + 1), repeat=n * k))
        perms = site_permutations(n, k, refl)
        orbits = {min(tuple(np.asarray(w)[p]) for p in perms) for w in words}
        assert len(orbits) == len(reps)
    assert count_designs(4, 3, reflections=True) == 570


def test_canonical_designs_are_invariant_under_rotations():
    bits = parse_design("6461").astype(int)
    rep = canonical_design(bits)
    for shift in range(4):
        assert np.array_equal(canonical_design(np.roll(bits, 3 * shift)), rep)
    # a chiral design and its mirror image: one tile with reflections, two without
    chiral = parse_design("4000").astype(int)
    mirror = chiral[::-1]
    assert not np.array_equal(canonical_design(chiral), canonical_design(mirror))
    assert np.array_equal(canonical_design(chiral, reflections=True),
                          canonical_design(mirror, reflections=True))  # fmt: skip
