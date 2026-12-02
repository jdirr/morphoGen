"""Beams of deformable sections in contact (beams/) and the cells of strands."""

import math

import numpy as np
import pytest
from scipy import sparse

from morphogen.beams.assembly import Assembly, Constraints, solve
from morphogen.beams.contact import Contact, ContactSettings
from morphogen.beams.elements import Fibre, Material, fibre_forces
from morphogen.homogenization.strands import screw, strand_cell, thin_rod_strand

E, NU = 1.0, 0.3


def _straight(length=10.0, radius=0.5, m=10):
    z = np.linspace(0.0, length, 2 * m + 1)
    nodes = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
    g1 = np.tile([1.0, 0.0, 0.0], (len(z), 1))
    g2 = np.tile([0.0, 1.0, 0.0], (len(z), 1))
    return Assembly([Fibre(nodes, g1, g2, radius, Material(E, NU))])


def _clamp(c, asm, node):
    for f in range(3):
        for k in range(3):
            c.fixed[asm.dof(0, node, f, k)] = 0.0


def _turn(c, asm, node, rot):
    for f, g0 in ((1, np.array([1.0, 0.0, 0.0])), (2, np.array([0.0, 1.0, 0.0]))):
        for k in range(3):
            c.fixed[asm.dof(0, node, f, k)] = (rot @ g0 - g0)[k]


def _moment(sol, node):
    f = sol.forces.reshape(-1, 3, 3)[node]
    return np.cross(sol.q[node, 1], f[1]) + np.cross(sol.q[node, 2], f[2])


def test_stiffness_of_a_straight_beam():
    """Tension: E A, the section contracting by Poisson's ratio (the full law at the centre
    of the section); torsion: G J; bending: E I (no Poisson locking)."""
    asm = _straight()
    r, length, last = 0.5, 10.0, asm.fibres[0].n_nodes - 1
    area, inertia, polar = math.pi * r**2, math.pi * r**4 / 4, math.pi * r**4 / 2
    eps = 1e-5
    c = Constraints()
    for k in range(3):
        c.fixed[asm.dof(0, 0, 0, k)] = 0.0
    for f, k in ((1, 1), (1, 2), (2, 2)):
        c.fixed[asm.dof(0, 0, f, k)] = 0.0
    c.fixed[asm.dof(0, last, 0, 2)] = eps * length
    c.fixed[asm.dof(0, last, 0, 0)] = c.fixed[asm.dof(0, last, 0, 1)] = 0.0
    sol = solve(asm, c)
    assert sol.converged
    assert sol.forces[asm.dof(0, last, 0, 2)] == pytest.approx(E * area * eps, rel=1e-4)
    assert (np.linalg.norm(sol.q[last // 2, 1]) - 1.0) / eps == pytest.approx(-NU, rel=1e-4)
    phi = 1e-4
    rot = np.array([[math.cos(phi), -math.sin(phi), 0], [math.sin(phi), math.cos(phi), 0],
                    [0, 0, 1]])  # fmt: skip
    c = Constraints()
    _clamp(c, asm, 0)
    _turn(c, asm, last, rot)
    c.fixed[asm.dof(0, last, 0, 0)] = c.fixed[asm.dof(0, last, 0, 1)] = 0.0
    sol = solve(asm, c)
    g = E / (2 * (1 + NU))
    assert _moment(sol, last)[2] == pytest.approx(g * polar * phi / length, rel=1e-6)
    rot = np.array([[1, 0, 0], [0, math.cos(phi), -math.sin(phi)],
                    [0, math.sin(phi), math.cos(phi)]])  # fmt: skip
    c = Constraints()
    _clamp(c, asm, 0)
    _turn(c, asm, last, rot)
    sol = solve(asm, c)
    assert _moment(sol, last)[0] == pytest.approx(E * inertia * phi / length, rel=1e-6)


def test_large_rotations():
    """An end turned by a quarter of a turn bends the beam into a quarter of a circle of
    radius L / θ (pure bending, Euler's elastica): the moment E I θ / L and the end on the
    arc."""
    asm = _straight(radius=0.1, m=20)
    last = asm.fibres[0].n_nodes - 1
    inertia = math.pi * 0.1**4 / 4
    u = None
    for theta in np.linspace(0.0, math.pi / 2, 5)[1:]:
        c = Constraints()
        _clamp(c, asm, 0)
        rot = np.array([[1, 0, 0], [0, math.cos(theta), -math.sin(theta)],
                        [0, math.sin(theta), math.cos(theta)]])  # fmt: skip
        _turn(c, asm, last, rot)
        sol = solve(asm, c, u0=u)
        assert sol.converged
        u = sol.u
    radius = 10.0 / theta
    assert _moment(sol, last)[0] == pytest.approx(E * inertia * theta / 10.0, rel=1e-3)
    assert sol.q[last, 0] == pytest.approx([0.0, -radius * (1 - math.cos(theta)),
                                            radius * math.sin(theta)], abs=5e-3)  # fmt: skip


def test_tangent_of_a_helical_fibre():
    """The forces derive from the energy and the tangent from the forces, on a fibre whose
    initial configuration is a helix (its strains measured from it: free of stress)."""
    z = np.linspace(0.0, 6.0, 9)
    theta = z / 2.0
    nodes = np.column_stack([np.cos(theta), np.sin(theta), z])
    t = np.column_stack([-np.sin(theta) / 2, np.cos(theta) / 2, np.ones_like(z)])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.column_stack([-np.cos(theta), -np.sin(theta), np.zeros_like(z)])
    fib = Fibre(nodes, n, np.cross(t, n), 0.2, Material(E, NU))
    q0 = fib.initial()
    assert np.allclose(fibre_forces(fib, q0)[1], 0.0, atol=1e-12)
    q = q0 + 1e-2 * np.random.default_rng(0).normal(size=q0.shape)
    _, forces, (mats, index) = fibre_forces(fib, q)
    h = 1e-6
    flat = q.ravel()
    d = 13
    plus, minus = flat.copy(), flat.copy()
    plus[d] += h
    minus[d] -= h
    e_plus = fibre_forces(fib, plus.reshape(q.shape), False)[0]
    e_minus = fibre_forces(fib, minus.reshape(q.shape), False)[0]
    assert forces.ravel()[d] == pytest.approx((e_plus - e_minus) / (2 * h), rel=1e-6)
    rows = (9 * index[:, :, None] + np.arange(9)).reshape(len(index), 27)
    k = sparse.coo_matrix((mats.ravel(), (np.repeat(rows, 27, 1).ravel(),
                                          np.tile(rows, (1, 27)).ravel())),
                          shape=(flat.size, flat.size)).tocsr()  # fmt: skip
    f_plus = fibre_forces(fib, plus.reshape(q.shape), False)[1].ravel()
    f_minus = fibre_forces(fib, minus.reshape(q.shape), False)[1].ravel()
    column = (f_plus - f_minus) / (2 * h)
    assert np.max(np.abs(k[:, d].toarray().ravel() - column)) < 1e-6 * np.max(np.abs(column))


def test_screw_motion():
    """The screw motion of a uniform twist turns about the axis and stretches along it; that
    of a curvature carries the end of the axis on a circle."""
    rot, d = screw([0.01, 0.0, 0.0, 0.2], 3.0)
    assert np.allclose(rot @ [1.0, 0.0, 0.0], [math.cos(0.6), math.sin(0.6), 0.0])
    assert np.allclose(d, [0.0, 0.0, 3.03])
    rot, d = screw([0.0, 0.1, 0.0, 0.0], 3.0)
    assert np.allclose(d, [0.0, -(1 - math.cos(0.3)) / 0.1, math.sin(0.3) / 0.1])


def _beam(start, end, m=4, radius=0.5):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    nodes = start + np.linspace(0.0, 1.0, 2 * m + 1)[:, None] * (end - start)
    t = (end - start) / np.linalg.norm(end - start)
    g1 = np.tile([0.0, 0.0, 1.0], (len(nodes), 1))
    return Fibre(nodes, g1, np.tile(np.cross(t, g1[0]), (len(nodes), 1)), radius, Material(E, NU))


def test_contact_of_crossing_beams():
    """Two beams that cross at right angles, one pressed onto the other by its supports: the
    contact found at the exact crossing (between the anchors of its elements), the force
    it carries that of the supports of either beam."""
    asm = Assembly([_beam([-5, 0, 0], [5, 0, 0]), _beam([0.3, -5, 1.0], [0.3, 5, 1.0])])
    contact = Contact(asm, ContactSettings())
    q0 = asm.initial()
    contact.detect(q0)
    st = contact.state(q0)
    k = int(np.argmin(st["gap"]))
    assert st["gap"][k] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(st["xi"][k], [0.3, 0.0, 0.5]) and np.allclose(st["xj"][k], [0.3, 0.0, 0.5])
    c = Constraints()
    for fibre in (0, 1):
        for node in (0, -1):
            for f in range(3):
                for comp in range(3):
                    push = fibre == 1 and f == 0 and comp == 2
                    c.fixed[asm.dof(fibre, node, f, comp)] = -0.005 if push else 0.0
    u = None
    for _ in range(3):
        contact.detect(q0 if u is None else (q0.ravel() + u).reshape(-1, 3, 3))
        sol = solve(asm, c, u0=u, extra=lambda uu, tg: contact.forces(
            (q0.ravel() + uu).reshape(-1, 3, 3), tg))  # fmt: skip
        u = sol.u
    assert sol.converged
    fn = float(contact.state(sol.q)["fn"].sum())
    assert fn > 0.0
    for fibre, sign in ((1, -1.0), (0, 1.0)):
        reaction = sum(sol.forces[asm.dof(fibre, node, 0, 2)] for node in (0, -1))
        assert sign * reaction == pytest.approx(fn, rel=1e-6)


def test_seven_wire_strand():
    """The cell of the strand of Utting & Jones (1987), frictionless, once a small tension
    has pressed its wires on the core: its tangent stiffness (Saadat & Durville 2023), that
    of an elastic potential (symmetric), in tension and torsion against the thin-rod theory
    of its wires (Costello), in bending that of its wires each about its own axis
    (Papailiou's least stiffness, ``E I_core + Σ E I_wire cos β``)."""
    layers = [{"wires": 1, "radius": 2.675}, {"wires": 6, "radius": 2.59, "lay_length": 228.44}]
    e = 210e3
    steel = Material(e, 0.3)
    cell = strand_cell(layers, steel, contact=ContactSettings(friction=0.0))
    assert cell.length == pytest.approx(228.44 / 6)
    assert cell.joints[0] == (0, 0) and sorted(j for _, j in cell.joints[1:]) == list(range(1, 7))
    cell.step([1e-4, 0.0, 0.0, 0.0])
    last = cell.history[-1]
    assert last["contact"]["active"] > 0 and last["contact"]["penetration"] < 1e-3
    k = cell.tangent()
    assert np.allclose(k, k.T, rtol=0.0, atol=1e-6 * np.max(np.abs(k)))
    rods = thin_rod_strand(cell.geometry, steel)
    assert k[0, 0] == pytest.approx(rods[0, 0], rel=0.01)
    assert k[3, 0] == pytest.approx(0.5 * (rods[0, 1] + rods[1, 0]), rel=0.03)
    assert k[3, 3] == pytest.approx(rods[1, 1], rel=0.02)
    beta = cell.geometry.lay_angles[1]
    least = e * math.pi * 2.675**4 / 4 + 6 * e * math.pi * 2.59**4 / 4 * math.cos(beta)
    assert k[1, 1] == pytest.approx(least, rel=0.01) and k[2, 2] == pytest.approx(least, rel=0.01)
    assert np.allclose(cell.stiffness(1e-4), k[np.ix_([0, 3], [0, 3])], rtol=1e-3)


def test_cross_lay_strand():
    """The two layers of the strand of Saadat & Durville (2023), the outer one laid the other
    way (its wires cross those below at points, which the contact finds exactly): the
    stiffness in tension and torsion against the thin-rod theory."""
    layers = [
        {"wires": 1, "radius": 2.675},
        {"wires": 6, "radius": 2.59, "lay_length": 228.44},
        {"wires": 12, "radius": 2.59, "lay_length": 456.88, "direction": "S"},
    ]
    steel = Material(210e3, 0.3)
    cell = strand_cell(layers, steel, contact=ContactSettings(friction=0.0))
    assert cell.geometry.status == ("core", "on layer 0", "on layer 1")
    k = cell.stiffness(1e-4)
    rods = thin_rod_strand(cell.geometry, steel)
    assert k[0, 1] == pytest.approx(k[1, 0], rel=1e-6)
    assert k[0, 0] == pytest.approx(rods[0, 0], rel=0.02)
    assert k[1, 0] == pytest.approx(0.5 * (rods[0, 1] + rods[1, 0]), rel=0.02)
    assert k[1, 1] == pytest.approx(rods[1, 1], rel=0.02)


def test_seven_wire_strand_bending_without_friction():
    """Bent under tension without friction, the wires slide along their helices: the bending
    stiffness of the strand is that of its wires each about its own axis (Papailiou's least
    stiffness, ``E I_core + Σ E I_wire cos β``), whatever the curvature."""
    layers = [{"wires": 1, "radius": 2.675}, {"wires": 6, "radius": 2.59, "lay_length": 228.44}]
    e = 210e3
    cell = strand_cell(layers, Material(e, 0.3), contact=ContactSettings(friction=0.0))
    beta = cell.geometry.lay_angles[1]
    least = e * math.pi * 2.675**4 / 4 + 6 * e * math.pi * 2.59**4 / 4 * math.cos(beta)
    cell.step([1e-3, 0.0, 0.0, 0.0])
    for kappa in (1e-6, 2e-5):
        out = cell.step([1e-3, kappa, 0.0, 0.0])
        assert out["converged"]
        assert out["moment_1"] / kappa == pytest.approx(least, rel=0.03)
    assert abs(out["moment_2"]) < 1e-3 * abs(out["moment_1"])


def test_seven_wire_strand_bending_with_friction():
    """Bent under tension with friction (Papailiou's stick and slip): the wires first stick
    (the strand far stiffer than its wires each alone, below the stiffness of a solid
    section ``E I_max``), then all slide (the increments of moment those of ``E I_min``),
    and the curvature taken back leaves a moment the other way (the hysteresis of the
    slips)."""
    layers = [{"wires": 1, "radius": 2.675}, {"wires": 6, "radius": 2.59, "lay_length": 228.44}]
    e = 210e3
    cell = strand_cell(layers, Material(e, 0.3), contact=ContactSettings(friction=0.2))
    beta = cell.geometry.lay_angles[1]
    least = e * math.pi * 2.675**4 / 4 + 6 * e * math.pi * 2.59**4 / 4 * math.cos(beta)
    most = least + 3 * e * math.pi * 2.59**2 * (2.675 + 2.59) ** 2 * math.cos(beta) ** 3
    assert cell.step([1e-3, 0.0, 0.0, 0.0])["contact"]["sliding"] == 0
    out = cell.step([1e-3, 2e-6, 0.0, 0.0])
    assert out["contact"]["sliding"] == 0
    assert 4 * least < out["moment_1"] / 2e-6 < most
    a = cell.step([1e-3, 1e-4, 0.0, 0.0])
    b = cell.step([1e-3, 1.2e-4, 0.0, 0.0])
    assert b["converged"] and b["contact"]["sliding"] == b["contact"]["active"]
    assert (b["moment_1"] - a["moment_1"]) / 2e-5 == pytest.approx(least, rel=0.02)
    back = cell.step([1e-3, 0.0, 0.0, 0.0])
    assert back["converged"] and back["moment_1"] < -0.1 * a["moment_1"]
