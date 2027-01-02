"""Parts designed for their stiffness: the solver against closed forms and a direct one, the
sensitivities against finite differences, the bounds against every design of small grids, and the
smooth body against a CAD part."""

import dataclasses
import itertools
import json
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg

from morphogen.cli import main
from morphogen.config import ConfigError
from morphogen.optimization import multigrid
from morphogen.optimization.multigrid import CORNERS, GridStiffness, brick_stiffness
from morphogen.optimization.solid_parts import optimizer
from morphogen.optimization.solid_parts.architecture import ArchitectedOptimization
from morphogen.optimization.solid_parts.body import DesignBody
from morphogen.optimization.solid_parts.optimizer import SolidPartOptimization
from morphogen.optimization.solid_parts.part import SolidPart, Zone
from morphogen.optimization.solid_parts.run import (
    build_solid_part_design,
    load_solid_part_config,
    run_solid_part_design,
)


def assembled(part, scale, weight):
    """The stiffness and the mass of a part as sparse matrices, element by element."""
    n = np.array(part.shape) + 1
    cells = np.stack(np.meshgrid(*(np.arange(s) for s in part.shape), indexing="ij"), -1)
    nodes = (cells.reshape(-1, 1, 3) + CORNERS.astype(int)) @ np.array([n[1] * n[2], n[2], 1])
    dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(nodes), -1)
    rows, columns = np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel()
    size = 3 * part.n_nodes
    k = brick_stiffness(part.spacing, part.poisson, part.young)
    points = np.array([1.0 / 3.0, 1.0 / 6.0])
    m = np.prod([points[np.abs(CORNERS[:, None, a] - CORNERS[None, :, a]).astype(int)]
                 for a in range(3)], axis=0)  # fmt: skip
    m = np.kron(m, np.eye(3)) * part.density * part.voxel
    stiffness = sp.csc_matrix(((scale.ravel()[:, None] * k.ravel()).ravel(), (rows, columns)),
                              shape=(size, size))  # fmt: skip
    mass = sp.csc_matrix(((weight.ravel()[:, None] * m.ravel()).ravel(), (rows, columns)),
                         shape=(size, size))  # fmt: skip
    return stiffness, mass


def cantilever(shape=(16, 2, 2), size=(8.0, 1.0, 1.0), **options):
    given = {"young": 1000.0, "poisson": 0.3, "density": 1e-3, **options}
    conditions = given.pop("conditions", [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1.0]},
    ])  # fmt: skip
    return SolidPart(size, shape, conditions, **given)


# -- the solver -----------------------------------------------------------------------------------


def test_a_brick_keeps_rigid_motions_and_uniform_strains():
    spacing, poisson = (1.0, 0.7, 1.4), 0.3
    k = brick_stiffness(spacing, poisson)
    x = CORNERS * spacing
    assert np.allclose(k, k.T)
    assert (np.linalg.eigvalsh(k) > 1e-9).sum() == 18
    g = np.random.default_rng(0).normal(size=(3, 3))
    strain = 0.5 * (g + g.T)
    lame, shear = poisson / ((1 + poisson) * (1 - 2 * poisson)), 0.5 / (1 + poisson)
    energy = lame * np.trace(strain) ** 2 + 2 * shear * np.sum(strain**2)
    u = (x @ g.T).ravel()
    assert u @ k @ u == pytest.approx(energy * np.prod(spacing), rel=1e-12)
    assert np.abs(k @ (x @ (g - g.T).T).ravel()).max() < 1e-12


def test_what_hangs_in_nearly_empty_voxels_is_solved_all_the_same(monkeypatch):
    """An island that carries the load, among voxels of any density: the residual grows a
    hundredfold before it falls, for more iterations than the solver waited for once."""
    shape = (52, 36, 5)
    part = SolidPart((52.0, 36.0, 5.0), shape, [
        {"type": "fixed", "box": [[0, 0, 0], [2, 2, 0]]},
        {"type": "fixed", "box": [[50, 34, 0], [52, 36, 0]]},
        {"type": "force", "box": [[24, 16, 5], [28, 20, 5]], "value": [0, 0, -1.0]},
    ], young=1.0, poisson=0.33)  # fmt: skip
    drawn = np.random.default_rng(1).random(shape)
    scale = 1e-6 + np.where(drawn < 0.3, drawn, 0.0) ** 3
    scale[:4, :4] = scale[-4:, -4:] = scale[22:30, 14:22] = 1.0
    monkeypatch.setattr(multigrid, "CYCLE", 1e-300)  # the multigrid alone
    model = part.stiffness.update(scale.ravel())
    force = np.where(part.held, 0.0, part.loads(scale.ravel())[..., 0])
    u = model.solve(force, tolerance=1e-6)
    assert np.linalg.norm(force - np.where(part.held, 0.0, model.product(u))) < 2e-6
    monkeypatch.setattr(multigrid, "UNSETTLED", 60)
    with pytest.raises(RuntimeError, match="the multigrid stopped"):
        model.solve(force, tolerance=1e-6)
    monkeypatch.undo()  # sparse factors take over once it has cost more than they do
    v = model.update(scale.ravel()).solve(force, tolerance=1e-6)
    assert model._factors is not None
    assert v == pytest.approx(u, abs=1e-3 * np.abs(u).max())


def test_the_multigrid_gives_the_answer_of_a_direct_solver():
    rng = np.random.default_rng(1)
    part = cantilever((20, 9, 6), (20.0, 9.0, 6.0))
    scale = np.where(rng.random(part.shape) < 0.5, 1.0, 1e-6)
    scale[:, 3:6, 2:4] = 1.0
    state = part.solve(scale.ravel(), scale.ravel(), modes=3, tolerance=1e-10,
                       mode_tolerance=1e-10)  # fmt: skip
    stiffness, mass = assembled(part, scale, scale)
    free = np.flatnonzero(~part.held.ravel())
    k, m = (a[free][:, free] for a in (stiffness, mass))
    load = part.forces[..., 0].ravel()[free]
    u = sp.linalg.spsolve(k, load)
    assert state.compliances[0] == pytest.approx(load @ u, rel=1e-8)
    found = part.held.ravel().astype(float)
    found[free] = state.displacements[..., 0].ravel()[free] - u
    assert np.abs(found[free]).max() < 1e-6 * np.abs(u).max()
    values = sp.linalg.eigsh(k, 3, m, sigma=0.0, which="LM", return_eigenvectors=False)
    assert state.frequencies == pytest.approx(np.sqrt(np.sort(values)) / (2 * np.pi), rel=1e-6)
    assert max(state.iterations["cases"]) < 80


def test_the_cycles_are_symmetric_and_do_not_grow_with_the_contrast():
    rng = np.random.default_rng(2)
    shape = (24, 12, 8)
    held = np.zeros((25 * 13 * 9, 3), dtype=bool)
    held[: 13 * 9] = True
    solver = GridStiffness(shape, brick_stiffness((1.0, 1.0, 1.0), 0.3), held)
    layout = np.zeros(shape, dtype=bool)
    layout[:, 4:8, 2:6] = True
    counts = []
    for void in (1e-2, 1e-6):
        solver.update(np.where(layout, 1.0, void).ravel())
        a, b = rng.normal(size=(2, len(held), 3)) * ~held
        assert np.sum(a * solver.precondition(b)) == pytest.approx(
            np.sum(b * solver.precondition(a)), rel=1e-8
        )
        load = np.zeros(held.shape)
        load[-1, 1] = 1.0
        solver.solve(load, None, tolerance=1e-8)
        counts.append(solver.iterations)
    assert counts[1] < 2 * counts[0] + 20


def test_the_finest_level_is_that_of_the_matrix_it_does_not_store():
    """Products and sweeps from the elements and from the stored blocks, on threads and on one."""
    rng = np.random.default_rng(4)
    for shape in ((7, 5, 6), (6, 4, 9), (3, 2, 1)):
        scale = rng.random(shape)
        scale[rng.random(shape) < 0.4] = 0.0
        scale[:, 0], scale[-1, :, 2:] = 0.0, 0.0
        held = np.zeros((int(np.prod(np.array(shape) + 1)), 3), dtype=bool)
        held[: shape[2] + 3], held[-2, 1] = True, True
        solver = GridStiffness(shape, brick_stiffness((1.0, 1.2, 0.7), 0.3), held)
        solver.update(scale.ravel())
        assert solver.matrices[0] is None
        blocks = np.zeros((len(held), 27, 3, 3))
        multigrid._assemble_scaled(shape, scale.ravel(), solver.element, solver.free, blocks)
        x, b = rng.normal(size=(2, len(held), 3)) * ~held
        for threads in (True, False):
            relax, multiply, _, _, relax_scaled, multiply_scaled = multigrid._CYCLE[threads]
            stored, own = np.empty_like(x), np.empty_like(x)
            multiply(shape, blocks, x, stored)
            multiply_scaled(shape, solver._scale, solver.element, solver.free, solver._lengths,
                            x, own)  # fmt: skip
            assert own == pytest.approx(stored, abs=1e-12)
            for forward in (True, False):
                stored, own = x.copy(), x.copy()
                relax(shape, blocks, solver.inverses[0], stored, b, forward)
                relax_scaled(shape, solver._scale, solver.element, solver._lengths,
                             solver.inverses[0], own, b, forward)  # fmt: skip
                assert own == pytest.approx(stored, rel=1e-9, abs=1e-9)


def slender(shape=(40, 9, 9), leg=2):
    """A frame of four legs of ``leg`` voxels in a grid, joined at its end, held at the other."""
    scale = np.zeros(shape)
    for y in (slice(0, leg), slice(-leg, None)):
        for z in (slice(0, leg), slice(-leg, None)):
            scale[:, y, z] = 1.0
    scale[-leg:] = 1.0
    n = np.array(shape) + 1
    held = np.zeros((int(np.prod(n)), 3), dtype=bool)
    held[: n[1] * n[2]] = True
    forces = np.zeros((len(held), 3))
    forces[-1], forces[-n[2]] = (0.0, 1.0, 0.3), (0.0, 0.0, -1.0)
    return shape, scale, held, forces


def test_a_slender_part_is_solved_by_its_factors(monkeypatch):
    shape, scale, held, forces = slender()
    element = brick_stiffness((1.0, 1.0, 1.0), 0.3)
    monkeypatch.setattr(multigrid, "CYCLE", 1e-300)  # the factors never cost less
    solver = GridStiffness(shape, element, held).update(scale.ravel())
    expected = solver.solve(forces, tolerance=1e-10)
    slow = solver.iterations
    assert solver._factors is None and slow > 10
    monkeypatch.undo()
    solver = GridStiffness(shape, element, held).update(scale.ravel())
    x = solver.solve(forces, tolerance=1e-10)  # the multigrid first, then the factors
    assert solver._factors is not None and solver.iterations < slow
    assert x == pytest.approx(expected, abs=1e-8 * np.abs(expected).max())
    solver.update(0.5 * scale.ravel())  # the factors at once, those of the new matrix
    x = solver.solve(forces, tolerance=1e-10)
    assert solver.iterations <= 2
    assert x == pytest.approx(2.0 * expected, abs=1e-8 * np.abs(expected).max())
    own = 0.5 * scale.reshape(-1, 1, 1) * element
    y = solver.update(own).solve(forces, tolerance=1e-10)
    assert solver._factors is not None and y == pytest.approx(x, abs=1e-8 * np.abs(x).max())
    with pytest.raises(RuntimeError, match="a load on nodes without stiffness"):
        solver.solve(np.ones_like(forces))
    # a compact part stays with the multigrid
    full = GridStiffness(shape, element, held).update(np.ones(scale.size))
    full.solve(forces)
    assert full.update(np.ones(scale.size))._factors is None
    # and so does one with a loose piece, which no factors hold
    loose = scale.copy()
    loose[10:14, 4:6, 4:6] = 1.0
    solver.update(loose.ravel())
    x = solver.solve(forces, tolerance=1e-10) * (expected != 0.0)
    assert solver._factors is None
    assert x == pytest.approx(expected, abs=1e-7 * np.abs(expected).max())


def block(size, shape, conditions, **options):
    """A box of steel held as the ``conditions`` say, its voxels all solid, and their number."""
    part = SolidPart(size, shape, conditions, **{"young": 210e3, "poisson": 0.0, **options})
    return part, np.ones(part.n_elements)


def cantilevered(size, force):
    """The conditions of a box held at ``x = 0`` and pushed across at its other end, and the work
    of the force on the beam, its shear included."""
    length, width, height = size
    flex = 210e3 * width * height**3 / 12.0
    work = length**3 / (3.0 * flex) + length / (5.0 / 6.0 * 105e3 * width * height)
    push = {"type": "force", "plane": {"x": "max"}, "value": [0, 0, force]}
    return [{"type": "fixed", "plane": {"x": "min"}}, push], force**2 * work


def test_voxels_much_wider_than_thick_are_solved_by_the_factors():
    """A plate of voxels 50 times wider than thick, where the cycles make no progress."""
    size = (16.0, 16.0, 0.32)
    conditions, work = cantilevered(size, 1.0)
    part, one = block(size, (16, 16, 16), conditions)
    assert part.solve(one, one).compliances[0] == pytest.approx(work, rel=2e-3)
    assert part.stiffness._factors is not None and part.stiffness.iterations < 10


def test_displacements_lost_in_the_round_off_are_told_or_refused(caplog):
    """A strip 1500 times longer than thick keeps three digits and a warning; one of 10,000 times,
    or a block that nothing holds along z, has no solution in double precision."""
    size = (300.0, 10.0, 0.2)
    conditions, work = cantilevered(size, 1e-3)
    part, one = block(size, (150, 5, 1), conditions)
    state = part.solve(one, one)
    assert state.compliances[0] == pytest.approx(work, rel=5e-3)
    told = [r.args[0] for r in caplog.records if "relative residual" in r.msg]
    free = ~part.held
    left = (state.loads[..., 0] - part.stiffness.product(state.displacements[..., 0]))[free]
    assert told == [pytest.approx(np.linalg.norm(left) / np.linalg.norm(state.loads), rel=1e-6)]
    assert 1e-5 < told[0] < 1e-3
    size = (1000.0, 10.0, 0.1)
    part, one = block(size, (200, 2, 1), cantilevered(size, 1e-3)[0])
    with pytest.raises(RuntimeError, match=r"is the part held, .* very thin for its length"):
        part.solve(one, one)
    held = np.zeros((17 * 13 * 9, 3), dtype=bool)
    held[: 13 * 9, 0], held[np.arange(len(held)) % 117 < 9, 1] = True, True
    push = np.zeros(held.shape)
    push[-117:, 2] = 1.0 / 117.0
    solver = GridStiffness((16, 12, 8), brick_stiffness((1.0, 1.0, 1.0), 0.33, 7e4), held)
    with pytest.raises(RuntimeError, match="is the part held, along x, y and z"):
        solver.update(np.ones(16 * 12 * 8)).solve(push)


def test_a_part_that_its_supports_leave_free():
    """A block held along x and y only is a bar under the loads that balance, as with a support
    along z; nothing balances the others."""

    def bar(load, free=True):
        sides = [{"type": "fixed", "plane": {c: "min"}, "components": [c]} for c in "xyz"]
        return block((16.0, 12.0, 8.0), (16, 12, 8), sides[: 2 if free else 3] + load, poisson=0.3)

    def force(plane, value):
        return {"type": "force", "plane": plane, "value": value}

    along = [force({"x": "max"}, [1.0, 0, 0])]
    across = [force({"z": "max"}, [0, 0, 1.0]), force({"z": "min"}, [0, 0, -1.0])]
    for load, work in ((along, 16.0 / (210e3 * 96.0)), (across, 8.0 / (210e3 * 192.0))):
        part, one = bar(load)
        assert part.solve(one, one).compliances[0] == pytest.approx(work, rel=1e-6)
    # a design that must be joined to its supports, or vibrate, needs all of them; that of an
    # architecture does not
    half = {"volume_fraction": 0.5}
    for kind, objective in ((SolidPartOptimization, "compliance"),
                            (ArchitectedOptimization, "frequency")):  # fmt: skip
        with pytest.raises(ValueError, match="leave the part free to move: for a design, hold it"):
            kind(part, objective, limits=half)
    loose, firm = (ArchitectedOptimization(bar(across, free)[0], limits=half).run()
                   for free in (True, False))  # fmt: skip
    assert loose.value == pytest.approx(firm.value, rel=2e-3)
    for load in (across[:1], [force({"x": "max"}, [1.0, 0, 1e-3])]):
        part, one = bar(load)
        with pytest.raises(ValueError, match="where its supports leave it free"):
            part.solve(one, one)
        assert bar(load, free=False)[0].solve(one, one).compliances[0] > 0.0


def test_loads_of_zero_or_far_from_that_of_the_start():
    """A sweep that passes by zero, each solution started from that under 10 N."""

    def along(force):
        ends = {"type": "force", "plane": {"x": "max"}, "value": [0, force, 0]}
        return [{"type": "fixed", "plane": {"x": "min"}}, ends]  # fmt: skip

    size, shape = (40.0, 6.0, 3.0), (40, 6, 3)
    part, one = block(size, shape, along(10.0))
    first = part.solve(one, one)
    for force in (-10.0, 1e-3, 1e-9, 2.2e-16, 0.0):
        part, _ = block(size, shape, along(force))
        state = part.solve(one, one, start=first)
        assert state.compliances[0] == pytest.approx(
            first.compliances[0] * (force / 10.0) ** 2, rel=1e-8, abs=0.0
        )
    assert state.iterations["cases"] == [0] and not state.displacements.any()


def test_the_millionth_part_of_a_load_on_empty_voxels():
    part = cantilever((16, 4, 4), (16.0, 4.0, 4.0))
    layout = np.ones(part.shape)
    layout[12:] = 0.0
    solver = part.stiffness.update(layout.ravel())
    x, load = part.nodes[:, 0], np.zeros((part.n_nodes, 3))
    load[x == 12.0, 2] = 1.0 / 25.0
    expected = solver.solve(load)
    load[x == 16.0, 2] = 1e-6 / 25.0
    assert solver.solve(load) == pytest.approx(expected, abs=1e-7 * np.abs(expected).max())
    load[x == 16.0, 2] = 1e-3 / 25.0
    with pytest.raises(RuntimeError, match="a load on nodes without stiffness"):
        solver.solve(load)


def test_modes_without_a_density_are_refused():
    """Its carried mass alone would give a part three modes at most."""
    part = cantilever((8, 2, 2), (8.0, 2.0, 2.0), density=0.0, conditions=[
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "mass", "plane": {"x": "max"}, "value": 0.5, "at": [8.0, 1.0, 1.0]},
    ])  # fmt: skip
    one = np.ones(part.n_elements)
    for count in (1, 4):
        with pytest.raises(ValueError, match="modes: the density of the part"):
            part.solve(one, one, modes=count)
    with pytest.raises(ValueError, match="frequency: the density of the part"):
        SolidPartOptimization(part, "frequency", limits={"volume_fraction": 0.5})


def test_a_mass_that_the_material_does_not_reach_is_refused():
    """Nothing holds it: its frequency is zero, and not that of the material beside it. A mass on
    faces that touch the supports is held."""
    for plane, at in (({"x": "max"}, [16.0, 4.0, 1.6]), ({"z": "max"}, [8.0, 4.0, 3.2])):
        part, one = block((16.0, 8.0, 3.2), (8, 4, 4), [
            {"type": "fixed", "plane": {"x": "min"}},
            {"type": "mass", "plane": plane, "value": 1e-6, "at": at},
        ], density=7.8e-9)  # fmt: skip
        assert part.solve(one, one, modes=2).frequencies[0] > 0.0
        layout = one.reshape(part.shape).copy()
        layout[6:] = 0.0
        with pytest.raises(RuntimeError, match="a mass on nodes without stiffness"):
            part.solve(layout, layout, modes=2)


@pytest.mark.parametrize("count", [1, 2])
def test_modes_started_from_others_see_the_one_that_has_come_below(count):
    """Two posts alike on one face, the second stiffer, then softer than the first: its
    frequencies are those of the first by the root of its stiffness."""
    shape = (16, 7, 2)
    part, _ = block((16.0, 7.0, 2.0), shape, [{"type": "fixed", "plane": {"x": "min"}}],
                    density=7.8e-9)  # fmt: skip

    def posts(other):
        scale = np.zeros(shape)
        scale[:, :2], scale[:, 5:] = 1.0, other
        return scale.ravel(), (scale > 0).astype(float).ravel()

    start = part.solve(*posts(1.5), modes=count)
    for other in (0.98, 0.9):
        found = part.solve(*posts(other), modes=count, start=start).frequencies
        # (a post bends alike along y and z)
        assert found == pytest.approx(start.frequencies[0] * np.sqrt(other), rel=1e-7)


@pytest.mark.parametrize("n, thick", [(16, 0.2), (24, 1.6)])
def test_the_modes_of_a_plate_of_voxels_much_wider_than_thick(n, thick, monkeypatch, caplog):
    """A cycle is then far from the inverse, and so are the errors that it tells: the factors are
    taken, or a warning says so."""
    part, one = block((2.0 * n, 2.0 * n, thick), (n, n, 4),
                      [{"type": "fixed", "plane": {"x": "min"}}], density=7.8e-9)  # fmt: skip
    free = np.flatnonzero(~part.held)
    k, m = (a[free][:, free] for a in assembled(part, one, one))
    exact = np.sort(sp.linalg.eigsh(k, 4, m, sigma=0.0, return_eigenvectors=False))
    found = part.solve(one, one, modes=4, mode_tolerance=1e-3).frequencies
    assert (2 * np.pi * found) ** 2 == pytest.approx(exact, rel=1e-3) and not caplog.records
    monkeypatch.setattr(multigrid, "AFFORDED", 0.0)
    part.solve(one, one, modes=1, mode_tolerance=1e-3)
    assert "on a grid too large for its factors" in caplog.text


def test_the_loops_on_threads_and_on_one_have_names_of_their_own_in_the_cache():
    """The cache of the compiled functions would give either version for both otherwise."""
    kernels = [f for own in multigrid._CYCLE.values() for f in own]
    assert len({f.py_func.__qualname__ for f in kernels}) == len(kernels)
    assert all(f.targetoptions.get("parallel") for f in multigrid._CYCLE[True])
    assert not any(f.targetoptions.get("parallel") for f in multigrid._CYCLE[False])


def test_a_cantilever_of_one_layer_of_voxels_bends_as_a_beam():
    length, young, density = 40.0, 1000.0, 1e-3
    part = cantilever((40, 1, 1), (length, 1.0, 1.0), poisson=0.0, young=young, density=density)
    one = np.ones(part.n_elements)
    state = part.solve(one, one, modes=2, tolerance=1e-10, mode_tolerance=1e-10)
    inertia, shear = 1.0 / 12.0, 5.0 / 6.0 * 0.5 * young
    tip = length**3 / (3 * young * inertia) + length / shear
    assert state.compliances[0] == pytest.approx(tip, rel=2e-3)
    first = 1.8751040687**2 / (2 * np.pi * length**2) * np.sqrt(young * inertia / density)
    assert state.frequencies == pytest.approx([first, first], rel=3e-3)


def test_a_carried_mass_and_the_weight_of_the_part():
    length, young, inertia, mass = 20.0, 1000.0, 1.0 / 12.0, 0.5
    end = {"plane": {"x": "max"}}
    part = cantilever((20, 1, 1), (length, 1.0, 1.0), poisson=0.0, conditions=[
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "mass", **end, "value": mass, "at": [length, 0.5, 0.5]},
    ], cases={"weight": [{"type": "gravity", "value": [0, 0, -10.0]}]})  # fmt: skip
    one = np.ones(part.n_elements)
    state = part.solve(one, one, modes=1, tolerance=1e-10, mode_tolerance=1e-10)
    own = 1e-3 * length
    first = np.sqrt(3 * young * inertia / length**3 / (mass + 33.0 / 140.0 * own)) / (2 * np.pi)
    assert state.frequencies[0] == pytest.approx(first, rel=5e-3)
    # the work of the weights: the mass at the end, and the line load of the part
    p, q, flex = 10 * mass, 10 * 1e-3, young * inertia
    work = (p**2 * length**3 / 3 + p * q * length**4 / 4 + q**2 * length**5 / 20) / flex
    assert state.compliances[0] == pytest.approx(work, rel=1e-2)
    assert part.solid.reshape(-1)[-1]  # the voxel that bears the mass stays


# -- the zones ------------------------------------------------------------------------------------


def test_the_zones_mark_voxels_and_name_faces():
    zones = [
        {"type": "solid", "name": "boss", "cylinder": {"center": [5, 5, 0], "radius": 4}},
        {"type": "void", "name": "bore", "cylinder": {"center": [5, 5, 0], "radius": 2}},
        {"type": "void", "name": "above", "beyond": {"point": [0, 0, 6], "normal": [0, 0, 2]}},
        {"type": "void", "name": "ball", "sphere": {"center": [18, 5, 0], "radius": 1.5}},
        {"type": "void", "name": "corner", "box": [[16, 8, 0], [20, 10, 8]]},
    ]
    part = SolidPart((20, 10, 8), (40, 20, 16), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "names": ["bore"], "value": [0, 0, 3.0]},
    ], young=1.0, poisson=0.3, zones=zones)  # fmt: skip
    x = part.centres()
    r = np.hypot(x[..., 0] - 5, x[..., 1] - 5)
    ball = np.linalg.norm(x - [18, 5, 0], axis=-1) < 1.5
    void = (r < 2) | (x[..., 2] > 6) | ball | ((x[..., 0] > 16) & (x[..., 1] > 8))
    assert np.array_equal(~part.inside, void)
    assert np.all(part.solid[(r < 4) & ~void])
    assert part.forces.sum(axis=0)[:, 0] == pytest.approx([0, 0, 3.0])
    loaded = part.nodes[np.abs(part.forces[..., 0]).sum(axis=1) > 0]
    assert np.hypot(*(loaded[:, :2] - 5).T).max() < 2.6 and loaded[:, 2].max() == 6.0
    tube = Zone(True, {"cylinder": {"center": [0, 0, 1], "axis": "x", "radius": 3, "inner": 1,
                                    "from": -2, "to": 4}})  # fmt: skip
    points = [[0, 0, 3], [0, 0, 1.5], [5, 0, 3], [-3, 2, 1], [0, 0, 5]]
    assert tube.distance(points) == pytest.approx([-1.0, 0.5, 1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    ("size", "n", "zones"),
    [
        ((12.0, 6.6, 2.4), 11, [{"cylinder": {"center": [6, 3.3, 0], "axis": "z", "radius": 1.5}}]),
        ((8.0, 6.0, 1.6), 15, [{"box": [[0, 2.2, 0], [8, 3.8, 1.6]]}]),
        ((16.0, 8.0, 3.2), 10, [{"box": [[0, 0, 0], [16, 1.2, 3.2]]},
                                {"box": [[0, 8.0 - 1.2, 0], [16, 8, 3.2]]}]),
    ],
)  # fmt: skip
def test_the_voxels_centred_on_the_surface_of_a_zone_are_in_it_on_both_sides(size, n, zones):
    # their distance to it is a round-off, of one sign on one side and of the other on the other
    part = SolidPart(size, (20, n, 4), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, zones=[{"type": "solid", **z} for z in zones])  # fmt: skip
    held = np.min([z.distance(part.centres()) for z in part.zones], axis=0)
    assert np.any(abs(held) < 1e-12) and np.array_equal(part.zone >= 0, held < 1e-12)
    SolidPartOptimization(part, limits={"volume_fraction": 0.9}, symmetry="y")


def test_the_corners_of_a_box_come_in_any_order_and_a_zone_without_voxels_is_named(caplog):
    low, high = [4.2, 0, 1], [12, 4, 8]
    for a, b in ((low, high), (high, low), ([12, 0, 8], [4.2, 4, 1])):
        part = cantilever((16, 8, 8), (16.0, 8.0, 8.0),
                          zones=[{"type": "void", "box": [a, b]}])  # fmt: skip
        i, j, k = np.indices(part.shape)
        assert np.array_equal(~part.inside, (i >= 4) & (i < 12) & (j < 4) & (k >= 1))
        assert part.zones[0].to_dict()["box"] == [low, high]
    way = {"center": [5.0, 4, 0], "axis": "z", "radius": 2.0}
    for ends in ({"from": 2, "to": 6}, {"from": 6, "to": 2}):  # and the ends of a cylinder
        part = cantilever((16, 8, 8), (16.0, 8.0, 8.0),
                          zones=[{"type": "void", "cylinder": {**way, **ends}}])  # fmt: skip
        assert np.array_equal(~part.inside.all(axis=(0, 1)), (k[0, 0] >= 2) & (k[0, 0] < 6))
    beside = [{"type": "void", "cylinder": {**way, "from": z, "to": 40}} for z in (8, 11)]
    cantilever((16, 8, 8), (16.0, 8.0, 8.0), zones=beside)
    assert not caplog.messages  # (the ways of tools above the part)
    small = {"center": [5.0, 4, 0], "axis": "z", "radius": 0.2}  # where four voxels meet
    empty = [
        {"type": "solid", "name": "plate", "box": [[0, 0, 0], [16, 8, 0.4]]},
        {"type": "void", "sphere": {"center": [8e3, 4e3, 4e3], "radius": 2e3}},  # other units
        {"type": "void", "name": "bore", "cylinder": small},
        {"type": "solid", "name": "boss", "cylinder": {**way, "from": 11, "to": 12}},
    ]
    part = cantilever((16, 8, 8), (16.0, 8.0, 8.0), zones=empty)
    assert part.inside.all() and part.solid.sum() == 64  # those of the force at the end
    named = [m.split(" holds")[0] for m in caplog.messages]
    assert named == ["zone plate", "zone 2", "zone bore", "zone boss"]


@pytest.mark.parametrize("change, message", [
    ({"zones": [{"type": "solid", "ball": 1}]}, "a shape among"),
    ({"zones": [{"type": "void", "box": [0, 1]}]}, "two corners"),
    ({"zones": [{"type": "void", "box": [[0, 0, 0], [1, 1, np.nan]]}]}, "two corners"),
    ({"zones": [{"type": "void", "sphere": {"center": [0, 0, 0], "radius": -1}}]}, "above 0"),
    ({"zones": [{"type": "void", "sphere": {"center": [0, 0, np.nan], "radius": 1}}]}, "finite"),
    ({"zones": [{"type": "solid", "cylinder": {"center": [0, 0, 0], "radius": 2, "inner": 3}}]},
     "above the inner one"),
    ({"zones": [{"type": "void", "beyond": {"point": [0, np.inf, 0], "normal": "x"}}]}, "a point"),
    ({"zones": [{"type": "hard", "box": [[0, 0, 0], [1, 1, 1]]}]}, "solid or void"),
    ({"conditions": [{"type": "force", "plane": {"x": "max"}, "value": [1, 0, 0]}]}, "a part held"),
    ({"conditions": [{"type": "fixed", "names": ["a"]}]}, "no zone named a"),
    ({"poisson": 0.5}, "poisson"),
    ({"cases": {"a": [{"type": "fixed", "plane": {"x": "min"}}]}}, "among the conditions"),
])  # fmt: skip
def test_parts_refused(change, message):
    with pytest.raises(ValueError, match=message):
        cantilever(**change)


def test_a_pocket_that_nothing_holds_is_left_out():
    """A wall of void cuts the end of a beam off, which would vibrate at no frequency at all."""
    wall = {"type": "void", "name": "wall", "box": [[6, 0, 0], [6.5, 1, 1]]}
    held = {"type": "fixed", "plane": {"x": "min"}}
    part = cantilever(conditions=[held], zones=[wall])
    assert part.loose == 12 and part.inside[:12].all() and not part.inside[12:].any()
    short = cantilever((12, 2, 2), (6.0, 1.0, 1.0), conditions=[held])
    assert short.loose == 0
    first = [p.solve(p.inside, p.inside, modes=2, mode_tolerance=1e-9).frequencies
             for p in (part, short)]  # fmt: skip
    assert first[0] == pytest.approx(first[1], rel=1e-7) and first[1][0] > 0
    # a load on the pocket alone is refused; a force that acts on both sides keeps its total, on
    # what is left, where a pressure would lose some
    with pytest.raises(ValueError, match="nothing joins to the supports"):
        cantilever(zones=[wall])
    above = {"plane": {"z": "max"}}
    part = cantilever(conditions=[held, {"type": "force", **above, "value": [0, 0, 2.0]}],
                      zones=[wall])  # fmt: skip
    assert part.forces.sum(axis=0)[:, 0] == pytest.approx([0, 0, 2.0]) and part.loose == 12
    assert part.nodes[np.abs(part.forces[..., 0]).sum(axis=1) > 0][:, 0].max() == 6.0
    with pytest.raises(ValueError, match="nothing joins to the supports"):
        cantilever(conditions=[held, {"type": "pressure", **above, "value": 1.0}], zones=[wall])


def turned_box(edges, centre):
    """The closed surface of a box turned about its centre, as that of a solid of a CAD file."""
    from scipy.stats import special_ortho_group

    from morphogen.mesh.surface import SurfaceMesh

    corners = (CORNERS - 0.5) * edges @ special_ortho_group.rvs(3, random_state=1).T + centre
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
             [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]  # fmt: skip
    return SurfaceMesh(corners, np.array(faces))


@pytest.mark.parametrize("shapes, area, close", [
    ([(False, {"cylinder": {"center": [12, 12, 0], "radius": 6}})], 2 * np.pi * 6 * 24, 0.01),
    ([(False, {"sphere": {"center": [12.3, 12.1, 11.8], "radius": 7}})], 4 * np.pi * 7**2, 0.01),
    ([(False, {"beyond": {"point": [0, 18, 0], "normal": [1, 2, 0]}})], 24 * np.hypot(24, 12),
     0.02),
    ([(False, {"solid": turned_box([11, 9, 8], [12, 12, 12])})], 2 * (99 + 88 + 72), 0.05),
    # a boss that stands 8 out of a face, its side and its two ends
    ([(False, {"box": [[-1, -1, 12], [25, 25, 25]]}),
      (True, {"cylinder": {"center": [12, 12, 0], "radius": 5, "from": 0, "to": 20}})],
     2 * np.pi * 5 * 8 + 2 * np.pi * 5**2, 0.015),
    # along the axes, the faces of the voxels: 16 x 14 x 13 of them, whose centres are in the box
    ([(False, {"box": [[7.6, 7.6, 7.6], [15.3, 14.6, 15.4]]})],
     2 * (8.0 * 7.0 + 8.0 * 7.8 + 7.0 * 7.8), 1e-9),
])  # fmt: skip
def test_a_traction_acts_on_the_area_of_the_surface_not_on_that_of_its_stairs(shapes, area, close):
    zones = [Zone(solid, shape, f"z{k}") for k, (solid, shape) in enumerate(shapes)]
    part = SolidPart((24, 24, 24), (48, 48, 40), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "traction", "names": [zones[-1].name], "value": [1.0, 0, -2.0]},
    ], young=1.0, poisson=0.3, zones=zones)  # fmt: skip
    assert part.forces[..., 0].sum(axis=0) == pytest.approx([area, 0, -2 * area], rel=close)


def test_a_traction_on_a_mask_of_voxels_acts_on_their_stairs():
    """No zone draws the surface, whose faces across an axis are as large as the base."""
    steps = np.add(*np.mgrid[:12, :12, :12][1:]) < 15
    part = cantilever((12, 12, 12), (6.0, 6.0, 6.0), mask=steps, conditions=[
        {"type": "fixed", "box": [[0, 0, 0], [6, 6, 0]]},
        {"type": "traction", "normal": [0, 0, 1], "value": [0, 0, 1.0]},
    ])  # fmt: skip
    assert part.forces[..., 0].sum(axis=0) == pytest.approx([0, 0, 6.0 * 6.0])


# -- the sensitivities ----------------------------------------------------------------------------


def test_the_sensitivities_are_those_of_finite_differences():
    rng = np.random.default_rng(3)
    part = SolidPart((6, 3, 3), (6, 3, 3), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "mass", "box": [[6, 0, 0], [6, 1, 3]], "value": 2.0, "at": [7, 0, 1]},
    ], young=100.0, poisson=0.3, density=0.05, cases={
        "push": [{"type": "traction", "plane": {"z": "max"}, "value": [0.1, 0, -0.2]}],
        "weight": [{"type": "gravity", "value": [0, 1.0, -3.0]}],
    })  # fmt: skip
    o = SolidPartOptimization(part, "mass", limits={"frequency": 0.1}, modes=2,
                              filter_radius=1.5)  # fmt: skip
    x = 0.05 + 0.9 * rng.random(int(o.free.sum()))
    d = rng.normal(size=x.size)

    def responses(values):
        rho, _ = o.physical(values, 4.0)
        state, out = o.analyse(rho, tolerance=(1e-11, 1e-11))
        return np.concatenate([state.compliances, out["eigenvalues"][0], [out["fraction"]]])

    rho, slope = o.physical(x, 4.0)
    _, out = o.analyse(rho, tolerance=(1e-11, 1e-11))
    gradients = [*out["compliances"][1], *out["eigenvalues"][1],
                 np.full(rho.size, 1.0 / part.inside.sum())]  # fmt: skip
    slopes = [o.backward(g, slope) @ d for g in gradients]
    h = 1e-5
    differences = (responses(x + h * d) - responses(x - h * d)) / (2 * h)
    assert slopes == pytest.approx(differences, rel=1e-5)


# -- every design of small grids ------------------------------------------------------------------


def all_designs(part, layouts):
    """The compliance and the first eigenvalue of layouts, by dense solutions with a weak void
    (nan where the loads or the masses hang on it)."""
    free = np.flatnonzero(~part.held.ravel())
    single = []
    for e in range(part.n_elements):
        one = np.zeros(part.n_elements)
        one[e] = 1.0
        k, m = assembled(part, one, one)
        single.append([a[free][:, free].toarray() for a in (k, m)])
    k, m = (np.array(s) for s in zip(*single, strict=True))
    carried = np.zeros((len(free), len(free)))
    for value, link in part.carried:
        b = np.zeros((3, part.n_nodes, 3))
        for axis in range(3):
            b[axis] = link.loads(np.eye(3)[axis], part.n_nodes)
        b = b.reshape(3, -1)[:, free]
        carried += value * b.T @ b
    load = part.forces[..., 0].ravel()[free] if part.forces.shape[-1] else None
    out = []
    for layout in layouts:
        own = layout.astype(float)
        stiffness = np.tensordot(np.maximum(own, 1e-7), k, 1)
        mass = np.tensordot(np.maximum(own, 1e-10), m, 1) + carried
        compliance = load @ np.linalg.solve(stiffness, load) if load is not None else 0.0
        first = 1.0 / scipy.linalg.eigh(mass, stiffness, eigvals_only=True)[-1]
        out.append((compliance, first))
    return np.array(out)


def small(objective):
    end = {"box": [[4, 0, 0], [4, 1, 1]]}
    conditions = [{"type": "fixed", "plane": {"x": "min"}, "box": [[0, 0, 0], [0, 3, 1]]}]
    if objective == "compliance":
        conditions.append({"type": "force", **end, "value": [0, -1.0, 0]})
    else:
        conditions.append({"type": "mass", **end, "value": 0.05, "at": [4, 0.5, 0.5]})
    part = SolidPart((4, 3, 1), (4, 3, 1), conditions, young=1.0, poisson=0.3, density=0.01)
    free = np.flatnonzero(~part.solid.ravel())
    layouts = []
    for chosen in itertools.product((False, True), repeat=len(free)):
        layout = part.solid.ravel().copy()
        layout[free] = chosen
        layouts.append(layout)
    layouts = np.array(layouts)
    return part, layouts, all_designs(part, layouts)


@pytest.mark.slow
def test_no_design_of_a_small_grid_beats_the_proved_bounds():
    part, layouts, values = small("compliance")
    count = layouts.sum(axis=1)
    o = SolidPartOptimization(part, "compliance", limits={"volume_fraction": 7.0 / 12.0},
                              filter_radius=1.0, iterations=120)  # fmt: skip
    best = values[count <= 7, 0].min()
    bound = o.bound(tolerance=2e-3)
    assert 0.6 * best < bound.value <= best * (1 + 1e-9)
    assert bound.value <= bound.relaxed * (1 + 1e-9) and bound.gap < 0.02
    design = o.run()
    assert design.layout.sum() <= 7 and design.joins
    assert best * (1 - 1e-6) <= design.value
    # the least mass under a compliance
    cap = 1.02 * best
    least = count[values[:, 0] <= cap].min()
    light = SolidPartOptimization(part, "mass", limits={"compliance": cap}, filter_radius=1.0)
    bound = light.bound(tolerance=5e-3)
    assert 0.6 * least < bound.value / (part.density * part.voxel) <= least * (1 + 1e-9)


@pytest.mark.slow
def test_no_design_of_a_small_grid_vibrates_faster_than_its_bound():
    part, layouts, values = small("frequency")
    count, first = layouts.sum(axis=1), np.sqrt(values[:, 1]) / (2 * np.pi)
    o = SolidPartOptimization(part, "frequency", limits={"volume_fraction": 7.0 / 12.0},
                              filter_radius=1.0, modes=3, iterations=120)  # fmt: skip
    best = first[count <= 7].max()
    bound = o.bound(tolerance=5e-3)
    assert best * (1 - 1e-9) <= bound.value < 1.5 * best and bound.possible
    design = o.run()
    assert design.layout.sum() <= 7
    assert 0.0 < design.value <= best * (1 + 1e-6)
    light = SolidPartOptimization(part, "mass", limits={"frequency": best}, filter_radius=1.0,
                                  modes=3)  # fmt: skip
    bound = light.bound(tolerance=5e-3)
    assert bound.value / (part.density * part.voxel) <= 7 * (1 + 1e-9)
    # more than the whole box can do: proved impossible
    most = SolidPartOptimization(part, "mass", limits={"frequency": 3 * first[-1]},
                                 filter_radius=1.0, modes=3)  # fmt: skip
    assert not most.bound(iterations=60).possible


# -- designs --------------------------------------------------------------------------------------


def half_beam(shape=(30, 10, 1)):
    """Half of a beam on two supports, loaded in the middle of its top."""
    x, y = shape[:2]
    return SolidPart((x, y, 1), shape, [
        {"type": "fixed", "plane": {"x": "min"}, "components": ["x"]},
        {"type": "fixed", "plane": {"y": "min"}, "box": [[x - 1, 0, 0], [x, 0, 1]],
         "components": ["y"]},
        {"type": "fixed", "plane": {"z": "min"}, "components": ["z"]},
        {"type": "force", "plane": {"y": "max"}, "box": [[0, y, 0], [1, y, 1]],
         "value": [0, -1.0, 0]},
    ], young=1.0, poisson=0.3)  # fmt: skip


@pytest.mark.slow
def test_a_beam_designed_close_to_its_bound_is_solid_and_joined():
    o = SolidPartOptimization(half_beam(), "compliance", limits={"volume_fraction": 0.5},
                              filter_radius=1.5, iterations=200)  # fmt: skip
    design = o.run()
    assert design.joins and design.converged
    assert design.excess <= 1e-9 and design.fraction == pytest.approx(0.5, abs=5e-3)
    assert design.value == pytest.approx(design.history["objective"][-1], rel=0.04)
    design.certify(tolerance=5e-3)
    assert design.bound.gap < 0.01
    assert 0.0 < design.distance < 0.3
    # better than a uniform sheet of the same mass, and than the same beam without its middle
    uniform = np.full(o.part.shape, 0.5)
    assert design.value < o.part.solve(uniform.ravel(), uniform.ravel()).compliances[0]
    # no voxel hangs by an edge
    joined = design.layout[:, :, 0]
    a, b, c, d = joined[:-1, :-1], joined[1:, 1:], joined[1:, :-1], joined[:-1, 1:]
    assert not np.any((a & b & ~c & ~d) | (~a & ~b & c & d))
    summary = design.summary()
    assert summary["bound"]["value"] == design.bound.value and summary["joins"]


def test_welds_fill_the_corners_and_loose_voxels_go():
    o = SolidPartOptimization(half_beam((8, 6, 1)), "compliance",
                              limits={"volume_fraction": 0.5})  # fmt: skip
    layout = np.zeros((8, 6, 1), dtype=bool)
    layout[:4, 5] = layout[4:, 4] = True
    layout[2, 1] = True  # held by nothing
    rho = np.zeros(layout.shape)
    rho[4, 5] = 0.3
    welded = o.welded(layout, rho)
    assert welded[4, 5, 0] and welded.sum() == layout.sum() + 1
    kept = o.joined(welded)
    assert not kept.any()  # nothing of it is on the support of the right
    layout[7] = True
    kept = o.joined(o.welded(layout, rho))
    assert not kept[2, 1, 0] and kept[0, 5, 0] and kept[7, 0, 0]


def held_box(shape, *ends, **options):
    """A beam of voxels of 1, held at its first end."""
    return SolidPart(shape, shape, [{"type": "fixed", "plane": {"x": "min"}}, *ends],
                     young=1000.0, poisson=0.3, density=1e-3, **options)  # fmt: skip


PUSH = {"type": "force", "plane": {"x": "max"}, "value": [0, -1.0, 0]}
WEIGHT = {"type": "gravity", "value": [0, -9.81, 0]}


@pytest.mark.parametrize("objective, shape, fraction", [
    ("compliance", (12, 5, 1), 0.5),
    ("compliance", (16, 6, 1), 0.5),
    ("frequency", (12, 6, 2), 0.3),
])  # fmt: skip
def test_a_design_within_its_mass_holds_its_loads_and_what_it_carries(objective, shape, fraction):
    # the densest voxels that the mass allows do not reach the end of these beams
    end = PUSH
    if objective == "frequency":
        end = {"type": "mass", "plane": {"x": "max"}, "value": 1e-3 * np.prod(shape),
               "at": [shape[0], shape[1] / 2, shape[2] / 2]}  # fmt: skip
    part = held_box(shape, end)
    o = SolidPartOptimization(part, objective, limits={"volume_fraction": fraction},
                              iterations=30)  # fmt: skip
    design = o.run()
    assert design.joins and design.excess <= 1e-9
    if objective == "frequency":  # no part without these voxels, whose mass the modes would miss
        assert design.value < 1.5 * design.history["objective"][-1]


def test_the_voxels_that_bear_the_least_go_first():
    o = SolidPartOptimization(held_box((12, 6, 1), PUSH), limits={"volume_fraction": 0.5})
    frame = np.zeros((12, 6, 1), dtype=bool)
    frame[:, 0] = frame[:, -1] = frame[-1] = frame[4] = frame[9, 1] = True
    branch = np.zeros_like(frame)
    branch[7:10, 2] = True  # it ends in the void, and bears nothing
    rho, n = (frame | branch).astype(float), int(frame.sum())
    state = o.solved(frame | branch)
    kept, after = o._lightened(frame | branch, n, rho, state)
    assert np.array_equal(kept, frame)
    assert after.compliances[0] == pytest.approx(state.compliances[0], rel=1e-3)
    # when fewer are allowed than can hold the end: none of those left can go
    kept, _ = o._lightened(frame, 5, rho, state)
    assert kept[o.part.solid].all() and np.array_equal(o.joined(kept), kept)
    for place in np.flatnonzero(kept & ~o.part.solid):
        fewer = kept.copy()
        fewer.ravel()[place] = False
        assert not o.joined(fewer)[o.part.solid].all()


def densest(o, design, count):
    """The layout of that many of the densest voxels, beside those of the zones and the loads."""
    layout = o.part.solid.copy()
    rho = np.where(o.free, design.filtered, -1.0).ravel()
    layout.ravel()[np.argsort(-rho, kind="stable")[:count]] = True
    return o.joined(o.welded(layout, design.filtered))


@pytest.mark.parametrize("objective, shape, top, mass, iterations, least", [
    ("compliance", (10, 5, 1), [[10, 3, 0], [10, 5, 1]], 0.035, 30, 1.2),  # they make a poor part
    ("frequency", (10, 4, 1), [[10, 2, 0], [10, 4, 1]], 0.032, 30, 1.05),  # not all are needed
    ("compliance", (16, 6, 1), [[14, 6, 0], [16, 6, 1]], 0.043, 15, 1.0),  # the best one
])  # fmt: skip
def test_the_better_of_two_parts_is_kept(objective, shape, top, mass, iterations, least):
    # the densest voxels, as many as the mass allows (a whole number of them, but for the rounding
    # of the last one), against those at least half dense
    end = {"type": "force", "box": top, "value": [0, -1.0, 0]}
    if objective == "frequency":
        end = {"type": "mass", "box": top, "value": 4e-6, "at": [shape[0], shape[1] / 2, 0.5]}
    part = held_box(shape, end)
    o = SolidPartOptimization(part, objective, limits={"mass": mass}, modes=3,
                              iterations=iterations)  # fmt: skip
    design = o.run()
    allowed = round(mass / (part.density * part.voxel))
    count = allowed - int(part.solid.sum())
    while (first := densest(o, design, count)).sum() > allowed:  # (the welds)
        count -= 1
    assert first[part.solid].all()
    ratio = design.value / o.value(o.solved(first), 1.0)
    assert (ratio if objective == "frequency" else 1.0 / ratio) >= least * (1 - 1e-9)
    assert design.joins and design.excess <= 1e-9


def test_the_welds_of_the_solid_zones_alone_pass_the_mass_allowed():
    zones = [{"type": "solid", "box": [[0, 0, 0], [4, 1, 1]]},
             {"type": "solid", "box": [[4, 1, 0], [8, 2, 1]]}]  # fmt: skip
    push = {**PUSH, "box": [[8, 1, 0], [8, 2, 1]]}
    del push["plane"]
    o = SolidPartOptimization(held_box((8, 4, 1), push, zones=zones), iterations=5,
                              limits={"volume_fraction": 8.5 / 32})  # fmt: skip
    design = o.run()
    assert design.layout.sum() == 9 and design.joins  # the two zones, and the voxel between them


def test_a_part_without_a_voxel_half_dense_yet():
    o = SolidPartOptimization(held_box((12, 6, 1)), "frequency", limits={"volume_fraction": 0.3},
                              iterations=3, modes=2)  # fmt: skip
    design = o.run()
    assert not np.any(design.density >= 0.5) and not o.part.solid.any()
    assert design.layout.any() and design.excess <= 1e-9 and design.value > 0


@pytest.mark.parametrize("objective", ["compliance", "frequency"])
def test_the_worth_of_a_voxel_is_what_the_objective_loses_with_it(objective):
    # a bar of square section, whose first two modes have one frequency
    end = {"type": "mass", "plane": {"x": "max"}, "value": 0.05, "at": [6, 1.5, 1.5]}
    part = held_box((6, 3, 3), PUSH if objective == "compliance" else end)
    o = SolidPartOptimization(part, objective, limits={"volume_fraction": 0.5}, modes=2)
    state, h = o.solved(part.inside), 1e-4
    worth = o._worth(state)
    for place in ((1, 0, 2), (4, 1, 0), (5, 1, 1)):
        less = np.ones(part.shape)
        less[place] -= h
        after = part.solve(less.ravel(), less.ravel(), modes=o.modes if o.vibrates else 0,
                           tolerance=1e-12, mode_tolerance=1e-12)  # fmt: skip
        if objective == "compliance":
            lost = after.compliances[0] - state.compliances[0]
        else:
            lost = (2 * np.pi) ** 2 * np.sum(state.frequencies**2 - after.frequencies**2)
        assert worth[place] == pytest.approx(lost / h, rel=5e-3, abs=1e-4 * np.abs(worth).max())


def test_a_mass_that_the_design_does_not_need_is_left_aside():
    part = held_box((12, 4, 1))
    o = SolidPartOptimization(part, "frequency", limits={"volume_fraction": 0.9}, iterations=30,
                              modes=2)  # fmt: skip
    design = o.run()
    assert design.fraction < 0.5  # (the more at its end, the lower its frequency)
    assert design.value > design.history["objective"][-1]


def test_a_symmetric_design_is_the_same_on_both_sides():
    push = {"type": "force", "plane": {"x": "max"}, "value": [-1.0, 0, 0], "at": [10, 3, 2.5]}
    part = held_box((10, 6, 5), push, {**push, "value": [0, 0, -1.0]})
    o = SolidPartOptimization(part, limits={"volume_fraction": 0.45}, symmetry="yz", iterations=25)
    design = o.run()
    assert design.joins and design.excess <= 1e-9
    # nor do the welds choose a side, where the densities are the same
    bars = np.zeros(part.shape, dtype=bool)
    bars[:, 1, 1] = bars[:, 2, 2] = True  # (they meet by an edge)
    bars |= np.flip(bars, 1)
    bars |= np.flip(bars, 2)
    welded = o.welded(bars, np.full(part.shape, 0.5))
    assert welded.sum() > bars.sum()
    for axis in (1, 2):
        assert np.array_equal(design.layout, np.flip(design.layout, axis))
        assert np.array_equal(welded, np.flip(welded, axis))


def test_the_lightest_symmetric_part_has_the_fewest_of_its_densest_voxels():
    # mirror images go together, so that some counts of voxels give the same part
    push = {"type": "force", "box": [[8, 1, 1], [8, 3, 3]], "value": [0, -1.0, 0]}
    part = held_box((8, 4, 4), push)
    cap = 2.5 * part.solve(part.inside, part.inside).compliances[0]
    o = SolidPartOptimization(part, "mass", limits={"compliance": cap}, symmetry="yz",
                              iterations=30)  # fmt: skip
    design = o.run()
    rho, counts = o._mirrored(design.filtered), []
    for level in np.unique(rho[o.free]):
        kept = o.joined(o.welded(part.solid | (o.free & (rho >= level)), rho))
        if kept[part.solid].all() and o.excess(o.solved(kept), kept) <= 0.0:
            counts.append(int(kept.sum()))
    assert design.layout.sum() == min(counts) and design.excess <= 0.0
    assert not np.any(rho[o.free] == design.level)  # it falls between two groups of them


def test_the_density_returned_is_that_of_the_values_told():
    # the iterations end where the projection would become sharper
    o = SolidPartOptimization(half_beam((12, 4, 1)), limits={"volume_fraction": 0.5},
                              iterations=optimizer.SHARPEN)  # fmt: skip
    design = o.run()
    told = design.summary()["before_projection"]
    assert told["objective"] == design.history["objective"][-1]
    assert o.analyse(design.density)[0].compliances[0] == pytest.approx(told["objective"], rel=1e-5)
    assert design.density.sum() / o.part.inside.sum() == pytest.approx(told["fraction"])


@pytest.mark.parametrize("objective, limits, options, message", [
    ("weight", {}, {}, "objective"),
    ("compliance", {}, {}, "volume_fraction"),
    ("compliance", {"volume_fraction": 0.5, "strain": 1}, {}, "among"),
    ("compliance", {"volume_fraction": 0.001}, {}, "solid voxels alone"),
    ("mass", {"volume_fraction": 0.5, "compliance": 2.0}, {}, "is the objective"),
    ("frequency", {"volume_fraction": 0.5}, {}, "density"),
    ("compliance", {"volume_fraction": 0.5}, {"symmetry": "x"}, "not symmetric along x"),
    ("compliance", {"volume_fraction": 0.5}, {"weights": {"a": 1}}, "no case named a"),
    ("compliance", {"volume_fraction": 50}, {}, "a share"),
])  # fmt: skip
def test_optimizations_refused(objective, limits, options, message):
    with pytest.raises(ValueError, match=message):
        SolidPartOptimization(half_beam((8, 6, 1)), objective, limits=limits, **options)


def test_optimizations_without_an_answer_refused():
    carried = {"type": "mass", "plane": {"x": "max"}, "value": 1.0, "at": [6, 2, 0.5]}
    part = held_box((6, 4, 1), {**PUSH, "value": [0, 0, 0]}, carried)
    with pytest.raises(ValueError, match="a load at least"):
        SolidPartOptimization(part, limits={"volume_fraction": 0.5})
    with pytest.raises(ValueError, match="a load at least"):  # one on what is held
        held = {**PUSH, "plane": {"x": "min"}}
        SolidPartOptimization(held_box((6, 4, 1), held), limits={"volume_fraction": 0.5})
    cases = {"down": [PUSH], "none": [{**PUSH, "value": [0, 0, 0]}]}
    with pytest.raises(ValueError, match="a case whose weight is not zero"):
        SolidPartOptimization(held_box((6, 4, 1), cases=cases), limits={"volume_fraction": 0.5},
                              weights={"down": 0.0})  # fmt: skip
    with pytest.raises(ValueError, match="without which nothing"):
        SolidPartOptimization(held_box((6, 4, 1)), "mass", limits={"frequency": 1.0})
    with pytest.raises(ValueError, match="without which nothing"):
        SolidPartOptimization(held_box((6, 4, 1), WEIGHT), "mass", limits={"compliance": 1.0})
    empty = SolidPart((6, 4, 1), (6, 4, 1), [{"type": "fixed", "plane": {"x": "min"}}, carried],
                      young=1000.0, poisson=0.3)  # fmt: skip
    with pytest.raises(ValueError, match="the density of the part"):
        SolidPartOptimization(empty, "frequency", limits={"volume_fraction": 0.5})


@pytest.mark.parametrize("kind", [SolidPartOptimization, ArchitectedOptimization])
def test_a_design_whose_limits_no_part_meets_is_told_all_the_same(kind):
    carried = {"type": "mass", "plane": {"x": "max"}, "value": 1.0, "at": [6, 2, 1]}
    part = held_box((6, 4, 2), carried, cases={"down": [PUSH]})
    least = part.solve(part.inside, part.inside).compliances[0]  # that of the whole box
    o = kind(part, "frequency", iterations=5,
             limits={"volume_fraction": 0.7, "compliance": least / 2})  # fmt: skip
    design = o.run()
    design.certify(iterations=10)
    told = design.summary()["bound"]
    assert not told["possible"] and told["distance"] is None and design.excess > 0.9


def test_the_bound_of_a_part_under_its_weight_alone_is_not_negative(tmp_path, capsys):
    # (the best part is then the lightest, which hardly bends: the bound proves nothing)
    data = {"solid_part_design": {
        "size": [8, 4, 1], "grid": [8, 4, 1], "young": 1000, "poisson": 0.3, "density": 1e-3,
        "conditions": [{"type": "fixed", "plane": {"x": "min"}}, WEIGHT], "iterations": 5,
        "limits": {"volume_fraction": 0.4}, "bound": {"iterations": 5}, "body": False,
    }, "outputs": {"name": "b"}}  # fmt: skip
    (tmp_path / "b.json").write_text(json.dumps(data), encoding="utf-8")
    assert main(["optimize", str(tmp_path / "b.json"), "-o", str(tmp_path)]) == 0
    assert "does better than 0 (proved)\n" in capsys.readouterr().out
    told = json.loads((tmp_path / "solid_part_design.json").read_text(encoding="utf-8"))
    bound = told["design"]["bound"] if "design" in told else told["bound"]
    assert bound["value"] == 0.0 and bound["possible"] and bound["distance"] is None


# -- the body and the run -------------------------------------------------------------------------

BRACKET = {
    "solid_part_design": {
        "size": [30, 16, 5],
        "grid": [30, 16, 5],
        "young": 68900,
        "poisson": 0.33,
        "density": 2.7e-9,
        "zones": [
            {"type": "solid", "name": "pad", "cylinder": {"center": [25, 8, 0], "radius": 4}},
            {"type": "void", "name": "bore", "cylinder": {"center": [25, 8, 0], "radius": 2}},
        ],
        "conditions": [
            {"type": "fixed", "plane": {"x": "min"}},
            {"type": "mass", "names": ["bore"], "value": 2e-4, "at": [25, 8, 10]},
        ],
        "cases": {"down": [{"type": "force", "names": ["bore"], "value": [0, 0, -10]}]},
        "objective": "mass",
        "limits": {"frequency": 300},
        "symmetry": "y",
        "iterations": 6,
        "modes": 2,
        "body": {"size": 1.0, "order": 1, "mesher": "stuffing"},
    },
    "outputs": {"directory": "out", "name": "b", "image": ["npz"], "body": ["stl", "step"]},
}


def test_a_section_solid_part_design_run_by_morphogen_optimize(tmp_path, capsys):
    (tmp_path / "b.json").write_text(json.dumps(BRACKET), encoding="utf-8")
    assert main(["optimize", str(tmp_path / "b.json"), "-o", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert "solid and void: mass" in text and "its smooth body" in text
    out = tmp_path / "out"
    data = json.loads((out / "solid_part_design.json").read_text(encoding="utf-8"))
    assert data["excess"] <= 0.0 and data["joins"]
    assert data["frequencies"][0] >= 300
    assert data["body"]["mass"] == pytest.approx(data["mass"], rel=0.05)
    assert data["body"]["frequencies"][0] == pytest.approx(data["frequencies"][0], rel=0.15)
    assert data["body"]["compliances"]["down"] == pytest.approx(data["compliances"]["down"],
                                                                rel=0.25)  # fmt: skip
    for name in ("b_layout.npz", "b_density.npz", "b_zones.npz", "b.stl", "b.step", "b_body.vtu",
                 "history.csv"):  # fmt: skip
        assert (out / name).stat().st_size > 0


@pytest.mark.parametrize("kernel", [False, True])
def test_a_step_file_without_true_bores_is_told(tmp_path, monkeypatch, caplog, kernel):
    """Without gmsh the STEP file of a design is a solid of plane triangles: no cylinder is in it,
    and the run says so."""
    if kernel:
        pytest.importorskip("gmsh")
    else:
        monkeypatch.setattr("morphogen.optimization.solid_parts.run.find_spec", lambda name: None)
    spec = json.loads(json.dumps(BRACKET))
    spec["solid_part_design"].update(grid=[15, 8, 3], iterations=2, limits={"frequency": 1})
    spec["solid_part_design"]["body"]["size"] = 4.0
    spec["outputs"] = {"directory": "out", "name": "b", "body": ["step"]}
    run_solid_part_design(load_solid_part_config(spec, base_dir=tmp_path))
    text = (tmp_path / "out" / "b.step").read_text(encoding="utf-8")
    assert ("CYLINDRICAL_SURFACE" in text) == kernel
    assert ("gmsh is missing: b.step is a solid of plane triangles" in caplog.text) != kernel


def test_the_body_of_a_whole_block_is_the_block_with_its_bore():
    from morphogen.mesh.conforming import has_mmg

    if not has_mmg():
        pytest.skip("MMG")
    o = build_solid_part_design(load_solid_part_config(BRACKET))
    design = whole(o)
    mesh = design.body.mesh(2.5, 2)
    areas = {f.name: f.area for f in mesh.body.faces.values()}
    assert areas["bore"] == pytest.approx(2 * np.pi * 2 * 5, rel=0.02)
    checked = design.body.check(mesh=mesh)
    exact = (30 * 16 - np.pi * 4) * 5 * 2.7e-9
    assert checked["mass"] == pytest.approx(exact, rel=5e-3)
    # the bore of radius 2 on voxels of 1: the frequency within a few per cent
    assert checked["frequencies"][0] == pytest.approx(design.frequencies[0], rel=0.05)


def whole(o):
    """The design that keeps every voxel."""
    from morphogen.optimization.solid_parts.optimizer import SolidPartDesign

    part = o.part
    layout = part.inside.copy()
    density = layout.astype(float)
    return SolidPartDesign(o, layout, density, density, 0.5, o.solved(layout), history={},
                           iterations=0, converged=True, time_s=0.0)  # fmt: skip


def two_bars(length=1.0):
    """Two bars of 4 x 3 and 3 x 3 and 6 long, on both sides of a void zone of one box, each pulled
    by a case of its own; all multiplied by a ``length``."""
    ends = {"left": [[0, 0, 6], [4, 3, 6]], "right": [[7, 0, 6], [10, 3, 6]]}
    part = SolidPart(length * np.array([10, 3, 6]), (10, 3, 6),
                     [{"type": "fixed", "plane": {"z": "min"}}],
                     young=70e3, poisson=0.0, density=2.7e-9,
                     zones=[{"type": "void", "box": length * np.array([[4, -1, -1], [7, 4, 7]])}],
                     cases={k: [{"type": "traction", "plane": {"z": "max"}, "value": [0, 0, 50],
                                 "box": length * np.array(box)}] for k, box in ends.items()},
                     )  # fmt: skip
    return whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))


@pytest.mark.parametrize("mesher", ["mmg", "stuffing"])
def test_the_body_of_a_design_in_two_pieces_has_both(tmp_path, mesher, caplog):
    from morphogen.io.meshes import read_stl
    from morphogen.mesh.conforming import has_mmg

    if mesher == "mmg" and not has_mmg():
        pytest.skip("MMG")
    design = two_bars()
    mesh = design.body.mesh(2.0, mesher=mesher)
    checked = design.body.check(mesh=mesh)
    assert checked["mass"] == pytest.approx((12 + 9) * 6 * 2.7e-9)
    # the work of a traction t at the end of a bar: t^2 A H / E
    assert checked["compliances"] == pytest.approx(
        {"left": 50**2 * 12 * 6 / 70e3, "right": 50**2 * 9 * 6 / 70e3})  # fmt: skip
    assert read_stl(design.body.write(tmp_path / "bars.stl", mesh=mesh)).volume() == pytest.approx(
        (12 + 9) * 6)  # fmt: skip
    assert not caplog.records


def test_the_cad_body_of_a_design_in_two_pieces_has_both(tmp_path, caplog):
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    design = two_bars()
    body = read_cad(write_design(design, tmp_path / "bars.step", mesher="stuffing"),
                    unit="millimeter")  # fmt: skip
    assert sorted(s.volume for s in body.solids) == pytest.approx([54, 72])
    assert sorted(f.area for f in body.faces.values()) == pytest.approx(
        sorted([9, 9, 18, 18, 18, 18, 12, 12, 18, 18, 24, 24]))  # fmt: skip
    assert not caplog.records
    # a zone that leaves 0.2 of the right bar at its end, where the design has no voxel
    cut = {"type": "void", "box": [[7, -1, -1], [9.8, 4, 7]]}
    part = SolidPart((10, 3, 6), (10, 3, 6), design.part.conditions, young=1.0, poisson=0.0,
                     zones=[*design.part.zones, cut],
                     cases={"left": design.part.cases["left"]})  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
    body = read_cad(write_design(design, tmp_path / "bar.step", mesher="stuffing"),
                    unit="millimeter")  # fmt: skip
    assert [s.volume for s in body.solids] == pytest.approx([72])
    assert "4.8 % of the volume of the CAD body is left out: no support holds it" in caplog.text


def test_a_thin_piece_of_a_design_is_kept_in_its_cad_body():
    """A deck of one voxel on two posts, above a block: 1,090 of the 16,390 voxels of its box."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import _session
    from morphogen.optimization.solid_parts.cad import _held

    part = SolidPart((88, 12, 18), (88, 12, 18), [
        {"type": "fixed", "plane": {"z": "min"}},
        {"type": "force", "plane": {"z": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3)  # fmt: skip
    boxes = [(0, 0, 0, 85, 12, 15), (0, 0, 17, 88, 12, 1), (87, 0, 0, 1, 1, 18),
             (87, 11, 0, 1, 1, 18)]  # fmt: skip
    layout = np.zeros(part.shape, dtype=bool)
    for x, y, z, a, b, c in boxes:
        layout[x : x + a, y : y + b, z : z + c] = True
    body = SimpleNamespace(part=part, design=SimpleNamespace(layout=layout))
    with _session("pieces") as session:
        occ = session.gmsh.model.occ
        block, *deck = [(3, occ.addBox(*box)) for box in boxes]
        deck = occ.fuse(deck[:1], deck[1:])[0]
        crumb = (3, occ.addBox(86.2, 5, 5, 0.2, 2, 2))
        kept = _held(session, [block, *deck, crumb], [body], 1.0, np.zeros(3))
    assert kept == [block, *deck]


def test_the_small_support_of_a_large_piece_is_seen():
    """Two plates on a table, held across it on one voxel of each: one of 800 and 800."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import _session
    from morphogen.optimization.solid_parts.cad import _held

    pins = [{"type": "fixed", "components": ["x", "y"], "plane": {"z": "min"},
             "box": [[x, 19, 0], [x + 1, 20, 0]]} for x in (19, 60)]  # fmt: skip
    part = SolidPart((81, 20, 2), (81, 20, 2), [
        {"type": "fixed", "components": ["z"], "plane": {"z": "min"}}, *pins,
        {"type": "force", "plane": {"z": "max"}, "value": [0, 0, -1]},
    ], young=1.0, poisson=0.3, zones=[{"type": "void", "box": [[40, -1, -1], [41, 21, 3]]}],
    )  # fmt: skip
    body = SimpleNamespace(part=part, design=SimpleNamespace(layout=part.inside))
    with _session("plates") as session:
        plates = [(3, session.gmsh.model.occ.addBox(x, 0, 0, 40, 20, 2)) for x in (0, 41)]
        assert _held(session, plates, [body], 1.0, np.zeros(3)) == plates


def test_a_large_support_that_does_not_hold_a_piece_is_looked_at_a_few_times(monkeypatch):
    """A plate on a table that holds it across only, beside another that is clamped."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import _session
    from morphogen.optimization.solid_parts.cad import _held

    part = SolidPart((40, 20, 2), (40, 20, 2), [
        {"type": "fixed", "components": ["z"], "plane": {"z": "min"}},
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"z": "max"}, "value": [0, 0, -1]},
    ], young=1.0, poisson=0.3)  # fmt: skip
    body = SimpleNamespace(part=part, design=SimpleNamespace(layout=part.inside))
    firm, looks = part._firm, []
    monkeypatch.setattr(part, "_firm", lambda *a: looks.append(a) or firm(*a))
    with _session("plates") as session:
        plates = [(3, session.gmsh.model.occ.addBox(x, 0, 0, 19, 20, 2)) for x in (0, 21)]
        assert _held(session, plates, [body], 1.0, np.zeros(3)) == plates[:1]
    assert len(looks) < 20  # the second one stands on 380 voxels


def test_a_block_cut_in_two_by_two_zones_that_overlap(tmp_path):
    """Triangles of its rough part near the edges of both, which the CAD kernel cuts."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    slots = [[[6.11, -1, 2.9], [6.91, 6, 8]], [[5.65, -1, -1], [6.45, 6, 8]]]
    part = SolidPart((15, 5, 7), (15, 5, 7), [
        {"type": "fixed", "plane": {"z": "min"}},
        {"type": "force", "plane": {"z": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, zones=[{"type": "void", "box": b} for b in slots])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    body = read_cad(write_design(design, tmp_path / "a.step", mesher="stuffing"), unit="millimeter")
    assert sorted(s.volume for s in body.solids) == pytest.approx(
        [5.65 * 35, (15 - 6.45) * 35 - 0.46 * 5 * 4.1])  # fmt: skip


def test_solids_larger_than_their_design_are_refused(tmp_path, monkeypatch, caplog):
    """A failure of the CAD kernel: refused, and another size of triangles for a final shape."""
    pytest.importorskip("gmsh")
    from morphogen.optimization.solid_parts import cad
    from morphogen.optimization.solid_parts.shape import shape_design

    part = SolidPart((12, 3, 3), (12, 3, 3), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=70e3, poisson=0.3, density=2.7e-9,
                     cases={"weight": [{"type": "gravity", "value": [0, 0, -9810]}]})  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    cut, sizes = cad._cut_body, []

    def failed(session, *args, size, **options):
        sizes.append(size)
        if size > 0.95:
            return [(3, session.gmsh.model.occ.addBox(-1, -1, -1, 14, 5, 5))]
        return cut(session, *args, size=size, **options)

    monkeypatch.setattr(cad, "_cut_body", failed)
    with pytest.raises(ValueError, match="solids of 350 mm³ for a design in 108 mm³; another size"):
        cad.write_design(design, tmp_path / "a.step", size=1.0, mesher="stuffing")
    shape = shape_design(design, tmp_path / "b.step", limits=1.0, rounds=0, element=1.5,
                         mesher="stuffing")  # fmt: skip
    assert sizes == pytest.approx([1.0, 1.0, 0.9])
    assert shape.mass == pytest.approx(2.7e-9 * 108)
    assert "the body in triangles of 1 is left: the CAD kernel failed" in caplog.text


def test_what_a_slot_thinner_than_a_voxel_cuts_off_is_left_out(tmp_path, caplog):
    """The voxels do not know of the slot: they join what the true shapes do not."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.shape import shape_design

    part = SolidPart((12, 3, 3), (12, 3, 3), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=70e3, poisson=0.3, density=2.7e-9,
                     zones=[{"type": "void", "box": [[4.9, -1, -1], [5.1, 4, 4]]}],
                     cases={"weight": [{"type": "gravity", "value": [0, 0, -9810]}]})  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    shape = shape_design(design, tmp_path / "bar.step", limits=1.0, rounds=0, element=1.5,
                         mesher="stuffing")  # fmt: skip
    body = read_cad(shape.path, unit="millimeter")
    assert [s.volume for s in body.solids] == pytest.approx([4.9 * 9])
    assert shape.mass == pytest.approx(2.7e-9 * 4.9 * 9)
    assert "58 % of the volume of the CAD body is left out: no support holds it" in caplog.text


def test_a_zone_that_goes_far_beyond_the_box_is_cut_without_a_warning(tmp_path, caplog):
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    part = SolidPart((10, 6, 4), (10, 6, 4), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, zones=[
        {"type": "void", "box": [[3, 2, -1], [6, 4, 5]]},
        {"type": "solid", "name": "floor", "box": [[-100, -100, 0], [100, 100, 1]]},
    ])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    path = write_design(design, tmp_path / "part.step", mesher="stuffing")
    (solid,) = read_cad(path, unit="millimeter").solids
    assert solid.volume == pytest.approx(10 * 6 * 4 - 3 * 2 * 3)
    assert not caplog.records


def test_the_files_of_a_design_with_a_closed_cavity_keep_it(tmp_path, caplog):
    """A cube of 8 with a cavity of 4 drawn by a zone, then with one of its layout alone."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    for zones in ([{"type": "void", "box": [[2, 2, 2], [6, 6, 6]]}], []):
        part = SolidPart((8, 8, 8), (8, 8, 8), [
            {"type": "fixed", "plane": {"z": "min"}},
            {"type": "force", "plane": {"z": "max"}, "value": [0, 0, 1]},
        ], young=1.0, poisson=0.3, zones=zones)  # fmt: skip
        design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
        design.layout[2:6, 2:6, 2:6] = False
        mesh = design.body.mesh(2.0, 1, mesher="stuffing")
        rough = read_cad(design.body.write(tmp_path / "rough.step", mesh=mesh), unit="millimeter")
        assert [s.volume for s in rough.solids] == pytest.approx([mesh.body.volume])
        path = write_design(design, tmp_path / "part.step", mesher="stuffing")
        (solid,) = read_cad(path, unit="millimeter").solids
        assert solid.volume == pytest.approx(8**3 - 4**3, rel=1e-9 if zones else 0.03)
    assert "left out" not in caplog.text


@pytest.mark.parametrize("voxels, told", [((1, 1, 1), False), ((2, 3, 3), True)])
def test_what_no_support_holds_is_left_out_of_the_body(voxels, told, caplog):
    """A blob that a level leaves apart from the design, told when it is more than a voxel."""
    from morphogen.optimization.solid_parts.cad import Blank

    part = SolidPart((12, 5, 5), (12, 5, 5), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"z": "max"}, "box": [[0, 0, 5], [4, 5, 5]], "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3)  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
    design.layout = part.centres()[..., 0] < 5
    design.filtered = design.layout.astype(float)
    blob = tuple(slice(first, first + n) for first, n in zip((8, 1, 1), voxels, strict=True))
    design.body._field[blob] = 0.7
    surfaces = [design.body.mesh(1.0, mesher="stuffing").body.surface,
                Blank(design.body, 0.1).surface(1.0, "stuffing")]  # fmt: skip
    assert max(s.vertices[:, 0].max() for s in surfaces) < 6.5
    assert surfaces[0].volume() == pytest.approx(5**3, rel=1e-2)
    assert ("of the body of the design, apart from the rest, is left out" in caplog.text) == told


@pytest.fixture(params=["mmg", "stuffing"])
def mesher(request):
    from morphogen.mesh.conforming import has_mmg

    if request.param == "mmg" and not has_mmg():
        pytest.skip("MMG")
    return request.param


@pytest.mark.parametrize("unit", [1.0, 1e-3, 1e3])
def test_the_body_of_a_block_keeps_its_volume_in_any_unit(unit, mesher):
    # a bore of 8 voxels of area on 12 voxels: the body has more than the volume of the voxels
    part = SolidPart([12 * unit, 8 * unit, 2 * unit], (12, 8, 2), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, zones=[{"type": "void", "name": "bore", "cylinder": {
        "center": [6 * unit, 4 * unit, 0], "axis": "z", "radius": 1.6 * unit}}])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    assert design.layout.sum() == 2 * (96 - 12)
    mesh = design.body.mesh(unit, 1, mesher=mesher)
    exact = 2 * (96 - np.pi * 1.6**2) * unit**3
    assert np.abs(mesh.mesh.volumes()).sum() == pytest.approx(exact, rel=5e-3)
    assert mesh.mesh.nodes.max(axis=0) == pytest.approx(part.size)


def test_every_voxel_of_a_design_stays_on_its_side_of_the_body():
    bores = {f"b{x}{y}": {"center": [x, y, 0], "axis": "z", "radius": 1.6}
             for x in (4, 12, 20) for y in (4, 12)}  # fmt: skip
    part = SolidPart((24, 16, 1), (24, 16, 1), [
        {"type": "fixed", "names": ["b44", "b412", "b124"]},
        {"type": "force", "names": ["b1212", "b204", "b2012"], "value": [0, 1, 0]},
    ], young=1.0, poisson=0.3,
       zones=[{"type": "void", "name": k, "cylinder": c} for k, c in bores.items()])  # fmt: skip
    design = SolidPartOptimization(part, limits={"volume_fraction": 0.7}, iterations=40).run()
    held = design.body.contains(part.centres().reshape(-1, 3)).reshape(part.shape)
    assert np.array_equal(held[part.inside], design.layout[part.inside])


def frame(edges, layers):
    """A frame of two windows and their diagonals, all of one voxel, in the middle of some layers: a
    surface of four handles."""
    shape = (15, 9, layers)
    part = SolidPart(np.multiply(edges, shape), shape, [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3)  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    layout = np.zeros(shape, dtype=bool)
    layout[:, [0, -1], layers // 2] = layout[[0, 7, -1], :, layers // 2] = True
    steps = np.arange(8)
    layout[steps, steps, layers // 2] = layout[steps, steps + 1, layers // 2] = True
    layout[steps + 7, steps, layers // 2] = layout[steps + 7, steps + 1, layers // 2] = True
    density = 0.5 + np.random.default_rng(1).uniform(0.1, 0.3, shape) * np.where(layout, 1, -1)
    design.layout, design.filtered = layout, density
    volume = np.prod(part.size) * design.body.voxelize([12 * n for n in shape]).data.mean()
    return design, volume


@pytest.mark.parametrize("edges, layers", [((1, 1, 10), 1), ((1, 1, 2), 3), ((1, 1, 1), 3)])
def test_the_members_of_one_voxel_are_whole_by_default(edges, layers, mesher):
    design, volume = frame(edges, layers)
    mesh = design.body.mesh(mesher=mesher)
    surface = mesh.body.surface
    lines = np.sort(surface.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    assert len(surface.vertices) - len(np.unique(lines, axis=0)) + len(surface.faces) == -6
    assert np.abs(mesh.mesh.volumes()).sum() == pytest.approx(volume, rel=0.03)


@pytest.mark.parametrize("size", [2.5, 3.0, 4.0])
def test_a_web_thinner_than_the_elements_is_whole(size):
    """Two blocks joined by a plate of one voxel, which elements of 3 voxels do not see."""
    from morphogen.kernels.meshes import surface_parity
    from morphogen.mesh.conforming import has_mmg

    if not has_mmg():
        pytest.skip("MMG")
    part = SolidPart((12, 13, 5), (12, 13, 5), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3)  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    design.layout[3:-3] = False
    design.layout[:, 4] = True
    design.filtered = design.layout.astype(float)
    mesh = design.body.mesh(size, 1, mesher="mmg").mesh
    places = mesh.nodes - 0.5
    held = surface_parity(places, mesh.free_faces(), part.shape) > 0
    assert np.array_equal(held, design.layout)
    exact = np.prod(part.size) * design.body.voxelize([10 * n for n in part.shape]).data.mean()
    assert np.abs(mesh.volumes()).sum() == pytest.approx(exact, rel=0.01)


def test_the_members_of_one_voxel_are_whole_in_the_cad_body(tmp_path, mesher):
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    design, volume = frame((1, 1, 1), 3)
    body = read_cad(write_design(design, tmp_path / "a.step", mesher=mesher), unit="millimeter")
    assert len(body.solids) == 1
    assert body.volume == pytest.approx(volume, rel=0.1)


@pytest.mark.parametrize("patch, area", [
    ({"box": [[12, 3, 3], [12, 5, 5]]}, 4),  # smaller than an element
    ({"plane": {"x": "max"}, "box": [[11, 1, 1], [13, 7, 7]]}, 36),
    ({"sphere": {"center": [12, 4, 4], "radius": 2.9}}, 16),
])  # fmt: skip
def test_a_load_per_area_has_the_same_total_on_the_body(patch, area, mesher):
    clamp = {"type": "fixed", "plane": {"x": "min"}}
    part = SolidPart((12, 8, 8), (12, 8, 8), [clamp], young=1.0, poisson=0.3, cases={
        "down": [{"type": "traction", **patch, "value": [0, 0, -2]}],
        "along": [{"type": "pressure", **patch, "value": 3}]})  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    mesh = design.body.mesh(mesher=mesher)
    for case, total in (("down", [0, 0, -2 * area]), ("along", [-3 * area, 0, 0])):
        loads = design.body.problem(case, mesh=mesh).load_vector()[0].reshape(-1, 3)
        assert loads.sum(axis=0) == pytest.approx(total)
        middle = np.abs(loads).sum(axis=1) @ mesh.mesh.nodes / np.abs(loads).sum()
        assert middle == pytest.approx([12, 4, 4], abs=0.5)
    compliances = design.body.check(mesh=mesh)["compliances"]
    assert compliances["down"] == pytest.approx(design.compliances["down"], rel=0.1)


def test_a_patch_smaller_than_a_triangle_acts_on_the_nearest_one(mesher):
    """One voxel of the end of a beam, on elements of three."""
    part = SolidPart((12, 8, 8), (12, 8, 8), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "traction", "box": [[12, 3, 5], [12, 4, 6]], "value": [0, 0, -2]},
    ], young=1.0, poisson=0.3)  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(3.0, mesher=mesher)
    loads = body.problem(part.case_names[0], mesh=mesh).load_vector()[0].reshape(-1, 3)
    assert loads.sum(axis=0) == pytest.approx([0, 0, -2])
    middle = np.abs(loads).sum(axis=1) @ mesh.mesh.nodes / np.abs(loads).sum()
    assert middle == pytest.approx([12, 3.5, 5.5], abs=1.5)


@pytest.mark.parametrize("size, across", [(1.0, 0.05), (None, 0.1)])
def test_a_pressure_on_a_bore_acts_on_its_true_area(mesher, caplog, size, across):
    """On a bore of radius 2.6, 6 voxels wide, and on 60 degrees of it on each side of an axis,
    which whole triangles end, one farther on one side than on the other."""
    bore = {"type": "void", "name": "bore"}
    bore["cylinder"] = {"center": [6, 6, 0], "axis": "z", "radius": 2.6}
    load = {"type": "pressure", "names": ["bore"], "value": 2.0}
    part = SolidPart((12, 12, 4), (12, 12, 4), [
        {"type": "fixed", "plane": {"x": "min"}},
    ], young=1.0, poisson=0.3, zones=[bore], cases={
        "whole": [load], "side": [{**load, "normal": [-1, 0, 0], "angle": 60}]})  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(size, mesher=mesher)
    loads = body.problem("whole", mesh=mesh).load_vector()[0].reshape(-1, 3)
    said = [r.getMessage() for r in caplog.records if "times the area" in r.getMessage()]
    assert len(said) == 1 and said[0].startswith("pressure_1 (names ['bore']): ")
    ratio = float(re.search(r"have ([\d.]+) times", said[0])[1])
    assert ratio == pytest.approx(5.2 / 6, abs=0.02)
    away = mesh.mesh.nodes[:, :2] - 6
    away /= np.linalg.norm(away, axis=1, keepdims=True)
    assert np.sum(loads[:, :2] * away) == pytest.approx(2.0 * 2 * np.pi * 2.6 * 4, rel=0.03)
    loads = body.problem("side", mesh=mesh).load_vector()[0].reshape(-1, 3)
    along, *aside = loads.sum(axis=0) / (2.0 * 2 * 2.6 * np.sin(np.pi / 3) * 4)
    assert along == pytest.approx(1, abs=0.05) and aside == pytest.approx([0, 0], abs=across)


@pytest.mark.parametrize("shape, zone, exact, area, error", [
    # the top of a block slopes by 1 over its length of 10: p times its projection
    ((10, 4, 5), {"beyond": {"point": [0, 0, 5], "normal": [1, 0, 10]}}, 40, 40 * np.sqrt(1.01),
     1e-9),
    # from its middle on: the other half stays flat, in the plane of the side
    ((4, 16, 5), {"beyond": {"point": [0, 8, 5], "normal": [0, 1, 25]}}, 32,
     32 * np.sqrt(1 + 25**-2), 1e-9),
    # a groove 0.4 deep along the top, of a radius of 30
    ((4, 16, 5), {"cylinder": {"center": [0, 8, 34.6], "axis": "x", "radius": 30}},
     8 * np.sqrt(30**2 - 29.6**2), 240 * np.arccos(29.6 / 30), 0.03),
    # a round bar in its box: p times its side
    ((6, 12, 12), {"cylinder": {"center": [0, 6, 6], "axis": "x", "radius": 20, "inner": 6}},
     72 * np.pi, 72 * np.pi, 0.01),
], ids=["slope", "half", "groove", "bar"])  # fmt: skip
def test_a_pressure_acts_up_to_the_sides_of_the_box(shape, zone, exact, area, error, mesher,
                                                    caplog):  # fmt: skip
    """A zone less than half a voxel from the side of the box has no voxel there."""
    part = SolidPart(shape, shape, [{"type": "fixed", "plane": {"x": "min"}}], young=1.0,
                     poisson=0.3, zones=[{"type": "void", "name": "cut", **zone}],
                     cases={"p": [{"type": "pressure", "names": ["cut"], "value": 1}]})  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    for nodes, loads in (
        (part.nodes, part.forces[..., 0]),
        (mesh.mesh.nodes, body.problem("p", mesh=mesh).load_vector()[0]),
    ):
        loads = loads.reshape(-1, 3)
        if "inner" not in zone.get("cylinder", ()):
            total = -loads[:, 2].sum()
        else:
            away = nodes[:, 1:] - 6
            far = np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
            total = -np.sum(loads[:, 1:] * away / far)
        assert total == pytest.approx(exact, rel=error)
    # a traction on it: its true area in the voxels too
    where = dataclasses.replace(part.cases["p"][0], kind="traction", value=np.array([1.0, 0, 0]))
    assert part._drawn_areas(part._selected(where)).sum() == pytest.approx(area, rel=0.03)
    assert "times the area" not in caplog.text


def test_a_blind_bore_is_pushed_on_its_bottom(mesher, caplog):
    """Drawn through a block, then closed by a base flush with the side of the box."""
    bore = {"center": [5, 5, 0], "axis": "z", "radius": 2.5}
    part = SolidPart((10, 10, 6), (10, 10, 6), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3, zones=[
                         {"type": "void", "name": "bore", "cylinder": bore},
                         {"type": "solid", "box": [[0, 0, 0], [10, 10, 2]]}],
                     cases={"p": [{"type": "pressure", "names": ["bore"], "value": 1}]},
                     )  # fmt: skip
    assert not (part._sides() & (part._normals[:, 2] < 0) & (part._behind >= 0)).any()
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    loads = body.problem("p", mesh=body.mesh(mesher=mesher)).load_vector()[0].reshape(-1, 3)
    assert loads.sum(axis=0) == pytest.approx([0, 0, -np.pi * 2.5**2], rel=0.01, abs=0.05)


@pytest.mark.parametrize("zone, left", [
    # a bore of a large radius that enters by less than half a voxel: two flat bands are left
    ({"cylinder": {"center": [0, 8, -11.55], "axis": "x", "radius": 12}},
     6 * (16 - 2 * np.sqrt(12**2 - 11.55**2))),
    ({"beyond": {"point": [0, 8, 0], "normal": [0, 0.18, -1]}}, 6 * 8),  # a slope of 10 degrees
], ids=["bore", "slope"])  # fmt: skip
def test_a_plane_takes_what_is_left_flat_on_a_side_of_the_box(zone, left, mesher, caplog):
    part = SolidPart((6, 16, 8), (6, 16, 8), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3, zones=[{"type": "void", "name": "cut", **zone}],
                     cases={"p": [{"type": "pressure", "plane": {"z": "min"}, "value": 1}]},
                     )  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    loads = body.problem("p", mesh=body.mesh(mesher=mesher)).load_vector()[0].reshape(-1, 3)
    assert loads.sum(axis=0) == pytest.approx([0, 0, left], rel=0.01, abs=0.01)
    assert part.forces[..., 0].sum(axis=0) == pytest.approx([0, 0, left], rel=0.06)


@pytest.mark.parametrize("zone", [
    {"beyond": {"point": [0, 0, 0], "normal": [-1, 1.8e-3, 0]}},
    {"cylinder": {"center": [200, 5, 0], "axis": "z", "radius": 1000, "inner": 200}},
], ids=["lean", "crown"])  # fmt: skip
def test_an_end_that_is_hardly_flat_is_held_whole(zone, mesher):
    """The end of a bar that leans by 0.018 voxel, or is crowned by 0.06: by its plane, all of it is
    held. Held beside its crest alone, the bar was 50 times softer, and its body 400 times."""
    part = SolidPart((20, 10, 6), (20, 10, 6), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [60, 0, 0]},
    ], young=1.0, poisson=0.3, zones=[{"type": "void", "name": "end", **zone}])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    exact = 60**2 * 20 / (10 * 6)
    assert design.state.compliances == pytest.approx([exact], rel=0.02)
    found = design.body.check(mesh=design.body.mesh(mesher=mesher))["compliances"]
    assert list(found.values()) == pytest.approx([exact], rel=0.02)


@pytest.mark.parametrize("radius, width, origin", [
    (100.0, 20, (0, 0, 0)), (200.0, 20, (0, 0, 0)),
    # its crest on a row of voxels, from one to the next of which it turns by 3.8 degrees
    (15.0, 7, (0, 0, 0)), (15.0, 7, (1.1, 2.2, 3.3)),
])  # fmt: skip
def test_a_crowned_top_is_pushed_whole_by_its_plane_as_by_its_name(radius, width, origin, mesher):
    """A cylinder along x tangent to the top of the box: 0.25 to 0.5 voxel lower at the edges."""
    centre = np.add(origin, [3, width / 2, 6 - radius]).tolist()
    crown = {"center": centre, "axis": "x", "radius": 1e4, "inner": radius}
    part = SolidPart((6, width, 6), (6, width, 6), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3, origin=origin,
                     zones=[{"type": "void", "name": "crown", "cylinder": crown}], cases={
                         "plane": [{"type": "pressure", "plane": {"z": "max"}, "value": 1}],
                         "name": [{"type": "pressure", "names": ["crown"], "value": 1}]},
                     )  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    for k, case in enumerate(part.case_names):
        loads = body.problem(case, mesh=mesh).load_vector()[0].reshape(-1, 3)
        for total in (part.forces[..., k].sum(axis=0), loads.sum(axis=0)):
            assert total == pytest.approx([0, 0, -6 * width], rel=0.001, abs=0.01)


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("top", [
    {"beyond": {"point": [2, 0, 6], "normal": [np.sin(np.pi / 180), 0, np.cos(np.pi / 180)]}},
    {"cylinder": {"center": [0, 7, -194], "axis": "x", "radius": 1e4, "inner": 200}},
], ids=["lean", "crown"])  # fmt: skip
def test_a_shallow_recess_goes_by_its_name_in_a_top_that_is_hardly_flat(top, order, mesher):
    """A spot face 0.3 voxel deep in a top that leans by 1 degree, or in a crown that leaves no
    voxel flat: its floor has the name of its zone, listed first or last."""
    spot = {"center": [8, 7, 5.7], "axis": "z", "radius": 4, "from": 0, "to": 9}
    zones = [{"type": "void", "name": "top", **top}, {"type": "void", "name": "spot",
                                                      "cylinder": spot}]  # fmt: skip
    part = SolidPart((16, 14, 6), (16, 14, 6), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3, zones=zones[::order], cases={
                         "plane": [{"type": "pressure", "plane": {"z": "max"}, "value": 1}],
                         "name": [{"type": "pressure", "names": ["spot"], "value": 1}]},
                     )  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    for k, (case, exact) in enumerate((("plane", 16 * 14 - 16 * np.pi), ("name", 16 * np.pi))):
        loads = body.problem(case, mesh=mesh).load_vector()[0].reshape(-1, 3)
        assert -part.forces[:, 2, k].sum() == pytest.approx(exact, rel=0.05)
        # (the stuffing rounds the edge of a recess in a curved top, by 11 % of this small floor)
        assert -loads[:, 2].sum() == pytest.approx(exact, rel=0.01 if mesher == "mmg" else 0.12)


def test_a_plane_leaves_a_shallow_recess_to_its_name(mesher):
    """0.1 deep in voxels of 2 x 2 x 0.5: a step all the same, a fifth of a voxel high."""
    recess = {"type": "void", "name": "recess", "box": [[2, 2, 2.9], [9, 9, 4]]}
    part = SolidPart((8, 8, 3), (4, 4, 6), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3, zones=[recess], cases={
                         "plane": [{"type": "pressure", "plane": {"z": "max"}, "value": 1}],
                         "name": [{"type": "pressure", "names": ["recess"], "value": 1}]},
                     )  # fmt: skip
    assert part.forces[:, 2].sum(axis=0) == pytest.approx([-(8 * 8 - 6 * 6), -6 * 6])
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    for case, exact in (("plane", 8 * 8 - 6 * 6), ("name", 6 * 6)):
        loads = body.problem(case, mesh=mesh).load_vector()[0].reshape(-1, 3)
        assert loads[:, 2].sum() == pytest.approx(-exact, rel=0.03)


def test_the_floor_of_a_recess_goes_by_its_name_beside_a_thin_rim(mesher):
    """A recess 0.3 deep that leaves a rim of 0.4 voxel around it: the voxels have no flat face
    there, and the plane takes them all; the body has both."""
    recess = {"type": "void", "name": "recess", "box": [[0.4, 0.4, 5.7], [9.6, 9.6, 9]]}
    part = SolidPart((10, 10, 6), (10, 10, 6), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3, zones=[recess], cases={
                         "plane": [{"type": "pressure", "plane": {"z": "max"}, "value": 1}],
                         "name": [{"type": "pressure", "names": ["recess"], "value": 1}]},
                     )  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    for case, exact in (("plane", 100), ("name", 9.2**2)):
        loads = body.problem(case, mesh=mesh).load_vector()[0].reshape(-1, 3)
        assert loads.sum(axis=0) == pytest.approx([0, 0, -exact], rel=0.01, abs=0.01)


@pytest.mark.parametrize("cut", ["slot", "draft"])
def test_a_pressure_on_one_voxel_keeps_its_direction(cut, mesher):
    """On each face of the voxels of a block cut by a slot, or of the flat ones of a block whose end
    leans by 20 degrees, smaller than the triangles of its body: beside an edge, or across the slot,
    the nearest triangle may look another way."""
    wide = (3.49, 3.7) if mesher == "mmg" else (3.0, 4.0)  # (not under an element of the stuffing)
    shape, zone = {
        "slot": ((7, 4, 4), {"box": [[wide[0], -1, 1], [wide[1], 9, 9]]}),
        "draft": ((8, 6, 6), {"beyond": {"point": [7, 0, 6], "normal": [0.9397, 0, 0.3420]}}),
    }[cut]
    given = {"young": 1.0, "poisson": 0.3, "zones": [{"type": "void", "name": cut, **zone}]}
    clamp = {"type": "fixed", "plane": {"z": "min"}}
    bare = SolidPart(shape, shape, [clamp], **given)
    on = (bare._behind < 0) | (cut == "slot")
    corners, normals = bare.nodes[bare.faces[on]], bare._normals[on]
    boxes = np.stack([corners.min(axis=1) - 1e-3, corners.max(axis=1) + 1e-3], axis=1)
    part = SolidPart(shape, shape, [clamp], **given, cases={
        str(k): [{"type": "pressure", "box": b.tolist(), "normal": n.tolist(), "value": 1}]
        for k, (b, n) in enumerate(zip(boxes, normals, strict=True))})  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    totals = [body.problem(c, mesh=mesh).load_vector()[0].reshape(-1, 3).sum(axis=0)
              for c in part.case_names]  # fmt: skip
    np.testing.assert_allclose(totals, -normals, atol=0.05)


@pytest.mark.parametrize("end", [-3e-4, 1e-2])
def test_a_cad_pocket_that_ends_beside_the_sides_of_the_box(tmp_path, end, mesher):
    """Drawn a hair short of three sides of the box, or beyond them: open there all the same. Its
    three walls keep their areas up to these sides, where they lost 12 to 17 %."""
    gmsh = pytest.importorskip("gmsh")
    size, low = np.array([12.0, 10, 8]), np.array([8.3, 6.4, 4.7])
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.addBox(*low, *(size + end - low))
    gmsh.model.occ.synchronize()
    gmsh.write(path := str(tmp_path / "pocket.step"))
    gmsh.finalize()
    part = SolidPart(size, size.astype(int), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3,
                     zones=[{"type": "void", "name": "pocket", "file": path}],
                     cases={"p": [{"type": "pressure", "names": ["pocket"], "value": 1}]},
                     )  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    loads = body.problem("p", mesh=body.mesh(mesher=mesher)).load_vector()[0].reshape(-1, 3)
    d = size - low
    assert loads.sum(axis=0) == pytest.approx(-d[[1, 0, 0]] * d[[2, 2, 1]], rel=0.03)


@pytest.mark.parametrize("top, size, exact", [
    ("rounds", (16, 12, 8), 10 * 6), ((100.0, 9), (6, 20, 6), 6 * 20),
    ((40.0, 3), (6, 12, 6), 6 * 12), ("drafts", (4, 30, 5), 4 * 30),
    ("hair", (16, 12, 8), 10 * 6), ("recess", (4, 36, 5), 4 * 18), ("roof", (20, 16, 6), 14 * 10),
], ids=["rounds", "crown", "rough crown", "drafts", "hair", "recess", "roof"])  # fmt: skip
def test_the_plane_of_a_top_drawn_by_a_cad_file(tmp_path, top, size, exact, mesher):
    """A flat top, without the rounded edges of 3 voxels around it, half of which are less than half
    a voxel deep (136 mm2 for 60); crowns of a radius in nine facets of 1.3 degrees and in three of
    6, whole, though the middle one is flat; a flat top with drafts of 3 degrees on two sides; the
    first one 0.005 voxel under the side of the box; two lands beside a recess 0.45 deep, without
    its ramps of 5 degrees nor its floor; a land with slopes of 10 degrees that meet in mitres."""
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    if top in ("rounds", "hair"):
        box = occ.addBox(0, 0, 0, *size[:2], size[2] - 0.005 * (top == "hair"))
        occ.synchronize()
        occ.fillet([box], [e for _, e in gmsh.model.getEntities(1)], [3.0])
    elif top == "roof":
        rings = []
        for d, z in ((0, 0), (0, size[2] - 3 * np.tan(np.radians(10.0))), (3, size[2])):
            x, y = size[0] - d, size[1] - d
            corners = [occ.addPoint(a, b, z) for a, b in ((d, d), (x, d), (x, y), (d, y))]
            ring = zip(corners, corners[1:] + corners[:1], strict=True)
            rings.append(occ.addWire([occ.addLine(a, b) for a, b in ring]))
        occ.addThruSections(rings, makeRuled=True)
    else:
        if top == "drafts":
            y = np.array([0.0, 7.0, 23.0, 30.0])
            z = np.array([-7.0, 0.0, 0.0, -7.0]) * np.tan(np.radians(3.0))
        elif top == "recess":
            ramp = 0.45 / np.tan(np.radians(5.0))
            y = np.array([0.0, 9.0, 9.0 + ramp, 27.0 - ramp, 27.0, 36.0])
            z = np.array([0.0, 0.0, -0.45, -0.45, 0.0, 0.0])
        else:
            radius, facets = top
            y = np.linspace(0, size[1], facets + 1)
            z = np.sqrt(radius**2 - (y - size[1] / 2) ** 2)
        outline = [(0, 0), (size[1], 0), *zip(y[::-1], z[::-1] - z.max() + size[2], strict=True)]
        corners = [occ.addPoint(0, a, b) for a, b in outline]
        ring = [occ.addLine(a, b) for a, b in zip(corners, corners[1:] + corners[:1], strict=True)]
        occ.extrude([(2, occ.addPlaneSurface([occ.addCurveLoop(ring)]))], size[0], 0, 0)
    occ.synchronize()
    gmsh.write(path := str(tmp_path / "space.step"))
    gmsh.finalize()
    part = SolidPart(size, size, [{"type": "fixed", "plane": {"z": "min"}}], young=1.0,
                     poisson=0.3, zones=[{"type": "void", "name": "space", "outside": path}],
                     cases={"p": [{"type": "pressure", "plane": {"z": "max"}, "value": 1}]},
                     )  # fmt: skip
    assert part.forces[..., 0].sum(axis=0) == pytest.approx([0, 0, -exact], abs=1e-9)
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    loads = body.problem("p", mesh=body.mesh(mesher=mesher)).load_vector()[0].reshape(-1, 3)
    assert loads.sum(axis=0) == pytest.approx([0, 0, -exact], rel=0.05, abs=0.1)


def test_a_crown_of_a_solid_zone_is_pushed_whole(mesher):
    """A tube of a radius of 80 that fills the void above a block, 0.45 voxel lower at the edges:
    its plane took the row of voxels at its crest alone, and none of the body."""
    tube = {"center": [0, 8.5, 8 - 80], "axis": "x", "radius": 80, "inner": 77}
    part = SolidPart((12, 17, 8), (12, 17, 8), [{"type": "fixed", "plane": {"z": "min"}}],
                     young=1.0, poisson=0.3, zones=[
                         {"type": "void", "box": [[-1, -1, 7], [13, 18, 9]]},
                         {"type": "solid", "cylinder": tube}],
                     cases={"p": [{"type": "pressure", "plane": {"z": "max"}, "value": 1}]},
                     )  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    loads = body.problem("p", mesh=body.mesh(mesher=mesher)).load_vector()[0].reshape(-1, 3)
    for total in (part.forces[..., 0].sum(axis=0), loads.sum(axis=0)):
        assert total == pytest.approx([0, 0, -12 * 17], rel=0.002, abs=0.05)


@pytest.mark.parametrize("long", [1, 3])
def test_a_plane_leaves_a_shallow_groove_along_long_voxels(long):
    """0.2 deep along x, its rims edges of 16 degrees, however long its voxels."""
    groove = {"center": [0, 7.5, 6 + 5 - 0.2], "axis": "x", "radius": 5}
    part = SolidPart((8 * long, 15, 6), (8, 15, 6), [{"type": "fixed", "plane": {"z": "min"}}],
                     young=1.0, poisson=0.3, zones=[{"type": "void", "cylinder": groove}],
                     cases={"p": [{"type": "pressure", "plane": {"z": "max"}, "value": 1}]},
                     )  # fmt: skip
    assert part.forces[:, 2].sum() == pytest.approx(-8 * long * (15 - 3))


def test_a_load_on_a_patch_of_a_slope_keeps_its_total(mesher):
    """Half of a top that slopes by 1 in 10, taken by a box: the other axes do not count."""
    half = {"box": [[0, 0, 4], [4, 6, 6]], "normal": [0, 0, 1], "angle": 30}
    part = SolidPart((8, 6, 5), (8, 6, 5), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3, zones=[
                         {"type": "void", "beyond": {"point": [0, 0, 5], "normal": [1, 0, 10]}}],
                     cases={"p": [{"type": "pressure", **half, "value": 1}]})  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    loads = body.problem("p", mesh=body.mesh(mesher=mesher)).load_vector()[0].reshape(-1, 3)
    for total in (part.forces[..., 0].sum(axis=0)[2], loads.sum(axis=0)[2]):
        assert total == pytest.approx(-4 * 6)


def test_a_support_by_a_cad_file_as_large_as_the_box(tmp_path, mesher):
    """The design space of a plate with a bore: its name takes the bore, not the sides."""
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    occ.cut([(3, occ.addBox(0, 0, 0, 16, 10, 4))], [(3, occ.addCylinder(10, 5, -1, 0, 0, 6, 3))])
    occ.synchronize()
    gmsh.write(path := str(tmp_path / "space.step"))
    gmsh.finalize()
    part = SolidPart((16, 10, 4), (16, 10, 4), [{"type": "fixed", "names": ["space"]}],
                     young=1.0, poisson=0.3,
                     zones=[{"type": "void", "name": "space", "outside": path}],
                     cases={"f": [{"type": "force", "plane": {"x": "min"}, "value": [0, 0, 1]}]},
                     )  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    held = ~np.isnan(body.problem("f", mesh=mesh).prescribed()[0]).reshape(-1, 3).all(axis=1)
    for nodes in (part.nodes[part.held.any(axis=1)], mesh.mesh.nodes[held]):
        far = np.hypot(nodes[:, 0] - 10, nodes[:, 1] - 5)
        assert far.max() < 3.8 and np.ptp(nodes[:, 2]) == pytest.approx(4)


def test_a_load_on_a_piece_that_is_left_out_is_refused():
    """A bar cut along its length by a slot of 0.3 voxel, one half clamped and the other pulled."""
    from morphogen.mesh.conforming import has_mmg

    if not has_mmg():
        pytest.skip("MMG")
    part = SolidPart((14, 8, 4), (14, 8, 4), [
        {"type": "fixed", "plane": {"x": "min"}, "box": [[0, 0, 0], [0, 4, 4]]},
    ], young=1.0, poisson=0.3, zones=[{"type": "void", "box": [[-1, 3.6, -1], [15, 3.9, 5]]}],
       cases={"p": [{"type": "traction", "plane": {"x": "max"}, "box": [[14, 4, 0], [14, 8, 4]],
                     "value": [1, 0, 0]}]})  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher="mmg")
    assert mesh.mesh.nodes[:, 1].max() == pytest.approx(3.6, abs=0.01)
    with pytest.raises(ValueError, match=r"traction_1 .*: the body has no material where it acts"):
        body.check(mesh=mesh)


@pytest.mark.parametrize("height, layers, radius", [(18, 6, 2.0), (10, 1, 3.0)])
def test_the_whole_wall_of_a_bore_in_long_voxels_bears_its_load(height, layers, radius, mesher):
    # between two layers of 3 mm the wall is a voxel away from those that it leaves, and more in
    # the edge of a plate of one layer, which the bore cuts in two
    bore = {"center": [0, 8, height / 2], "axis": "x", "radius": radius}
    part = SolidPart(
        (8, 16, height), (8, 16, layers), [{"type": "fixed", "names": ["bore"]}],
        young=1.0, poisson=0.3, zones=[{"type": "void", "name": "bore", "cylinder": bore}],
        cases={"p": [{"type": "pressure", "names": ["bore"], "value": 1},
                     {"type": "force", "plane": {"x": "max"}, "value": [1, 0, 0]}]},
    )  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    problem = body.problem("p", mesh=mesh)
    away = mesh.mesh.nodes[:, 1:] - [8, height / 2]
    away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    total = np.sum(problem.load_vector()[0].reshape(-1, 3)[:, 1:] * away)
    assert total == pytest.approx(2 * np.pi * radius * 8, rel=0.02)
    held, loaded = (c.where.triangles(mesh) for c in problem.conditions if c.where.names)
    assert np.array_equal(held, loaded)


def test_the_name_of_a_pin_in_a_plate_of_one_layer_takes_its_side(mesher):
    # half a voxel, 10 mm, behind the top of the pin is out of it
    pin = {"center": [0, 10, 10], "axis": "x", "radius": 4}
    part = SolidPart((8, 20, 20), (8, 20, 1), [{"type": "fixed", "plane": {"x": "min"}}],
                     young=1.0, poisson=0.3,
                     zones=[{"type": "void", "cylinder": {**pin, "radius": 8, "from": 2}},
                            {"type": "solid", "name": "pin", "cylinder": pin}],
                     cases={"p": [{"type": "pressure", "names": ["pin"], "value": 1}]})  # fmt: skip
    body = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0})).body
    mesh = body.mesh(mesher=mesher)
    (taken,) = (c.where.triangles(mesh) for c in body.problem("p", mesh=mesh).conditions[1:])
    x = mesh.mesh.nodes[mesh.faces[:, :3]] - [0, 10, 10]
    side = np.all(np.abs(np.hypot(x[..., 1], x[..., 2]) - 4) < 0.2, axis=1)
    areas = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    assert areas[side & taken].sum() == pytest.approx(2 * np.pi * 4 * 6, rel=0.05)
    assert areas[side & ~taken].sum() < 0.05 * 2 * np.pi * 4 * 6


PAD = {"type": "solid", "name": "pad", "cylinder": {"radius": 3, "from": 4}}
BOSS = {"type": "solid", "name": "boss", "cylinder": {"radius": 4}}
BORE = {"type": "void", "name": "bore", "cylinder": {"radius": 2}}
AIR = {"type": "void", "name": "air", "box": [[-1, -1, 2], [17, 13, 7]]}
PIN = {"type": "solid", "name": "pin", "cylinder": {"radius": 3, "from": 2}}


@pytest.mark.parametrize("zones, ends, side", [
    ([PAD], 9 * np.pi, 0),  # flush with the top, the design around it
    ([BOSS, BORE], 24 * np.pi, 24 * np.pi),  # two rings, and the bore that is cut in it
    ([AIR, PIN], 9 * np.pi, 24 * np.pi),  # its top and its side, in the air
], ids=["pad", "boss", "pin"])  # fmt: skip
def test_the_name_of_a_solid_zone_takes_its_faces_on_the_body(zones, ends, side, mesher):
    place = {"center": [8, 6, 0], "axis": "z"}
    zones = [{**z, "cylinder": {**place, **z["cylinder"]}} if "cylinder" in z else z for z in zones]
    name = next(z["name"] for z in zones if z["type"] == "solid")
    part = SolidPart((16, 12, 6), (16, 12, 6), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "traction", "names": [name], "value": [0, 1, 0]},
    ], young=1.0, poisson=0.3, zones=zones)  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    mesh = design.body.mesh(1.0, mesher=mesher)
    loads = design.body.problem("loads", mesh=mesh).load_vector()[0].reshape(-1, 3)
    assert loads.sum(axis=0) == pytest.approx([0, ends + side, 0], rel=0.05)
    areas = {n: sum(f.area for f in mesh.body.faces.values() if f.name == n)
             for n in (name, "bore")}  # fmt: skip
    own = {"boss": (ends, side)}.get(name, (ends + side, 0))  # the side of the boss is the bore's
    assert (areas[name], areas["bore"]) == pytest.approx(own, rel=0.05)


def test_what_a_design_does_not_reach_is_left_out_of_its_body(mesher, caplog):
    """A deck on one leg, held by two bores: the design reaches one of them."""
    bores = [{"type": "void", "name": f"bolt{k}", "cylinder": {"center": [x, 3, 0], "axis": "z",
              "radius": 1, "to": 3}} for k, x in enumerate((3, 11))]  # fmt: skip
    part = SolidPart((14, 6, 6), (14, 6, 6), [
        *[{"type": "fixed", "names": [f"bolt{k}"]} for k in range(2)],
        {"type": "pressure", "names": ["deck"], "value": 2.0},
    ], young=1.0, poisson=0.3, zones=[
        *bores, {"type": "solid", "name": "deck", "box": [[0, 0, 4], [14, 6, 6]]}])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    design.layout[6:, :, :4] = False
    design.filtered = design.layout.astype(float)
    mesh = design.body.mesh(mesher=mesher)
    design.layout[9, 2, 1] = True  # a crumb beside the bore, that the mesh does not have
    # the pressure acts on the top of the deck and on its sides, not under it
    problem = design.body.problem("loads", mesh=mesh)
    loads = problem.load_vector()[0].reshape(-1, 3).sum(axis=0)
    assert loads[2] == pytest.approx(-2 * 14 * 6)
    assert np.abs(loads[:2]).max() < 4.0  # (the edges of the triangles do not follow its own)
    assert "fixed_2 (names ['bolt1']) does not hold the body" in caplog.text
    held = mesh.mesh.nodes[~np.isnan(problem.prescribed()[0]).reshape(-1, 3).all(axis=1)]
    assert np.hypot(held[:, 0] - 3, held[:, 1] - 3).max() < 1.2
    design.layout[:] = False
    with pytest.raises(ValueError, match="no material where it acts"):
        design.body.problem("loads", mesh=mesh)


def test_the_mesh_of_a_design_that_fills_its_box():
    from morphogen.mesh.conforming import has_mmg

    if not has_mmg():
        pytest.skip("MMG")
    part = SolidPart((6, 4, 3), (6, 4, 3), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3,
       zones=[{"type": "solid", "box": [[0, 0, 0], [3, 4, 3]]}])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 1.0}))
    mesh = design.body.mesh(order=1, mesher="mmg")  # nothing to cut: no face with a label
    assert np.abs(mesh.mesh.volumes()).sum() == pytest.approx(72.0)
    assert mesh.body.area == pytest.approx(108.0)


def test_the_cad_body_has_the_true_bores_seats_and_planes(tmp_path):
    from morphogen.mesh.conforming import has_mmg

    pytest.importorskip("gmsh")
    if not has_mmg():
        pytest.skip("MMG")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    bolt = {"center": [4, 5, 0], "axis": "z"}
    part = SolidPart((16, 10, 6), (16, 10, 6), [
        {"type": "fixed", "names": ["bolt"]},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, density=1.0, zones=[
        {"type": "solid", "cylinder": {**bolt, "radius": 3, "from": 0, "to": 2}},
        {"type": "void", "name": "head", "cylinder": {**bolt, "radius": 3, "from": 2}},
        {"type": "void", "name": "bolt", "cylinder": {**bolt, "radius": 1.5, "to": 2}},
        {"type": "void", "beyond": {"point": [16, 5, 2], "normal": [1, 0, 1]}},
    ])  # fmt: skip
    o = SolidPartOptimization(part, limits={"volume_fraction": 0.9})
    path = write_design(whole(o), tmp_path / "part.step", size=2.0)
    body = read_cad(path, unit="millimeter")
    assert len(body.solids) == 1
    wedge = 10 * 4**2 / 2  # beyond the slanted plane
    exact = 16 * 10 * 6 - np.pi * 9 * 4 - np.pi * 1.5**2 * 2 - wedge
    assert body.volume == pytest.approx(exact, rel=5e-3)
    round_ = [f.area for f in body.faces.values() if f.kind == "Cylinder"]
    assert sorted(round_) == pytest.approx([2 * np.pi * 1.5 * 2, 2 * np.pi * 3 * 4], rel=1e-3)
    seat = [f for f in body.faces.values() if f.kind == "Plane" and abs(f.centroid[2] - 2) < 1e-6]
    assert seat[0].area == pytest.approx(np.pi * (9 - 1.5**2), rel=1e-3)


def drilled(folder, origin, unit):
    """A block of 20 x 10 x 6 mm, its lengths in a ``unit``, cut by zones without ends, given by
    points far from its box: a bore and its seat by a point of their axis, a plane by one of its
    points, a space by a CAD file."""
    from morphogen.io.cad import UNITS, shape_step

    x, y, z = origin
    space = shape_step(folder / "space.step",
                       {"box": {"size": [20, 8, 6], "origin": [x, y + 1, z]}},
                       unit="millimeter")  # fmt: skip

    def of(*lengths):
        return [v / UNITS[unit] for v in lengths]

    bolt = {"center": of(x + 5, y + 5, 0), "axis": "z"}
    part = SolidPart(of(20, 10, 6), (20, 10, 6), [
        {"type": "fixed", "plane": {"z": "min"}},
        {"type": "force", "plane": {"x": "min"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, origin=of(x, y, z), zones=[
        {"type": "void", "cylinder": {**bolt, "radius": str(1.5 / UNITS[unit])}},
        {"type": "void", "cylinder": {**bolt, "radius": 2.5 / UNITS[unit], "to": None,
                                      "from": (z + 4) / UNITS[unit]}},
        {"type": "void", "beyond": {"point": of(x + 16, 0, 0), "normal": [1, 0, 0]}},
        {"type": "void", "name": "space", "outside": str(space), "unit": unit},
    ])  # fmt: skip
    return whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))


@pytest.mark.parametrize("origin, unit", [
    ((0, 0, 0), "millimeter"), ((-900, 1700, 2000), "millimeter"), ((0, 0, 0), "meter"),
    ((60, 0, -80), "inch"), ((1e5, -3e4, 2e5), "millimeter"),
])  # fmt: skip
def test_the_cad_body_is_the_same_wherever_its_box_stands_and_in_any_unit(tmp_path, origin, unit):
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    design = drilled(tmp_path, origin, unit)
    body = read_cad(write_design(design, tmp_path / "part.step", mesher="stuffing", unit=unit),
                    unit="millimeter")  # fmt: skip
    bore, seat = np.pi * 1.5**2, np.pi * 2.5**2
    assert body.volume == pytest.approx(16 * 8 * 6 - 4 * bore - 2 * seat)
    planes = [16 * 6, 16 * 6, 8 * 6, 8 * 6, 16 * 8 - bore, 16 * 8 - seat, seat - bore]
    areas = {k: sorted(f.area for f in body.faces.values() if f.kind == k)
             for k in ("Plane", "Cylinder")}  # fmt: skip
    assert areas["Plane"] == pytest.approx(sorted(planes))
    assert areas["Cylinder"] == pytest.approx([2 * np.pi * 2.5 * 2, 2 * np.pi * 1.5 * 4])
    assert np.subtract(body.bounds, origin) == pytest.approx(np.array([[0, 1, 0], [16, 9, 6]]))
    mesh = design.body.mesh(order=1, mesher="stuffing")
    rough = read_cad(design.body.write(tmp_path / "rough.step", unit=unit, mesh=mesh), unit=unit)
    assert rough.volume == pytest.approx(mesh.body.volume, rel=1e-6)
    if unit != "millimeter":  # the zone of the CAD file has the lengths of the design
        with pytest.raises(ValueError, match="zone space: a CAD file read in millimeter, the unit"):
            write_design(design, tmp_path / "part.step", mesher="stuffing")


@pytest.mark.parametrize("away", [11, 1e7])
def test_a_part_far_from_the_origin_keeps_each_of_its_cuts(tmp_path, away):
    """A ring, a ball and the space of a CAD file cut out of a block of 24 x 12 x 8 mm, at 11 times
    its diagonal and at 10 million times."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad, shape_step
    from morphogen.optimization.solid_parts.cad import write_design

    size = np.array([24.0, 12.0, 8.0])
    x, y, z = at = (away * 28 * np.array([-0.577, -0.6131, 0.5396])).round(1) - size / 2
    hole = {"center": [x + 21.5, y + 3, 0], "axis": "z", "radius": 0.7}
    space = shape_step(tmp_path / "space.step", {
        "box": {"size": [24, 10, 8], "origin": [x, y + 1, z]}, "holes": [hole]})  # fmt: skip
    part = SolidPart(tuple(size), (12, 6, 4), [
        {"type": "fixed", "plane": {"z": "min"}},
        {"type": "force", "plane": {"x": "min"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, origin=tuple(at), zones=[
        {"type": "void", "cylinder": {"center": [x + 14, y + 6, z], "axis": "z", "radius": 3,
                                      "inner": 2, "from": 5}},
        {"type": "void", "sphere": {"center": [x + 19, y + 6, z + 8], "radius": 2}},
        {"type": "void", "outside": str(space)},
    ])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
    body = read_cad(write_design(design, tmp_path / "part.step", mesher="stuffing"),
                    unit="millimeter")  # fmt: skip
    exact = 24 * 10 * 8 - np.pi * (0.7**2 * 8 + (3**2 - 2**2) * 3 + 2 / 3 * 2**3)
    assert body.volume == pytest.approx(exact)
    assert np.subtract(body.bounds, at) == pytest.approx(np.array([[0, 1, 0], [24, 11, 8]]))


@pytest.mark.parametrize("centre, radius", [((9, 5, 5), 2), ((9.8, 5.5, 5.1), 0.7)])
def test_a_ball_that_passes_a_side_of_the_box_is_cut_out_of_its_file(tmp_path, centre, radius):
    """The STEP file of one sphere would give the rest of it back."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    part = SolidPart((10, 10, 10), (5, 5, 5), [
        {"type": "fixed", "plane": {"z": "min"}},
        {"type": "force", "plane": {"z": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3,
        zones=[{"type": "void", "sphere": {"center": centre, "radius": radius}}])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
    body = read_cad(write_design(design, tmp_path / "part.step", mesher="stuffing"),
                    unit="millimeter")  # fmt: skip
    out = radius - (10 - centre[0])  # the height of the cap beyond the side
    cap = np.pi * out**2 * (3 * radius - out) / 3
    assert body.volume == pytest.approx(1000 - (4 / 3 * np.pi * radius**3 - cap))


def test_two_designs_far_apart_in_one_cad_file(tmp_path):
    """Each is cut near the origin: two blocks with a bore, 100 m apart."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    designs = []
    for x in (0.0, 1e5):
        bore = {"center": [x + 5, 5, 0], "axis": "z", "radius": 1.5}
        part = SolidPart((20, 10, 6), (10, 5, 3), [
            {"type": "fixed", "plane": {"z": "min"}},
            {"type": "force", "plane": {"z": "max"}, "value": [0, 0, 1]},
        ], young=1.0, poisson=0.3, origin=(x, 0, 0),
            zones=[{"type": "void", "cylinder": bore}])  # fmt: skip
        designs.append(whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9})))
    body = read_cad(write_design(designs, tmp_path / "both.step", mesher="stuffing"),
                    unit="millimeter")  # fmt: skip
    assert [s.volume for s in body.solids] == pytest.approx(2 * [1200 - np.pi * 1.5**2 * 6])
    assert np.array(body.bounds) == pytest.approx(np.array([[0, 0, 0], [1e5 + 20, 10, 6]]))


@pytest.mark.parametrize("kernel", [False, True])
def test_the_files_of_a_part_in_metres(tmp_path, monkeypatch, kernel):
    """The lengths of a configuration in metres: millimetres in the STEP file, the numbers of the
    part in the STL one."""
    from morphogen.io.cad import step_length_unit
    from morphogen.io.meshes import read_stl

    if kernel:
        pytest.importorskip("gmsh")
    else:
        monkeypatch.setattr("morphogen.optimization.solid_parts.run.find_spec", lambda name: None)
    bore = {"center": [0.025, 0.008, 0], "radius": 0.002}
    spec = {"size": [0.030, 0.016, 0.005], "grid": [15, 8, 3], "young": 68.9e9, "poisson": 0.33,
            "zones": [{"type": "void", "name": "bore", "cylinder": bore}],
            "conditions": [{"type": "fixed", "plane": {"x": "min"}},
                           {"type": "force", "names": ["bore"], "value": [0, 0, -10]}],
            "limits": {"volume_fraction": 0.9}, "iterations": 2,
            "body": {"size": 0.004, "order": 1, "mesher": "stuffing"}}  # fmt: skip
    files = {"formats": ["stl", "step"], "unit": "m"}
    run_solid_part_design(load_solid_part_config(
        {"solid_part_design": spec, "outputs": {"directory": "out", "body": files}},
        base_dir=tmp_path))  # fmt: skip
    path = tmp_path / "out" / "part.step"
    points = re.findall(r"CARTESIAN_POINT\('[^']*',\(([^,)]*),([^,)]*),([^,)]*)\)\)",
                        path.read_text(encoding="utf-8"))  # fmt: skip
    points = np.array(points, dtype=float)
    assert step_length_unit(path) == "millimeter"
    assert np.ptp(points, axis=0)[:2] == pytest.approx([30, 16], rel=0.2)  # (of its curves too)
    points = read_stl(tmp_path / "out" / "part.stl").vertices
    assert np.ptp(points, axis=0)[:2] == pytest.approx([0.030, 0.016], rel=0.05)


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 0, 3, 1)])
def test_the_cad_body_has_the_solid_zones_that_follow_void_ones(tmp_path, order):
    """A plate with two bores, a post without ends in one and a plug in the other, as zones in two
    orders, then cut at 3 of its 4: the faces of the box cut the post and the plug too."""
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import write_design

    left, right = {"center": [5, 5, 0]}, {"center": [15, 5, 0]}
    zones = [
        {"type": "void", "cylinder": {**left, "radius": 1.5}},
        {"type": "solid", "cylinder": {**left, "radius": 1}},
        {"type": "void", "cylinder": {**right, "radius": 1.5}},
        {"type": "solid", "cylinder": {**right, "radius": 2, "to": 1}},
    ]
    part = SolidPart((20, 10, 4), (20, 10, 4), [
        {"type": "fixed", "plane": {"z": "min"}},
        {"type": "force", "plane": {"x": "min"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, zones=[
        *(zones[k] for k in order), {"type": "void", "beyond": {"point": [0, 0, 3], "normal": "z"}},
    ])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
    body = read_cad(write_design(design, tmp_path / "part.step", mesher="stuffing"),
                    unit="millimeter")  # fmt: skip
    bore, post = np.pi * 1.5**2, np.pi * 3
    assert sorted(s.volume for s in body.solids) == pytest.approx([post, 600 - 6 * bore + bore])
    assert np.array(body.bounds) == pytest.approx(np.array([[0, 0, 0], [20, 10, 3]]))


def test_a_cylinder_with_round_ends():
    spec = {"center": [0, 0, 1], "axis": "z", "radius": 3, "from": 0, "round": 1}
    zone = Zone.from_config({"type": "void", "cylinder": spec})
    x = np.array([[0, 0, 1.5], [0, 0, 0.5], [3, 0, 9], [4, 0, 5], [3, 0, 1], [2, 0, 1], [2, 0, 3]])
    corner = np.sqrt(2.0) - 1.0
    assert zone.distance(x) == pytest.approx([-0.5, 0.5, 0.0, 1.0, corner, 0.0, -1.0])
    for wrong in ({"round": 4}, {"inner": 1}):
        with pytest.raises(ValueError, match="round, from 0 to the radius"):
            Zone.from_config({"type": "void", "cylinder": {**spec, **wrong}}).sides()


def test_corners_close_to_a_tool_are_moved_into_it():
    from morphogen.optimization.solid_parts.cad import _cleared

    disc = Zone.from_config({"type": "void", "cylinder": {"center": [0, 0, 0], "axis": "z",
                                                          "radius": 2, "from": 0}})  # fmt: skip
    tool = list(disc.sides().values())
    x = np.array([[2.05, 0, 3], [1.95, 0, 3], [0.5, 0, 0.02], [2.05, 0, -0.05], [2.3, 0, 3],
                  [0, 0, 1.0]])  # fmt: skip
    y = _cleared(x, [tool], 0.1)
    # those less than 0.1 from it on each side are 0.1 to 0.2 in it, in the same order
    assert y[:4] == pytest.approx(np.array([[1.875, 0, 3], [1.825, 0, 3], [0.5, 0, 0.16],
                                            [1.875, 0, 0.125]]), abs=1e-6)  # fmt: skip
    assert (y[4:] == x[4:]).all()
    # a triangle whose corners are all near the edge of the tool keeps an area
    x = np.array([[2.05, 0, 0.05], [1.98, 0, 0.02], [2.02, 0, -0.06]])
    (a, b, c), (d, e, f) = x, _cleared(x, [tool], 0.1)
    assert np.cross(e - d, f - d) == pytest.approx(np.cross(b - a, c - a) / 4, rel=1e-3)


@pytest.mark.parametrize("width", [0.2, 0.3, 0.5])
def test_corners_stop_at_the_middle_of_a_thin_tool(width):
    """A slot a fifth to half a voxel wide, its corners kept a fifth of a voxel away from a tool."""
    from morphogen.optimization.solid_parts.cad import CLEAR, _cleared

    slot = Zone.from_config({"type": "void", "box": [[0, -9, -9], [width, 9, 9]]})
    x = np.linspace(-0.19, width + 0.19, 40)
    y = _cleared(np.stack([x, x, x], axis=1), [list(slot.sides().values())], CLEAR)[:, 0]
    assert (np.minimum(y, width - y) > min(CLEAR, width / 3) - 1e-6).all()
    assert (np.diff(y[x < 0.5 * width]) > 0).all() and (np.diff(y[x > 0.5 * width]) > 0).all()


def test_the_cad_body_of_two_parts_joined_by_a_link_and_its_fillets(tmp_path):
    from morphogen.mesh.conforming import has_mmg

    pytest.importorskip("gmsh")
    if not has_mmg():
        pytest.skip("MMG")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.cad import Blank, write_design

    def post(at):  # a foot, a wall on it, and a seat cut by a tool with a round corner
        part = SolidPart((8, 8, 8), (8, 8, 8), [
            {"type": "fixed", "plane": {"z": "min"}},
            {"type": "force", "plane": {"x": "min"}, "value": [0, 0, 1]},
        ], young=1.0, poisson=0.3, density=1.0, origin=(at, 0, 0), zones=[
            {"type": "solid", "box": [[at, 0, 0], [at + 8, 8, 3]]},
            {"type": "solid", "box": [[at, 0, 0], [at + 3, 8, 8]]},
            {"type": "void", "cylinder": {"center": [at + 6, 4, 2], "axis": "z", "radius": 1.5,
                                          "from": 0, "round": 0.5}},
        ])  # fmt: skip
        design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
        design.layout = part.solid
        design.filtered = part.solid.astype(float)
        design.body._level = 0.0  # (its surfaces on the faces of the voxels)
        return design

    first, second = post(0.0), post(20.0)
    link = {"type": "solid", "box": [[7.7, 3, 0.5], [20.3, 5, 2.5]]}
    path = write_design([first, second], tmp_path / "pair.step", joined=[link], fillet=1.0,
                        skin=0.0)  # fmt: skip
    body = read_cad(path, unit="millimeter")
    assert len(body.solids) == 1
    r = 0.5  # what the round corner of the tool leaves around the seat
    left = 2 * np.pi * r**2 * ((1 - np.pi / 4) * 1.5 - r * (5 / 6 - np.pi / 4))
    seat = np.pi * 1.5**2 - left
    each = 8 * 8 * 3 + 3 * 8 * 5 + (1 - np.pi / 4) * 8 - seat
    # (within what triangles of 1.5 voxels leave of its smooth surface, 1.2 % without a fillet)
    assert body.volume == pytest.approx(2 * each + 12 * 2 * 2, rel=1.5e-2)
    assert sum(f.kind == "Torus" for f in body.faces.values()) == 2
    inner = np.array([[3.4, 1.0, 3.4]])  # in the corner that a ball of radius 2 does not reach
    assert Blank(first.body, 0.0).level_set_at(inner)[0] > 0.1
    assert Blank(first.body, 0.0, 2.0).level_set_at(inner)[0] < -0.1


@pytest.mark.parametrize("half, filled", [(1.7, True), (2.2, False)])
def test_the_fillets_leave_no_thin_web_between_two_struts(half, filled):
    """Two struts of radius 1.5 whose axes are 2 ``half`` apart, and fillets of radius 1: the balls
    that touch both from either side leave a web between them, 1.7 or 0.4 thick."""
    from morphogen.optimization.solid_parts.cad import Blank

    axes = [{"center": [8 + side * half, 4, 0], "axis": "z", "radius": 1.5} for side in (-1, 1)]
    part = SolidPart((16, 8, 4), (32, 16, 8), [
        {"type": "fixed", "plane": {"z": "min"}},
        {"type": "force", "plane": {"z": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, density=1.0,
        zones=[{"type": "solid", "cylinder": c} for c in axes])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
    design.layout = part.solid
    design.filtered = part.solid.astype(float)
    design.body._level = 0.0
    points = np.array([[8.0, 4.0, 2.0], [8 + half, 4.0, 2.0], [8 + half, 5.4, 2.0]])
    web = 2 * (np.sqrt(2.5**2 - half**2) - 1.0)  # its thickness, without what is taken away
    assert web == pytest.approx(1.67 if filled else 0.37, abs=0.01)
    level = Blank(design.body, 0.0, 1.0).level_set_at(points)
    assert (level[0] < -0.2) if filled else (level[0] > 0.1)
    assert (level[1:] < 0).all()  # the struts themselves stay


@pytest.mark.parametrize("half, filled", [(0.05, True), (0.8, False)])
def test_the_slits_of_a_surface_are_filled(half, filled):
    """A bar with a notch 2 deep and 2 ``half`` wide."""
    from morphogen.mesh.surface import SurfaceMesh
    from morphogen.optimization.solid_parts.cad import _without_slits

    outline = np.array([[0, 0], [2, 0], [4, 0], [4, 3], [2 + half, 3], [2, 1], [2 - half, 3],
                        [0, 3]])  # fmt: skip
    n = len(outline)
    x = np.array([[u, y, z] for y in (0.0, 5.0) for u, z in outline])
    cap = np.array([[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 4, 5], [0, 5, 7], [5, 6, 7]])
    k, m = np.arange(n), (np.arange(n) + 1) % n
    faces = np.vstack([cap, cap[:, ::-1] + n, np.c_[k, k + n, m], np.c_[m, k + n, m + n]])
    surface = SurfaceMesh(x, faces)
    volume = 5 * (12 - 2 * half)
    assert surface.volume() == pytest.approx(volume)
    whole_one = _without_slits(surface)
    assert whole_one.volume() == pytest.approx(60 if filled else volume)
    edges = whole_one.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    assert sorted(map(tuple, edges)) == sorted(map(tuple, edges[:, ::-1]))  # closed
    if not filled:
        assert whole_one is surface


def test_flakes_thinner_than_a_size_are_taken_off():
    """A block with a flake 0.5 thick on a side and a rib 2 thick on the other, and a zone as thin
    as the flake, which stays."""
    from morphogen.optimization.solid_parts.cad import Blank

    thin = {"type": "solid", "box": [[6, 2, 6], [12, 2.5, 8]]}
    part = SolidPart((12, 8, 8), (24, 16, 16), [
        {"type": "fixed", "plane": {"z": "min"}},
        {"type": "force", "plane": {"z": "max"}, "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, density=1.0, zones=[thin])  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9}))
    x = part.centres()
    block = x[..., 0] < 6
    flake = (np.abs(x[..., 1] - 1.25) < 0.25) & (x[..., 2] < 4)
    rib = np.abs(x[..., 1] - 6.0) < 1.0
    design.layout = block | flake | rib | part.solid
    design.filtered = design.layout.astype(float)
    design.body._level = 0.0
    points = np.array([[3.0, 4, 4], [9, 1.25, 2], [9, 6, 4], [9, 2.25, 7]])
    assert (Blank(design.body, 0.0).level_set_at(points) < 0).all()
    assert (Blank(design.body, 0.0, least=1.0).level_set_at(points) < 0).tolist() == [
        True, False, True, True]  # fmt: skip


def cornered():
    """An L held at its top and pulled down at a bore of its foot: a design whose voxels know
    nothing of the peak in its sharp corner."""
    bore = {"center": [14, 0, 3], "axis": "y"}
    part = SolidPart((17, 4, 17), (17, 4, 17), [
        {"type": "fixed", "plane": {"z": "max"}},
    ], young=68900, poisson=0.33, density=2.7e-9, zones=[
        {"type": "solid", "cylinder": {**bore, "radius": 2.9}},
        {"type": "void", "name": "bore", "cylinder": {**bore, "radius": 1.5}},
    ], cases={"down": [{"type": "force", "names": ["bore"], "value": [0, 0, -30]}]})  # fmt: skip
    design = whole(SolidPartOptimization(part, limits={"volume_fraction": 0.9, "stress": 30},
                                         apart=2.0))  # fmt: skip
    x = part.centres()
    design.layout = part.solid | (part.inside & ((x[..., 0] < 5) | (x[..., 2] < 5)))
    design.filtered = design.layout.astype(float)
    return design


@pytest.mark.slow
def test_the_corner_of_a_part_is_rounded_until_its_stresses_keep_their_limit(tmp_path):
    from morphogen.mesh.conforming import has_mmg

    pytest.importorskip("gmsh")
    if not has_mmg():
        pytest.skip("MMG")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.shape import shape_design

    design = cornered()
    shaped = shape_design(design, tmp_path / "l.step", limits=27.0, rounds=4)
    first, last = shaped.rounds[0], shaped.rounds[-1]
    assert first["stresses"]["down"] > 1.1 * 27.0 and not first["confirmed"]
    assert shaped.passed and last["confirmed"] and shaped.stresses["down"] < 0.98 * 27.0
    assert shaped.confirmed["nodes"] > 2 * shaped.checked["nodes"]
    assert first["mass"] < shaped.mass < 1.04 * first["mass"]  # only where it is needed
    body = read_cad(shaped.path, unit="millimeter")
    assert len(body.solids) == 1
    assert body.volume * 2.7e-9 == pytest.approx(shaped.mass, rel=1e-6)
    assert [f.area for f in body.faces.values() if f.kind == "Cylinder"] == pytest.approx(
        [2 * np.pi * 1.5 * 4], rel=1e-3)  # fmt: skip
    data = json.loads(json.dumps(shaped.summary()))
    assert data["passed"] and data["limits"] == {"down": 27.0}


@pytest.mark.parametrize("unit, length", [("millimeter", 1.0), ("meter", 1e-3)])
def test_the_final_shape_of_a_design_in_two_pieces_has_both(tmp_path, unit, length):
    pytest.importorskip("gmsh")
    from morphogen.io.cad import read_cad
    from morphogen.optimization.solid_parts.shape import shape_design

    shaped = shape_design(two_bars(length), tmp_path / "bars.step", limits=55.0, rounds=0,
                          size=2.0 * length, element=3.0 * length, mesher="stuffing",
                          unit=unit)  # fmt: skip
    assert shaped.passed  # the traction is the stress of each bar
    assert shaped.stresses == pytest.approx({"left": 50.0, "right": 50.0})
    assert shaped.mass == pytest.approx((12 + 9) * 6 * length**3 * 2.7e-9)
    body = read_cad(shaped.path, unit="millimeter")
    assert sorted(s.volume for s in body.solids) == pytest.approx([54, 72])


def test_the_surface_moves_out_where_it_is_hot_and_back_where_it_is_cold():
    from morphogen.optimization.solid_parts.shape import _as_distance, _reshaped

    body = _as_distance(cornered().body)
    assert body._level == 0.0
    points = np.array([[5.0, 2, 5], [5, 2, 10]])
    inner, side, far = (np.array([p], dtype=float) for p in ([5.4, 2, 5.4], [5, 2, 14],
                                                             [10, 2, 5]))  # fmt: skip
    assert body.level_set_at(inner)[0] > 0.05
    hot = _reshaped(body, points, np.array([1.4, 0.1]), 0.0, 0.0)
    assert hot.level_set_at(inner)[0] < 0  # the valley is filled
    assert hot.level_set_at(far)[0] == pytest.approx(body.level_set_at(far)[0], abs=0.02)
    cold = _reshaped(body, np.vstack([points, side]), np.array([1.4, 0.1, 0.0]), 0.3, 0.0)
    assert cold.level_set_at(side)[0] > body.level_set_at(side)[0] + 0.1
    thick = _reshaped(body, np.vstack([points, side]), np.array([1.4, 0.1, 0.0]), 0.3, 9.0)
    assert thick.level_set_at(side)[0] == pytest.approx(body.level_set_at(side)[0], abs=0.02)


def test_a_body_that_cannot_be_meshed_is_written_again_in_other_triangles(tmp_path, monkeypatch):
    from morphogen.optimization.solid_parts import shape as shaping

    sizes, solved = [], []

    def written(body, path, **options):
        sizes.append(options["size"])
        path.write_text("", encoding="utf-8")
        if len(sizes) < 3:
            raise RuntimeError("overlapping facets")

    def stresses(self, body, cad, high=None):
        solved.append(high)
        largest = 29.0 if high is None else 33.0  # the finer mesh finds another peak
        checked = {"stresses": {"down": largest}, "nodes": 1}
        return checked, np.array([[5.0, 2, 5]]), np.array([largest / 32.0]), [7]

    monkeypatch.setattr(shaping, "write_design", written)
    monkeypatch.setattr(shaping._Shaping, "solved", stresses)
    monkeypatch.setattr(shaping, "_converted", lambda source, path: None)
    monkeypatch.setattr("morphogen.io.cad.read_cad", lambda *a, **k: SimpleNamespace(volume=1.0))
    monkeypatch.setattr("morphogen.mesh.conforming.has_mmg", lambda: True)
    design = cornered()
    shaped = shaping.shape_design(design, tmp_path / "l.step", rounds=1, limits=32.0)
    assert sizes == pytest.approx([1.5, 1.35, 1.65, 1.5]) and solved == [None, [7], None, [7]]
    assert not shaped.passed and shaped.stresses == {"down": 33.0}
    assert [r["confirmed"] for r in shaped.rounds] == [True, True]
    shaping.shape_design(design, tmp_path / "l.step", rounds=0, limits=32.0, mesher="stuffing")
    assert sizes[4:] == [1.0]  # elements of one size, that of a voxel
    sizes[:] = []
    monkeypatch.setattr(shaping, "_SIZES", (1.0, 0.9))
    with pytest.raises(RuntimeError, match="overlapping"):
        shaping.shape_design(design, tmp_path / "l.step", limits=32.0)
    with pytest.raises(ValueError, match="finer: between 0 and 1"):
        shaping.shape_design(design, tmp_path / "l.step", finer=1.0)
    design.optimization.limits.pop("stress")
    with pytest.raises(ValueError, match="the design has none"):
        shaping.shape_design(design, tmp_path / "l.step")


def test_the_run_shapes_the_cad_body(tmp_path, capsys, monkeypatch):
    from morphogen.optimization.solid_parts import shape as shaping
    from morphogen.optimization.solid_parts.cad import write_design

    pytest.importorskip("gmsh")
    asked = []

    def shaped(design, path, **options):
        asked.append(options)
        write_design(design, path, size=3.0, mesher="stuffing")
        checked = design.body.check(mesh=design.body.mesh(2.0, 1, mesher="stuffing"))
        rounds = [{"mass": 1.0, "stresses": {"down": s}, "confirmed": s < 9} for s in (9.0, 8.0)]
        return shaping.ShapedDesign(path, design.body, {"down": 7.0}, 1.5, {"down": 8.0},
                                            checked, checked, rounds)  # fmt: skip

    monkeypatch.setattr(shaping, "shape_design", shaped)
    spec = json.loads(json.dumps(BRACKET))
    spec["solid_part_design"].update(limits={"stress": 50}, apart=2.0, iterations=3)
    spec["solid_part_design"]["body"]["shaping"] = {"trim": 0.1, "least": 0.5}
    spec["solid_part_design"]["body"]["buckling"] = True
    spec["outputs"]["body"] = ["stl"]
    (tmp_path / "b.json").write_text(json.dumps(spec), encoding="utf-8")
    assert main(["optimize", str(tmp_path / "b.json"), "-o", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert "its CAD body, 1 correction: mass 1.5" in text and "pass their limits" in text
    assert "buckling factor down: " in text
    assert asked == [{"mesher": "stuffing", "buckling": True, "unit": "millimeter", "trim": 0.1,
                      "least": 0.5}]  # fmt: skip
    data = json.loads((tmp_path / "out" / "solid_part_design.json").read_text(encoding="utf-8"))
    assert data["shaped"]["stresses"] == {"down": 8.0} and not data["shaped"]["passed"]
    assert "passes" not in data["body"]  # the design is not taken again
    for name in ("b.step", "b.stl"):
        assert (tmp_path / "out" / name).stat().st_size > 0


def test_the_run_goes_on_with_finer_voxels(tmp_path):
    spec = json.loads(json.dumps(BRACKET))
    spec["solid_part_design"].update(finer={"times": 2, "reach": 1.5, "iterations": 3}, body=False)
    spec["outputs"] = {"directory": "fine", "image": ["npz"]}
    design, checked, out = run_solid_part_design(load_solid_part_config(spec, base_dir=tmp_path))
    assert checked is None and out == tmp_path / "fine"
    assert design.part.shape == (60, 32, 10) and design.excess <= 0.0
    spec["solid_part_design"]["bound"] = True
    with pytest.raises(ConfigError, match="nor with a bound"):
        load_solid_part_config(spec)
    del spec["solid_part_design"]["bound"]
    spec["solid_part_design"]["finer"] = {"times": 0}
    with pytest.raises(ConfigError, match="finer: refined"):
        run_solid_part_design(load_solid_part_config(spec, base_dir=tmp_path))


def test_voxels_that_touch_no_material_are_left_out(monkeypatch):
    part = cantilever((16, 4, 8), (16.0, 4.0, 8.0))
    o = SolidPartOptimization(part, limits={"volume_fraction": 0.4})
    rho = np.full(part.shape, 1e-3)
    rho[:, :, :3] = np.linspace(0.4, 1.0, 16)[:, None, None]
    rho[-1] = 0.8  # (the end that bears the load)
    solved = o._solved(rho.ravel())
    assert solved[:, :, :4].all() and solved[-2:].all() and not solved[:14, :, 4:].any()
    found, out = o.analyse(rho, tolerance=(1e-10, 1e-8))
    monkeypatch.setattr(optimizer, "MOST", 0.0)  # every voxel solved
    assert np.array_equal(o._solved(rho.ravel()), part.inside)
    whole, complete = o.analyse(rho, tolerance=(1e-10, 1e-8))
    # (stiffer by the voxels of a millionth, four layers on the three of a beam)
    assert found.compliances == pytest.approx(whole.compliances, rel=1e-3)
    assert found.compliances[0] > whole.compliances[0]
    assert out["fraction"] == complete["fraction"]
    ours, all_of_them = (r["compliances"][1].reshape(part.shape) for r in (out, complete))
    held = rho > optimizer.ABSENT
    assert ours[held] == pytest.approx(all_of_them[held], abs=1e-3 * np.abs(all_of_them).max())
    # a load that the dense voxels do not reach: every voxel is solved
    monkeypatch.undo()
    rho[-1] = 1e-3
    assert np.array_equal(o._solved(rho.ravel()), part.inside)


def test_a_part_refined_within_some_of_its_voxels():
    zone = {"type": "solid", "box": [[0, 0, 0], [1, 1, 1]]}
    part = cantilever((8, 2, 4), (8.0, 2.0, 4.0), zones=[zone])
    within = np.zeros(part.shape, dtype=bool)
    within[:, :, 1:3] = True
    fine = part.refined(3, within)
    assert fine.shape == (24, 6, 12) and fine.voxel == pytest.approx(part.voxel / 27)
    wanted = within.repeat(3, 0).repeat(3, 1).repeat(3, 2)
    wanted[:3, :3, :3] = wanted[-1] = True  # the solid zone, and the voxels that bear the load
    assert np.array_equal(fine.inside, wanted)
    assert np.array_equal(part.refined(3).inside, np.ones((24, 6, 12), dtype=bool))
    with pytest.raises(ValueError, match="the shape of the grid"):
        part.refined(2, within[1:])


def test_nothing_acts_on_the_faces_where_a_band_cuts_the_part():
    """Against the faces of the whole part listed one by one: those of the band alone are no
    place for a support or a load, however they are selected."""
    above = {"normal": [0, 0, 1]}
    ball = {"center": [0, 4, 4], "radius": 5.0}
    zone = {"type": "void", "name": "slot", "box": [[6, 2, -1], [8, 6, 5]]}
    part = SolidPart((16.0, 8.0, 8.0), (16, 8, 8), [
        {"type": "fixed", "sphere": ball}, {"type": "pressure", **above, "value": 2.0},
        {"type": "mass", "box": [[10, 0, 0], [16, 8, 8]], "value": 1.0, "at": [18, 4, 4]},
    ], young=1.0, poisson=0.3, zones=[zone])  # fmt: skip
    band = np.zeros(part.shape, dtype=bool)
    band[:, 2:6, 2:], band[9:], band[:, :, -1] = True, True, True
    fine, whole = part.refined(2, band), part.refined(2)
    assert fine.inside.mean() < 0.8 * whole.inside.mean()
    for p in (fine, whole.refined(1, band.repeat(2, 0).repeat(2, 1).repeat(2, 2))):
        held, loaded = np.zeros(p.n_nodes, dtype=bool), np.zeros((p.n_nodes, 3))
        pad = np.pad(whole.inside, 1)
        for cell in np.argwhere(p.inside):
            for axis, side in itertools.product(range(3), (0, 1)):
                other = cell.copy()
                other[axis] += 2 * side - 1
                if pad[tuple(other + 1)]:  # material behind, in the band or not
                    continue
                corners = np.array([c for c in itertools.product((0, 1), repeat=3)
                                    if c[axis] == side])  # fmt: skip
                nodes = (cell + corners) @ np.array([17 * 17, 17, 1])
                if np.all(np.linalg.norm(p.nodes[nodes] - ball["center"], axis=1) <= 5.0 + 1e-9):
                    held[nodes] = True
                if (axis, side) == (2, 1):
                    loaded[nodes, 2] -= 2.0 * 0.25 / 4.0
        assert np.array_equal(p.held.all(axis=1), held)
        assert p.forces[..., 0] == pytest.approx(loaded)
        assert p.forces[..., 0] == pytest.approx(whole.forces[..., 0])
        assert p.carried[0][1].area == pytest.approx(whole.carried[0][1].area)
    # the voxels that bear the pressure stay, out of the band or not
    kept = part.refined(2, band & (part.centres()[..., 1] < 7))
    assert kept.inside.sum() < fine.inside.sum()
    assert kept.forces[..., 0] == pytest.approx(whole.forces[..., 0])


def test_a_finer_design_bears_the_loads_of_the_coarse_one():
    clamp = {"type": "fixed", "plane": {"x": "min"}}
    push = {"type": "traction", "normal": [0, 0, 1], "value": [0, 0, -1.0]}
    part = cantilever((12, 4, 6), (24.0, 8.0, 12.0), conditions=[clamp, push])
    o = SolidPartOptimization(part, limits={"volume_fraction": 0.4}, iterations=5)
    design = o.run()
    for _ in range(2):  # finer voxels, and finer ones again
        o, start = o.finer(design, 2, reach=1.0, iterations=3)
        assert o.part.inside.mean() < 0.95
        assert o.part.forces.sum(axis=0)[:, 0] == pytest.approx([0, 0, -24.0 * 8.0])
        assert o.part.solid.sum() == 24 * 8 / o.part.spacing[0] ** 2  # the layer under the load
        design = o.run(start=start)


def test_a_band_keeps_what_bears_a_load_and_leaves_a_support_alone():
    """A pressure on a box between the lines of the coarse voxels, 2 x 2 of them and 3 x 3 in
    steps of half of one; a second support far from the design."""
    part = cantilever((20, 4, 6), (20.0, 4.0, 6.0), conditions=[
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "fixed", "box": [[18, 0, 6], [20, 4, 6]]},
        {"type": "pressure", "box": [[2.4, 0.4, 6], [5.6, 3.6, 6]], "value": 1.0},
    ])  # fmt: skip
    o = SolidPartOptimization(part, limits={"volume_fraction": 0.2}, iterations=15)
    design = o.run()
    assert design.joins and not design.layout[6:].any()
    assert part.forces.sum() == pytest.approx(-4.0)
    finer, _ = o.finer(design, 2, reach=1.0)
    assert finer.part.forces.sum() == pytest.approx(-9.0)
    held = finer.part.nodes[finer.part.held.all(axis=1)]
    assert len(held) == 9 * 13 and np.all(held[:, 0] == 0)


def test_a_finer_design_in_a_band_around_a_coarse_one():
    part = cantilever((12, 4, 8), (24.0, 8.0, 16.0), poisson=0.3, young=100.0, density=1.0)
    o = SolidPartOptimization(part, limits={"volume_fraction": 0.3}, iterations=80)
    coarse = o.run()
    # a share of the voxels is one of the whole part, whatever the band
    finer, _ = o.finer(coarse, 2, reach=1.0)
    assert finer.fraction * finer.full_mass == pytest.approx(o.fraction * o.full_mass)
    again, _ = o.finer(coarse, 2, reach=1.0, limits={"volume_fraction": 0.2})
    assert again.fraction * again.full_mass == pytest.approx(0.2 * o.full_mass)
    finer, start = o.finer(coarse, 2, reach=1.0, limits={"mass": coarse.mass}, iterations=12)
    assert finer.part.shape == (24, 8, 16)
    assert finer.filter_radius == pytest.approx(o.filter_radius / 2)
    assert 0.2 < finer.part.inside.mean() < 0.9
    held = coarse.layout.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    assert np.all(finer.part.inside[held])
    fine = finer.run(start=start)
    assert fine.mass <= coarse.mass * (1 + 1e-6)
    # solved on the same voxels, better than the coarse one
    assert fine.value < finer.solved(held).compliances[0]


def test_the_body_of_a_design_ends_with_the_band_of_its_voxels():
    """Material against the edge of the band does not go on beyond it."""
    whole = cantilever((16, 8, 8), (16.0, 8.0, 8.0),
                       zones=[{"type": "void", "box": [[4, -1, 4], [8, 9, 9]]}])  # fmt: skip
    band = np.zeros(whole.shape, dtype=bool)
    band[:, 2:6, :6] = True
    part = whole.refined(2, band)
    o = SolidPartOptimization(part, limits={"volume_fraction": 0.9})
    layout = part.inside.copy()
    filtered = np.where(layout, 1.0, 0.0)
    design = SimpleNamespace(part=part, layout=layout, filtered=filtered, level=0.5, optimization=o)
    body = DesignBody(design)
    solid = body.contains(part.centres().reshape(-1, 3)).reshape(part.shape)
    assert np.array_equal(solid, layout)
    assert abs(body._level) < 0.1 * float(np.cbrt(part.voxel))


def test_a_design_kept_in_the_volume_of_a_cad_file(tmp_path):
    pytest.importorskip("gmsh")
    from morphogen.io.cad import shape_step

    shape_step(tmp_path / "space.step", {"box": {"size": [20, 10, 4], "origin": [0, 0, 0]},
                                         "holes": [{"center": [14, 5], "radius": 3, "axis": "z"}]},
               unit="millimeter")  # fmt: skip
    zones = [Zone.from_config({"type": "void", "outside": "space.step"}, tmp_path)]
    part = SolidPart((24, 14, 6), (24, 14, 6), [
        {"type": "fixed", "plane": {"x": "min"}, "box": [[0, 0, 0], [0, 10, 4]]},
        {"type": "force", "box": [[20, 0, 0], [20, 10, 4]], "value": [0, 0, 1]},
    ], young=1.0, poisson=0.3, density=1.0, origin=(0, -2, -1), zones=zones)  # fmt: skip
    x = part.centres()
    inside = np.all((x > 0) & (x < [20, 10, 4]), axis=-1)
    assert np.array_equal(part.inside, inside & (np.hypot(x[..., 0] - 14, x[..., 1] - 5) > 3))
    # one layer of voxels, of which only the bore draws a surface beside the sides of the box
    flat = SolidPart((20, 10, 4), (20, 10, 1), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "pressure", "names": ["space"], "value": 1.0},
    ], young=1.0, poisson=0.3, zones=[dataclasses.replace(zones[0], name="space")])  # fmt: skip
    assert np.array_equal(flat.inside[..., 0], part.inside[:20, 2:12, 2])
    loaded = np.linalg.norm(flat.nodes[np.any(flat.forces[..., 0], axis=1), :2] - [14, 5], axis=1)
    assert loaded.size and np.all(abs(loaded - 3) < 1)


def test_the_solids_of_a_cad_file_that_touch_are_all_seen(tmp_path):
    # a ball in the bore of a ring, of the same radius: the envelope of the two is not closed
    from morphogen.mesh.distance import is_closed

    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        occ.cut([(3, occ.addCylinder(0, 0, 0, 4, 0, 0, 10))],
                [(3, occ.addCylinder(-1, 0, 0, 6, 0, 0, 8))])  # fmt: skip
        occ.addSphere(2, 0, 0, 8)
        occ.synchronize()
        gmsh.write(str(tmp_path / "touching.step"))
    finally:
        gmsh.finalize()
    zone = Zone.from_config({"type": "void", "file": "touching.step"}, tmp_path)
    axis = np.arange(-11.5, 12.0)
    x = np.stack(np.meshgrid(axis + 2.0, axis, axis, indexing="ij"), axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # that of a surface which is not closed
        distance = zone.distance(x)
    assert all(is_closed(s) for s in zone._surfaces)
    exact = [np.pi * (10**2 - 8**2) * 4, 4 / 3 * np.pi * 8**3]
    assert [s.volume() for s in zone._surfaces] == pytest.approx(exact, rel=0.01)
    radial = np.hypot(x[..., 1], x[..., 2])
    ring = np.max([8 - radial, radial - 10, np.abs(x[..., 0] - 2) - 2], axis=0)
    exact = np.minimum(ring, np.linalg.norm(x - [2, 0, 0], axis=-1) - 8)
    away = np.abs(exact) > 0.15  # the triangles stand inside the curved faces
    assert np.array_equal(distance[away] < 0, exact[away] < 0)
    assert (exact[away] < 0).sum() > 2000


@pytest.mark.parametrize("change, message", [
    ({"young": None}, "young"),
    ({"bracket": {"problem": "p.json", "voxel": 1.0}}, "given by the problem"),
    ({"limits": 3}, "a mapping"),
    ({"zones": [{"type": "solid"}]}, "a shape among"),
    ({"body": {"points": 1}}, "points"),
    ({"body": {"shaping": True}}, "a limit on the stresses"),
    ({"body": {"buckling": 2}}, "true or false"),
    ({"body": {"shaping": {"points": 1}}, "limits": {"stress": 1}}, "points"),
    ({"objective": "stress"}, "objective"),
    ({"conditions": []}, "a list of conditions"),
])  # fmt: skip
def test_configurations_refused(change, message, tmp_path):
    spec = {**BRACKET["solid_part_design"], **change}
    spec = {k: v for k, v in spec.items() if v is not None}
    with pytest.raises(ConfigError, match=message):
        build_solid_part_design(load_solid_part_config({"solid_part_design": spec},
                                                     base_dir=tmp_path))  # fmt: skip


def test_an_unknown_unit_is_refused(tmp_path):
    spec = {**BRACKET, "outputs": {"body": {"formats": ["step"], "unit": "furlong"}}}
    with pytest.raises(ConfigError, match=r"outputs\.body\.unit: one of micron, mil"):
        load_solid_part_config(spec, base_dir=tmp_path)


def test_the_run_gives_its_design_its_check_and_its_folder(tmp_path):
    spec = {**BRACKET["solid_part_design"], "body": False, "iterations": 2}
    cfg = load_solid_part_config({"solid_part_design": spec, "outputs": {"directory": "x"}},
                                base_dir=tmp_path)  # fmt: skip
    seen = []
    design, checked, folder = run_solid_part_design(cfg, lambda i, rho, value: seen.append(i))
    assert checked is None and folder == tmp_path / "x" and seen == [1, 2]
    assert not design.converged and design.iterations == 2
