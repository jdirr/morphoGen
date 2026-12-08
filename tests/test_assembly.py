"""The assembly of the finite element paths on several threads: the colours of the
elements (two elements of a colour have no node in common), and the tangents, the nodal
forces and the couplings assembled colour by colour against their sums element by
element, with the same results on one thread and on several, and on the calling thread
alone; the integration of the points and the loops over the elements of a mesh on
threads or on the calling thread alone; and the choice between the two."""

import dataclasses
import math

import numba
import numpy as np
import pytest

from helpers import box_mesh
from morphogen.homogenization import Material, amg, behaviours, fe, nonlinear
from morphogen.homogenization import finite as fin
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.crystal import CrystalPlasticity
from morphogen.homogenization.fe import CHUNKS, GAUSS, FEElasticProblem, element_colours
from morphogen.homogenization.nonlinear import NonlinearFEProblem
from morphogen.homogenization.porous import PorousPlasticity


def two_phases(centres):
    return centres[:, 0] > 0.5


@pytest.mark.parametrize("order", [1, 2])
def test_colours_of_the_elements(order):
    """The elements sorted by colour are a permutation; two elements of a colour have no
    node in common; within a colour the elements keep their order; the colours are at
    most those of the elements around the nodes of an element."""
    mesh = box_mesh((4, 3, 5), upper=(1.0, 1.0, 1.0), order=order, perturb=0.2)
    elements, n_nodes = mesh.elements, mesh.n_nodes
    n_el, nn = elements.shape
    by_colour, colours = element_colours(elements, n_nodes)
    assert np.array_equal(np.sort(by_colour), np.arange(n_el))
    assert colours[0] == 0 and colours[-1] == n_el and np.all(np.diff(colours) > 0)
    around = np.bincount(elements.ravel(), minlength=n_nodes)  # the elements around a node
    assert colours.size - 1 >= around.max()  # (those around a node all differ)
    assert colours.size - 1 <= nn * (around.max() - 1) + 1
    for c in range(colours.size - 1):
        mine = by_colour[colours[c] : colours[c + 1]]
        assert np.all(np.diff(mine) > 0)
        assert np.unique(elements[mine]).size == mine.size * nn
    # the same colours for the same mesh: a greedy colouring in the order of the elements
    again = element_colours(elements, n_nodes)
    assert np.array_equal(again[0], by_colour) and np.array_equal(again[1], colours)


def state(kinematics, integration, cells=3, order=2, threads=None):
    """A discretization of two phases of rubber on tetrahedra moved at random (10-node
    ones by default), with the stresses and the tangents of its points at a strained
    state, and the measures of strain and the internal variables of its points; its
    kernels run as ``threads`` says
    (:attr:`~morphogen.homogenization.nonlinear._PointArrays.threads`)."""
    law = {"model": "neo_hookean"}
    materials = {
        0: Material(young=3.0, poisson=0.4, hyperelasticity=law),
        1: Material(young=30.0, poisson=0.3, hyperelasticity=law),
    }
    mesh = box_mesh((cells,) * 3, upper=(1.0, 1.0, 1.0), phase=two_phases, order=order,
                    perturb=0.15)  # fmt: skip
    problem = NonlinearFEProblem(mesh, materials, "periodic", kinematics=kinematics,
                                 integration=integration, tangent="full")  # fmt: skip
    disc = problem._discretization()
    disc.threads = threads
    assert disc.bbar == (integration == "bbar")
    nc = 9 if problem.finite else 6
    grads, wts, sigma, tangent, old, new = disc.arrays(
        problem.kind.size, nc, problem.behaviours.width
    )
    rng = np.random.default_rng(1)
    q = 0.02 * rng.standard_normal(disc.n_q)
    e = np.array([0.05, -0.02, 0.01, 0.03, -0.01, 0.02])
    disc.measures(q, e, grads, wts)
    assert disc.integrate(grads, 0.0, 1.0, old, new, sigma, tangent, 0, 1.0) == 0
    return disc, sigma, tangent, wts, (grads, new)


def assembled(disc, sigma, tangent, wts):
    """The nodal forces with their sums, the tangent of all the degrees of freedom and
    the couplings with the macroscopic strains (in this order, that of a Newton
    iteration: the tangent of F-bar takes the stresses that the forces have kept)."""
    r_q, total, fscale = disc.forces(sigma.copy(), wts)
    k = disc.full_tangent(tangent, wts)
    columns, kee = disc.macro_columns(tangent, wts)
    return k.data.copy(), r_q.copy(), total.copy(), np.array([fscale]), columns.copy(), kee.copy()


#: Kinematics, integration, cells along each side and order of the elements: curved
#: 10-node tetrahedra (a few elements per colour: one per chunk), and 4-node ones in
#: numbers (colours of more elements than chunks: several per chunk)
CASES = [
    ("small", "full", 3, 2),
    ("finite", "full", 3, 2),
    ("small", "bbar", 3, 2),
    ("finite", "bbar", 3, 2),
    ("small", "full", 10, 1),
    ("finite", "full", 10, 1),
]


@pytest.mark.parametrize("kinematics, integration, cells, order", CASES)
def test_assembly_by_colours(kinematics, integration, cells, order, several_threads):
    """The tangent, the nodal forces, their sums and the couplings assembled colour by
    colour, the elements of a colour in parallel, are those of the elements taken one by
    one in their order (to round-off: the contributions at a node are added colour by
    colour), and are the same to the bit on one thread and on several, and on the
    calling thread alone, as are the measures of strain of the points (with the mean
    dilatation of B-bar and F-bar) and their stresses: every kernel on threads, every
    colour of elements (``threads`` true), or none (false); and as they run by
    themselves, on threads where they pay."""
    disc, sigma, tangent, wts, points = state(kinematics, integration, cells, order, True)
    _, *alone, alone_points = state(kinematics, integration, cells, order, False)
    for on_threads, on_the_calling_thread in zip((sigma, tangent, wts, *points),
                                                 (*alone, *alone_points), strict=True):  # fmt: skip
        assert np.array_equal(on_threads, on_the_calling_thread)
    n_el = disc.mesh.elements.shape[0]
    assert disc.colours.size - 1 < n_el
    assert (np.diff(disc.colours).max() > CHUNKS) == (order == 1)
    by_colours = assembled(disc, sigma, tangent, wts)
    several = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        on_one_thread = assembled(disc, sigma, tangent, wts)
    finally:
        numba.set_num_threads(several)
    disc.threads = False
    on_the_calling_thread = assembled(disc, sigma, tangent, wts)
    assert numba.get_num_threads() == several
    disc.threads = None
    by_themselves = assembled(disc, sigma, tangent, wts)
    for more, one, alone, chosen in zip(by_colours, on_one_thread, on_the_calling_thread,
                                        by_themselves, strict=True):  # fmt: skip
        assert np.array_equal(more, one)
        assert np.array_equal(more, alone)
        assert np.array_equal(more, chosen)
    # one element per colour: the elements one by one, in their order
    colours = disc.by_colour, disc.colours
    disc.by_colour, disc.colours = np.arange(n_el), np.arange(n_el + 1)
    try:
        one_by_one = assembled(disc, sigma, tangent, wts)
    finally:
        disc.by_colour, disc.colours = colours
    for found, reference in zip(by_colours, one_by_one, strict=True):
        scale = np.abs(reference).max()
        assert scale > 0.0
        assert np.abs(found - reference).max() <= 1e-13 * scale


def test_ways_of_the_kernels(several_threads, monkeypatch):
    """The kernels of an iteration of a loading path run on threads while the cores are
    not crowded, a colour of elements where each thread adds
    :data:`~morphogen.homogenization.amg.SHARED` values or more (those that an element
    adds: 900 to a tangent at each point of a 10-node tetrahedron); on the calling thread
    while the cores are crowded, and where the kernels have one thread; every kernel and
    every colour on threads, or none, as a discretization says where it says. The loops
    over the points (of the paths, of the damage laws) the same, where they make several
    chunks: one chunk of points is integrated on the calling thread."""
    crowded = [False]
    monkeypatch.setattr(nonlinear, "crowded", lambda: crowded[0])
    monkeypatch.setattr(behaviours, "crowded", lambda: crowded[0])
    on_threads = behaviours._points_on_threads
    if several_threads > 1:
        assert not on_threads(127) and on_threads(128)  # (one chunk of points, two)
        assert not on_threads(10_000, False)
        per_thread = amg.SHARED * several_threads
        assert nonlinear._ways(None, 3600) == (True, math.ceil(per_thread / 3600))
        assert nonlinear._ways(None, 1) == (True, per_thread)
        assert nonlinear._ways(None, 10 * per_thread) == (True, 1)
        assert nonlinear._ways() == (True, 1)  # (the loops over the points)
        mesh = box_mesh((2, 2, 2), upper=(1.0, 1.0, 1.0), order=2)
        materials = {0: Material(young=1.0, poisson=0.3, plasticity=Plasticity(1e-3))}
        disc = NonlinearFEProblem(mesh, materials, "periodic")._discretization()
        assert disc.threads is None and disc.ways(900) == nonlinear._ways(None, 3600)
        disc.threads = False
        assert disc.ways(900) == (False, 1)
        disc.threads = True
        assert disc.ways(900) == (True, 1)
    assert nonlinear._ways(True, 3600) == (True, 1) and nonlinear._ways(False) == (False, 1)
    assert on_threads(10_000, True) and not on_threads(127, True)
    crowded[0] = True
    assert nonlinear._ways(None, 3600) == (False, 1) and nonlinear._ways() == (False, 1)
    assert nonlinear._ways(True, 3600) == (True, 1)
    assert not on_threads(10_000) and on_threads(10_000, True)
    crowded[0] = False
    numba.set_num_threads(1)
    assert nonlinear._ways(None, 3600) == (False, 1) and not on_threads(10_000)


def quarters(centres):
    return (centres[:, 0] > 0.5).astype(int) + 2 * (centres[:, 1] > 0.5)


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_points_on_the_calling_thread(kinematics, several_threads):
    """The integration of the behaviours of the points — plasticity of von Mises and of
    Hill, porous plasticity, crystal plasticity —, the sums over their phases, the norms
    of their tangents and their symmetric parts give the same result to the bit on
    threads and on the calling thread alone, where their parallel loops run on one thread
    (:func:`~morphogen.homogenization.amg._threads_of`) and then give the kernels their
    threads back."""
    young, poisson = 120e3, 0.34
    crystal = CrystalPlasticity.from_config({"tau0": 100.0, "K": 5.0, "n": 20.0})
    materials = {
        0: Material(young=young, poisson=poisson,
                    plasticity=Plasticity(200.0, isotropic=((150.0, 30.0),),
                                          kinematic=((2e4, 100.0),))),
        1: Material(young=young, poisson=poisson,
                    plasticity=Plasticity(200.0, 500.0, hill=(0.5, 0.6, 0.4, 1.5, 1.5, 1.6))),
        2: Material(young=young, poisson=poisson,
                    porous_plasticity=PorousPlasticity("gurson", 300.0, porosity=0.02,
                                                       hardening=500.0)),
        3: dataclasses.replace(Material.cubic(168e3, 121e3, 75e3), crystal_plasticity=crystal),
    }  # fmt: skip
    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.0, 1.0), phase=quarters, order=2, perturb=0.15)
    problem = NonlinearFEProblem(mesh, materials, "periodic", kinematics=kinematics)
    disc = problem._discretization()
    assert np.unique(problem.kind).size == 4
    nc = 9 if problem.finite else 6
    groups = fin.group_sums if problem.finite else nonlinear._group_sums

    def points(threads):
        disc.threads = threads
        grads, wts, sigma, tangent, old, new = disc.arrays(problem.kind.size, nc,
                                                           problem.behaviours.width)  # fmt: skip
        rng = np.random.default_rng(2)
        q = 2e-3 * rng.standard_normal(disc.n_q)
        disc.measures(q, np.array([0.006, -0.002, -0.001, 0.003, -0.001, 0.002]), grads, wts)
        failed = disc.integrate(grads, 0.0, 1.0, old, new, sigma, tangent, 0, 1.0)
        plastic = new[:, 0].copy()  # (a value of each point)
        sums = groups(problem.point_group, len(problem.groups), wts, sigma, grads, plastic,
                      threads)  # fmt: skip
        norms = np.empty((tangent.shape[0], 2))
        nonlinear._tangent_norms(tangent, norms, threads)
        symmetric = tangent.copy()
        disc.symmetrize(symmetric)
        return np.array([failed]), grads, sigma, tangent, new, sums, norms, symmetric

    on_threads = points(True)
    assert on_threads[0][0] == 0 and np.all(np.abs(on_threads[4]).max(axis=1) > 0.0)
    for found, expected in zip(on_threads, points(False), strict=True):
        assert np.array_equal(found, expected)
    assert numba.get_num_threads() == several_threads


@numba.njit(parallel=True)
def _halves(x, out, threads):
    restored = amg._threads_of(threads)
    for i in numba.prange(x.size):
        out[i] = 0.5 * x[i]
    out[0] = 1.0 / x[0]  # (out of the parallel loop: raises for a zero)
    amg._set_threads(restored)


def test_threads_given_back_when_a_kernel_raises(several_threads):
    """A kernel that raises may stop before it gives the calling thread its threads
    back (:func:`~morphogen.homogenization.amg._threads_of`): the functions that run the
    kernels give them back (:func:`~morphogen.homogenization.amg._keeps_threads`), else
    every kernel that follows would run on one thread."""
    halves = amg._keeps_threads(_halves)
    out = np.empty(4)
    halves(np.full(4, 2.0), out, False)
    assert np.array_equal(out, [0.5, 1.0, 1.0, 1.0])
    assert numba.get_num_threads() == several_threads
    with pytest.raises(ZeroDivisionError):
        halves(np.zeros(4), out, False)
    assert numba.get_num_threads() == several_threads


@pytest.mark.parametrize("order", [1, 2])
def test_loops_of_a_mesh_on_the_calling_thread(order, several_threads, monkeypatch):
    """The loops over the elements and the nodes of a mesh — the sums and the fields of a
    solution, elastic or thermal, the pattern of its matrix — give the same result to the
    bit on threads and on the calling thread, which takes those of a mesh of fewer than
    :data:`~morphogen.homogenization.fe.THREADED_ELEMENTS` elements and those of any mesh
    while the cores are crowded."""
    rng = np.random.default_rng(8)
    mesh = box_mesh((3, 3, 4), order=order, perturb=0.2, phase=two_phases)
    copper, steel = Material.cubic(168.4, 121.4, 75.4), Material(young=210.0, poisson=0.3)
    problem = FEElasticProblem(mesh, {0: copper, 1: steel}, "periodic")
    gp, gw = GAUSS[order]
    u = rng.normal(size=3 * mesh.n_nodes)
    t = rng.normal(size=mesh.n_nodes)
    eigen = rng.normal(size=problem.table.eigen.shape)
    conductivities = np.stack([np.diag(rng.uniform(1.0, 2.0, size=3)) for _ in eigen])
    elements = np.ascontiguousarray(mesh.elements, dtype=np.int64)
    ptr, idx = fe._node_elements(elements, mesh.n_nodes)
    group, n_groups, mat = problem.group, len(problem.groups), problem.mat

    def loops(threads):
        indptr, indices = fe._pattern(elements, ptr, idx, mesh.n_nodes, threads)
        return (
            fe._elastic_sums(mesh.nodes, mesh.elements, order, group, n_groups, mat,
                             problem.table.matrices, eigen, 0.3, u, gp, gw, threads),
            fe._thermal_sums(mesh.nodes, mesh.elements, order, group, n_groups, mat,
                             conductivities, t, gp, gw, threads),
            *fe._elastic_fields(mesh.nodes, mesh.elements, order, mat, problem.table.matrices,
                                eigen, 0.3, u, gp, gw, threads),
            *fe._thermal_fields(mesh.nodes, mesh.elements, order, mat, conductivities, t, gp,
                                gw, threads),
            indptr,
            indices,
            fe._expand_columns(indptr, indices, 3, threads),
        )  # fmt: skip

    for found, expected in zip(loops(True), loops(False), strict=True):
        assert np.array_equal(found, expected)
    assert np.array_equal(fe.node_pattern(mesh.elements, mesh.n_nodes)[1], loops(False)[-2])
    crowded = [False]
    monkeypatch.setattr(fe, "crowded", lambda: crowded[0])
    assert fe._threaded(fe.THREADED_ELEMENTS) and not fe._threaded(fe.THREADED_ELEMENTS - 1)
    crowded[0] = True
    assert not fe._threaded(10 * fe.THREADED_ELEMENTS)
