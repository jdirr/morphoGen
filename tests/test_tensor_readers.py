"""A property given as one value, three principal values or a tensor is read by one rule, whichever
module asks for it: the conductivity that a material accepts is that of the other solvers."""

from __future__ import annotations

import numpy as np
import pytest

from morphogen._utils import as_tensor
from morphogen.continua import electric, transport
from morphogen.coupling.thermochemoelastic import _tensor, strain_voigt
from morphogen.homogenization import coupled, guaranteed, materials
from morphogen.homogenization.crystal import disorientation
from morphogen.mesh.triangles import rectangle_mesh
from morphogen.structures import material

#: The readers of the library, and whether they refuse a negative value and a zero
READERS = {
    "materials: transport": (lambda v: materials._transport(v, "k"), True, False),
    "materials: conductivity": (lambda v: materials._thermal(v, uniaxial=False), True, True),
    "materials: expansion": (lambda v: materials._expansion(v), False, False),
    "bounds": (lambda v: guaranteed._as_tensor(v, "k"), True, False),
    "coupled problems": (lambda v: coupled._second_order(v, "k", symmetric=True), False, False),
    "structures: conductivity": (lambda v: material._second_order(v, "k", positive=True), True,
                                 True),
    "structures: expansion": (lambda v: material._second_order(v, "k", positive=False), False,
                              False),
    "thermochemoelasticity: conductivity": (lambda v: _tensor(v, "k"), True, False),
    "thermochemoelasticity: strain": (lambda v: _matrix(strain_voigt(v)), False, False),
    "continua: conductivity": (lambda v: transport._tensor(v, 3), True, False),
    "continua: permittivity": (electric._permittivity, True, False),
}  # fmt: skip
FULL = np.array([[2.0, 0.5, 0.0], [0.5, 3.0, -0.25], [0.0, -0.25, 1.0]])
NOT_SYMMETRIC = np.array([[2.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
INDEFINITE = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _matrix(voigt) -> np.ndarray:
    """The tensor of a strain in Voigt components with engineering shears."""
    a, b, c, bc, ca, ab = voigt
    return np.array([[a, ab / 2, ca / 2], [ab / 2, b, bc / 2], [ca / 2, bc / 2, c]])


def _whole(read) -> np.ndarray:
    """What a reader returns (one value, a tensor, or one of the two in a pair) as a tensor."""
    if isinstance(read, tuple) and len(read) == 2:
        read = read[0] if read[1] is None else read[1]
    return read * np.eye(3) if np.ndim(read) == 0 else np.asarray(read)


@pytest.mark.parametrize("size", [1.0, 1e-12])  # of a value in SI units too
@pytest.mark.parametrize("name", READERS)
def test_every_reader_takes_the_same_values(name, size):
    read, signed, definite = READERS[name]
    principal, full = size * np.array([1.0, 2.0, 3.0]), size * FULL
    for value, tensor in ((2.0 * size, 2.0 * size * np.eye(3)), (principal, np.diag(principal)),
                          (tuple(principal), np.diag(principal)), (full, full),
                          (full.tolist(), full)):  # fmt: skip
        assert np.array_equal(_whole(read(value)), tensor)
    # a tensor that a computation left symmetric to its tolerance
    nearly = full + 1e-6 * size * np.triu(np.ones((3, 3)))
    assert np.allclose(_whole(read(nearly)), full, rtol=0.0, atol=2e-6 * size)
    refused = {"not symmetric": size * NOT_SYMMETRIC, "not a number": float("nan"),
               "infinite": [size, float("inf"), size], "two values": [size, size],
               "a text": "steel", "nothing": [None, None, None]}  # fmt: skip
    if signed:
        refused |= {"negative": -size, "one negative": (size, -size, size)}
        refused |= {"indefinite": size * INDEFINITE}
    if definite:
        refused |= {"zero": 0.0}
    else:
        assert not _whole(read(0.0)).any()
    for what, value in refused.items():
        with pytest.raises(ValueError, match="one value, 3 principal values or a symmetric 3 x 3"):
            print(what, read(value))  # (printed when it is not refused)


def test_conductivities_of_a_plane_and_couplings_without_symmetry():
    """A mesh of triangles takes a conductivity in its plane, or that of the plane of one in
    space; a magnetoelectric coupling is any tensor."""
    plane = [[2.0, 0.5], [0.5, 3.0]]
    for value, tensor in ((2.0, 2.0 * np.eye(2)), ((1.0, 2.0), np.diag([1.0, 2.0])),
                          ((1.0, 2.0, 3.0), np.diag([1.0, 2.0])), (plane, plane),
                          (FULL, plane)):  # fmt: skip
        assert np.array_equal(transport._tensor(value, 2), tensor)
    mesh = rectangle_mesh((0, 0), (1, 1), (2, 2), order=2)
    of_the_cell = transport.transport_gradient(mesh, {0: (1.0, 2.0)}).conductivity
    assert np.allclose(of_the_cell, np.diag([1.0, 2.0]), atol=1e-12)
    # (a list may be that of the phases, as for the layers of a laminate)
    with pytest.raises(ValueError, match="one value for all the phases or"):
        transport.transport_gradient(mesh, [1.0, 2.0])
    alpha = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert np.array_equal(coupled.Coupling(magnetoelectric=alpha).magnetoelectric, alpha)
    with pytest.raises(ValueError, match="seebeck: one value, 3 principal values or a symmetric"):
        coupled.Coupling(seebeck=alpha)
    with pytest.raises(ValueError, match="or a 3 x 3 tensor, finite, got nan"):
        as_tensor(float("nan"), "magnetoelectric", symmetric=False)


def test_a_lattice_without_symmetries_here_is_refused():
    """The hexagonal rotations stood for those of any lattice that is not cubic."""
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert disorientation(turn, "cubic") == pytest.approx(0.0, abs=1e-5)
    assert disorientation(turn, "hexagonal") == pytest.approx(30.0)
    for lattice in ("tetragonal", "Cubic"):
        with pytest.raises(ValueError, match=f"cubic or hexagonal, got '{lattice}'"):
            disorientation(turn, lattice)
