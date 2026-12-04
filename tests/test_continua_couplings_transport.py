"""Higher-order homogenization of scalar transport (morphogen.continua.transport): the
second gradient tensor of a cell vanishes for a homogeneous cell, equals the closed form
of a laminate and changes sign with the choice of the cell; the dispersion of the lowest
Bloch branch from the correctors against the exact branch of laminates (Rytov) and the
Bloch modes of the elements."""

import numpy as np
import pytest

from morphogen.continua.meshes import tensor_mesh
from morphogen.continua.transport import (
    bloch_eigenvalues,
    dispersion,
    laminate_dispersion,
    laminate_transport_gradient,
    transport_gradient,
)
from morphogen.mesh.triangles import rectangle_mesh

K = {0: 1.0, 1: 10.0}


def _laminate(n, soft_centre=True):
    mesh = rectangle_mesh((0, 0), (2.0 / n, 1.0), (2, n), order=2, periodic=True)
    yc = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)[:, 1]
    mesh.phase[:] = np.where((np.abs(yc - 0.5) < 0.25) == soft_centre, 0, 1)
    return mesh


def test_a_homogeneous_cell_has_no_second_gradient():
    t = transport_gradient(rectangle_mesh((0, 0), (1, 1), (4, 4), order=2), 2.0)
    assert np.allclose(t.conductivity, 2.0 * np.eye(2), atol=1e-12)
    assert np.abs(t.gradient).max() < 1e-12 and np.abs(t.coupling).max() < 1e-12
    l2, l4 = dispersion(rectangle_mesh((0, 0), (1, 1), (4, 4), order=2), 2.0, 3.0)
    assert np.isclose(l2, 2.0 / 3.0) and abs(l4) < 1e-12


@pytest.mark.parametrize("soft_centre", [True, False])
def test_laminate_second_gradient_closed_form(soft_centre):
    """``A = (k^h)² <y²/k> - k^h <y²>`` along the normal: negative for the cell centred on
    the least conductive layer, positive on the other; no coupling (centrosymmetric)."""
    t = transport_gradient(_laminate(8, soft_centre), K)
    layers = [10.0, 1.0, 10.0] if soft_centre else [1.0, 10.0, 1.0]
    kh, a = laminate_transport_gradient(layers, [0.25, 0.5, 0.25])
    assert np.isclose(t.conductivity[1, 1], kh, rtol=1e-12)
    assert np.isclose(t.gradient[2, 2], a, rtol=1e-9)  # the component H_22
    assert np.sign(a) == (-1 if soft_centre else 1)
    assert np.abs(t.coupling).max() < 1e-12
    shifted = transport_gradient(_laminate(8, soft_centre), K, origin=(0.0, 0.75))
    # any origin of a centrosymmetric cell
    assert np.allclose(shifted.gradient, t.gradient, atol=1e-12)


@pytest.mark.parametrize("capacities", [(1.0, 1.0), (1.0, 3.0)])
def test_laminate_dispersion(capacities):
    """The fourth-order coefficient of the lowest Bloch branch across a laminate, from the
    correctors, against the exact branch (transfer matrices) and, for a uniform capacity,
    the closed form ``-(k^h)³ a² b² (1/k₁ - 1/k₂)² / (12 L² c)``."""
    caps = {0: capacities[0], 1: capacities[1]}
    l2, l4 = dispersion(_laminate(16), K, caps, direction=(0, 1))
    layers, layer_caps = [10.0, 1.0, 10.0], [caps[1], caps[0], caps[1]]
    q = np.array([0.02, 0.04])
    exact = laminate_dispersion(layers, layer_caps, [0.25, 0.5, 0.25], q)
    kh = 1.0 / (0.5 / 10.0 + 0.5 / 1.0)
    assert np.isclose(l2, kh / np.mean(capacities), rtol=1e-12)
    f = (exact - l2 * q**2) / q**4  # λ₄ + λ₆ q² + ...
    l4_exact = f[0] - (f[1] - f[0]) / (q[1] ** 2 - q[0] ** 2) * q[0] ** 2
    assert np.isclose(l4, l4_exact, rtol=1e-6) and l4 < 0
    if capacities[0] == capacities[1]:
        closed = -(kh**3) * 0.5**2 * 0.5**2 * (1 / 10.0 - 1.0) ** 2 / 12.0
        assert np.isclose(l4, closed, rtol=1e-10)


def test_dispersion_of_a_cell_of_inclusions():
    """A square cell of a disc: the coefficients of the correctors against the lowest Bloch
    eigenvalues of the elements at small wave numbers, the same in both directions (square
    symmetry)."""
    xs = np.linspace(0, 1, 17)
    mesh = tensor_mesh(xs, xs, lambda c: (np.linalg.norm(c - 0.5, axis=1) < 0.3).astype(int))
    caps = {0: 1.0, 1: 2.0}
    l2, l4 = dispersion(mesh, K, caps, direction=(1, 0))
    q = np.array([0.05, 0.1])
    modes = bloch_eigenvalues(mesh, K, caps, np.column_stack([q, 0 * q]))[:, 0]
    f = (modes - l2 * q**2) / q**4
    fit = f[0] - (f[1] - f[0]) / (q[1] ** 2 - q[0] ** 2) * q[0] ** 2
    assert np.allclose(modes / q**2, l2, rtol=1e-3)
    assert l4 < 0 and np.isclose(l4, fit, rtol=1e-3)
    assert np.allclose(dispersion(mesh, K, caps, direction=(0, 1)), (l2, l4), rtol=1e-9)
