"""Cells of pixels solved by thousands: against closed forms, the FFT solver, the superelements of
coarse quadrants and the exact laws of the plane."""

import itertools
import logging

import numpy as np
import pytest

from morphogen.design import mirrored_cell, parse_quadrant
from morphogen.homogenization import (
    Material,
    change_solid,
    corner_exponent,
    pixel_conductivity,
    pixel_moduli,
    pixel_stiffness,
)
from morphogen.homogenization.core import Loading
from morphogen.homogenization.fft import FFTElasticProblem
from morphogen.homogenization.fine_pixels import VOID, _factorize, hinges
from morphogen.image import VoxelImage
from morphogen.validation.reaction_cells import CORNER

QUADRANT = parse_quadrant("110/011/001")


def isotropic(young, nu, plane="stress"):
    if plane == "strain":
        young, nu = young / (1 - nu**2), nu / (1 - nu)
    c = young / (1 - nu**2)
    return np.array([[c, c * nu, 0], [c * nu, c, 0], [0, 0, 0.5 * c * (1 - nu)]])


def symmetric_cells(count, n=20, seed=0):
    """Random cells of ``n`` x ``n`` pixels with two mirrors through their middle, that hold."""
    from morphogen.validation.reaction_cells import spans

    rng, out = np.random.default_rng(seed), []
    k = np.fft.fftfreq(n) * n
    damp = np.exp(-((np.hypot(k[:, None], k) / 2.5) ** 2))
    while len(out) < count:
        g = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * damp).real
        g = g + g[::-1]
        g = g + g[:, ::-1]
        cell = g > np.quantile(g, rng.uniform(0.3, 0.6))
        if all(spans(cell)) and not hinges(cell)[0]:
            out.append(cell)
    return np.array(out)


def test_factor():
    """The factor of a random matrix in a band, of sizes around the block of pivots."""
    rng = np.random.default_rng(0)
    for n, b in ((5, 2), (8, 7), (23, 9), (60, 3), (61, 30)):
        full = np.tril(np.triu(rng.normal(size=(n, n)), -b))
        full = full + full.T + 4 * n * np.eye(n)
        band = np.zeros((n, b + 9))
        for j in range(n):
            size = min(b, n - 1 - j) + 1
            band[j, :size] = full[j : j + size, j]
        _factorize(band, n, b)
        factor = np.linalg.cholesky(full)
        for j in range(n):
            size = min(b, n - 1 - j) + 1
            assert band[j, :size] == pytest.approx(factor[j : j + size, j], abs=1e-12)


@pytest.mark.parametrize("plane", ["stress", "strain"])
def test_closed_forms(plane):
    """Cells full of solid, and layers of two solids, with mirrors and without."""
    full = np.ones((2, 6, 4), dtype=int)
    for nu in (-0.4, 0.3, 0.4999):
        c = pixel_stiffness(full, {1: Material(young=7.0, poisson=nu)}, plane=plane)
        assert c == pytest.approx(np.tile(isotropic(7.0, nu, plane), (2, 1, 1)), rel=1e-7)
    layers = np.ones((3, 8, 4), dtype=int)
    layers[0, :2], layers[1, 2:4], layers[2, :1], layers[2, -1:] = 2, 2, 2, 2
    solids = {1: Material(young=1.0, poisson=0.3), 2: Material(young=20.0, poisson=0.1)}
    a, b = isotropic(1.0, 0.3, plane), isotropic(20.0, 0.1, plane)
    f = 0.25
    # the strains along the layers and the stresses across them are uniform
    c11 = 1 / ((1 - f) / a[0, 0] + f / b[0, 0])
    c12 = c11 * ((1 - f) * a[0, 1] / a[0, 0] + f * b[0, 1] / b[0, 0])
    c22 = ((1 - f) * (a[1, 1] - a[0, 1] ** 2 / a[0, 0]) + f * (b[1, 1] - b[0, 1] ** 2 / b[0, 0])
           + c12**2 / c11)  # fmt: skip
    c33 = 1 / ((1 - f) / a[2, 2] + f / b[2, 2])
    exact = np.array([[c11, c12, 0], [c12, c22, 0], [0, 0, c33]])
    found = pixel_stiffness(layers, solids, plane=plane, extrapolate=False)
    assert found == pytest.approx(np.tile(exact, (3, 1, 1)), rel=1e-7, abs=1e-8)
    k = pixel_conductivity(layers, {1: 2.0, 2: 10.0})
    assert k == pytest.approx(np.tile(np.diag([1 / (0.75 / 2 + 0.25 / 10), 4.0]), (3, 1, 1)),
                              rel=1e-7, abs=1e-8)  # fmt: skip


def test_with_and_without_mirrors():
    """The quadrants, the whole cells and their translations give one stiffness, a turned cell that
    of turned axes; rectangular cells, and odd numbers of pixels."""
    cells = symmetric_cells(3)
    solid = {1: Material(young=1.0, poisson=0.35)}
    for function, more in ((pixel_stiffness, (solid,)), (pixel_conductivity, ())):
        whole = function(cells, *more)
        moved = function(np.roll(cells, (3, 7), axis=(1, 2)), *more)
        quarter = function(cells[:, 10:, 10:], *more, quadrants=True)
        assert moved == pytest.approx(whole, abs=1e-10) and quarter == pytest.approx(whole)
        turned = function(np.roll(cells, 3, axis=1).transpose(0, 2, 1), *more)
        order = [1, 0, 2][: whole.shape[1]]
        assert turned == pytest.approx(whole[:, order][:, :, order], abs=1e-10)
    wide = np.concatenate([cells, cells], axis=2)  # two periods
    assert pixel_stiffness(wide, solid) == pytest.approx(pixel_stiffness(cells, solid))
    shifted = pixel_stiffness(np.roll(wide, 5, axis=1)[:1], solid, extrapolate=False)
    assert shifted[0] == pytest.approx(pixel_stiffness(cells[0], solid, extrapolate=False)[0],
                                       abs=1e-10)  # fmt: skip
    odd = np.ones((9, 9), dtype=bool)
    odd[2:7, 3:6] = False  # mirrors through the middle of pixels
    fine = np.repeat(np.repeat(odd, 2, axis=0), 2, axis=1)
    assert pixel_stiffness(odd, solid, refine=2, extrapolate=False) == pytest.approx(
        pixel_stiffness(np.roll(fine, 1, axis=0), solid, extrapolate=False), abs=1e-10
    )


def test_against_the_fft_solver():
    """One element per pixel is the discretization of the FFT solver, in plane strain: a cell
    without any symmetry, and one of two solids and voids."""
    rng = np.random.default_rng(3)
    k = np.fft.fftfreq(16) * 16
    field = np.fft.ifft2(np.fft.fft2(rng.normal(size=(16, 16)))
                         * np.exp(-(np.hypot(k[:, None], k) / 2.5) ** 2)).real  # fmt: skip
    one = (field > np.quantile(field, 0.35)).astype(int)
    two = one + (field > np.quantile(field, 0.7))
    solids = {1: Material(young=1.0, poisson=0.0), 2: Material(young=5.0, poisson=0.0)}
    for cell in (one, two):  # (without lateral contraction: no change of solid)
        problem = FFTElasticProblem(VoxelImage(cell[:, :, None].astype(np.uint8), periodic=True),
                                    {0: Material(void=True), **solids}, tol=1e-9,
                                    maxiter=5000)  # fmt: skip
        law = np.zeros((3, 3))
        for column, strain in enumerate(([[1, 0], [0, 0]], [[0, 0], [0, 1]], [[0, 0.5], [0.5, 0]])):
            load = np.zeros((3, 3))
            load[:2, :2] = strain
            stress = problem.solve(Loading.strain(load)).stress
            law[:, column] = stress[0, 0], stress[1, 1], stress[0, 1]
        found = pixel_stiffness(cell, solids, plane="strain", extrapolate=False)[0]
        assert found == pytest.approx(law, abs=1e-6)


def test_convergence():
    """Struts one pixel wide, the hardest case: the meshes approach from above, in the order of the
    quadratic forms, what the superelements of high degree tend to; the extrapolation from 8 and
    16 elements per pixel is within 0.25 % of it, ten times nearer than the finest mesh."""
    for plane, nu in (("stress", 0.3), ("strain", 0.3), ("strain", 0.49)):
        high = [pixel_moduli(QUADRANT, nu, plane=plane, degree=p) for p in (12, 24)]
        options = {"materials": {1: Material(young=1.0, poisson=nu)}, "plane": plane}
        cell = mirrored_cell(QUADRANT)
        meshes = [pixel_stiffness(cell, refine=r, extrapolate=False, **options)[0]
                  for r in (4, 8, 16)]  # fmt: skip
        for a, b in itertools.pairwise(meshes):
            assert np.linalg.eigvalsh(a - b).min() > 0
        best = np.diag(np.linalg.inv(pixel_stiffness(cell, refine=8, **options)[0]))
        last = np.diag(np.linalg.inv(meshes[-1]))
        for i, key in enumerate(("E1", "E2", "G12")):  # (degrees: twice the order of the sizes)
            soft, softer = (1.0 / m[key][0] for m in high)
            exact = softer + (softer - soft) / (4.0**CORNER - 1.0)
            assert best[i] == pytest.approx(exact, rel=2.5e-3)
            assert last[i] < exact and abs(best[i] - exact) < 0.15 * (exact - last[i])
    plain = {"quadrants": True, "extrapolate": False}
    k = [pixel_conductivity(QUADRANT, refine=r, **plain)[0, 0, 0] for r in (4, 8, 16, 32, 64)]
    steps = np.diff(k)
    orders = np.log2(steps[:-1] / steps[1:])
    assert np.all(np.diff(orders) < 0) and orders[-1] == pytest.approx(4 / 3, abs=0.04)


def test_corner_exponents():
    """Williams' exponent in a void, whatever the solid; that of a rigid quarter between it and
    1; the same for two pairs of solids that differ by one shift; none without contrast."""
    for nu in (-0.5, 0.0, 0.3, 0.5):
        for plane in ("stress", "strain"):
            assert 2 * corner_exponent((3.0, nu), plane=plane) == pytest.approx(CORNER, abs=1e-6)
    assert corner_exponent((1.0, 0.3), (1.0, 0.3)) == 1.0
    assert (
        0.5445 < corner_exponent((1.0, 0.3), (1e6, 0.3)) < corner_exponent((1.0, 0.3), (3.0, 0.3))
    )
    a = corner_exponent((1.0, 0.3), (4.0, 0.2))
    assert 0.5445 < a < 1.0
    assert corner_exponent((2.0, 0.2), (8.0, -0.2)) == pytest.approx(a, abs=1e-9)
    # the orders are those of the meshes
    cell = np.zeros((8, 8), dtype=int)
    cell[2:6, 2:6] = 1
    solids = {0: Material(young=1.0, poisson=0.0), 1: Material(young=10.0, poisson=0.0)}
    c = [
        pixel_stiffness(cell, solids, refine=r, extrapolate=False)[0, 2, 2] for r in (4, 8, 16, 32)
    ]
    steps = np.diff(c)
    order = 2 * corner_exponent(solids[0], solids[1])
    assert np.log2(steps[1] / steps[2]) == pytest.approx(order, abs=0.05)


def test_any_ratio_from_one_solution():
    """The stiffness of a cell of two solids does not depend on the one computed: solved for
    others that differ by a shift, the meshes give the same once moved."""
    cells = symmetric_cells(1, 12, 4).astype(int)
    cells[0, 4:8, 4:8] = 2
    solids = {1: (1.0, 0.1), 2: (4.0, 0.3)}
    moved = {k: (young, nu - 0.05 * young) for k, (young, nu) in solids.items()}
    material = lambda table: {k: Material(young=e, poisson=nu) for k, (e, nu) in table.items()}  # noqa: E731
    a = pixel_stiffness(cells, material(solids))
    b = pixel_stiffness(cells, material(moved))
    assert change_solid(b, list(moved.values()), list(solids.values())) == pytest.approx(
        a, rel=1e-6
    )


def test_loose_cells_and_refusals(caplog):
    cell = np.zeros((6, 6), dtype=bool)
    cell[:, 2:4] = True  # bars along 1 alone
    c = pixel_stiffness(cell, extrapolate=False)[0]
    s = np.linalg.inv(c)
    assert 1 / s[0, 0] == pytest.approx(1 / 3, rel=1e-6)
    assert c[1, 1] < 10 * VOID and c[2, 2] < 10 * VOID
    board = np.kron([[1, 0], [0, 1]], np.ones((3, 3), dtype=bool))
    assert hinges(board)[0] and not hinges(cell)[0]
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        pixel_stiffness(board, extrapolate=False)
    assert "1 of 1 cells" in caplog.text
    seen = []
    pixel_stiffness(np.stack([cell] * 3), progress=seen.append)
    assert seen[-1] == pytest.approx(1.0)
    for bad, words in (
        ({"cells": np.full((4, 4), 0.5)}, "whole numbers"),
        ({"cells": np.zeros((4, 4), int)}, "no solid"),
        ({"cells": np.full((4, 4), 3)}, r"phase\(s\) \[3\]"),
        ({"cells": cell, "plane": "x"}, "plane"),
        ({"cells": cell, "refine": 0}, "refine"),
        ({"cells": np.ones((900, 900), int)}, "FFTElasticProblem"),
        ({"cells": cell, "materials": {1: Material.cubic(3, 1, 1)}}, "isotropic"),
    ):
        with pytest.raises(ValueError, match=words):
            pixel_stiffness(**bad)
    with pytest.raises(ValueError, match="conductivities"):
        pixel_conductivity(cell, {1: -1.0})
